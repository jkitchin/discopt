//! Bodies of a model as polynomials with exact coefficients.
//!
//! Each reading of a body is optional for its caller, so one stops where the solve around it
//! has to end ([`until`]): the 4,000,000 products of a least-squares objective with 100 rows
//! of 200 variables took 20 s of a solve with a limit of 2.

use discopt_core::clock::{self, Instant};
use discopt_core::expr::{BinOp, ExprId, ExprNode, ModelRepr, UnOp, VarType};
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Duration;

/// A bound from here on is none.
const INF: f64 = 1e20;
/// Work on one body, in products of monomials.
pub(crate) const MAX_WORK: usize = 2_000_000;
/// Products of monomials between two looks at the clock.
const STEP: usize = 1024;
/// Largest exponent that is written out.
const MAX_POWER: f64 = 16.0;

thread_local! {
    static UNTIL: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// Ends what [`until`] began.
#[must_use = "it lasts only while this lives"]
pub(crate) struct Until(Option<Instant>);

/// No reading of a body on this thread goes on after `deadline`, or after one set around it.
pub(crate) fn until(deadline: Option<Instant>) -> Until {
    let before = UNTIL.get();
    UNTIL.set(before.into_iter().chain(deadline).min());
    Until(before)
}

impl Drop for Until {
    fn drop(&mut self) {
        UNTIL.set(self.0);
    }
}

/// Whether the time that [`until`] gave is over.
pub(crate) fn is_over() -> bool {
    clock::over(UNTIL.get())
}

/// Whether a reading that has done this `work` is one that had to stop.
pub(crate) fn spent(work: usize) -> bool {
    work > MAX_WORK
}

/// Count `more` products to those of a reading. `None` once it has to stop.
fn count(work: &mut usize, more: usize) -> Option<()> {
    let before = *work / STEP;
    *work += more;
    if *work / STEP > before && clock::over(UNTIL.get()) {
        *work = MAX_WORK + 1;
    }
    (!spent(*work)).then_some(())
}

/// Variables with their exponents, by column.
pub(crate) type Monomial = Vec<(usize, u32)>;

/// A sum of monomials, none with coefficient 0. In order, so that a sum of floating-point
/// numbers over them is the same each time.
#[derive(Clone, Debug, Default)]
pub(crate) struct Poly(pub(crate) BTreeMap<Monomial, BigRational>);

pub(crate) fn exact(v: f64) -> Option<BigRational> {
    BigRational::from_float(v)
}

fn joined(a: &Monomial, b: &Monomial) -> Monomial {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let left = a.get(i).map_or(usize::MAX, |t| t.0);
        let right = b.get(j).map_or(usize::MAX, |t| t.0);
        let v = left.min(right);
        let mut power = 0;
        if left == v {
            power += a[i].1;
            i += 1;
        }
        if right == v {
            power += b[j].1;
            j += 1;
        }
        out.push((v, power));
    }
    out
}

impl Poly {
    pub(crate) fn constant(v: BigRational) -> Self {
        let mut p = Poly::default();
        p.add(Vec::new(), v);
        p
    }

    /// `slope * x + shift`
    pub(crate) fn line(x: usize, slope: BigRational, shift: BigRational) -> Self {
        let mut p = Poly::constant(shift);
        p.add(vec![(x, 1)], slope);
        p
    }

    pub(crate) fn add(&mut self, m: Monomial, c: BigRational) {
        if c.is_zero() {
            return;
        }
        use std::collections::btree_map::Entry;
        match self.0.entry(m) {
            Entry::Vacant(e) => {
                e.insert(c);
            }
            Entry::Occupied(mut e) => {
                *e.get_mut() += c;
                if e.get().is_zero() {
                    e.remove();
                }
            }
        }
    }

    pub(crate) fn plus(mut self, other: Poly, times: &BigRational) -> Poly {
        for (m, c) in other.0 {
            self.add(m, c * times);
        }
        self
    }

    pub(crate) fn times(&self, other: &Poly, work: &mut usize) -> Option<Poly> {
        // Nothing is begun that is too long.
        if *work + self.0.len() * other.0.len() > MAX_WORK {
            *work = MAX_WORK + 1;
            return None;
        }
        let mut out = Poly::default();
        for (a, x) in &self.0 {
            count(work, other.0.len())?;
            for (b, y) in &other.0 {
                out.add(joined(a, b), x * y);
            }
        }
        Some(out)
    }

    /// The value, if this reads no variable.
    pub(crate) fn as_constant(&self) -> Option<BigRational> {
        match self.0.len() {
            0 => Some(BigRational::zero()),
            1 => self.0.get(&Vec::new()).cloned(),
            _ => None,
        }
    }

    /// The body `root` of a model of scalars, with `leaf` in the place of a column.
    /// `None` when it is no polynomial, or one too long to write out.
    pub(crate) fn of(
        model: &ModelRepr,
        root: ExprId,
        leaf: &dyn Fn(usize) -> Poly,
    ) -> Option<Poly> {
        Self::within(model, root, leaf, &mut 0)
    }

    /// [`Self::of`] for one of several bodies whose `work` together has the limit of one.
    pub(crate) fn within(
        model: &ModelRepr,
        root: ExprId,
        leaf: &dyn Fn(usize) -> Poly,
        work: &mut usize,
    ) -> Option<Poly> {
        Self::with(model, root, leaf, &|_| None, work)
    }

    /// [`Self::within`] with `call` in the place of a function call.
    pub(crate) fn with(
        model: &ModelRepr,
        root: ExprId,
        leaf: &dyn Fn(usize) -> Poly,
        call: &dyn Fn(ExprId) -> Option<Poly>,
        work: &mut usize,
    ) -> Option<Poly> {
        let arena = &model.arena;
        // The nodes from the leaves up. One that is no polynomial shows before any is
        // multiplied out.
        let (mut order, mut known) = (Vec::new(), HashSet::new());
        let mut done: HashMap<usize, Poly> = HashMap::new();
        let mut stack = vec![(root, false)];
        while let Some((id, ready)) = stack.pop() {
            if ready {
                order.push(id);
                continue;
            }
            if !known.insert(id.0) {
                continue;
            }
            stack.push((id, true));
            match arena.get(id) {
                ExprNode::Constant(_) | ExprNode::Variable { .. } => {}
                ExprNode::BinaryOp { left, right, .. } => {
                    stack.extend([(*left, false), (*right, false)]);
                }
                ExprNode::UnaryOp { op, operand } if *op == UnOp::Neg => {
                    stack.push((*operand, false));
                }
                ExprNode::SumOver { terms } => {
                    stack.extend(terms.iter().map(|&t| (t, false)));
                }
                ExprNode::FunctionCall { .. } => {
                    done.insert(id.0, call(id)?);
                }
                _ => return None,
            }
        }
        let mut copied = 0;
        for id in order {
            if done.contains_key(&id.0) {
                continue;
            }
            let node = arena.get(id);
            let one = BigRational::one();
            let of = |id: &ExprId| &done[&id.0];
            let p = match node {
                ExprNode::Constant(v) => Poly::constant(exact(*v)?),
                ExprNode::Variable { index, .. } => leaf(*index),
                ExprNode::UnaryOp { op, operand } => match op {
                    UnOp::Neg => Poly::default().plus(of(operand).clone(), &-one),
                    UnOp::Abs => return None,
                },
                ExprNode::SumOver { terms } => {
                    let mut sum = Poly::default();
                    for t in terms {
                        count(work, of(t).0.len())?;
                        sum = sum.plus(of(t).clone(), &one);
                    }
                    sum
                }
                ExprNode::BinaryOp { op, left, right } => {
                    let (a, b) = (of(left), of(right));
                    match op {
                        BinOp::Add | BinOp::Sub => {
                            // A chain of these copies its first terms again and again.
                            copied += a.0.len() + b.0.len();
                            if copied >= STEP {
                                copied = 0;
                                if clock::over(UNTIL.get()) {
                                    *work = MAX_WORK + 1;
                                    return None;
                                }
                            }
                            let sign = if *op == BinOp::Add { one } else { -one };
                            a.clone().plus(b.clone(), &sign)
                        }
                        BinOp::Mul => a.times(b, work)?,
                        BinOp::Div => {
                            let c = b.as_constant().filter(|c| !c.is_zero())?;
                            Poly::default().plus(a.clone(), &(one / c))
                        }
                        BinOp::Pow => {
                            let ExprNode::Constant(p) = arena.get(*right) else {
                                return None;
                            };
                            if p.fract() != 0.0 || !(0.0..=MAX_POWER).contains(p) {
                                return None;
                            }
                            let mut out = Poly::constant(one);
                            for _ in 0..*p as usize {
                                out = out.times(a, work)?;
                            }
                            out
                        }
                    }
                }
                _ => return None,
            };
            done.insert(id.0, p);
        }
        done.remove(&root.0)
    }
}

/// Whether the objective of `model`, or a row that defines a free variable, is a polynomial
/// that no box makes convex: it has a product of `x` with others, and no higher power of `x`
/// anywhere. Its second derivative by `x` is 0 then and the mixed one is not, so that the
/// Hessian has a negative eigenvalue almost everywhere.
///
/// It takes one reading of the model, of at most `time_limit`, and `false` says nothing.
pub fn plainly_nonconvex(model: &ModelRepr, time_limit: Option<Duration>) -> bool {
    let deadline = time_limit.and_then(|t| Instant::now().checked_add(t));
    let _until = until(deadline);
    if model.variables.iter().any(|v| v.size != 1) {
        return false;
    }
    // A fixed variable is a number.
    let leaf = |j: usize| {
        let v = &model.variables[j];
        let fixed = (v.lb[0] == v.ub[0]).then(|| exact(v.lb[0])).flatten();
        fixed.map_or_else(
            || Poly(BTreeMap::from([(vec![(j, 1)], BigRational::one())])),
            Poly::constant,
        )
    };
    let bends = |p: &Poly| {
        let mut most: HashMap<usize, (u32, bool)> = HashMap::new();
        for monomial in p.0.keys() {
            for &(j, power) in monomial {
                let seen = most.entry(j).or_default();
                seen.0 = seen.0.max(power);
                seen.1 |= monomial.len() > 1;
            }
        }
        most.values().any(|&(power, joined)| power == 1 && joined)
    };
    if Poly::of(model, model.objective, &leaf).is_some_and(|p| bends(&p)) {
        return true;
    }
    // `t >= p` with a free `t` is the epigraph of `p`. Without such a `t` a product may
    // bound a convex set, as `x y >= 1` does.
    let free = |j: usize| {
        let v = &model.variables[j];
        v.lb[0] <= -INF && v.ub[0] >= INF && v.var_type == VarType::Continuous
    };
    if !(0..model.n_vars).any(free) {
        return false;
    }
    model.constraints.iter().any(|c| {
        !model.arena.is_linear(c.body)
            && !clock::over(deadline)
            && Poly::of(model, c.body, &leaf).is_some_and(|p| {
                let alone = |j: usize| {
                    p.0.keys()
                        .all(|m| m.len() == 1 || m.iter().all(|t| t.0 != j))
                        && p.0.keys().all(|m| m.iter().all(|t| t.0 != j || t.1 == 1))
                };
                let carries =
                    p.0.keys()
                        .any(|m| m.len() == 1 && free(m[0].0) && alone(m[0].0));
                carries && bends(&p)
            })
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{Expr, Model, ObjectiveSense, Var};

    /// `rows` squares of sums over `columns` variables, and `more` of the first.
    pub(crate) fn squares(rows: usize, columns: usize, more: fn(Var) -> Expr) -> ModelRepr {
        let mut m = Model::new();
        let x: Vec<Var> = (0..columns)
            .map(|_| m.add_var(VarType::Continuous, -1.0, 1.0).unwrap())
            .collect();
        let square = |i: usize| -> Expr {
            let term = |(j, x): (usize, &Var)| ((i * 7 + j * 3) % 11 + 1) as f64 * *x;
            let sum: Expr = x.iter().enumerate().map(term).sum();
            sum.pow(2.0)
        };
        let all: Expr = (0..rows).map(square).sum();
        m.set_objective(ObjectiveSense::Minimize, all + more(x[0]))
            .unwrap();
        crate::kept::Kept::of(&m, None).split().0
    }

    fn plain(j: usize) -> Poly {
        Poly::line(j, BigRational::one(), BigRational::zero())
    }

    #[test]
    fn a_reading_ends_at_the_deadline_of_the_solve() {
        let model = squares(4, 40, |x| 1.0 * x);
        let read = || Poly::of(&model, model.objective, &plain);
        let whole = read().expect("a polynomial");
        assert_eq!(whole.0.len(), 40 * 41 / 2 + 1);
        let now = Instant::now();
        {
            let _outer = until(Some(now));
            assert!(read().is_none());
            // A later deadline inside does not give more time, and none does not either.
            let _later = until(now.checked_add(Duration::from_secs(60)));
            let _none = until(None);
            assert!(read().is_none());
        }
        assert_eq!(read().expect("the deadline is gone").0, whole.0);
    }

    #[test]
    fn bodies_read_with_one_work_share_the_limit() {
        // Two sums in one square, a product of 40,000 pairs: 50 of them are the limit.
        let model = squares(1, 200, |x| 0.0 * x);
        let read = |work: &mut usize| Poly::within(&model, model.objective, &plain, work);
        let mut work = 0;
        assert!(read(&mut work).is_some());
        let one = work;
        assert!(one >= 40_000 && !spent(work));
        let (mut work, mut times) = (0, 0);
        while read(&mut work).is_some() {
            times += 1;
        }
        assert!(spent(work));
        assert_eq!(times, MAX_WORK / one);
    }

    #[test]
    fn a_function_in_a_sum_shows_before_the_rest_is_multiplied_out() {
        let model = squares(4, 40, |x| x.sin());
        let mut work = 0;
        assert!(Poly::within(&model, model.objective, &plain, &mut work).is_none());
        assert_eq!(work, 0);
    }

    #[test]
    fn what_no_box_makes_convex() {
        let inf = f64::INFINITY;
        let vars = |m: &mut Model| -> Vec<Var> {
            let bounds = [(0.0, 1.0), (0.0, 1.0), (-inf, inf), (2.0, 2.0)];
            let mut add = |b: (f64, f64)| m.add_var(VarType::Continuous, b.0, b.1).unwrap();
            bounds.map(&mut add).to_vec()
        };
        let says = |m: &Model| plainly_nonconvex(&crate::kept::Kept::of(m, None).split().0, None);
        type Row = fn(&[Var]) -> crate::Expr;
        let objectives: [(Row, bool); 5] = [
            (|x| 1.0 * x[0] * x[1], true),
            (|x| x[0].pow(2.0) + x[0] * x[1], true),
            // Convex, and one that only looks like a product.
            (|x| x[0].pow(2.0) + x[0] * x[1] + x[1].pow(2.0), false),
            (|x| 1.0 * x[0] * x[3], false),
            (|x| (x[0] + x[1]).pow(2.0) - 2.0 * x[0] * x[1], false),
        ];
        for (k, (f, answer)) in objectives.into_iter().enumerate() {
            let mut m = Model::new();
            let x = vars(&mut m);
            m.set_objective(ObjectiveSense::Minimize, f(&x)).unwrap();
            assert_eq!(says(&m), answer, "objective {k}");
        }
        let rows: [(Row, bool); 3] = [
            (|x| x[2] - x[0] * x[1], true),
            (|x| 1.0 * x[0] * x[1] - 0.5, false),
            // `t` is in a product itself.
            (|x| x[2] * x[0] - 1.0, false),
        ];
        for (k, (f, answer)) in rows.into_iter().enumerate() {
            let mut m = Model::new();
            let x = vars(&mut m);
            m.set_objective(ObjectiveSense::Minimize, x[2] + x[0])
                .unwrap();
            m.add_constraint(0.0, f(&x), inf).unwrap();
            assert_eq!(says(&m), answer, "row {k}");
        }
    }
}
