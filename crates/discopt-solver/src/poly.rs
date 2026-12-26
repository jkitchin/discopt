//! Bodies of a model as polynomials with exact coefficients.

use discopt_core::expr::{BinOp, ExprId, ExprNode, ModelRepr, UnOp, VarType};
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::HashMap;

/// A bound from here on is none.
const INF: f64 = 1e20;
/// Work on one body, in products of monomials.
const MAX_WORK: usize = 2_000_000;
/// Largest exponent that is written out.
const MAX_POWER: f64 = 16.0;

/// Variables with their exponents, by column.
pub(crate) type Monomial = Vec<(usize, u32)>;

/// A sum of monomials, none with coefficient 0.
#[derive(Clone, Debug, Default)]
pub(crate) struct Poly(pub(crate) HashMap<Monomial, BigRational>);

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
        use std::collections::hash_map::Entry;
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
        *work += self.0.len() * other.0.len();
        if *work > MAX_WORK {
            return None;
        }
        let mut out = Poly::default();
        for (a, x) in &self.0 {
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
        let arena = &model.arena;
        let mut done: HashMap<usize, Poly> = HashMap::new();
        let mut stack = vec![(root, false)];
        let mut work = 0;
        while let Some((id, ready)) = stack.pop() {
            if done.contains_key(&id.0) {
                continue;
            }
            let node = arena.get(id);
            if !ready {
                stack.push((id, true));
                match node {
                    ExprNode::Constant(_) | ExprNode::Variable { .. } => {}
                    ExprNode::BinaryOp { left, right, .. } => {
                        stack.extend([(*left, false), (*right, false)]);
                    }
                    ExprNode::UnaryOp { operand, .. } => stack.push((*operand, false)),
                    ExprNode::SumOver { terms } => {
                        stack.extend(terms.iter().map(|&t| (t, false)));
                    }
                    _ => return None,
                }
                continue;
            }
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
                        work += of(t).0.len();
                        sum = sum.plus(of(t).clone(), &one);
                    }
                    sum
                }
                ExprNode::BinaryOp { op, left, right } => {
                    let (a, b) = (of(left), of(right));
                    match op {
                        BinOp::Add => a.clone().plus(b.clone(), &one),
                        BinOp::Sub => a.clone().plus(b.clone(), &-one),
                        BinOp::Mul => a.times(b, &mut work)?,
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
                                out = out.times(a, &mut work)?;
                            }
                            out
                        }
                    }
                }
                _ => return None,
            };
            if work > MAX_WORK {
                return None;
            }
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
/// It takes one reading of the model, and `false` says nothing.
pub fn plainly_nonconvex(model: &ModelRepr) -> bool {
    if model.variables.iter().any(|v| v.size != 1) {
        return false;
    }
    // A fixed variable is a number.
    let leaf = |j: usize| {
        let v = &model.variables[j];
        let fixed = (v.lb[0] == v.ub[0]).then(|| exact(v.lb[0])).flatten();
        fixed.map_or_else(
            || Poly(HashMap::from([(vec![(j, 1)], BigRational::one())])),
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
mod tests {
    use super::*;
    use crate::{Model, ObjectiveSense, Var};

    #[test]
    fn what_no_box_makes_convex() {
        let inf = f64::INFINITY;
        let vars = |m: &mut Model| -> Vec<Var> {
            let bounds = [(0.0, 1.0), (0.0, 1.0), (-inf, inf), (2.0, 2.0)];
            let mut add = |b: (f64, f64)| m.add_var(VarType::Continuous, b.0, b.1).unwrap();
            bounds.map(&mut add).to_vec()
        };
        let says = |m: &Model| plainly_nonconvex(&crate::kept::Kept::of(m, None).split().0);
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
