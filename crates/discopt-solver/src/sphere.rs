//! Points on a sphere that keep apart, or repel each other, by polynomials that are positive on it.
//!
//! Let `x_1 .. x_N` be unit vectors in `n` dimensions. For each Gegenbauer polynomial `G_k` of that
//! dimension, with `G_k(1) = 1`, the sum of `G_k(x_i . x_j)` over all pairs, equal ones among them, is
//! at least 0 (Schoenberg 1942), and for `G_0 = 1` it is `N^2`. So take any
//! `f = f_0 + f_1 G_1 + .. + f_K G_K` with `f_1 .. f_K` at least 0. Then
//!
//! ```text
//! N^2 f_0  <=  sum over all pairs of f(x_i . x_j)  =  N f(1) + 2 * (the sum over i < j)
//! ```
//!
//! 1. *Repelling points*: if `f(t) <= h(t)` for all `t` in `[-1, 1)`, the energy, the sum of
//!    `h(x_i . x_j)` over `i < j`, is at least `(N^2 f_0 - N f(1)) / 2` (Yudin 1992).
//! 2. *Points far apart*: if `f_0 = 1` and `f(t) <= 0` for all `t` in `[-1, s]`, and if `f(1) < N`, then
//!    some two of the points have a cosine above `s` (Delsarte, Goethals and Seidel 1977).
//!
//! The best `f` is a linear program with a few dozen rows, whatever `N` is. For 1. that is the whole
//! bound, and for 2. it is solved for one `s` after another. A relaxation of the products cannot see
//! any of this: it has each pair of points by itself, and two points alone are never in each other's
//! way. A tree has all rotations and all orders of the points to go through.
//!
//! For some arrangements the bound is the value: the simplex, the cross polytope, and the 12 corners
//! of the icosahedron among them. For others a gap stays that more terms do not close.
//!
//! What the linear program says is not trusted. It has `f` at some angles only, and to its tolerance.
//! So the `f_k` are taken as they come, with 0 for those below it, and `f - h` is bounded from above on
//! all of the range ([`over`]). By Bernstein's inequality the second derivative of `G_k(cos a)` is at most
//! `k^2`, so between two angles that are close it is the line between its values, and little more.

use crate::linear::gap_closed;
use crate::poly::{exact, Poly};
use crate::{PounceLocal, Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{LocalSolver, SolveMethod};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{
    BinOp, ConstraintSense, ExprId, ExprNode, MathFunc, ModelRepr, ObjectiveSense, UnOp, VarType,
};
use discopt_core::lp::simplex::{solve_lp_cols, LpStatus, SimplexOptions, SparseCols};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::time::Duration;

/// Fewer points than this are left to the tree.
const LEAST: usize = 3;
/// The degrees that are tried, until one gains no more than `WORTH` of the value.
const DEGREES: [usize; 7] = [6, 10, 16, 24, 36, 54, 80];
const WORTH: f64 = 1e-6;
/// Angles for each degree that the linear program has first, and the rounds in which it gets those
/// that it missed.
const ANGLES: usize = 24;
const ROUNDS: usize = 8;
/// Parts of the range for each term of `f` in which `f - h` is bounded, and how often one is halved.
const PARTS: usize = 16;
const DEPTH: usize = 20;
/// Part of the number of points that a polynomial has to stay below to show that there are fewer.
const SURE: f64 = 1.0 - 1e-12;
/// Halvings of the range of the cosine.
const HALVINGS: usize = 40;
/// Local solves for a point, and the part of the time for all of this.
const STARTS: usize = 40;
const SHARE: u32 = 3;

/// The columns of a model as points on a sphere about 0.
struct Points {
    /// The square of its radius.
    square: BigRational,
    /// The point of each column.
    of: Vec<Option<usize>>,
    /// The columns of each point, in the same order of the axes for all.
    columns: Vec<Vec<usize>>,
}

/// `dot * (x_i . x_j) + rest`, where `rest` has no column of a point.
struct Pair {
    points: (usize, usize),
    /// The columns that are multiplied, those of the first point first.
    axes: Vec<(usize, usize)>,
    dot: BigRational,
    rest: Poly,
}

impl Points {
    /// The equations of `model`, if each is such a sphere.
    fn of(model: &ModelRepr) -> Option<Points> {
        let plain =
            |v: &discopt_core::expr::VarInfo| v.size == 1 && v.var_type == VarType::Continuous;
        let equal = |c: &&discopt_core::expr::ConstraintRepr| c.sense == ConstraintSense::Eq;
        let many = model.constraints.iter().filter(equal).count();
        if many < LEAST || many * 2 > model.n_vars || !model.variables.iter().all(plain) {
            return None;
        }
        let mut out = Points {
            square: BigRational::zero(),
            of: vec![None; model.n_vars],
            columns: Vec::with_capacity(many),
        };
        for c in model.constraints.iter().filter(equal) {
            let p = read(model, c.body)?.plus(Poly::constant(exact(c.rhs)?), &-BigRational::one());
            let (mut columns, mut factor, mut number) = (Vec::new(), None, BigRational::zero());
            for (m, a) in &p.0 {
                match m[..] {
                    [] => number = a.clone(),
                    [(j, 2)] if *factor.get_or_insert(a) == a => columns.push(j),
                    _ => return None,
                }
            }
            let square = -number / factor?;
            if out.columns.is_empty() {
                out.square = square;
            } else if square != out.square || columns.len() != out.columns[0].len() {
                return None;
            }
            for &j in &columns {
                if out.of[j].replace(out.columns.len()).is_some() {
                    return None;
                }
            }
            out.columns.push(columns);
        }
        (out.square.is_positive() && out.columns[0].len() >= 2).then_some(out)
    }

    /// `p` by the cosine of a pair of points: their squares are numbers.
    fn pair(&self, p: &Poly) -> Option<Pair> {
        let (mut axes, mut dot, mut rest) = (Vec::new(), None, Poly::default());
        let mut squares: BTreeMap<usize, (usize, &BigRational)> = BTreeMap::new();
        for (m, a) in &p.0 {
            match m[..] {
                [(i, 1), (j, 1)] => {
                    if *dot.get_or_insert(a) != a {
                        return None;
                    }
                    axes.push((i, j));
                }
                [(j, 2)] => {
                    let of = squares.entry(self.of[j]?).or_insert((0, a));
                    if of.1 != a {
                        return None;
                    }
                    of.0 += 1;
                }
                [] => rest.add(m.clone(), a.clone()),
                [(j, 1)] if self.of[j].is_none() => rest.add(m.clone(), a.clone()),
                _ => return None,
            }
        }
        let n = self.columns[0].len();
        for (many, a) in squares.values() {
            if *many != n {
                return None;
            }
            rest.add(Vec::new(), *a * &self.square);
        }
        let first = *axes.first()?;
        let points = (self.of[first.0]?, self.of[first.1]?);
        for (i, j) in &mut axes {
            if (self.of[*i]?, self.of[*j]?) == (points.1, points.0) {
                std::mem::swap(i, j);
            }
            if (self.of[*i]?, self.of[*j]?) != points {
                return None;
            }
        }
        (points.0 != points.1 && axes.len() == n).then(|| Pair {
            points,
            axes,
            dot: dot.expect("there are products").clone(),
            rest,
        })
    }

    /// Whether each two points are a pair, and all of them by the same axes. `pairs` has one for
    /// each two at most.
    fn all(&mut self, pairs: &[Pair]) -> bool {
        let many = self.columns.len();
        if pairs.len() != many * (many - 1) / 2 {
            return false;
        }
        // The first point names the axes.
        let mut axis = vec![usize::MAX; self.of.len()];
        let name = |axis: &mut Vec<usize>, p: &Pair| {
            for &(i, j) in &p.axes {
                let (i, j) = if p.points.0 == 0 { (i, j) } else { (j, i) };
                axis[j] = axis[i];
            }
        };
        for (d, &j) in self.columns[0].iter().enumerate() {
            axis[j] = d;
        }
        for p in pairs.iter().filter(|p| p.points.0 == 0 || p.points.1 == 0) {
            name(&mut axis, p);
        }
        for c in &mut self.columns {
            c.sort_by_key(|&j| axis[j]);
        }
        (pairs.iter().flat_map(|p| &p.axes))
            .all(|&(i, j)| axis[i] == axis[j] && axis[i] != usize::MAX)
    }
}

fn read(model: &ModelRepr, body: ExprId) -> Option<Poly> {
    Poly::of(model, body, &|j| {
        Poly::line(j, BigRational::one(), BigRational::zero())
    })
}

/// What a model asks of its points.
enum Asked {
    /// The best `z`: all pairs have `x_i . x_j <= at + slope z`, and the objective is `factor z + number`.
    Apart {
        at: f64,
        slope: f64,
        factor: f64,
        number: f64,
        z: usize,
    },
    /// The least sum of `factor (1 - x_i . x_j / square)^power` over all pairs, and `number`.
    Energy {
        factor: f64,
        power: f64,
        number: f64,
    },
}

/// `a / b` as a number, and so that it does not change by what it is rounded.
fn ratio(a: &BigRational, b: &BigRational) -> Option<f64> {
    (a / b).to_f64().filter(|v| v.is_finite())
}

impl Asked {
    fn of(model: &ModelRepr, points: &mut Points) -> Option<Asked> {
        Asked::apart(model, points).or_else(|| Asked::energy(model, points))
    }

    fn apart(model: &ModelRepr, points: &mut Points) -> Option<Asked> {
        let goal = read(model, model.objective)?;
        let (mut z, mut number) = (None, BigRational::zero());
        for (m, a) in &goal.0 {
            match m[..] {
                [] => number = a.clone(),
                [(j, 1)] if z.is_none() && points.of[j].is_none() => z = Some((j, a.clone())),
                _ => return None,
            }
        }
        let (z, factor) = z?;
        // The rows that say the same of their pairs as the first one does. What others say is left
        // out, which can only make the bound worse.
        let (mut all, mut said, mut seen) = (Vec::new(), None, HashMap::new());
        for c in model
            .constraints
            .iter()
            .filter(|c| c.sense != ConstraintSense::Eq)
        {
            let p = read(model, c.body)?.plus(Poly::constant(exact(c.rhs)?), &-BigRational::one());
            let Some(pair) = points.pair(&p) else {
                continue;
            };
            let up = (c.sense == ConstraintSense::Le) == pair.dot.is_positive();
            if !up
                || pair
                    .rest
                    .0
                    .keys()
                    .any(|m| !m.is_empty() && m[..] != [(z, 1)])
            {
                continue;
            }
            let of = |m: &[(usize, u32)]| -> BigRational {
                let a = pair
                    .rest
                    .0
                    .get(m)
                    .cloned()
                    .unwrap_or_else(BigRational::zero);
                -a / &pair.dot
            };
            let this = (of(&[]), of(&[(z, 1)]));
            let two = (
                pair.points.0.min(pair.points.1),
                pair.points.0.max(pair.points.1),
            );
            if *said.get_or_insert_with(|| this.clone()) == this && seen.insert(two, ()).is_none() {
                all.push(pair);
            }
        }
        let (at, slope) = said?;
        let better = (model.objective_sense == ObjectiveSense::Maximize) == factor.is_positive();
        if !points.all(&all) || slope.is_zero() || slope.is_positive() == better {
            return None;
        }
        Some(Asked::Apart {
            at: at.to_f64()?,
            slope: slope.to_f64()?,
            factor: factor.to_f64()?,
            number: number.to_f64()?,
            z,
        })
    }

    fn energy(model: &ModelRepr, points: &mut Points) -> Option<Asked> {
        let mut terms = Vec::new();
        let mut number = 0.0;
        addends(model, model.objective, 1.0, &mut terms, &mut number)?;
        let many = points.columns.len();
        if terms.len() != many * (many - 1) / 2 {
            return None;
        }
        let (mut all, mut same, mut seen) = (Vec::new(), None, HashMap::new());
        for t in terms {
            let pair = points.pair(&read(model, t.base)?)?;
            // `base = -dot square (1 - cos)`, which is 0 where the points meet.
            let whole = &pair.dot * &points.square;
            let number = pair.rest.as_constant()?;
            if !pair.dot.is_negative() || number != -whole.clone() {
                return None;
            }
            let this = (t.factor.to_bits(), t.power.to_bits(), whole);
            let two = (
                pair.points.0.min(pair.points.1),
                pair.points.0.max(pair.points.1),
            );
            if *same.get_or_insert_with(|| this.clone()) != this || seen.insert(two, ()).is_some() {
                return None;
            }
            all.push(pair);
        }
        let (factor, power, whole) = same?;
        let (factor, power) = (f64::from_bits(factor), f64::from_bits(power));
        let repels = match model.objective_sense {
            ObjectiveSense::Minimize => factor > 0.0,
            ObjectiveSense::Maximize => factor < 0.0,
        };
        let factor = factor * ratio(&-whole, &BigRational::one())?.powf(power);
        (points.all(&all) && repels && power < 0.0 && factor.is_finite()).then_some(Asked::Energy {
            factor,
            power,
            number,
        })
    }
}

/// `factor base^power`.
struct Power {
    factor: f64,
    base: ExprId,
    power: f64,
}

/// The sum `times * id` by its terms.
fn addends(
    model: &ModelRepr,
    id: ExprId,
    times: f64,
    out: &mut Vec<Power>,
    number: &mut f64,
) -> Option<()> {
    let mut open = vec![(id, times)];
    while let Some((id, times)) = open.pop() {
        match model.arena.get(id) {
            ExprNode::Constant(v) => *number += times * v,
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => open.push((*operand, -times)),
            ExprNode::BinaryOp {
                op: BinOp::Add,
                left,
                right,
            } => {
                open.extend([(*right, times), (*left, times)]);
            }
            ExprNode::BinaryOp {
                op: BinOp::Sub,
                left,
                right,
            } => {
                open.extend([(*right, -times), (*left, times)]);
            }
            ExprNode::SumOver { terms } => open.extend(terms.iter().rev().map(|&t| (t, times))),
            _ => {
                let p = power(model, id)?;
                out.push(Power {
                    factor: times * p.factor,
                    ..p
                });
            }
        }
    }
    Some(())
}

/// `id` as a number times a power of a sum.
fn power(model: &ModelRepr, id: ExprId) -> Option<Power> {
    let constant = |id: ExprId| match model.arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        _ => None,
    };
    match model.arena.get(id) {
        ExprNode::BinaryOp {
            op: BinOp::Mul,
            left,
            right,
        } => {
            let (by, of) = match (constant(*left), constant(*right)) {
                (Some(by), None) => (by, *right),
                (None, Some(by)) => (by, *left),
                _ => return None,
            };
            let p = power(model, of)?;
            Some(Power {
                factor: by * p.factor,
                ..p
            })
        }
        ExprNode::BinaryOp {
            op: BinOp::Div,
            left,
            right,
        } => match (constant(*left), constant(*right)) {
            (Some(by), None) => {
                let p = power(model, *right)?;
                Some(Power {
                    factor: by / p.factor,
                    power: -p.power,
                    ..p
                })
            }
            (None, Some(by)) => {
                let p = power(model, *left)?;
                Some(Power {
                    factor: p.factor / by,
                    ..p
                })
            }
            _ => None,
        },
        ExprNode::BinaryOp {
            op: BinOp::Pow,
            left,
            right,
        } => {
            let to = constant(*right)?;
            match power(model, *left) {
                // `(a b^c)^d` is `a^d b^(c d)` where `a` and `b` are not negative.
                Some(p) if p.factor > 0.0 && p.power != 1.0 => Some(Power {
                    factor: p.factor.powf(to),
                    power: p.power * to,
                    ..p
                }),
                _ => Some(Power {
                    factor: 1.0,
                    base: *left,
                    power: to,
                }),
            }
        }
        ExprNode::FunctionCall {
            func: MathFunc::Sqrt,
            args,
        } => match args[..] {
            [of] => Some(Power {
                factor: 1.0,
                base: of,
                power: 0.5,
            }),
            _ => None,
        },
        ExprNode::UnaryOp {
            op: UnOp::Neg,
            operand,
        } => {
            let p = power(model, *operand)?;
            Some(Power {
                factor: -p.factor,
                ..p
            })
        }
        ExprNode::BinaryOp {
            op: BinOp::Add | BinOp::Sub,
            ..
        }
        | ExprNode::SumOver { .. } => Some(Power {
            factor: 1.0,
            base: id,
            power: 1.0,
        }),
        _ => None,
    }
}

/// `G_0 .. G_K` of dimension `n` at the cosine `t`.
fn gegenbauer(n: usize, t: f64, out: &mut [f64]) {
    out[0] = 1.0;
    if out.len() > 1 {
        out[1] = t;
    }
    for k in 1..out.len() - 1 {
        let (k_, n_) = (k as f64, n as f64);
        out[k + 1] = ((2.0 * k_ + n_ - 2.0) * t * out[k] - k_ * out[k - 1]) / (k_ + n_ - 2.0);
    }
}

/// What `f` has to stay below, by the angle.
#[derive(Clone, Copy)]
enum Limit {
    /// 0, from this angle on.
    Zero(f64),
    /// `factor (1 - cos)^power`, with a power below 0: it falls with the angle, and it is convex, as
    /// the logarithm of `1 - cos a = 2 sin(a/2)^2` is concave.
    Power(f64, f64),
}

impl Limit {
    fn from(self) -> f64 {
        match self {
            Limit::Zero(from) => from,
            Limit::Power(..) => 0.0,
        }
    }
    /// The value at an angle above 0, and how it changes there.
    fn at(self, angle: f64) -> (f64, f64) {
        match self {
            Limit::Zero(_) => (0.0, 0.0),
            Limit::Power(factor, power) => {
                let half = (0.5 * angle).sin();
                let value = factor * (2.0 * half * half).powf(power);
                (value, value * power * (0.5 * angle).cos() / half)
            }
        }
    }
}

/// The most of `f - limit` from where the limit begins to the angle pi, rounded up, and angles at which
/// it is above 0, one in each part of the range.
///
/// Where the line between two values and what it can miss are not below 0, nor below what is there
/// at some angle, the part is halved.
fn over(n: usize, f: &[f64], limit: Limit) -> (f64, Vec<f64>) {
    let (from, size) = (limit.from(), f.iter().map(|a| a.abs()).sum::<f64>());
    let bent: f64 = (f.iter().enumerate())
        .map(|(k, a)| a.abs() * (k * k) as f64)
        .sum();
    let rounded = 1e-14 * size * (f.len() * f.len()) as f64;
    let mut g = vec![0.0; f.len()];
    let mut value = |angle: f64| -> f64 {
        gegenbauer(n, angle.cos(), &mut g);
        g.iter().zip(f).map(|(g, a)| g * a).sum()
    };
    let parts = PARTS * f.len();
    let at = |k: usize| from + (PI - from) * k as f64 / parts as f64;
    // There is no more at an angle of 0, where a limit has no end.
    let above = |angle: f64, value: f64| match angle > 0.0 {
        true => value - limit.at(angle).0,
        false => f64::NEG_INFINITY,
    };
    let values: Vec<f64> = (0..=parts).map(|k| value(at(k))).collect();
    let mut seen = (values.iter().enumerate()).fold(0f64, |m, (k, &v)| m.max(above(at(k), v)));
    let (mut most, mut angles) = (f64::NEG_INFINITY, Vec::new());
    for k in 0..parts {
        let mut top = (0.0, 0.0);
        let mut open = vec![((at(k), values[k]), (at(k + 1), values[k + 1]), DEPTH)];
        while let Some((a, b, depth)) = open.pop() {
            let width = b.0 - a.0;
            // A tangent of the limit is below it, and so is its value at the far end.
            let middle = 0.5 * (a.0 + b.0);
            let (l, slope) = limit.at(middle);
            let fall = 0.5 * width * slope;
            let by_tangent = (a.1 - (l - fall)).max(b.1 - (l + fall));
            let by_end = a.1.max(b.1) - limit.at(b.0).0;
            let here = by_tangent.min(by_end) + bent * width * width / 8.0 + rounded;
            if here <= seen + rounded || depth == 0 {
                most = most.max(here);
                continue;
            }
            let v = value(middle);
            let miss = above(middle, v);
            if miss > top.1 {
                top = (middle, miss);
            }
            seen = seen.max(miss);
            open.extend([((middle, v), b, depth - 1), (a, (middle, v), depth - 1)]);
        }
        if top.1 > 0.0 {
            angles.push(top.0);
        }
    }
    (most, angles)
}

/// A polynomial by its coefficients, and the most by which it is above its limit.
struct Found {
    f: Vec<f64>,
    over: f64,
}

/// The best `f` of degree `degree` for `many` points: for an energy the one with the most
/// `many f_0 - f(1)`, and below 0 the one with `f_0 = 1` and the least `f(1)`. `missed` has the angles
/// at which the last ones were too high.
fn best(
    (n, many, degree): (usize, usize, usize),
    limit: Limit,
    missed: &mut Vec<f64>,
    deadline: Option<Instant>,
) -> Option<Found> {
    let (from, first) = (limit.from(), ANGLES * degree);
    let mut angles: Vec<f64> = match limit {
        Limit::Zero(_) => (0..=first)
            .map(|k| from + (PI - from) * k as f64 / first as f64)
            .collect(),
        // Closer than a tenth of what they would have on average no two points will be.
        Limit::Power(..) => {
            let near = 0.1 * (many as f64).powf(-1.0 / (n - 1) as f64);
            (0..=first)
                .map(|k| near + (PI - near) * k as f64 / first as f64)
                .collect()
        }
    };
    angles.extend(missed.iter().filter(|a| **a > from));
    let energy = matches!(limit, Limit::Power(..));
    let rows = degree + usize::from(energy);
    let mut out: Option<Found> = None;
    for _ in 0..ROUNDS {
        // The dual: how many neighbours a point has at each angle, on average. The row of `G_k` is
        // `1 + sum_a d_a G_k(cos a) >= 0`, and an energy has `many - 1` neighbours in all.
        let columns = angles.len() + degree;
        let (mut ptr, mut index, mut value) = (vec![0], Vec::new(), Vec::new());
        let mut g = vec![0.0; degree + 1];
        let mut c = vec![0.0; columns];
        for (j, &a) in angles.iter().enumerate() {
            gegenbauer(n, a.cos(), &mut g);
            for k in 1..=degree {
                index.push(k - 1);
                value.push(-g[k]);
            }
            if energy {
                index.push(degree);
                value.push(1.0);
            }
            ptr.push(index.len());
            c[j] = if energy { limit.at(a).0 } else { -1.0 };
        }
        for k in 0..degree {
            index.push(k);
            value.push(1.0);
            ptr.push(index.len());
        }
        let mut b = vec![1.0; rows];
        if energy {
            b[degree] = (many - 1) as f64;
        }
        let opts = SimplexOptions {
            deadline,
            ..SimplexOptions::default()
        };
        let a = SparseCols::from_csc(ptr, index, value);
        let (l, u) = (vec![0.0; columns], vec![1e20; columns]);
        let s = solve_lp_cols(a, rows, columns, &c, &l, &u, &b, &opts);
        if s.status == LpStatus::Unbounded {
            // At these angles there is no such `f`.
            let (f, over) = (vec![1.0], 1.0);
            return Some(Found { f, over });
        }
        if s.status != LpStatus::Optimal || s.dual.len() != rows {
            return out;
        }
        let mut f = vec![if energy { s.dual[degree] } else { 1.0 }];
        f.extend(s.dual[..degree].iter().map(|y| (-y).max(0.0)));
        // No `f` has less at 1 that is below 0 at these angles alone.
        let none = !energy && f.iter().sum::<f64>() > many as f64;
        let (most, peaks) = over(n, &f, limit);
        let size = f.iter().map(|a| a.abs()).sum::<f64>();
        let now = Found { f, over: most };
        let worth = now.worth(many, energy);
        if out.as_ref().is_none_or(|o| worth > o.worth(many, energy)) {
            out = Some(now);
        }
        let shown = !energy && -worth < many as f64 * SURE;
        if none || shown || most <= 1e-10 * size || clock::over(deadline) {
            break;
        }
        angles.extend(&peaks);
        missed.extend(peaks);
        let old = missed.len().saturating_sub(first);
        missed.drain(..old);
    }
    out
}

impl Found {
    /// What it shows with the constant `f_0` lowered until it is below its limit: for an energy the
    /// average that a point has, and for points apart a number of them that is too many, negated.
    fn worth(&self, many: usize, energy: bool) -> f64 {
        let (zero, one) = (
            self.f[0] - self.over,
            self.f.iter().sum::<f64>() - self.over,
        );
        let less =
            1e-14 * (self.f.len() * many) as f64 * self.f.iter().map(|a| a.abs()).sum::<f64>();
        if energy {
            0.5 * (many as f64 * zero - one - less)
        } else if zero > 0.0 {
            -(one + less) / zero
        } else {
            f64::NEG_INFINITY
        }
    }
}

/// A cosine that some two of `many` points have to pass.
fn cosine(n: usize, many: usize, degree: usize, deadline: Option<Instant>) -> Option<f64> {
    let (count, mut missed) = (many as f64, Vec::new());
    let mut too_many = |s: f64| -> Option<bool> {
        let found = best(
            (n, many, degree),
            Limit::Zero(s.acos()),
            &mut missed,
            deadline,
        )?;
        Some(-found.worth(many, false) < count * SURE)
    };
    // The sum of all `x_i . x_j` is not negative, so the average of the cosines is at least this.
    let (mut shown, mut open) = (-1.0 / (count - 1.0), 1.0 - 1e-6);
    for _ in 0..HALVINGS {
        if open - shown < 1e-8 || clock::over(deadline) {
            break;
        }
        let s = 0.5 * (shown + open);
        match too_many(s) {
            Some(true) => shown = s,
            Some(false) => open = s,
            None => break,
        }
    }
    Some(shown)
}

/// A bound for `model`, and the degree of its polynomial.
fn bound(points: &Points, asked: &Asked, deadline: Option<Instant>) -> Option<(f64, usize)> {
    let (n, many) = (points.columns[0].len(), points.columns.len());
    let mut last: Option<(f64, usize)> = None;
    for degree in DEGREES {
        let now = match *asked {
            Asked::Apart {
                at,
                slope,
                factor,
                number,
                ..
            } => {
                let s = cosine(n, many, degree, deadline)? - 1e-14;
                // Some pair has `square s < x_i . x_j <= at + slope z`.
                let z = (points.square.to_f64()? * s - at) / slope;
                factor * z + number
            }
            Asked::Energy {
                factor,
                power,
                number,
            } => {
                let found = best(
                    (n, many, degree),
                    Limit::Power(factor.abs(), power),
                    &mut Vec::new(),
                    deadline,
                );
                let Some(found) = found else { break };
                factor.signum() * many as f64 * found.worth(many, true) + number
            }
        };
        // The best of them all: each is a bound.
        let (up, gain) = match (last, asked) {
            (None, _) => (true, f64::INFINITY),
            (Some((v, _)), Asked::Apart { factor, slope, .. }) => {
                let gain = if (*factor > 0.0) == (*slope < 0.0) {
                    v - now
                } else {
                    now - v
                };
                (gain > 0.0, gain)
            }
            (Some((v, _)), Asked::Energy { factor, .. }) => {
                let gain = factor.signum() * (now - v);
                (gain > 0.0, gain)
            }
        };
        if up {
            last = Some((now, degree));
        }
        if gain <= WORTH * now.abs() || clock::over(deadline) {
            break;
        }
    }
    last
}

/// SplitMix64 (Steele, Lea and Flood 2014).
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Points anywhere on the sphere, and `z` as good as the closest two allow.
fn anywhere(model: &ModelRepr, points: &Points, asked: &Asked, r: &mut Rng) -> Vec<f64> {
    let mut x: Vec<f64> = (model.variables.iter())
        .map(|v| 0f64.max(v.lb[0]).min(v.ub[0]))
        .collect();
    let radius = points.square.to_f64().unwrap_or(1.0).sqrt();
    for c in &points.columns {
        loop {
            let at: Vec<f64> = c.iter().map(|_| 2.0 * r.unit() - 1.0).collect();
            let size = at.iter().map(|v| v * v).sum::<f64>().sqrt();
            if (0.1..=1.0).contains(&size) {
                c.iter()
                    .zip(&at)
                    .for_each(|(&j, v)| x[j] = radius * v / size);
                break;
            }
        }
    }
    if let Asked::Apart { at, slope, z, .. } = *asked {
        let dot =
            |a: &[usize], b: &[usize]| a.iter().zip(b).map(|(&i, &j)| x[i] * x[j]).sum::<f64>();
        let closest = (points.columns.iter().enumerate())
            .flat_map(|(i, a)| points.columns[..i].iter().map(move |b| (a, b)))
            .fold(f64::NEG_INFINITY, |m, (a, b)| m.max(dot(a, b)));
        x[z] = ((closest - at) / slope).clamp(model.variables[z].lb[0], model.variables[z].ub[0]);
    }
    x
}

/// `model` by a polynomial, and by local solves for a point; `None` where it is of another kind. The
/// status is `Unresolved` where a gap is left, and the bound holds.
pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.sphere || hooked {
        return None;
    }
    let started = Instant::now();
    let time = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let deadline = time.and_then(|t| started.checked_add(t));
    let (points, asked) = {
        let _until = crate::poly::until(deadline);
        let mut points = Points::of(model)?;
        let asked = Asked::of(model, &mut points)?;
        (points, asked)
    };
    let _part = within("points on a sphere");
    // Half of the time is for a point.
    let half = time.and_then(|t| started.checked_add(t / 2));
    let (value, degree) = bound(&points, &asked, half)?;
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    out.bound = Some(value);
    let mut local = PounceLocal::new(model).ok()?;
    local = local.with_options(&crate::briefly(opts)).ok()?;
    let mut check = PointCheck::new(model).ok()?;
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let ends = |end: fn(&discopt_core::expr::VarInfo) -> f64| -> Vec<f64> {
        model.variables.iter().map(end).collect()
    };
    let (lo, hi) = (ends(|v| v.lb[0]), ends(|v| v.ub[0]));
    let closed = |v: Option<f64>| v.is_some_and(|v| gap_closed(sign * v, sign * value, opts));
    let mut r = Rng(1);
    for _ in 0..STARTS {
        if closed(out.objective) || clock::over(deadline) {
            break;
        }
        let from = anywhere(model, &points, &asked, &mut r);
        let left = time.map_or(Duration::MAX, |t| t.saturating_sub(started.elapsed()));
        out.local_calls += 1;
        let Some((x, _)) = local.solve_dual(&from, &lo, &hi, left) else {
            continue;
        };
        let Ok(point) = check.check(&x) else { continue };
        if out
            .objective
            .is_none_or(|v| sign * point.objective < sign * v)
        {
            (out.x, out.objective) = (Some(point.x), Some(point.objective));
            out.solutions += 1;
        }
    }
    if closed(out.objective) {
        out.status = SolveStatus::Optimal;
    }
    out.local_iterations = local.iterations();
    if let Some(log) = &opts.log {
        log.line(&format!(
            "{} points on a sphere in {} dimensions, a polynomial of degree {degree}: bound {}, point {}",
            points.columns.len(),
            points.columns[0].len(),
            crate::shown(out.bound),
            crate::shown(out.objective),
        ));
    }
    Some(out)
}

#[cfg(test)]
#[path = "sphere_tests.rs"]
mod tests;
