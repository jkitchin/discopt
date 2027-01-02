//! Functions of a few variables as their Taylor polynomial of degree 3 on a box, with a bound for
//! the rest.
//!
//! On the box `y = m + h t`, `t` in `[-1, 1]^n`, a [`Form`] stands for every function `f` with
//! `|f - p(t)| <= r`. Sums, products and functions of forms are forms again. What the terms of a
//! sum have of degrees 0 to 3 is added before anything is bounded, so that terms of opposite
//! weights cancel, as those of a trained surrogate do. An enclosure of each term alone has the sum of
//! all their widths (Makino and Berz 2003 on such models; Neumaier 2002 on their limits).
//!
//! Rounding is part of `r`: every sum adds a few units in the last place of the sizes of its terms.

use crate::poly::Poly;
use discopt_core::expr::{BinOp, ExprId, ExprNode, MathFunc, ModelRepr, UnOp};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive};
use std::collections::HashMap;

/// Most variables. A form of 8 has 165 coefficients.
pub(crate) const MOST: usize = 8;
/// Most parts of a program.
const PARTS: usize = 200_000;

/// Where the coefficients of each degree are, in `n` variables.
pub(crate) struct Space {
    pub(crate) n: usize,
    /// The first of degree 2, the first of degree 3, and the end.
    second: usize,
    third: usize,
    size: usize,
    /// Of `t_i t_j`, and of `t_i` times each of degree 2.
    pair: Vec<usize>,
    triple: Vec<usize>,
    /// The variables of each, by coefficient.
    of: Vec<[usize; 3]>,
}

impl Space {
    pub(crate) fn new(n: usize) -> Space {
        let mut of: Vec<[usize; 3]> = vec![[n; 3]];
        of.extend((0..n).map(|i| [i, n, n]));
        let second = of.len();
        of.extend((0..n).flat_map(|i| (i..n).map(move |j| [i, j, n])));
        let third = of.len();
        of.extend((0..n).flat_map(|i| (i..n).flat_map(move |j| (j..n).map(move |k| [i, j, k]))));
        let at: HashMap<[usize; 3], usize> = of.iter().enumerate().map(|(k, v)| (*v, k)).collect();
        let find = |mut v: [usize; 3]| {
            v.sort_unstable();
            at[&v]
        };
        let pair = (0..n * n).map(|k| find([k / n, k % n, n])).collect();
        let triple = (0..n)
            .flat_map(|i| of[second..third].iter().map(move |v| (i, v)))
            .map(|(i, v)| find([i, v[0], v[1]]))
            .collect();
        let size = of.len();
        Space {
            n,
            second,
            third,
            size,
            pair,
            triple,
            of,
        }
    }
}

/// `|f - p| <= rest` on the box. Where `rest` is infinite, nothing is known.
#[derive(Clone)]
pub(crate) struct Form {
    /// The coefficients of `p`, by degree.
    pub(crate) c: Vec<f64>,
    pub(crate) rest: f64,
    /// What of `rest` is due to each variable, about.
    pub(crate) by: [f64; MOST],
}

/// Sizes of the parts of a form by degree, from 1 on.
struct Sizes([f64; 3]);

/// The least of `g t + a t^2` for `t` in `[-1, 1]`.
fn least(g: f64, a: f64) -> f64 {
    if a > 0.0 && g.abs() < 2.0 * a {
        -g * g / (4.0 * a)
    } else {
        a - g.abs()
    }
}

impl Form {
    pub(crate) fn zero(s: &Space) -> Form {
        Form {
            c: vec![0.0; s.size],
            rest: 0.0,
            by: [0.0; MOST],
        }
    }

    fn clear(&mut self) {
        self.c.fill(0.0);
        self.rest = 0.0;
        self.by = [0.0; MOST];
    }

    fn sizes(&self, s: &Space) -> Sizes {
        let sum = |a: usize, b: usize| self.c[a..b].iter().map(|v| v.abs()).sum::<f64>();
        Sizes([
            sum(1, s.second),
            sum(s.second, s.third),
            sum(s.third, s.size),
        ])
    }

    /// A number that `sign f` is not below on the box.
    pub(crate) fn low(&self, s: &Space, sign: f64) -> f64 {
        let Sizes([_, second, third]) = self.sizes(s);
        let mut v = sign * self.c[0] - self.rest - third - second;
        for i in 0..s.n {
            let a = self.c[s.pair[i * s.n + i]];
            v += a.abs() + least(sign * self.c[1 + i], sign * a);
        }
        v
    }

    /// `sign f >= number + sign slopes t` on the box: the number.
    pub(crate) fn linear(&self, s: &Space, sign: f64) -> f64 {
        let Sizes([_, second, third]) = self.sizes(s);
        let mut v = sign * self.c[0] - self.rest - third - second;
        for i in 0..s.n {
            let a = self.c[s.pair[i * s.n + i]];
            v += a.abs() + (sign * a).min(0.0);
        }
        v
    }

    /// How much halving the side of each variable takes from what is not linear, about.
    pub(crate) fn bent(&self, s: &Space, sign: f64, times: f64, to: &mut [f64; MOST]) {
        for (c, v) in self.c[s.second..].iter().zip(&s.of[s.second..]) {
            let square = v[0] == v[1] && v[2] == s.n;
            let size = if square {
                (-sign * c).max(0.0)
            } else {
                c.abs()
            };
            for &i in v.iter().filter(|&&i| i < s.n) {
                to[i] += times * size;
            }
        }
        (to.iter_mut().zip(&self.by)).for_each(|(t, v)| *t += times * v);
    }

    /// `self + w other`.
    pub(crate) fn add(&mut self, w: f64, other: &Form, unit: f64) {
        let mut size = 0.0;
        for (c, v) in self.c.iter_mut().zip(&other.c) {
            *c += w * v;
            size += v.abs();
        }
        self.rest += w.abs() * (other.rest + unit * size);
        (self.by.iter_mut().zip(&other.by)).for_each(|(t, v)| *t += w.abs() * v);
    }

    fn add_polynomial(&mut self, s: &Space, p: &[Monomial], m: &[f64], h: &[f64], unit: f64) {
        let mut size = 0.0;
        for (a, of) in p {
            size += of
                .iter()
                .filter(|&&i| i < s.n)
                .fold(a.abs(), |v, &i| v * (m[i].abs() + h[i]));
            let [i, j, k] = *of;
            if i == s.n {
                self.c[0] += a;
            } else if j == s.n {
                self.c[0] += a * m[i];
                self.c[1 + i] += a * h[i];
            } else if k == s.n {
                self.c[0] += a * m[i] * m[j];
                self.c[1 + i] += a * h[i] * m[j];
                self.c[1 + j] += a * m[i] * h[j];
                self.c[s.pair[i * s.n + j]] += a * h[i] * h[j];
            } else {
                for which in 0..8usize {
                    let on = |b: usize| which >> b & 1 == 1;
                    let part = |b: usize, i: usize| if on(b) { h[i] } else { m[i] };
                    let mut at = [s.n; 3];
                    (at.iter_mut().zip([i, j, k]).enumerate())
                        .filter(|(b, _)| on(*b))
                        .for_each(|(_, (t, i))| *t = i);
                    at.sort_unstable();
                    let index = match at {
                        [i, _, _] if i == s.n => 0,
                        [i, j, _] if j == s.n => 1 + i,
                        [i, j, k] if k == s.n => s.pair[i * s.n + j],
                        [i, j, k] => {
                            s.triple[i * (s.third - s.second) + s.pair[j * s.n + k] - s.second]
                        }
                    };
                    self.c[index] += a * part(0, i) * part(1, j) * part(2, k);
                }
            }
        }
        self.rest += unit * size;
    }

    /// `self + w a b`.
    fn add_product(&mut self, s: &Space, w: f64, a: &Form, b: &Form, unit: f64) {
        let (x, y) = (a.c[0], b.c[0]);
        self.c[0] += w * x * y;
        for k in 1..s.size {
            self.c[k] += w * (x * b.c[k] + y * a.c[k]);
        }
        let middle = s.third - s.second;
        for i in 0..s.n {
            let (p, q) = (w * a.c[1 + i], w * b.c[1 + i]);
            for j in 0..s.n {
                self.c[s.pair[i * s.n + j]] += p * b.c[1 + j];
            }
            for (k, at) in s.triple[i * middle..(i + 1) * middle].iter().enumerate() {
                self.c[*at] += p * b.c[s.second + k] + q * a.c[s.second + k];
            }
        }
        let (Sizes(u), Sizes(v)) = (a.sizes(s), b.sizes(s));
        let (all_a, all_b) = (
            x.abs() + u.iter().sum::<f64>(),
            y.abs() + v.iter().sum::<f64>(),
        );
        let high = u[0] * v[2] + u[2] * v[0] + (u[1] + u[2]) * (v[1] + v[2]);
        let rest = all_a * b.rest + all_b * a.rest + a.rest * b.rest + high;
        self.rest += w.abs() * (rest + unit * all_a * all_b);
        // What is due to one is in proportion to where it is in the two.
        let share = |i: usize| {
            let of = |f: &Form, u: &[f64; 3]| f.c[1 + i].abs() / (u[0] + f64::MIN_POSITIVE);
            0.5 * (of(a, &u) + of(b, &v))
        };
        for i in 0..s.n {
            self.by[i] += w.abs() * (4.0 * high * share(i) + all_a * b.by[i] + all_b * a.by[i]);
        }
    }

    /// `self + w fun(of)`.
    fn add_function(&mut self, s: &Space, w: f64, fun: Fun, of: &Form, unit: f64) {
        let Sizes([a, b, c]) = of.sizes(s);
        let more = c + of.rest;
        let all = a + b + more;
        let x = of.c[0];
        let (low, high) = (of.low(s, 1.0).max(x - all), -of.low(s, -1.0).max(-x - all));
        let [f0, f1, f2, f3] = fun.at(x);
        let squares = b * b + 2.0 * (a + b) * more + more * more;
        let cubes = (all - a) * (all * all + all * a + a * a);
        let (f2, f3) = (0.5 * f2, f3 / 6.0);
        let bend =
            f2.abs() * squares + f3.abs() * cubes + fun.fourth(low, high) * all.powi(4) / 24.0;
        let rest = f1.abs() * of.rest + bend;
        let (from, to) = fun.ends(low, high);
        let half = 0.5 * (to - from);
        let share = |i: usize| of.c[1 + i].abs() / (a + f64::MIN_POSITIVE);
        // The sum of a function that moves much over the box is better known by its ends alone.
        let flat = !(rest < half);
        if flat && !half.is_finite() {
            self.rest = f64::INFINITY;
            return;
        }
        if flat {
            self.c[0] += w * 0.5 * (from + to);
            self.rest += w.abs() * (half + unit * (from.abs() + to.abs()));
            for i in 0..s.n {
                self.by[i] += w.abs() * half * share(i);
            }
            return;
        }
        self.c[0] += w * f0;
        let (w1, w2, w3) = (w * f1, w * f2, w * f3);
        for (to, v) in self.c[1..].iter_mut().zip(&of.c[1..]) {
            *to += w1 * v;
        }
        // `w2 (L^2 + 2 L Q) + w3 L^3 = L (w2 L) + L (2 w2 Q + w3 L^2)`.
        let line = &of.c[1..s.second];
        let second = &of.c[s.second..s.third];
        let mut inner = [0.0; MOST * (MOST + 1) / 2];
        let mut k = 0;
        for (i, p) in line.iter().enumerate() {
            for (j, q) in line.iter().enumerate().skip(i) {
                let square = if i == j { p * q } else { 2.0 * p * q };
                self.c[s.second + k] += w2 * square;
                inner[k] = 2.0 * w2 * second[k] + w3 * square;
                k += 1;
            }
        }
        for (i, p) in line.iter().enumerate().filter(|t| *t.1 != 0.0) {
            for (at, v) in s.triple[i * k..(i + 1) * k].iter().zip(&inner) {
                self.c[*at] += p * v;
            }
        }
        let size = f0.abs() + all * (f1.abs() + all * (f2.abs() + all * f3.abs()));
        self.rest += w.abs() * (rest + unit * size);
        for i in 0..s.n {
            self.by[i] += w.abs() * (4.0 * bend * share(i) + f1.abs() * of.by[i]);
        }
    }
}

/// A function of one number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Fun {
    Exp,
    Log,
    Tanh,
    Atan,
    Softplus,
    Sin,
    Cos,
    Power(f64),
}

impl Fun {
    /// Its value and first three derivatives.
    pub(crate) fn at(self, x: f64) -> [f64; 4] {
        match self {
            Fun::Exp => [x.exp(); 4],
            Fun::Log => [x.ln(), 1.0 / x, -1.0 / (x * x), 2.0 / (x * x * x)],
            Fun::Tanh => {
                let u = x.tanh();
                let s = (1.0 - u) * (1.0 + u);
                [u, s, -2.0 * u * s, s * (6.0 * u * u - 2.0)]
            }
            Fun::Atan => {
                let s = 1.0 / (1.0 + x * x);
                [
                    x.atan(),
                    s,
                    -2.0 * x * s * s,
                    (6.0 * x * x - 2.0) * s * s * s,
                ]
            }
            Fun::Softplus => {
                let up = 1.0 / (1.0 + (-x).exp());
                let s = up / (1.0 + x.exp());
                let value = x.max(0.0) + (-x.abs()).exp().ln_1p();
                [value, up, s, s * (1.0 - 2.0 * up)]
            }
            Fun::Sin => [x.sin(), x.cos(), -x.sin(), -x.cos()],
            Fun::Cos => [x.cos(), -x.sin(), -x.cos(), x.sin()],
            Fun::Power(p) => {
                let f = |k: i32, a: f64| {
                    if a == 0.0 {
                        0.0
                    } else {
                        a * power(x, p - k as f64)
                    }
                };
                let second = p * (p - 1.0);
                [f(0, 1.0), f(1, p), f(2, second), f(3, second * (p - 2.0))]
            }
        }
    }

    /// What its fourth derivative is at most in size between `low` and `high`; infinite where it
    /// has none.
    fn fourth(self, low: f64, high: f64) -> f64 {
        let near = low.max(-high).max(0.0);
        match self {
            Fun::Exp => high.exp(),
            Fun::Log if low > 0.0 => 6.0 / low.powi(4),
            Fun::Log => f64::INFINITY,
            // `tanh'''' = tanh' tanh (16 - 24 tanh^2)`.
            Fun::Tanh => (16.0 / near.cosh().powi(2)).min(4.1),
            // `24 x (1 - x^2) / (1 + x^2)^4`.
            Fun::Atan if near > 1.0 => (24.0 / near.powi(5)).min(4.7),
            Fun::Atan => 4.7,
            // With `s` the second one: `s (1 - 6 s)`, and `s <= 1/4`.
            Fun::Softplus => 0.25 / (0.5 * near).cosh().powi(2),
            Fun::Sin | Fun::Cos => 1.0,
            Fun::Power(p) => {
                let a = (p * (p - 1.0) * (p - 2.0) * (p - 3.0)).abs();
                let far = low.abs().max(high.abs());
                let whole = p == p.trunc();
                if a == 0.0 {
                    0.0
                } else if !whole && (low < 0.0 || (low == 0.0 && p < 4.0)) {
                    f64::INFINITY
                } else if p >= 4.0 {
                    a * far.powf(p - 4.0)
                } else if near > 0.0 {
                    a * near.powf(p - 4.0)
                } else {
                    f64::INFINITY
                }
            }
        }
    }

    /// Its range between `low` and `high`, or a wider one; not finite where it has none.
    fn ends(self, low: f64, high: f64) -> (f64, f64) {
        let f = |x: f64| self.at(x)[0];
        let (a, b) = match self {
            Fun::Log if low <= 0.0 => (f64::NEG_INFINITY, f64::INFINITY),
            Fun::Sin | Fun::Cos => (-1.0, 1.0),
            Fun::Power(p) => {
                let whole = p == p.trunc();
                let (a, b) = (power(low, p), power(high, p));
                if (!whole && low < 0.0) || (p < 0.0 && low <= 0.0 && high >= 0.0) {
                    (f64::NEG_INFINITY, f64::INFINITY)
                } else if whole && p % 2.0 == 0.0 && low < 0.0 && high > 0.0 {
                    (0.0, a.max(b))
                } else {
                    (a.min(b), a.max(b))
                }
            }
            _ => (f(low), f(high)),
        };
        let room = 1e-15 * (a.abs() + b.abs());
        (a - room, b + room)
    }
}

/// `x^p`, for a whole `p` of any `x`.
fn power(x: f64, p: f64) -> f64 {
    if p == p.trunc() && p.abs() < 1e6 {
        x.powi(p as i32)
    } else {
        x.powf(p)
    }
}

/// A coefficient and its variables in order, [`Space::n`] for none.
type Monomial = (f64, [usize; 3]);

/// A part of a sum.
#[derive(Clone, Copy)]
enum Term {
    Is(usize),
    Of(Fun, usize),
    Product(usize, usize),
}

/// A polynomial and a weighted sum of terms in the parts before it.
struct Part {
    polynomial: Vec<Monomial>,
    terms: Vec<(f64, Term)>,
    unit: f64,
}

/// Bodies of a model as sums of functions in a few variables.
pub(crate) struct Program {
    pub(crate) space: Space,
    parts: Vec<Part>,
}

impl Program {
    /// Terms of all parts: what one look at a box costs.
    pub(crate) fn terms(&self) -> usize {
        self.parts.iter().map(|p| p.terms.len()).sum()
    }

    /// The parts that `part` needs, each after those that it needs, itself last.
    pub(crate) fn needs(&self, part: usize) -> Vec<usize> {
        let mut seen = vec![false; part + 1];
        seen[part] = true;
        for k in (0..=part).rev() {
            if seen[k] {
                for (_, t) in &self.parts[k].terms {
                    match *t {
                        Term::Is(a) | Term::Of(_, a) => seen[a] = true,
                        Term::Product(a, b) => (seen[a], seen[b]) = (true, true),
                    }
                }
            }
        }
        (0..=part).filter(|&k| seen[k]).collect()
    }

    pub(crate) fn forms(&self) -> Vec<Form> {
        self.parts.iter().map(|_| Form::zero(&self.space)).collect()
    }

    /// `part` on the box around `m` with half sides `h`, after those that it needs.
    pub(crate) fn fill(&self, part: usize, m: &[f64], h: &[f64], forms: &mut [Form]) {
        let (before, rest) = forms.split_at_mut(part);
        let (to, p, s) = (&mut rest[0], &self.parts[part], &self.space);
        to.clear();
        to.add_polynomial(s, &p.polynomial, m, h, p.unit);
        for &(w, t) in &p.terms {
            match t {
                Term::Is(a) => to.add(w, &before[a], p.unit),
                Term::Of(fun, a) => to.add_function(s, w, fun, &before[a], p.unit),
                Term::Product(a, b) => to.add_product(s, w, &before[a], &before[b], p.unit),
            }
        }
        if to.rest.is_nan() {
            to.rest = f64::INFINITY;
        }
    }

    /// The values of all parts at `y`.
    pub(crate) fn values(&self, y: &[f64]) -> Vec<f64> {
        let mut out: Vec<f64> = Vec::with_capacity(self.parts.len());
        let n = self.space.n;
        for p in &self.parts {
            let monomial = |(a, of): &Monomial| {
                let of = of.iter().filter(|&&i| i < n);
                of.fold(*a, |v, &i| v * y[i])
            };
            let mut v: f64 = p.polynomial.iter().map(monomial).sum();
            for &(w, t) in &p.terms {
                v += w * match t {
                    Term::Is(a) => out[a],
                    Term::Of(fun, a) => fun.at(out[a])[0],
                    Term::Product(a, b) => out[a] * out[b],
                };
            }
            out.push(v);
        }
        out
    }
}

/// What a node is, with [`Term`]s for what is no polynomial of degree at most 3.
#[derive(Default)]
struct Sum {
    polynomial: Poly,
    terms: Vec<(f64, Term)>,
}

/// Writes a [`Program`].
pub(crate) struct Writer<'m> {
    model: &'m ModelRepr,
    /// Degree of each node as a polynomial, if it is one.
    degree: Vec<Option<u32>>,
    /// What stands for each column.
    columns: HashMap<usize, Column>,
    parts: Vec<Part>,
    /// Parts of nodes that are one.
    known: HashMap<ExprId, usize>,
    n: usize,
    work: usize,
}

/// What stands for a column.
#[derive(Clone)]
pub(crate) enum Column {
    Polynomial(Poly),
    Part(usize),
}

impl<'m> Writer<'m> {
    /// For bodies in `free` columns and what [`Self::define`] adds.
    pub(crate) fn new(model: &'m ModelRepr, free: &[usize]) -> Writer<'m> {
        let of = |(i, &j): (usize, &usize)| {
            let p = Poly::line(i, BigRational::one(), BigRational::default());
            (j, Column::Polynomial(p))
        };
        let mut out = Writer {
            model,
            degree: Vec::new(),
            columns: free.iter().enumerate().map(of).collect(),
            parts: Vec::new(),
            known: HashMap::new(),
            n: free.len(),
            work: 0,
        };
        out.degree = vec![None; model.arena.len()];
        out.degrees();
        out
    }

    /// Of all nodes, after a change of the columns.
    fn degrees(&mut self) {
        for k in 0..self.model.arena.len() {
            let of = |id: ExprId| self.degree[id.0];
            let most = |a: ExprId, b: ExprId| Some(of(a)?.max(of(b)?));
            self.degree[k] = match self.model.arena.get(ExprId(k)) {
                ExprNode::Constant(_) => Some(0),
                ExprNode::Variable { index, .. } => match self.columns.get(index) {
                    Some(Column::Polynomial(p)) => {
                        let size = |m: &Vec<(usize, u32)>| m.iter().map(|t| t.1).sum::<u32>();
                        Some(p.0.keys().map(size).max().unwrap_or(0))
                    }
                    _ => None,
                },
                &ExprNode::BinaryOp { op, left, right } => match op {
                    BinOp::Add | BinOp::Sub => most(left, right),
                    BinOp::Mul => of(left).and_then(|a| Some(a + of(right)?)),
                    BinOp::Div if of(right) == Some(0) => of(left),
                    BinOp::Pow => match self.number(right) {
                        Some(p) if p == p.trunc() && (0.0..=3.0).contains(&p) => {
                            of(left).map(|d| d * p as u32)
                        }
                        _ => None,
                    },
                    BinOp::Div => None,
                },
                &ExprNode::UnaryOp { op, operand } if op == UnOp::Neg => of(operand),
                ExprNode::SumOver { terms } => {
                    terms.iter().try_fold(0, |d: u32, &t| Some(d.max(of(t)?)))
                }
                _ => None,
            };
        }
    }

    fn number(&self, id: ExprId) -> Option<f64> {
        match self.model.arena.get(id) {
            ExprNode::Constant(v) => Some(*v),
            &ExprNode::UnaryOp { op, operand } if op == UnOp::Neg => Some(-self.number(operand)?),
            _ => None,
        }
    }

    /// Lets column `j` stand for a sum of nodes and a number.
    pub(crate) fn define(&mut self, j: usize, of: &[(ExprId, f64)], number: f64) -> Option<usize> {
        let mut sum = Sum::default();
        sum.polynomial = Poly::constant(crate::poly::exact(number)?);
        for &(id, w) in of {
            self.add(&mut sum, id, w)?;
        }
        let stands = (sum.terms.is_empty()).then(|| Column::Polynomial(sum.polynomial.clone()));
        let part = self.push(sum)?;
        self.columns.insert(j, stands.unwrap_or(Column::Part(part)));
        Some(part)
    }

    /// After the definitions so far, whose columns other bodies may have.
    pub(crate) fn settle(&mut self) {
        self.degrees();
    }

    /// The part for a sum of nodes and a number.
    pub(crate) fn part(&mut self, of: &[(ExprId, f64)], number: f64) -> Option<usize> {
        let mut sum = Sum::default();
        sum.polynomial = Poly::constant(crate::poly::exact(number)?);
        for &(id, w) in of {
            self.add(&mut sum, id, w)?;
        }
        self.push(sum)
    }

    pub(crate) fn done(self) -> Program {
        Program {
            space: Space::new(self.n),
            parts: self.parts,
        }
    }

    fn push(&mut self, sum: Sum) -> Option<usize> {
        let mut polynomial = Vec::with_capacity(sum.polynomial.0.len());
        for (m, a) in &sum.polynomial.0 {
            let mut of = [self.n; 3];
            let each = m.iter().flat_map(|t| (0..t.1).map(|_| t.0));
            for (k, i) in each.enumerate() {
                *of.get_mut(k)? = i;
            }
            polynomial.push((a.to_f64().filter(|v| v.is_finite())?, of));
        }
        let many = polynomial.len() + sum.terms.len() + 40;
        self.parts.push(Part {
            polynomial,
            terms: sum.terms,
            unit: many as f64 * f64::EPSILON,
        });
        (self.parts.len() <= PARTS).then(|| self.parts.len() - 1)
    }

    /// The part of one node.
    fn node(&mut self, id: ExprId) -> Option<usize> {
        if let Some(&k) = self.known.get(&id) {
            return Some(k);
        }
        let k = self.part(&[(id, 1.0)], 0.0)?;
        self.known.insert(id, k);
        Some(k)
    }

    /// `to + w id`.
    fn add(&mut self, to: &mut Sum, id: ExprId, w: f64) -> Option<()> {
        let mut open = vec![(id, w)];
        while let Some((id, w)) = open.pop() {
            if self.degree[id.0].is_some_and(|d| d <= 3) {
                let columns = &self.columns;
                let leaf = |j: usize| match columns.get(&j) {
                    Some(Column::Polynomial(p)) => p.clone(),
                    _ => Poly::default(),
                };
                let p = Poly::within(self.model, id, &leaf, &mut self.work)?;
                to.polynomial = std::mem::take(&mut to.polynomial).plus(p, &crate::poly::exact(w)?);
                continue;
            }
            match self.model.arena.get(id) {
                ExprNode::Variable { index, .. } => match self.columns.get(index)? {
                    &Column::Part(k) => to.terms.push((w, Term::Is(k))),
                    Column::Polynomial(_) => return None,
                },
                &ExprNode::BinaryOp { op, left, right } => match op {
                    BinOp::Add => open.extend([(right, w), (left, w)]),
                    BinOp::Sub => open.extend([(right, -w), (left, w)]),
                    BinOp::Mul | BinOp::Div => self.add_product(to, id, w)?,
                    BinOp::Pow => {
                        let p = self.number(right)?;
                        let of = self.node(left)?;
                        to.terms.push((w, Term::Of(Fun::Power(p), of)));
                    }
                },
                &ExprNode::UnaryOp { op, operand } if op == UnOp::Neg => open.push((operand, -w)),
                ExprNode::SumOver { terms } => open.extend(terms.iter().rev().map(|&t| (t, w))),
                ExprNode::FunctionCall { func, args } => {
                    let &[x] = &args[..] else { return None };
                    self.add_function(to, *func, x, w)?;
                }
                _ => return None,
            }
        }
        Some(())
    }

    fn add_function(&mut self, to: &mut Sum, func: MathFunc, x: ExprId, w: f64) -> Option<()> {
        let mut number = |v: f64| -> Option<()> {
            let p = Poly::constant(crate::poly::exact(v)?);
            to.polynomial = std::mem::take(&mut to.polynomial).plus(p, &BigRational::one());
            Some(())
        };
        let (w, fun, of) = match func {
            MathFunc::Exp => (w, Fun::Exp, self.node(x)?),
            MathFunc::Expm1 => {
                number(-w)?;
                (w, Fun::Exp, self.node(x)?)
            }
            MathFunc::Log => (w, Fun::Log, self.node(x)?),
            MathFunc::Log2 => (w / std::f64::consts::LN_2, Fun::Log, self.node(x)?),
            MathFunc::Log10 => (w / std::f64::consts::LN_10, Fun::Log, self.node(x)?),
            MathFunc::Log1p => (w, Fun::Log, self.part(&[(x, 1.0)], 1.0)?),
            MathFunc::Sqrt => (w, Fun::Power(0.5), self.node(x)?),
            MathFunc::Tanh => (w, Fun::Tanh, self.node(x)?),
            MathFunc::Sigmoid => {
                // `1/2 + 1/2 tanh(x / 2)`.
                number(0.5 * w)?;
                (0.5 * w, Fun::Tanh, self.part(&[(x, 0.5)], 0.0)?)
            }
            MathFunc::Softplus => (w, Fun::Softplus, self.node(x)?),
            MathFunc::Atan => (w, Fun::Atan, self.node(x)?),
            MathFunc::Sin => (w, Fun::Sin, self.node(x)?),
            MathFunc::Cos => (w, Fun::Cos, self.node(x)?),
            _ => return None,
        };
        to.terms.push((w, Term::Of(fun, of)));
        Some(())
    }

    /// `to + w id` for a product or a quotient. Its exponentials are one.
    fn add_product(&mut self, to: &mut Sum, id: ExprId, w: f64) -> Option<()> {
        let (mut open, mut w) = (vec![(id, false)], w);
        let (mut powers, mut rest): (Vec<(ExprId, f64)>, Vec<(ExprId, bool)>) = Default::default();
        while let Some((id, below)) = open.pop() {
            let sign = if below { -1.0 } else { 1.0 };
            match self.model.arena.get(id) {
                &ExprNode::BinaryOp { op, left, right } if op == BinOp::Mul => {
                    open.extend([(right, below), (left, below)]);
                }
                &ExprNode::BinaryOp { op, left, right } if op == BinOp::Div => {
                    open.extend([(right, !below), (left, below)]);
                }
                &ExprNode::UnaryOp { op, operand } if op == UnOp::Neg => {
                    w = -w;
                    open.push((operand, below));
                }
                ExprNode::Constant(v) => w = if below { w / v } else { w * v },
                ExprNode::FunctionCall { func, args } if *func == MathFunc::Exp => {
                    powers.push((args[0], sign));
                }
                _ => rest.push((id, below)),
            }
        }
        if !w.is_finite() {
            return None;
        }
        if let (true, &[(id, false)]) = (powers.is_empty(), &rest[..]) {
            return self.add(to, id, w);
        }
        let mut factors: Vec<Term> = Vec::new();
        if !powers.is_empty() {
            factors.push(Term::Of(Fun::Exp, self.part(&powers, 0.0)?));
        }
        for (id, below) in rest {
            let k = self.node(id)?;
            factors.push(match below {
                true => Term::Of(Fun::Power(-1.0), k),
                false => Term::Is(k),
            });
        }
        if let &[one] = &factors[..] {
            to.terms.push((w, one));
            return Some(());
        }
        // All but the last product are parts of their own.
        let mut as_part = |t: Term| match t {
            Term::Is(k) => Some(k),
            t => self.push(Sum {
                terms: vec![(1.0, t)],
                ..Sum::default()
            }),
        };
        let mut left = as_part(factors[0])?;
        let last = factors.len() - 1;
        for (k, &t) in factors.iter().enumerate().skip(1) {
            let right = as_part(t)?;
            let both = Term::Product(left, right);
            if k == last {
                to.terms.push((w, both));
            } else {
                left = as_part(both)?;
            }
        }
        Some(())
    }
}

#[cfg(test)]
#[path = "taylor_tests.rs"]
mod tests;
