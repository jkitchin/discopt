//! Bounds from the shape of a row, where propagation term by term sees less (#2610).
//!
//! FBBT ([`crate::presolve::fbbt`]) bounds each term by itself. That is exact where every
//! variable is in one term. Python's `_relax/nonlinear_bound_tightening.py` has rules for
//! rows where it is not; most of them (sums of squares, a monotone function of one
//! variable, reciprocals, negative powers, defined variables, function domains) read each variable once,
//! and there FBBT finds the same. The rules below are the others, on `p(x) + r(x) <= 0`
//! with a polynomial `p` and a rest `r` that only counts with its range over the box:
//!
//! - **Quadratics.** The quadratic part falls apart into blocks that share no variable. A
//!   block is at most the side less the least of the others. For one variable `a x^2 + b x`
//!   is solved with both terms at once. For several with a positive definite matrix the
//!   block is an ellipsoid, whose extent along each axis has a formula. The least value of a
//!   block of integers is taken over the integers in it. (Python: `SeparableQuadratic..`,
//!   `ConvexQuadraticEllipsoid..` and `IntegerBlockQuadraticRule`, for rows with no rest,
//!   the last one for a proof of infeasibility only.)
//! - **Tails.** `a_d x^d + ..`, its coefficients ranges over the box of the other variables,
//!   is positive for every `x` past some `R`, if `a_d` is. (`UnivariatePolynomialRoot..`: the bound
//!   of Cauchy, for equations and open sides.)
//! - **Linear in one variable.** `A(y) x + B(y) <= 0` bounds `x` where `A` keeps its sign. If
//!   the box does not show the sign an LP over the model's linear rows may
//!   (`BilinearProductEqualityRule`, and the first half of `_relax/open_factor_bounds.py`).
//! - **Periods.** A continuous variable that is only read by sines and cosines needs one
//!   period.
//! - **Domination.** An open side of a variable that never helps the objective or a row by
//!   going there is closed where no row asks for more (`open_factor_bounds.py`, the second
//!   half).
//!
//! The first three keep every feasible point, one that misses a row by [`ROW_SLACK`]
//! included. The last two keep an optimal point, if there is one, and whether there is a point.
//!
//! All arithmetic that a bound rests on is rounded outward. The factorisations are not, but they
//! only choose where a bound is evaluated ([`Definite::above`]).

#![allow(clippy::neg_cmp_op_on_partial_ord)] // a NaN must count as not proven

use crate::bnb::convex_model::enclose;
use crate::bnb::obj_integral::no_multiple_within;
use crate::bnb::spatial_build::{
    exact_add, exact_mul, iv_add, iv_mul, linear_form, poly, BuildRefusal, Canon, Func, Iv, Linear,
    Node, NodeId, Poly,
};
use crate::clock::Instant;
use crate::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use crate::lp::simplex::primal::solve_lp_cols;
use crate::lp::simplex::sparse::SparseCols;
use crate::lp::simplex::{LpStatus, SimplexOptions};
use crate::presolve::directed::{
    add_down, add_up, div_down, div_up, mul_down, mul_up, sqrt_down, sqrt_up, sub_down, sub_up,
};
use crate::presolve::fbbt::{fbbt_from_until, Interval};
use std::collections::{BTreeMap, BTreeSet};

/// A point may miss a row by this much, relative to its side: what the check of a point
/// allows.
const ROW_SLACK: f64 = 1e-6;
/// How far from a whole number an integer variable may be.
const WHOLE_SLACK: f64 = 1e-5;
/// Bounds that cross by less (relative) are rounding, more is a proof.
const CROSSED: f64 = 1e-6;
/// Rounds of all rules, and the least share of a width that is worth another.
const ROUNDS: usize = 6;
const WORTH: f64 = 1e-2;
/// Largest block with a matrix.
const MAX_BLOCK: usize = 100;
/// Largest block whose integers are listed, and most of them.
const MAX_LISTED_BLOCK: usize = 6;
const MAX_LISTED: f64 = 20_000.0;
/// Most terms of a row that [`refuted_on_integers`] reads.
const MAX_ROW_TERMS: usize = 20_000;
/// Most LPs, and the largest linear part they are solved for.
const MAX_LPS: usize = 64;
const MAX_LP_SIZE: usize = 5000;
/// The LP layer's infinity. Only ever compared with a bound.
const LP_INF: f64 = 1e20;

/// What [`tighten`] found.
#[derive(Clone, Debug)]
pub struct PatternBounds {
    /// Bounds by column; infinite where open.
    pub lo: Vec<f64>,
    /// The upper ones.
    pub hi: Vec<f64>,
    /// The model has no point.
    pub empty: bool,
    /// Columns cut to one period, with it.
    pub periods: Vec<(usize, f64)>,
    /// Columns bounded because going further never pays.
    pub dominated: Vec<usize>,
    /// Bounds that are better than those of propagation.
    pub moved: usize,
}

/// `poly + sum c node <= 0` for every point that keeps the model's row exactly.
struct Row {
    poly: Poly,
    rest: Vec<(f64, NodeId)>,
    /// What a point may miss it by.
    slack: f64,
    quad: Option<Quad>,
}

/// The signs that make a row of this sense `<= 0`.
fn signs(sense: ConstraintSense) -> impl Iterator<Item = f64> {
    let list: &[f64] = match sense {
        ConstraintSense::Le => &[1.0],
        ConstraintSense::Ge => &[-1.0],
        ConstraintSense::Eq => &[1.0, -1.0],
    };
    list.iter().copied()
}

impl Row {
    /// `sign (body - rhs) <= 0`.
    fn of(canon: &Canon<'_>, (body, rhs): (NodeId, f64), sign: f64, whole: &[bool]) -> Self {
        let (mut poly, rest) = parts(canon, body, sign);
        let side = -sign * rhs;
        let at = poly.entry(vec![]).or_insert((0.0, 0.0));
        *at = exact_add(*at, (side, side));
        poly.retain(|_, c| *c != (0.0, 0.0));
        Row {
            quad: Quad::of(&poly, whole),
            poly,
            rest,
            slack: ROW_SLACK * rhs.abs().max(1.0),
        }
    }
}

/// The bounds that hold for every point, and whether there is none.
struct Work<'a> {
    lo: Vec<f64>,
    hi: Vec<f64>,
    whole: &'a [bool],
    empty: bool,
}

impl Work<'_> {
    /// `x[j] <= v`. A crossing within rounding leaves the bound as it was.
    fn below(&mut self, j: usize, v: f64) {
        let v = if self.whole[j] {
            (v + WHOLE_SLACK).floor()
        } else {
            v
        };
        // Also refuses NaN.
        if !(v < self.hi[j]) {
            return;
        }
        if v >= self.lo[j] {
            self.hi[j] = v;
        } else if self.lo[j] - v > CROSSED * self.lo[j].abs().max(v.abs()).max(1.0) {
            self.empty = true;
        }
    }

    /// `x[j] >= v`
    fn above(&mut self, j: usize, v: f64) {
        let v = if self.whole[j] {
            (v - WHOLE_SLACK).ceil()
        } else {
            v
        };
        if !(v > self.lo[j]) {
            return;
        }
        if v <= self.hi[j] {
            self.lo[j] = v;
        } else if v - self.hi[j] > CROSSED * self.hi[j].abs().max(v.abs()).max(1.0) {
            self.empty = true;
        }
    }

    fn at(&self, j: usize) -> Iv {
        (self.lo[j], self.hi[j])
    }

    /// The range of a monomial, one power at a time.
    fn monomial(&self, m: &[usize]) -> Iv {
        let mut out = (1.0, 1.0);
        for (j, k) in powers(m) {
            let (l, u) = self.at(j);
            let mut p = (l, u);
            for _ in 1..k {
                p = iv_mul(p, (l, u));
            }
            if k % 2 == 0 {
                p.0 = p.0.max(0.0);
            }
            out = iv_mul(out, p);
        }
        out
    }
}

/// The variables of a sorted monomial with their exponents.
fn powers(m: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &j in m {
        match out.last_mut() {
            Some((v, k)) if *v == j => *k += 1,
            _ => out.push((j, 1)),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// One variable: a x^2 + b x
// ---------------------------------------------------------------------------

/// At most `a x^2 + b x` for a finite `x`.
fn line_down(a: f64, b: f64, x: f64) -> f64 {
    let square = if a >= 0.0 {
        mul_down(a, mul_down(x, x))
    } else {
        mul_down(a, mul_up(x, x))
    };
    add_down(square, mul_down(b, x))
}

/// At most the least `a x^2 + b x` over `[l, u]`.
fn least_of_one(a: f64, b: f64, l: f64, u: f64) -> f64 {
    let end = |x: f64| {
        if x.is_finite() {
            line_down(a, b, x)
        } else if a == 0.0 && b == 0.0 {
            0.0
        } else if a == 0.0 && (b > 0.0) == (x > 0.0) || a > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    };
    let ends = end(l).min(end(u));
    if a <= 0.0 {
        return ends; // concave
    }
    let slope = |x: f64| exact_add(exact_mul((2.0 * a, 2.0 * a), (x, x)), (b, b));
    // Past the vertex on one side the least value is at an end.
    if l.is_finite() && slope(l).0 >= 0.0 || u.is_finite() && slope(u).1 <= 0.0 {
        return ends;
    }
    // `a x^2 + b x >= -b^2 / (4 a)`
    -div_up(mul_up(b, b), 4.0 * a)
}

/// The same over the integers of `[l, u]`, each with what an integer variable may be off.
///
/// A convex function takes its least value over the integers next to its vertex, or at the
/// integer nearest to it at an end; a concave one at an end. Two more on either side
/// make up for the rounding of the vertex.
fn least_of_whole(a: f64, b: f64, l: f64, u: f64) -> f64 {
    let (first, last) = ((l - WHOLE_SLACK).ceil(), (u + WHOLE_SLACK).floor());
    let near = |k: f64| {
        let k = k.clamp(first, last);
        least_of_one(a, b, l.max(k - WHOLE_SLACK), u.min(k + WHOLE_SLACK))
    };
    let vertex = -b / (2.0 * a);
    if first > last || !(first.abs() < 1e15 && last.abs() < 1e15) || a > 0.0 && vertex.is_nan() {
        return least_of_one(a, b, l, u);
    }
    if a <= 0.0 {
        return near(first).min(near(last));
    }
    (-2..=2)
        .map(|i| near(vertex.clamp(-1e15, 1e15).floor() + f64::from(i)))
        .fold(f64::INFINITY, f64::min)
}

/// Ends `(low, high)` that hold the greatest `x` with `a x^2 + b x <= r`, for `a > 0`.
/// `None` where that set is empty or, for `low`, may be.
///
/// The root `(-b + s) / (2 a)`, `s^2 = b^2 + 4 a r`, cancels for `b > 0`, where it is
/// `2 r / (b + s)`.
fn greatest(a: f64, b: f64, r: f64) -> Option<Iv> {
    let d = exact_add(
        (mul_down(b, b), mul_up(b, b)),
        exact_mul((4.0 * a, 4.0 * a), (r, r)),
    );
    if d.1 < 0.0 || d.0.is_nan() || d.1.is_nan() {
        return None;
    }
    let s = (sqrt_down(d.0.max(0.0)), sqrt_up(d.1));
    if b <= 0.0 {
        let top = (sub_down(s.0, b), sub_up(s.1, b));
        return Some((div_down(top.0, 2.0 * a), div_up(top.1, 2.0 * a)));
    }
    let under = (add_down(b, s.0), add_up(b, s.1)); // at least b > 0
    Some(if r >= 0.0 {
        (div_down(2.0 * r, under.1), div_up(2.0 * r, under.0))
    } else {
        (div_down(2.0 * r, under.0), div_up(2.0 * r, under.1))
    })
}

/// `[l, u]` cut to where `a x^2 + b x <= r`; `None` when nothing is left.
fn solve_one(a: f64, b: f64, r: f64, l: f64, u: f64) -> Option<Iv> {
    if !r.is_finite() {
        return Some((l, u));
    }
    if a == 0.0 {
        return match b {
            _ if b > 0.0 => Some((l, u.min(div_up(r, b)))),
            _ if b < 0.0 => Some((l.max(div_down(r, b)), u)),
            _ => (r >= 0.0).then_some((l, u)),
        };
    }
    if a > 0.0 {
        let d = exact_add(
            (mul_down(b, b), mul_up(b, b)),
            exact_mul((4.0 * a, 4.0 * a), (r, r)),
        );
        if d.1 < 0.0 {
            return None;
        }
        let (Some(high), Some(low)) = (greatest(a, b, r), greatest(a, -b, r)) else {
            return Some((l, u)); // an overflow
        };
        return Some((l.max(-low.1), u.min(high.1)));
    }
    // `-a x^2 - b x < -r` is what is lost: an open interval, taken a little smaller.
    let d = exact_add(
        (mul_down(b, b), mul_up(b, b)),
        exact_mul((4.0 * a, 4.0 * a), (r, r)),
    );
    let (Some(right), Some(left)) = (greatest(-a, -b, -r), greatest(-a, b, -r)) else {
        return Some((l, u));
    };
    if !(d.0 > 0.0) {
        return Some((l, u));
    }
    let (from, to) = (-left.0, right.0);
    let inside = |x: f64| from < x && x < to;
    match (inside(l), inside(u)) {
        (true, true) => None,
        (true, false) => Some((to, u)),
        (false, true) => Some((l, from)),
        _ => Some((l, u)),
    }
}

// ---------------------------------------------------------------------------
// Blocks of a quadratic form
// ---------------------------------------------------------------------------

/// `x'Q x + c'x` with `Q - mu I` proven positive semidefinite, `mu > 0`.
struct Definite {
    n: usize,
    q: Vec<f64>,
    c: Vec<f64>,
    mu: f64,
    /// Factor of `Q`, and `Q^-1 e_i` for each `i`; not exact.
    inverse: Vec<Vec<f64>>,
    centre: Vec<f64>,
}

/// The Cholesky factor of `a + shift I`, if the factorisation runs through.
fn factor(a: &[f64], n: usize, shift: f64) -> Option<Vec<f64>> {
    let mut a = a.to_vec();
    for j in 0..n {
        let dot = |a: &[f64], i: usize| (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum::<f64>();
        let d = a[j * n + j] + shift - dot(&a, j);
        if d.is_nan() || d <= 0.0 {
            return None;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            a[i * n + j] = (a[i * n + j] - dot(&a, i)) / d;
        }
    }
    Some(a)
}

fn solve(f: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in 0..n {
        let s: f64 = (0..i).map(|k| f[i * n + k] * x[k]).sum();
        x[i] = (x[i] - s) / f[i * n + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| f[k * n + i] * x[k]).sum();
        x[i] = (x[i] - s) / f[i * n + i];
    }
    x
}

/// A `mu > 0` with `a - mu I` positive semidefinite, if there is one that is not tiny.
///
/// A factorisation of `a - (mu + e) I` that runs through proves it once `e` covers its
/// rounding (Rump 2006).
pub(super) fn definite(a: &[f64], n: usize) -> Option<f64> {
    let least = (0..n).map(|i| a[i * n + i]).fold(f64::INFINITY, f64::min);
    let mass: f64 = a.iter().map(|v| v.abs()).sum();
    let e = 8.0 * (n + 3) as f64 * f64::EPSILON * mass;
    if !(least > 0.0 && mass.is_finite()) {
        return None;
    }
    (1..=14)
        .map(|k| least * 0.25f64.powi(k))
        .find(|mu| factor(a, n, -(mu + e)).is_some())
}

impl Definite {
    fn new(q: Vec<f64>, c: Vec<f64>) -> Option<Self> {
        let n = c.len();
        let mu = definite(&q, n)?;
        let f = factor(&q, n, 0.0)?;
        let unit = |i: usize| {
            (0..n)
                .map(|k| f64::from(u8::from(k == i)))
                .collect::<Vec<_>>()
        };
        let inverse = (0..n).map(|i| solve(&f, n, &unit(i))).collect();
        let centre = solve(&f, n, &c).iter().map(|v| -0.5 * v).collect();
        Some(Definite {
            n,
            q,
            c,
            mu,
            inverse,
            centre,
        })
    }

    /// The range of the value at `x`, and of its gradient `2 Q x + c`.
    fn eval(&self, x: &[f64]) -> (Iv, Vec<Iv>) {
        let (mut value, mut slopes) = ((0.0, 0.0), Vec::with_capacity(self.n));
        for i in 0..self.n {
            let row = (0..self.n).fold((0.0, 0.0), |s, k| {
                let a = self.q[i * self.n + k];
                iv_add(s, iv_mul((a, a), (x[k], x[k])))
            });
            let c = (self.c[i], self.c[i]);
            value = iv_add(value, iv_mul((x[i], x[i]), iv_add(row, c)));
            slopes.push(iv_add(iv_mul((2.0, 2.0), row), c));
        }
        (value, slopes)
    }

    /// At most `t f(y) - s y_i` for every `y`, where `f` is the form and `t > 0`.
    ///
    /// `h(y) = t f(y) - s y_i` has `h(y) >= h(x) + g (y - x) + t mu |y - x|^2` for its slope
    /// `g` at any `x`, and so `h(y) >= h(x) - |g|^2 / (4 t mu)`. That is close where `x` is
    /// near the least value, and valid everywhere.
    fn above(&self, t: f64, side: Option<(usize, f64)>, x: &[f64]) -> f64 {
        let (value, slopes) = self.eval(x);
        let t = (t, t);
        let mut h = iv_mul(t, value);
        let mut norm = 0.0;
        for (k, g) in slopes.into_iter().enumerate() {
            let mut g = iv_mul(t, g);
            if let Some((i, s)) = side.filter(|s| s.0 == k) {
                g = iv_add(g, (-s, -s));
                h = iv_add(h, iv_mul((-s, -s), (x[i], x[i])));
            }
            let most = g.0.abs().max(g.1.abs());
            norm = add_up(norm, mul_up(most, most));
        }
        sub_down(h.0, div_up(norm, mul_down(4.0 * t.0, self.mu)))
    }

    fn least(&self) -> f64 {
        self.above(1.0, None, &self.centre)
    }

    /// The box of `{x : f(x) <= r}`.
    ///
    /// For any `t > 0`, `s x_i <= s x_i + t (r - f(x)) <= t r - min_y (t f(y) - s y_i)`. The
    /// best `t` is `sqrt(D_i / room) / 2` with `D_i` the diagonal of `Q^-1` and `room` what `r` is
    /// above the least value; there the bound is the exact extent of the ellipsoid.
    fn extent(&self, r: f64) -> Vec<Iv> {
        let least = self.least();
        let room = (r - least).max(1e-14 * r.abs().max(least.abs()).max(1e-300));
        (0..self.n)
            .map(|i| {
                let reach = self.inverse[i][i];
                let t = 0.5 * (reach / room).sqrt();
                if !(t > 0.0 && t.is_finite()) {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                }
                let side = |s: f64| {
                    let x: Vec<f64> = (self.centre.iter().zip(&self.inverse[i]))
                        .map(|(c, z)| c + s * z / (2.0 * t))
                        .collect();
                    let v = sub_up(mul_up(t, r), self.above(t, Some((i, s)), &x));
                    if v.is_nan() {
                        f64::INFINITY
                    } else {
                        v
                    }
                };
                (-side(-1.0), side(1.0))
            })
            .collect()
    }

    /// The integer points of the box with `f <= r`, each with a value that no point within
    /// the tolerance of it goes below. `None` where there may be too many.
    ///
    /// `f` is convex: `f(y) >= f(k) - |y - k|_max |grad f(k)|_1`.
    fn integers(&self, r: f64, bounds: &[Iv]) -> Option<Vec<(Vec<f64>, f64)>> {
        let mut ranges = Vec::with_capacity(self.n);
        let mut count = 1.0;
        for (e, b) in self.extent(r).iter().zip(bounds) {
            let l = (e.0.max(b.0) - WHOLE_SLACK).ceil();
            let u = (e.1.min(b.1) + WHOLE_SLACK).floor();
            count *= (u - l + 1.0).max(0.0);
            if !(count <= MAX_LISTED) {
                return None;
            }
            ranges.push((l, u));
        }
        let mut out = Vec::new();
        if count == 0.0 {
            return Some(out);
        }
        let mut k: Vec<f64> = ranges.iter().map(|r| r.0).collect();
        loop {
            let (value, slopes) = self.eval(&k);
            let steep = (slopes.iter()).fold(0.0, |s, g| add_up(s, g.0.abs().max(g.1.abs())));
            out.push((k.clone(), sub_down(value.0, mul_up(WHOLE_SLACK, steep))));
            let Some(i) = (0..self.n).find(|&i| k[i] < ranges[i].1) else {
                return Some(out);
            };
            k[i] += 1.0;
            (0..i).for_each(|j| k[j] = ranges[j].0);
        }
    }
}

/// Variables that the squares and products of a row link.
struct Block {
    vars: Vec<usize>,
    /// Of `a x^2 + b x`, for each.
    lines: Vec<(f64, f64)>,
    cross: Vec<(usize, usize, f64)>,
    definite: Option<Definite>,
    /// All of them are integers, few enough to list.
    listed: bool,
}

impl Block {
    /// At most its value anywhere in the box.
    fn least(&self, w: &Work) -> f64 {
        let mut sum = 0.0;
        for (&j, &(a, b)) in self.vars.iter().zip(&self.lines) {
            let (l, u) = w.at(j);
            let least = if w.whole[j] {
                least_of_whole
            } else {
                least_of_one
            };
            sum = add_down(sum, least(a, b, l, u));
        }
        for &(i, j, c) in &self.cross {
            sum = add_down(sum, iv_mul((c, c), iv_mul(w.at(i), w.at(j))).0);
        }
        let mut best = if sum.is_nan() { f64::NEG_INFINITY } else { sum };
        let Some(d) = &self.definite else {
            return best;
        };
        best = best.max(d.least());
        if self.listed {
            let bounds: Vec<Iv> = self.vars.iter().map(|&j| w.at(j)).collect();
            let near = |(c, b): (&f64, &Iv)| {
                (c.round()).clamp((b.0 - WHOLE_SLACK).ceil(), (b.1 + WHOLE_SLACK).floor())
            };
            // Any point of the box; every point that is not worse is on its list.
            if bounds
                .iter()
                .all(|b| (b.0 - WHOLE_SLACK).ceil() <= (b.1 + WHOLE_SLACK).floor())
            {
                let k: Vec<f64> = d.centre.iter().zip(&bounds).map(near).collect();
                if let Some(all) = d.integers(d.eval(&k).0 .1, &bounds) {
                    let least = all.iter().fold(f64::INFINITY, |m, p| m.min(p.1));
                    if least.is_finite() {
                        best = best.max(least);
                    }
                }
            }
        }
        best
    }

    /// Cut the box to where its value can be at most `r`.
    fn hold(&self, r: f64, w: &mut Work) {
        if let ([j], [(a, b)]) = (&self.vars[..], &self.lines[..]) {
            match solve_one(*a, *b, r, w.lo[*j], w.hi[*j]) {
                None => w.empty = true,
                Some((l, u)) => {
                    w.above(*j, l);
                    w.below(*j, u);
                }
            }
            return;
        }
        let Some(d) = &self.definite else { return };
        if d.least() > r {
            w.empty = true;
            return;
        }
        for (&j, (l, u)) in self.vars.iter().zip(d.extent(r)) {
            w.above(j, l);
            w.below(j, u);
        }
        if !self.listed || w.empty {
            return;
        }
        let bounds: Vec<Iv> = self.vars.iter().map(|&j| w.at(j)).collect();
        if let Some(mut all) = d.integers(r, &bounds) {
            all.retain(|p| p.1 <= r);
            if all.is_empty() {
                w.empty = true;
                return;
            }
            for (i, &j) in self.vars.iter().enumerate() {
                let ends = all.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |e, p| {
                    (e.0.min(p.0[i]), e.1.max(p.0[i]))
                });
                w.above(j, ends.0);
                w.below(j, ends.1);
            }
        }
    }
}

/// The part of degree two of a row, by blocks, and what is left over.
struct Quad {
    blocks: Vec<Block>,
    constant: f64,
    other: Vec<(Vec<usize>, Iv)>,
}

impl Quad {
    /// `None` where propagation term by term is as good.
    fn of(p: &Poly, whole: &[bool]) -> Option<Self> {
        let mut lines: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
        let mut cross: Vec<(usize, usize, f64)> = Vec::new();
        let mut constant = 0.0;
        let mut other = Vec::new();
        for (m, &c) in p {
            if !(c.0.is_finite() && c.1.is_finite()) {
                return None;
            }
            // A coefficient that is not one number is one and a small rest.
            let v = if c.0 == c.1 {
                c.0
            } else {
                0.5 * c.0 + 0.5 * c.1
            };
            let own = match m[..] {
                [] => {
                    constant = c.0;
                    continue;
                }
                [j] => {
                    lines.entry(j).or_default().1 = v;
                    true
                }
                [i, j] if i == j => {
                    lines.entry(j).or_default().0 = v;
                    true
                }
                [i, j] => {
                    lines.entry(i).or_default();
                    lines.entry(j).or_default();
                    cross.push((i, j, v));
                    true
                }
                _ => false,
            };
            let rest = if own { exact_add(c, (-v, -v)) } else { c };
            if rest != (0.0, 0.0) {
                other.push((m.clone(), rest));
            }
        }
        let joint = |(&j, l): (&usize, &(f64, f64))| l.0 != 0.0 && (l.1 != 0.0 || whole[j]);
        let definite = cross
            .iter()
            .any(|&(i, j, _)| lines[&i].0 > 0.0 && lines[&j].0 > 0.0);
        if !definite && !lines.iter().any(joint) {
            return None;
        }
        // Union of the variables that a product links.
        let mut head: BTreeMap<usize, usize> = lines.keys().map(|&j| (j, j)).collect();
        fn find(head: &mut BTreeMap<usize, usize>, mut j: usize) -> usize {
            while head[&j] != j {
                let up = head[&head[&j]];
                head.insert(j, up);
                j = up;
            }
            j
        }
        for &(i, j, _) in &cross {
            let (a, b) = (find(&mut head, i), find(&mut head, j));
            head.insert(a.max(b), a.min(b));
        }
        let mut blocks: BTreeMap<usize, Block> = BTreeMap::new();
        for (&j, &line) in &lines {
            let own = blocks.entry(find(&mut head, j)).or_insert_with(|| Block {
                vars: Vec::new(),
                lines: Vec::new(),
                cross: Vec::new(),
                definite: None,
                listed: false,
            });
            own.vars.push(j);
            own.lines.push(line);
        }
        for t in cross {
            let k = find(&mut head, t.0);
            if let Some(own) = blocks.get_mut(&k) {
                own.cross.push(t);
            }
        }
        let mut blocks: Vec<Block> = blocks.into_values().collect();
        for b in &mut blocks {
            let n = b.vars.len();
            if n == 1 || n > MAX_BLOCK || b.lines.iter().any(|l| l.0 <= 0.0) {
                continue;
            }
            let at: BTreeMap<usize, usize> = b.vars.iter().copied().zip(0..).collect();
            let mut q = vec![0.0; n * n];
            (0..n).for_each(|i| q[i * n + i] = b.lines[i].0);
            for &(i, j, c) in &b.cross {
                let (i, j) = (at[&i], at[&j]);
                (q[i * n + j], q[j * n + i]) = (0.5 * c, 0.5 * c);
            }
            b.definite = Definite::new(q, b.lines.iter().map(|l| l.1).collect());
            b.listed = n <= MAX_LISTED_BLOCK && b.vars.iter().all(|&j| whole[j]);
        }
        Some(Quad {
            blocks,
            constant,
            other,
        })
    }

    /// The sum of the blocks is at most `-constant - other - rest`, and each at most that less
    /// the least value of the others.
    fn hold(&self, slack: f64, rest: f64, w: &mut Work) {
        let mut fixed = add_down(sub_down(self.constant, slack), rest);
        for (m, c) in &self.other {
            fixed = add_down(fixed, iv_mul(*c, w.monomial(m)).0);
        }
        let least: Vec<f64> = self.blocks.iter().map(|b| b.least(w)).collect();
        // One open block is still bounded by the others.
        let open = least.iter().filter(|v| **v == f64::NEG_INFINITY).count();
        if fixed.is_nan() || fixed == f64::NEG_INFINITY || open > 1 {
            return;
        }
        // Sums of all before and all after each block.
        let n = least.len();
        let (mut before, mut after) = (vec![0.0; n + 1], vec![0.0; n + 1]);
        for i in 0..n {
            before[i + 1] = add_down(before[i], least[i]);
            after[n - 1 - i] = add_down(after[n - i], least[n - 1 - i]);
        }
        if add_down(before[n], fixed) > 0.0 {
            w.empty = true;
            return;
        }
        for (i, b) in self.blocks.iter().enumerate() {
            let others = add_down(add_down(before[i], after[i + 1]), fixed);
            if others.is_finite() {
                b.hold(-others, w);
            }
            if w.empty {
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// One variable in a polynomial
// ---------------------------------------------------------------------------

/// A row as `sum c_k x^k` in one variable: the ranges of the `c_k`.
fn in_one(row: &Row, x: usize, rest: Iv, w: &Work) -> Vec<Iv> {
    let mut out = vec![exact_add(rest, (-row.slack, 0.0))];
    for (m, &c) in &row.poly {
        let k = m.iter().filter(|&&j| j == x).count();
        let others: Vec<usize> = m.iter().copied().filter(|&j| j != x).collect();
        if out.len() <= k {
            out.resize(k + 1, (0.0, 0.0));
        }
        out[k] = iv_add(out[k], iv_mul(c, w.monomial(&others)));
    }
    out
}

/// An `R > 0` such that `sum c_k x^k > 0` for every `x > R`, with these lower ends of the
/// `c_k`.
///
/// `sum c_k x^k >= x^d (c_d + sum of min(c_k, 0) x^(k-d))` for `x > 0`, and the bracket grows
/// with `x`: once it is positive it stays so.
fn tail(least: &[f64]) -> Option<f64> {
    let (&lead, lower) = least.split_last()?;
    if !(lead > 0.0) || lower.iter().any(|c| c.is_nan() || *c == f64::NEG_INFINITY) {
        return None;
    }
    let positive = |x: f64| {
        // Horner over the negative ones, `x > 0`.
        let mut v = lead;
        for &c in lower.iter().rev() {
            v = add_down(
                if v > 0.0 {
                    mul_down(v, x)
                } else {
                    mul_up(v, x)
                },
                c.min(0.0),
            );
            if v <= 0.0 {
                // Lower ones only take away.
                return false;
            }
        }
        v > 0.0
    };
    let worst = lower.iter().fold(0.0f64, |m, c| m.max(-c));
    let mut high = 1.0 + 2.0 * worst / lead; // Cauchy
    if !(high < 1e15 && positive(high)) {
        return None;
    }
    let mut low = 0.0;
    for _ in 0..60 {
        let mid = 0.5 * low + 0.5 * high;
        if positive(mid) {
            high = mid;
        } else {
            low = mid;
        }
    }
    Some(high)
}

/// The linear rows of a model as an LP.
struct LinearPart {
    sp: SparseCols,
    b: Vec<f64>,
    /// Columns of the model; after them one slack per row.
    n: usize,
    calls: usize,
}

impl LinearPart {
    fn new(model: &ModelRepr, linear: &[Option<Linear>]) -> Option<Self> {
        let n = model.n_vars;
        let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut b = Vec::new();
        for (con, form) in model.constraints.iter().zip(linear) {
            let Some((terms, cst)) = form else { continue };
            let sign = if con.sense == ConstraintSense::Ge {
                -1.0
            } else {
                1.0
            };
            let i = b.len();
            terms.iter().for_each(|&(j, a)| cols[j].push((i, sign * a)));
            // Moved out by what a point may miss the row by.
            let eq = con.sense == ConstraintSense::Eq;
            let slack = ROW_SLACK * con.rhs.abs().max(1.0) + 1e-12 * cst.abs();
            b.push(sign * (con.rhs - cst) + slack);
            if eq {
                // `a x >= rhs - slack` as a second row.
                let i = b.len();
                terms.iter().for_each(|&(j, a)| cols[j].push((i, -a)));
                b.push(cst - con.rhs + slack);
            }
        }
        let size = n.max(b.len());
        if b.is_empty() || size > MAX_LP_SIZE || b.iter().any(|v| !v.is_finite()) {
            return None;
        }
        cols.extend((0..b.len()).map(|i| vec![(i, 1.0)]));
        let mut ptr = vec![0];
        let (mut idx, mut vals) = (Vec::new(), Vec::new());
        for col in cols {
            idx.extend(col.iter().map(|e| e.0));
            vals.extend(col.iter().map(|e| e.1));
            ptr.push(idx.len());
        }
        Some(LinearPart {
            sp: SparseCols::from_csc(ptr, idx, vals),
            b,
            n,
            calls: 0,
        })
    }

    /// At most `sum c x` over the rows and the box, by the dual of an LP.
    fn least(&mut self, c: &[(usize, f64)], w: &Work, deadline: Option<Instant>) -> Option<f64> {
        if self.calls >= MAX_LPS || crate::clock::over(deadline) {
            return None;
        }
        self.calls += 1;
        let m = self.b.len();
        let total = self.n + m;
        let mut cost = vec![0.0; total];
        c.iter().for_each(|&(j, a)| cost[j] += a);
        let end = |v: f64| v.clamp(-LP_INF, LP_INF);
        let mut l: Vec<f64> = w.lo.iter().map(|&v| end(v)).collect();
        let mut u: Vec<f64> = w.hi.iter().map(|&v| end(v)).collect();
        l.resize(total, 0.0);
        u.resize(total, LP_INF);
        let opts = SimplexOptions {
            deadline,
            ..SimplexOptions::default()
        };
        let sol = solve_lp_cols(self.sp.clone(), m, total, &cost, &l, &u, &self.b, &opts);
        if sol.status != LpStatus::Optimal {
            return None;
        }
        let (safe, extra) = crate::bnb::obbt_sweep::certified_probe(
            &sol, &self.sp, &cost, m, total, &self.b, &l, &u, &opts,
        );
        self.calls += extra;
        safe
    }
}

/// The terms of a polynomial of degree 1 with exact coefficients, and its constant.
fn affine(p: &Poly) -> Option<(Vec<(usize, f64)>, f64)> {
    let mut out = (Vec::new(), 0.0);
    for (m, c) in p {
        if c.0 != c.1 {
            return None;
        }
        match m[..] {
            [] => out.1 = c.0,
            [j] => out.0.push((j, c.0)),
            _ => return None,
        }
    }
    Some(out)
}

/// `row` as `A x + B`, if it is linear in `x`.
fn split(row: &Row, x: usize) -> Option<(Poly, Poly)> {
    let (mut a, mut b) = (Poly::new(), Poly::new());
    for (m, &c) in &row.poly {
        match m.iter().filter(|&&j| j == x).count() {
            0 => b.insert(m.clone(), c),
            1 => a.insert(m.iter().copied().filter(|&j| j != x).collect(), c),
            _ => return None,
        };
    }
    Some((a, b))
}

fn range(p: &Poly, w: &Work) -> Iv {
    p.iter()
        .fold((0.0, 0.0), |s, (m, &c)| iv_add(s, iv_mul(c, w.monomial(m))))
}

/// The range of `p` where the linear rows help the box, if it is affine.
fn helped(p: &Poly, r: Iv, lp: &mut Option<LinearPart>, w: &Work, deadline: Option<Instant>) -> Iv {
    let (Some(lp), Some((terms, c))) = (lp.as_mut(), affine(p)) else {
        return r;
    };
    let minus: Vec<(usize, f64)> = terms.iter().map(|&(j, a)| (j, -a)).collect();
    let mut out = r;
    if let Some(v) = lp.least(&terms, w, deadline) {
        out.0 = out.0.max(add_down(v, c));
    }
    if let Some(v) = lp.least(&minus, w, deadline) {
        out.1 = out.1.min(sub_up(c, v));
    }
    if out.0 > out.1 {
        r // no point at all, which is not for this rule to say
    } else {
        out
    }
}

/// The greatest `x` with `a x + b <= 0` for some `a` and `b` in the ranges, `a > 0`.
fn most_of(a: Iv, b: Iv) -> f64 {
    let top = -b.0;
    if top == f64::INFINITY || !(a.0 > 0.0) {
        f64::INFINITY
    } else if top >= 0.0 {
        div_up(top, a.0)
    } else if a.1.is_finite() {
        div_up(top, a.1)
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// The whole model
// ---------------------------------------------------------------------------

/// A sum as a polynomial and the terms that are none.
fn parts(canon: &Canon<'_>, id: NodeId, sign: f64) -> (Poly, Vec<(f64, NodeId)>) {
    let single = [(1.0, id)];
    let (terms, cst) = match &canon.nodes[id] {
        Node::Sum(terms, c) => (&terms[..], *c),
        _ => (&single[..], 0.0),
    };
    let mut p = Poly::new();
    let mut rest = Vec::new();
    if cst != 0.0 {
        p.insert(vec![], (sign * cst, sign * cst));
    }
    for &(c, ch) in terms {
        let c = sign * c;
        match poly(canon, ch).filter(|own| own.values().all(|v| v.0.is_finite() && v.1.is_finite()))
        {
            Some(own) => {
                for (m, v) in own {
                    let at = p.entry(m).or_insert((0.0, 0.0));
                    *at = exact_add(*at, exact_mul((c, c), v));
                }
            }
            None => rest.push((c, ch)),
        }
    }
    p.retain(|_, c| *c != (0.0, 0.0));
    (p, rest)
}

/// Every node the roots read, by number: operands come before what reads them.
fn read_by(canon: &Canon<'_>, roots: impl Iterator<Item = NodeId>) -> BTreeSet<NodeId> {
    let mut seen = BTreeSet::new();
    let mut stack: Vec<NodeId> = roots.collect();
    while let Some(id) = stack.pop() {
        if seen.insert(id) {
            match &canon.nodes[id] {
                Node::Var(_) | Node::Const(_) => {}
                Node::Pow(b, _) | Node::Call(_, b) => stack.push(*b),
                Node::Sum(terms, _) => stack.extend(terms.iter().map(|t| t.1)),
                Node::Prod(factors) => stack.extend(factors.iter().map(|f| f.0)),
            }
        }
    }
    seen
}

/// Continuous columns that are only read inside sines and cosines, with a period of the
/// whole model in each.
///
/// Where `x` is only in arguments `a_k x + ..` and every `a_k` is a whole multiple of `g`,
/// moving `x` by `2 pi / g` changes no value of the model.
fn periodic(canon: &Canon<'_>, roots: &[NodeId], whole: &[bool]) -> Vec<(usize, f64)> {
    let all = read_by(canon, roots.iter().copied());
    // Sums and variables that something else than a sine or a cosine reads.
    let mut plain: BTreeSet<NodeId> = roots.iter().copied().collect();
    for &id in &all {
        match &canon.nodes[id] {
            Node::Var(_) | Node::Const(_) | Node::Call(Func::Sin | Func::Cos, _) => {}
            Node::Pow(b, _) | Node::Call(_, b) => {
                plain.insert(*b);
            }
            Node::Prod(factors) => plain.extend(factors.iter().map(|f| f.0)),
            // Judged by who reads the sum, below.
            Node::Sum(terms, _) => {
                let inner = |t: &&(f64, NodeId)| !matches!(canon.nodes[t.1], Node::Var(_));
                plain.extend(terms.iter().filter(inner).map(|t| t.1));
            }
        }
    }
    let mut slopes: BTreeMap<usize, Option<Vec<f64>>> = BTreeMap::new();
    for &id in &all {
        let mut note = |j: usize, a: f64, good: bool| {
            let own = slopes.entry(j).or_insert_with(|| Some(Vec::new()));
            match own {
                Some(list) if good => list.push(a.abs()),
                _ => *own = None,
            }
        };
        match &canon.nodes[id] {
            Node::Var(j) => {
                if plain.contains(&id) {
                    note(*j, 0.0, false);
                }
            }
            Node::Sum(terms, _) => {
                for &(a, ch) in terms {
                    if let Node::Var(j) = canon.nodes[ch] {
                        note(j, a, !plain.contains(&id));
                    }
                }
            }
            Node::Call(Func::Sin | Func::Cos, b) => {
                if let Node::Var(j) = canon.nodes[*b] {
                    note(j, 1.0, true);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for (j, own) in slopes {
        let Some(own) = own.filter(|o| !o.is_empty() && !whole[j]) else {
            continue;
        };
        let g = own.iter().copied().fold(f64::INFINITY, f64::min);
        // The remainder of two doubles is exact.
        if g > 0.0 && own.iter().all(|a| a % g == 0.0) {
            // 2 pi, rounded up.
            let turn = div_up(mul_up(2.0, std::f64::consts::PI.next_up()), g);
            if turn.is_finite() {
                out.push((j, turn));
            }
        }
    }
    out
}

/// The first row that no integer point of the box keeps: by the quadratic rule alone, on the
/// rows with a product of two integer variables whose squares are there too, and by the gcd of
/// the coefficients on the linear rows of integers alone.
///
/// `100 x^2 + 100 y^2 - 98 x - 98 y - 4 x y` is `-49` at `(0.5, 0.5)` and never negative on
/// integers, so five of those pairs cannot add up to -1. A search has to refute each of the
/// `2^10` corners around the middle to say so (MINLPLib `ball_mk4_05`; 20 and 30 variables in
/// `ball_mk4_10` and `_15`). `2 x - 2 y = 1` has a point in every box that is split off, and
/// without bounds on `x` and `y` there is always another one. Only a proof: the box of a model
/// that has a point stays as it is.
pub fn refuted_on_integers(
    model: &ModelRepr,
    deadline: Option<Instant>,
) -> Result<Option<usize>, BuildRefusal> {
    if model.variables.iter().any(|v| v.size != 1) {
        return Ok(None);
    }
    let whole: Vec<bool> = (model.variables.iter())
        .map(|v| v.var_type != VarType::Continuous)
        .collect();
    let open = |v: f64| match v.abs() >= LP_INF {
        true => v.signum() * f64::INFINITY,
        false => v,
    };
    let mut canon = Canon::new(model, deadline);
    // What the rows with the same terms, or with these times -1, leave their sum.
    let mut sums: BTreeMap<Vec<(usize, u64)>, (f64, f64)> = BTreeMap::new();
    for (i, con) in model.constraints.iter().enumerate() {
        if !whole.contains(&true) || crate::clock::over(deadline) {
            break;
        }
        let form = (model.arena).quadratic_form_until(con.body, MAX_ROW_TERMS, deadline);
        let Some(form) = form else {
            continue;
        };
        if form.quadratic.is_empty() && form.linear.keys().all(|&j| whole[j]) {
            let body = canon.canon(con.body, 0)?;
            let row = Row::of(&canon, (body, con.rhs), 1.0, &whole);
            let Some((terms, k)) = affine(&row.poly).filter(|_| row.rest.is_empty()) else {
                continue;
            };
            let Some(&(_, first)) = terms.first() else {
                continue;
            };
            let s = first.signum();
            let (mut lo, mut up) = match con.sense {
                ConstraintSense::Le => (f64::NEG_INFINITY, -k),
                ConstraintSense::Ge => (-k, f64::INFINITY),
                ConstraintSense::Eq => (-k, -k),
            };
            if s < 0.0 {
                (lo, up) = (-up, -lo);
            }
            let key = terms.iter().map(|&(j, c)| (j, (s * c).to_bits()));
            let sum = (sums.entry(key.collect())).or_insert((f64::NEG_INFINITY, f64::INFINITY));
            *sum = (sum.0.max(lo), sum.1.min(up));
            if no_multiple_within(terms.iter().map(|t| t.1), *sum) {
                return Ok(Some(i));
            }
            continue;
        }
        let q = form.quadratic;
        let square = |j: usize| q.get(&(j, j)).copied().unwrap_or(0.0);
        let pair = |&(a, b): &(usize, usize)| {
            a != b && whole[a] && whole[b] && square(a) * square(b) > 0.0
        };
        if !q.keys().any(pair) {
            continue;
        }
        let body = canon.canon(con.body, 0)?;
        for sign in signs(con.sense) {
            let row = Row::of(&canon, (body, con.rhs), sign, &whole);
            let mut w = Work {
                lo: model.variables.iter().map(|v| open(v.lb[0])).collect(),
                hi: model.variables.iter().map(|v| open(v.ub[0])).collect(),
                whole: &whole,
                empty: false,
            };
            if let (Some(quad), true) = (&row.quad, row.rest.is_empty()) {
                quad.hold(row.slack, 0.0, &mut w);
            }
            if w.empty {
                return Ok(Some(i));
            }
        }
    }
    Ok(None)
}

/// Bounds of `model`, every variable one column, by the rules of this module between
/// rounds of propagation. `Ok(None)` when the time is up before anything is known. No open side
/// of the columns `loose` is closed for being of no use
/// ([`crate::bnb::point_check::Completion::with_loose`]).
pub fn tighten(
    model: &ModelRepr,
    loose: &[usize],
    deadline: Option<Instant>,
) -> Result<Option<PatternBounds>, BuildRefusal> {
    if model.variables.iter().any(|v| v.size != 1) {
        return Ok(None);
    }
    let mut canon = Canon::new(model, deadline);
    let goal = canon.canon(model.objective, 0)?;
    let bodies = (model.constraints.iter())
        .map(|c| canon.canon(c.body, 0))
        .collect::<Result<Vec<_>, _>>()?;
    let whole: Vec<bool> = (model.variables.iter())
        .map(|v| v.var_type != VarType::Continuous)
        .collect();
    let open = |v: f64| {
        if v.abs() >= LP_INF {
            v.signum() * f64::INFINITY
        } else {
            v
        }
    };
    let mut w = Work {
        lo: model.variables.iter().map(|v| open(v.lb[0])).collect(),
        hi: model.variables.iter().map(|v| open(v.ub[0])).collect(),
        whole: &whole,
        empty: false,
    };
    let mut rows = Vec::new();
    for (con, &body) in model.constraints.iter().zip(&bodies) {
        if crate::clock::over(deadline) {
            return Ok(None);
        }
        rows.extend(signs(con.sense).map(|sign| Row::of(&canon, (body, con.rhs), sign, &whole)));
    }
    let linear: Vec<Option<Linear>> = (model.constraints.iter())
        .map(|c| linear_form(model, c.body))
        .collect();
    let mut lp = LinearPart::new(model, &linear);

    let mut out = PatternBounds {
        lo: Vec::new(),
        hi: Vec::new(),
        empty: false,
        periods: Vec::new(),
        dominated: Vec::new(),
        moved: 0,
    };
    let roots: Vec<NodeId> = bodies.iter().copied().chain([goal]).collect();
    for (j, turn) in periodic(&canon, &roots, &whole) {
        let (l, u) = w.at(j);
        let (from, to) = match (l.is_finite(), u.is_finite()) {
            (true, _) => (l, add_up(l, turn)),
            (false, true) => (sub_down(u, turn), u),
            (false, false) => (-0.5 * turn, 0.5 * turn),
        };
        if from > l || to < u {
            (w.lo[j], w.hi[j]) = (from.max(l), to.min(u));
            out.periods.push((j, turn));
        }
    }

    let goal = {
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let (poly, rest) = parts(&canon, goal, sign);
        Row {
            poly,
            rest,
            slack: 0.0,
            quad: None,
        }
    };
    // Variables that a term outside the polynomials reads, or whose value is given elsewhere.
    let hidden: BTreeSet<usize> = {
        let rests = rows.iter().chain([&goal]).flat_map(|r| &r.rest);
        (read_by(&canon, rests.map(|t| t.1)).into_iter())
            .filter_map(|id| match canon.nodes[id] {
                Node::Var(j) => Some(j),
                _ => None,
            })
            .chain(loose.iter().copied())
            .collect()
    };
    // Rows by the variables that are in a product or have several powers.
    let uses: Vec<Vec<(usize, usize)>> = rows
        .iter()
        .map(|r| {
            let mut most: BTreeMap<usize, (usize, usize, bool)> = BTreeMap::new();
            for m in r.poly.keys() {
                for (j, k) in powers(m) {
                    let e = most.entry(j).or_default();
                    *e = (e.0.max(k), e.1 + 1, e.2 || m.len() > k);
                }
            }
            (most.into_iter())
                .filter(|(_, (_, terms, joint))| *terms > 1 || *joint)
                .map(|(j, (d, ..))| (j, d))
                .collect()
        })
        .collect();

    propagate(model, &mut w, deadline);
    for _ in 0..ROUNDS {
        if w.empty || crate::clock::over(deadline) {
            break;
        }
        let before = (w.lo.clone(), w.hi.clone());
        for (row, uses) in rows.iter().zip(&uses) {
            if w.empty || crate::clock::over(deadline) {
                break;
            }
            hold(row, uses, &canon, &mut lp, &mut w, deadline);
        }
        out.moved += moved(&before, &w);
        if w.empty {
            break;
        }
        out.dominated
            .extend(dominate(&rows, &goal, &hidden, &mut w, deadline));
        let worth = moved(&before, &w) > 0;
        if !worth {
            break;
        }
        propagate(model, &mut w, deadline);
    }
    out.moved += out.dominated.len();
    (out.lo, out.hi, out.empty) = (w.lo, w.hi, w.empty);
    Ok(Some(out))
}

/// How many bounds moved by more than [`WORTH`] of the width.
fn moved(before: &(Vec<f64>, Vec<f64>), w: &Work) -> usize {
    let mut count = 0;
    for j in 0..w.lo.len() {
        let width = before.1[j] - before.0[j];
        let far = |a: f64, b: f64| a != b && (!width.is_finite() || (a - b).abs() > WORTH * width);
        count += usize::from(far(before.0[j], w.lo[j]));
        count += usize::from(far(before.1[j], w.hi[j]));
    }
    count
}

/// FBBT from the box. An empty one is left for the caller's own propagation to prove.
fn propagate(model: &ModelRepr, w: &mut Work, deadline: Option<Instant>) {
    let from = (w.lo.iter().zip(&w.hi))
        .map(|(&l, &u)| Interval::new(l, u))
        .collect();
    let to = fbbt_from_until(model, from, 20, 1e-8, deadline);
    if to.iter().any(|t| !(t.lo <= t.hi)) {
        return;
    }
    for (j, t) in to.iter().enumerate() {
        (w.lo[j], w.hi[j]) = (w.lo[j].max(t.lo), w.hi[j].min(t.hi));
    }
}

/// Every rule that keeps all points, on one row.
fn hold(
    row: &Row,
    uses: &[(usize, usize)],
    canon: &Canon<'_>,
    lp: &mut Option<LinearPart>,
    w: &mut Work,
    deadline: Option<Instant>,
) {
    let mut rest = (0.0, 0.0);
    if !row.rest.is_empty() {
        let mut at = vec![(0.0, 0.0); canon.nodes.len()];
        for id in read_by(canon, row.rest.iter().map(|t| t.1)) {
            let v = enclose(&canon.nodes[id], &at, |j| w.at(j));
            at[id] = v;
        }
        for &(c, id) in &row.rest {
            rest = iv_add(rest, iv_mul((c, c), at[id]));
        }
    }
    if let Some(q) = &row.quad {
        q.hold(row.slack, rest.0, w);
    }
    for &(x, degree) in uses {
        // Each reads the whole row: one of MINLPLib parabol_p, over 4,000 variables, took 60 s.
        if w.empty || crate::clock::over(deadline) {
            return;
        }
        if degree >= 2 {
            let c = in_one(row, x, rest, w);
            let up: Vec<f64> = c.iter().map(|c| c.0).collect();
            if let Some(r) = tail(&up) {
                w.below(x, r);
            }
            // The same in `-x`.
            let down = |(k, c): (usize, &Iv)| if k % 2 == 1 { -c.1 } else { c.0 };
            let down: Vec<f64> = c.iter().enumerate().map(down).collect();
            if let Some(r) = tail(&down) {
                w.above(x, -r);
            }
            continue;
        }
        let Some((a, b)) = split(row, x) else {
            continue;
        };
        let mut at = range(&a, w);
        let mut b_at = iv_add(iv_add(range(&b, w), rest), (-row.slack, 0.0));
        let undecided = at.0 <= 0.0 && at.1 >= 0.0;
        let ends = (w.lo[x] == f64::NEG_INFINITY, w.hi[x] == f64::INFINITY);
        // An LP only where it can close a side.
        if undecided && (ends.0 || ends.1) {
            at = helped(&a, at, lp, w, deadline);
        }
        if (at.0 > 0.0 && ends.1 || at.1 < 0.0 && ends.0) && b_at.0 == f64::NEG_INFINITY {
            let own = helped(&b, range(&b, w), lp, w, deadline);
            b_at = iv_add(iv_add(own, rest), (-row.slack, 0.0));
        }
        if at.0 > 0.0 {
            w.below(x, most_of(at, b_at));
        } else if at.1 < 0.0 {
            // `(-a) (-x) + b <= 0`
            w.above(x, -most_of((-at.1, -at.0), b_at));
        }
    }
}

/// Close open sides that a variable gains nothing from.
///
/// Take `x`, open above, whose objective coefficient is never negative. If every row either
/// has `A >= 0`, so that a smaller `x` keeps it, or holds for all `x >= U` whatever the other
/// variables are, a point with `x > U` stays feasible with `x = U`, and is no worse. The second
/// holds for `A (x - R) <= 0` with `A <= 0` and `U = R`, and for `A < 0` with a bounded `B`.
fn dominate(
    rows: &[Row],
    goal: &Row,
    hidden: &BTreeSet<usize>,
    w: &mut Work,
    deadline: Option<Instant>,
) -> Vec<usize> {
    let mut out = Vec::new();
    for x in 0..w.lo.len() {
        let ends = (w.lo[x] == f64::NEG_INFINITY, w.hi[x] == f64::INFINITY);
        if hidden.contains(&x) || !(ends.0 || ends.1) {
            continue;
        }
        if crate::clock::over(deadline) {
            break; // each reads every row
        }
        let Some((c, _)) = split(goal, x) else {
            continue;
        };
        let c = range(&c, w);
        for (sign, is_open) in [(1.0, ends.1), (-1.0, ends.0)] {
            // Seen from `sign x`.
            let turned = |r: Iv| if sign < 0.0 { (-r.1, -r.0) } else { r };
            if !is_open || !(turned(c).0 >= 0.0) {
                continue;
            }
            let least = if sign > 0.0 { w.lo[x] } else { -w.hi[x] };
            let mut enough = Some(least);
            for row in rows {
                if !row.poly.keys().any(|m| m.contains(&x)) {
                    continue;
                }
                let need = split(row, x).and_then(|(a, b)| {
                    let at = turned(range(&a, w));
                    if at.0 >= 0.0 {
                        return Some(f64::NEG_INFINITY);
                    }
                    if !(at.1 <= 0.0) {
                        return None;
                    }
                    if let Some(r) = root(&a, &b).filter(|_| row.rest.is_empty()) {
                        return Some(sign * r);
                    }
                    let rest = !row.rest.is_empty();
                    let top = range(&b, w).1;
                    (at.1 < 0.0 && !rest && top.is_finite()).then(|| div_up(top.max(0.0), -at.1))
                });
                enough = enough.zip(need).map(|(e, n)| e.max(n));
                if enough.is_none() {
                    break;
                }
            }
            let Some(u) = enough.filter(|u| u.is_finite()) else {
                continue;
            };
            // Kept away from the edge, for what a point may miss the rows by.
            let u = add_up(u, ROW_SLACK * u.abs().max(1.0));
            let u = if w.whole[x] { u.ceil() } else { u };
            if sign > 0.0 {
                w.hi[x] = u.max(w.lo[x]);
            } else {
                w.lo[x] = (-u).min(w.hi[x]);
            }
            out.push(x);
            break; // the other side is another question, for the next round
        }
    }
    out
}

/// The number `r` with `b = -r a` exactly.
fn root(a: &Poly, b: &Poly) -> Option<f64> {
    if a.is_empty() || a.len() != b.len() {
        return if b.is_empty() && !a.is_empty() {
            Some(0.0)
        } else {
            None
        };
    }
    let mut r = None;
    for (m, c) in a {
        let d = b.get(m)?;
        if c.0 != c.1 || d.0 != d.1 {
            return None;
        }
        let own = -d.0 / c.0;
        if *r.get_or_insert(own) != own || exact_mul(*c, (-own, -own)) != *d {
            return None;
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{BinOp, ConstraintRepr, ExprArena, ExprNode, VarInfo};

    /// `min x` with `x y >= 1`, `x >= 0` open above, and `1 <= y <= 2`.
    fn model() -> ModelRepr {
        let mut arena = ExprArena::new();
        let mut ids = Vec::new();
        for (index, name) in ["x", "y"].into_iter().enumerate() {
            ids.push(arena.add(ExprNode::Variable {
                name: name.into(),
                index,
                size: 1,
                shape: vec![],
            }));
        }
        let (op, left, right) = (BinOp::Mul, ids[0], ids[1]);
        let body = arena.add(ExprNode::BinaryOp { op, left, right });
        let var = |name: &str, offset, lb, ub| VarInfo {
            name: name.into(),
            var_type: VarType::Continuous,
            offset,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        };
        ModelRepr {
            arena,
            objective: ids[0],
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Ge,
                rhs: 1.0,
                name: None,
            }],
            variables: vec![var("x", 0, 0.0, f64::INFINITY), var("y", 1, 1.0, 2.0)],
            n_vars: 2,
        }
    }

    /// Each rule reads the whole row for each of its variables, and each row for each open
    /// side: on MINLPLib parabol_p one call took 60 s of a limit of 30 s.
    #[test]
    fn the_rules_stop_at_the_deadline() {
        let m = model();
        let mut canon = Canon::new(&m, None);
        let goal = canon.canon(m.objective, 0).unwrap();
        let body = canon.canon(m.constraints[0].body, 0).unwrap();
        let row = |id, sign, side: f64| {
            let (mut poly, rest) = parts(&canon, id, sign);
            if side != 0.0 {
                poly.insert(vec![], (side, side));
            }
            Row {
                poly,
                rest,
                slack: 0.0,
                quad: None,
            }
        };
        let (rows, goal) = ([row(body, -1.0, 1.0)], row(goal, 1.0, 0.0));
        let whole = [false; 2];
        let after = |deadline| {
            let mut w = Work {
                lo: vec![0.0, 1.0],
                hi: vec![f64::INFINITY, 2.0],
                whole: &whole,
                empty: false,
            };
            hold(
                &rows[0],
                &[(0, 1), (1, 1)],
                &canon,
                &mut None,
                &mut w,
                deadline,
            );
            let closed = dominate(&rows, &goal, &BTreeSet::new(), &mut w, deadline);
            (w.lo[0], w.hi[0], closed.len())
        };
        let (low, high, closed) = after(None);
        assert!((low - 0.5).abs() < 1e-9 && high.is_finite() && closed == 1);
        assert_eq!(after(Some(Instant::now())), (0.0, f64::INFINITY, 0));
    }
}
