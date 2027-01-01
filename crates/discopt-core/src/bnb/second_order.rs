//! Is a point the best of a whole box? One matrix for the answer.
//!
//! Let `x0` satisfy the first-order conditions with multipliers `k`, and let `L` be the Lagrange
//! function at them. For every feasible `x = x0 + d` of a box, `f(x) = L(x)`, and
//!
//! ```text
//! f(x) - f(x0) = L'(x0) d + 1/2 d' H d,    H = integral of 2 (1 - t) L''(x0 + t d)
//! 0 = c(x) - c(x0) = J d,                  J = integral of c'(x0 + t d)
//! ```
//!
//! over `t` from 0 to 1, both exact. Nothing is known of `H` and `J` but the box, so they are
//! interval matrices. If `d' H d >= 0` holds for all that `J d = 0` allows, whatever `H` and `J`
//! are in their intervals, no point of the box is better than `x0`, and no tree is needed. `x` and
//! `x0` are both feasible; the line between them need not be, which is why this asks nothing of
//! the set of feasible points.
//!
//! The line is cut into [`SLICES`]. In the part up to `t` only the box drawn in to `x0` by `t`
//! matters, and `2 (1 - t)` weighs the near parts more, so the intervals are about a third as wide
//! as over the box itself.
//!
//! `J d = 0` is solved for as many entries of `d` as there are rows: `d_y = Y d_u`, with `Y` in an
//! interval matrix by a preconditioned system whose error part has a spectral radius below 1. What
//! is left is an interval matrix in `d_u`, which is positive semidefinite if its middle exceeds a
//! diagonal that outweighs the rest. Which entries follow is free; those that only appear where
//! the slopes do not move are the better ones, as a rule.
//!
//! That a neighbourhood of such a point can be excluded from a search is known (Schichl and
//! Neumaier 2005, *SIAM J. Numer. Anal.* 42; Schichl, Markót and Neumaier 2014, *J. Global Optim.*
//! 59); there the region is found around the point. Here the box is given and the question is
//! whether all of it goes at once.
//!
//! Every number of the proof is rounded to the safe side. The inverse and the solution of the
//! middle system are only numbers: whatever they are, the error terms cover what they miss.

#![allow(clippy::neg_cmp_op_on_partial_ord)] // a NaN must count as not proven

use crate::bnb::curvature::Curved;
use crate::bnb::pattern_bounds::definite;
use crate::bnb::spatial_build::{iv_add, iv_mul, Iv};
use crate::clock::{self, Instant};
use crate::expr::{ConstraintSense, ExprId, ModelRepr, ObjectiveSense};
use crate::presolve::directed::{add_down, add_up, div_down, mul_up, sub_down, sub_up};
use std::collections::BTreeMap;

/// Parts of the line; a power of two, so that their ends and weights are exact.
const SLICES: usize = 16;
/// Most variables, with one for each row that is not an equation.
pub const MOST: usize = 400;
/// Least entry of a scaled system that one variable is solved by.
const PIVOT: f64 = 1e-9;
/// How far a row may be from its side, for each 1 of it, and still count as at it.
const ACTIVE: f64 = 1e-6;
/// Room for the rounding of a sum of products, in units of the last place for each term.
const UNIT: f64 = 4.0 * f64::EPSILON;

/// A matrix by rows.
#[derive(Clone)]
struct Mat {
    n: usize,
    m: usize,
    a: Vec<f64>,
}

impl Mat {
    fn zero(n: usize, m: usize) -> Mat {
        Mat {
            n,
            m,
            a: vec![0.0; n * m],
        }
    }

    fn from(n: usize, m: usize, f: impl Fn(usize, usize) -> f64) -> Mat {
        let a = (0..n).flat_map(|i| (0..m).map(move |j| (i, j)));
        Mat {
            n,
            m,
            a: a.map(|(i, j)| f(i, j)).collect(),
        }
    }

    fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.m + j]
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.a[i * self.m..(i + 1) * self.m]
    }

    fn map(&self, f: impl Fn(f64) -> f64) -> Mat {
        Mat {
            a: self.a.iter().map(|&v| f(v)).collect(),
            ..*self
        }
    }

    fn abs(&self) -> Mat {
        self.map(f64::abs)
    }

    fn plus(&self, o: &Mat) -> Mat {
        let a = self.a.iter().zip(&o.a).map(|(a, b)| a + b).collect();
        Mat { a, ..*self }
    }

    fn turned(&self) -> Mat {
        Mat::from(self.m, self.n, |i, j| self.at(j, i))
    }

    fn times(&self, o: &Mat) -> Mat {
        let mut out = Mat::zero(self.n, o.m);
        for i in 0..self.n {
            let to = &mut out.a[i * o.m..(i + 1) * o.m];
            for (k, &c) in self.row(i).iter().enumerate() {
                if c != 0.0 {
                    to.iter_mut().zip(o.row(k)).for_each(|(t, v)| *t += c * v);
                }
            }
        }
        out
    }

    /// What no entry of an exact result exceeds, where this was computed from numbers that are not
    /// negative, in at most `terms` sums and a few products each.
    fn above(self, terms: usize) -> Mat {
        let up = 1.0 + (terms + 8) as f64 * UNIT;
        self.map(|v| v * up + f64::MIN_POSITIVE)
    }
}

/// The solution of `a x = b` for each column of `b`, by elimination with exchanges of rows.
fn solved(mut a: Mat, mut b: Mat) -> Option<Mat> {
    let n = a.n;
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a.at(i, k).abs().total_cmp(&a.at(j, k).abs()))?;
        if !(a.at(p, k).abs() > 0.0) {
            return None;
        }
        if p != k {
            (0..n).for_each(|j| a.a.swap(k * n + j, p * n + j));
            (0..b.m).for_each(|j| b.a.swap(k * b.m + j, p * b.m + j));
        }
        let (above, below) = a.a.split_at_mut((k + 1) * n);
        let (b_above, b_below) = b.a.split_at_mut((k + 1) * b.m);
        let (own, b_own) = (&above[k * n..], &b_above[k * b.m..]);
        let rows = below.chunks_mut(n).zip(b_below.chunks_mut(b.m.max(1)));
        for (row, b_row) in rows {
            let c = row[k] / own[k];
            if c != 0.0 {
                (row[k..].iter_mut().zip(&own[k..])).for_each(|(t, v)| *t -= c * v);
                b_row.iter_mut().zip(b_own).for_each(|(t, v)| *t -= c * v);
            }
        }
    }
    for k in (0..n).rev() {
        for j in 0..b.m {
            let s: f64 = (k + 1..n).map(|i| a.at(k, i) * b.at(i, j)).sum();
            b.a[k * b.m + j] = (b.at(k, j) - s) / a.at(k, k);
        }
    }
    b.a.iter().all(|v| v.is_finite()).then_some(b)
}

/// `2 ^ k` for a whole `k`, by products, which are exact; 0 if `k` is not a small number.
fn two_to(k: f64) -> f64 {
    if k.abs() < 1000.0 {
        2f64.powi(k as i32)
    } else {
        0.0
    }
}

fn widest(v: Iv) -> f64 {
    v.0.abs().max(v.1.abs())
}

fn middle(v: Iv) -> (f64, f64) {
    let m = 0.5 * v.0 + 0.5 * v.1;
    (m, sub_up(v.1, m).max(sub_up(m, v.0)).max(0.0))
}

/// A row with a multiplier: `body + slack side = rhs`, with a slack from 0 up.
struct Row {
    body: ExprId,
    rhs: f64,
    k: f64,
    /// 1 for `<=`, -1 for `>=`, 0 for an equation.
    side: f64,
    /// The body less its side at the point.
    miss: Iv,
}

/// A point with multipliers of the rows, ready to be compared with a box.
pub struct Stationary<'a> {
    model: &'a ModelRepr,
    x: Vec<f64>,
    sign: f64,
    rows: Vec<Row>,
    /// The Lagrange function and its slopes at the point.
    value: Iv,
    slopes: Vec<Iv>,
}

/// The matrices over the lines from the point to a box, in units of the box.
struct Averages {
    /// The columns that can move: variables, then slacks by their number after them.
    of: Vec<usize>,
    h: (Mat, Mat),
    j: (Mat, Mat),
    miss: Vec<f64>,
    /// What the slopes at the point may take away.
    lost: f64,
}

impl<'a> Stationary<'a> {
    /// `x` with one multiplier `k` for each row, for the sum of the objective (negated where it is
    /// maximised) and `k (body - rhs)`. `None` if a variable is not a continuous number, for more
    /// than [`MOST`] of them, or where a function that is used is not smooth at `x`.
    pub fn new(model: &'a ModelRepr, x: &[f64], k: &[f64]) -> Option<Self> {
        let plain = |v: &crate::expr::VarInfo| {
            v.size == 1 && v.var_type == crate::expr::VarType::Continuous
        };
        let fits = model.n_vars <= MOST && x.len() == model.n_vars;
        if !fits || k.len() != model.constraints.len() || !model.variables.iter().all(plain) {
            return None;
        }
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let at: Vec<Iv> = x.iter().map(|&v| (v, v)).collect();
        let mut all = Curved::default();
        let add = |all: &mut Curved, c: f64, o: &Curved| {
            all.v = iv_add(all.v, iv_mul((c, c), o.v));
            for (&j, &g) in &o.g {
                let s = all.g.entry(j).or_insert((0.0, 0.0));
                *s = iv_add(*s, iv_mul((c, c), g));
            }
        };
        add(
            &mut all,
            sign,
            &Curved::expression(&model.arena, model.objective, &at)?,
        );
        let mut rows = Vec::new();
        for (c, &k) in model.constraints.iter().zip(k) {
            let side = match c.sense {
                ConstraintSense::Eq => 0.0,
                ConstraintSense::Le if k > 0.0 => 1.0,
                ConstraintSense::Ge if k < 0.0 => -1.0,
                _ => continue,
            };
            let own = Curved::expression(&model.arena, c.body, &at)?;
            let miss = iv_add(own.v, (-c.rhs, -c.rhs));
            // The multiplier of a row with room is noise.
            if side != 0.0 && side * middle(miss).0 < -ACTIVE * c.rhs.abs().max(1.0) {
                continue;
            }
            add(&mut all, k, &Curved { v: miss, ..own });
            rows.push(Row {
                body: c.body,
                rhs: c.rhs,
                k,
                side,
                miss,
            });
        }
        let slacks = rows.iter().filter(|r| r.side != 0.0).count();
        let slopes = (0..model.n_vars).map(|j| all.g.get(&j).copied().unwrap_or((0.0, 0.0)));
        (model.n_vars + slacks <= MOST && k.iter().all(|v| v.is_finite())).then(|| Stationary {
            model,
            x: x.to_vec(),
            sign,
            value: all.v,
            slopes: slopes.collect(),
            rows,
        })
    }

    /// A number that the objective (negated where it is maximised) is not below at any feasible
    /// point with each variable between `lo` and `hi`. `None` if this does not show, which says
    /// nothing. Where it is given, it is the value at the point but for what the conditions are
    /// missed by.
    pub fn bound(&self, lo: &[f64], hi: &[f64], deadline: Option<Instant>) -> Option<f64> {
        let all = self.averages(lo, hi)?;
        let base = sub_down(self.value.0, all.lost);
        let sure = all.sure();
        // Ways to choose what follows: what is sure first, then by the width alone, then what is
        // hardly bent.
        let bent = |i: usize| all.h.0.at(i, i).max(0.0);
        let most = (0..all.of.len()).map(bent).fold(0.0, f64::max);
        let ways: [&dyn Fn(usize) -> f64; 3] =
            [&|i| if sure[i] { 1.0 } else { 0.01 }, &|_| 1.0, &|i| {
                1.0 / bent(i).max(1e-6 * most).sqrt()
            }];
        for way in ways {
            if clock::over(deadline) {
                return None;
            }
            match all.holds(way) {
                Ok(lost) => {
                    let bound = sub_down(base, lost);
                    return (bound > f64::NEG_INFINITY).then_some(bound);
                }
                Err(Open::Bent) => return None,
                Err(Open::Wide) => {}
            }
        }
        None
    }

    fn averages(&self, lo: &[f64], hi: &[f64]) -> Option<Averages> {
        let n = self.x.len();
        // What each column can move by.
        let mut moves: Vec<Iv> = (0..n)
            .map(|j| match lo[j] == self.x[j] && hi[j] == self.x[j] {
                true => (0.0, 0.0),
                false => (sub_down(lo[j], self.x[j]), sub_up(hi[j], self.x[j])),
            })
            .collect();
        let mut slack = Vec::new();
        let whole: Vec<Iv> = (0..n)
            .map(|j| (lo[j].min(self.x[j]), hi[j].max(self.x[j])))
            .collect();
        for (r, row) in self.rows.iter().enumerate() {
            if row.side != 0.0 {
                let body = Curved::expression(&self.model.arena, row.body, &whole)?.v;
                let most = if row.side > 0.0 {
                    sub_up(row.rhs, body.0)
                } else {
                    sub_up(body.1, row.rhs)
                };
                slack.push(r);
                moves.push((0.0, most.max(0.0)));
            }
        }
        if !moves.iter().all(|m| widest(*m) < 1e15 && m.0 <= m.1) {
            return None;
        }
        let of: Vec<usize> = (0..moves.len())
            .filter(|&i| widest(moves[i]) > 0.0)
            .collect();
        let place: BTreeMap<usize, usize> = of.iter().copied().zip(0..).collect();
        let far: Vec<f64> = of.iter().map(|&i| widest(moves[i])).collect();
        let scale: Vec<f64> = far.iter().map(|w| two_to(w.log2().ceil())).collect();
        if !scale.iter().zip(&far).all(|(s, w)| s >= w && s.is_normal()) {
            return None;
        }
        let m = of.len();
        let (mut h, mut j) = (
            vec![(0.0, 0.0); m * m],
            BTreeMap::<(usize, usize), Iv>::new(),
        );
        for q in 0..SLICES {
            let (a, b) = (q as f64 / SLICES as f64, (q + 1) as f64 / SLICES as f64);
            let weight = (2.0 * b - b * b) - (2.0 * a - a * a);
            let part: Vec<Iv> = (0..n)
                .map(|i| {
                    let m = iv_mul((a, b), moves[i]);
                    (add_down(self.x[i], m.0), add_up(self.x[i], m.1))
                })
                .collect();
            let mut bend = |k: f64, o: &Curved| {
                for (&(r, c), &v) in &o.h {
                    if let (Some(&r), Some(&c)) = (place.get(&r), place.get(&c)) {
                        let own = iv_mul(iv_mul((k, k), (weight, weight)), v);
                        h[r * m + c] = iv_add(h[r * m + c], own);
                    }
                }
            };
            let arena = &self.model.arena;
            bend(
                self.sign,
                &Curved::expression(arena, self.model.objective, &part)?,
            );
            for (r, row) in self.rows.iter().enumerate() {
                let own = Curved::expression(arena, row.body, &part)?;
                bend(row.k, &own);
                for (i, &g) in &own.g {
                    if let Some(&i) = place.get(i) {
                        let s = j.entry((r, i)).or_insert((0.0, 0.0));
                        *s = iv_add(*s, iv_mul((b - a, b - a), g));
                    }
                }
            }
        }
        for (s, &r) in slack.iter().enumerate() {
            if let Some(&i) = place.get(&(n + s)) {
                j.insert((r, i), (self.rows[r].side, self.rows[r].side));
            }
        }
        let mut lost = 0.0;
        for (p, &i) in of.iter().enumerate() {
            let slope = match i.checked_sub(n) {
                None => self.slopes[i],
                Some(s) => {
                    let k = self.rows[slack[s]].k.abs();
                    (k, k)
                }
            };
            // The diagonal at its lower end: more there is only better. A slope that holds the
            // column at its end is worth a square, as it moves at most so far.
            let d = &mut h[p * m + p];
            d.1 = d.0;
            let (away, m) = (moves[i], far[p]);
            let held = if away.0 >= 0.0 {
                slope.0
            } else if away.1 <= 0.0 {
                -slope.1
            } else {
                -1.0
            };
            if held >= 0.0 {
                d.0 = add_down(d.0, div_down(2.0 * held, m));
                d.1 = d.0;
            } else {
                lost = add_up(lost, (-iv_mul(slope, away).0).max(0.0));
            }
        }
        let (mut hm, mut hr) = (Mat::zero(m, m), Mat::zero(m, m));
        for r in 0..m {
            for c in 0..=r {
                let (v, s) = (middle(h[r * m + c]), scale[r] * scale[c]);
                for at in [r * m + c, c * m + r] {
                    (hm.a[at], hr.a[at]) = (v.0 * s, v.1 * s);
                }
            }
        }
        let rows = self.rows.len();
        let (mut jm, mut jr) = (Mat::zero(rows, m), Mat::zero(rows, m));
        for (&(r, c), &v) in &j {
            let v = middle(v);
            (jm.a[r * m + c], jr.a[r * m + c]) = (v.0 * scale[c], v.1 * scale[c]);
        }
        // Rows by a power of two, so that their largest entry is about 1.
        let mut miss: Vec<f64> = self.rows.iter().map(|r| widest(r.miss)).collect();
        for (r, miss) in miss.iter_mut().enumerate() {
            let most = jm.row(r).iter().fold(0.0f64, |s, v| s.max(v.abs()));
            let by = two_to(-most.log2().round());
            if most > 0.0 && by.is_normal() {
                let own = r * m..(r + 1) * m;
                jm.a[own.clone()].iter_mut().for_each(|v| *v *= by);
                jr.a[own].iter_mut().for_each(|v| *v *= by);
                *miss *= by;
            }
        }
        let fine = [&hm, &hr, &jm, &jr];
        (fine.iter().all(|a| a.a.iter().all(|v| v.is_finite()))).then_some(Averages {
            of,
            h: (hm, hr),
            j: (jm, jr),
            miss,
            lost,
        })
    }
}

impl Averages {
    /// The columns whose slopes do not move.
    fn sure(&self) -> Vec<bool> {
        let (jm, jr) = &self.j;
        let most = |a: &Mat, i: usize| (0..a.n).fold(0.0f64, |s, r| s.max(a.at(r, i).abs()));
        (0..self.of.len())
            .map(|i| most(jr, i) <= 1e-9 * most(jm, i))
            .collect()
    }

    /// Rows, and the columns that follow by them: always the largest entry that is left, with the
    /// columns weighted.
    fn followers(&self, weight: &dyn Fn(usize) -> f64) -> Vec<(usize, usize)> {
        let m = self.of.len();
        let mut a = Mat::from(self.j.0.n, m, |r, c| self.j.0.at(r, c) * weight(c));
        for r in 0..a.n {
            let norm = a.row(r).iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 0.0 {
                a.a[r * m..(r + 1) * m].iter_mut().for_each(|v| *v /= norm);
            }
        }
        let mut free: Vec<bool> = vec![true; a.n];
        let mut out = Vec::new();
        while out.len() < a.n.min(m) {
            let entry = |r: usize| {
                let c = (0..m).max_by(|&i, &j| a.at(r, i).abs().total_cmp(&a.at(r, j).abs()));
                c.map(|c| (a.at(r, c).abs(), r, c))
            };
            let best = ((0..a.n).filter(|&r| free[r]))
                .filter_map(entry)
                .max_by(|p, q| p.0.total_cmp(&q.0));
            let Some((_, p, c)) = best.filter(|b| b.0 > PIVOT) else {
                break;
            };
            free[p] = false;
            out.push((p, c));
            let own = a.row(p).to_vec();
            for r in (0..a.n).filter(|&r| free[r]) {
                let by = a.at(r, c) / own[c];
                if by != 0.0 {
                    let to = &mut a.a[r * m..(r + 1) * m];
                    to.iter_mut().zip(&own).for_each(|(t, v)| *t -= by * v);
                    to[c] = 0.0;
                }
            }
        }
        out
    }

    /// Is `d' H d >= 0` but for a constant, for all `d` in units of the box with `J d` as it is?
    /// That constant, halved.
    fn holds(&self, weight: &dyn Fn(usize) -> f64) -> Result<f64, Open> {
        let ((hm, hr), (jm, jr)) = (&self.h, &self.j);
        let follow = self.followers(weight);
        let (rows, dep): (Vec<usize>, Vec<usize>) = follow.into_iter().unzip();
        let free: Vec<usize> = (0..self.of.len()).filter(|i| !dep.contains(i)).collect();
        let (k, u) = (dep.len(), free.len());
        let part = |a: &Mat, c: &[usize]| Mat::from(k, c.len(), |i, j| a.at(rows[i], c[j]));
        let (ym, yr) = (part(jm, &dep), part(jr, &dep));
        let (um, ur) = (part(jm, &free), part(jr, &free));
        let y = solved(ym.clone(), um.map(|v| -v)).ok_or(Open::Wide)?;
        // The form in `d_u` for the middles. If that one bends down somewhere, it does so for
        // whatever is free.
        let order: Vec<usize> = free.iter().chain(&dep).copied().collect();
        let n = order.len();
        let of = |a: &Mat| Mat::from(n, n, |i, j| a.at(order[i], order[j]));
        let (hm, hr) = (of(hm), of(hr));
        let z = Mat::from(n, u, |i, j| match i.checked_sub(u) {
            None => f64::from(u8::from(i == j)),
            Some(i) => y.at(i, j),
        });
        let g = hm.times(&z);
        let form = z.turned().times(&g);
        if u > 0 && !outweighed(&form, &Mat::zero(u, u)) {
            return Err(Open::Bent);
        }
        let one = Mat::from(k, k, |i, j| f64::from(u8::from(i == j)));
        let c = solved(ym.clone(), one.clone()).ok_or(Open::Wide)?;
        let (ca, ya) = (c.abs(), y.abs());
        let spread =
            |m: &Mat, r: &Mat, terms: usize| m.abs().map(|v| v * (terms + 8) as f64 * UNIT).plus(r);
        // `d_y = y d_u + e` with `|e| <= off |e| + from |d_u| + |c| miss`.
        let near = c.times(&ym);
        let near = Mat::from(k, k, |i, j| (near.at(i, j) - one.at(i, j)).abs());
        let off = near.plus(&ca.times(&spread(&ym, &yr, k))).above(2 * k);
        let left = um.plus(&ym.times(&y)).abs().plus(&spread(&um, &ur, k));
        let left = left.plus(&spread(&ym, &yr, k).times(&ya)).above(2 * k);
        let from = ca.times(&left).above(k);
        // `v` with `v >= 1 + off v` shows that the sum of the powers of `off` is finite.
        let system = Mat::from(k, k, |i, j| one.at(i, j) - off.at(i, j));
        let v = solved(system.clone(), Mat::from(k, 1, |_, _| 1.0)).ok_or(Open::Wide)?;
        let sum = off.times(&v.abs()).above(k);
        if !(0..k).all(|i| sub_down(v.at(i, 0), sum.at(i, 0)) >= 0.5) {
            return Err(Open::Wide);
        }
        let miss = Mat::from(k, 1, |i, _| self.miss[rows[i]]);
        let most = (ca.times(&miss).above(k).a.iter()).fold(0.0f64, |s, &v| s.max(v));
        let t = v.map(|v| mul_up(2.0 * most, v));
        // Spread of `y`, with something added until it is shown to be enough.
        let first = solved(system, from.clone()).ok_or(Open::Wide)?;
        let size = |j: usize| (0..k).fold(0.0f64, |s, i| s.max(from.at(i, j)));
        let more: Vec<f64> = (0..u).map(|j| 1e-9 * size(j) + f64::MIN_POSITIVE).collect();
        let wide = Mat::from(k, u, |i, j| first.at(i, j).max(0.0) + more[j] * v.at(i, 0));
        let need = from.plus(&off.times(&wide)).above(k);
        if !wide.a.iter().zip(&need.a).all(|(a, b)| a >= b) {
            return Err(Open::Wide);
        }
        // What the form may be off by.
        let za = z.abs();
        let round = spread(&hm, &hr, 2 * n);
        let slope = g.abs().plus(&round.times(&za)).above(2 * n);
        let slope = Mat::from(k, u, |i, j| slope.at(u + i, j));
        let inner = Mat::from(k, k, |i, j| hm.at(u + i, u + j).abs() + hr.at(u + i, u + j));
        let cross = wide.turned().times(&slope).above(k);
        let twice = wide.turned().times(&inner.times(&wide)).above(2 * k);
        let rest = za.turned().times(&round.times(&za)).above(2 * n);
        let rest = Mat::from(u, u, |i, j| {
            let both = rest.at(i, j).max(rest.at(j, i)) + twice.at(i, j).max(twice.at(j, i));
            // Half of each of `form` and its transpose is used below.
            let own = form.at(i, j).abs().max(form.at(j, i).abs());
            both + (cross.at(i, j) + cross.at(j, i)) + f64::EPSILON * own
        })
        .above(8);
        // Each `|d_u|` is at most 1.
        let ones = Mat::from(u, 1, |_, _| 1.0);
        let pull = slope.plus(&inner.times(&wide)).times(&ones);
        let own = t.turned().times(&inner.times(&t)).above(4 * n);
        let lost = t.turned().times(&pull).above(4 * n);
        let lost = add_up(
            mul_up(2.0, lost.a.first().copied().unwrap_or(0.0)),
            own.a[0],
        );
        let shown = u == 0 || outweighed(&form, &rest);
        shown.then_some(0.5 * lost).ok_or(Open::Wide)
    }
}

/// Why nothing is shown for a box.
enum Open {
    /// The middle matrices alone bend down.
    Bent,
    /// The matrices can be too far from their middles for this choice of what is free.
    Wide,
}

/// Is `form + e` positive semidefinite for every symmetric `e` with entries of at most `rest`?
fn outweighed(form: &Mat, rest: &Mat) -> bool {
    let n = form.n;
    let scale: Vec<f64> = (0..n)
        .map(|i| two_to((-0.5 * form.at(i, i).log2()).round()))
        .collect();
    if !scale.iter().all(|s| s.is_normal()) {
        return false;
    }
    let by = |a: &Mat| Mat::from(n, n, |i, j| a.at(i, j) * (scale[i] * scale[j]));
    let (form, rest) = (by(form), by(rest));
    let form = Mat::from(n, n, |i, j| 0.5 * form.at(i, j) + 0.5 * form.at(j, i));
    // `d' e d <= sum_i d_i^2 (rest v)_i / v_i` for every `v > 0`. With an eigenvector of `rest` in
    // units of the diagonal, each of these takes the same part of its entry there.
    let unit: Vec<f64> = (0..n).map(|i| 1.0 / form.at(i, i).sqrt()).collect();
    let even = Mat::from(n, n, |i, j| rest.at(i, j) * (unit[i] * unit[j]));
    let mut v = Mat::from(n, 1, |_, _| 1.0);
    for _ in 0..60 {
        let next = even.times(&v);
        let most = next.a.iter().fold(0.0f64, |s, &v| s.max(v));
        if !(most > 0.0) {
            break;
        }
        v = Mat::from(n, 1, |i, _| {
            (v.at(i, 0) * (next.at(i, 0) / most + 1e-9)).sqrt()
        });
    }
    let v = Mat::from(n, 1, |i, _| v.at(i, 0) * unit[i]);
    let sum = rest.times(&v).above(n);
    let mut a = form.a;
    for i in 0..n {
        let own = (sum.at(i, 0) / v.at(i, 0)) * (1.0 + 4.0 * UNIT);
        a[i * n + i] = sub_down(a[i * n + i], own);
    }
    definite(&a, n).is_some()
}
