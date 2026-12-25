//! The least value of a quadratic function on a box, proved from below (#2610).
//!
//! For `min f(x)` over rows `l <= c(x) <= u` and a box, and any multipliers `k` of which
//! `k_i > 0` uses `u_i` and `k_i < 0` uses `l_i`, every feasible `y` has
//! `f(y) >= L(y) = f(y) + sum k_i (c_i(y) - side_i)` (Falk 1969). Nothing there is convex.
//! If `L` is, its tangent at any `s` lies below it, and the least value of the tangent on
//! the box is a bound for the model.
//!
//! `L = y'My + g'y + c` is summed exactly, in fractions, so the sum needs no allowance. `M`
//! is singular at a tight solution, and a proof in doubles then only shows
//! `M >= -d I`. With `w` the widths of the box and `D = diag(w)`, `D M D >= -d I` costs `d` per
//! variable: `(y - s)' M (y - s) >= -d sum_j ((y_j - s_j) / w_j)^2`. The bound pays
//! for that. A variable without bounds needs a definite block, which may cost it nothing.
//!
//! So the multipliers and `s` can come from anywhere. After `_relax/convexity/lagrangian.py`,
//! which has the credits: sufficiency by Moré (1993) and Jeyakumar, Rubinov and Wu (2007), the
//! shift from Adjiman et al. (1998), and the use on a whole model from J. Zhang (2026).

use crate::poly::{exact, Monomial, Poly};
use discopt_core::bnb::convex_quad_cuts::certify_pd;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use std::collections::BTreeMap;

type Q = BigRational;

/// Largest block of variables, joined by products, that is proved.
pub(crate) const MAX_BLOCK: usize = 1500;
/// Largest block in which the point of the tangent is improved.
const MAX_POLISHED: usize = 400;
const POLISHES: usize = 30;
/// A box wider than this counts as open.
const WIDE: f64 = 1e12;
/// Rounding of one operation.
const U: f64 = f64::EPSILON / 2.0;

/// `None` if `v` is no number a side or bound can have.
pub(crate) fn finite(v: f64) -> Option<Q> {
    (v.abs() < 1e20).then(|| exact(v)).flatten()
}

/// A double near `v`, off by at most three roundings.
pub(crate) fn near(v: &Q) -> f64 {
    v.to_f64().unwrap_or(f64::NAN)
}

/// Variables that products join, and their part of `M`.
struct Block {
    vars: Vec<usize>,
    /// `M`, by rows, rounded.
    m: Vec<f64>,
    /// A width per variable, at least that of the box; 1 where that is open.
    scale: Vec<f64>,
    /// What the block costs, with `s` anywhere in the box.
    cost: f64,
    /// `M >= diag(curve)`, for a block with an open variable.
    curve: Vec<f64>,
}

impl Block {
    fn new(
        vars: Vec<usize>,
        entries: &[(usize, usize, f64)],
        lo: &[f64],
        hi: &[f64],
    ) -> Option<Self> {
        let k = vars.len();
        if k > MAX_BLOCK {
            return None;
        }
        let place = |j: usize| vars.binary_search(&j).expect("in the block");
        let mut m = vec![0.0; k * k];
        for &(i, j, v) in entries {
            let (a, b) = (place(i), place(j));
            let v = if i == j { v } else { 0.5 * v };
            m[a * k + b] = v;
            m[b * k + a] = v;
        }
        let width: Vec<f64> = vars.iter().map(|&j| (hi[j] - lo[j]).next_up()).collect();
        let open = width.iter().any(|w| w.is_nan() || *w > WIDE);
        let mut out = Block {
            scale: width
                .iter()
                .map(|&w| if w <= WIDE { w } else { 1.0 })
                .collect(),
            curve: vec![0.0; k],
            vars,
            m,
            cost: 0.0,
        };
        if open {
            out.definite()?;
        } else {
            let (scaled, size) = out.scaled(&out.scale);
            // Entries of `scaled` are off by at most 8 roundings each.
            let short = shortfall(&scaled, k, size)? + 10.0 * U * size;
            out.cost = (short * k as f64 * (1.0 + 8.0 * U)).next_up();
        }
        out.cost.is_finite().then_some(out)
    }

    /// `diag(d) M diag(d)` and its Frobenius norm, rounded up.
    fn scaled(&self, d: &[f64]) -> (Vec<f64>, f64) {
        let k = d.len();
        let mut a = self.m.clone();
        for (row, &p) in a.chunks_mut(k).zip(d) {
            for (v, &q) in row.iter_mut().zip(d) {
                // In this order `(i, j)` and `(j, i)` would round differently.
                *v *= p * q;
            }
        }
        let size = a.iter().map(|v| v * v).sum::<f64>().sqrt();
        (a, size * (1.0 + 4.0 * (k * k) as f64 * U))
    }

    /// Prove `M >= diag(curve)` with a positive `curve`.
    fn definite(&mut self) -> Option<()> {
        let k = self.vars.len();
        let diagonal = (0..k).map(|i| self.m[i * k + i]);
        let d: Vec<f64> = diagonal.map(|v| 1.0 / v.sqrt()).collect();
        if d.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let (a, size) = self.scaled(&d);
        let least = (1..=10)
            .map(|e| 0.25f64.powi(e))
            .find(|&e| certify_pd(&a, k, -e))?;
        let least = least - 10.0 * U * size;
        if least <= 0.0 {
            return None;
        }
        // `z = y / d`, and `d` counts as it is, a double.
        self.curve = d
            .iter()
            .map(|d| least / (d * d) * (1.0 - 8.0 * U))
            .collect();
        Some(())
    }
}

/// A `d` for which `a + d I` is proven positive semidefinite, close to the least one.
fn shortfall(a: &[f64], k: usize, size: f64) -> Option<f64> {
    if !size.is_finite() {
        return None;
    }
    if size == 0.0 {
        return Some(0.0);
    }
    if k == 1 {
        return Some((-a[0]).max(0.0));
    }
    let mut d = 4.0 * U * k as f64 * size;
    let mut failed = 0.0;
    while !certify_pd(a, k, d) {
        if d > 4.0 * size {
            return None;
        }
        failed = d;
        d *= 16.0;
    }
    if failed > 0.0 {
        // Four halvings of the ratio 16 end within a fifth of the least.
        for _ in 0..4 {
            let middle = (failed * d).sqrt();
            if certify_pd(a, k, middle) {
                d = middle;
            } else {
                failed = middle;
            }
        }
    }
    Some(d)
}

/// A quadratic function on a box, prepared for its bounds.
pub(crate) struct Convexified<'a> {
    terms: Vec<(Monomial, Q)>,
    blocks: Vec<Block>,
    cost: f64,
    lo: &'a [f64],
    hi: &'a [f64],
}

impl<'a> Convexified<'a> {
    /// `None` when a block is too large, or an open variable is in one that is not proven
    /// definite.
    pub(crate) fn new(of: Poly, lo: &'a [f64], hi: &'a [f64]) -> Option<Self> {
        // A fixed variable is a number, and has no part in `M`.
        let mut sum = Poly::default();
        for (m, mut c) in of.0 {
            let mut rest = Monomial::new();
            for (j, power) in m {
                if lo[j] == hi[j] {
                    let v = exact(lo[j])?;
                    for _ in 0..power {
                        c *= &v;
                    }
                } else {
                    rest.push((j, power));
                }
            }
            sum.add(rest, c);
        }
        let mut terms: Vec<(Monomial, Q)> = sum.0.into_iter().collect();
        terms.sort_by(|a, b| a.0.cmp(&b.0));
        let mut entries: Vec<(usize, usize, f64)> = Vec::new();
        for (m, c) in &terms {
            match m[..] {
                [] | [(_, 1)] => {}
                [(j, 2)] => entries.push((j, j, near(c))),
                [(i, 1), (j, 1)] => entries.push((i, j, near(c))),
                _ => return None,
            }
        }
        if entries.iter().any(|e| !e.2.is_finite()) {
            return None;
        }
        // Union by the smaller name.
        let mut root: BTreeMap<usize, usize> = BTreeMap::new();
        fn find(root: &mut BTreeMap<usize, usize>, j: usize) -> usize {
            let mut top = j;
            while let Some(&up) = root.get(&top).filter(|&&up| up != top) {
                top = up;
            }
            let mut at = j;
            while at != top {
                at = root.insert(at, top).unwrap_or(top);
            }
            root.insert(top, top);
            top
        }
        for &(i, j, _) in &entries {
            let (a, b) = (find(&mut root, i), find(&mut root, j));
            root.insert(a.max(b), a.min(b));
        }
        let all: Vec<usize> = root.keys().copied().collect();
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for j in all {
            groups.entry(find(&mut root, j)).or_default().push(j);
        }
        let mut own: BTreeMap<usize, Vec<(usize, usize, f64)>> = BTreeMap::new();
        for e in entries {
            own.entry(find(&mut root, e.0)).or_default().push(e);
        }
        let mut blocks = Vec::with_capacity(groups.len());
        for (name, vars) in groups {
            blocks.push(Block::new(vars, &own[&name], lo, hi)?);
        }
        let cost: f64 = blocks.iter().map(|b| b.cost).sum();
        Some(Convexified {
            cost: (cost * (1.0 + 2.0 * (blocks.len() + 1) as f64 * U)).next_up(),
            terms,
            blocks,
            lo,
            hi,
        })
    }

    /// The best bound found with tangents at `s` and near the least point on from there;
    /// `-inf` without one.
    pub(crate) fn least(&self, s: &[f64]) -> f64 {
        let inside = |v: f64, j: usize| {
            if v.is_nan() { 0.0 } else { v }
                .max(self.lo[j])
                .min(self.hi[j])
        };
        let s: Vec<f64> = s.iter().enumerate().map(|(j, &v)| inside(v, j)).collect();
        let first = self.at(&s);
        let better = self.polished(s);
        let better: Vec<f64> = (better.iter().enumerate())
            .map(|(j, &v)| inside(v, j))
            .collect();
        first.max(self.at(&better))
    }

    /// The least value on the box of the tangent at `s`, a point of it, less the cost.
    fn at(&self, s: &[f64]) -> f64 {
        let mut value = Q::zero();
        let mut slope: BTreeMap<usize, Q> = BTreeMap::new();
        let mut point: BTreeMap<usize, Q> = BTreeMap::new();
        for (m, _) in &self.terms {
            for &(j, _) in m {
                if let std::collections::btree_map::Entry::Vacant(e) = point.entry(j) {
                    let Some(v) = exact(s[j]) else {
                        return f64::NEG_INFINITY;
                    };
                    e.insert(v);
                }
            }
        }
        let mut add = |j: usize, by: Q| *slope.entry(j).or_insert_with(Q::zero) += by;
        for (m, c) in &self.terms {
            match m[..] {
                [] => value += c,
                [(j, 1)] => {
                    value += c * &point[&j];
                    add(j, c.clone());
                }
                [(j, _)] => {
                    let half = c * &point[&j];
                    value += &half * &point[&j];
                    add(j, &half + &half);
                }
                [(i, _), (j, _)] => {
                    let (a, b) = (c * &point[&j], c * &point[&i]);
                    value += &a * &point[&i];
                    add(i, a);
                    add(j, b);
                }
                _ => unreachable!("no higher degree is taken"),
            }
        }
        let curve: BTreeMap<usize, f64> = (self.blocks.iter())
            .flat_map(|b| b.vars.iter().copied().zip(b.curve.iter().copied()))
            .filter(|c| c.1 > 0.0)
            .collect();
        for (j, g) in slope {
            if g.is_zero() {
                continue;
            }
            let end = if g.is_positive() {
                self.lo[j]
            } else {
                self.hi[j]
            };
            let line = finite(end).map(|end| &g * (end - &point[&j]));
            // `g t + e t^2 >= -g^2 / 4e`
            let bowl = (curve.get(&j).and_then(|&e| exact(e)))
                .map(|e| -(&g * &g) / (e * Q::from_integer(4.into())));
            value += match (line, bowl) {
                (Some(a), Some(b)) => a.max(b),
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => return f64::NEG_INFINITY,
            };
        }
        let v = near(&value);
        let v = v - 4.0 * U * v.abs();
        (v - self.cost).next_down()
    }

    /// A point from `s` towards the least value of the function, by Newton steps with the
    /// variables that push against a bound held there. Only a suggestion.
    fn polished(&self, mut s: Vec<f64>) -> Vec<f64> {
        let mut linear: BTreeMap<usize, f64> = BTreeMap::new();
        for (m, c) in &self.terms {
            if let [(j, 1)] = m[..] {
                linear.insert(j, near(c));
            }
        }
        for b in self.blocks.iter().filter(|b| b.vars.len() <= MAX_POLISHED) {
            let k = b.vars.len();
            let (a, size) = b.scaled(&b.scale);
            let ends = |i: usize| (self.lo[b.vars[i]], self.hi[b.vars[i]]);
            for _ in 0..POLISHES {
                let x: Vec<f64> = b.vars.iter().map(|&j| s[j]).collect();
                let slope: Vec<f64> = (0..k)
                    .map(|i| {
                        let row = &b.m[i * k..(i + 1) * k];
                        let dot: f64 = row.iter().zip(&x).map(|(m, x)| m * x).sum();
                        let own = linear.get(&b.vars[i]).copied().unwrap_or(0.0);
                        (2.0 * dot + own) * b.scale[i]
                    })
                    .collect();
                let free: Vec<usize> = (0..k)
                    .filter(|&i| {
                        let (l, u) = ends(i);
                        !(x[i] <= l && slope[i] > 0.0 || x[i] >= u && slope[i] < 0.0)
                    })
                    .collect();
                let steep = free.iter().fold(0.0f64, |m, &i| m.max(slope[i].abs()));
                if steep <= 1e-14 * size || free.is_empty() {
                    break;
                }
                let n = free.len();
                let step = (0..8).find_map(|e| {
                    let ridge = 1e-12 * 100f64.powi(e) * size;
                    let mut h: Vec<f64> = Vec::with_capacity(n * n);
                    for &i in &free {
                        h.extend(free.iter().map(|&j| 2.0 * a[i * k + j]));
                    }
                    (0..n).for_each(|i| h[i * n + i] += ridge);
                    let rhs: Vec<f64> = free.iter().map(|&i| -slope[i]).collect();
                    solve_definite(h, rhs)
                });
                let Some(step) = step else { break };
                let mut moved = 0.0f64;
                for (&i, d) in free.iter().zip(step) {
                    let (l, u) = ends(i);
                    let to = (x[i] + d * b.scale[i]).max(l).min(u);
                    if to.is_finite() {
                        moved = moved.max((to - x[i]).abs() / b.scale[i]);
                        s[b.vars[i]] = to;
                    }
                }
                if moved <= 1e-15 {
                    break;
                }
            }
        }
        s
    }
}

/// The solution of `a x = b` for a definite `a`, by rows, in doubles.
fn solve_definite(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for j in 0..n {
        for i in j..n {
            let (above, row) = a.split_at_mut(i * n);
            let left = if i == j {
                &row[..j]
            } else {
                &above[j * n..j * n + j]
            };
            let dot: f64 = row[..j].iter().zip(left).map(|(p, q)| p * q).sum();
            let v = row[j] - dot;
            row[j] = if i == j {
                (v > 0.0).then(|| v.sqrt())?
            } else {
                v / above[j * n + j]
            };
        }
    }
    for i in 0..n {
        let dot: f64 = (0..i).map(|k| a[i * n + k] * b[k]).sum();
        b[i] = (b[i] - dot) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let dot: f64 = (i + 1..n).map(|k| a[k * n + i] * b[k]).sum();
        b[i] = (b[i] - dot) / a[i * n + i];
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    /// `sum (a x)^2 - tilt |x|^2 + g x` on a box: against its values, for tangents taken
    /// anywhere, and against its least value where it is convex.
    #[test]
    fn no_point_of_the_box_is_below_the_bound() {
        let (mut compared, mut tight) = (0, 0);
        let state = &mut 88172645463325252u64;
        for case in 0..60 {
            let n = 1 + case % 5;
            let open = case % 7 == 3;
            let mut p = Poly::default();
            let squares = if open { n + 2 } else { 1 + case % 3 };
            for _ in 0..squares {
                let mut line = Poly::constant(Q::zero());
                for j in 0..n {
                    line.add(vec![(j, 1)], exact(2.0 * random(state) - 1.0).unwrap());
                }
                p = p.plus(line.times(&line, &mut 0).unwrap(), &exact(1.0).unwrap());
            }
            let tilt = if case % 4 == 0 && !open { 0.3 } else { 0.0 };
            for j in 0..n {
                p.add(vec![(j, 2)], exact(-tilt).unwrap());
                p.add(vec![(j, 1)], exact(random(state) - 0.5).unwrap());
            }
            let (lo, mut hi) = (vec![-1.5; n], vec![2.0; n]);
            if open {
                hi[0] = f64::INFINITY;
            }
            let value = |x: &[f64]| -> f64 {
                p.0.iter()
                    .map(|(m, c)| {
                        near(c) * m.iter().map(|t| x[t.0].powi(t.1 as i32)).product::<f64>()
                    })
                    .sum()
            };
            let Some(f) = Convexified::new(p.clone(), &lo, &hi) else {
                assert!(open);
                continue;
            };
            let draw = |state: &mut u64| -> Vec<f64> {
                (0..n).map(|_| -1.5 + 3.5 * random(state)).collect()
            };
            let mut best = f64::INFINITY;
            for _ in 0..300 {
                best = best.min(value(&draw(state)));
            }
            for _ in 0..5 {
                let s = draw(state);
                let bound = f.at(&s);
                assert!(bound <= best && bound > f64::NEG_INFINITY, "{bound} {best}");
                compared += 1;
            }
            // Coordinate steps on: the least value of a convex function.
            let bound = f.least(&draw(state));
            assert!(bound <= best);
            if tilt == 0.0 && n <= 2 {
                assert!(best - bound < 0.2, "{best} {bound}");
                tight += 1;
            }
        }
        assert!(compared > 200 && tight > 10, "{compared} {tight}");
    }

    #[test]
    fn a_saddle_costs_what_it_can_be_worth() {
        // x y on [-1, 1]^2 is at least -1, and with an open box has no least value.
        let mut p = Poly::default();
        p.add(vec![(0, 1), (1, 1)], exact(1.0).unwrap());
        let f = Convexified::new(p.clone(), &[-1.0; 2], &[1.0; 2]).unwrap();
        let b = f.least(&[0.0; 2]);
        assert!((-5.0..=-1.0).contains(&b), "{b}");
        assert!(Convexified::new(p, &[-1.0; 2], &[1.0, f64::INFINITY]).is_none());
    }
}
