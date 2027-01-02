//! The least value of a quadratic function on a box, proved from below (#2610).
//!
//! For `min f(x)` over rows `l <= c(x) <= u` and a box, and any multipliers `k` of which
//! `k_i > 0` uses `u_i` and `k_i < 0` uses `l_i`, every feasible `y` has
//! `f(y) >= L(y) = f(y) + sum k_i (c_i(y) - side_i)` (Falk 1969). Nothing there is convex.
//! If `L` is, its tangent at any `s` lies below it, and the least value of the tangent on
//! the box is a bound for the model.
//!
//! `L = y'My + g'y + c` is summed exactly ([`crate::dyadic`]), so the sum needs no allowance. `M`
//! is singular at a tight solution, and a proof in doubles then only shows
//! `M >= -d I`. With `w` the widths of the box and `D = diag(w)`, `D M D >= -d I` costs `d` per
//! variable: `(y - s)' M (y - s) >= -d sum_j ((y_j - s_j) / w_j)^2`. The bound pays
//! for that. A variable without bounds needs a definite block, which may cost it nothing.
//!
//! A variable that no product joins with another, or only with one, needs no allowance and no
//! tangent: its least value is found in fractions, whether that part of `M` is semidefinite or not.
//!
//! So the multipliers and `s` can come from anywhere. After `_relax/convexity/lagrangian.py`,
//! which has the credits: sufficiency by Moré (1993) and Jeyakumar, Rubinov and Wu (2007), the
//! shift from Adjiman et al. (1998), and the use on a whole model from J. Zhang (2026).

use crate::dyadic::Dyadic;
use crate::poly::{exact, Monomial, Poly};
use discopt_core::bnb::convex_quad_cuts::certify_pd;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use std::collections::hash_map::{Entry, HashMap};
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
pub(crate) fn shortfall(a: &[f64], k: usize, size: f64) -> Option<f64> {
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

/// A variable with a square, or two that a product joins: the least value is found exactly, at the
/// edge of the box or where the slope is 0.
struct Small {
    vars: Vec<usize>,
    /// The factors of `y0^2`, `y1^2` and `y0 y1`.
    of: [Dyadic; 3],
    /// `4 of[0] of[1] - of[2]^2`, if these are positive definite. If not, the least value on a box
    /// is at its edge.
    bowl: Option<Dyadic>,
}

/// The ways to the ends of a side of the box, `None` for an open one.
type Ends = (Option<Dyadic>, Option<Dyadic>);

impl Small {
    /// `None` where there may be no least value.
    fn new(
        vars: &[usize],
        entries: &[(usize, usize, &Dyadic)],
        closed: impl Fn(usize) -> bool,
    ) -> Option<Small> {
        let mut of = [Dyadic::zero(), Dyadic::zero(), Dyadic::zero()];
        for &(i, j, c) in entries {
            let k = if i != j { 2 } else { usize::from(i != vars[0]) };
            of[k] += c;
        }
        let bowl = match vars.len() {
            1 => of[0].is_positive().then(Dyadic::zero),
            _ => Some(&(&of[0] * &of[1]).shifted(2) - &(&of[2] * &of[2]))
                .filter(|det| of[0].is_positive() && det.is_positive()),
        };
        // With one side open and a positive square there, the value grows along it for all values
        // of the other variable.
        let open: Vec<usize> = (0..vars.len()).filter(|&k| !closed(vars[k])).collect();
        let held = match open[..] {
            [] => true,
            [k] => of[k].is_positive(),
            _ => bowl.is_some(),
        };
        held.then(|| Small {
            vars: vars.to_vec(),
            of,
            bowl,
        })
    }

    /// No more than the least of `a t^2 + b t` for `t` between the ends; `None` if there is none.
    fn on_line(a: &Dyadic, b: &Dyadic, (l, u): &Ends) -> Option<Dyadic> {
        let at = |t: &Dyadic| &(&(a * t) + b) * t;
        if a.is_positive() {
            // The slope at an end says on which side of it the lowest point is.
            let slope = |t: &Dyadic| &(a * t).shifted(1) + b;
            return Some(match (l, u) {
                (Some(l), _) if !slope(l).is_negative() => at(l),
                (_, Some(u)) if !slope(u).is_positive() => at(u),
                _ => (-&(b * b)).over_below(&a.shifted(2)),
            });
        }
        Some(at(l.as_ref()?).min(at(u.as_ref()?)))
    }

    /// No more than the least value of the part and `slope` times the way from a point, `ends`
    /// being the ways to the ends of the box.
    fn least(&self, slope: &[Dyadic], ends: &[Ends]) -> Option<Dyadic> {
        let [a, b, c] = &self.of;
        if let ([g], [ends]) = (slope, ends) {
            return Self::on_line(a, g, ends);
        }
        let (g, h) = (&slope[0], &slope[1]);
        if let Some(det) = &self.bowl {
            // The slope is 0 at `(y, z) / det`.
            let y = &(c * h) - &(b * g).shifted(1);
            let z = &(c * g) - &(a * h).shifted(1);
            let inside = |t: &Dyadic, (l, u): &Ends| {
                l.as_ref().is_none_or(|l| &(l * det) <= t)
                    && u.as_ref().is_none_or(|u| t <= &(u * det))
            };
            if inside(&y, &ends[0]) && inside(&z, &ends[1]) {
                return Some((&(g * &y) + &(h * &z)).over_below(&det.shifted(1)));
            }
        }
        let mut least: Option<Dyadic> = None;
        for (here, other, k) in [(a, b, 0), (b, a, 1)] {
            for end in [&ends[k].0, &ends[k].1].into_iter().flatten() {
                let own = &(&(here * end) + &slope[k]) * end;
                let rest = Self::on_line(other, &(&(c * end) + &slope[1 - k]), &ends[1 - k])?;
                let v = &own + &rest;
                least = Some(match least {
                    Some(w) => w.min(v),
                    None => v,
                });
            }
        }
        least
    }
}

/// A sum of monomials, each once.
#[derive(Clone, Default)]
pub(crate) struct Sum(HashMap<Monomial, Dyadic>);

impl Sum {
    fn put(&mut self, m: Monomial, by: &Dyadic) {
        match self.0.entry(m) {
            Entry::Occupied(mut e) => *e.get_mut() += by,
            Entry::Vacant(e) => {
                e.insert(by.clone());
            }
        }
    }

    /// Add `by (p - side)`; `None` where a number of these is no [`Dyadic`].
    pub(crate) fn add(&mut self, p: &Poly, side: &Q, by: f64) -> Option<()> {
        let by = Dyadic::of(by)?;
        for (m, c) in &p.0 {
            self.put(m.clone(), &(&Dyadic::of_fraction(c)? * &by));
        }
        if !side.is_zero() {
            self.put(vec![], &-&(&Dyadic::of_fraction(side)? * &by));
        }
        Some(())
    }
}

/// A quadratic function on a box, prepared for its bounds.
pub(crate) struct Convexified<'a> {
    /// The function times `over`.
    terms: Vec<(Monomial, Dyadic)>,
    over: Option<Dyadic>,
    blocks: Vec<Block>,
    small: Vec<Small>,
    cost: f64,
    lo: &'a [f64],
    hi: &'a [f64],
}

impl<'a> Convexified<'a> {
    /// `None` when a block is too large, or an open variable is in one that is not proven
    /// definite.
    pub(crate) fn new(of: Poly, lo: &'a [f64], hi: &'a [f64]) -> Option<Self> {
        // What makes every coefficient a `Dyadic`.
        let mut over = BigInt::one();
        for c in of.0.values() {
            let odd = c.denom() >> c.denom().trailing_zeros().unwrap_or(0);
            if !(&over % &odd).is_zero() {
                let (mut a, mut b) = (over.clone(), odd.clone());
                while !b.is_zero() {
                    (a, b) = (b.clone(), a % b);
                }
                over = over / a * odd;
            }
        }
        let by = Q::from_integer(over.clone());
        let mut sum = Sum::default();
        for (m, c) in of.0 {
            sum.0.insert(m, Dyadic::of_fraction(&(c * &by))?);
        }
        // Near 1, so that it does not take the numbers out of the doubles.
        let bits = over.bits() as i64 - 1;
        let over = (!over.is_one()).then(|| Dyadic::whole(&over).shifted(-bits));
        if over.is_some() {
            sum.0.values_mut().for_each(|c| *c = c.shifted(-bits));
        }
        Self::of_sum(sum, over, lo, hi)
    }

    /// [`Self::new`] for `sum`, divided by `over` if there is one.
    pub(crate) fn of_sum(
        of: Sum,
        over: Option<Dyadic>,
        lo: &'a [f64],
        hi: &'a [f64],
    ) -> Option<Self> {
        // A fixed variable is a number, and has no part in `M`.
        let mut sum = Sum::default();
        for (m, mut c) in of.0 {
            let mut rest = Monomial::new();
            for (j, power) in m {
                if lo[j] == hi[j] {
                    let v = Dyadic::of(lo[j])?;
                    for _ in 0..power {
                        c = &c * &v;
                    }
                } else {
                    rest.push((j, power));
                }
            }
            sum.put(rest, &c);
        }
        let all = sum.0.into_iter().filter(|(_, c)| !c.is_zero());
        let mut terms: Vec<(Monomial, Dyadic)> = all.collect();
        terms.sort_by(|a, b| a.0.cmp(&b.0));
        let mut entries: Vec<(usize, usize, &Dyadic)> = Vec::new();
        for (m, c) in &terms {
            match m[..] {
                [] | [(_, 1)] => {}
                [(j, 2)] => entries.push((j, j, c)),
                [(i, 1), (j, 1)] => entries.push((i, j, c)),
                _ => return None,
            }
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
        let mut own: BTreeMap<usize, Vec<(usize, usize, &Dyadic)>> = BTreeMap::new();
        for e in entries {
            own.entry(find(&mut root, e.0)).or_default().push(e);
        }
        let mut blocks = Vec::with_capacity(groups.len());
        let mut small = Vec::new();
        for (name, vars) in groups {
            if vars.len() <= 2 {
                let closed = |j: usize| finite(lo[j]).is_some() && finite(hi[j]).is_some();
                small.push(Small::new(&vars, &own[&name], closed)?);
                continue;
            }
            let rounded = own[&name].iter().map(|&(i, j, c)| (i, j, c.near()));
            let rounded: Vec<_> = rounded.collect();
            blocks.push(Block::new(vars, &rounded, lo, hi)?);
        }
        let cost: f64 = blocks.iter().map(|b| b.cost).sum();
        Some(Convexified {
            cost: (cost * (1.0 + 2.0 * (blocks.len() + 1) as f64 * U)).next_up(),
            terms,
            over,
            blocks,
            small,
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

    /// The least value on the box of the tangent at `s`, a point of it, less the cost, and of
    /// the small blocks as they are.
    fn at(&self, s: &[f64]) -> f64 {
        self.value_at(s)
            .map_or(f64::NEG_INFINITY, |v| match &self.over {
                Some(by) => v.over_below(by).below(),
                None => v.below(),
            })
    }

    fn value_at(&self, s: &[f64]) -> Option<Dyadic> {
        let mut value = Dyadic::zero();
        let mut slope: BTreeMap<usize, Dyadic> = BTreeMap::new();
        let mut point: HashMap<usize, Dyadic> = HashMap::new();
        for (m, _) in &self.terms {
            for &(j, _) in m {
                if let Entry::Vacant(e) = point.entry(j) {
                    e.insert(Dyadic::of(s[j])?);
                }
            }
        }
        let mut add = |j: usize, by: &Dyadic| *slope.entry(j).or_insert_with(Dyadic::zero) += by;
        for (m, c) in &self.terms {
            match m[..] {
                [] => value += c,
                [(j, 1)] => {
                    value += &(c * &point[&j]);
                    add(j, c);
                }
                [(j, _)] => {
                    let half = c * &point[&j];
                    value += &(&half * &point[&j]);
                    add(j, &half.shifted(1));
                }
                [(i, _), (j, _)] => {
                    let (a, b) = (c * &point[&j], c * &point[&i]);
                    value += &(&a * &point[&i]);
                    add(i, &a);
                    add(j, &b);
                }
                _ => unreachable!("no higher degree is taken"),
            }
        }
        let to = |end: f64, j: &usize| {
            let end = Some(end).filter(|v| v.abs() < 1e20).and_then(Dyadic::of)?;
            Some(&end - &point[j])
        };
        for block in &self.small {
            let (mut own, mut ends) = (Vec::with_capacity(2), Vec::with_capacity(2));
            for j in &block.vars {
                own.push(slope.remove(j).unwrap_or_else(Dyadic::zero));
                ends.push((to(self.lo[*j], j), to(self.hi[*j], j)));
            }
            value += &block.least(&own, &ends)?;
        }
        let curve: HashMap<usize, f64> = (self.blocks.iter())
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
            let line = to(end, &j).map(|way| &g * &way);
            // `g t + e t^2 >= -g^2 / 4e`
            let bowl = (curve.get(&j).and_then(|&e| Dyadic::of(e)))
                .map(|e| (-&(&g * &g)).over_below(&e.shifted(2)));
            value += &match (line, bowl) {
                (Some(a), Some(b)) => a.max(b),
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => return None,
            };
        }
        Some(&value - &Dyadic::of(self.cost)?)
    }

    /// A point from `s` towards the least value of the function, by Newton steps with the
    /// variables that push against a bound held there. Only a suggestion.
    fn polished(&self, mut s: Vec<f64>) -> Vec<f64> {
        let mut linear: BTreeMap<usize, f64> = BTreeMap::new();
        for (m, c) in &self.terms {
            if let [(j, 1)] = m[..] {
                linear.insert(j, c.near());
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

    /// One and two variables with any curvature: the least value on a grid is no lower than the
    /// bound and close to it, also with factors that are no doubles.
    #[test]
    fn small_blocks_are_exact() {
        let state = &mut 88172645463325252u64;
        let mut compared = 0;
        for case in 0..400 {
            let n = 1 + case % 2;
            let mut any = || exact((20.0 * random(state)).round() - 10.0).unwrap();
            let third = exact([1.0, 3.0, 7.0][case % 3]).unwrap();
            let mut p = Poly::constant(any() / &third);
            for j in 0..n {
                p.add(vec![(j, 2)], any() / &third);
                p.add(vec![(j, 1)], any());
            }
            if n == 2 {
                p.add(vec![(0, 1), (1, 1)], any() / &third);
            }
            let (lo, hi) = (vec![-1.0; n], vec![2.0; n]);
            let f = Convexified::new(p.clone(), &lo, &hi).unwrap();
            let value = |x: &[f64]| -> f64 {
                let of = |m: &Monomial| m.iter().map(|t| x[t.0].powi(t.1 as i32)).product::<f64>();
                p.0.iter().map(|(m, c)| near(c) * of(m)).sum()
            };
            let at = |k: usize| -1.0 + 3.0 * k as f64 / 150.0;
            let mut best = f64::INFINITY;
            for i in 0..=150 {
                for j in 0..=if n == 2 { 150 } else { 0 } {
                    best = best.min(value(&[at(i), at(j)][..n]));
                }
            }
            let s: Vec<f64> = (0..n).map(|_| -1.0 + 3.0 * random(state)).collect();
            let bound = f.least(&s);
            assert!(bound <= best + 1e-12, "{bound} {best}");
            // Half a step of 0.02 in each variable, where the slope is 0 or along an edge.
            assert!(best - bound < 30.0 * 2.0 * 1e-4, "{bound} {best} {case}");
            compared += 1;
        }
        assert_eq!(compared, 400);
    }

    #[test]
    fn a_saddle_costs_what_it_can_be_worth() {
        // x y on [-1, 1]^2 is at least -1, and with an open box has no least value.
        let mut p = Poly::default();
        p.add(vec![(0, 1), (1, 1)], exact(1.0).unwrap());
        let f = Convexified::new(p.clone(), &[-1.0; 2], &[1.0; 2]).unwrap();
        let b = f.least(&[0.0; 2]);
        assert!((-1.0 - 1e-15..=-1.0).contains(&b), "{b}");
        // With a third variable it is one block, and pays for its shift: 1 for each variable in units
        // of the box, where the least eigenvalue is `-2 sqrt(2)`, found to a fifth.
        let mut three = p.clone();
        three.add(vec![(1, 1), (2, 1)], exact(1.0).unwrap());
        let f = Convexified::new(three, &[-1.0; 3], &[1.0; 3]).unwrap();
        let b = f.least(&[0.0; 3]);
        assert!((-10.2..=-2.0).contains(&b), "{b}");
        assert!(Convexified::new(p, &[-1.0; 2], &[1.0, f64::INFINITY]).is_none());
    }
}
