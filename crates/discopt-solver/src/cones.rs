//! Quadratic rows with one negative eigenvalue, as norms (#2610).
//!
//! `z' Q z <= 0`, with the constant 1 as one of the `z`, is by Lagrange's reduction
//! `sum_k d_k (l_k z)^2 <= d (l z)^2` for positive `d_k` and `d`. That is two convex cones,
//! one with `l z >= 0` and its mirror image. If the linear rows and the bounds keep every
//! point in one of them, the row is `sqrt(sum_k d_k/d (l_k z)^2) <= +- l z`, whose left
//! side is convex. The perspective of a congestion term, `t s + t y - s y <= 0`, is one.
//!
//! **Which half.** Let `w = a l + sum_k b_k l_k` with `a^2 / d > sum_k b_k^2 / d_k`. By
//! Cauchy and Schwarz `w z < 0` at every point of the cone where `l z < 0`, so `w >= 0` on
//! the model proves `l z >= 0`; so does `w > 0` where the two sides are equal. Such a `w` is looked for among the sums, with nonnegative
//! weights, of what is known to be nonnegative: bounds and linear rows. The smallest
//! `sum b_k^2 / d_k` for the size of `a` is a nonnegative least-squares problem. It
//! is solved in floating point and only proposes the weights; the sum they give is
//! formed and tested in exact arithmetic.
//!
//! **Not every cone is of use.** `1e12 y^2 - 2 x y - 1e12 x <= 2e12` is one with `l z` and the
//! norm at 5e23 each, and what the row says is in digits that they do not have
//! ([`keeps_its_digits`]).
//!
//! After `_relax/quadratic_cone.py` (#2387), which tries a few directions with an LP each.

use crate::poly::{exact, Monomial, Poly};
use crate::rewrite::Affine;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::BTreeMap;

type Q = BigRational;

/// Most variables of a row (the reduction is cubic in it, in exact numbers).
const MAX_VARS: usize = 16;
/// Most linear rows in one proof.
const MAX_ROWS: usize = 200;
/// Most columns beside the row's own in one proof.
const MAX_BESIDE: usize = 200;
/// What a place that has to be 0 counts for in the least squares.
const MUST: f64 = 1e3;
/// The solver's infinity.
const INF: f64 = 1e20;
/// Most that rounding the numbers of a cone may move its row by, to the size of the row.
const ROUGH: f64 = 1e-9;

/// `sqrt(sum weight * line^2) <= bound`
pub(crate) struct Cone {
    pub(crate) squares: Vec<(Q, Affine)>,
    pub(crate) bound: Affine,
}

/// `z' m z` as `sum d (l z)^2`, exactly.
fn reduced(mut m: Vec<Vec<Q>>) -> Vec<(Q, Vec<Q>)> {
    let n = m.len();
    let mut out: Vec<(Q, Vec<Q>)> = Vec::new();
    loop {
        if let Some(i) = (0..n).find(|&i| !m[i][i].is_zero()) {
            let d = m[i][i].clone();
            let l: Vec<Q> = m[i].iter().map(|v| v / &d).collect();
            take(&mut m, &d, &l);
            out.push((d, l));
            continue;
        }
        let pair = (0..n).find_map(|i| (i + 1..n).find(|&j| !m[i][j].is_zero()).map(|j| (i, j)));
        let Some((i, j)) = pair else { return out };
        // `2 a b / q = ((a + b)^2 - (a - b)^2) / 2q` for the rows `a` and `b`.
        let d = Q::one() / (&m[i][j] * Q::from_integer(2.into()));
        let both = |f: fn(&Q, &Q) -> Q| -> Vec<Q> {
            m[i].iter().zip(&m[j]).map(|(a, b)| f(a, b)).collect()
        };
        for (d, l) in [(d.clone(), both(|a, b| a + b)), (-d, both(|a, b| a - b))] {
            take(&mut m, &d, &l);
            out.push((d, l));
        }
    }
}

fn take(m: &mut [Vec<Q>], d: &Q, l: &[Q]) {
    for (row, a) in m.iter_mut().zip(l) {
        if a.is_zero() {
            continue;
        }
        let by = a * d;
        for (v, b) in row.iter_mut().zip(l) {
            *v -= &by * b;
        }
    }
}

/// The inverse of the square matrix `m`.
fn inverse(mut m: Vec<Vec<Q>>) -> Option<Vec<Vec<Q>>> {
    let n = m.len();
    for (i, row) in m.iter_mut().enumerate() {
        row.extend((0..n).map(|j| if i == j { Q::one() } else { Q::zero() }));
    }
    for i in 0..n {
        let p = (i..n).find(|&r| !m[r][i].is_zero())?;
        m.swap(i, p);
        let by = Q::one() / &m[i][i];
        m[i].iter_mut().for_each(|v| *v *= &by);
        let pivot = m[i].clone();
        for (r, row) in m.iter_mut().enumerate() {
            if r != i && !row[i].is_zero() {
                let by = row[i].clone();
                for (v, p) in row.iter_mut().zip(&pivot) {
                    *v -= &by * p;
                }
            }
        }
    }
    Some(m.into_iter().map(|row| row[n..].to_vec()).collect())
}

/// `lines` and as many unit vectors as make them a basis.
fn completed(lines: Vec<Vec<Q>>, n: usize) -> Vec<Vec<Q>> {
    // Each row of `seen` has a leading place that no other row has an entry at.
    let mut seen: Vec<(usize, Vec<Q>)> = Vec::new();
    let mut out = Vec::new();
    let unit = |j: usize| (0..n).map(move |k| if j == k { Q::one() } else { Q::zero() });
    for l in lines.into_iter().chain((0..n).map(|j| unit(j).collect())) {
        let mut rest = l.clone();
        for (at, row) in &seen {
            let by = rest[*at].clone();
            if !by.is_zero() {
                for (v, r) in rest.iter_mut().zip(row) {
                    *v -= &by * r;
                }
            }
        }
        let Some(at) = rest.iter().position(|v| !v.is_zero()) else {
            continue;
        };
        let by = Q::one() / &rest[at];
        rest.iter_mut().for_each(|v| *v *= &by);
        for (_, row) in &mut seen {
            let by = row[at].clone();
            if !by.is_zero() {
                for (v, r) in row.iter_mut().zip(&rest) {
                    *v -= &by * r;
                }
            }
        }
        seen.push((at, rest));
        out.push(l);
    }
    out
}

/// The linear rows of a model as expressions that are nonnegative at its points.
pub(crate) struct Known {
    rows: Vec<Affine>,
    /// The rows that read a column.
    at: BTreeMap<usize, Vec<usize>>,
}

impl Known {
    pub(crate) fn new(rows: Vec<Affine>) -> Self {
        let mut at: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (k, row) in rows.iter().enumerate() {
            for &j in row.terms.keys() {
                at.entry(j).or_default().push(k);
            }
        }
        Known { rows, at }
    }
}

/// The matrix of `p` over `(vars, 1)`, for `p` of degree two over at most [`MAX_VARS`].
fn matrix(p: &Poly) -> Option<(Vec<usize>, Vec<Vec<Q>>)> {
    if p.0.keys().any(|m| m.iter().map(|t| t.1).sum::<u32>() > 2) {
        return None;
    }
    let mut vars: Vec<usize> = p.0.keys().flatten().map(|t| t.0).collect();
    vars.sort_unstable();
    vars.dedup();
    let n = vars.len();
    if n > MAX_VARS {
        return None;
    }
    let mut m = vec![vec![Q::zero(); n + 1]; n + 1];
    let half = Q::new(1.into(), 2.into());
    for (t, c) in &p.0 {
        let at = |j: usize| vars.binary_search(&j).expect("listed");
        let (i, j) = match t.as_slice() {
            [] => (n, n),
            [(j, 1)] => (at(*j), n),
            [(j, _)] => (at(*j), at(*j)),
            [(i, _), (j, _)] => (at(*i), at(*j)),
            _ => return None,
        };
        let c = if i == j { c.clone() } else { c * &half };
        (m[i][j], m[j][i]) = (c.clone(), c);
    }
    Some((vars, m))
}

fn convex(m: &[Vec<Q>]) -> bool {
    let n = m.len() - 1;
    let own = m[..n].iter().map(|r| r[..n].to_vec()).collect();
    reduced(own).iter().all(|(d, _)| d.is_positive())
}

/// Whether the quadratic `p` is convex.
pub(crate) fn is_convex(p: &Poly) -> bool {
    matrix(p).is_some_and(|(_, m)| convex(&m))
}

/// `p <= 0` as a cone, where it is one and not convex as it is.
///
/// `None` too when it gets `late`, which it asks between its steps.
pub(crate) fn cone(
    p: &Poly,
    known: &Known,
    bounds: &[(f64, f64)],
    late: &dyn Fn() -> bool,
) -> Option<Cone> {
    if late() {
        return None;
    }
    let (vars, m) = matrix(p)?;
    if convex(&m) {
        return None;
    }
    let n = vars.len();
    let mut terms = reduced(m);
    let mut below = (0..terms.len()).filter(|&k| terms[k].0.is_negative());
    let head = below.next()?;
    if below.next().is_some() || terms.len() < 2 {
        return None;
    }
    terms.swap(0, head);
    if late() {
        return None;
    }
    // The bounds alone often do, and are much less work.
    let sign = half_of(&terms, &vars, None, bounds)
        .or_else(|| (!late()).then(|| half_of(&terms, &vars, Some(known), bounds))?)?;
    let line = |l: &[Q], by: &Q| {
        let mut out = Affine::new(&l[n] * by);
        for (&j, c) in vars.iter().zip(l).filter(|(_, c)| !c.is_zero()) {
            out.terms.insert(j, c * by);
        }
        out
    };
    let d = -&terms[0].0;
    if !keeps_its_digits(p, &d, &line(&terms[0].1, &Q::one()), bounds) {
        return None;
    }
    Some(Cone {
        squares: (terms[1..].iter())
            .map(|(k, l)| (k / &d, line(l, &Q::one())))
            .collect(),
        bound: line(&terms[0].1, &sign),
    })
}

/// Whether `p <= 0` is left after `d (l z)^2`, with the numbers of `line`, `l z`, rounded, was
/// taken from it. The sizes are those on the box, and at 1 for a variable without an end.
fn keeps_its_digits(p: &Poly, d: &Q, line: &Affine, bounds: &[(f64, f64)]) -> bool {
    let size = |j: usize| {
        let most = bounds[j].0.abs().max(bounds[j].1.abs());
        if most < INF {
            most
        } else {
            1.0
        }
    };
    let of = |c: &Q| c.abs().to_f64().unwrap_or(f64::INFINITY);
    let linear: f64 = line.terms.iter().map(|(&j, c)| of(c) * size(j)).sum();
    let square = of(d) * (of(&line.constant) + linear).powi(2);
    let term = |(m, c): (&Monomial, &Q)| {
        of(c) * (m.iter().map(|&(j, e)| size(j).powi(e as i32))).product::<f64>()
    };
    let row: f64 = p.0.iter().map(term).sum();
    2.0 * f64::EPSILON * square <= ROUGH * row.max(1.0)
}

/// 1 when the model keeps `l z >= 0` for the first of `terms`, the negative one, and -1
/// when it keeps `l z <= 0`.
fn half_of(
    terms: &[(Q, Vec<Q>)],
    vars: &[usize],
    known: Option<&Known>,
    bounds: &[(f64, f64)],
) -> Option<Q> {
    let n = vars.len();
    let rank = terms.len();
    let lines = terms.iter().map(|t| t.1.clone()).collect();
    // `w = c L` has `c = w L^-1`. Beyond `rank` every place of `c` has to be 0.
    let basis = completed(lines, n + 1);
    let unit: Vec<usize> = (basis[rank..].iter())
        .map(|l| l.iter().position(|v| !v.is_zero()).expect("a unit vector"))
        .collect();
    let inverse = inverse(basis)?;
    let place = |w: &[Q]| -> Vec<Q> {
        (0..=n)
            .map(|k| {
                (w.iter().zip(&inverse))
                    .filter(|(v, _)| !v.is_zero())
                    .map(|(v, row)| v * &row[k])
                    .sum()
            })
            .collect()
    };
    // What is nonnegative, over `(vars, 1)` and the other columns.
    let mut given: Vec<(Vec<Q>, BTreeMap<usize, Q>)> = Vec::new();
    let mut one = vec![Q::zero(); n + 1];
    one[n] = Q::one();
    given.push((one.clone(), BTreeMap::new()));
    for (i, &j) in vars.iter().enumerate() {
        for (end, sign) in [(bounds[j].0, Q::one()), (bounds[j].1, -Q::one())] {
            if end.abs() < INF {
                let mut w = vec![Q::zero(); n + 1];
                w[n] = -exact(end)? * &sign;
                w[i] = sign;
                given.push((w, BTreeMap::new()));
            }
        }
    }
    let mut rows: Vec<usize> = (known.iter())
        .flat_map(|k| vars.iter().filter_map(|j| k.at.get(j)))
        .flatten()
        .copied()
        .collect();
    rows.sort_unstable();
    rows.dedup();
    let rows = rows.iter().take(MAX_ROWS);
    for row in rows.filter_map(|&r| Some(&known?.rows[r])) {
        let mut w = vec![Q::zero(); n + 1];
        w[n] = row.constant.clone();
        let mut others = BTreeMap::new();
        for (j, c) in &row.terms {
            match vars.binary_search(j) {
                Ok(i) => w[i] = c.clone(),
                Err(_) => {
                    others.insert(*j, c.clone());
                }
            }
        }
        given.push((w, others));
    }
    // The other columns: their bounds are known too, and they have to cancel.
    let mut beside: Vec<usize> = given.iter().flat_map(|g| g.1.keys().copied()).collect();
    beside.sort_unstable();
    beside.dedup();
    if beside.len() > MAX_BESIDE {
        return None;
    }
    for &j in &beside {
        for (end, sign) in [(bounds[j].0, Q::one()), (bounds[j].1, -Q::one())] {
            if end.abs() < INF {
                let mut w = vec![Q::zero(); n + 1];
                w[n] = -exact(end)? * &sign;
                given.push((w, BTreeMap::from([(j, sign)])));
            }
        }
    }
    let sized: Vec<f64> = (0..=n)
        .map(|k| match terms.get(k) {
            Some((d, _)) => d.to_f64().map_or(1.0, |d| 1.0 / d.abs().sqrt()),
            None => MUST,
        })
        .collect();
    let mut used = Vec::new();
    let mut columns = Vec::new();
    for (w, others) in given {
        let c = place(&w);
        let float = |v: &Q| v.to_f64().unwrap_or(f64::NAN);
        let mut column: Vec<f64> = c.iter().zip(&sized).map(|(c, s)| float(c) * s).collect();
        column.extend((beside.iter()).map(|j| others.get(j).map_or(0.0, |c| float(c) * MUST)));
        let size = column.iter().map(|v| v * v).sum::<f64>().sqrt();
        if size > 0.0 && size.is_finite() {
            columns.push(column.iter().map(|v| v / size).collect::<Vec<f64>>());
            used.push((c, others, size));
        }
    }
    let constant = place(&one);
    for sign in [1.0, -1.0] {
        let mut goal = vec![0.0; n + 1 + beside.len()];
        goal[0] = sign;
        let weights = nonnegative_least_squares(&columns, &goal);
        let most = weights.iter().copied().fold(0.0, f64::max);
        let mut sum = vec![Q::zero(); n + 1];
        let mut left: BTreeMap<usize, Q> = BTreeMap::new();
        // The first of them is the constant, whose weight is found exactly below.
        for (&y, (c, others, size)) in weights.iter().zip(&used).skip(1) {
            if y <= 1e-9 * most {
                continue;
            }
            let y = simple(y / size)?;
            for (s, v) in sum.iter_mut().zip(c) {
                *s += v * &y;
            }
            for (&j, v) in others {
                *left.entry(j).or_insert_with(Q::zero) += v * &y;
            }
        }
        // What is left of a column that has to cancel is at most its value at one end.
        for (k, &i) in (rank..).zip(&unit).filter(|(_, &i)| i < n) {
            left.insert(vars[i], std::mem::take(&mut sum[k]));
        }
        let mut paid = Q::zero();
        let mut open = false;
        for (j, c) in left.iter().filter(|(_, c)| !c.is_zero()) {
            let (l, u) = bounds[*j];
            let end = if c.is_positive() { u } else { l };
            if end.abs() >= INF {
                open = true;
                break;
            }
            paid += c * exact(end)?;
        }
        if open {
            continue;
        }
        for (s, v) in sum.iter_mut().zip(&constant) {
            *s += v * &paid;
        }
        // Where the form has no constant, one below 0 is made up for.
        if let Some(k) = (rank..=n).find(|&k| !constant[k].is_zero()) {
            let by = &sum[k] / &constant[k];
            if by.is_negative() {
                for (s, v) in sum.iter_mut().zip(&constant) {
                    *s -= v * &by;
                }
            }
        }
        if sum[rank..].iter().any(|v| !v.is_zero()) {
            continue;
        }
        // `a^2 / d - sum b_k^2 / d_k`, as a product.
        let form = |a: &[Q], b: &[Q]| -> Q {
            (a[..rank].iter().zip(&b[..rank]).zip(terms))
                .map(|((a, b), (d, _))| -(a * b / d))
                .sum()
        };
        // Where the form has a constant, `sum + t` is as good for every `t >= 0`.
        let mut more = Q::zero();
        if constant[rank..].iter().all(Zero::is_zero) {
            let (square, cross) = (form(&constant, &constant), form(&sum, &constant));
            let grows = square.is_positive() || (square.is_zero() && cross.is_positive());
            if grows {
                // Past the larger root of `square t^2 + 2 cross t + form(sum, sum)`.
                let by = if square.is_positive() {
                    &square
                } else {
                    &cross
                };
                more = Q::one()
                    + (cross.abs() + form(&sum, &sum).abs()) * Q::from_integer(2.into()) / by;
            } else if !square.is_zero() {
                more = (-cross / square).max(Q::zero());
            }
            for (s, v) in sum.iter_mut().zip(&constant) {
                *s += v * &more;
            }
        }
        let size = form(&sum, &sum);
        // At 0, `w z <= 0` where `l z < 0`, and the constant says `w z >= more`.
        let sure = size.is_positive() || (size.is_zero() && more.is_positive());
        if sure && !sum[0].is_zero() {
            return Some(if sum[0].is_positive() {
                Q::one()
            } else {
                -Q::one()
            });
        }
    }
    None
}

/// `v` as a fraction with a small denominator, if one is that near. Weights such as 1/3
/// then cancel as they should.
fn simple(v: f64) -> Option<Q> {
    let (mut p, mut q) = ((0i64, 1i64), (1i64, 0i64));
    let mut rest = v;
    for _ in 0..12 {
        let whole = rest.floor();
        if whole.is_nan() || whole.abs() >= 1e6 {
            break;
        }
        let k = whole as i64;
        (p, q) = (
            (p.1, k.checked_mul(p.1)?.checked_add(p.0)?),
            (q.1, k.checked_mul(q.1)?.checked_add(q.0)?),
        );
        if q.1 > 10_000 {
            break;
        }
        if (p.1 as f64 / q.1 as f64 - v).abs() <= 1e-11 * v.abs() {
            return Some(Q::new(p.1.into(), q.1.into()));
        }
        rest = 1.0 / (rest - whole);
    }
    exact(v)
}

/// `x >= 0` with the least `|sum x_j columns_j - goal|` (Lawson and Hanson 1974).
fn nonnegative_least_squares(columns: &[Vec<f64>], goal: &[f64]) -> Vec<f64> {
    let n = columns.len();
    let mut x = vec![0.0; n];
    let mut free: Vec<usize> = Vec::new();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    for _ in 0..3 * n + 10 {
        let mut rest = goal.to_vec();
        for &j in &free {
            for (r, c) in rest.iter_mut().zip(&columns[j]) {
                *r -= x[j] * c;
            }
        }
        let gain = |j: &usize| dot(&columns[*j], &rest);
        let Some(best) = (0..n)
            .filter(|j| !free.contains(j))
            .max_by(|a, b| gain(a).total_cmp(&gain(b)))
        else {
            break;
        };
        if gain(&best) <= 1e-10 || free.len() == goal.len() {
            break;
        }
        free.push(best);
        loop {
            let Some(y) = least_squares(columns, &free, goal) else {
                free.pop();
                return x;
            };
            if y.iter().all(|&v| v > 1e-13) {
                for (&j, v) in free.iter().zip(y) {
                    x[j] = v;
                }
                break;
            }
            let step = (free.iter().zip(&y))
                .filter(|(_, &v)| v <= 1e-13)
                .map(|(&j, v)| x[j] / (x[j] - v).max(1e-300))
                .fold(1.0, f64::min);
            for (&j, v) in free.iter().zip(&y) {
                x[j] += step * (v - x[j]);
            }
            let before = free.len();
            free.retain(|&j| x[j] > 1e-13);
            if free.len() == before || free.is_empty() {
                return x;
            }
            for (j, v) in x.iter_mut().enumerate() {
                if !free.contains(&j) {
                    *v = 0.0;
                }
            }
        }
    }
    x
}

/// Unconstrained, over the columns `free`, by Gram and Schmidt. `None` where these depend on
/// each other.
pub(crate) fn least_squares(
    columns: &[Vec<f64>],
    free: &[usize],
    goal: &[f64],
) -> Option<Vec<f64>> {
    let k = free.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut r = vec![vec![0.0; k]; k];
    for (c, &j) in free.iter().enumerate() {
        let mut v = columns[j].clone();
        for _ in 0..2 {
            for (i, b) in basis.iter().enumerate() {
                let along = dot(b, &v);
                r[i][c] += along;
                v.iter_mut().zip(b).for_each(|(v, b)| *v -= along * b);
            }
        }
        let size = dot(&v, &v).sqrt();
        if size < 1e-10 {
            return None;
        }
        r[c][c] = size;
        basis.push(v.iter().map(|v| v / size).collect());
    }
    let mut x: Vec<f64> = basis.iter().map(|b| dot(b, goal)).collect();
    for i in (0..k).rev() {
        for j in i + 1..k {
            x[i] -= r[i][j] * x[j];
        }
        x[i] /= r[i][i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(v: i64) -> Q {
        Q::from_integer(v.into())
    }

    fn poly(terms: &[(&[(usize, u32)], i64)]) -> Poly {
        let mut p = Poly::default();
        for (m, c) in terms {
            p.add(m.to_vec(), q(*c));
        }
        p
    }

    fn line(terms: &[(usize, i64)], constant: i64) -> Affine {
        let mut a = Affine::new(q(constant));
        for &(j, c) in terms {
            a.terms.insert(j, q(c));
        }
        a
    }

    fn at(a: &Affine, x: &[f64]) -> f64 {
        let of = |c: &Q| c.to_f64().unwrap();
        of(&a.constant) + a.terms.iter().map(|(&j, c)| of(c) * x[j]).sum::<f64>()
    }

    /// The cone holds the same points of `keep` as `p <= 0`, over a grid of the box.
    fn same(p: &Poly, c: &Cone, bounds: &[(f64, f64)], keep: impl Fn(&[f64]) -> bool) {
        let steps = 12usize;
        let (mut inside, mut outside) = (0, 0);
        for k in 0..(steps + 1).pow(bounds.len() as u32) {
            let mut k = k;
            let x: Vec<f64> = (bounds.iter())
                .map(|(l, u)| {
                    let i = k % (steps + 1);
                    k /= steps + 1;
                    l + (u - l) * i as f64 / steps as f64
                })
                .collect();
            if !keep(&x) {
                continue;
            }
            let value: f64 = (p.0.iter())
                .map(|(m, c)| {
                    let of = |(j, e): &(usize, u32)| x[*j].powi(*e as i32);
                    c.to_f64().unwrap() * m.iter().map(of).product::<f64>()
                })
                .sum();
            if value.abs() < 1e-9 {
                continue;
            }
            let norm: f64 = (c.squares.iter())
                .map(|(w, a)| w.to_f64().unwrap() * at(a, &x).powi(2))
                .sum();
            assert_eq!(value < 0.0, norm.sqrt() <= at(&c.bound, &x), "{x:?}");
            *(if value < 0.0 {
                &mut inside
            } else {
                &mut outside
            }) += 1;
        }
        assert!(inside > 20 && outside > 20, "{inside} {outside}");
    }

    /// `t s + t y - s y <= 0`. At `y = s = 0` the row holds for every `t`, so the bounds
    /// alone do not say which half; `t <= y` does.
    #[test]
    fn a_perspective_needs_its_row() {
        let p = poly(&[
            (&[(0, 1), (1, 1)], 1),
            (&[(0, 1), (2, 1)], 1),
            (&[(1, 1), (2, 1)], -1),
        ]);
        let bounds = [(0.0, 1.0), (0.0, 9.0), (0.0, 1.0)];
        assert!(cone(&p, &Known::new(Vec::new()), &bounds, &|| false).is_none());
        let known = Known::new(vec![line(&[(2, 1), (0, -1)], 0)]);
        let c = cone(&p, &known, &bounds, &|| false).expect("a cone");
        same(&p, &c, &bounds, |x| x[0] <= x[2]);
        // Bounds that are not 0 bring in constants, which the form has not.
        let near = [(0.2199999999, 0.98), (0.1, 50.0), (0.0, 1.0)];
        assert!(cone(&p, &known, &near, &|| false).is_some());
        // The same with another column that the row only bounds.
        let wider = [bounds[0], bounds[1], bounds[2], (-2.0, 0.0)];
        let known = Known::new(vec![line(&[(2, 1), (0, -1), (3, 1)], 0)]);
        assert!(cone(&p, &known, &wider, &|| false).is_some());
        let known = Known::new(vec![line(&[(2, 1), (0, -1), (3, -1)], 0)]);
        assert!(cone(&p, &known, &wider, &|| false).is_none());
    }

    /// `k y^2 - 2 x y - k x <= 2 k - 8` is a cone for every `k`. Its bound is `x + k^2 / 2`, and
    /// `x` is no longer in it once `k` is large.
    #[test]
    fn a_cone_whose_numbers_hide_the_row_is_not_used() {
        for (k, used) in [(1, true), (1000, true), (1_000_000_000, false)] {
            let p = poly(&[
                (&[(1, 2)], k),
                (&[(0, 1), (1, 1)], -2),
                (&[(0, 1)], -k),
                (&[], 8 - 2 * k),
            ]);
            let bounds = [(0.0, 3.0), (1.0, 2.0)];
            let c = cone(&p, &Known::new(Vec::new()), &bounds, &|| false);
            assert_eq!(c.is_some(), used, "{k}");
        }
    }

    /// `(x - 1) (y + 2) >= 3`, with linear terms, on either branch of the hyperbola.
    #[test]
    fn a_hyperbola_has_the_branch_of_its_box() {
        let p = poly(&[
            (&[(0, 1), (1, 1)], -1),
            (&[(0, 1)], -2),
            (&[(1, 1)], 1),
            (&[], 5),
        ]);
        for (bounds, sure) in [
            ([(1.0, 9.0), (-2.0, 7.0)], true),
            ([(-9.0, 1.0), (-9.0, -2.0)], true),
            ([(-9.0, 9.0), (-1.0, 7.0)], true),
            // `y + 2` alone is on the edge of a proof; a little of `x + 9` completes it.
            ([(-9.0, 9.0), (-2.0, 7.0)], true),
            ([(-INF, INF), (-1.9, INF)], true),
            ([(-9.0, 9.0), (-9.0, 9.0)], false),
        ] {
            let c = cone(&p, &Known::new(Vec::new()), &bounds, &|| false);
            assert_eq!(c.is_some(), sure, "{bounds:?}");
            if let Some(c) = c.filter(|_| bounds[0].1 < INF) {
                same(&p, &c, &bounds, |_| true);
            }
        }
    }

    /// `(3 - x1 - .. - x7) (s + 3) >= 9` over seven variables that need equal weights.
    #[test]
    fn a_sum_in_a_hyperbola_is_one_term() {
        let mut p = poly(&[(&[(7, 1)], -3)]);
        for j in 0..7 {
            p.add(vec![(j, 1), (7, 1)], q(1));
            p.add(vec![(j, 1)], q(3));
        }
        let mut bounds = vec![(0.0, 3.000000003); 7];
        bounds.push((0.0, 5488.145556850857));
        let c = cone(&p, &Known::new(Vec::new()), &bounds, &|| false).expect("a cone");
        let mut x = [0.1; 8];
        x[7] = 1.0;
        assert!(at(&c.bound, &x) > 0.0);
        x[6] = 5.0;
        x[7] = -20.0;
        assert!(at(&c.bound, &x) < 0.0);
    }

    #[test]
    fn a_convex_or_indefinite_row_stays() {
        let none = Known::new(Vec::new());
        let bounds = [(0.0, 5.0); 4];
        let convex = poly(&[(&[(0, 2)], 1), (&[(1, 1)], -1)]);
        assert!(cone(&convex, &none, &bounds, &|| false).is_none());
        let two = poly(&[(&[(0, 1), (1, 1)], -1), (&[(2, 1), (3, 1)], -1), (&[], 1)]);
        assert!(cone(&two, &none, &bounds, &|| false).is_none());
        // `x^2 <= y^2 - 1` with the constant on the wrong side is `y^2 <= x^2 + 1`.
        let hole = poly(&[(&[(0, 2)], 1), (&[(1, 2)], -1), (&[], -1)]);
        assert!(cone(&hole, &none, &bounds, &|| false).is_none());
    }

    #[test]
    fn least_squares_stay_nonnegative() {
        let x = nonnegative_least_squares(
            &[vec![1.0, 0.0], vec![1.0, 1.0], vec![0.0, -1.0]],
            &[1.0, 0.5],
        );
        assert!((x[0] - 0.5).abs() < 1e-12 && (x[1] - 0.5).abs() < 1e-12 && x[2] == 0.0);
        let x = nonnegative_least_squares(&[vec![-1.0, 0.0], vec![1.0, 1.0]], &[1.0, -1.0]);
        assert_eq!(x, [0.0, 0.0]);
    }
}
