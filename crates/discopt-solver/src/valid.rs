//! Quadratic rows that every point of a model satisfies (#2610), for the relaxations of
//! [`crate::moments`]. Each is written in fractions, so it is exactly the product it says.
//!
//! * `(a'x - b) x_p = 0` for a linear equality, and `(b - a'x)(x_p - l) >= 0` for an
//!   inequality and a bound: the first level of the reformulation-linearization technique
//!   (Sherali and Adams 1990). Two bounds give the envelopes of McCormick (1976).
//! * `x_i x_j = 0` for 0/1 variables that a row keeps from being 1 together.
//! * The cycle rows of Barahona and Mahjoub (1986). For `x` in `[0, 1]` let
//!   `t_ij = x_i + x_j - 2 x_i x_j`. For a cycle `C` and an odd part `F` of it,
//!   `sum_F (1 - t) + sum_{C - F} t >= 1`: 0/1 points differ along an even number of the edges
//!   of a cycle, and any other `x` is the mean of independent 0/1 variables, whose
//!   products have the products of the means (Burer and Letchford 2009).
//! * `(v'(1, x))^2 >= 0`.
//!
//! After `_relax/rlt.py`, `rlt_cuts.py`, `cycle_cuts.py` and `psd_cuts.py`.

use crate::moments::{eigen, Row, ONE};
use crate::poly::{exact, Poly};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::collections::{BTreeMap, BTreeSet, HashMap};

type Q = BigRational;
type Pair = (usize, usize);

/// Most cycles looked at, triangles first.
const MAX_CYCLES: usize = 20_000;
/// Variables of a square, and most squares looked at in one round.
const MAX_SQUARE: usize = 12;
const MAX_SQUARES: usize = 400;
/// Terms of a row that is looked at for pairs that exclude each other.
const MAX_EXCLUSIVE: usize = 200;
/// Entries of a square below this part of its largest are left out.
const DROP: f64 = 1e-9;

fn line(terms: &[(usize, Q)], constant: Q) -> Poly {
    let mut p = Poly::constant(constant);
    for (j, c) in terms {
        p.add(vec![(*j, 1)], c.clone());
    }
    p
}

fn times(a: &Poly, b: &Poly) -> Poly {
    let mut out = Poly::default();
    for (m, x) in &a.0 {
        for (k, y) in &b.0 {
            let mut both = m.clone();
            both.extend(k);
            both.sort_unstable();
            if let [(i, 1), (j, 1)] = both[..] {
                if i == j {
                    both = vec![(i, 2)];
                }
            }
            out.add(both, x * y);
        }
    }
    out
}

fn nonnegative(body: Poly) -> Row {
    Row {
        body,
        lower: Some(Q::zero()),
        upper: None,
    }
}

fn zero(body: Poly) -> Row {
    Row {
        body,
        lower: Some(Q::zero()),
        upper: Some(Q::zero()),
    }
}

/// `x_j - l` and `u - x_j`, for the bounds that `j` has.
fn from_bounds(j: usize, lo: &[f64], hi: &[f64]) -> Vec<Poly> {
    let end = |v: f64, sign: i32| {
        let v = crate::certificate::finite(v)?;
        let sign = Q::from_integer(sign.into());
        Some(line(&[(j, sign.clone())], -(sign * v)))
    };
    [end(lo[j], 1), end(hi[j], -1)]
        .into_iter()
        .flatten()
        .collect()
}

/// `x^2 = x`
pub(crate) fn whole(j: usize) -> Row {
    let mut p = Poly::default();
    p.add(vec![(j, 2)], Q::one());
    p.add(vec![(j, 1)], -Q::one());
    zero(p)
}

/// The products of the bounds of `i` with those of `j`. For one variable that is
/// `(x - l)(u - x) >= 0`, and with `tangents` the squares of the two too.
pub(crate) fn envelopes((i, j): Pair, lo: &[f64], hi: &[f64], tangents: bool) -> Vec<Row> {
    let (a, b) = (from_bounds(i, lo, hi), from_bounds(j, lo, hi));
    let mut out = Vec::new();
    for (k, p) in a.iter().enumerate() {
        for (l, q) in b.iter().enumerate() {
            if i != j || k < l || (tangents && k == l) {
                out.push(nonnegative(times(p, q)));
            }
        }
    }
    out
}

/// A linear row as `(terms, constant)`: 0 for an equality, not negative otherwise.
type Linear = (Vec<(usize, Q)>, Q);

/// The linear equalities, and the sides of the other linear rows.
pub(crate) fn linear_sides(rows: &[Row]) -> (Vec<Linear>, Vec<Linear>) {
    let (mut equal, mut other) = (Vec::new(), Vec::new());
    for r in rows {
        let mut terms = Vec::new();
        let mut constant = Q::zero();
        let mut fits = true;
        for (m, c) in &r.body.0 {
            match m[..] {
                [] => constant = c.clone(),
                [(j, 1)] => terms.push((j, c.clone())),
                _ => fits = false,
            }
        }
        if !fits || terms.is_empty() {
            continue;
        }
        terms.sort_by_key(|t| t.0);
        if let (Some(l), Some(u)) = (&r.lower, &r.upper) {
            if l == u {
                equal.push((terms, constant - l));
                continue;
            }
        }
        if let Some(u) = &r.upper {
            let away = terms.iter().map(|(j, c)| (*j, -c)).collect();
            other.push((away, u - &constant));
        }
        if let Some(l) = &r.lower {
            other.push((terms, constant - l));
        }
    }
    (equal, other)
}

/// `(a'x - b) x_p = 0`
pub(crate) fn multiplied((terms, constant): &Linear, p: usize) -> Row {
    let factor = line(&[(p, Q::one())], Q::zero());
    zero(times(&line(terms, constant.clone()), &factor))
}

/// The pairs of 0/1 variables that no point has at 1 together, by one row.
pub(crate) fn exclusive(equal: &[Linear], other: &[Linear], binary: &[bool]) -> BTreeSet<Pair> {
    let mut out = BTreeSet::new();
    let mut look = |terms: &[(usize, Q)], constant: Q| {
        // `terms + constant >= 0` with every variable 0/1
        let most: Q = (terms.iter().filter(|t| t.1.is_positive()))
            .map(|t| t.1.clone())
            .sum::<Q>()
            + constant;
        for (k, (i, a)) in terms.iter().enumerate() {
            for (j, b) in terms[k + 1..].iter().filter(|_| !a.is_positive()) {
                if !b.is_positive() && (&most + a + b).is_negative() {
                    out.insert((*i, *j));
                }
            }
        }
    };
    let fits = |t: &[(usize, Q)]| t.len() <= MAX_EXCLUSIVE && t.iter().all(|t| binary[t.0]);
    for (terms, constant) in equal.iter().chain(other).filter(|l| fits(&l.0)) {
        look(terms, constant.clone());
    }
    for (terms, constant) in equal.iter().filter(|l| fits(&l.0)) {
        let away: Vec<(usize, Q)> = terms.iter().map(|(j, c)| (*j, -c)).collect();
        look(&away, -constant.clone());
    }
    out
}

/// Where a relaxation has its products, to look for rows that they break.
pub(crate) struct At<'a> {
    pub(crate) products: &'a HashMap<Pair, f64>,
    pub(crate) lo: &'a [f64],
    pub(crate) hi: &'a [f64],
}

impl At<'_> {
    fn value(&self, i: usize, j: usize) -> Option<f64> {
        if i == ONE && j == ONE {
            return Some(1.0);
        }
        self.products.get(&(i.min(j), i.max(j))).copied()
    }

    /// By how much `row` is broken here, relative to its terms; `None` if it needs a product
    /// that is not there.
    fn broken(&self, row: &Row) -> Option<f64> {
        let (mut sum, mut size) = (0.0, 0.0f64);
        for (m, c) in &row.body.0 {
            let v = match crate::moments::pair(m) {
                Some((i, j)) => self.value(i, j)?,
                None => 1.0,
            };
            let t = crate::certificate::near(c) * v;
            sum += t;
            size = size.max(crate::certificate::near(c).abs()).max(t.abs());
        }
        Some(-sum / size.max(f64::MIN_POSITIVE))
    }

    /// The envelopes of `pairs` that the products here break.
    pub(crate) fn envelopes(&self, pairs: &BTreeSet<Pair>, out: &mut Vec<(f64, Row)>) {
        for &p in pairs.iter().filter(|p| p.0 != p.1) {
            for row in envelopes(p, self.lo, self.hi, true) {
                if let Some(by) = self.broken(&row).filter(|v| *v > 1e-6) {
                    out.push((by, row));
                }
            }
        }
    }

    /// The products of `sides` with bounds that the products here break.
    pub(crate) fn products_of(&self, sides: &[Linear], out: &mut Vec<(f64, Row)>) {
        let mut partners: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for &(i, j) in self.products.keys().filter(|p| p.1 != ONE) {
            partners.entry(i).or_default().insert(j);
            partners.entry(j).or_default().insert(i);
        }
        for (terms, constant) in sides {
            let Some(near) = partners.get(&terms[0].0) else {
                continue;
            };
            for &p in near {
                if !terms.iter().all(|t| self.value(t.0, p).is_some()) {
                    continue;
                }
                let side = line(terms, constant.clone());
                for bound in from_bounds(p, self.lo, self.hi) {
                    let row = nonnegative(times(&side, &bound));
                    if let Some(by) = self.broken(&row).filter(|v| *v > 1e-6) {
                        out.push((by, row));
                    }
                }
            }
        }
    }

    /// The cycle rows that the products here break.
    pub(crate) fn cycles(&self, out: &mut Vec<(f64, Row)>) {
        let unit = |j: usize| self.lo[j] >= 0.0 && self.hi[j] <= 1.0;
        let mut near: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for &(i, j) in self.products.keys() {
            if j != ONE && i != j && unit(i) && unit(j) {
                near.entry(i).or_default().insert(j);
                near.entry(j).or_default().insert(i);
            }
        }
        let differ = |i: usize, j: usize| -> Option<f64> {
            Some(self.value(i, ONE)? + self.value(j, ONE)? - 2.0 * self.value(i, j)?)
        };
        for cycle in cycles(&near) {
            let k = cycle.len();
            let edges = (0..k).map(|e| (cycle[e], cycle[(e + 1) % k]));
            let edges: Vec<Pair> = edges.collect();
            let Some(t) = (edges.iter())
                .map(|&(i, j)| differ(i, j))
                .collect::<Option<Vec<f64>>>()
            else {
                continue;
            };
            for odd in (0..1u32 << k).filter(|s| s.count_ones() % 2 == 1) {
                let sum: f64 = (t.iter().enumerate())
                    .map(|(e, t)| if odd >> e & 1 == 1 { 1.0 - t } else { *t })
                    .sum();
                if 1.0 - sum > 1e-6 {
                    out.push((1.0 - sum, cycle_row(&edges, odd)));
                }
            }
        }
    }

    /// Squares `(v'(1, x))^2 >= 0` that the products here break.
    pub(crate) fn squares(&self, out: &mut Vec<(f64, Row)>) {
        let mut near: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for &(i, j) in self.products.keys().filter(|p| p.1 != ONE) {
            if self.value(i, i).is_some() && self.value(j, j).is_some() {
                near.entry(i).or_default().insert(j);
                near.entry(j).or_default().insert(i);
            }
        }
        // From each variable, those that raise the violation of a pair first.
        let mut seen = BTreeSet::new();
        for (&i, others) in &near {
            if seen.len() >= MAX_SQUARES {
                break;
            }
            let mut clique = vec![i];
            let mut open: Vec<usize> = others.iter().copied().filter(|&j| j != i).collect();
            let off = |j: usize, k: usize| -> f64 {
                let v = |a, b| self.value(a, b).unwrap_or(0.0);
                (v(j, k) - v(j, ONE) * v(k, ONE)).abs()
            };
            while clique.len() < MAX_SQUARE && !open.is_empty() {
                let gain = |j: &usize| clique.iter().map(|&k| off(*j, k)).sum::<f64>();
                let best = (open.iter().copied())
                    .max_by(|a, b| gain(a).total_cmp(&gain(b)).then(b.cmp(a)))
                    .expect("not empty");
                clique.push(best);
                open.retain(|j| *j != best && near[&best].contains(j));
            }
            clique.sort_unstable();
            if !seen.insert(clique.clone()) {
                continue;
            }
            clique.push(ONE);
            if clique.iter().any(|&j| self.value(j, ONE).is_none()) {
                clique.pop();
            }
            // Measured in the size of each, for a violation that does not depend on units.
            let k = clique.len();
            let scale: Vec<f64> = (clique.iter())
                .map(|&j| {
                    self.value(j, j)
                        .unwrap_or(0.0)
                        .abs()
                        .sqrt()
                        .max(1e-9)
                        .recip()
                })
                .collect();
            let mut m = Vec::with_capacity(k * k);
            for (a, &i) in clique.iter().enumerate() {
                for (b, &j) in clique.iter().enumerate() {
                    m.push(self.value(i, j).unwrap_or(0.0) * scale[a] * scale[b]);
                }
            }
            let (values, vectors) = eigen(m, k);
            for (e, &value) in values.iter().enumerate() {
                if value > -1e-6 {
                    continue;
                }
                let v: Vec<f64> = (0..k).map(|i| vectors[i * k + e] * scale[i]).collect();
                let most = v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let mut sum = Poly::default();
                for (&j, &v) in clique.iter().zip(&v) {
                    // Short numbers keep the fractions short.
                    let v = f64::from((v / most) as f32);
                    if v.abs() > DROP {
                        let m = if j == ONE { vec![] } else { vec![(j, 1)] };
                        sum.add(m, exact(v).unwrap_or_else(Q::zero));
                    }
                }
                out.push((-value, nonnegative(times(&sum, &sum))));
            }
        }
    }
}

fn cycle_row(edges: &[Pair], odd: u32) -> Row {
    let mut p = Poly::constant(-Q::one());
    let number = |v: i32| Q::from_integer(v.into());
    for (e, &(i, j)) in edges.iter().enumerate() {
        let sign = if odd >> e & 1 == 1 { -1 } else { 1 };
        if sign < 0 {
            p.add(vec![], Q::one());
        }
        p.add(vec![(i, 1)], number(sign));
        p.add(vec![(j, 1)], number(sign));
        p.add(vec![(i.min(j), 1), (i.max(j), 1)], number(-2 * sign));
    }
    nonnegative(p)
}

/// The triangles of a graph, then its cycles of four that have no chord.
fn cycles(near: &BTreeMap<usize, BTreeSet<usize>>) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for (&a, of_a) in near {
        for &b in of_a.range(a + 1..) {
            for &c in of_a.intersection(&near[&b]).filter(|c| **c > b) {
                out.push(vec![a, b, c]);
                if out.len() >= MAX_CYCLES {
                    return out;
                }
            }
        }
    }
    // `a` is the least of the four, `c` is across from it.
    for (&a, of_a) in near {
        let ends: Vec<usize> = of_a.range(a + 1..).copied().collect();
        for (k, &b) in ends.iter().enumerate() {
            for &d in ends[k + 1..].iter().filter(|d| !near[&b].contains(d)) {
                for &c in near[&b].intersection(&near[&d]) {
                    if c > a && !of_a.contains(&c) {
                        out.push(vec![a, b, c, d]);
                        if out.len() >= MAX_CYCLES {
                            return out;
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::certificate::near;

    fn holds(row: &Row, x: &[f64]) -> bool {
        let v: f64 = (row.body.0.iter())
            .map(|(m, c)| near(c) * m.iter().map(|t| x[t.0].powi(t.1 as i32)).product::<f64>())
            .sum();
        row.lower.as_ref().is_none_or(|l| v >= near(l) - 1e-9)
            && row.upper.as_ref().is_none_or(|u| v <= near(u) + 1e-9)
    }

    /// Products drawn at random break rows of every kind; no point of the model does.
    #[test]
    fn rows_hold_at_every_point() {
        let mut state = 3u64;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = 5;
        let (lo, hi) = (vec![0.0; n], vec![1.0; n]);
        // x0 + x1 + x2 = 1 and x3 + x4 <= 1
        let one = Q::one();
        let rows = [
            Row {
                body: line(
                    &[(0, one.clone()), (1, one.clone()), (2, one.clone())],
                    Q::zero(),
                ),
                lower: Some(one.clone()),
                upper: Some(one.clone()),
            },
            Row {
                body: line(&[(3, one.clone()), (4, one.clone())], Q::zero()),
                lower: None,
                upper: Some(one),
            },
        ];
        let (equal, other) = linear_sides(&rows);
        assert_eq!((equal.len(), other.len()), (1, 1));
        let pairs = exclusive(&equal, &other, &[true; 5]);
        assert_eq!(pairs, BTreeSet::from([(0, 1), (0, 2), (1, 2), (3, 4)]));
        let mut kinds = [0; 3];
        let mut checked = 0;
        for round in 0..30 {
            let mut products = HashMap::new();
            for i in 0..n {
                products.insert((i, ONE), draw());
                for j in i..n {
                    if round % 2 == 0 || (i, j) != (0, 2) {
                        products.insert((i, j), draw());
                    }
                }
            }
            let at = At {
                products: &products,
                lo: &lo,
                hi: &hi,
            };
            let mut found = Vec::new();
            at.products_of(&other, &mut found);
            kinds[0] += found.len();
            let before = found.len();
            at.cycles(&mut found);
            kinds[1] += found.len() - before;
            let before = found.len();
            at.squares(&mut found);
            kinds[2] += found.len() - before;
            for p in 0..n {
                found.push((1.0, multiplied(&equal[0], p)));
                found.extend(
                    envelopes((p, (p + 1) % n), &lo, &hi, true)
                        .into_iter()
                        .map(|r| (1.0, r)),
                );
                found.extend(
                    envelopes((p, p), &lo, &hi, true)
                        .into_iter()
                        .map(|r| (1.0, r)),
                );
            }
            for _ in 0..10 {
                let (a, b, c) = (draw(), draw(), draw());
                let all = a + b + c;
                let d = draw();
                let x = [a / all, b / all, c / all, d, (1.0 - d) * draw()];
                for (_, row) in &found {
                    assert!(holds(row, &x), "{row:?} {x:?}");
                    checked += 1;
                }
            }
        }
        assert!(kinds.iter().all(|k| *k > 20), "{kinds:?}");
        assert!(checked > 5000);
    }

    #[test]
    fn cycles_of_three_and_four() {
        // A square with one diagonal, and a square without.
        let mut near: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for (i, j) in [
            (0, 1),
            (1, 2),
            (2, 3),
            (0, 3),
            (0, 2),
            (4, 5),
            (5, 6),
            (6, 7),
            (4, 7),
        ] {
            near.entry(i).or_default().insert(j);
            near.entry(j).or_default().insert(i);
        }
        let all = cycles(&near);
        assert_eq!(all, [vec![0, 1, 2], vec![0, 2, 3], vec![4, 5, 6, 7]]);
    }
}
