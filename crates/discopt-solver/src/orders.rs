//! Orders of things where the cost depends on what lies between what, such as layouts in one row.
//!
//! In the single-row layout problem departments of given lengths stand in a row, and each pair costs
//! its flow times the distance of the two centres. What an order decides of it is which
//! departments lie between which others:
//!
//! ```text
//! min  c + sum over r and pairs p, q of  w_rpq [r lies between p and q]
//! ```
//!
//! MINLPLib has it with a 0/1 variable for each pair, "a stands before b", the rows that make these
//! an order, and products of two such variables. A relaxation with one matrix for all products, the
//! usual one (Anjos, Kennings and Vannelli 2005; Hungerlaender and Rendl 2013), has as many rows as there
//! are pairs. But a product that has a cost has a thing `r` in both of its pairs, and seen from `r`
//! every other thing stands on one of two sides. With `s_p = 1` or `-1` for the side of `p`
//!
//! ```text
//! [r lies between p and q] = (1 - s_p s_q) / 2
//! ```
//!
//! so each `r` has a matrix `X_r = s s'` of its own, no larger than the number of things: positive
//! semidefinite, with ones on the diagonal, and with the rows of the cut polytope, of which the
//! triangles are taken here:
//!
//! ```text
//! a b X_pq + a c X_po + b c X_qo >= -1    for all signs a, b, c
//! ```
//!
//! What ties the matrices together is that of three things exactly one lies between the other two,
//! one equation for each three (these are the variables of Amaral 2009, whose linear relaxation has other
//! rows of the same polytope). A linear cost of "a before b" is a cost of the side itself. Then `s`
//! gets one more entry, which is 1, and what `r` sees of `p` is the opposite of what `p` sees of `r`.
//!
//! *The bound.* For any prices `y` on the equations, `t >= 0` on the triangles and `u` on the diagonals,
//! with `M_r` what then stands before `X_r`, and for `M_r + d_r I` positive semidefinite,
//!
//! ```text
//! sum y + sum u - sum t - sum over r of d_r n_r
//! ```
//!
//! is a bound, since `X_r` has the trace `n_r`. The prices come from the proximal method of Povh, Rendl and
//! Wiegele (2006) and Malick, Povh, Rendl and Wiegele (2009): the relaxation plus the squared
//! distance to the last matrices has a smooth dual without constraints but `t >= 0`, which a quasi-Newton
//! method with limited memory climbs. Triangles that the matrices break come in between, and those
//! without a price go.
//!
//! **The bound is proved**: `d_r` is a shift for which the factors of `M_r + d_r I` exist with an
//! allowance for all rounding, and the sums have theirs. The order comes from a local search, and is
//! checked on the model as given.

use crate::certificate::{near, shortfall};
use crate::linear::gap_closed;
use crate::poly::{exact, Poly};
use crate::tanks::column;
use crate::whole_rows::{line, terms};
use crate::{Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::SolveMethod;
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use discopt_core::parallel::threads_available;
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::{HashMap, HashSet};

type Q = BigRational;

/// Fewest and most things in the order.
const LEAST: usize = 5;
const MOST: usize = 120;
/// The weight of the squared distance to the last matrices, for costs near 1.
const NEAR: f64 = 1e-3;
/// Steps of the quasi-Newton method for one set of triangles, and those of the first climb, which has none.
const STEPS: usize = 40;
const FIRST: usize = 60;
/// Pairs of steps that it keeps.
const MEMORY: usize = 4;
/// New triangles of a matrix in a round, for each thing.
const TRIANGLES: usize = 8;
/// By how much a triangle is broken before it is added.
const BROKEN: f64 = 5e-3;
/// Rounds between two proofs of the bound.
const PROVED: usize = 4;
/// The climb ends when what is left would take longer than so many proofs at the pace of the last ones.
const PATIENCE: f64 = 400.0;
/// Descents of the local search before the first climb and after each.
const DESCENTS: usize = 60;
const MORE: usize = 12;
/// Kicks from one order before the search starts anew.
const KICKS: usize = 400;
/// The reading gets one part in so many of the time.
const SHARE: u32 = 4;
/// Rounding of one operation.
const U: f64 = f64::EPSILON / 2.0;

/// The model.
pub(crate) struct Orders {
    n: usize,
    /// For each pair `a < b`, in rows: its column, and whether 1 there means that `a` is first.
    pairs: Vec<(usize, bool)>,
    /// `w_rpq` at `(r n + p) n + q`, the same for `p` and `q` exchanged.
    weight: Vec<f64>,
    /// What "a before b" costs at `a n + b`; empty if that is nothing for all.
    side: Vec<f64>,
    number: Q,
    /// The column that holds the cost, and its row: `cost = scale * column + shift`.
    top: Option<(usize, Q, Q)>,
}

/// A row of the order: the values of three columns that it forbids.
type Forbidden = [(usize, bool); 3];

fn forbidden(model: &ModelRepr, k: usize) -> Option<Forbidden> {
    let c = &model.constraints[k];
    let (nodes, number) = terms(model, c.body);
    if nodes.len() != 3 {
        return None;
    }
    let sign = match c.sense {
        ConstraintSense::Le => 1.0,
        ConstraintSense::Ge => -1.0,
        ConstraintSense::Eq => return None,
    };
    let mut out = [(0, false); 3];
    let mut size = 0.0;
    for (to, node) in out.iter_mut().zip(nodes) {
        let (j, w) = line(model, node)?;
        let w = w * sign;
        if size == 0.0 {
            size = w.abs();
        }
        if w.abs() != size || size == 0.0 {
            return None;
        }
        *to = (j, w > 0.0);
    }
    // Only the point with the greatest body breaks the row.
    let ones = out.iter().filter(|t| t.1).count() as f64;
    let side = sign * (c.rhs - number) / size;
    if !(side >= ones - 1.0 && side < ones) {
        return None;
    }
    out.sort_unstable();
    (out[0].0 != out[1].0 && out[1].0 != out[2].0).then_some(out)
}

/// The things behind the columns: for each pair its column and direction.
fn named(m: usize, n: usize, rows: &[Forbidden]) -> Option<Vec<(usize, bool)>> {
    // What three columns of one row forbid, and the third of each two.
    let mut of: HashMap<[usize; 3], Vec<[bool; 3]>> = HashMap::with_capacity(rows.len() / 2);
    for r in rows {
        let values = [r[0].1, r[1].1, r[2].1];
        of.entry([r[0].0, r[1].0, r[2].0]).or_default().push(values);
    }
    if of.len() != n * (n - 1) * (n - 2) / 6 {
        return None;
    }
    let mut third: HashMap<(usize, usize), (usize, [usize; 3])> =
        HashMap::with_capacity(3 * of.len());
    for (k, v) in &of {
        let both = v.len() == 2 && (0..3).all(|i| v[0][i] != v[1][i]);
        if !both {
            return None;
        }
        for (a, b, c) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
            third
                .insert((k[a], k[b]), (k[c], *k))
                .is_none()
                .then_some(())?;
        }
    }
    let third = |a: usize, b: usize| third.get(&(a.min(b), a.max(b)));
    // The values that are forbidden where column `v` has the value `x`.
    let values = |key: &[usize; 3], v: usize, x: bool| -> Option<[(usize, bool); 3]> {
        let at = key.iter().position(|&j| j == v)?;
        let row = of[key].iter().find(|r| r[at] == x)?;
        Some([0, 1, 2].map(|i| (key[i], row[i])))
    };
    let value = |found: &[(usize, bool); 3], v: usize| found.iter().find(|t| t.0 == v).map(|t| t.1);
    let mut columns: Vec<usize> = of.keys().flatten().copied().collect();
    columns.sort_unstable();
    columns.dedup();
    if columns.len() != m {
        return None;
    }
    let at = |a: usize, b: usize| a * n + b;
    let mut pairs = vec![(usize::MAX, false); n * n];
    // The first column is the pair of 0 and 1, and 1 there says that 0 is first. Each row with it
    // has one more thing `k`, and forbids that 0 is before 1, 1 before `k` and `k` before 0.
    let first = columns[0];
    pairs[at(0, 1)] = (first, true);
    let mut with: Vec<[usize; 3]> = of.keys().filter(|k| k.contains(&first)).copied().collect();
    with.sort_unstable();
    if with.len() != n - 2 {
        return None;
    }
    for (k, key) in (2..).zip(&with) {
        let mut rest: Vec<usize> = key.iter().copied().filter(|&j| j != first).collect();
        if k > 2 && third(rest[0], pairs[at(0, 2)].0).is_none() {
            rest.swap(0, 1);
        }
        let row = values(key, first, true)?;
        pairs[at(0, k)] = (rest[0], !value(&row, rest[0])?);
        pairs[at(1, k)] = (rest[1], value(&row, rest[1])?);
    }
    for a in 2..n {
        for b in a + 1..n {
            let ((i, x), (j, y)) = (pairs[at(0, a)], pairs[at(0, b)]);
            let (k, key) = third(i, j)?;
            // 0 before `a`, `a` before `b`, `b` before 0
            let row = values(key, i, x)?;
            if value(&row, j)? == y {
                return None;
            }
            pairs[at(a, b)] = (*k, value(&row, *k)?);
        }
    }
    let used: HashSet<usize> = (0..n)
        .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
        .map(|(a, b)| pairs[at(a, b)].0)
        .collect();
    if used.len() != m {
        return None;
    }
    // Every three things, as their rows have it.
    for a in 0..n {
        for b in a + 1..n {
            for c in b + 1..n {
                let (p, q, r) = (pairs[at(a, b)], pairs[at(b, c)], pairs[at(a, c)]);
                let (k, key) = third(p.0, q.0)?;
                let row = values(key, p.0, p.1)?;
                if *k != r.0 || value(&row, q.0)? != q.1 || value(&row, r.0)? == r.1 {
                    return None;
                }
            }
        }
    }
    Some(pairs)
}

impl Orders {
    /// `None` if the model is not of this kind.
    fn of(model: &ModelRepr, deadline: Option<Instant>) -> Option<Self> {
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let (mut binary, mut other) = (0, Vec::new());
        for (j, v) in model.variables.iter().enumerate() {
            if v.var_type == VarType::Continuous {
                other.push(j);
            } else if v.lb[0] == 0.0 && v.ub[0] == 1.0 {
                binary += 1;
            } else {
                return None;
            }
        }
        // As many columns as pairs, and two rows for each three things.
        let n = (1.0 + (1.0 + 8.0 * binary as f64).sqrt()) as usize / 2;
        if !(LEAST..=MOST).contains(&n) || n * (n - 1) / 2 != binary || other.len() > 1 {
            return None;
        }
        let order = n * (n - 1) * (n - 2) / 3;
        if model.constraints.len() != order + other.len() {
            return None;
        }
        let (mut rows, mut cost_row) = (Vec::with_capacity(order), None);
        for k in 0..model.constraints.len() {
            match forbidden(model, k) {
                Some(r) => rows.push(r),
                None if cost_row.is_none() && !other.is_empty() => cost_row = Some(k),
                None => return None,
            }
            if k.is_multiple_of(4096) && clock::over(deadline) {
                return None;
            }
        }
        let pairs = named(binary, n, &rows)?;
        let (top, cost) = Self::cost(model, other.first().copied(), cost_row)?;
        let mut of_column = vec![(0, 0); model.n_vars];
        for a in 0..n {
            for b in a + 1..n {
                let (j, before) = pairs[a * n + b];
                of_column[j] = if before { (a, b) } else { (b, a) };
            }
        }
        let mut out = Orders {
            n,
            pairs,
            weight: vec![0.0; n * n * n],
            side: Vec::new(),
            number: Q::zero(),
            top,
        };
        out.weigh(&cost, &of_column)?;
        Some(out)
    }

    /// The cost, which is to be the least, in the columns of the order. Where a column of its own holds it,
    /// one row has that column above the rest.
    #[allow(clippy::type_complexity)]
    fn cost(
        model: &ModelRepr,
        column_of: Option<usize>,
        row: Option<usize>,
    ) -> Option<(Option<(usize, Q, Q)>, Poly)> {
        let of = |id| Poly::of(model, id, &column);
        let minus = -Q::one();
        let mut objective = of(model.objective)?;
        if model.objective_sense == ObjectiveSense::Maximize {
            objective = Poly::default().plus(objective, &minus);
        }
        let Some(j) = column_of else {
            return Some((None, objective));
        };
        // `scale x_j + shift`, and a row `by x_j + rest (sense) side`
        let scale = objective.0.remove(&vec![(j, 1)])?;
        let shift = objective.0.remove(&Vec::new()).unwrap_or_else(Q::zero);
        let c = &model.constraints[row?];
        let mut rest = of(c.body)?;
        let by = rest.0.remove(&vec![(j, 1)])?;
        let has = |p: &Poly| p.0.keys().flatten().any(|t| t.0 == j);
        let above = match c.sense {
            ConstraintSense::Eq => true,
            ConstraintSense::Ge => (&by * &scale) > Q::zero(),
            ConstraintSense::Le => (&by * &scale) < Q::zero(),
        };
        if !objective.0.is_empty() || has(&rest) || !above {
            return None;
        }
        // cost = scale (side - rest) / by + shift
        let times = &scale / &by;
        let number = exact(c.rhs)? * &times + &shift;
        let cost = Poly::constant(number).plus(rest, &-times);
        Some((Some((j, scale, shift)), cost))
    }

    /// Write `cost` by what lies between what.
    fn weigh(&mut self, cost: &Poly, of_column: &[(usize, usize)]) -> Option<()> {
        let n = self.n;
        let half = Q::new(1.into(), 2.into());
        let mut linear: HashMap<usize, Q> = HashMap::new();
        for (m, c) in &cost.0 {
            match m[..] {
                [] => self.number += c,
                [(j, _)] => *linear.entry(j).or_insert_with(Q::zero) += c,
                [(i, _), (j, _)] => {
                    let (a, b) = (of_column[i], of_column[j]);
                    // `a = (p, r)` or `(r, p)`, and `b` with `q` in the place of `p`
                    let (r, p, q) = match (a.0 == b.0, a.1 == b.1, a.0 == b.1, a.1 == b.0) {
                        (true, ..) => (a.0, a.1, b.1),
                        (_, true, ..) => (a.1, a.0, b.0),
                        (_, _, true, _) => (a.0, a.1, b.0),
                        (_, _, _, true) => (a.1, a.0, b.1),
                        _ => return None,
                    };
                    // x_i x_j = (x_i + x_j - [x_i != x_j]) / 2, and the two differ where `p`
                    // and `q` are on two sides of `r`, or on one if they are read the other way
                    let c = c * &half;
                    *linear.entry(i).or_insert_with(Q::zero) += &c;
                    *linear.entry(j).or_insert_with(Q::zero) += &c;
                    let same = (a.0 == r) == (b.0 == r);
                    let w = if same {
                        -c
                    } else {
                        self.number -= &c;
                        c
                    };
                    let w = near(&w);
                    self.weight[(r * n + p) * n + q] += w;
                    self.weight[(r * n + q) * n + p] += w;
                }
                _ => return None,
            }
        }
        linear.retain(|_, c| !c.is_zero());
        if !linear.is_empty() {
            self.side = vec![0.0; n * n];
            for (j, c) in &linear {
                let (a, b) = of_column[*j];
                self.side[a * n + b] = near(c);
            }
        }
        Some(())
    }

    /// The cost of an order but for the number.
    fn value(&self, order: &[usize]) -> f64 {
        let n = self.n;
        let mut sum = 0.0;
        for (i, &p) in order.iter().enumerate() {
            for (k, &q) in order.iter().enumerate().skip(i + 1) {
                if !self.side.is_empty() {
                    sum += self.side[p * n + q];
                }
                let between = &order[i + 1..k];
                sum += (between.iter().map(|r| self.weight[(r * n + p) * n + q])).sum::<f64>();
            }
        }
        sum
    }

    /// What it changes when the things at `k` and `k + 1` change places.
    fn swapped(&self, order: &[usize], k: usize) -> f64 {
        let n = self.n;
        let (a, b) = (order[k], order[k + 1]);
        let (of_a, of_b) = (&self.weight[a * n * n..], &self.weight[b * n * n..]);
        let mut sum = 0.0;
        for &p in &order[..k] {
            sum += of_b[p * n + a] - of_a[p * n + b];
        }
        for &q in &order[k + 2..] {
            sum += of_a[b * n + q] - of_b[a * n + q];
        }
        if !self.side.is_empty() {
            sum += self.side[b * n + a] - self.side[a * n + b];
        }
        sum
    }

    /// The columns of an order.
    fn point(&self, order: &[usize], n_vars: usize) -> Option<Vec<f64>> {
        let n = self.n;
        let mut place = vec![0; n];
        for (k, &a) in order.iter().enumerate() {
            place[a] = k;
        }
        let mut x = vec![0.0; n_vars];
        for a in 0..n {
            for b in a + 1..n {
                let (j, before) = self.pairs[a * n + b];
                x[j] = f64::from((place[a] < place[b]) == before);
            }
        }
        if let Some((j, scale, shift)) = &self.top {
            let value = exact(self.value(order))? + &self.number;
            x[*j] = near(&((value - shift) / scale));
        }
        Some(x)
    }
}

/// A source of numbers that is the same on every machine (xorshift).
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) % n as u64) as usize
    }
}

/// A local search over orders: one thing is taken out and put elsewhere, as long as that helps, and then
/// the order is kicked.
struct Walk<'a> {
    of: &'a Orders,
    dice: Dice,
    best: (f64, Vec<usize>),
    base: (f64, Vec<usize>),
    kicks: usize,
}

impl<'a> Walk<'a> {
    fn new(of: &'a Orders) -> Self {
        let start: Vec<usize> = (0..of.n).collect();
        let value = of.value(&start);
        Walk {
            of,
            dice: Dice(0x9E37_79B9_7F4A_7C15),
            best: (value, start.clone()),
            base: (value, start),
            kicks: 0,
        }
    }

    fn descend(&self, order: &mut Vec<usize>) -> f64 {
        let n = self.of.n;
        let mut value = self.of.value(order);
        let mut moved = order.clone();
        loop {
            let (mut gain, mut best) = (-1e-9 * (1.0 + value.abs()), None);
            for i in 0..n {
                moved.copy_from_slice(order);
                let mut sum = 0.0;
                for k in i..n - 1 {
                    sum += self.of.swapped(&moved, k);
                    moved.swap(k, k + 1);
                    if sum < gain {
                        (gain, best) = (sum, Some((i, k + 1)));
                    }
                }
                moved.copy_from_slice(order);
                sum = 0.0;
                for k in (0..i).rev() {
                    sum += self.of.swapped(&moved, k);
                    moved.swap(k, k + 1);
                    if sum < gain {
                        (gain, best) = (sum, Some((i, k)));
                    }
                }
            }
            let Some((i, k)) = best else {
                return self.of.value(order);
            };
            let a = order.remove(i);
            order.insert(k, a);
            value += gain;
        }
    }

    fn kicked(&mut self) -> Vec<usize> {
        let n = self.of.n;
        let mut order = self.base.1.clone();
        for _ in 0..=self.dice.below(4) {
            let (i, k) = (self.dice.below(n), self.dice.below(n));
            if self.dice.below(2) == 0 {
                order.swap(i, k);
                continue;
            }
            let many = (2 + self.dice.below(5)).min(n - i);
            let mut part: Vec<usize> = order.drain(i..i + many).collect();
            if self.dice.below(2) == 0 {
                part.reverse();
            }
            let at = k.min(order.len());
            order.splice(at..at, part);
        }
        order
    }

    /// Returns whether a better order was found.
    fn run(&mut self, descents: usize, deadline: Option<Instant>) -> bool {
        let before = self.best.0;
        for _ in 0..descents {
            if clock::over(deadline) || clock::raised() {
                break;
            }
            let mut order = if self.kicks > KICKS {
                let mut order: Vec<usize> = (0..self.of.n).collect();
                for i in (1..order.len()).rev() {
                    order.swap(i, self.dice.below(i + 1));
                }
                (self.kicks, self.base.0) = (0, f64::INFINITY);
                order
            } else {
                self.kicked()
            };
            let value = self.descend(&mut order);
            self.kicks += 1;
            let slight = 1e-9 * (1.0 + value.abs());
            if value <= self.base.0 + slight {
                self.base = (value, order.clone());
            }
            if value < self.best.0 - slight {
                self.best = (value, order);
                self.kicks = 0;
            }
        }
        self.best.0 < before
    }
}

/// The eigenvalues of a symmetric matrix, and its eigenvectors in the rows of `a`: to tridiagonal form by
/// reflections, then by rotations with a shift from the last two rows (Golub and Van Loan,
/// sections 8.3.1 and 8.3.3). Rows are contiguous in all inner loops.
fn eigen(a: &mut [f64], n: usize, d: &mut Vec<f64>) {
    let mut e = vec![0.0; n];
    d.clear();
    d.resize(n, 0.0);
    let mut mirrors: Vec<(f64, Vec<f64>)> = Vec::with_capacity(n);
    let mut p = vec![0.0; n];
    for k in 0..n.saturating_sub(2) {
        d[k] = a[k * n + k];
        let (x, below) = (a[k * n + k + 1], &a[k * n + k + 2..(k + 1) * n]);
        let rest: f64 = below.iter().map(|v| v * v).sum();
        if rest == 0.0 {
            e[k] = x;
            mirrors.push((0.0, Vec::new()));
            continue;
        }
        let long = (x * x + rest).sqrt();
        let to = if x > 0.0 { -long } else { long };
        let times = (to - x) / to;
        let mut h = vec![0.0; n];
        h[k + 1] = 1.0;
        for (h, v) in h[k + 2..].iter_mut().zip(below) {
            *h = v / (x - to);
        }
        e[k] = to;
        let h1 = &h[k + 1..];
        let mut along = 0.0;
        for i in k + 1..n {
            let row = &a[i * n + k + 1..(i + 1) * n];
            p[i] = times * row.iter().zip(h1).map(|(a, h)| a * h).sum::<f64>();
            along += p[i] * h[i];
        }
        for i in k + 1..n {
            p[i] -= 0.5 * times * along * h[i];
        }
        let p1 = &p[k + 1..];
        for i in k + 1..n {
            let (hi, pi) = (h[i], p[i]);
            let row = &mut a[i * n + k + 1..(i + 1) * n];
            for ((v, h), p) in row.iter_mut().zip(h1).zip(p1) {
                *v -= hi * p + pi * h;
            }
        }
        mirrors.push((times, h));
    }
    for k in n.saturating_sub(2)..n {
        d[k] = a[k * n + k];
        if k + 1 < n {
            e[k] = a[k * n + k + 1];
        }
    }
    a.fill(0.0);
    (0..n).for_each(|i| a[i * n + i] = 1.0);
    let mut high = n.saturating_sub(1);
    let mut steps = 0;
    while high > 0 && steps < 60 * n {
        let small = |k: usize| e[k].abs() <= U * (d[k].abs() + d[k + 1].abs());
        if small(high - 1) {
            e[high - 1] = 0.0;
            high -= 1;
            continue;
        }
        let mut low = high - 1;
        while low > 0 && !small(low - 1) {
            low -= 1;
        }
        steps += 1;
        // The eigenvalue of the last two rows that is nearer to the last entry.
        let half = 0.5 * (d[high - 1] - d[high]);
        let last = e[high - 1];
        let root = half.hypot(last);
        let shift = d[high] - last * last / (half + if half < 0.0 { -root } else { root });
        let (mut x, mut z) = (d[low] - shift, e[low]);
        for k in low..high {
            // The rotation that takes `z` away below `x`.
            let size = x.hypot(z);
            let (c, s) = if size == 0.0 {
                (1.0, 0.0)
            } else {
                (x / size, z / size)
            };
            if k > low {
                e[k - 1] = size;
            }
            let (p, q, r) = (d[k], e[k], d[k + 1]);
            let both = 2.0 * c * s * q;
            d[k] = c * c * p + both + s * s * r;
            d[k + 1] = s * s * p - both + c * c * r;
            e[k] = c * s * (r - p) + (c * c - s * s) * q;
            if k + 1 < high {
                (x, z) = (e[k], s * e[k + 1]);
                e[k + 1] *= c;
            }
            let (above, below) = a.split_at_mut((k + 1) * n);
            for (v, w) in above[k * n..].iter_mut().zip(&mut below[..n]) {
                (*v, *w) = (c * *v + s * *w, c * *w - s * *v);
            }
        }
    }
    for (k, (times, h)) in mirrors.iter().enumerate().rev() {
        if h.is_empty() {
            continue;
        }
        for row in a.chunks_exact_mut(n) {
            let row = &mut row[k + 1..];
            let sum: f64 = row.iter().zip(&h[k + 1..]).map(|(v, h)| v * h).sum();
            let sum = sum * times;
            for (v, h) in row.iter_mut().zip(&h[k + 1..]) {
                *v -= sum * h;
            }
        }
    }
}

/// `s1 X_pq + s2 X_po + s3 X_qo <= 1` in one matrix, with signs whose product is -1.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Triangle {
    at: [u16; 3],
    sign: [i8; 3],
}

const SIGNS: [[i8; 3]; 4] = [[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]];

/// What one matrix has: its triangles, and the prices of its diagonal and of these.
#[derive(Clone, Default)]
struct Own {
    triangles: Vec<Triangle>,
    /// The diagonal, then the triangles.
    price: Vec<f64>,
}

/// The state of the climb. All prices are in one vector: the equations, then matrix by matrix.
struct Climb<'a> {
    of: &'a Orders,
    /// Costs are measured in this power of two.
    unit: f64,
    /// The equation of each three things at `(r n + p) n + q`, and with sides that of each two.
    which: Vec<u32>,
    equations: usize,
    /// The sides of the equations.
    right: Vec<f64>,
    own: Vec<Own>,
    shared: Vec<f64>,
    x: Vec<Vec<f64>>,
    last: Vec<Vec<f64>>,
    threads: usize,
    deadline: Option<Instant>,
    evaluations: usize,
}

/// A sum of doubles with what each addition loses kept (Knuth's two-sum).
#[derive(Clone, Copy, Default)]
struct Careful {
    sum: f64,
    lost: f64,
    size: f64,
    many: f64,
}

impl Careful {
    fn add(&mut self, v: f64) {
        let s = self.sum + v;
        let b = s - self.sum;
        self.lost += (self.sum - (s - b)) + (v - b);
        self.sum = s;
        self.size += v.abs();
        self.many += 1.0;
    }

    /// Not above the exact sum.
    fn below(&self) -> f64 {
        // The numbers themselves are off by a few roundings.
        let off = (8.0 * U + 4.0 * self.many * self.many * U * U) * self.size;
        (self.sum + self.lost - off - 4.0 * U * self.sum.abs()).next_down()
    }
}

impl<'a> Climb<'a> {
    fn new(of: &'a Orders, threads: usize, deadline: Option<Instant>) -> Self {
        let n = of.n;
        let all = of.weight.iter().chain(&of.side).map(|w| w.abs());
        let mean = all.sum::<f64>() / (4 * n * n) as f64;
        let unit = if mean > 0.0 {
            mean.log2().round().exp2()
        } else {
            1.0
        };
        let mut which = vec![u32::MAX; n * n * n];
        let mut right = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                for c in b + 1..n {
                    for (r, p, q) in [(a, b, c), (b, a, c), (c, a, b)] {
                        which[(r * n + p) * n + q] = right.len() as u32;
                        which[(r * n + q) * n + p] = right.len() as u32;
                    }
                    right.push(1.0);
                }
            }
        }
        if !of.side.is_empty() {
            // What `a` sees of `b` is the opposite of what `b` sees of `a`.
            for a in 0..n {
                for b in a + 1..n {
                    for (r, p) in [(a, b), (b, a)] {
                        which[(r * n + r) * n + p] = right.len() as u32;
                        which[(r * n + p) * n + r] = right.len() as u32;
                    }
                    right.push(0.0);
                }
            }
        }
        let own = Own {
            triangles: Vec::new(),
            price: vec![0.0; n],
        };
        Climb {
            of,
            unit,
            which,
            equations: right.len(),
            shared: vec![0.0; right.len()],
            right,
            own: vec![own; n],
            x: vec![vec![0.0; n * n]; n],
            last: vec![vec![0.0; n * n]; n],
            threads,
            deadline,
            evaluations: 0,
        }
    }

    /// The things of matrix `r`: all others, and with sides also `r`, whose entry of `s` is 1.
    fn things(&self, r: usize) -> Vec<usize> {
        let all = !self.of.side.is_empty();
        (0..self.of.n).filter(|&p| all || p != r).collect()
    }

    /// What the cost has at `(p, q)` of matrix `r`, half of it at each of the two places.
    fn given(&self, r: usize, p: usize, q: usize) -> f64 {
        let n = self.of.n;
        if p == r || q == r {
            // `a` before `r`: (1 + s_a) / 2; `r` before `b`: (1 - s_b) / 2. Each pair is seen twice.
            let o = p + q - r;
            return 0.125 * (self.of.side[o * n + r] - self.of.side[r * n + o]) / self.unit;
        }
        -0.25 * self.of.weight[(r * n + p) * n + q] / self.unit
    }

    /// The part of the bound that no price changes.
    fn number(&self, to: &mut Careful) {
        for w in &self.of.weight {
            to.add(0.25 * w / self.unit);
        }
        for w in &self.of.side {
            to.add(0.5 * w / self.unit);
        }
    }

    /// The matrix before `X_r`, over `things`, with the sum of the sizes of its parts if asked.
    fn matrix(
        &self,
        r: usize,
        things: &[usize],
        (shared, price): (&[f64], &[f64]),
        mut sizes: Option<&mut Vec<f64>>,
    ) -> Vec<f64> {
        let (n, k) = (self.of.n, things.len());
        let mut m = vec![0.0; k * k];
        for (i, &p) in things.iter().enumerate() {
            for (j, &q) in things.iter().enumerate() {
                m[i * k + j] = if i == j {
                    -price[p]
                } else {
                    let y = shared[self.which[(r * n + p) * n + q] as usize];
                    self.given(r, p, q) - 0.5 * y
                };
            }
        }
        if let Some(sizes) = sizes.as_deref_mut() {
            sizes.clear();
            for (i, &p) in things.iter().enumerate() {
                sizes.extend(things.iter().enumerate().map(|(j, &q)| {
                    if i == j {
                        return price[p].abs();
                    }
                    let y = shared[self.which[(r * n + p) * n + q] as usize];
                    self.given(r, p, q).abs() + 0.5 * y.abs()
                }));
            }
        }
        for (t, price) in self.own[r].triangles.iter().zip(&price[n..]) {
            if *price == 0.0 {
                continue;
            }
            let [p, q, o] = t.at.map(usize::from);
            for ((i, j), s) in [(p, q), (p, o), (q, o)].into_iter().zip(t.sign) {
                let v = 0.5 * price * f64::from(s);
                m[i * k + j] += v;
                m[j * k + i] += v;
                if let Some(sizes) = sizes.as_deref_mut() {
                    sizes[i * k + j] += v.abs();
                    sizes[j * k + i] += v.abs();
                }
            }
        }
        m
    }

    /// Do `job` for each matrix, and give back what it returns, in their order.
    fn each<T: Send>(&self, job: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
        let n = self.of.n;
        let threads = self.threads.min(n);
        if threads < 2 {
            return (0..n).map(job).collect();
        }
        std::thread::scope(|scope| {
            let started: Vec<_> = (0..threads)
                .map(|t| {
                    let watched = clock::watched();
                    scope.spawn(move || {
                        let _watch = watched.watch();
                        ((t..n).step_by(threads))
                            .map(|r| (r, job(r)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            let mut out: Vec<(usize, T)> = (started.into_iter())
                .flat_map(|t| t.join().expect("no thread panics"))
                .collect();
            out.sort_by_key(|t| t.0);
            out.into_iter().map(|t| t.1).collect()
        })
    }

    /// Where the prices of each matrix start.
    fn starts(&self) -> Vec<usize> {
        let mut at = self.equations;
        (self.own.iter())
            .map(|o| {
                at += o.price.len();
                at - o.price.len()
            })
            .collect()
    }

    /// The smooth dual at `z`, its slope, and the matrices that belong to it.
    fn dual(&mut self, z: &[f64], slope: &mut [f64]) -> f64 {
        self.evaluations += 1;
        let (n, starts) = (self.of.n, self.starts());
        let this = &*self;
        let job = |r: usize| {
            let things = this.things(r);
            let k = things.len();
            let price = &z[starts[r]..starts[r] + this.own[r].price.len()];
            let mut m = this.matrix(r, &things, (&z[..this.equations], price), None);
            for (v, x) in m.iter_mut().zip(&this.last[r]) {
                *v -= NEAR * x;
            }
            let mut d = Vec::new();
            eigen(&mut m, k, &mut d);
            // What is negative of it, over the weight, is the new matrix.
            let (mut x, mut square) = (vec![0.0; k * k], 0.0);
            for (v, row) in d.iter().zip(m.chunks_exact(k)) {
                if *v >= 0.0 {
                    continue;
                }
                square += v * v;
                for (i, a) in row.iter().enumerate() {
                    let a = -v / NEAR * a;
                    for (x, b) in x[i * k..(i + 1) * k].iter_mut().zip(row) {
                        *x += a * b;
                    }
                }
            }
            let mut own = vec![0.0; price.len()];
            let mut sum = -square / (2.0 * NEAR);
            for (i, &p) in things.iter().enumerate() {
                own[p] = 1.0 - x[i * k + i];
                sum += price[p];
            }
            for ((t, own), price) in
                (this.own[r].triangles.iter().zip(&mut own[n..])).zip(&price[n..])
            {
                *own = t.of(&x, k) - 1.0;
                sum -= price;
            }
            (x, sum, own)
        };
        let found = self.each(&job);
        let mut sum: f64 = z[..self.equations]
            .iter()
            .zip(&self.right)
            .map(|(y, b)| y * b)
            .sum();
        slope[..self.equations].copy_from_slice(&self.right);
        for (r, (x, part, own)) in found.into_iter().enumerate() {
            sum += part;
            slope[starts[r]..starts[r] + own.len()].copy_from_slice(&own);
            let things = self.things(r);
            for (i, &p) in things.iter().enumerate() {
                for (j, &q) in things.iter().enumerate().skip(i + 1) {
                    slope[self.which[(r * n + p) * n + q] as usize] -= x[i * things.len() + j];
                }
            }
            self.x[r] = x;
        }
        sum
    }

    /// The prices in one vector, and whether each has to stay at 0 or above.
    fn all(&self) -> (Vec<f64>, Vec<bool>) {
        let (mut z, mut held) = (self.shared.clone(), vec![false; self.equations]);
        for o in &self.own {
            z.extend(&o.price);
            held.extend((0..o.price.len()).map(|k| k >= self.of.n));
        }
        (z, held)
    }

    /// Climb the smooth dual for `steps` steps, and keep the prices and matrices.
    fn climb(&mut self, steps: usize) {
        let (mut z, held) = self.all();
        let n = z.len();
        let (mut slope, mut next, mut ahead) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut way = vec![0.0; n];
        let mut value = self.dual(&z, &mut slope);
        let mut kept: std::collections::VecDeque<(Vec<f64>, Vec<f64>, f64)> = Default::default();
        for _ in 0..steps {
            if clock::over(self.deadline) || clock::raised() {
                break;
            }
            let stays = |k: usize| held[k] && z[k] <= 0.0 && slope[k] <= 0.0;
            let mut most = 0.0f64;
            for k in 0..n {
                way[k] = if stays(k) { 0.0 } else { slope[k] };
                most = most.max(way[k].abs());
            }
            if most < 1e-7 {
                break;
            }
            let first: Vec<f64> = way.clone();
            let mut parts = Vec::with_capacity(kept.len());
            for (s, y, by) in kept.iter().rev() {
                let a = by * dot(s, &way);
                add(&mut way, -a, y);
                parts.push(a);
            }
            let by = kept
                .back()
                .map_or(0.7 * NEAR, |(s, y, _)| dot(s, y) / dot(y, y));
            way.iter_mut().for_each(|v| *v *= by);
            for ((s, y, by), a) in kept.iter().zip(parts.iter().rev()) {
                let b = by * dot(y, &way);
                add(&mut way, a - b, s);
            }
            for (k, v) in way.iter_mut().enumerate() {
                if stays(k) {
                    *v = 0.0;
                }
            }
            if dot(&slope, &way) <= 0.0 {
                kept.clear();
                way = first.iter().map(|v| 0.7 * NEAR * v).collect();
            }
            let (mut step, mut found) = (1.0, None);
            for _ in 0..25 {
                let mut gain = 0.0;
                for k in 0..n {
                    let to = z[k] + step * way[k];
                    next[k] = if held[k] { to.max(0.0) } else { to };
                    gain += slope[k] * (next[k] - z[k]);
                }
                let to = self.dual(&next, &mut ahead);
                if to >= value + 1e-4 * gain - 1e-13 * value.abs() {
                    found = Some(to);
                    break;
                }
                step *= 0.5;
            }
            let Some(to) = found else { break };
            let s: Vec<f64> = next.iter().zip(&z).map(|(a, b)| a - b).collect();
            let y: Vec<f64> = slope.iter().zip(&ahead).map(|(a, b)| a - b).collect();
            let along = dot(&s, &y);
            if along > 1e-12 * (dot(&s, &s) * dot(&y, &y)).sqrt() {
                if kept.len() == MEMORY {
                    kept.pop_front();
                }
                kept.push_back((s, y, 1.0 / along));
            }
            std::mem::swap(&mut z, &mut next);
            std::mem::swap(&mut slope, &mut ahead);
            value = to;
        }
        self.dual(&z, &mut slope);
        self.shared.copy_from_slice(&z[..self.equations]);
        let mut rest = &z[self.equations..];
        for o in &mut self.own {
            let (of, more) = rest.split_at(o.price.len());
            o.price.copy_from_slice(of);
            rest = more;
        }
        self.last.clone_from(&self.x);
    }

    /// A proved bound from the prices, without the number of the model.
    fn bound(&self) -> Option<f64> {
        let mut sum = Careful::default();
        self.number(&mut sum);
        for (y, b) in self.shared.iter().zip(&self.right) {
            sum.add(y * b); // times 0 or 1
        }
        for (r, o) in self.own.iter().enumerate() {
            for p in self.things(r) {
                sum.add(o.price[p]);
            }
            o.price[self.of.n..].iter().for_each(|t| sum.add(-t));
        }
        let job = |r: usize| -> Option<f64> {
            let things = self.things(r);
            let k = things.len();
            let mut sizes = Vec::new();
            let m = self.matrix(
                r,
                &things,
                (&self.shared, &self.own[r].price),
                Some(&mut sizes),
            );
            let size =
                m.iter().map(|v| v * v).sum::<f64>().sqrt() * (1.0 + 4.0 * (k * k) as f64 * U);
            // Each entry is a sum, of a given one (off by 8 roundings) and the parts of triangles; what that
            // loses is no more than its row sums, as a matrix.
            let most = (sizes.chunks_exact(k))
                .map(|row| row.iter().sum::<f64>())
                .fold(0.0, f64::max);
            let lost = (self.own[r].triangles.len() + k + 12) as f64 * 2.0 * U * most;
            let short = shortfall(&m, k, size)? + lost;
            Some((short * k as f64 * (1.0 + 8.0 * U)).next_up())
        };
        for d in self.each(&job) {
            sum.add(-d?);
        }
        let bound = sum.below() * self.unit;
        bound.is_finite().then_some(bound)
    }

    /// Add triangles that the matrices break, and drop those that have no price and hold. Returns
    /// how many are new.
    fn triangles(&mut self) -> usize {
        let n = self.of.n;
        let this = &*self;
        let job = |r: usize| {
            let (x, o) = (&this.x[r], &this.own[r]);
            let k = this.things(r).len();
            let mut out = Own {
                triangles: Vec::new(),
                price: o.price[..n].to_vec(),
            };
            for (t, &price) in o.triangles.iter().zip(&o.price[n..]) {
                if price > 1e-10 || t.of(x, k) > 1.0 - 4.0 * BROKEN {
                    out.triangles.push(*t);
                    out.price.push(price);
                }
            }
            let have: HashSet<Triangle> = out.triangles.iter().copied().collect();
            let mut new: Vec<(f64, Triangle)> = Vec::new();
            for p in 0..k {
                for q in p + 1..k {
                    let pq = x[p * k + q];
                    for o in q + 1..k {
                        let (po, qo) = (x[p * k + o], x[q * k + o]);
                        for sign in SIGNS {
                            let [a, b, c] = sign.map(f64::from);
                            let by = a * pq + b * po + c * qo;
                            if by > 1.0 + BROKEN {
                                let at = [p as u16, q as u16, o as u16];
                                new.push((by, Triangle { at, sign }));
                            }
                        }
                    }
                }
            }
            new.sort_by(|a, b| b.0.total_cmp(&a.0));
            let new = new.into_iter().map(|t| t.1).filter(|t| !have.contains(t));
            let before = out.triangles.len();
            out.triangles.extend(new.take(TRIANGLES * n));
            let more = out.triangles.len() - before;
            out.price.resize(n + out.triangles.len(), 0.0);
            (out, more)
        };
        let found = self.each(&job);
        let more = found.iter().map(|t| t.1).sum();
        self.own = found.into_iter().map(|t| t.0).collect();
        more
    }
}

impl Triangle {
    fn of(&self, x: &[f64], k: usize) -> f64 {
        let [p, q, o] = self.at.map(usize::from);
        let [a, b, c] = self.sign.map(f64::from);
        a * x[p * k + q] + b * x[p * k + o] + c * x[q * k + o]
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    // In lanes, which the compiler makes wide; the sum is the same on every machine.
    let (mut lanes, (a8, a1), (b8, b1)) = ([0.0; 8], a.as_chunks::<8>(), b.as_chunks::<8>());
    for (a, b) in a8.iter().zip(b8) {
        for k in 0..8 {
            lanes[k] += a[k] * b[k];
        }
    }
    lanes.iter().sum::<f64>() + a1.iter().zip(b1).map(|(a, b)| a * b).sum::<f64>()
}

fn add(to: &mut [f64], by: f64, v: &[f64]) {
    to.iter_mut().zip(v).for_each(|(a, b)| *a += by * b);
}

pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.orders || hooked {
        return None;
    }
    let started = Instant::now();
    let reading = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let until = reading.and_then(|t| started.checked_add(t));
    let of = {
        let _until = crate::poly::until(until);
        Orders::of(model, until)?
    };
    let limit = opts.time_limit.map(clock::budget);
    let deadline = limit.and_then(|t| started.checked_add(t));
    let threads = if threads_available() {
        opts.tree_threads()
    } else {
        1
    };
    let mut check = PointCheck::new(model).ok()?;
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    if let Some(log) = &opts.log {
        log.line(&format!(
            "the order of {} things: a matrix of the others for each, tied by {} equations",
            of.n,
            of.n * (of.n - 1) * (of.n - 2) / 6
        ));
    }
    let mut walk = Walk::new(&of);
    walk.run(DESCENTS, deadline);
    let mut offer = |order: &[usize], out: &mut Solution| {
        let Some(p) = of
            .point(order, model.n_vars)
            .and_then(|x| check.check(&x).ok())
        else {
            return;
        };
        if out.objective.is_none_or(|v| sign * p.objective < sign * v) {
            (out.x, out.objective) = (Some(p.x), Some(p.objective));
            out.solutions += 1;
        }
    };
    offer(&walk.best.1, &mut out);
    let mut climb = Climb::new(&of, threads, deadline);
    let number = near(&of.number);
    let mut pace: Vec<f64> = Vec::new();
    for round in 0.. {
        climb.climb(if round == 0 { FIRST } else { STEPS });
        if walk.run(MORE, deadline) {
            offer(&walk.best.1, &mut out);
        }
        let over = clock::over(deadline) || clock::raised();
        if round % PROVED == 0 || over {
            if let Some(b) = climb.bound() {
                let b = b + number;
                let b = b - 4.0 * U * (b.abs() + number.abs());
                if out.bound.is_none_or(|old| b > sign * old) {
                    out.bound = Some(sign * b);
                }
            }
            if let (Some(v), Some(b)) = (out.objective, out.bound) {
                if gap_closed(v, b, opts) {
                    out.status = SolveStatus::Optimal;
                    break;
                }
                // Would the last rounds have to be repeated too often?
                pace.push(sign * b);
                if let [.., a, _, _, _, b] = pace[..] {
                    if sign * v - b > PATIENCE / 4.0 * (b - a) {
                        break;
                    }
                }
            }
        }
        if over {
            break;
        }
        climb.triangles();
        out.nodes = round + 1;
    }
    if let Some(log) = &opts.log {
        log.line(&format!(
            "bound after {} rounds and {} sets of matrices: {:.9e}",
            out.nodes,
            climb.evaluations,
            out.bound.unwrap_or(f64::NAN)
        ));
    }
    Some(out)
}

#[cfg(test)]
#[path = "orders_tests.rs"]
mod tests;
