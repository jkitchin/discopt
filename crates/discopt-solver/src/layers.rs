//! Sums of functions of one variable, in layers, such as a trained Kolmogorov-Arnold network: a tree
//! over the few inputs, in which every function of one variable is minimised exactly.
//!
//! Such a model has units `u_k`. The first are its inputs, and each further one is a sum of functions of
//! one unit before it, as are the objective and the rows:
//!
//! ```text
//! u_k = c_k + sum_j f_kj(u_j),      min  c_0 + sum_j f_0j(u_j)
//! ```
//!
//! With a price `m_k` on each of these equations the whole falls apart, as in any separable problem:
//!
//! ```text
//! c_0 + sum_k m_k c_k + sum_j min over the range of u_j of { f_0j(u_j) + sum_k m_k f_kj(u_j) - m_j u_j }
//! ```
//!
//! is a bound for any prices, and each of its minima is over one number, however bent the functions
//! are. The best `m_k`, from the last unit to the first, is the slope of the convex envelope of what
//! stands in its own braces, at the value that `u_k` has in the solution. So all that the bound misses is how
//! far that function is above its envelope on the range of `u_k`, and the range falls with the box. A
//! relaxation with a column for each term does not see that the terms of `u_k` and its functions
//! belong together, and its tree splits what only follows from the inputs.
//!
//! *Functions in pieces.* A spline is written with 0/1 variables of which exactly one is 1, one for
//! each piece, and rows that hold its variable in that piece. Where the other columns follow from that
//! choice and the variable, by equations that are solved one after another, each is a polynomial on
//! each piece. They are read in rational numbers ([`Block`]), and the 0/1 variables and those columns are
//! gone. An equation that has to hold besides, such as that the basis functions add up to 1, cuts a piece
//! down to where it does.
//!
//! *What is computed.* Every function is kept as cubics ([`Curve`]): a polynomial piece as it is, and any other term
//! of one variable as Taylor polynomials on small cells with a bound for the rest. Between two samples of a
//! function its least value is not further down than the second derivative and the jumps at the
//! joints allow.

use crate::linear::gap_closed;
use crate::poly::{exact, Poly};
use crate::taylor::{Writer, MOST};
use crate::whole_rows::{columns, line, terms};
use crate::{Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::SolveMethod;
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{ConstraintSense, ExprId, ModelRepr, ObjectiveSense, VarType};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet};

type Q = BigRational;

/// Most columns and rows of a model that is read.
const COLUMNS: usize = 50_000;
/// Most units and functions.
const UNITS: usize = 200;
const CURVES: usize = 4_000;
/// A function is looked at in this many steps of its range.
const Z: usize = 32;
/// Most cells for a term that is no polynomial, and the rest that is small enough.
const CELLS: usize = 4_096;
const REST: f64 = 1e-13;
/// An equation holds where it is off by no more than this.
const OFF: f64 = 1e-6;
/// Rounds of prices for a box.
const ROUNDS: usize = 4;
/// Part of the time for this, unless the tree is on its way to end in the rest.
const SHARE: u32 = 2;
/// From `EARLY` boxes on, a tree that would need more than `BOXES` at the rate so far is given up.
const EARLY: usize = 1 << 16;
const BOXES: f64 = 3e7;
/// Points that are looked at for each input, and searches from the best of them and from the tree.
const SAMPLES: usize = 200;
const STARTS: usize = 8;
const MORE: usize = 200;

/// A function as cubics between knots.
struct Curve {
    knots: Vec<f64>,
    /// On each piece, about its middle.
    cubic: Vec<[f64; 4]>,
    /// The most that the second derivative has in size on each.
    bend: Vec<f64>,
    /// How far value and slope jump at the start of each piece.
    jump: Vec<[f64; 2]>,
    /// The function is at most this far from the cubics.
    rest: f64,
    /// The piece at each of some even places.
    at: Vec<u32>,
}

impl Curve {
    /// From cubics in order, each about the middle of its piece.
    fn of(knots: Vec<f64>, cubic: Vec<[f64; 4]>, rest: f64) -> Curve {
        let n = cubic.len();
        let half = |p: usize| 0.5 * (knots[p + 1] - knots[p]);
        let value = |p: usize, t: f64| {
            let c = &cubic[p];
            c[0] + t * (c[1] + t * (c[2] + t * c[3]))
        };
        let slope = |p: usize, t: f64| {
            let c = &cubic[p];
            c[1] + t * (2.0 * c[2] + 3.0 * t * c[3])
        };
        let bend = (0..n)
            .map(|p| (2.0 * cubic[p][2]).abs() + 6.0 * cubic[p][3].abs() * half(p))
            .collect();
        let mut jump = vec![[0.0; 2]];
        for p in 1..n {
            let (a, b) = (half(p - 1), -half(p));
            jump.push([
                (value(p, b) - value(p - 1, a)).abs(),
                (slope(p, b) - slope(p - 1, a)).abs(),
            ]);
        }
        let (low, high) = (knots[0], knots[n]);
        let mut at = Vec::with_capacity(2 * n + 1);
        let mut p = 0;
        for k in 0..=2 * n {
            let x = low + (high - low) * k as f64 / (2 * n) as f64;
            while p + 1 < n && knots[p + 1] <= x {
                p += 1;
            }
            at.push(p as u32);
        }
        Curve {
            knots,
            cubic,
            bend,
            jump,
            rest,
            at,
        }
    }

    fn piece(&self, x: f64) -> usize {
        let n = self.cubic.len();
        let (low, high) = (self.knots[0], self.knots[n]);
        let k = ((x - low) / (high - low) * (2 * n) as f64).clamp(0.0, (2 * n) as f64);
        let mut p = self.at[k as usize] as usize;
        while p + 1 < n && self.knots[p + 1] < x {
            p += 1;
        }
        while p > 0 && self.knots[p] > x {
            p -= 1;
        }
        p
    }

    fn on(&self, p: usize, x: f64) -> f64 {
        let t = x - 0.5 * (self.knots[p] + self.knots[p + 1]);
        let c = &self.cubic[p];
        c[0] + t * (c[1] + t * (c[2] + t * c[3]))
    }

    fn value(&self, x: f64) -> f64 {
        self.on(self.piece(x), x)
    }

    /// Its values at even places from `low` to `high`, and how far the function may be below
    /// the lower of two that are next to each other, or above the higher one, between them.
    fn sample(&self, low: f64, high: f64, to: &mut [f64; Z + 1]) -> f64 {
        let step = (high - low) / Z as f64;
        let mut p = self.piece(low);
        let (mut bend, mut worst) = (self.bend[p], 0.0f64);
        for (k, v) in to.iter_mut().enumerate() {
            let x = if k == Z { high } else { low + step * k as f64 };
            let mut jumps = 0.0;
            while p + 1 < self.cubic.len() && self.knots[p + 1] < x {
                p += 1;
                bend = bend.max(self.bend[p]);
                jumps += self.jump[p][0] + self.jump[p][1] * step;
            }
            worst = worst.max(jumps);
            *v = self.on(p, x);
        }
        (bend * step * step / 8.0 + worst + self.rest) * (1.0 + 1e-12)
    }
}

/// The cubic `c` about a place that is `s` further on.
fn moved(c: &[f64; 4], s: f64) -> [f64; 4] {
    [
        c[0] + s * (c[1] + s * (c[2] + s * c[3])),
        c[1] + s * (2.0 * c[2] + 3.0 * s * c[3]),
        c[2] + 3.0 * s * c[3],
        c[3],
    ]
}

/// The most that the terms of `c` add up to, up to `h` from its place.
fn sized(c: &[f64; 4], h: f64) -> f64 {
    c[0].abs() + h * (c[1].abs() + h * (c[2].abs() + h * c[3].abs()))
}

/// A function of a unit that a sum has.
struct Edge {
    from: usize,
    curve: usize,
}

/// `number + sum of functions`
struct Sum {
    number: f64,
    of: Vec<usize>,
}

/// The network. Unit `k` from `inputs` on is `sums[k - inputs]`.
struct Net {
    inputs: usize,
    low: Vec<f64>,
    high: Vec<f64>,
    curves: Vec<Curve>,
    edges: Vec<Edge>,
    sums: Vec<Sum>,
    /// To be made the least.
    goal: Sum,
    /// Each at most its number.
    rows: Vec<(Sum, f64)>,
}

impl Net {
    fn add(&self, sum: &Sum, units: &[f64]) -> f64 {
        let each = sum.of.iter().map(|&e| {
            let e = &self.edges[e];
            self.curves[e.curve].value(units[e.from])
        });
        sum.number + each.sum::<f64>()
    }

    /// All units for these inputs, and the objective; `None` if a row or an end is off.
    fn values(&self, y: &[f64]) -> Option<(Vec<f64>, f64)> {
        let mut u = y.to_vec();
        for s in &self.sums {
            let (k, v) = (u.len(), self.add(s, &u));
            let room = 1e-9 * v.abs().max(1.0);
            if !(v >= self.low[k] - room && v <= self.high[k] + room) {
                return None;
            }
            u.push(v.clamp(self.low[k], self.high[k]));
        }
        for (s, side) in &self.rows {
            if self.add(s, &u) > side + 1e-9 * side.abs().max(1.0) {
                return None;
            }
        }
        let v = self.add(&self.goal, &u);
        Some((u, v))
    }

    /// Steps along one input after another from `y`, each half as long as the ones before.
    fn improve(&self, y: &mut [f64], value: &mut f64) {
        let n = self.inputs;
        for k in 3..50 {
            let mut more = 3;
            while std::mem::take(&mut more) > 0 {
                let mut won = false;
                for i in 0..n {
                    let step = (self.high[i] - self.low[i]) * 0.5f64.powi(k);
                    for s in [step, -step] {
                        let was = y[i];
                        y[i] = (was + s).clamp(self.low[i], self.high[i]);
                        match self.values(y) {
                            Some((_, v)) if v < *value => (*value, won) = (v, true),
                            _ => y[i] = was,
                        }
                    }
                }
                if won && k < 30 {
                    more = 1;
                }
            }
        }
    }
}

/// A column as `by x + plus` of another one.
#[derive(Clone)]
struct Alike {
    of: usize,
    by: Q,
    plus: Q,
}

/// Columns of which each is a linear function of one of them.
struct Classes(Vec<Alike>);

impl Classes {
    fn new(n: usize) -> Classes {
        let own = |of| Alike {
            of,
            by: Q::one(),
            plus: Q::zero(),
        };
        Classes((0..n).map(own).collect())
    }

    fn root(&self, j: usize) -> Alike {
        let mut out = self.0[j].clone();
        while self.0[out.of].of != out.of {
            let next = &self.0[out.of];
            out = Alike {
                of: next.of,
                plus: &out.by * &next.plus + &out.plus,
                by: &out.by * &next.by,
            };
        }
        out
    }

    /// `a x + b y = c`; `false` if it is about one class.
    fn join(&mut self, (x, a): (usize, &Q), (y, b): (usize, &Q), c: &Q) -> bool {
        let (p, q) = (self.root(x), self.root(y));
        if p.of == q.of {
            return false;
        }
        let w = a * &p.by;
        self.0[p.of] = Alike {
            of: q.of,
            by: -(b * &q.by) / &w,
            plus: (c - a * &p.plus - b * &q.plus) / &w,
        };
        true
    }

    fn settle(&mut self) {
        let all: Vec<Alike> = (0..self.0.len()).map(|j| self.root(j)).collect();
        self.0 = all;
    }
}

/// A row: whether it is an equation, and what is 0 or at most 0.
#[derive(Clone)]
struct Row {
    equal: bool,
    body: Poly,
}

/// A function in pieces: 0/1 variables of which one is 1, and the columns that follow from it.
struct Block {
    /// The column that the pieces are of.
    of: usize,
    /// The ends of each piece, and what each column is there, in `of` and the terms of it.
    pieces: Vec<Piece>,
}

struct Piece {
    low: Q,
    high: Q,
    is: BTreeMap<usize, Poly>,
}

/// A node that reads one column and is no polynomial.
struct Atom {
    id: ExprId,
    column: usize,
}

/// A model as it is read.
struct Reader<'m> {
    model: &'m ModelRepr,
    classes: Classes,
    atoms: Vec<Atom>,
    rows: Vec<Row>,
    used: Vec<bool>,
    goal: Poly,
    low: Vec<Option<Q>>,
    high: Vec<Option<Q>>,
    blocks: Vec<Block>,
    /// The 0/1 variables of each choice, and the choice of each.
    groups: Vec<Vec<usize>>,
    group: BTreeMap<usize, usize>,
    /// Columns that are functions of one other.
    known: BTreeMap<usize, Poly>,
}

fn parts(p: &Poly) -> BTreeSet<usize> {
    p.0.keys().flatten().map(|t| t.0).collect()
}

/// `p` with what `of` says of its columns.
fn put(p: &Poly, of: &dyn Fn(usize) -> Option<Poly>, work: &mut usize) -> Option<Poly> {
    let mut out = Poly::default();
    for (m, a) in &p.0 {
        let mut term = Poly::constant(a.clone());
        for &(j, k) in m {
            let f = of(j).unwrap_or_else(|| Poly::line(j, Q::one(), Q::zero()));
            if f.0.is_empty() {
                term = Poly::default();
                break;
            }
            for _ in 0..k {
                term = term.times(&f, work)?;
            }
        }
        out = out.plus(term, &Q::one());
    }
    Some(out)
}

/// `a x + b`, if it is that.
fn linear_in(p: &Poly, x: usize) -> Option<(Q, Q)> {
    let (mut a, mut b) = (Q::zero(), Q::zero());
    for (m, c) in &p.0 {
        match m[..] {
            [] => b = c.clone(),
            [(j, 1)] if j == x => a = c.clone(),
            _ => return None,
        }
    }
    Some((a, b))
}

fn tighten(low: &mut Option<Q>, high: &mut Option<Q>, from: Option<Q>, to: Option<Q>) {
    if let Some(v) = from {
        if low.as_ref().is_none_or(|l| v > *l) {
            *low = Some(v);
        }
    }
    if let Some(v) = to {
        if high.as_ref().is_none_or(|h| v < *h) {
            *high = Some(v);
        }
    }
}

impl<'m> Reader<'m> {
    fn of(model: &'m ModelRepr) -> Option<Reader<'m>> {
        let n = model.n_vars;
        if n.max(model.constraints.len()) > COLUMNS || model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let whole = |j: usize| model.variables[j].var_type != VarType::Continuous;
        // The choices first: almost every model has none, or another whole variable.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut group: BTreeMap<usize, usize> = BTreeMap::new();
        let bodies: Vec<(Vec<(ExprId, f64)>, f64)> = (model.constraints.iter())
            .map(|c| {
                let (t, number) = terms(model, c.body);
                (t, c.rhs - number)
            })
            .collect();
        let mut is_choice = vec![false; bodies.len()];
        for (r, (of, side)) in bodies.iter().enumerate() {
            if model.constraints[r].sense != ConstraintSense::Eq || of.len() < 2 {
                continue;
            }
            let all: Option<Vec<(usize, f64)>> = of.iter().map(|&t| line(model, t)).collect();
            let Some(all) = all else { continue };
            let choice = |&(j, a): &(usize, f64)| {
                let v = &model.variables[j];
                whole(j) && a == *side && (v.lb[0], v.ub[0]) == (0.0, 1.0)
            };
            if *side != 0.0 && all.iter().all(choice) {
                for &(j, _) in &all {
                    if group.insert(j, groups.len()).is_some() {
                        return None;
                    }
                }
                groups.push(all.into_iter().map(|t| t.0).collect());
                is_choice[r] = true;
            }
        }
        if groups.is_empty() || (0..n).any(|j| whole(j) && !group.contains_key(&j)) {
            return None;
        }
        let mut classes = Classes::new(n);
        let mut joined = vec![false; bodies.len()];
        for (r, (of, side)) in bodies.iter().enumerate() {
            let [s, t] = of[..] else { continue };
            if model.constraints[r].sense != ConstraintSense::Eq {
                continue;
            }
            if let (Some((x, a)), Some((y, b))) = (line(model, s), line(model, t)) {
                if x != y && !whole(x) && !whole(y) && a != 0.0 && b != 0.0 {
                    let (a, b, c) = (exact(a)?, exact(b)?, exact(*side)?);
                    joined[r] = classes.join((x, &a), (y, &b), &c);
                }
            }
        }
        classes.settle();
        let mut out = Reader {
            model,
            atoms: Vec::new(),
            rows: Vec::new(),
            used: Vec::new(),
            goal: Poly::default(),
            low: vec![None; n],
            high: vec![None; n],
            blocks: Vec::new(),
            groups,
            group,
            known: BTreeMap::new(),
            classes,
        };
        for j in 0..n {
            let (v, c) = (&model.variables[j], out.classes.0[j].clone());
            let end = |v: f64| {
                exact(v)
                    .filter(|_| v.abs() < 1e20)
                    .map(|v| (v - &c.plus) / &c.by)
            };
            let (mut from, mut to) = (end(v.lb[0]), end(v.ub[0]));
            if c.by.is_negative() {
                std::mem::swap(&mut from, &mut to);
            }
            tighten(&mut out.low[c.of], &mut out.high[c.of], from, to);
        }
        let mut work = 0;
        for (r, (of, side)) in bodies.iter().enumerate() {
            if is_choice[r] || joined[r] {
                continue;
            }
            let sense = model.constraints[r].sense;
            let sign = if sense == ConstraintSense::Ge {
                -1.0
            } else {
                1.0
            };
            let body = out.read(of, sign, &mut work)?;
            let side = Poly::constant(exact(-sign * side)?);
            out.rows.push(Row {
                equal: sense == ConstraintSense::Eq,
                body: body.plus(side, &Q::one()),
            });
        }
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let (of, number) = terms(model, model.objective);
        let goal = out.read(&of, sign, &mut work)?;
        out.goal = goal.plus(Poly::constant(exact(sign * number)?), &Q::one());
        out.used = vec![false; out.rows.len()];
        out.ends();
        out.numbers(&mut work)?;
        out.functions(&mut work)?;
        out.pieces(&mut work)?;
        Some(out)
    }

    /// Weighted nodes in the columns that stand for their classes and in atoms.
    fn read(&mut self, of: &[(ExprId, f64)], sign: f64, work: &mut usize) -> Option<Poly> {
        let mut out = Poly::default();
        for &(id, w) in of {
            let w = exact(sign * w)?;
            let leaf = |j: usize| {
                let c = &self.classes.0[j];
                Poly::line(c.of, c.by.clone(), c.plus.clone())
            };
            if let Some(p) = Poly::within(self.model, id, &leaf, work) {
                out = out.plus(p, &w);
                continue;
            }
            let mut on = BTreeSet::new();
            columns(self.model, id, &mut on)?;
            let mut on = on.into_iter();
            let (Some(column), None) = (on.next(), on.next()) else {
                return None;
            };
            let smooth = self.model.variables[column].var_type == VarType::Continuous;
            if !smooth || *work > crate::poly::MAX_WORK {
                return None;
            }
            out.add(vec![(self.model.n_vars + self.atoms.len(), 1)], w);
            self.atoms.push(Atom { id, column });
        }
        Some(out)
    }

    /// The column that `j`, one or a term of one, is a function of.
    fn below(&self, j: usize) -> usize {
        match j.checked_sub(self.model.n_vars) {
            Some(k) => self.classes.0[self.atoms[k].column].of,
            None => j,
        }
    }

    fn is_atom(&self, j: usize) -> bool {
        j >= self.model.n_vars
    }

    /// Takes rows on one column for its ends.
    fn ends(&mut self) {
        for r in 0..self.rows.len() {
            let on = parts(&self.rows[r].body);
            let mut each = on.iter();
            let (Some(&x), None, false) = (each.next(), each.next(), self.rows[r].equal) else {
                continue;
            };
            if self.is_atom(x) || self.group.contains_key(&x) {
                continue;
            }
            if let Some((a, b)) = linear_in(&self.rows[r].body, x) {
                let v = -b / &a;
                let (from, to) = if a.is_positive() {
                    (None, Some(v))
                } else {
                    (Some(v), None)
                };
                tighten(&mut self.low[x], &mut self.high[x], from, to);
                self.used[r] = true;
            }
        }
    }

    /// Columns that an equation on one alone, or their ends, make a number, until there is no other.
    fn numbers(&mut self, work: &mut usize) -> Option<()> {
        for j in (0..self.low.len()).filter(|&j| self.classes.0[j].of == j) {
            if let (Some(a), true) = (&self.low[j], self.low[j] == self.high[j]) {
                if !self.group.contains_key(&j) {
                    self.known.insert(j, Poly::constant(a.clone()));
                }
            }
        }
        loop {
            self.write_out(work)?;
            let mut more = false;
            for r in 0..self.rows.len() {
                let on = parts(&self.rows[r].body);
                let mut each = on.iter();
                let (Some(&x), None, true) = (each.next(), each.next(), self.rows[r].equal) else {
                    continue;
                };
                let taken = self.group.contains_key(&x) || self.known.contains_key(&x);
                if self.used[r] || taken || self.is_atom(x) {
                    continue;
                }
                if let Some((a, b)) = linear_in(&self.rows[r].body, x) {
                    self.known.insert(x, Poly::constant(-b / a));
                    (self.used[r], more) = (true, true);
                }
            }
            if !more {
                return Some(());
            }
        }
    }

    /// Puts what is known into all rows that are left.
    fn write_out(&mut self, work: &mut usize) -> Option<()> {
        let known = &self.known;
        for (r, row) in self.rows.iter_mut().enumerate() {
            if !self.used[r] && parts(&row.body).iter().any(|j| known.contains_key(j)) {
                row.body = put(&row.body, &|j| known.get(&j).cloned(), work)?;
            }
        }
        self.goal = put(&self.goal, &|j| known.get(&j).cloned(), work)?;
        Some(())
    }

    /// The column that the pieces of each choice are of: the one that its rows hold in them.
    fn holders(&self) -> Option<Vec<usize>> {
        let mut votes: Vec<BTreeMap<usize, usize>> = vec![BTreeMap::new(); self.groups.len()];
        for row in self.rows.iter().filter(|r| !r.equal) {
            let (on, rest): (Vec<usize>, Vec<usize>) =
                (parts(&row.body).into_iter()).partition(|j| self.group.contains_key(j));
            if let ([x], Some(g)) = (&rest[..], on.first().map(|b| self.group[b])) {
                if !self.is_atom(*x) && on.iter().all(|b| self.group[b] == g) {
                    *votes[g].entry(*x).or_default() += 1;
                }
            }
        }
        (votes.into_iter())
            .map(|v| {
                v.into_iter()
                    .max_by_key(|t| (t.1, std::cmp::Reverse(t.0)))
                    .map(|t| t.0)
            })
            .collect()
    }

    /// Writes out the columns that an equation makes a function of one other column.
    fn functions(&mut self, work: &mut usize) -> Option<()> {
        let holders: BTreeSet<usize> = self.holders()?.into_iter().collect();
        for r in 0..self.rows.len() {
            if self.used[r] || !self.rows[r].equal {
                continue;
            }
            let body = &self.rows[r].body;
            let on = parts(body);
            if on.iter().any(|j| self.group.contains_key(j)) || !on.iter().any(|&j| self.is_atom(j))
            {
                continue;
            }
            let free = |&&z: &&usize| {
                let alone = body.0.keys().filter(|m| m.iter().any(|t| t.0 == z)).count() == 1;
                let others: BTreeSet<usize> = (on.iter().filter(|&&j| j != z))
                    .map(|&j| self.below(j))
                    .collect();
                !self.is_atom(z)
                    && !holders.contains(&z)
                    && !self.known.contains_key(&z)
                    && alone
                    && body.0.contains_key(&vec![(z, 1)])
                    && others.len() == 1
                    && !others.contains(&z)
            };
            let Some(&z) = on.iter().find(free) else {
                continue;
            };
            let is = crate::tanks::solved(body.clone(), z)?;
            self.known.insert(z, is);
            self.used[r] = true;
        }
        // None of these reads another: each is in a column that is none.
        if self.known.values().any(|p| {
            parts(p)
                .iter()
                .any(|j| self.known.contains_key(&self.below(*j)))
        }) {
            return None;
        }
        self.write_out(work)
    }

    /// Follows each choice through the equations.
    fn pieces(&mut self, work: &mut usize) -> Option<()> {
        let holders = self.holders()?;
        let mut rows_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (r, row) in self.rows.iter().enumerate().filter(|t| !self.used[t.0]) {
            for j in parts(&row.body) {
                rows_of.entry(j).or_default().push(r);
            }
        }
        let all: BTreeSet<usize> = holders.iter().copied().collect();
        let mut owned: BTreeSet<usize> = BTreeSet::new();
        for (g, of) in holders.iter().copied().enumerate() {
            let choices = self.groups[g].clone();
            // What each column is for each choice.
            let mut is: Vec<BTreeMap<usize, Poly>> = vec![BTreeMap::new(); choices.len()];
            for (k, to) in is.iter_mut().enumerate() {
                for (i, &b) in choices.iter().enumerate() {
                    let v = if i == k { Q::one() } else { Q::zero() };
                    to.insert(b, Poly::constant(v));
                }
            }
            let (low, high) = (self.low[of].clone()?, self.high[of].clone()?);
            let mut ends = vec![(low, high); choices.len()];
            let mut open: BTreeSet<usize> = (choices.iter())
                .filter_map(|b| rows_of.get(b))
                .flatten()
                .copied()
                .collect();
            while let Some(r) = open.pop_first() {
                if self.used[r] {
                    continue;
                }
                let body = &self.rows[r].body;
                let on = parts(body);
                let strange = |&&j: &&usize| !is[0].contains_key(&j) && self.below(j) != of;
                let mut left = on.iter().filter(strange);
                let (first, second) = (left.next(), left.next());
                if second.is_some() {
                    continue;
                }
                if let Some(&z) = first {
                    let taken = self.is_atom(z)
                        || self.group.contains_key(&z)
                        || all.contains(&z)
                        || owned.contains(&z);
                    let alone = body.0.keys().filter(|m| m.iter().any(|t| t.0 == z)).count() == 1;
                    let Some(a) = body.0.get(&vec![(z, 1)]).filter(|_| alone) else {
                        continue;
                    };
                    if taken || !self.rows[r].equal {
                        continue;
                    }
                    let a = -Q::one() / a;
                    let mut rest = body.clone();
                    rest.0.remove(&vec![(z, 1)]);
                    for to in &mut is {
                        let v = put(&rest, &|j| to.get(&j).cloned(), work)?;
                        to.insert(z, Poly::default().plus(v, &a));
                    }
                    owned.insert(z);
                    open.extend(rows_of.get(&z).into_iter().flatten());
                    self.used[r] = true;
                    continue;
                }
                // Nothing new: it says where each piece holds.
                let off = exact(OFF)?;
                for (to, (from, until)) in is.iter().zip(&mut ends) {
                    let v = put(body, &|j| to.get(&j).cloned(), work)?;
                    let Some((a, b)) = linear_in(&v, of) else {
                        continue;
                    };
                    let (mut least, mut most) = (None, None);
                    if a.is_zero() {
                        if b > off || (self.rows[r].equal && -b > off) {
                            (least, most) = (Some(until.clone() + Q::one()), None);
                        }
                    } else if self.rows[r].equal {
                        let (root, room) = (-&b / &a, &off / a.abs());
                        (least, most) = (Some(&root - &room), Some(root + room));
                    } else if a.is_positive() {
                        most = Some(-b / a);
                    } else {
                        least = Some(-b / a);
                    }
                    if let Some(v) = least.filter(|v| v > from) {
                        *from = v;
                    }
                    if let Some(v) = most.filter(|v| v < until) {
                        *until = v;
                    }
                }
                self.used[r] = true;
            }
            let least = exact(4.0 * OFF)?;
            let mut pieces: Vec<Piece> = (is.into_iter().zip(ends))
                .filter(|(_, (from, to))| to - from > least)
                .map(|(is, (low, high))| Piece { low, high, is })
                .collect();
            pieces.sort_by(|a, b| a.low.cmp(&b.low));
            let near = exact(1e-7)?;
            let joint = |w: &[Piece]| (&w[1].low - &w[0].high).abs() <= near;
            if pieces.is_empty() || !pieces.windows(2).all(joint) {
                return None;
            }
            let (from, to) = (&pieces[0].low, &pieces[pieces.len() - 1].high);
            let (from, to) = (Some(from.clone()), Some(to.clone()));
            tighten(&mut self.low[of], &mut self.high[of], from, to);
            self.blocks.push(Block { of, pieces });
        }
        Some(())
    }
}

/// A sum as functions of one column each: for each block, or none, and column.
type Apart = (Q, BTreeMap<(usize, usize), Vec<Poly>>);

/// A model with its network.
struct Layers<'m> {
    read: Reader<'m>,
    net: Net,
    /// The column of each unit.
    units: Vec<usize>,
    sign: f64,
}

impl<'m> Layers<'m> {
    fn of(model: &'m ModelRepr, deadline: Option<Instant>) -> Option<Layers<'m>> {
        let read = Reader::of(model)?;
        let mut owner: BTreeMap<usize, usize> = BTreeMap::new();
        for (g, b) in read.blocks.iter().enumerate() {
            owner.extend(b.pieces[0].is.keys().map(|&j| (j, g)));
        }
        let none = read.blocks.len();
        let apart = |p: &Poly| -> Option<Apart> {
            let mut out: Apart = (Q::zero(), BTreeMap::new());
            for (m, a) in &p.0 {
                let &(j, power) = match &m[..] {
                    [] => {
                        out.0 = a.clone();
                        continue;
                    }
                    [t] => t,
                    _ => return None,
                };
                let mut term = Poly::default();
                match owner.get(&j) {
                    Some(_) if read.group.contains_key(&j) || power != 1 => return None,
                    Some(&g) => {
                        let b = &read.blocks[g];
                        let empty = || vec![Poly::default(); b.pieces.len()];
                        let to = out.1.entry((g, b.of)).or_insert_with(empty);
                        for (to, piece) in to.iter_mut().zip(&b.pieces) {
                            *to = std::mem::take(to).plus(piece.is[&j].clone(), a);
                        }
                    }
                    None if read.group.contains_key(&j) => return None,
                    None => {
                        term.add(vec![(j, power)], a.clone());
                        let empty = || vec![Poly::default()];
                        let to = out.1.entry((none, read.below(j))).or_insert_with(empty);
                        to[0] = std::mem::take(&mut to[0]).plus(term, &Q::one());
                    }
                }
            }
            Some(out)
        };
        let goal = apart(&read.goal)?;
        let mut rows: Vec<(bool, Apart)> = Vec::new();
        for (r, row) in read.rows.iter().enumerate().filter(|t| !read.used[t.0]) {
            let _ = r;
            rows.push((row.equal, apart(&row.body)?));
        }
        // The units, and the rows that say what they are.
        let of_row = |a: &Apart| -> BTreeSet<usize> { a.1.keys().map(|t| t.1).collect() };
        let line = |a: &Apart, j: usize| -> Option<Q> {
            let own = a.1.keys().filter(|t| t.1 == j).count() == 1;
            let f = a.1.get(&(none, j)).filter(|_| own)?;
            let (a, _) = linear_in(&f[0], j)?;
            (!a.is_zero()).then_some(a)
        };
        let mut seen = of_row(&goal);
        rows.iter().for_each(|r| seen.extend(of_row(&r.1)));
        let mut defines: BTreeSet<usize> = BTreeSet::new();
        for (_, a) in rows.iter().filter(|r| r.0) {
            defines.extend(of_row(a).into_iter().filter(|&j| line(a, j).is_some()));
        }
        let mut known: BTreeSet<usize> = seen.difference(&defines).copied().collect();
        let (mut inputs, mut sums): (Vec<usize>, Vec<(usize, usize)>) =
            (known.iter().copied().collect(), Vec::new());
        let mut open: BTreeSet<usize> = (0..rows.len()).filter(|&r| rows[r].0).collect();
        while known.len() < seen.len() {
            if inputs.len() > MOST {
                return None;
            }
            let next = open.iter().find_map(|&r| {
                let all = of_row(&rows[r].1);
                let mut left = all.difference(&known);
                match (left.next(), left.next()) {
                    (Some(&j), None) => line(&rows[r].1, j).map(|_| (r, j)),
                    _ => None,
                }
            });
            if let Some((r, j)) = next {
                open.remove(&r);
                known.insert(j);
                sums.push((j, r));
                continue;
            }
            // One more input: a column with ends, in the most rows.
            let many = |j: &usize| {
                let ends = read.low[*j].is_some() && read.high[*j].is_some();
                (
                    ends,
                    rows.iter().filter(|r| of_row(&r.1).contains(j)).count(),
                )
            };
            let j = *seen.difference(&known).max_by_key(|j| many(j))?;
            known.insert(j);
            inputs.push(j);
        }
        if inputs.is_empty() || inputs.len() > MOST || inputs.len() + sums.len() > UNITS {
            return None;
        }
        let mut net = Net {
            inputs: inputs.len(),
            low: Vec::new(),
            high: Vec::new(),
            curves: Vec::new(),
            edges: Vec::new(),
            sums: Vec::new(),
            goal: Sum {
                number: 0.0,
                of: Vec::new(),
            },
            rows: Vec::new(),
        };
        let units: Vec<usize> = inputs
            .iter()
            .copied()
            .chain(sums.iter().map(|s| s.0))
            .collect();
        let place: BTreeMap<usize, usize> =
            units.iter().enumerate().map(|(k, &j)| (j, k)).collect();
        let mut ends: Vec<(Q, Q)> = Vec::new();
        let mut make = Maker {
            read: &read,
            place: &place,
            cells: BTreeMap::new(),
            deadline,
        };
        for &j in &inputs {
            ends.push((read.low[j].clone()?, read.high[j].clone()?));
        }
        for &(j, r) in &sums {
            // `a u + rest = 0`
            let (number, mut of) = rows[r].1.clone();
            let a = -Q::one() / line(&rows[r].1, j)?;
            of.remove(&(none, j));
            let sum = make.sum(&mut net, &ends, &(number, of), &a)?;
            let (mut from, mut to) = (sum.number, sum.number);
            for &e in &sum.of {
                let c = &net.curves[net.edges[e].curve];
                let (n, mut out) = (c.cubic.len(), [0.0; Z + 1]);
                let off = c.sample(c.knots[0], c.knots[n], &mut out);
                from += out.iter().fold(f64::INFINITY, |v, x| v.min(*x)) - off;
                to += out.iter().fold(f64::NEG_INFINITY, |v, x| v.max(*x)) + off;
            }
            let (from, to) = (from - 1e-9 * from.abs(), to + 1e-9 * to.abs());
            let (mut low, mut high) = (read.low[j].clone(), read.high[j].clone());
            tighten(&mut low, &mut high, Some(exact(from)?), Some(exact(to)?));
            ends.push((low?, high?));
            net.sums.push(sum);
        }
        for (low, high) in &ends {
            if high <= low {
                return None;
            }
            net.low.push(low.to_f64()?);
            net.high.push(high.to_f64()?);
        }
        net.goal = make.sum(&mut net, &ends, &goal, &Q::one())?;
        for r in 0..rows.len() {
            if sums.iter().any(|s| s.1 == r) {
                continue;
            }
            let both = [Q::one(), -Q::one()];
            for a in &both[..1 + usize::from(rows[r].0)] {
                let sum = make.sum(&mut net, &ends, &rows[r].1, a)?;
                net.rows.push((sum, 0.0));
            }
        }
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        Some(Layers {
            net,
            units,
            sign,
            read,
        })
    }

    /// All columns of the model where the units are `u`.
    fn whole(&self, u: &[f64]) -> Option<Vec<f64>> {
        let model = self.read.model;
        let mut x: Vec<f64> = (model.variables.iter())
            .map(|v| 0f64.max(v.lb[0]).min(v.ub[0]))
            .collect();
        for (&j, &v) in self.units.iter().zip(u) {
            for (i, c) in self.read.classes.0.iter().enumerate() {
                if c.of == j {
                    x[i] = c.by.to_f64()? * v + c.plus.to_f64()?;
                }
            }
        }
        let atom = |k: usize, x: &[f64]| model.arena.evaluate(self.read.atoms[k].id, x);
        let value = |p: &Poly, x: &[f64]| -> Option<f64> {
            let mut sum = 0.0;
            for (m, a) in &p.0 {
                let each = m.iter().map(|&(j, k)| {
                    let v = match j.checked_sub(model.n_vars) {
                        Some(k) => atom(k, x),
                        None => x[j],
                    };
                    v.powi(k as i32)
                });
                sum += a.to_f64()? * each.product::<f64>();
            }
            Some(sum)
        };
        let mut is: Vec<(usize, f64)> = Vec::new();
        for (&j, p) in &self.read.known {
            is.push((j, value(p, &x)?));
        }
        for b in &self.read.blocks {
            let v = x[b.of];
            let far = |p: &&Piece| {
                let (low, high) = (p.low.to_f64(), p.high.to_f64());
                let (low, high) = (low.unwrap_or(f64::NAN), high.unwrap_or(f64::NAN));
                (low - v).max(v - high)
            };
            let piece = b.pieces.iter().min_by(|a, b| far(a).total_cmp(&far(b)))?;
            for (&j, p) in &piece.is {
                is.push((j, value(p, &x)?));
            }
        }
        for (j, v) in is {
            x[j] = v;
            // One that others are linear functions of.
            for (i, c) in self.read.classes.0.iter().enumerate() {
                if c.of == j && i != j {
                    x[i] = c.by.to_f64()? * v + c.plus.to_f64()?;
                }
            }
        }
        Some(x)
    }
}

/// Cells of a term that is no polynomial, with its cubic on each and the rest.
type Cells = (Vec<f64>, Vec<[f64; 4]>, f64);

/// Makes functions for a network.
struct Maker<'a, 'm> {
    read: &'a Reader<'m>,
    place: &'a BTreeMap<usize, usize>,
    cells: BTreeMap<usize, Cells>,
    deadline: Option<Instant>,
}

impl Maker<'_, '_> {
    /// `by` times a sum.
    fn sum(&mut self, net: &mut Net, ends: &[(Q, Q)], of: &Apart, by: &Q) -> Option<Sum> {
        let mut out = Sum {
            number: (by * &of.0).to_f64()?,
            of: Vec::new(),
        };
        for (&(g, j), parts) in &of.1 {
            let from = self.place[&j];
            let (low, high) = &ends[from];
            let pieces: Vec<(Q, Q, &Poly)> = match self.read.blocks.get(g) {
                Some(b) => (b.pieces.iter().zip(parts))
                    .map(|(p, f)| (p.low.clone(), p.high.clone(), f))
                    .collect(),
                None => vec![(low.clone(), high.clone(), &parts[0])],
            };
            let curve = self.curve(j, &pieces, (low, high), by)?;
            net.curves.push(curve);
            out.of.push(net.edges.len());
            net.edges.push(Edge {
                from,
                curve: net.curves.len() - 1,
            });
            if net.edges.len() > CURVES {
                return None;
            }
        }
        Some(out)
    }

    /// `by` times the function of column `j` that is a polynomial in it and its terms on each piece.
    fn curve(
        &mut self,
        j: usize,
        pieces: &[(Q, Q, &Poly)],
        (low, high): (&Q, &Q),
        by: &Q,
    ) -> Option<Curve> {
        let atoms: BTreeSet<usize> = (pieces.iter())
            .flat_map(|p| parts(p.2))
            .filter(|&a| self.read.is_atom(a))
            .collect();
        for &a in &atoms {
            self.fill(a, (low, high))?;
        }
        // Each piece begins where the one before ends, and the first and last have the ends.
        let mut knots = vec![low.to_f64()?];
        let mut of: Vec<usize> = Vec::new();
        for (k, p) in pieces.iter().enumerate() {
            let to = if k + 1 == pieces.len() {
                high.clone()
            } else {
                p.1.clone().min(high.clone())
            };
            let (from, to) = (*knots.last()?, to.to_f64()?);
            if to <= from {
                continue;
            }
            let mut inside: Vec<f64> = (atoms.iter())
                .flat_map(|a| self.cells[a].0.iter().copied())
                .filter(|&x| x > from && x < to)
                .collect();
            inside.push(to);
            inside.sort_by(f64::total_cmp);
            inside.dedup();
            of.extend(inside.iter().map(|_| k));
            knots.extend(inside);
        }
        // The polynomial of each piece about its middle, from the exact coefficients.
        let mut about: Vec<(f64, [f64; 4], f64)> = Vec::with_capacity(pieces.len());
        for p in pieces {
            let half = Q::new(1.into(), 2.into());
            let middle = ((&p.0 + &p.1) * &half).to_f64()?;
            let (exactly, mut powers) = (exact(middle)?, vec![Q::zero(); 4]);
            for (mono, w) in &p.2 .0 {
                match mono[..] {
                    [] => powers[0] += w,
                    [(i, d)] if i == j && d <= 3 => {
                        // `(m + t)^d`
                        let mut choose = Q::one();
                        for e in 0..=d {
                            let times = num_traits::pow(exactly.clone(), (d - e) as usize);
                            powers[e as usize] += w * &choose * times;
                            let (up, down) = (i64::from(d - e), i64::from(e + 1));
                            choose *= Q::new(up.into(), down.into());
                        }
                    }
                    [(i, 1)] if atoms.contains(&i) => {}
                    _ => return None,
                }
            }
            let mut c = [0.0; 4];
            for (to, v) in c.iter_mut().zip(&powers) {
                *to = (by * v).to_f64()?;
            }
            let h = ((&p.1 - &p.0) * &half).to_f64()?.abs();
            about.push((middle, c, sized(&c, h)));
        }
        let (mut cubic, mut rest) = (Vec::with_capacity(of.len()), 0.0f64);
        for (c, &k) in of.iter().enumerate() {
            let m = 0.5 * (knots[c] + knots[c + 1]);
            let (middle, own, size) = &about[k];
            let (mut to, mut off) = (moved(own, m - middle), 16.0 * f64::EPSILON * size);
            for (mono, w) in &pieces[k].2 .0 {
                let Some(&(i, _)) = mono.first().filter(|t| atoms.contains(&t.0)) else {
                    continue;
                };
                let (ends, all, r) = &self.cells[&i];
                let p = ends.partition_point(|&x| x <= m).clamp(1, all.len()) - 1;
                let (q, w) = (&all[p], (by * w).to_f64()?);
                let at = moved(q, m - 0.5 * (ends[p] + ends[p + 1]));
                for (to, v) in to.iter_mut().zip(at) {
                    *to += w * v;
                }
                let size = sized(q, 0.5 * (ends[p + 1] - ends[p]));
                off += w.abs() * (r + 16.0 * f64::EPSILON * size);
            }
            rest = rest.max(off);
            cubic.push(to);
        }
        let good = rest.is_finite() && cubic.iter().flatten().all(|v| v.is_finite());
        (good && !cubic.is_empty()).then(|| Curve::of(knots, cubic, rest))
    }

    /// Cells for a term, twice as many until the rest is small.
    fn fill(&mut self, a: usize, (low, high): (&Q, &Q)) -> Option<()> {
        if self.cells.contains_key(&a) {
            return Some(());
        }
        let atom = &self.read.atoms[a - self.read.model.n_vars];
        let class = &self.read.classes.0[atom.column];
        let (by, plus) = (class.by.to_f64()?, class.plus.to_f64()?);
        let mut w = Writer::new(self.read.model, &[atom.column]);
        let part = w.part(&[(atom.id, 1.0)], 0.0)?;
        let program = w.done();
        let (needs, mut forms) = (program.needs(part), program.forms());
        let (low, high) = (low.to_f64()?, high.to_f64()?);
        let mut n = 64;
        loop {
            if clock::over(self.deadline) {
                return None;
            }
            let ends: Vec<f64> = (0..=n)
                .map(|k| match k == n {
                    true => high,
                    false => low + (high - low) * k as f64 / n as f64,
                })
                .collect();
            let (mut all, mut rest) = (Vec::with_capacity(n), 0.0f64);
            for c in ends.windows(2) {
                let (m, h) = (0.5 * (c[0] + c[1]), 0.5 * (c[1] - c[0]));
                let (x, half) = (by * m + plus, (by * h).abs() * (1.0 + 1e-14));
                // The middle there is off by its rounding.
                let half = half + 4.0 * f64::EPSILON * (x.abs() + plus.abs());
                for &k in &needs {
                    program.fill(k, &[x], &[half], &mut forms);
                }
                let f = &forms[part];
                let t = by / half;
                let slope = f.c[1].abs() + 2.0 * f.c[2].abs() + 3.0 * f.c[3].abs();
                let moved = 4.0 * f64::EPSILON * (x.abs() + plus.abs()) / half * slope;
                all.push([f.c[0], f.c[1] * t, f.c[2] * t * t, f.c[3] * t * t * t]);
                rest = rest.max(f.rest + moved);
            }
            if !rest.is_finite() && n >= CELLS {
                return None;
            }
            if rest <= REST || n >= CELLS {
                self.cells.insert(a, (ends, all, rest));
                return Some(());
            }
            n *= 2;
        }
    }
}

/// A box of inputs.
#[derive(Clone)]
struct Node {
    low: [f64; MOST],
    high: [f64; MOST],
    bound: f64,
    depth: u32,
}

/// How a look at a box ended.
enum Look {
    Closed,
    /// The input to split.
    Open(usize),
}

/// The tree.
struct Tree<'n> {
    net: &'n Net,
    /// The functions of each unit, with the unit each is a part of, or `None` for the one at hand.
    out: Vec<Vec<(usize, Option<usize>)>>,
    /// The values of each function at even places of the range of its unit, and how far off.
    value: Vec<[f64; Z + 1]>,
    off: Vec<f64>,
    ends: Vec<(f64, f64)>,
    low: Vec<f64>,
    high: Vec<f64>,
    price: Vec<f64>,
    /// Where the price of each unit is taken, and where its own minimum is.
    place: Vec<f64>,
    at: Vec<usize>,
    score: [f64; MOST],
    /// Inputs that the prices like.
    hint: Vec<f64>,
}

impl<'n> Tree<'n> {
    fn new(net: &'n Net) -> Tree<'n> {
        let mut out = vec![Vec::new(); net.inputs + net.sums.len()];
        for (k, s) in net.sums.iter().enumerate() {
            for &e in &s.of {
                out[net.edges[e].from].push((e, Some(net.inputs + k)));
            }
        }
        let goals = std::iter::once(&net.goal).chain(net.rows.iter().map(|r| &r.0));
        for &e in goals.flat_map(|s| &s.of) {
            out[net.edges[e].from].push((e, None));
        }
        let (n, m) = (out.len(), net.edges.len());
        Tree {
            net,
            out,
            value: vec![[0.0; Z + 1]; m],
            off: vec![0.0; m],
            ends: vec![(0.0, 0.0); m],
            low: vec![0.0; n],
            high: vec![0.0; n],
            price: vec![0.0; n],
            place: vec![0.0; n],
            at: vec![0; n],
            score: [0.0; MOST],
            hint: vec![0.0; net.inputs],
        }
    }

    fn spread(&self, s: &Sum) -> (f64, f64) {
        let (mut low, mut high, mut size) = (s.number, s.number, s.number.abs());
        for &e in &s.of {
            let (a, b) = self.ends[e];
            low += a;
            high += b;
            size += a.abs().max(b.abs());
        }
        let room = 4.0 * f64::EPSILON * size * (1 + s.of.len()) as f64;
        (low - room, high + room)
    }

    /// The ranges of all units and functions; `false` if one is empty.
    fn ranges(&mut self, b: &Node) -> bool {
        let net = self.net;
        for k in 0..self.out.len() {
            if k < net.inputs {
                (self.low[k], self.high[k]) = (b.low[k], b.high[k]);
            } else {
                let (low, high) = self.spread(&net.sums[k - net.inputs]);
                (self.low[k], self.high[k]) = (low.max(net.low[k]), high.min(net.high[k]));
                if self.low[k] > self.high[k] {
                    return false;
                }
            }
            for &(e, _) in &self.out[k] {
                let curve = &net.curves[net.edges[e].curve];
                let v = &mut self.value[e];
                self.off[e] = curve.sample(self.low[k], self.high[k], v);
                let low = v.iter().fold(f64::INFINITY, |a, x| a.min(*x));
                let high = v.iter().fold(f64::NEG_INFINITY, |a, x| a.max(*x));
                self.ends[e] = (low - self.off[e], high + self.off[e]);
            }
        }
        true
    }

    /// A bound of `sum` on the box at the prices of the envelopes at `place`.
    fn priced(&mut self, sum: &Sum) -> f64 {
        let net = self.net;
        let (mut bound, mut size) = (sum.number, sum.number.abs());
        let mut count = 1.0;
        for k in (0..self.out.len()).rev() {
            let (mut g, mut off, mut any) = ([0.0; Z + 1], 0.0, false);
            for &(e, to) in &self.out[k] {
                let w = match to {
                    Some(t) => self.price[t],
                    None if sum.of.contains(&e) => 1.0,
                    None => continue,
                };
                if w == 0.0 {
                    continue;
                }
                any = true;
                (g.iter_mut().zip(&self.value[e])).for_each(|(g, v)| *g += w * v);
                off += w.abs() * self.off[e];
                size += w.abs() * self.ends[e].0.abs().max(self.ends[e].1.abs());
                count += 1.0;
            }
            self.price[k] = 0.0;
            if !any {
                continue;
            }
            let step = (self.high[k] - self.low[k]) / Z as f64;
            if k >= net.inputs && step > 0.0 {
                let slope = envelope(&g, (self.place[k] - self.low[k]) / step) / step;
                self.price[k] = slope;
                let number = net.sums[k - net.inputs].number;
                bound += slope * (number - self.low[k]);
                size += slope.abs() * (number.abs() + self.low[k].abs().max(self.high[k].abs()));
                for (i, g) in g.iter_mut().enumerate() {
                    *g -= slope * step * i as f64;
                }
            }
            let (mut at, mut low) = (0, g[0]);
            for (i, &v) in g.iter().enumerate() {
                if v < low {
                    (at, low) = (i, v);
                }
            }
            self.at[k] = at;
            bound += low - off;
        }
        bound - 4.0 * f64::EPSILON * count * size
    }

    /// The units where the inputs are at their minima, as the prices for the next round want them.
    fn follow(&mut self, first: bool) {
        let net = self.net;
        for k in 0..net.inputs {
            let step = (self.high[k] - self.low[k]) / Z as f64;
            self.hint[k] = (self.low[k] + step * self.at[k] as f64).min(self.high[k]);
        }
        let mut at: Vec<f64> = self.at[..net.inputs].iter().map(|&i| i as f64).collect();
        for (i, s) in net.sums.iter().enumerate() {
            let k = net.inputs + i;
            let v = self.along(s, &at).clamp(self.low[k], self.high[k]);
            let step = (self.high[k] - self.low[k]) / Z as f64;
            at.push(if step > 0.0 {
                (v - self.low[k]) / step
            } else {
                0.0
            });
            self.place[k] = if first { v } else { 0.5 * (self.place[k] + v) };
        }
    }

    /// `s` where each unit is at this many steps of its range.
    fn along(&self, s: &Sum, at: &[f64]) -> f64 {
        let each = s.of.iter().map(|&e| {
            let (v, t) = (
                &self.value[e],
                at[self.net.edges[e].from].clamp(0.0, Z as f64),
            );
            let i = (t as usize).min(Z - 1);
            v[i] + (t - i as f64) * (v[i + 1] - v[i])
        });
        s.number + each.sum::<f64>()
    }

    /// What of the gap is due to each input, about: a unit misses by its bend and the square of its range.
    fn blame(&mut self, sum: &Sum) {
        let net = self.net;
        let mut own = vec![0.0f64; self.out.len()];
        for k in (net.inputs..self.out.len()).rev() {
            let mut bend = 0.0;
            for &(e, to) in &self.out[k] {
                let w = match to {
                    Some(t) => self.price[t],
                    None if sum.of.contains(&e) => 1.0,
                    None => continue,
                };
                bend += w.abs() * self.off[e];
            }
            own[k] += bend;
            let of = &net.sums[k - net.inputs].of;
            let wide = |e: usize| (self.ends[e].1 - self.ends[e].0).powi(2);
            let all: f64 = of.iter().map(|&e| wide(e)).sum();
            if all > 0.0 && own[k] > 0.0 {
                for &e in of {
                    own[net.edges[e].from] += own[k] * wide(e) / all;
                }
            }
        }
        for k in 0..net.inputs {
            let width = (self.high[k] - self.low[k]) / (net.high[k] - net.low[k]);
            self.score[k] = own[k] + 1e-12 * width;
        }
    }

    fn visit(&mut self, b: &mut Node, cutoff: f64) -> Look {
        let net = self.net;
        if !self.ranges(b) {
            return Look::Closed;
        }
        let mut judged: Option<usize> = None;
        let mut open: Vec<usize> = Vec::new();
        for (r, (s, side)) in net.rows.iter().enumerate() {
            let (low, high) = self.spread(s);
            if low > *side {
                return Look::Closed;
            }
            if high > *side {
                open.push(r);
            }
        }
        b.bound = b.bound.max(self.spread(&net.goal).0);
        if b.bound > cutoff {
            return Look::Closed;
        }
        if !open.is_empty() {
            judged = Some(open[b.depth as usize % open.len()]).filter(|_| b.depth % 2 == 1);
        }
        let all = open.iter().map(|&r| Some(r)).chain([None]);
        for which in all.collect::<Vec<_>>() {
            let (sum, side) = match which {
                Some(r) => (&net.rows[r].0, net.rows[r].1),
                None => (&net.goal, cutoff),
            };
            self.at[..net.inputs].fill(Z / 2);
            self.follow(true);
            for round in 0..ROUNDS {
                let now = self.priced(sum);
                if which.is_none() {
                    b.bound = b.bound.max(now);
                }
                if now > side {
                    return Look::Closed;
                }
                self.follow(round == 0);
            }
            if which == judged || which.is_none() && judged.is_none() {
                self.blame(sum);
            }
        }
        let score = |i: &usize| self.score[*i];
        let split = (0..net.inputs)
            .filter(|&i| b.high[i] - b.low[i] > 1e-13 * (1.0 + b.low[i].abs()))
            .max_by(|i, j| score(i).total_cmp(&score(j)));
        Look::Open(split.unwrap_or(0))
    }
}

/// The slope, for one step, of the lower convex envelope of `g` at the place `t`.
fn envelope(g: &[f64; Z + 1], t: f64) -> f64 {
    let (mut hull, mut n) = ([0usize; Z + 1], 0);
    for j in 0..=Z {
        while n > 1 {
            let (a, b) = (hull[n - 2], hull[n - 1]);
            if (g[b] - g[a]) * (j - a) as f64 >= (g[j] - g[a]) * (b - a) as f64 {
                n -= 1;
            } else {
                break;
            }
        }
        hull[n] = j;
        n += 1;
    }
    let mut k = 0;
    while k + 2 < n && (hull[k + 1] as f64) < t {
        k += 1;
    }
    let (a, b) = (hull[k], hull[k + 1]);
    (g[b] - g[a]) / (b - a) as f64
}

/// SplitMix64 (Steele, Lea and Flood 2014).
fn unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Points for the model: what the network says is good counts once the model says so too.
struct Points<'l, 'm> {
    layers: &'l Layers<'m>,
    check: PointCheck<'m>,
    best: Option<(Vec<f64>, f64)>,
    found: usize,
}

impl Points<'_, '_> {
    fn take(&mut self, x: &[f64]) {
        let Ok(p) = self.check.check(x) else { return };
        let value = self.layers.sign * p.objective;
        if self.best.as_ref().is_none_or(|b| value < b.1) {
            self.best = Some((p.x, value));
            self.found += 1;
        }
    }

    /// The best point near these inputs.
    fn near(&mut self, y: &[f64]) {
        let net = &self.layers.net;
        let Some((_, mut value)) = net.values(y) else {
            return;
        };
        let mut y = y.to_vec();
        net.improve(&mut y, &mut value);
        let units = net.values(&y).map(|v| v.0);
        if let Some(x) = units.and_then(|u| self.layers.whole(&u)) {
            self.take(&x);
        }
    }

    fn sample(&mut self, deadline: Option<Instant>) {
        let net = &self.layers.net;
        let n = net.inputs;
        let (mut state, mut seen) = (1, Vec::new());
        for _ in 0..SAMPLES * n {
            let y: Vec<f64> = (0..n)
                .map(|i| net.low[i] + unit(&mut state) * (net.high[i] - net.low[i]))
                .collect();
            if let Some((_, v)) = net.values(&y) {
                seen.push((v, y));
            }
        }
        seen.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, y) in seen.into_iter().take(STARTS) {
            if !clock::over(deadline) {
                self.near(&y);
            }
        }
    }
}

/// `model` by the tree; `None` where it is of another kind. The status is `Unresolved` where a gap is
/// left.
pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.layers || hooked {
        return None;
    }
    let started = Instant::now();
    let limit = opts.time_limit.map(clock::budget);
    let end = limit.and_then(|t| started.checked_add(t));
    let half = limit.and_then(|t| started.checked_add(t / SHARE));
    let layers = {
        let _until = crate::poly::until(half);
        Layers::of(model, half)?
    };
    let _part = within("sums of functions of one variable, in layers");
    let net = &layers.net;
    let n = net.inputs;
    let mut points = Points {
        layers: &layers,
        check: PointCheck::new(model).ok()?,
        best: None,
        found: 0,
    };
    if let Some(x) = &opts.start {
        points.take(x);
    }
    points.sample(half);
    let cut = |best: &Option<(Vec<f64>, f64)>| {
        best.as_ref().map_or(f64::INFINITY, |b| {
            let gap = (opts.rel_gap * b.1.abs()).max(opts.abs_gap);
            b.1 - 0.9 * gap
        })
    };
    let mut cutoff = cut(&points.best);
    let mut root = Node {
        low: [0.0; MOST],
        high: [0.0; MOST],
        bound: f64::NEG_INFINITY,
        depth: 0,
    };
    root.low[..n].copy_from_slice(&net.low[..n]);
    root.high[..n].copy_from_slice(&net.high[..n]);
    let mut tree = Tree::new(net);
    let (mut open, mut nodes, mut closed, mut more) = (vec![root], 0usize, 0.0f64, 0);
    let mut deadline = half;
    // What boxes are closed at is the lowest that the cutoff ever is.
    while let Some(mut b) = open.pop() {
        if nodes % 64 == 0 && clock::over(deadline) {
            // The rest of the time as well, if that is enough at this rate.
            let used = started.elapsed().as_secs_f64();
            let all = limit.map_or(f64::INFINITY, |t| t.as_secs_f64());
            if deadline == end || used > all * closed {
                open.push(b);
                break;
            }
            deadline = end;
        }
        let lost = nodes >= EARLY && nodes % 1024 == 0 && nodes as f64 > BOXES * closed;
        if lost || nodes >= opts.max_nodes {
            open.push(b);
            break;
        }
        nodes += 1;
        let share = 0.5f64.powi(b.depth as i32);
        let Look::Open(i) = tree.visit(&mut b, cutoff) else {
            closed += share;
            continue;
        };
        if more < MORE {
            let better = net.values(&tree.hint).is_some_and(|v| v.1 < cutoff);
            if better {
                more += 1;
                points.near(&tree.hint);
                cutoff = cut(&points.best);
            }
        }
        if b.high[i] - b.low[i] <= 1e-13 * (1.0 + b.low[i].abs()) {
            // A point that nothing closes: what it is worth is for the search to say.
            open.push(b);
            break;
        }
        let middle = 0.5 * (b.low[i] + b.high[i]);
        let (mut left, mut right) = (b.clone(), b);
        (left.high[i], right.low[i]) = (middle, middle);
        (left.depth, right.depth) = (left.depth + 1, right.depth + 1);
        let lower = tree.hint[i] <= middle;
        open.extend(if lower { [right, left] } else { [left, right] });
    }
    let bound = open.iter().fold(cutoff, |v, b| v.min(b.bound));
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    (out.nodes, out.solutions) = (nodes, points.found);
    // Without a point, a tree that is done says that there is none, which is for the search to say.
    if bound.is_finite() && (points.best.is_some() || !open.is_empty()) {
        out.bound = Some(layers.sign * bound);
    }
    if let Some((x, value)) = &points.best {
        (out.x, out.objective) = (Some(x.clone()), Some(layers.sign * value));
        if out.bound.is_some() && gap_closed(*value, bound, opts) {
            out.status = SolveStatus::Optimal;
        }
    }
    if let Some(log) = &opts.log {
        log.line(&format!(
            "{} functions of one variable in {} sums of {n} inputs: {nodes} boxes, {} left, {closed:.4} \
             done, bound {}, point {}",
            net.edges.len(),
            net.sums.len() + net.rows.len() + 1,
            open.len(),
            crate::shown(out.bound),
            crate::shown(out.objective),
        ));
    }
    Some(out)
}

#[cfg(test)]
#[path = "layers_tests.rs"]
mod tests;
