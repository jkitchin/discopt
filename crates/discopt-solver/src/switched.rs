//! Quadratic models with parts that a 0/1 variable switches on, and models in polar
//! coordinates, by semidefinite relaxations in a tree over the switches.
//!
//! A line of a power network carries `z q(x)`, with a quadratic function `q` of the voltages at its
//! ends and `z = 0` where the line is open. A relaxation that takes one product after the other
//! says nothing about it: every solver that MINLPLib lists has the bound 0 for
//! `transswitch0014r`, a network of 14 nodes. With copies `u = z x` and `w = (1 - z) x` of the
//! variables of `q`
//!
//! ```text
//! z x_i x_j = u_i u_j      x_i x_j = u_i u_j + w_i w_j      u_i w_j = 0
//! ```
//!
//! hold at every point, for all of these variables `i` and `j`, and a row `l <= p(x) <= h` over
//! them holds as `l z <= p(u) <= h z` and as `l (1 - z) <= p(w) <= h (1 - z)`. In the Shor relaxation
//! the matrix of the products of `x` is then, on these variables, the sum of two semidefinite
//! ones, one for each side of the switch: the convex hull of the two sides, as Ceria and
//! Soares (1999) have it for convex sets, and the relaxation that Kocuk, Dey and Sun (2017) take
//! for switched networks, there with cones of second order. The rest is Shor's
//! relaxation of the whole network, which is exact for many of them (Lavaei and Low 2012).
//!
//! The tree fixes switches. A fixed one needs no copies, and with all of them fixed the network is
//! an ordinary one. Which switch to fix decides about the size of the tree, so a few are tried
//! at each node until enough is known of them (Achterberg, Koch and Martin 2005): with the one
//! nearest to 1/2, 1700 nodes did not close `transswitch0030r`, and 54 do this way.
//!
//! **Every bound is proved from the multipliers** ([`crate::certificate`]), for the rows of the node
//! and its box. A point comes from a local solve of the given model, with the switches of a
//! relaxation rounded, and is checked there. A node that the relaxation does not close with every
//! switch fixed ends the tree, and the bound that it has goes to the search that follows.

use crate::linear::gap_closed;
use crate::moments::Row;
use crate::polar::Flat;
use crate::poly::{exact, Monomial, Poly};
use crate::relaxation::{bounded, Bounded};
use crate::PounceLocal;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_solve::{
    root_box, Solution, SolveMethod, SolveOptions, SolveStatus,
};
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{ModelRepr, ObjectiveSense, VarType};
use discopt_core::parallel::threads_available;
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::cmp::Ordering as Order;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

type Q = BigRational;

/// Most variables of a model that is tried.
const VARIABLES: usize = 5000;
/// Most variables that one switch has copies of.
const COPIES: usize = 16;
/// Relaxations in one round, over all nodes in it.
const ROUND: usize = 16;
/// Switches that are tried at a node, and trials to each side after which one is known.
const TRIED: usize = 8;
const KNOWN: usize = 2;
/// Switches of the best point that are tried the other way.
const FLIPS: usize = 32;
/// Most relaxations, so that a tree that stalls ends without a time limit as well.
const NODES: usize = 20_000;
/// Most time of one local solve.
const LOCAL: Duration = Duration::from_secs(5);
/// Most of the value that may be open after the first relaxation. The networks have less than
/// 0.01 there; with 0.4 and more, which other models have, the search is the better way.
const WORTH: f64 = 0.05;
/// By how much a point may be better than a bound of its node before one of them is wrong.
const SLIGHT: f64 = 1e-3;

/// The copies of the variables that one switch multiplies.
struct Split {
    switch: usize,
    vars: Vec<usize>,
    /// The columns of `u`; those of `w` follow.
    first: usize,
    /// Rows over these variables alone.
    rows: Vec<usize>,
}

impl Split {
    fn on(&self, j: usize) -> Option<usize> {
        self.vars.binary_search(&j).ok().map(|k| self.first + k)
    }

    fn off(&self, j: usize) -> Option<usize> {
        self.on(j).map(|k| k + self.vars.len())
    }
}

struct Switched {
    flat: Flat,
    switches: Vec<usize>,
    splits: Vec<Split>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    binary: Vec<bool>,
}

/// A node: the range of each switch.
#[derive(Clone, Debug)]
struct Node {
    range: Vec<(f64, f64)>,
    bound: f64,
    /// The switches in its relaxation, and the point.
    at: Vec<f64>,
    start: Option<Vec<f64>>,
    age: usize,
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Order::Equal
    }
}
impl Eq for Node {}
impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Order> {
        Some(self.cmp(other))
    }
}
impl Ord for Node {
    /// The one with the least bound is the greatest, for the heap.
    fn cmp(&self, other: &Self) -> Order {
        (other.bound.total_cmp(&self.bound)).then(other.age.cmp(&self.age))
    }
}

fn degree(m: &Monomial) -> u32 {
    m.iter().map(|t| t.1).sum()
}

/// What the bounds say of the squares of the variables that are multiplied, for those that no
/// sum of squares holds. Without it a relaxation has no use for such a bound.
fn unheld(flat: &Flat, binary: &[bool]) -> Vec<Row> {
    let mut held = BTreeSet::new();
    let square =
        |(m, c): (&Monomial, &Q)| m.is_empty() || (matches!(m[..], [(_, 2)]) && *c > Q::zero());
    for r in &flat.rows {
        if r.upper.is_some() && r.body.0.iter().all(square) {
            held.extend(r.body.0.keys().flatten().map(|t| t.0));
        }
    }
    let bodies = (flat.rows.iter().map(|r| (&r.body, true))).chain([(&flat.objective, false)]);
    let mut asked = BTreeSet::new();
    for (m, c, row) in bodies.flat_map(|(p, row)| p.0.iter().map(move |(m, c)| (m, c, row))) {
        // A square that is minimised by itself needs none.
        let own = matches!(m[..], [(_, 2)]) && !row && *c > Q::zero();
        let rest = || m.iter().filter(|t| !binary[t.0]);
        if !own && rest().map(|t| t.1).sum::<u32>() == 2 {
            asked.extend(rest().map(|t| t.0));
        }
    }
    let row = |&j: &usize| {
        let (l, h) = (flat.lo[j], flat.hi[j]);
        let (least, most) = (l.max(-h).max(0.0), h.max(-l));
        let squared = |v: f64| exact(v).map(|v| &v * &v);
        let mut body = Poly::default();
        body.add(vec![(j, 2)], Q::one());
        (most < 1e10).then(|| Row {
            body,
            lower: squared(least),
            upper: squared(most),
        })
    };
    asked.difference(&held).filter_map(row).collect()
}

/// Whether some quadratic part is not convex the way its row or the objective needs it, those that a
/// switch multiplies each by itself. Without one the search has the hull of each part, by
/// its perspective, and is the better way.
fn bent(flat: &Flat, binary: &[bool]) -> bool {
    let rows = (flat.rows.iter()).map(|r| (&r.body, r.lower.is_some(), r.upper.is_some()));
    for (body, least, most) in rows.chain([(&flat.objective, false, true)]) {
        let mut parts: BTreeMap<Option<usize>, BTreeMap<(usize, usize), f64>> = BTreeMap::new();
        for (m, c) in &body.0 {
            let on = m.iter().find(|t| binary[t.0]).map(|t| t.0);
            let rest: Vec<_> = m.iter().filter(|t| !binary[t.0]).collect();
            let c = crate::certificate::near(c);
            let (at, c) = match rest[..] {
                [&(i, 2)] => ((i, i), c),
                [&(i, 1), &(j, 1)] => ((i, j), 0.5 * c),
                _ => continue,
            };
            *parts.entry(on).or_default().entry(at).or_default() += c;
        }
        for part in parts.values() {
            let mut vars: Vec<usize> = part.keys().flat_map(|&(i, j)| [i, j]).collect();
            vars.sort_unstable();
            vars.dedup();
            let n = vars.len();
            let signs = if part.keys().all(|(i, j)| i == j) {
                [
                    part.values().any(|c| *c < 0.0),
                    part.values().any(|c| *c > 0.0),
                ]
            } else if n <= COPIES {
                let mut a = vec![0.0; n * n];
                for (&(i, j), c) in part {
                    let at = |j| vars.binary_search(&j).expect("it is one of them");
                    (a[at(i) * n + at(j)], a[at(j) * n + at(i)]) = (*c, *c);
                }
                let values = crate::moments::eigen(a, n).0;
                let small = 1e-9 * values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
                [
                    values.iter().any(|v| *v < -small),
                    values.iter().any(|v| *v > small),
                ]
            } else {
                return true;
            };
            if (most && signs[0]) || (least && signs[1]) {
                return true;
            }
        }
    }
    false
}

/// A lower bound of the objective from the bounds of the variables alone.
fn over_the_box(flat: &Flat) -> f64 {
    let term = |(m, c): (&Monomial, &Q)| -> f64 {
        let (mut l, mut h) = (1.0, 1.0);
        for &(j, k) in m {
            let (a, b) = (flat.lo[j], flat.hi[j]);
            let (a, b) = match k % 2 == 0 {
                true => (a.max(-b).max(0.0), b.max(-a)),
                false => (a, b),
            };
            let all = [a, b].map(|v| v.powi(k as i32));
            let all = [l * all[0], l * all[1], h * all[0], h * all[1]];
            (l, h) = all
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                    (l.min(*v), h.max(*v))
                });
        }
        let c = crate::certificate::near(c);
        (c * l).min(c * h)
    };
    let sum: f64 = flat.objective.0.iter().map(term).sum();
    if sum.is_nan() {
        return f64::NEG_INFINITY; // 0 times a bound that is none
    }
    sum
}

/// `p` with the values of `fixed`.
fn with(p: &Poly, fixed: &BTreeMap<usize, Q>) -> Poly {
    let mut out = Poly::default();
    for (m, c) in &p.0 {
        let (mut rest, mut c) = (Monomial::new(), c.clone());
        for &(j, k) in m {
            match fixed.get(&j) {
                Some(v) => (0..k).for_each(|_| c *= v),
                None => rest.push((j, k)),
            }
        }
        out.add(rest, c);
    }
    out
}

/// `p` with the column `to(j)` for each column `j`.
fn copied(p: &Poly, to: impl Fn(usize) -> Option<usize>) -> Option<Poly> {
    let mut out = Poly::default();
    for (m, c) in &p.0 {
        let mut m: Monomial = m
            .iter()
            .map(|&(j, k)| Some((to(j)?, k)))
            .collect::<Option<_>>()?;
        m.sort_unstable();
        out.add(m, c.clone());
    }
    Some(out)
}

impl Switched {
    /// `None` if the model is not of this kind.
    fn of(
        model: &ModelRepr,
        (lo, hi): (&[f64], &[f64]),
        deadline: Option<Instant>,
    ) -> Option<Self> {
        let mut flat = Flat::of(model, lo, hi, deadline)?;
        let columns = flat.lo.len();
        let mut binary = vec![false; columns];
        for (j, v) in model.variables.iter().enumerate() {
            if v.var_type != VarType::Continuous {
                if lo[j] < 0.0 || hi[j] > 1.0 {
                    return None;
                }
                binary[j] = true;
            }
        }
        // Nothing says of the square of a variable that is fixed what it is, and the
        // reference angle of a network is one.
        let fixed: BTreeMap<usize, Q> = (0..flat.lo.len())
            .filter(|&j| flat.lo[j] == flat.hi[j])
            .filter_map(|j| Some((j, exact(flat.lo[j])?)))
            .collect();
        for r in &mut flat.rows {
            r.body = with(&r.body, &fixed);
        }
        flat.rows.retain(|r| r.body.0.keys().any(|m| !m.is_empty()));
        flat.objective = with(&flat.objective, &fixed);
        if !bent(&flat, &binary) {
            return None;
        }
        flat.rows.extend(unheld(&flat, &binary));
        // What each switch multiplies.
        let mut of: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for m in (flat.rows.iter().map(|r| &r.body))
            .chain([&flat.objective])
            .flat_map(|p| p.0.keys())
        {
            let (on, rest): (Vec<_>, Vec<_>) = m.iter().partition(|t| binary[t.0]);
            let rest: Monomial = rest;
            match (on.len(), degree(&rest)) {
                (0, 0..=2) | (1, 0..=1) | (2, 0) => {}
                (1, 2) => of
                    .entry(on[0].0)
                    .or_default()
                    .extend(rest.iter().map(|t| t.0)),
                _ => return None,
            }
        }
        if of.is_empty() && flat.turned.is_empty() {
            return None;
        }
        let mut out = Switched {
            switches: (0..columns).filter(|&j| binary[j]).collect(),
            splits: Vec::new(),
            lo: flat.lo.clone(),
            hi: flat.hi.clone(),
            binary,
            flat,
        };
        for (switch, vars) in of {
            if vars.len() > COPIES {
                return None;
            }
            let vars: Vec<usize> = vars.into_iter().collect();
            let first = out.lo.len();
            for _ in 0..2 {
                for &j in &vars {
                    let (l, h) = (out.lo[j].min(0.0), out.hi[j].max(0.0));
                    if !(l > -1e20 && h < 1e20) {
                        return None;
                    }
                    out.lo.push(l);
                    out.hi.push(h);
                    out.binary.push(false);
                }
            }
            let inside = |r: &Row| {
                let mut all = r.body.0.keys().flatten().map(|t| t.0);
                r.body.0.keys().any(|m| degree(m) == 2)
                    && all.all(|j| vars.binary_search(&j).is_ok())
            };
            let rows: Vec<usize> = (0..out.flat.rows.len())
                .filter(|&k| inside(&out.flat.rows[k]))
                .collect();
            out.splits.push(Split {
                switch,
                vars,
                first,
                rows,
            });
        }
        Some(out)
    }

    /// `p` with the switches as `range` has them, and the products of the others by copies.
    fn placed(&self, p: &Poly, range: &BTreeMap<usize, (f64, f64)>) -> Poly {
        let mut out = Poly::default();
        for (m, c) in &p.0 {
            let mut rest: Monomial = Vec::with_capacity(m.len());
            let (mut open, mut none) = (Vec::new(), false);
            for &(j, k) in m {
                match range.get(&j) {
                    Some(&(l, h)) if l == h => none |= l == 0.0,
                    // `z^2 = z`
                    Some(_) => open.push(j),
                    None => rest.push((j, k)),
                }
            }
            if none {
                continue;
            }
            if let (&[z], 2) = (&open[..], degree(&rest)) {
                let split = self.splits.iter().find(|s| s.switch == z);
                let split = split.expect("every such product has a split");
                rest.iter_mut()
                    .for_each(|t| t.0 = split.on(t.0).expect("and a copy"));
            } else {
                rest.extend(open.into_iter().map(|z| (z, 1)));
                rest.sort_unstable();
            }
            out.add(rest, c.clone());
        }
        out
    }

    /// The rows and the objective for the box `range` of the switches.
    fn rows(&self, range: &[(f64, f64)]) -> (Poly, Vec<Row>) {
        let range: BTreeMap<usize, (f64, f64)> = (self.switches.iter().copied())
            .zip(range.iter().copied())
            .collect();
        let mut rows: Vec<Row> = (self.flat.rows.iter())
            .map(|r| Row {
                body: self.placed(&r.body, &range),
                lower: r.lower.clone(),
                upper: r.upper.clone(),
            })
            .filter(|r| !r.body.0.is_empty())
            .collect();
        let zero = || Some(Q::zero());
        for s in &self.splits {
            let (l, h) = range[&s.switch];
            if l == h {
                continue;
            }
            for (a, &i) in s.vars.iter().enumerate() {
                for &j in &s.vars[a..] {
                    let pair = |i: usize, j: usize| match i == j {
                        true => vec![(i, 2)],
                        false => vec![(i, 1), (j, 1)],
                    };
                    let mut body = Poly::default();
                    body.add(pair(i, j), Q::one());
                    for side in [Split::on, Split::off] {
                        let (Some(i), Some(j)) = (side(s, i), side(s, j)) else {
                            unreachable!("both are among the variables");
                        };
                        body.add(pair(i, j), -Q::one());
                    }
                    rows.push(Row {
                        body,
                        lower: zero(),
                        upper: zero(),
                    });
                }
            }
            // `p(u) - side z` and `p(w) - side (1 - z)`
            let mut add = |body: &Poly, side: &Q, upper: bool| {
                let constant = body.0.get(&Vec::new()).cloned().unwrap_or_default();
                let mut body = body.clone();
                body.add(vec![], -constant.clone());
                let side = side - constant;
                for (on, times) in [(true, -&side), (false, side.clone())] {
                    let to = |j| if on { s.on(j) } else { s.off(j) };
                    let mut body = copied(&body, to).expect("its variables have copies");
                    body.add(vec![(s.switch, 1)], times);
                    let end = Some(if on { Q::zero() } else { side.clone() });
                    rows.push(match upper {
                        true => Row {
                            body,
                            lower: None,
                            upper: end,
                        },
                        false => Row {
                            body,
                            lower: end,
                            upper: None,
                        },
                    });
                }
            };
            for r in s.rows.iter().map(|&k| &self.flat.rows[k]) {
                if let Some(side) = &r.upper {
                    add(&r.body, side, true);
                }
                if let Some(side) = &r.lower {
                    add(&r.body, side, false);
                }
            }
        }
        (self.placed(&self.flat.objective, &range), rows)
    }

    fn relaxed(
        &self,
        model: &ModelRepr,
        range: &[(f64, f64)],
        deadline: Option<Instant>,
    ) -> Bounded {
        let (mut lo, mut hi) = (self.lo.clone(), self.hi.clone());
        for (&z, r) in self.switches.iter().zip(range) {
            (lo[z], hi[z]) = *r;
        }
        let (objective, rows) = self.rows(range);
        bounded(
            model,
            objective,
            rows,
            (lo, hi),
            self.binary.clone(),
            deadline,
        )
    }

    /// [`Self::relaxed`] for each of `ranges`.
    fn all(
        &self,
        model: &ModelRepr,
        ranges: &[Vec<(f64, f64)>],
        threads: usize,
        deadline: Option<Instant>,
    ) -> Vec<Bounded> {
        let next = AtomicUsize::new(0);
        let out: Vec<Mutex<Option<Bounded>>> = ranges.iter().map(|_| Mutex::new(None)).collect();
        let work = || loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            let Some(range) = ranges.get(k) else { return };
            let found = self.relaxed(model, range, deadline);
            *out[k].lock().expect("no thread panics") = Some(found);
        };
        match threads.min(ranges.len()) {
            0 | 1 => work(),
            threads => std::thread::scope(|scope| {
                for _ in 0..threads {
                    let watched = clock::watched();
                    let work = &work;
                    scope.spawn(move || {
                        let _watch = watched.watch();
                        work();
                    });
                }
            }),
        }
        (out.into_iter())
            .map(|m| {
                m.into_inner()
                    .expect("no thread panics")
                    .expect("each is done")
            })
            .collect()
    }
}

/// How the bound moved per unit of a switch, down and up.
#[derive(Clone, Copy, Default)]
struct Moves {
    sum: [f64; 2],
    count: [usize; 2],
}

struct Tree<'a> {
    of: &'a Switched,
    model: &'a ModelRepr,
    opts: &'a SolveOptions,
    deadline: Option<Instant>,
    threads: usize,
    /// `1` to minimise, `-1` to maximise.
    sign: f64,
    local: &'a mut PounceLocal,
    check: PointCheck<'a>,
    best: Option<CheckedPoint>,
    tried: HashSet<Vec<bool>>,
    moves: Vec<Moves>,
    open: BinaryHeap<Node>,
    /// The boxes that need no more work, with their bounds.
    done: Vec<(Vec<(f64, f64)>, f64)>,
    solved: usize,
    points: usize,
    local_calls: usize,
}

impl Tree<'_> {
    fn value(&self) -> f64 {
        self.best
            .as_ref()
            .map_or(f64::INFINITY, |p| self.sign * p.objective)
    }

    fn closed(&self, bound: f64) -> bool {
        let v = self.value();
        bound == f64::INFINITY
            || (v < f64::INFINITY && (bound >= v || gap_closed(v, bound, self.opts)))
    }

    fn offer(&mut self, x: &[f64]) {
        if let Ok(p) = self.check.check(x) {
            if self.sign * p.objective < self.value() {
                self.best = Some(p);
                self.points += 1;
            }
        }
    }

    /// A local solve from the point of a relaxation, with its switches rounded.
    fn local(&mut self, range: &[(f64, f64)], at: &[f64], start: &[f64]) {
        let on: Vec<bool> = (at.iter().zip(range))
            .map(|(v, r)| if r.0 == r.1 { r.0 > 0.5 } else { *v >= 0.5 })
            .collect();
        let start = self.of.flat.back(start, self.model.n_vars);
        self.with(on, start);
    }

    /// A local solve from `x` with these switches on. Whether its point is the best.
    fn with(&mut self, on: Vec<bool>, mut x: Vec<f64>) -> bool {
        if clock::over(self.deadline) || !self.tried.insert(on.clone()) {
            return false;
        }
        let end = |f: fn(&discopt_core::expr::VarInfo) -> f64| -> Vec<f64> {
            self.model.variables.iter().map(f).collect()
        };
        let (mut lo, mut hi) = (end(|v| v.lb[0]), end(|v| v.ub[0]));
        for (&z, on) in self.of.switches.iter().zip(on) {
            let v = f64::from(u8::from(on));
            if v < lo[z] || v > hi[z] {
                return false;
            }
            (lo[z], hi[z], x[z]) = (v, v, v);
        }
        for (x, (l, h)) in x.iter_mut().zip(lo.iter().zip(&hi)) {
            *x = x.max(*l).min(*h);
        }
        let left = self
            .deadline
            .map(|d| d.saturating_duration_since(Instant::now()));
        let time = clock::budget(left.map_or(LOCAL, |t| LOCAL.min(t)));
        self.local_calls += 1;
        let before = self.points;
        if let Some((x, _)) = self.local.solve_dual(&x, &lo, &hi, time) {
            self.offer(&x);
        }
        self.points > before
    }

    /// A point from the relaxation of `node`, and from its neighbours if it is the best.
    fn point_of(&mut self, node: &Node) {
        let Some(start) = &node.start else { return };
        let before = self.points;
        self.local(&node.range, &node.at, start);
        if self.points > before {
            self.flipped(&node.at);
        }
    }

    /// The best point with one switch the other way, while that is better. First those that
    /// the relaxation `at` has furthest from it.
    fn flipped(&mut self, at: &[f64]) {
        while let Some(x) = self.best.as_ref().map(|p| p.x.clone()) {
            let on: Vec<bool> = self.of.switches.iter().map(|&z| x[z] > 0.5).collect();
            let away = |k: usize| (at[k] - f64::from(u8::from(on[k]))).abs();
            let mut order: Vec<usize> = (0..on.len()).collect();
            order.sort_by(|&a, &b| away(b).total_cmp(&away(a)));
            let better = order.into_iter().take(FLIPS).any(|k| {
                let mut other = on.clone();
                other[k] = !other[k];
                self.with(other, x.clone())
            });
            if !better {
                return;
            }
        }
    }

    /// Whether the best point is in a box whose bound it is better than, by more than a
    /// point may be for its tolerances.
    fn contradicted(&self) -> bool {
        let Some(p) = &self.best else { return false };
        let v = self.value();
        let inside = |range: &[(f64, f64)]| {
            let own = self.of.switches.iter().map(|&z| p.x[z]);
            range
                .iter()
                .zip(own)
                .all(|(r, v)| r.0 - 0.5 < v && v < r.1 + 0.5)
        };
        let open = self.open.iter().map(|n| (&n.range, n.bound));
        (self.done.iter().map(|d| (&d.0, d.1)).chain(open))
            .any(|(range, bound)| bound > v + SLIGHT * (1.0 + v.abs()) && inside(range))
    }

    /// What a relaxation says of the box `range`, which is in one with the bound `above`.
    fn node(&mut self, range: Vec<(f64, f64)>, found: Bounded, above: f64, at: &[f64]) -> Node {
        self.solved += 1;
        let bound = match found.infeasible {
            true => f64::INFINITY,
            false => found.bound.max(above),
        };
        let inside = |v: f64, r: &(f64, f64)| v.max(r.0).min(r.1);
        let own = |k: usize| match &found.start {
            Some(s) => s[self.of.switches[k]],
            None => at.get(k).copied().unwrap_or(0.5),
        };
        let at = range
            .iter()
            .enumerate()
            .map(|(k, r)| inside(own(k), r))
            .collect();
        Node {
            range,
            bound,
            at,
            start: found.start,
            age: self.solved,
        }
    }

    /// The switches of `node` to try, the most promising first. The first is known, or all are
    /// tried that are not.
    fn candidates(&self, node: &Node) -> Vec<usize> {
        let mut free: Vec<usize> = (0..node.range.len())
            .filter(|&k| node.range[k].0 < node.range[k].1)
            .collect();
        let all = |side: usize| {
            let sum: f64 = self.moves.iter().map(|m| m.sum[side]).sum();
            let count: usize = self.moves.iter().map(|m| m.count[side]).sum();
            sum / count.max(1) as f64
        };
        let mean = [all(0), all(1)];
        let score = |k: usize| {
            let m = &self.moves[k];
            let rate = |side: usize| match m.count[side] {
                0 => mean[side],
                n => m.sum[side] / n as f64,
            };
            let (down, up) = (node.at[k], 1.0 - node.at[k]);
            let split = (rate(0) * down).max(1e-9) * (rate(1) * up).max(1e-9);
            (split, down.min(up))
        };
        free.sort_by(|&a, &b| {
            let (a, b) = (score(a), score(b));
            b.0.total_cmp(&a.0).then(b.1.total_cmp(&a.1))
        });
        let known = |k: &usize| self.moves[*k].count.iter().all(|&n| n >= KNOWN);
        let mut out: Vec<usize> = free.iter().take(1).copied().collect();
        out.extend(free.iter().take(TRIED).skip(1).filter(|k| !known(k)));
        out
    }

    /// `false` where a node is left that nothing here can close.
    fn run(&mut self) -> bool {
        while let Some(top) = self.open.peek() {
            let (bound, spent) = (top.bound, self.solved >= NODES.min(self.opts.max_nodes));
            clock::report(
                self.solved,
                self.open.len(),
                self.sign * bound,
                self.best.as_ref().map(|p| p.objective),
            );
            if spent || clock::over(self.deadline) {
                return false;
            }
            // The nodes of this round, each with the switches to try.
            let (mut nodes, mut ranges) = (Vec::new(), Vec::new());
            while ranges.len() < ROUND {
                let Some(node) = self.open.pop() else { break };
                if self.closed(node.bound) {
                    self.done.push((node.range, node.bound));
                    continue;
                }
                self.point_of(&node);
                if self.closed(node.bound) {
                    self.done.push((node.range, node.bound));
                    continue;
                }
                let tried = self.candidates(&node);
                if tried.is_empty() {
                    self.open.push(node);
                    // What was popped with it is open as well.
                    self.open
                        .extend(nodes.into_iter().map(|(n, _): (Node, Vec<usize>)| n));
                    return false;
                }
                for &k in &tried {
                    for side in [0.0, 1.0] {
                        let mut range = node.range.clone();
                        range[k] = (side, side);
                        ranges.push(range);
                    }
                }
                nodes.push((node, tried));
            }
            let found = self
                .of
                .all(self.model, &ranges, self.threads, self.deadline);
            let mut found = ranges.into_iter().zip(found);
            for (node, tried) in nodes {
                let mut most: Option<(f64, usize, Node, Node)> = None;
                // What the trials say of the whole node: a bound, and switches with one side.
                let (mut whole, mut one) = (node.bound, Vec::new());
                // A side that gets here is closed, and more is worth nothing.
                let v = self.value();
                let cutoff = v - self.opts.abs_gap.max(self.opts.rel_gap * v.abs());
                let cutoff = if v < f64::INFINITY { cutoff } else { v };
                for k in tried {
                    let mut pair = [None, None];
                    for (side, slot) in pair.iter_mut().enumerate() {
                        let (range, found) = found.next().expect("two for each");
                        let solved = found.infeasible || found.bound > f64::NEG_INFINITY;
                        let child = self.node(range, found, node.bound, &node.at);
                        let by = if side == 0 {
                            node.at[k]
                        } else {
                            1.0 - node.at[k]
                        };
                        if solved && child.bound < f64::INFINITY && by > 1e-3 {
                            self.moves[k].sum[side] += (child.bound - node.bound) / by;
                            self.moves[k].count[side] += 1;
                        }
                        *slot = Some(child);
                    }
                    let [Some(down), Some(up)] = pair else {
                        unreachable!("both sides were solved")
                    };
                    let gain =
                        |n: &Node| (n.bound.min(cutoff.max(node.bound)) - node.bound).max(1e-9);
                    // Without a point an empty side counts most.
                    let gain = |n: &Node| match n.bound == f64::INFINITY && cutoff == f64::INFINITY
                    {
                        true => 1e9,
                        false => gain(n),
                    };
                    let score = gain(&down) * gain(&up);
                    whole = whole.max(down.bound.min(up.bound));
                    for (side, other) in [(&down, 1.0), (&up, 0.0)] {
                        if self.closed(side.bound) {
                            one.push((k, other, side.range.clone(), side.bound));
                        }
                    }
                    if most.as_ref().is_none_or(|m| score > m.0) {
                        most = Some((score, k, down, up));
                    }
                }
                let (_, chosen, mut down, mut up) = most.expect("a node has a switch to try");
                for (k, to, range, bound) in one.into_iter().filter(|o| o.0 != chosen) {
                    for child in [&mut down, &mut up] {
                        (child.range[k], child.at[k]) = ((to, to), to);
                    }
                    self.done.push((range, bound));
                }
                for child in [&mut down, &mut up] {
                    child.bound = child.bound.max(whole);
                }
                self.open.extend([down, up]);
            }
        }
        true
    }
}

/// `model` by its switches, or by one relaxation if it has none. `None` if it is not of
/// this kind, or if what is found does not agree.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
) -> Option<Solution> {
    solve_from(model, opts, local, WORTH)
}

/// [`solve`], with the tree only where at most `worth` of the value is open after its root.
fn solve_from(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
    worth: f64,
) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.semidefinite
        || model.n_vars > VARIABLES
        || hooked
        || model.variables.iter().any(|v| v.size != 1)
    {
        return None;
    }
    let started = Instant::now();
    let share = |tenths: u32| {
        let time = opts.time_limit.map(|t| clock::budget(t / 10 * tenths));
        time.and_then(|t| started.checked_add(t))
    };
    // The rest of the time is for a search of the box.
    let deadline = share(5);
    let (lo, hi) = root_box(model, deadline)?;
    let of = Switched::of(model, (&lo, &hi), deadline)?;
    let range: Vec<(f64, f64)> = of
        .switches
        .iter()
        .map(|&z| (lo[z].ceil(), hi[z].floor()))
        .collect();
    if range.iter().any(|r| r.0 > r.1) {
        return None;
    }
    let mut tree = Tree {
        model,
        opts,
        deadline,
        threads: if threads_available() {
            opts.tree_threads()
        } else {
            1
        },
        sign: match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        },
        local,
        check: PointCheck::new(model).ok()?,
        best: None,
        tried: HashSet::new(),
        moves: vec![Moves::default(); range.len()],
        open: BinaryHeap::new(),
        done: Vec::new(),
        solved: 0,
        points: 0,
        local_calls: 0,
        of: &of,
    };
    if let Some(x) = opts.start.as_ref().filter(|x| x.len() == model.n_vars) {
        tree.offer(x);
    }
    let first = of.relaxed(model, &range, deadline);
    let root = tree.node(range, first, f64::NEG_INFINITY, &[]);
    let (root_bound, root_at) = (root.bound, Instant::now());
    if root_bound == f64::NEG_INFINITY {
        return None;
    }
    if let Some(start) = &root.start {
        tree.local(&root.range, &root.at, start);
    }
    // Where there is no point, the least value that the box alone allows tells.
    let (v, least) = (tree.value(), over_the_box(&of.flat));
    let part = |a: f64, b: f64| (a - b) / a.abs().max(b.abs());
    let near = match (root_bound < f64::INFINITY, v < f64::INFINITY) {
        (false, _) => true, // no point has these rows
        (_, true) => v <= root_bound || part(v, root_bound) <= worth,
        _ => root_bound > least && part(root_bound, least) > WORTH,
    };
    if !near {
        return None;
    }
    if v < f64::INFINITY {
        // The search has no better way to close what is left of these.
        tree.deadline = share(9);
        tree.flipped(&root.at);
    }
    tree.open.push(root);
    // The time may be over while all that is left is within the gap.
    let closed = tree.run() || tree.open.iter().all(|n| tree.closed(n.bound));
    if tree.contradicted() {
        return None;
    }
    let least = (tree.open.iter().map(|n| n.bound))
        .chain(tree.done.iter().map(|d| d.1))
        .fold(f64::INFINITY, f64::min);
    let value = tree.value();
    if let Some(log) = &opts.log {
        log.line(&format!(
            "bound by {} semidefinite relaxations: {:.9e}",
            tree.solved,
            tree.sign * least.min(value)
        ));
    }
    let mut out = crate::unstarted(model, opts);
    out.method = SolveMethod::Relaxation;
    out.nodes = tree.solved;
    out.solutions = tree.points;
    out.local_calls = tree.local_calls;
    out.status = match (closed, &tree.best) {
        (true, Some(_)) => SolveStatus::Optimal,
        (true, None) => SolveStatus::Infeasible,
        _ => SolveStatus::Unresolved,
    };
    let side = |b: f64| (b.abs() < f64::INFINITY).then_some(tree.sign * b);
    out.root_bound = side(root_bound);
    out.root_at = out.root_bound.map(|_| root_at);
    out.bound = side(least.min(value));
    (out.x, out.objective) = tree
        .best
        .map_or((None, None), |p| (Some(p.x), Some(p.objective)));
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{Expr, Model, Var};
    use ObjectiveSense::{Maximize, Minimize};

    const FAR: f64 = f64::INFINITY;

    /// Numbers in `[0, 1)`, by an xorshift.
    struct Dice(u64);
    impl Dice {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn within(&mut self, l: f64, h: f64) -> f64 {
            l + (h - l) * self.unit()
        }
    }

    fn at(p: &Poly, x: &[f64]) -> f64 {
        let term = |(m, c): (&Monomial, &Q)| {
            let v: f64 = m.iter().map(|t| x[t.0].powi(t.1 as i32)).product();
            crate::certificate::near(c) * v
        };
        p.0.iter().map(term).sum()
    }

    fn ends(r: &ModelRepr) -> (Vec<f64>, Vec<f64>) {
        let end = |f: fn(&discopt_core::expr::VarInfo) -> f64| r.variables.iter().map(f).collect();
        (end(|v| v.lb[0]), end(|v| v.ub[0]))
    }

    /// Three variables in a ball and a shell, one of them fixed, with quadratic parts that two
    /// switches have on. The point `x` keeps every row.
    fn planted(dice: &mut Dice) -> (Model, Vec<f64>) {
        let mut m = Model::new();
        let mut x: Vec<f64> = (0..3).map(|_| dice.within(-1.5, 1.5)).collect();
        let v: Vec<Var> = (0..3)
            .map(|_| m.add_var(VarType::Continuous, -1.5, 1.5).unwrap())
            .collect();
        let z: Vec<Var> = (0..2)
            .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
            .collect();
        x.extend((0..2).map(|_| dice.unit().round()));
        if dice.unit() < 0.3 {
            x[2] = 0.5;
            m.add_constraint(0.5, v[2] * 1.0, 0.5).unwrap();
        }
        // The objective that is set last counts.
        let value = |e: &Expr, m: &mut Model| {
            m.set_objective(Minimize, e.clone()).unwrap();
            let r = whole(m);
            r.arena.evaluate(r.objective, &x)
        };
        let mut quadratic = |over: &[Var]| {
            let mut sum: Expr = over[0] * over[0] * dice.within(-1.0, 1.0);
            for (k, &a) in over.iter().enumerate() {
                for &b in &over[k..] {
                    sum = sum + a * b * dice.within(-2.0, 2.0);
                }
            }
            sum
        };
        let mut sides = Vec::new();
        for over in [&v[..2], &v[1..], &v[..]] {
            sides.push(quadratic(over));
        }
        let ball = v[0] * v[0] + v[1] * v[1];
        sides.push(z[0] * quadratic(&v[..2]) + z[1] * quadratic(&v[1..]) + v[2] * 1.0);
        sides.push(z[0] * quadratic(&v[..2]) + z[0] * z[1] * 0.5 + z[1] * 1.0);
        sides.push(ball);
        for e in sides {
            let own = value(&e, &mut m);
            m.add_constraint(own - 0.4, e, own + 0.7).unwrap();
        }
        let cost = z[1] * quadratic(&v[1..]) + quadratic(&v[..1]) + z[0] * 0.3 - 0.25;
        let sense = if x[3] == 0.0 { Minimize } else { Maximize };
        m.set_objective(sense, cost).unwrap();
        (m, x)
    }

    #[test]
    fn every_row_holds_at_a_point_with_its_copies() {
        let mut dice = Dice(41);
        let (mut looked, mut inner, mut split) = (0, 0, 0);
        for _ in 0..60 {
            let (m, x) = planted(&mut dice);
            let r = whole(&m);
            let (lo, hi) = root_box(&r, None).unwrap();
            let of = Switched::of(&r, (&lo, &hi), None).unwrap();
            split += of.splits.len();
            inner += of.splits.iter().map(|s| s.rows.len()).sum::<usize>();
            let mut y = of.flat.to(&x);
            for s in &of.splits {
                assert_eq!(s.first, y.len());
                let on = y[s.switch];
                y.extend(s.vars.iter().map(|&j| on * x[j]));
                y.extend(s.vars.iter().map(|&j| (1.0 - on) * x[j]));
            }
            for (j, v) in y.iter().enumerate() {
                assert!(of.lo[j] - 1e-9 <= *v && *v <= of.hi[j] + 1e-9, "{j}");
            }
            // Free, and each one fixed as the point has it.
            for free in [[true, true], [true, false], [false, true], [false, false]] {
                let range: Vec<(f64, f64)> = (0..2)
                    .map(|k| {
                        if free[k] {
                            (lo[3 + k], hi[3 + k])
                        } else {
                            (x[3 + k], x[3 + k])
                        }
                    })
                    .collect();
                let (objective, rows) = of.rows(&range);
                let sign = if x[3] == 0.0 { 1.0 } else { -1.0 };
                let own = sign * r.arena.evaluate(r.objective, &x);
                assert!((at(&objective, &y) - own).abs() < 1e-9);
                for row in &rows {
                    let v = at(&row.body, &y);
                    let side = |s: &Option<Q>| s.as_ref().map(crate::certificate::near);
                    let low = side(&row.lower).is_none_or(|s| v >= s - 1e-9);
                    let high = side(&row.upper).is_none_or(|s| v <= s + 1e-9);
                    assert!(low && high, "{row:?}: {v} at {y:?}");
                    looked += 1;
                }
                let copies = rows.iter().flat_map(|r| r.body.0.keys().flatten());
                let copies = copies.filter(|t| t.0 >= 5).count();
                let open = |s: &Split| range[s.switch - 3].0 < range[s.switch - 3].1;
                assert_eq!(copies > 0, of.splits.iter().any(open));
            }
        }
        assert!(
            looked > 5_000 && inner > 100 && split > 80,
            "{looked} {inner} {split}"
        );
    }

    /// The column of an angle has another meaning once the angle is turned into coordinates, so an
    /// angle of 0 or 1 is no switch there. Every row holds at a point, or there is no relaxation.
    #[test]
    fn an_angle_that_is_0_or_1_is_no_switch() {
        let mut dice = Dice(23);
        let mut looked = [0, 0];
        for k in 0..40 {
            let whole_angle = k % 2 == 1;
            let kind = [VarType::Continuous, VarType::Binary][k % 2];
            let mut m = Model::new();
            let v = m.add_var(VarType::Continuous, 1.0, 2.0).unwrap();
            let w = m.add_var(VarType::Continuous, 1.0, 2.0).unwrap();
            let s = m.add_var(VarType::Continuous, -1.0, 1.0).unwrap();
            let t = m.add_var(kind, 0.0, 1.0).unwrap();
            let mut x = vec![
                dice.within(1.0, 2.0),
                dice.within(1.0, 2.0),
                dice.within(-1.0, 1.0),
                dice.unit(),
            ];
            if whole_angle {
                x[3] = x[3].round();
            }
            let sum = v * w * (t - s).sin() * dice.within(-2.0, 2.0)
                + v * w * (t - s).cos() * dice.within(-2.0, 2.0);
            m.set_objective(Minimize, sum.clone()).unwrap();
            let own = {
                let r = whole(&m);
                r.arena.evaluate(r.objective, &x)
            };
            m.add_constraint(own - 0.1, sum, own + 0.1).unwrap();
            let r = whole(&m);
            let (lo, hi) = root_box(&r, None).unwrap();
            let Some(of) = Switched::of(&r, (&lo, &hi), None) else {
                continue;
            };
            let y = of.flat.to(&x);
            for &j in &of.switches {
                assert!(y[j] == 0.0 || y[j] == 1.0, "a switch at {}", y[j]);
            }
            let range: Vec<_> = (of.switches.iter().map(|&j| (of.lo[j], of.hi[j]))).collect();
            for row in of.rows(&range).1 {
                let v = at(&row.body, &y);
                let side = |s: &Option<Q>| s.as_ref().map(crate::certificate::near);
                let low = side(&row.lower).is_none_or(|s| v >= s - 1e-9);
                let high = side(&row.upper).is_none_or(|s| v <= s + 1e-9);
                assert!(low && high, "{row:?}: {v} at {y:?}");
                looked[k % 2] += 1;
            }
        }
        assert!(looked[0] > 100 && looked[1] == 0, "{looked:?}");
    }

    fn solved(m: &Model, by: bool, nodes: usize) -> Solution {
        let mut opts = SolveOptions {
            max_nodes: nodes,
            threads: 1,
            ..SolveOptions::default()
        };
        opts.extra.semidefinite = by;
        crate::solve(&whole(m), &opts).unwrap()
    }

    #[test]
    fn the_bound_is_below_every_point_and_the_answer_that_of_the_search() {
        let mut dice = Dice(5);
        let (mut closed, mut both) = (0, 0);
        for _ in 0..16 {
            let (m, x) = planted(&mut dice);
            let r = whole(&m);
            let sign = if x[3] == 0.0 { 1.0 } else { -1.0 };
            let own = sign * r.arena.evaluate(r.objective, &x);
            let mut local = PounceLocal::new(&r).unwrap();
            let opts = SolveOptions {
                threads: 1,
                ..SolveOptions::default()
            };
            let Some(s) = solve_from(&r, &opts, &mut local, f64::INFINITY) else {
                continue; // both switches are fixed in the box
            };
            assert_ne!(s.status, SolveStatus::Infeasible, "{x:?} is a point");
            let bound = sign * s.bound.unwrap();
            assert!(bound <= own + 1e-6, "{bound} {own}");
            let other = solved(&m, false, 20_000);
            if other.status != SolveStatus::Optimal {
                continue;
            }
            both += 1;
            let best = sign * other.objective.unwrap();
            assert!(bound <= best + 1e-4 * best.abs().max(1.0), "{bound} {best}");
            if s.status == SolveStatus::Optimal {
                closed += 1;
                let v = sign * s.objective.unwrap();
                assert!((v - best).abs() < 2e-4 * best.abs().max(1.0), "{v} {best}");
            }
        }
        assert!(both >= 12 && closed >= 3, "{both} {closed}");
    }

    /// Five nodes with six lines between them, by `polar` coordinates or not, two of them with
    /// a generator. The lines have switches, and at most one of them is open.
    fn network(polar: bool, demand: f64) -> Model {
        let mut m = Model::new();
        let free = |m: &mut Model, l: f64, h: f64| m.add_var(VarType::Continuous, l, h).unwrap();
        let at: Vec<(Var, Var)> = (0..5)
            .map(|k| match polar {
                true => {
                    let turn = if k == 0 { 0.0 } else { FAR };
                    (free(&mut m, 0.94, 1.06), free(&mut m, -turn, turn))
                }
                false => {
                    let e = free(&mut m, -1.06, 1.06);
                    let turn = if k == 0 { 0.0 } else { 1.06 };
                    let f = free(&mut m, -turn, turn);
                    m.add_constraint(0.94 * 0.94, e * e + f * f, 1.06 * 1.06)
                        .unwrap();
                    (e, f)
                }
            })
            .collect();
        let made: Vec<(Var, Var)> = (0..2)
            .map(|_| (free(&mut m, 0.0, 3.0), free(&mut m, -1.0, 1.5)))
            .collect();
        let lines = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4)];
        let mut out: Vec<(Expr, Expr)> = (0..5)
            .map(|k| match made.get(k) {
                Some(&(p, q)) => (p * -1.0, q * -1.0),
                None => (at[0].0 * 0.0, at[0].0 * 0.0),
            })
            .collect();
        let mut open: Expr = at[0].0 * 0.0;
        for (k, &(i, j)) in lines.iter().enumerate() {
            let z = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
            open = open + (1.0 - z);
            let (g, b) = (1.0 + 0.3 * k as f64, 6.0 - 0.5 * k as f64);
            for (i, j) in [(i, j), (j, i)] {
                let ((a, s), (c, t)) = (at[i], at[j]);
                // The square of the one, and the two products with the other.
                let (own, along, across): (Expr, Expr, Expr) = match polar {
                    true => (a * a, a * c * (s - t).cos(), a * c * (s - t).sin()),
                    false => (a * a + s * s, a * c + s * t, s * c - a * t),
                };
                let real = own.clone() * g - along.clone() * g + across.clone() * b;
                let other = own * b - along * b - across * g;
                out[i].0 = out[i].0.clone() + z * real;
                out[i].1 = out[i].1.clone() + z * other;
            }
        }
        for (k, (p, q)) in out.into_iter().enumerate() {
            let need = if k < 2 {
                0.0
            } else {
                demand * (0.5 + 0.1 * k as f64)
            };
            m.add_constraint(-need, p, -need).unwrap();
            m.add_constraint(-0.3 * need, q, -0.3 * need).unwrap();
        }
        m.add_constraint(-FAR, open, 1.0).unwrap();
        let (p, r) = (made[0].0, made[1].0);
        m.set_objective(Minimize, p * p * 3.0 + p * 10.0 + r * r * 5.0 + r * 14.0)
            .unwrap();
        m
    }

    #[test]
    fn a_network_with_switches_is_closed_in_either_coordinates() {
        let found: Vec<Solution> = [false, true]
            .map(|polar| solved(&network(polar, 0.5), true, 200))
            .into();
        for s in &found {
            assert_eq!(
                s.status,
                SolveStatus::Optimal,
                "{:?} {:?}",
                s.bound,
                s.nodes
            );
            assert_eq!(s.method, SolveMethod::Relaxation);
            assert!(s.bound.unwrap() <= s.objective.unwrap());
        }
        let v: Vec<f64> = found.iter().map(|s| s.objective.unwrap()).collect();
        assert!((v[0] - v[1]).abs() < 1e-4 * v[0], "{v:?}");
        let s = solved(&network(false, 0.5), false, 200);
        assert_ne!(s.status, SolveStatus::Optimal, "no test: the tree does it");
        // More than the generators can make.
        let s = solved(&network(true, 4.0), true, 200);
        assert_eq!(s.status, SolveStatus::Infeasible);
    }

    #[test]
    fn it_keeps_the_limits_and_leaves_other_models_alone() {
        let r = whole(&network(false, 0.5));
        let tried = |r: &ModelRepr, opts: &SolveOptions| {
            solve(r, opts, &mut PounceLocal::new(r).unwrap()).map(|s| s.status)
        };
        let opts = SolveOptions::default();
        assert_eq!(tried(&r, &opts), Some(SolveStatus::Optimal));
        // The bound of the root has its time.
        let began = Instant::now();
        let s = solve(&r, &opts, &mut PounceLocal::new(&r).unwrap()).unwrap();
        assert!(s.root_bound.is_some() && s.root_time(began).is_some());
        let mut off = opts.clone();
        off.extra.semidefinite = false;
        assert_eq!(tried(&r, &off), None);
        let none = SolveOptions {
            time_limit: Some(Duration::ZERO),
            ..opts.clone()
        };
        assert_ne!(tried(&r, &none), Some(SolveStatus::Optimal));
        // The same tree each time, with any number of threads.
        let count = |threads: usize| {
            let opts = SolveOptions {
                threads,
                ..opts.clone()
            };
            let s = solve(&r, &opts, &mut PounceLocal::new(&r).unwrap()).unwrap();
            (s.nodes, s.objective, s.bound)
        };
        assert_eq!(count(1), count(3));
        // Nothing is switched, or a part of degree 3 is.
        for cubic in [false, true] {
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, -1.0, 1.0).unwrap();
            let z = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
            let part = if cubic { z * x * x * x } else { z * x + x * x };
            m.set_objective(Minimize, part * -1.0).unwrap();
            let r = whole(&m);
            let (lo, hi) = ends(&r);
            assert!(Switched::of(&r, (&lo, &hi), None).is_none());
        }
    }

    /// `z q(x)` in a row or the objective: convex the way it is needed there, or not.
    #[test]
    fn convex_parts_are_left_to_the_search() {
        let far = f64::NEG_INFINITY;
        for (cross, range, sense, ours) in [
            (1.0, (far, 1.0), Minimize, false),
            (3.0, (far, 1.0), Minimize, true), // the matrix has the eigenvalue -1/2
            (1.0, (1.0, FAR), Minimize, true),
            (1.0, (1.0, 1.0), Minimize, true),
            (1.0, (far, 1.0), Maximize, true),
        ] {
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, -2.0, 2.0).unwrap();
            let y = m.add_var(VarType::Continuous, -2.0, 2.0).unwrap();
            let z = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
            m.add_constraint(range.0, z * (x * x + cross * x * y + y * y) + x, range.1)
                .unwrap();
            m.set_objective(sense, z * (x * x) + y).unwrap();
            let r = whole(&m);
            let (lo, hi) = ends(&r);
            let of = Switched::of(&r, (&lo, &hi), None);
            assert_eq!(of.is_some(), ours, "{cross} {range:?} {sense:?}");
        }
    }
}
