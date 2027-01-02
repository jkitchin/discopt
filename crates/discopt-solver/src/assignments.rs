//! Quadratic assignment: each of `n` things goes to a place of its own, and each pair of things costs
//! something that depends on both of their places.
//!
//! ```text
//! min  c + sum l_ik x_ik + sum q_ikjm x_ik x_jm,    x a permutation matrix
//! ```
//!
//! A relaxation that looks at one product at a time sees almost nothing of this. The one used here (the
//! first level of Adams and Sherali's linearization; Adams and Johnson 1994) has for each choice "thing `i`
//! at place `k`" an assignment problem of its own, for all others given that choice:
//!
//! ```text
//! low  = least of  sum (l_ik + v_ik) x_ik  over the assignments x
//! v_ik = least of  sum s_ikjm y_jm         over the assignments y of the others
//! s_ikjm + s_jmik = q_ikjm + q_jmik
//! ```
//!
//! Each split `s` of the cost of a pair between its two choices gives a bound, by `n^2 + 1` small assignment
//! problems. Hahn and Grant (1998) improve the split by moving what one problem does not need to the other
//! half of each pair, and get stuck. Here the relaxation gets an entropy term first, with a weight that
//! falls. That one is solved by projections in closed form, one after the other, with no place to get
//! stuck: the two halves of a pair become equal, and the rows and then the columns of each small problem
//! add up to the choice that it is for (Benamou, Carlier, Cuturi, Nenna and Peyre 2015 for such
//! projections). Their factors are the split.
//!
//! *The tree* gives the things places, one after the other. What is left of the costs after the bound is
//! the cost of the smaller problem below, so each node starts with the bound of the one above. A choice or a
//! pair of choices that costs more than there is room for is forbidden.
//!
//! **The bound is proved**: the costs are whole numbers, the split is rounded to whole numbers that add
//! up, and the assignment problems are solved in whole numbers. Where a cost does not fit it is rounded
//! down.
//!
//! Fewer things than places are filled up with things that cost nothing.

use crate::boolean::gcd;
use crate::certificate::near;
use crate::linear::gap_closed;
use crate::poly::{exact, Poly};
use crate::strips::spread;
use crate::{Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::SolveMethod;
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use discopt_core::parallel::threads_available;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

type Q = BigRational;
/// A cost in the tree. All that are worth a look are below [`TOP`].
type W = i32;

/// Fewest and most places. The costs of a node take the fourth power.
const LEAST: usize = 4;
const MOST: usize = 40;
/// A choice that is not there, and what every other cost is below.
const NEVER: W = 1 << 29;
const HALF: W = 1 << 28;
/// Costs above this are lowered to it. It is more than [`TOP`], so they are as good as forbidden.
const CAP: W = 1 << 27;
/// What the best point costs at most, after scaling.
const TOP: i64 = 1 << 26;
/// How far a part of a split may be below 0.
const BELOW: f32 = (1 << 24) as f32;
/// Greatest whole number in the costs as read.
const LARGE: i64 = 1 << 40;
/// What a choice that is not there costs in the first look: more than all costs together.
const GONE: i64 = 1 << 50;
/// At the root: sets of projections, their number in each, and the factor of the weight from one to
/// the next.
const SETS: usize = 14;
const ROUNDS: usize = 20;
const COOL: f64 = 0.6;
/// At a node: projections at a time, and most times. It goes on while that gains this part of what is
/// missing.
const FEW: usize = 10;
const TIMES: usize = 3;
const WORTH: f64 = 0.12;
/// Parts of the tree that are searched at the same time, and nodes of one before all meet again. Not the
/// number of threads, so that the search is the same for any.
const PARTS: usize = 64;
/// Costs that all parts together may hold, if each is as deep as it can be.
const HELD: usize = 1 << 28;
const NODES: usize = 50;
/// Work of the first look for a point, in terms of the cost.
const LOOK: usize = 300_000_000;
const WALKS: usize = 8;
/// And most steps of one walk for each choice.
const STEPS: usize = 100;
/// Part of the time for reading.
const SHARE: u32 = 3;
/// Seconds between two lines of the log.
const LINE: f64 = 5.0;
const U: f64 = f64::EPSILON / 2.0;

/// The model as an assignment with costs.
struct Problem {
    n: usize,
    /// The things of the model. Those after them stand for nothing.
    real: usize,
    /// The column of each thing at each place.
    column: Vec<Option<usize>>,
    /// Columns that were written out, each with what it is in those.
    defined: BTreeMap<usize, Poly>,
    /// Costs in whole numbers, 0 or more: of a choice, and of two choices with things in order.
    line: Vec<i64>,
    pair: Vec<i64>,
    /// The cost of the model is `number + unit * whole`, or more where `rounded`.
    number: Q,
    unit: Q,
    rounded: bool,
}

/// The rows as sets of columns of which one is 1 (`true`) or at most one.
fn sets(
    model: &ModelRepr,
    smooth: &dyn Fn(usize) -> bool,
) -> Option<(Vec<(bool, Vec<usize>)>, Vec<usize>)> {
    let (mut sets, mut others) = (Vec::new(), Vec::new());
    for (k, c) in model.constraints.iter().enumerate() {
        let (nodes, number) = crate::whole_rows::terms(model, c.body);
        let of: Option<Vec<(usize, f64)>> = (nodes.into_iter())
            .map(|t| crate::whole_rows::line(model, t))
            .collect();
        let Some(of) = of.filter(|of| of.iter().all(|t| !smooth(t.0))) else {
            others.push(k);
            continue;
        };
        let (_, first) = *of.first()?;
        let sense = match (c.sense, first > 0.0) {
            (ConstraintSense::Eq, _) => true,
            (ConstraintSense::Le, true) | (ConstraintSense::Ge, false) => false,
            _ => return None,
        };
        if first == 0.0 || of.iter().any(|t| t.1 != first) || number != 0.0 || c.rhs != first {
            return None;
        }
        let on: BTreeSet<usize> = of.iter().map(|t| t.0).collect();
        if on.len() != of.len() {
            return None;
        }
        sets.push((sense, on.into_iter().collect()));
    }
    Some((sets, others))
}

impl Problem {
    /// `None` if the model is not of this kind.
    fn of(model: &ModelRepr, deadline: Option<Instant>) -> Option<Self> {
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let smooth = |j: usize| model.variables[j].var_type == VarType::Continuous;
        for v in &model.variables {
            if v.var_type != VarType::Continuous && !(v.lb[0] == 0.0 && v.ub[0] == 1.0) {
                return None;
            }
        }
        let (sets, others) = sets(model, &smooth)?;
        let (n, real, column) = square(model, &sets, &smooth)?;
        let (cost, defined) = cost(model, &others, &smooth, deadline)?;
        let mut at = vec![usize::MAX; model.n_vars];
        for (a, j) in column.iter().enumerate() {
            if let Some(j) = *j {
                at[j] = a;
            }
        }
        // Costs of a choice, and of two that can be together.
        let (mut number, mut line, mut pair) = (Q::zero(), BTreeMap::new(), BTreeMap::new());
        for (m, a) in cost.0 {
            match m[..] {
                [] => number += a,
                [(j, _)] if at[j] != usize::MAX => *line.entry(at[j]).or_insert_with(Q::zero) += a,
                [(j, _), (k, _)] if at[j] != usize::MAX && at[k] != usize::MAX => {
                    let (a_, b) = (at[j].min(at[k]), at[j].max(at[k]));
                    if a_ / n != b / n && a_ % n != b % n {
                        *pair.entry((a_, b)).or_insert_with(Q::zero) += a;
                    }
                }
                _ => return None,
            }
        }
        if pair.is_empty() {
            return None;
        }
        let (unit, rounded) = unit(line.values().chain(pair.values()))?;
        let whole = |a: &Q| (a / &unit).floor().to_integer().to_i64();
        let nn = n * n;
        let mut out = Problem {
            n,
            real,
            line: vec![0; nn],
            pair: vec![0; nn * nn],
            column,
            defined,
            number,
            unit: unit.clone(),
            rounded,
        };
        for (a, w) in &line {
            out.line[*a] = whole(w)?;
        }
        for (&(a, b), w) in &pair {
            let w = whole(w)?;
            (out.pair[a * nn + b], out.pair[b * nn + a]) = (w, w);
        }
        out.lowered();
        Some(out)
    }

    fn there(&self, a: usize) -> bool {
        a / self.n >= self.real || self.column[a].is_some()
    }

    /// What every choice for a thing, or for two, costs at least goes to the number.
    fn lowered(&mut self) {
        let (n, nn) = (self.n, self.n * self.n);
        let mut all = 0;
        for i in 0..self.real {
            let least = (i * n..i * n + n)
                .filter(|&a| self.there(a))
                .map(|a| self.line[a]);
            let least = least.min().unwrap_or(0);
            self.line[i * n..i * n + n]
                .iter_mut()
                .for_each(|w| *w -= least);
            all += least;
            for j in 0..i {
                let both = |k: usize, m: usize| (i * n + k, j * n + m);
                let ways = || {
                    (0..nn)
                        .map(|t| both(t / n, t % n))
                        .filter(|(a, b)| a % n != b % n)
                };
                let least = ways()
                    .filter(|&(a, b)| self.there(a) && self.there(b))
                    .map(|(a, b)| self.pair[a * nn + b]);
                let least = least.min().unwrap_or(0);
                for (a, b) in ways() {
                    self.pair[a * nn + b] -= least;
                    self.pair[b * nn + a] -= least;
                }
                all += least;
            }
        }
        self.number += &self.unit * Q::from_integer(all.into());
    }

    fn value(&self, place: &[usize]) -> i64 {
        let (n, nn) = (self.n, self.n * self.n);
        let mut out = 0;
        for i in 0..self.real {
            let a = i * n + place[i];
            out += self.line[a];
            out += (0..i)
                .map(|j| self.pair[a * nn + j * n + place[j]])
                .sum::<i64>();
        }
        out
    }

    /// The point of a model with `columns` columns; `None` if a thing is at a place that it may not have.
    fn point(&self, columns: usize, place: &[usize]) -> Option<Vec<f64>> {
        let mut x = vec![0.0; columns];
        for i in 0..self.real {
            x[self.column[i * self.n + place[i]]?] = 1.0;
        }
        for (&j, of) in &self.defined {
            let on = |m: &Vec<(usize, u32)>| m.iter().all(|t| x[t.0] == 1.0);
            let value: Q = of.0.iter().filter(|t| on(t.0)).map(|t| t.1).sum();
            x[j] = near(&value);
        }
        Some(x)
    }

    fn cost(&self, whole: i64) -> Q {
        &self.number + &self.unit * Q::from_integer(whole.into())
    }
}

/// Things and places from the sets: each column is in one set of each kind.
#[allow(clippy::type_complexity)]
fn square(
    model: &ModelRepr,
    sets: &[(bool, Vec<usize>)],
    smooth: &dyn Fn(usize) -> bool,
) -> Option<(usize, usize, Vec<Option<usize>>)> {
    let mut of: Vec<Vec<usize>> = vec![Vec::new(); model.n_vars];
    for (s, (_, on)) in sets.iter().enumerate() {
        on.iter().for_each(|&j| of[j].push(s));
    }
    if (0..model.n_vars).any(|j| of[j].len() != if smooth(j) { 0 } else { 2 }) {
        return None;
    }
    // Two kinds of sets, so that no column is in two of one.
    let mut kind: Vec<Option<bool>> = vec![None; sets.len()];
    kind[..].first_mut()?.replace(true);
    let mut open = vec![0];
    while let Some(s) = open.pop() {
        for &j in &sets[s].1 {
            let t = if of[j][0] == s { of[j][1] } else { of[j][0] };
            match kind[t] {
                None => {
                    kind[t] = kind[s].map(|k| !k);
                    open.push(t);
                }
                Some(_) if kind[t] == kind[s] => return None,
                Some(_) => {}
            }
        }
    }
    let side =
        |is: bool| -> Vec<usize> { (0..sets.len()).filter(|&s| kind[s] == Some(is)).collect() };
    let (mut things, mut places) = (side(true), side(false));
    if things.len() + places.len() != sets.len() {
        return None;
    }
    let full = |of: &[usize]| of.iter().all(|&s| sets[s].0);
    if things.len() > places.len() || !full(&things) {
        std::mem::swap(&mut things, &mut places);
    }
    let (real, n) = (things.len(), places.len());
    if real > n
        || !(LEAST..=MOST).contains(&n)
        || !full(&things)
        || (real < n && places.iter().any(|&s| sets[s].0))
    {
        return None;
    }
    let mut column = vec![None; n * n];
    let mut at = vec![0; sets.len()];
    for of in [&things, &places] {
        of.iter().enumerate().for_each(|(k, &s)| at[s] = k);
    }
    for (i, &s) in things.iter().enumerate() {
        for &j in &sets[s].1 {
            let t = if of[j][0] == s { of[j][1] } else { of[j][0] };
            if column[i * n + at[t]].replace(j).is_some() {
                return None;
            }
        }
    }
    Some((n, real, column))
}

/// The cost, which is to be the least, in the 0/1 columns alone. Each other row says what a column is that
/// is nowhere else but in the cost, or what it is at least.
fn cost(
    model: &ModelRepr,
    others: &[usize],
    smooth: &dyn Fn(usize) -> bool,
    deadline: Option<Instant>,
) -> Option<(Poly, BTreeMap<usize, Poly>)> {
    let minus = -Q::one();
    let _until = crate::poly::until(deadline);
    let of = |id| Poly::of(model, id, &crate::tanks::column);
    let mut goal = of(model.objective)?;
    if model.objective_sense == ObjectiveSense::Maximize {
        goal = Poly::default().plus(goal, &minus);
    }
    let mut known: BTreeMap<usize, Poly> = BTreeMap::new();
    for &k in others {
        let c = &model.constraints[k];
        let p = of(c.body)?.plus(Poly::constant(exact(c.rhs)?), &minus);
        let mut inner = p.0.iter().filter(|t| t.0.iter().any(|t| smooth(t.0)));
        let (Some((m, w)), None) = (inner.next(), inner.next()) else {
            return None;
        };
        let &[(j, 1)] = &m[..] else { return None };
        let w = w.clone();
        // `w x + rest` is 0, or holds `x` on the side to which the objective draws it.
        let up = match c.sense {
            ConstraintSense::Eq => None,
            ConstraintSense::Le => Some(w.is_negative()),
            ConstraintSense::Ge => Some(w.is_positive()),
        };
        let drawn = |(m, a): (&Vec<(usize, u32)>, &Q)| {
            let apart = m.iter().all(|t| t.0 != j);
            apart || (m[..] == [(j, 1)] && Some(a.is_positive()) == up)
        };
        if up.is_some() && !goal.0.iter().all(drawn) {
            return None;
        }
        let mut rest = p;
        rest.0.remove(&vec![(j, 1)]);
        let rest = Poly::default().plus(rest, &(-w.recip()));
        if known.insert(j, rest).is_some() {
            return None;
        }
    }
    let (mut out, mut work) = (Poly::default(), 0);
    for (m, a) in goal.0 {
        let (own, rest): (Vec<_>, Vec<_>) = m.into_iter().partition(|t| smooth(t.0));
        let mut term = Poly::default();
        term.add(rest, a);
        for (j, power) in own {
            for _ in 0..power {
                term = term.times(known.get(&j)?, &mut work)?;
            }
        }
        for (m, a) in term.0 {
            // A 0/1 variable is its own square.
            out.add(m.into_iter().map(|t| (t.0, 1)).collect(), a);
        }
    }
    (out.0.keys().all(|m| m.len() <= 2)).then_some((out, known))
}

/// The greatest number that all are multiples of, or, with `true`, one so small that little is rounded off.
fn unit<'a>(all: impl Iterator<Item = &'a Q>) -> Option<(Q, bool)> {
    let all: BTreeSet<Q> = all.map(Signed::abs).collect();
    let most = all.last()?.clone();
    if most.is_zero() {
        return None;
    }
    let large = Q::from_integer(LARGE.into());
    let mut unit = Q::zero();
    for q in all {
        let below = unit.denom() * q.denom();
        let (a, b) = (unit.numer() * q.denom(), q.numer() * unit.denom());
        unit = Q::new(gcd(a, b), below);
        if &most / &unit > large {
            return Some((most / large, true));
        }
    }
    Some((unit, false))
}

/// A seed for numbers that are the same on every machine (xorshift).
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) % n.max(1) as u64) as usize
    }
}

/// The places of the best assignment that a walk over exchanges of two finds, which may not go back
/// for a while (Taillard 1991).
fn walk(of: &Problem, mut dice: Dice, work: usize, deadline: Option<Instant>) -> (i64, Vec<usize>) {
    let (n, nn) = (of.n, of.n * of.n);
    let cost = |i: usize, k: usize| {
        let a = i * n + k;
        of.line[a] + if of.there(a) { 0 } else { GONE }
    };
    let mut place: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        place.swap(i, dice.below(i + 1));
    }
    let whole = |place: &[usize]| {
        of.value(place)
            + (0..of.real)
                .filter(|&i| !of.there(i * n + place[i]))
                .count() as i64
                * GONE
    };
    let mut value = whole(&place);
    let mut best = (value, place.clone());
    let mut until = vec![0usize; nn];
    for step in 1..=(work / (n * nn)).min(STEPS * nn) {
        if step.is_multiple_of(64) && clock::over(deadline) {
            break;
        }
        let mut next: Option<(i64, usize, usize)> = None;
        for i in 0..of.real {
            for j in i + 1..n {
                let (p, q) = (place[i], place[j]);
                let (a, b, c, d) = (i * n + p, j * n + q, i * n + q, j * n + p);
                let mut by = cost(i, q) + cost(j, p) - cost(i, p) - cost(j, q);
                let rows = [a, b, c, d].map(|a| &of.pair[a * nn..a * nn + nn]);
                for m in 0..of.real {
                    let e = m * n + place[m];
                    by += rows[2][e] + rows[3][e] - rows[0][e] - rows[1][e];
                }
                // With `i` and `j` themselves it is another sum.
                for e in [a, b] {
                    by -= rows[2][e] + rows[3][e] - rows[0][e] - rows[1][e];
                }
                by += rows[2][d] - rows[0][b];
                let free = until[c].min(until[d]) < step || value + by < best.0;
                if free && next.is_none_or(|t| by < t.0) {
                    next = Some((by, i, j));
                }
            }
        }
        let Some((by, i, j)) = next else { continue };
        until[i * n + place[i]] = step + n + dice.below(n);
        until[j * n + place[j]] = step + n + dice.below(n);
        place.swap(i, j);
        value += by;
        if value < best.0 {
            best = (value, place.clone());
        }
    }
    best
}

/// `exp`, for eight numbers at a time. No other precision is needed than that of a guess.
#[inline(always)]
fn exp(x: f32) -> f32 {
    const ROUND: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 87.0);
    let k = x * std::f32::consts::LOG2_E + ROUND;
    let whole = k - ROUND;
    let r = (x - whole * 0.693_359_4) + whole * 2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r / 120.0))));
    p * f32::from_bits(k.to_bits().wrapping_sub(ROUND.to_bits()).wrapping_add(127) << 23)
}

/// The logarithm, for numbers above 1e-38.
#[inline(always)]
fn ln(x: f32) -> f32 {
    let bits = x.to_bits().wrapping_sub(0x3f35_04f3);
    let k = (bits as i32) >> 23;
    let m = f32::from_bits((bits & 0x007f_ffff).wrapping_add(0x3f35_04f3));
    let s = (m - 1.0) / (m + 1.0);
    let t = s * s;
    2.0 * s * (1.0 + t * (1.0 / 3.0 + t * (0.2 + t * (1.0 / 7.0 + t / 9.0))))
        + k as f32 * std::f32::consts::LN_2
}

/// Small assignment problems in whole numbers.
#[derive(Default)]
struct Small {
    /// Of each column: the least so far, its row, whether it is done, and the row before.
    least: Vec<W>,
    row: Vec<usize>,
    done: Vec<bool>,
    from: Vec<usize>,
    /// The column of each row, and the rows without one.
    column: Vec<usize>,
    free: Vec<usize>,
}

impl Small {
    /// Costs `c` of `n` by `n` become what is left after the value: 0 or more, and 0 on an assignment.
    /// `None` without an assignment. The value and the rest together are at most the cost of any.
    #[inline(always)]
    fn solve(&mut self, c: &mut [W], n: usize) -> Option<i64> {
        let mut value = 0i64;
        for row in c.chunks_exact_mut(n) {
            let least = row.iter().fold(NEVER, |a, &b| a.min(b));
            if least >= HALF {
                return None;
            }
            value += i64::from(least);
            for e in row.iter_mut() {
                *e = if *e >= HALF {
                    NEVER
                } else {
                    (*e - least).min(CAP)
                };
            }
        }
        self.least.clear();
        self.least.resize(n, NEVER);
        for row in c.chunks_exact(n) {
            self.least
                .iter_mut()
                .zip(row)
                .for_each(|(a, &b)| *a = (*a).min(b));
        }
        if self.least.iter().any(|&l| l >= HALF) {
            return None;
        }
        if self.least.iter().any(|&l| l > 0) {
            value += self.least.iter().map(|&l| i64::from(l)).sum::<i64>();
            for row in c.chunks_exact_mut(n) {
                for (e, &l) in row.iter_mut().zip(&self.least) {
                    *e = if *e >= HALF { NEVER } else { *e - l };
                }
            }
        }
        self.row.clear();
        self.row.resize(n, usize::MAX);
        self.column.clear();
        self.column.resize(n, usize::MAX);
        self.free.clear();
        for (i, row) in c.chunks_exact(n).enumerate() {
            match (0..n).find(|&k| row[k] == 0 && self.row[k] == usize::MAX) {
                Some(k) => (self.row[k], self.column[i]) = (i, k),
                None => self.free.push(i),
            }
        }
        for t in 0..self.free.len() {
            let start = self.free[t];
            self.least.clear();
            self.least.extend_from_slice(&c[start * n..start * n + n]);
            self.from.clear();
            self.from.resize(n, start);
            self.done.clear();
            self.done.resize(n, false);
            let (end, far) = loop {
                let (mut at, mut far) = (usize::MAX, W::MAX);
                for k in 0..n {
                    if !self.done[k] && self.least[k] < far {
                        (at, far) = (k, self.least[k]);
                    }
                }
                if far >= HALF {
                    return None;
                }
                if far >= CAP {
                    // It costs more than there is room for, and that is enough to know.
                    c.iter_mut()
                        .for_each(|e| *e = if *e >= HALF { NEVER } else { 0 });
                    return Some(value + i64::from(far));
                }
                self.done[at] = true;
                let i = self.row[at];
                if i == usize::MAX {
                    break (at, far);
                }
                for (k, &e) in c[i * n..i * n + n].iter().enumerate() {
                    let way = e + far;
                    if !self.done[k] && way < self.least[k] {
                        (self.least[k], self.from[k]) = (way, i);
                    }
                }
            };
            value += i64::from(far);
            if far > 0 {
                let less = |row: &mut [W], by: W| {
                    for e in row {
                        *e = if *e >= HALF { NEVER } else { *e - by };
                    }
                };
                less(&mut c[start * n..start * n + n], far);
                for k in (0..n).filter(|&k| self.done[k] && k != end) {
                    let by = far - self.least[k];
                    if by > 0 {
                        let i = self.row[k];
                        less(&mut c[i * n..i * n + n], by);
                    }
                }
                for k in (0..n).filter(|&k| self.done[k] && k != end) {
                    let by = far - self.least[k];
                    if by > 0 {
                        for e in c[k..].iter_mut().step_by(n) {
                            *e = if *e >= HALF {
                                NEVER
                            } else {
                                (*e + by).min(CAP)
                            };
                        }
                    }
                }
            }
            let mut k = end;
            loop {
                let i = self.from[k];
                self.row[k] = i;
                let before = std::mem::replace(&mut self.column[i], k);
                if i == start {
                    break;
                }
                k = before;
            }
        }
        Some(value)
    }
}

/// What is left to assign: some things and as many places.
#[derive(Clone)]
struct Node {
    n: usize,
    things: Vec<usize>,
    places: Vec<usize>,
    given: Vec<(usize, usize)>,
    /// What every assignment costs at least.
    bound: i64,
    /// What a choice costs besides, and a pair of choices in the half of each.
    line: Vec<W>,
    half: Vec<W>,
}

/// Room for one thread.
#[derive(Default)]
struct Bench {
    small: Small,
    part: Vec<W>,
    x: Vec<f32>,
    lead: Vec<f32>,
    /// Logarithms of the factors of the rows and columns.
    rows: Vec<f32>,
    columns: Vec<f32>,
    sum: Vec<f32>,
}

impl Node {
    /// Take the value of each small problem to its choice, and that of the whole to the bound. `false` if
    /// nothing at or below `top` is left.
    #[inline(always)]
    fn take(&mut self, top: i64, on: &mut Bench) -> bool {
        let (n, nn) = (self.n, self.n * self.n);
        for a in 0..nn {
            if self.line[a] >= HALF || n == 1 {
                continue;
            }
            let (i, k) = (a / n, a % n);
            let own = &mut self.half[a * nn..a * nn + nn];
            on.part.clear();
            for (j, row) in own.chunks_exact(n).enumerate() {
                if j != i {
                    on.part.extend_from_slice(&row[..k]);
                    on.part.extend_from_slice(&row[k + 1..]);
                }
            }
            let Some(value) = on.small.solve(&mut on.part, n - 1) else {
                self.forbid(a);
                continue;
            };
            self.line[a] = (i64::from(self.line[a]) + value).min(i64::from(CAP)) as W;
            let rows = (0..n).filter(|&j| j != i);
            for (j, from) in rows.zip(on.part.chunks_exact(n - 1)) {
                let row = &mut own[j * n..j * n + n];
                row[..k].copy_from_slice(&from[..k]);
                row[k + 1..].copy_from_slice(&from[k..]);
            }
        }
        let Some(value) = on.small.solve(&mut self.line, n) else {
            return false;
        };
        self.bound += value;
        if self.bound > top {
            return false;
        }
        let room = (top - self.bound).min(i64::from(CAP) - 1) as W;
        for a in 0..nn {
            if self.line[a] < HALF && self.line[a] > room {
                self.forbid(a);
            }
        }
        for a in 0..nn {
            let own = self.line[a];
            if own >= HALF {
                continue;
            }
            for b in 0..a {
                let both = self.half[a * nn + b] + self.half[b * nn + a];
                if both < HALF && self.line[b] < HALF && both > room - own - self.line[b] {
                    (self.half[a * nn + b], self.half[b * nn + a]) = (NEVER, NEVER);
                }
            }
        }
        true
    }

    fn forbid(&mut self, a: usize) {
        let nn = self.n * self.n;
        self.line[a] = NEVER;
        self.half[a * nn..a * nn + nn].fill(NEVER);
        (0..nn).for_each(|b| self.half[b * nn + a] = NEVER);
    }

    /// Split the cost of each pair as the relaxation with entropy of weight `t` has it after `rounds`
    /// projections.
    #[inline(always)]
    fn split(&mut self, t: f32, rounds: usize, on: &mut Bench) {
        let (n, nn) = (self.n, self.n * self.n);
        let by = -1.0 / t;
        let weigh = |w: W| if w >= HALF { 0.0 } else { exp(w as f32 * by) };
        on.x.clear();
        on.x.extend(self.half.iter().map(|&w| weigh(w)));
        on.lead.clear();
        on.lead.extend(self.line.iter().map(|&w| weigh(w)));
        for a in 0..nn {
            let own = &mut on.x[a * nn..a * nn + nn];
            own[a / n * n..a / n * n + n].fill(0.0);
            own[a % n..].iter_mut().step_by(n).for_each(|e| *e = 0.0);
        }
        for to in [&mut on.rows, &mut on.columns] {
            to.clear();
            to.resize(nn * n, 0.0);
        }
        on.sum.clear();
        on.sum.resize(2 * n, 0.0);
        let part = 1.0 / n as f32;
        for _ in 0..rounds {
            for a in 0..nn {
                for b in 0..a {
                    let both = (on.x[a * nn + b] * on.x[b * nn + a]).sqrt();
                    (on.x[a * nn + b], on.x[b * nn + a]) = (both, both);
                }
            }
            for a in (0..nn).filter(|&a| self.line[a] < HALF) {
                let (i, k) = (a / n, a % n);
                let own = &mut on.x[a * nn..a * nn + nn];
                let (sum, log) = on.sum.split_at_mut(n);
                let mut lead = ln(on.lead[a].max(1e-37));
                for (s, row) in sum.iter_mut().zip(own.chunks_exact(n)) {
                    *s = row.iter().sum();
                }
                sum[i] = 1.0;
                log.iter_mut()
                    .zip(&*sum)
                    .for_each(|(l, s)| *l = ln(s.max(1e-37)));
                lead = (lead + log.iter().sum::<f32>()) * part;
                log[i] = lead;
                for (to, l) in on.rows[a * n..a * n + n].iter_mut().zip(&mut *log) {
                    *l = lead - *l;
                    *to += *l;
                }
                log.iter_mut().for_each(|l| *l = exp(*l));
                for (row, l) in own.chunks_exact_mut(n).zip(&*log) {
                    row.iter_mut().for_each(|e| *e *= l);
                }
                sum.fill(0.0);
                for row in own.chunks_exact(n) {
                    sum.iter_mut().zip(row).for_each(|(s, e)| *s += e);
                }
                sum[k] = 1.0;
                log.iter_mut()
                    .zip(&*sum)
                    .for_each(|(l, s)| *l = ln(s.max(1e-37)));
                lead = (lead + log.iter().sum::<f32>()) * part;
                log[k] = lead;
                for (to, l) in on.columns[a * n..a * n + n].iter_mut().zip(&mut *log) {
                    *l = lead - *l;
                    *to += *l;
                }
                log.iter_mut().for_each(|l| *l = exp(*l));
                for row in own.chunks_exact_mut(n) {
                    row.iter_mut().zip(&*log).for_each(|(e, l)| *e *= l);
                }
                on.lead[a] = exp(lead);
            }
            for row in on.lead.chunks_exact_mut(n) {
                let sum = row.iter().sum::<f32>().max(1e-37);
                row.iter_mut().for_each(|e| *e /= sum);
            }
            for k in 0..n {
                let sum: f32 = on.lead[k..].iter().step_by(n).sum();
                let sum = sum.max(1e-37);
                on.lead[k..].iter_mut().step_by(n).for_each(|e| *e /= sum);
            }
        }
        // The costs of the halves that have these factors.
        for a in 0..nn {
            let own = on.x[a * nn..a * nn + nn].chunks_exact_mut(n);
            for (row, r) in own.zip(&on.rows[a * n..a * n + n]) {
                for (e, c) in row.iter_mut().zip(&on.columns[a * n..a * n + n]) {
                    *e = t * (r + c - ln(e.max(1e-37)));
                }
            }
        }
        for a in 0..nn {
            for b in 0..a {
                let (p, q) = (self.half[a * nn + b], self.half[b * nn + a]);
                if p >= HALF || q >= HALF {
                    (self.half[a * nn + b], self.half[b * nn + a]) = (NEVER, NEVER);
                    continue;
                }
                let both = p + q;
                let own = 0.5 * (both as f32 + on.x[a * nn + b] - on.x[b * nn + a]);
                let own = own.clamp(-BELOW, both as f32 + BELOW) as W;
                self.half[a * nn + b] = own.min(CAP);
                self.half[b * nn + a] = (both - own).min(CAP);
            }
        }
    }

    /// Improve the bound as long as it is worth it. `false` if nothing at or below `top` is left.
    #[inline(always)]
    fn improve(&mut self, top: i64, on: &mut Bench) -> bool {
        if !self.take(top, on) {
            return false;
        }
        for _ in 0..TIMES {
            let missing = (top - self.bound) as f64 + 1.0;
            let was = self.bound;
            self.split(
                (missing / (self.n * self.n) as f64).max(1.0) as f32,
                FEW,
                on,
            );
            if !self.take(top, on) {
                return false;
            }
            if ((self.bound - was) as f64) < WORTH * (top - self.bound) as f64 {
                break;
            }
        }
        true
    }
}

impl Node {
    fn child(&self, a: usize) -> Node {
        let (n, nn) = (self.n, self.n * self.n);
        let (i, k) = (a / n, a % n);
        let kept = || (0..nn).filter(move |b| b / n != i && b % n != k);
        let sum = |parts: [W; 3]| match parts.iter().any(|&w| w >= HALF) {
            true => NEVER,
            false => parts
                .iter()
                .map(|&w| i64::from(w))
                .sum::<i64>()
                .min(i64::from(CAP)) as W,
        };
        let line =
            kept().map(|b| sum([self.line[b], self.half[a * nn + b], self.half[b * nn + a]]));
        let mut half = Vec::with_capacity((n - 1).pow(4));
        for b in kept() {
            for (j, row) in self.half[b * nn..b * nn + nn].chunks_exact(n).enumerate() {
                if j != i {
                    half.extend_from_slice(&row[..k]);
                    half.extend_from_slice(&row[k + 1..]);
                }
            }
        }
        let (mut things, mut places) = (self.things.clone(), self.places.clone());
        let mut given = self.given.clone();
        given.push((things.remove(i), places.remove(k)));
        Node {
            n: n - 1,
            bound: self.bound + i64::from(self.line[a]),
            line: line.collect(),
            half,
            things,
            places,
            given,
        }
    }

    /// The choices for one thing, or for one place, of which one has to be: the fewest, and of those with
    /// as many the ones that cost most. The cheapest is last.
    fn ways(&self, real: usize) -> Vec<usize> {
        let n = self.n;
        let none = self.things.iter().position(|&i| i >= real);
        let things = (0..n).filter(|&i| self.things[i] < real);
        let of_thing = things.map(|i| (i * n..i * n + n).collect::<Vec<usize>>());
        // Of the things that stand for nothing one is as good as another.
        let of_place = (0..n).map(|k| {
            let all = (0..n).filter(|&i| self.things[i] < real || Some(i) == none);
            all.map(|i| i * n + k).collect()
        });
        let mut best: Option<((usize, i64), Vec<usize>)> = None;
        for mut ways in of_thing.chain(of_place) {
            ways.retain(|&a| self.line[a] < HALF);
            let cost: i64 = ways.iter().map(|&a| i64::from(self.line[a])).sum();
            let key = (ways.len(), -cost);
            if best.as_ref().is_none_or(|b| key < b.0) {
                best = Some((key, ways));
            }
        }
        let mut ways = best.map_or(Vec::new(), |b| b.1);
        ways.sort_by_key(|&a| std::cmp::Reverse((self.line[a], a)));
        ways
    }
}

/// A node, and its children that are still to be looked at.
#[derive(Clone)]
struct Frame {
    node: Node,
    ways: Vec<usize>,
    /// A bound that it has from above. Its own may be lower.
    low: i64,
}

/// A part of the tree: the nodes on the way down to where the search of it is.
#[derive(Clone, Default)]
struct Part(Vec<Frame>);

impl Part {
    /// What all that is open here costs at least.
    fn low(&self) -> i64 {
        let of = |f: &Frame| {
            let least = f.ways.iter().map(|&a| i64::from(f.node.line[a])).min()?;
            Some((f.node.bound + least).max(f.low))
        };
        self.0.iter().filter_map(of).min().unwrap_or(i64::MAX)
    }

    /// Half of what is open at its first node, if there is more than one child.
    fn halved(&mut self) -> Option<Part> {
        if self.0.len() > 1 {
            let rest = self.0.split_off(1);
            return Some(Part(std::mem::replace(&mut self.0, rest)));
        }
        let first = self.0.first_mut().filter(|f| f.ways.len() > 1)?;
        let ways = first.ways.split_off(first.ways.len() / 2);
        Some(Part(vec![Frame {
            node: first.node.clone(),
            ways,
            low: first.low,
        }]))
    }

    /// Search until `most` nodes were looked at, for assignments that cost at most `top`. The best one.
    #[inline(always)]
    fn run(
        &mut self,
        of: &Problem,
        top: i64,
        most: usize,
        on: &mut Bench,
        deadline: Option<Instant>,
    ) -> (usize, Option<(i64, Vec<usize>)>) {
        let (mut nodes, mut best) = (0, None::<(i64, Vec<usize>)>);
        while nodes < most && !(clock::over(deadline) || clock::raised()) {
            let Some(frame) = self.0.last_mut() else {
                break;
            };
            let Some(a) = frame.ways.pop() else {
                self.0.pop();
                continue;
            };
            let mut child = frame.node.child(a);
            let low = child.bound.max(frame.low);
            nodes += 1;
            if child.bound > top {
                continue;
            }
            if child.things.iter().all(|&i| i >= of.real) {
                let mut place = vec![usize::MAX; of.n];
                child.given.iter().for_each(|&(i, k)| place[i] = k);
                let value = of.value(&place);
                if best.as_ref().is_none_or(|b| value < b.0) {
                    best = Some((value, place));
                }
            } else if child.improve(top, on) {
                let ways = child.ways(of.real);
                self.0.push(Frame {
                    low: low.max(child.bound),
                    node: child,
                    ways,
                });
            }
        }
        while self.0.last().is_some_and(|f| f.ways.is_empty()) {
            self.0.pop();
        }
        (nodes, best)
    }
}

/// The same operations in the same order, more at a time, so the same numbers.
#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn run(
        part: &mut Part,
        of: &Problem,
        top: i64,
        most: usize,
        on: &mut Bench,
        deadline: Option<Instant>,
    ) -> (usize, Option<(i64, Vec<usize>)>) {
        part.run(of, top, most, on, deadline)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn root(node: &mut Node, t: f32, top: i64, on: &mut Bench) -> bool {
        node.split(t, ROUNDS, on);
        node.take(top, on)
    }
}

/// A double at or below `v`.
fn below(v: &Q) -> f64 {
    let out = near(v);
    if exact(out).as_ref() == Some(v) {
        return out;
    }
    out - 4.0 * U * out.abs()
}

fn run(
    part: &mut Part,
    of: &Problem,
    top: i64,
    most: usize,
    on: &mut Bench,
    deadline: Option<Instant>,
) -> (usize, Option<(i64, Vec<usize>)>) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has what the function is compiled for.
        return unsafe { wide::run(part, of, top, most, on, deadline) };
    }
    part.run(of, top, most, on, deadline)
}

fn root(node: &mut Node, t: f32, top: i64, on: &mut Bench) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: as above.
        return unsafe { wide::root(node, t, top, on) };
    }
    node.split(t, ROUNDS, on);
    node.take(top, on)
}

/// The costs as read, and those of the tree: `floor(cost times / over)`.
struct Scale {
    times: i64,
    over: i64,
}

impl Scale {
    fn of(size: i64) -> Self {
        let size = size.max(1);
        if size <= TOP / 2 {
            return Scale {
                times: TOP / size,
                over: 1,
            };
        }
        Scale {
            times: 1,
            over: (size + TOP - 1) / TOP,
        }
    }

    fn down(&self, cost: i64) -> i64 {
        let wide = i128::from(cost) * i128::from(self.times);
        wide.div_euclid(i128::from(self.over)) as i64
    }

    /// The least cost as read of what costs at least `w` in the tree.
    fn up(&self, w: i64) -> i64 {
        let wide = i128::from(w) * i128::from(self.over);
        -((-wide).div_euclid(i128::from(self.times))) as i64
    }
}

/// Solve `model` if it is such a problem. What is not closed in time comes back with its bound.
pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.assignments || hooked {
        return None;
    }
    let started = Instant::now();
    let reading = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let of = Problem::of(model, reading.and_then(|t| started.checked_add(t)))?;
    let limit = opts.time_limit.map(clock::budget);
    let deadline = limit.and_then(|t| started.checked_add(t));
    let threads = if threads_available() {
        opts.tree_threads()
    } else {
        1
    };
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let mut check = PointCheck::new(model).ok()?;
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);

    let mut dice = Dice(0x2545_F491_4F6C_DD1D);
    let seeds: Vec<u64> = (0..WALKS).map(|_| 1 + dice.below(1 << 40) as u64).collect();
    let walks = spread(threads, WALKS, |k, _: &mut ()| {
        walk(&of, Dice(seeds[k]), LOOK / WALKS, deadline)
    });
    let mut best = walks.into_iter().min()?;
    let mut offer = |place: &[usize], out: &mut Solution| -> Option<()> {
        let p = check.check(&of.point(model.n_vars, place)?).ok()?;
        if out.objective.is_none_or(|v| sign * p.objective < sign * v) {
            (out.x, out.objective) = (Some(p.x), Some(p.objective));
            out.solutions += 1;
        }
        Some(())
    };
    offer(&best.1, &mut out)?;

    // What costs more than this, as read, is no better, or not by more than the gap.
    let most = |best: i64, out: &Solution| -> Option<i64> {
        let v = sign * out.objective?;
        let room = 0.5 * opts.abs_gap.max(opts.rel_gap * v.abs());
        let least = (exact(v - room)? - &of.number) / &of.unit;
        let most = least.ceil().to_integer().to_i64()? - 1;
        Some(if of.rounded { most } else { most.min(best - 1) })
    };
    let mut top = most(best.0, &out)?;
    let scale = Scale::of(best.0);
    let (n, nn) = (of.n, of.n * of.n);
    let down = |w: i64, there: bool| match there {
        true => scale.down(w).min(i64::from(CAP)) as W,
        false => NEVER,
    };
    let mut node = Node {
        n,
        things: (0..n).collect(),
        places: (0..n).collect(),
        given: Vec::new(),
        bound: 0,
        line: (0..nn).map(|a| down(of.line[a], of.there(a))).collect(),
        half: vec![NEVER; nn * nn],
    };
    for a in 0..nn {
        for b in (0..a).filter(|b| b / n != a / n && b % n != a % n) {
            let both = down(of.pair[a * nn + b], of.there(a) && of.there(b));
            if both < HALF {
                node.half[a * nn + b] = both / 2;
                node.half[b * nn + a] = both - both / 2;
            }
        }
    }
    let on = &mut Bench::default();
    let mut left = node.take(scale.down(top), on);
    for k in 0..SETS {
        if !left || clock::over(deadline) || clock::raised() {
            break;
        }
        let t = scale.down(top) as f64 / (4 * nn) as f64 * COOL.powi(k as i32);
        left = root(&mut node, t.max(1.0) as f32, scale.down(top), on);
    }
    let real = |whole: i64| sign * near(&of.cost(whole));
    if let Some(log) = &opts.log {
        log.line(&format!(
            "{} things at {} places: objective {:.9e}, bound {:.9e} from {} assignment problems",
            of.real,
            n,
            out.objective.unwrap_or(f64::NAN),
            real(scale.up(node.bound).min(top + 1)),
            nn + 1,
        ));
    }
    let mut parts = Vec::new();
    if left {
        let ways = node.ways(of.real);
        parts.push(Part(vec![Frame {
            low: node.bound,
            node,
            ways,
        }]));
    }
    let (mut nodes, mut said) = (1, Instant::now());
    // The least cost of an assignment that is no point of the model, by what was left out of it.
    let mut refused = i64::MAX;
    let most_parts = (HELD / n.pow(5)).clamp(8, PARTS);
    while !parts.is_empty() && nodes < opts.max_nodes && !(clock::over(deadline) || clock::raised())
    {
        // The parts that are open at the top give the largest halves.
        let mut k = 0;
        while parts.len() < most_parts && k < parts.len() {
            match parts[k].halved() {
                Some(half) => parts.push(half),
                None => k += 1,
            }
        }
        parts.sort_by_key(Part::low);
        let limit = scale.down(top);
        let jobs: Vec<Mutex<Part>> = (parts
            .drain(..most_parts.min(parts.len()).min(opts.max_nodes - nodes)))
        .map(Mutex::new)
        .collect();
        let each = NODES.min((opts.max_nodes - nodes) / jobs.len());
        let found = spread(threads, jobs.len(), |k, on: &mut Bench| {
            let mut part = jobs[k].lock().ok()?;
            Some(run(&mut part, &of, limit, each, on, deadline))
        });
        for (did, better) in found.into_iter().flatten() {
            nodes += did;
            if let Some(better) = better.filter(|b| b.0 < best.0) {
                if offer(&better.1, &mut out).is_none() {
                    refused = refused.min(better.0);
                    continue;
                }
                best = better;
                top = top.min(most(best.0, &out)?);
            }
        }
        let limit = scale.down(top);
        for job in jobs {
            let mut part = job.into_inner().ok()?;
            for f in &mut part.0 {
                f.ways
                    .retain(|&a| f.node.bound + i64::from(f.node.line[a]) <= limit);
            }
            part.0.retain(|f| !f.ways.is_empty());
            if !part.0.is_empty() {
                parts.push(part);
            }
        }
        if let Some(log) = opts
            .log
            .as_ref()
            .filter(|_| said.elapsed().as_secs_f64() > LINE)
        {
            said = Instant::now();
            let low = parts.iter().map(Part::low).min().unwrap_or(i64::MAX);
            log.line(&format!(
                "{nodes} nodes: objective {:.9e}, bound {:.9e}, {} parts",
                out.objective.unwrap_or(f64::NAN),
                real(scale.up(low.min(limit + 1)).min(top + 1)),
                parts.len(),
            ));
        }
    }
    out.nodes = nodes;
    let low = parts.iter().map(Part::low).min();
    let bound = low.map_or(top + 1, |low| scale.up(low).min(top + 1));
    let bound = bound.min(refused);
    let bound = below(&of.cost(bound));
    let v = out.objective?;
    out.bound = Some(sign * bound.min(sign * v));
    if gap_closed(v, out.bound?, opts) {
        out.status = SolveStatus::Optimal;
    }
    Some(out)
}

#[cfg(test)]
#[path = "assignments_tests.rs"]
mod tests;
