//! Networks of stirred tanks, by what a row of as many tanks could make at best.
//!
//! In such a model streams mix, and react in tanks. A place with the composition `c` has
//!
//! ```text
//! N c = sum_e f_e c_e + sum_s F_s k_s + V r(c),     N = sum_e f_e + sum_s F_s
//! ```
//!
//! with flows `f_e` from other places, whose compositions are `c_e`, flows `F_s` of supplies `k_s`,
//! and a volume `V` if it is a tank. Any place may send to any other, back to one before it as well.
//! A relaxation takes each product of a flow and a composition alone, and then a flow that goes round
//! and round makes anything of anything. But the whole has little freedom.
//!
//! *What is used.* A number `s` of the composition, such as the amount of a reactant, that the reaction
//! only lowers, at a rate `rho(s) >= 0` of `s` alone; and the number `y` to be made, with the rate
//! `p(s) - q(s) y - w(s) y^2`. The points `(s, y)` of all places and supplies have an upper concave
//! hull `H`. Its corners are supplies or tanks: a mixer is between what it is made of. Take the corner
//! `v` of a tank, with `s = a`. What goes into it is between the points of the network, so it lies at
//! some `s' >= a` and not above `H(s')`. To the right of `a`, `H` is made by the corners there and by `v`
//! itself, and what the tank gets of itself does not change it: it only asks for less volume. So
//!
//! ```text
//! y_v <= F(a; s', H'(s')),     H' the hull of the corners to the right of v,
//! ```
//!
//! where `F(a; s', y')` is what a tank makes of `(s', y')` when it takes `s'` down to `a`. It grows with
//! `y'`. Hence with `T` tanks, from the right to the left, all corners are below `U_T`, where
//!
//! ```text
//! U_0 = hull of the supplies,   U_(k+1) = hull(U_k, max over s' of F(.; s', U_k(s'))).
//! ```
//!
//! That is `T` steps of a function of one variable, for every network there can be. The known bound of
//! this kind, the attainable region (Glasser, Hildebrandt and Crowe 1987), is for any number of tanks;
//! for a few of them it is not the best one, and the gap would stay open.
//!
//! *Time as `s`.* Where a row limits the sum of the volumes, the time that what is at a place has spent
//! in tanks is a number like these: it grows by 1 for each unit of `V / N`, whatever reacts. The product
//! has the sum of all volumes over its flow. So `s` is that time, negated.
//!
//! *Numbers that do not change.* A weighted sum of the composition that no reaction moves, as the total
//! of the atoms of an element, has the value of the supplies everywhere. It takes a component out of the
//! rates.
//!
//! *What is proved here and what is computed.* That the model is such a network is read off its rows
//! in rational numbers: the mixing, the balances `N = ...` from its linear equations, and that no place
//! sends more than it gets. `U_k` is kept as its values at some points, each rounded up by what a line
//! between two of them can miss ([`Curve::cell`]).

use crate::poly::{exact, Poly};
use crate::{Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::spatial_solve::SolveMethod;
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarInfo, VarType};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet};

/// Most columns and rows of a model that is read.
const COLUMNS: usize = 5_000;
/// Most tanks, and the highest power of `s` in a rate.
const TANKS: usize = 50;
const POWER: usize = 8;
/// Points of a curve, until twice as many gain no more than this part of the gap.
const POINTS: [usize; 5] = [200, 400, 800, 1600, 3200];
const WORTH: f64 = 0.05;
/// The range of the time is this many times what the product can have.
const TIMES: f64 = 4.0;
/// Part of the time for this.
const SHARE: u32 = 3;

type Q = BigRational;

pub(crate) fn column(j: usize) -> Poly {
    Poly::line(j, Q::one(), Q::zero())
}

/// `p` with `of` in the place of column `j`.
pub(crate) fn put(p: &Poly, j: usize, of: &Poly, work: &mut usize) -> Option<Poly> {
    let mut out = Poly::default();
    for (m, a) in &p.0 {
        let Some(&(_, power)) = m.iter().find(|t| t.0 == j) else {
            out.add(m.clone(), a.clone());
            continue;
        };
        let rest: Vec<(usize, u32)> = m.iter().filter(|t| t.0 != j).copied().collect();
        let mut term = Poly::default();
        term.add(rest, a.clone());
        for _ in 0..power {
            term = term.times(of, work)?;
        }
        out = out.plus(term, &Q::one());
    }
    Some(out)
}

pub(crate) fn is_linear(p: &Poly) -> bool {
    p.0.keys().all(|m| matches!(m[..], [] | [(_, 1)]))
}

/// Linear equations, each solved for a column that no other one has.
#[derive(Default)]
struct Equal(BTreeMap<usize, Poly>);

impl Equal {
    /// `p`, as the equations have it.
    fn reduced(&self, p: &Poly) -> Poly {
        let mut out = Poly::default();
        for (m, a) in &p.0 {
            match m[..] {
                [(j, 1)] if self.0.contains_key(&j) => out = out.plus(self.0[&j].clone(), a),
                _ => out.add(m.clone(), a.clone()),
            }
        }
        out
    }

    /// Takes `p = 0` in.
    fn with(&mut self, p: &Poly) {
        let mut p = self.reduced(p);
        let Some(j) = p.0.keys().find_map(|m| m.first().map(|t| t.0)) else {
            return;
        };
        let a = p.0.remove(&vec![(j, 1)]).expect("it is there");
        let of = Poly::default().plus(p, &(-Q::one() / a));
        for row in self.0.values_mut() {
            if let Some(b) = row.0.remove(&vec![(j, 1)]) {
                *row = std::mem::take(row).plus(of.clone(), &b);
            }
        }
        self.0.insert(j, of);
    }
}

/// The equation of one number of the composition of a place.
struct Line {
    /// The column of the number there.
    own: usize,
    /// `N`, divided by its first factor.
    total: Poly,
    /// For each flow from another place, its factor and the column of the number there.
    from: BTreeMap<usize, (Q, usize)>,
    /// For each flow of a supply, its number.
    supply: BTreeMap<usize, Q>,
    /// For each volume, the rate.
    rate: BTreeMap<usize, Poly>,
}

/// A place of a network, with its numbers by component.
struct Place {
    total: Poly,
    from: BTreeMap<usize, Q>,
    lines: BTreeMap<usize, Line>,
}

/// What the model is about.
struct Network {
    /// Compositions of the supplies.
    supplies: Vec<Vec<Q>>,
    /// The rates of a tank for each component, in the components.
    rates: Vec<Poly>,
    tanks: usize,
    /// `y` and what is added to it for the objective, which is to be the greatest.
    make: Vec<Q>,
    number: Q,
    /// Ends of each component over all places.
    ends: Vec<(f64, f64)>,
    /// The most time that the product can have spent in tanks.
    time: Option<Q>,
}

/// The rows of a model.
#[derive(Clone)]
struct Rows {
    /// To be made the greatest.
    objective: Poly,
    /// Each 0, and each at most 0.
    equal: Vec<Poly>,
    less: Vec<Poly>,
}

impl Rows {
    fn of(model: &ModelRepr) -> Option<Rows> {
        let minus = -Q::one();
        let read = |id| Poly::of(model, id, &column);
        let mut out = Rows {
            objective: read(model.objective)?,
            equal: Vec::new(),
            less: Vec::new(),
        };
        if model.objective_sense == ObjectiveSense::Minimize {
            out.objective = Poly::default().plus(out.objective, &minus);
        }
        for c in &model.constraints {
            // A row that is left out makes the bound no better.
            let Some(p) = read(c.body) else { continue };
            let p = p.plus(Poly::constant(exact(c.rhs)?), &minus);
            match c.sense {
                ConstraintSense::Eq => out.equal.push(p),
                ConstraintSense::Le => out.less.push(p),
                ConstraintSense::Ge => out.less.push(Poly::default().plus(p, &minus)),
            }
        }
        Some(out)
    }

    /// Puts in what the objective is, where it is one column that an equation gives.
    fn with_objective(&mut self, work: &mut usize) -> Option<()> {
        loop {
            let mut terms = self.objective.0.keys().filter(|m| !m.is_empty());
            let (Some(&[(j, 1)]), None) = (terms.next().map(|m| &m[..]), terms.next()) else {
                return Some(());
            };
            let all = self.equal.iter().filter(|p| has(p, j)).count();
            let row = self.equal.iter().position(|p| has(p, j) && is_linear(p));
            let (1, Some(i), false) = (all, row, self.less.iter().any(|p| has(p, j))) else {
                return Some(());
            };
            let row = self.equal.swap_remove(i);
            self.objective = put(&self.objective, j, &solved(row, j)?, work)?;
        }
    }

    /// Puts in what columns are defined as that stand alone in one row, by a term of its own, and
    /// else in products, such as a rate of reaction. `which` has the rows that define one.
    fn with_rates(&mut self, which: impl Fn(&Poly) -> bool, work: &mut usize) -> Option<()> {
        loop {
            // In how many rows each column stands alone, and in how many terms with others.
            let mut alone: BTreeMap<usize, usize> = BTreeMap::new();
            let mut joined: BTreeMap<usize, usize> = BTreeMap::new();
            let all = self.equal.iter().chain(&self.less).chain([&self.objective]);
            for m in all.flat_map(|p| p.0.keys()) {
                match m[..] {
                    [(j, 1)] => *alone.entry(j).or_default() += 1,
                    _ => m.iter().for_each(|t| *joined.entry(t.0).or_default() += 1),
                }
            }
            let pick = |p: &Poly| -> Option<usize> {
                if p.0.contains_key(&Vec::new()) || !which(p) {
                    return None;
                }
                let free = p.0.keys().filter_map(|m| match m[..] {
                    [(j, 1)] if alone[&j] == 1 && joined.contains_key(&j) => Some(j),
                    _ => None,
                });
                let once =
                    |j: &usize| p.0.keys().filter(|m| m.iter().any(|t| t.0 == *j)).count() == 1;
                free.filter(once).min_by_key(|j| (joined[j], *j))
            };
            let found = (self.equal.iter().enumerate()).find_map(|(i, p)| Some((i, pick(p)?)));
            let Some((i, j)) = found else { return Some(()) };
            let of = solved(self.equal.remove(i), j)?;
            for p in self.equal.iter_mut().chain(&mut self.less) {
                if has(p, j) {
                    *p = put(p, j, &of, work)?;
                }
            }
        }
    }

    fn curved(&self) -> Vec<&Poly> {
        self.equal.iter().filter(|p| !is_linear(p)).collect()
    }
}

pub(crate) fn has(p: &Poly, j: usize) -> bool {
    p.0.keys().any(|m| m.iter().any(|t| t.0 == j))
}

/// What `row = 0` says that column `j` is, which stands alone in it.
pub(crate) fn solved(mut row: Poly, j: usize) -> Option<Poly> {
    let a = row.0.remove(&vec![(j, 1)])?;
    Some(Poly::default().plus(row, &(-Q::one() / a)))
}

/// Sets of columns that are joined.
struct Joined(Vec<usize>);

impl Joined {
    fn new(n: usize) -> Self {
        Joined((0..n).collect())
    }
    fn of(&mut self, mut j: usize) -> usize {
        while self.0[j] != j {
            self.0[j] = self.0[self.0[j]];
            j = self.0[j];
        }
        j
    }
    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.of(a), self.of(b));
        self.0[a.max(b)] = a.min(b);
    }
}

/// Which columns are on one side and which on the other, where a product of two has one of each and a
/// linear equation has all on one.
struct Sides {
    /// The group of each column, and its side there. What is in no equation has none.
    of: Vec<Option<(usize, bool)>>,
    /// The group with the most columns.
    main: usize,
}

impl Sides {
    fn new(rows: &[Poly], n: usize) -> Option<Sides> {
        let mut near: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n];
        let mut join = |i: usize, j: usize, other: bool| {
            near[i].push((j, other));
            near[j].push((i, other));
        };
        for p in rows {
            if is_linear(p) {
                let all: Vec<usize> = p.0.keys().flatten().map(|t| t.0).collect();
                all.windows(2).for_each(|w| join(w[0], w[1], false));
            } else {
                for m in p.0.keys() {
                    if let [(i, 1), (j, 1)] = m[..] {
                        join(i, j, true);
                    }
                }
            }
        }
        let mut of: Vec<Option<(usize, bool)>> = vec![None; n];
        let (mut group, mut main) = (0, (0, 0));
        for first in 0..n {
            if of[first].is_some() || near[first].is_empty() {
                continue;
            }
            of[first] = Some((group, true));
            let (mut open, mut many) = (vec![first], 0);
            while let Some(i) = open.pop() {
                many += 1;
                let side = of[i].is_some_and(|t| t.1);
                for &(j, other) in &near[i] {
                    match of[j] {
                        None => {
                            of[j] = Some((group, side != other));
                            open.push(j);
                        }
                        Some((_, s)) if (s != side) != other => return None,
                        Some(_) => {}
                    }
                }
            }
            main = main.max((many, group));
            group += 1;
        }
        Some(Sides { of, main: main.1 })
    }

    /// Whether each column is an amount, if those of the main group are on the side `up`. Each term of
    /// a row with products has one amount, which tells the sides of the other groups.
    fn amounts(&self, rows: &[&Poly], up: bool) -> Vec<Option<bool>> {
        let mut known: BTreeMap<usize, bool> = BTreeMap::from([(self.main, up)]);
        let of = |known: &BTreeMap<usize, bool>, j: usize| {
            let (group, side) = self.of[j]?;
            known.get(&group).map(|up| side == *up)
        };
        loop {
            let mut more = None;
            for m in rows.iter().flat_map(|p| p.0.keys()) {
                let open: Vec<usize> = m
                    .iter()
                    .map(|t| t.0)
                    .filter(|&j| of(&known, j).is_none())
                    .collect();
                let amounts = m.iter().filter(|t| of(&known, t.0) == Some(true)).count();
                if let ([j], Some((group, side))) =
                    (&open[..], open.first().and_then(|&j| self.of[j]))
                {
                    let _ = j;
                    more = Some((group, side == (amounts == 0)));
                    break;
                }
            }
            let Some((group, up)) = more else { break };
            known.insert(group, up);
        }
        (0..self.of.len()).map(|j| of(&known, j)).collect()
    }
}

/// A row as a sum of amounts, each times a polynomial in the compositions. What has no amount is
/// that of `one`.
fn by_amounts(
    p: &Poly,
    amount: &dyn Fn(usize) -> bool,
    one: usize,
) -> Option<BTreeMap<usize, Poly>> {
    let mut out: BTreeMap<usize, Poly> = BTreeMap::new();
    for (m, a) in &p.0 {
        let mut of = None;
        let mut rest = Vec::with_capacity(m.len());
        for &(j, power) in m {
            match (amount(j), power) {
                (true, 1) if of.is_none() => of = Some(j),
                (true, _) => return None,
                (false, _) => rest.push((j, power)),
            }
        }
        out.entry(of.unwrap_or(one))
            .or_default()
            .add(rest, a.clone());
    }
    Some(out)
}

impl Network {
    fn of(model: &ModelRepr) -> Option<Network> {
        let plain = |v: &VarInfo| v.size == 1 && v.var_type == VarType::Continuous;
        let size = model.n_vars.max(model.constraints.len());
        if size > COLUMNS || !model.variables.iter().all(plain) {
            return None;
        }
        let mut rows = Rows::of(model)?;
        let mut equal = Equal::default();
        rows.equal
            .iter()
            .filter(|p| is_linear(p))
            .for_each(|p| equal.with(p));
        let mut work = 0;
        rows.with_objective(&mut work)?;
        // Rates that are not linear first, as they are products of two compositions.
        rows.with_rates(|p| !is_linear(p), &mut work)?;
        let sides = Sides::new(&rows.equal, model.n_vars)?;
        [true, false].into_iter().find_map(|up| {
            // A column that stands alone in a row with products is an amount.
            let amounts = sides.amounts(&rows.curved(), up);
            let composition = |j: usize| amounts[j] == Some(false);
            let mut rows = rows.clone();
            let among = |p: &Poly| is_linear(p) && p.0.keys().flatten().all(|t| composition(t.0));
            rows.with_rates(among, &mut 0)?;
            // A column that stands alone in a row with products is an amount.
            Network::from(model, &rows, &equal, &|j| !composition(j))
        })
    }

    fn from(
        model: &ModelRepr,
        rows: &Rows,
        equal: &Equal,
        amount: &dyn Fn(usize) -> bool,
    ) -> Option<Network> {
        // An amount that is a number is that many times one more column.
        let one = model.n_vars;
        let curved = rows.curved();
        let parts: Vec<BTreeMap<usize, Poly>> = (curved.iter())
            .filter_map(|p| by_amounts(p, amount, one))
            .collect();
        let low = |j: usize| model.variables.get(j).map_or(1.0, |v| v.lb[0]);
        if parts.iter().flat_map(|p| p.keys()).any(|&j| low(j) < 0.0) {
            return None;
        }
        // Flows are joined by balances to those of a supply. All else is a volume, or has a rate.
        let mut near = Joined::new(one + 1);
        for p in rows.equal.iter().filter(|p| is_linear(p)) {
            let mut of = p.0.keys().filter_map(|m| m.first().map(|t| t.0));
            if let Some(first) = of.next() {
                of.for_each(|j| near.join(first, j));
            }
        }
        let number = |p: &Poly| p.as_constant().is_some();
        let mut supplied = BTreeSet::new();
        for (&e, p) in parts.iter().flatten() {
            if number(p) {
                supplied.insert(near.of(e));
            }
        }
        supplied.remove(&one);
        let bent: BTreeSet<usize> = (parts.iter().flatten())
            .filter(|(_, p)| !is_linear(p))
            .map(|(&e, _)| e)
            .collect();
        let apart: BTreeSet<usize> = bent.iter().map(|&e| near.of(e)).collect();
        let volume: BTreeSet<usize> = (parts.iter().flat_map(|p| p.keys()))
            .filter(|&&e| {
                let group = near.of(e);
                bent.contains(&e)
                    || e != one && !supplied.is_empty() && !supplied.contains(&group)
                    || supplied.is_empty() && apart.contains(&group)
            })
            .copied()
            .collect();
        let lines = lines(&parts, &volume, one)?;
        // The numbers of a composition that are the same one at different places.
        let mut same = Joined::new(one + 1);
        for l in &lines {
            l.from.values().for_each(|t| same.join(l.own, t.1));
        }
        let mut places: BTreeMap<String, Place> = BTreeMap::new();
        for l in lines {
            let place = places.entry(l.key()).or_insert_with(|| Place {
                total: l.total.clone(),
                from: l.from.iter().map(|(&e, t)| (e, t.0.clone())).collect(),
                lines: BTreeMap::new(),
            });
            if place.lines.insert(same.of(l.own), l).is_some() {
                return None;
            }
        }
        let places: Vec<Place> = places.into_values().collect();
        // What is made, and where.
        let mut made: BTreeMap<usize, Q> = BTreeMap::new();
        let mut free = Q::zero();
        for (m, a) in &rows.objective.0 {
            match m[..] {
                [] => free = a.clone(),
                [(j, 1)] => {
                    made.insert(j, a.clone());
                }
                _ => return None,
            }
        }
        let holds = |p: &Place, j: usize| p.lines.values().any(|l| l.own == j);
        let place_of = |j: usize| places.iter().position(|p| holds(p, j));
        let product = place_of(*made.keys().next()?)?;
        if !made.keys().all(|&j| holds(&places[product], j)) {
            return None;
        }
        // The places that lead there.
        let (mut needed, mut open) = (BTreeSet::from([product]), vec![product]);
        while let Some(p) = open.pop() {
            for l in places[p].lines.values() {
                for t in l.from.values() {
                    let q = place_of(t.1)?;
                    if needed.insert(q) {
                        open.push(q);
                    }
                }
            }
        }
        // The numbers that all of these have.
        let kinds: Vec<usize> = (places[product].lines.keys())
            .filter(|k| needed.iter().all(|&p| places[p].lines.contains_key(k)))
            .copied()
            .collect();
        if !made.keys().all(|&j| kinds.contains(&same.of(j))) {
            return None;
        }
        // What each place sends to others, needed or not.
        let mut sent = vec![Poly::default(); places.len()];
        for p in &places {
            for (e, factor) in &p.from {
                let mut of = p.lines.values().map(|l| place_of(l.from[e].1));
                let first = of.next()?;
                if of.any(|q| q != first) {
                    return None;
                }
                let Some(q) = first else { continue };
                sent[q] = std::mem::take(&mut sent[q]).plus(flow(*e, one), factor);
            }
        }
        let mut supplies: Vec<Vec<Q>> = Vec::new();
        let mut rates: Option<Vec<Poly>> = None;
        let mut volumes: BTreeMap<usize, usize> = BTreeMap::new();
        let minus = -Q::one();
        for &p in &needed {
            let place = &places[p];
            let lines: Vec<&Line> = kinds.iter().map(|k| &place.lines[k]).collect();
            let fed: BTreeSet<usize> = lines
                .iter()
                .flat_map(|l| l.supply.keys())
                .copied()
                .collect();
            // `N` is the sum of what comes. What is left is a number, of which the supply is known by
            // what it brings.
            let mut left = place.total.clone();
            for (e, factor) in &place.from {
                left = left.plus(flow(*e, one), &(factor * &minus));
            }
            for &e in fed.iter().filter(|&&e| e != one) {
                left = left.plus(column(e), &minus);
            }
            let left = equal.reduced(&left).as_constant()?;
            if left.is_negative() || (left.is_zero() && fed.contains(&one)) {
                return None;
            }
            let fed = fed.into_iter().filter(|&e| e != one);
            for e in fed.chain((!left.is_zero()).then_some(one)) {
                let by = if e == one { &left } else { &-minus.clone() };
                let of = |l: &&Line| l.supply.get(&e).map_or_else(Q::zero, |k| k / by);
                let supply: Vec<Q> = lines.iter().map(of).collect();
                if !supplies.contains(&supply) {
                    supplies.push(supply);
                }
            }
            // No more goes out of it than comes, and something is left of the product.
            let out = place.total.clone().plus(sent[p].clone(), &minus);
            let out = equal.reduced(&out);
            let some = out.0.get(&Vec::new()).is_some_and(Signed::is_positive);
            let fine = |(m, a): (&Vec<(usize, u32)>, &Q)| {
                !a.is_negative() && m.first().is_none_or(|t| low(t.0) >= 0.0)
            };
            if !out.0.iter().all(fine) || (p == product && !some) {
                return None;
            }
            // The reaction.
            let at: BTreeMap<usize, usize> =
                lines.iter().enumerate().map(|(k, l)| (l.own, k)).collect();
            let used: BTreeSet<usize> = lines.iter().flat_map(|l| l.rate.keys()).copied().collect();
            let Some(&v) = used.first() else { continue };
            if used.len() > 1 || volumes.insert(v, p).is_some() {
                return None;
            }
            let mut own = Vec::with_capacity(kinds.len());
            for l in &lines {
                let mut rate = Poly::default();
                for (m, a) in l.rate.get(&v).iter().flat_map(|r| &r.0) {
                    let m: Option<Vec<(usize, u32)>> =
                        m.iter().map(|t| Some((*at.get(&t.0)?, t.1))).collect();
                    let mut m = m?;
                    m.sort_unstable();
                    rate.add(m, a.clone());
                }
                own.push(rate);
            }
            if rates
                .get_or_insert_with(|| own.clone())
                .iter()
                .zip(&own)
                .any(|(a, b)| a.0 != b.0)
            {
                return None;
            }
        }
        let rates = rates?;
        if supplies.is_empty() || volumes.len() > TANKS {
            return None;
        }
        // The flow of the product as a number, and the most volume there is.
        let flow = equal.reduced(&places[product].total);
        let flow = flow.0.get(&Vec::new()).cloned().unwrap_or_else(Q::zero);
        let most = most_volume(rows, &volumes, &low);
        let make: Vec<Q> = (kinds.iter())
            .map(|k| {
                made.get(&places[product].lines[k].own)
                    .cloned()
                    .unwrap_or_else(Q::zero)
            })
            .collect();
        let ends = (kinds.iter())
            .map(|k| {
                let of = needed
                    .iter()
                    .map(|&p| &model.variables[places[p].lines[k].own]);
                of.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, u), v| {
                    (l.min(v.lb[0]), u.max(v.ub[0]))
                })
            })
            .collect();
        Some(Network {
            supplies,
            rates,
            tanks: volumes.len(),
            make,
            number: free,
            ends,
            time: most.filter(|_| flow.is_positive()).map(|v| v / flow),
        })
    }
}

/// The flow `e` in a linear sum.
fn flow(e: usize, one: usize) -> Poly {
    if e == one {
        Poly::constant(Q::one())
    } else {
        column(e)
    }
}

/// The equations of the numbers of the compositions, each with its own column: the one that its total
/// flow is multiplied by.
fn lines(
    parts: &[BTreeMap<usize, Poly>],
    volume: &BTreeSet<usize>,
    one: usize,
) -> Option<Vec<Line>> {
    // What each row says for each column that it could be about.
    let mut could: Vec<Vec<Line>> = Vec::with_capacity(parts.len());
    for p in parts {
        let flows = p.iter().filter(|(e, _)| !volume.contains(e));
        let columns: BTreeSet<usize> = flows
            .flat_map(|(_, c)| c.0.keys().filter_map(|m| m.first().map(|t| t.0)))
            .collect();
        let of = |&j: &usize| Line::of(p, j, volume, one);
        could.push(columns.iter().filter_map(of).collect());
    }
    // A column has one row, and the rows of a place have the same flows. So where one has no choice,
    // others have less. A row that stays unclear is left out: what reads its column is then no place.
    let mut out: Vec<Line> = Vec::new();
    loop {
        let known: BTreeSet<String> = out.iter().map(Line::key).collect();
        let single = |c: &Vec<Line>| (c.len() == 1).then_some(0);
        let alike = |c: &Vec<Line>| {
            let mut of = (0..c.len()).filter(|&i| known.contains(&c[i].key()));
            of.next().filter(|_| of.next().is_none())
        };
        let mut rows = could.iter().enumerate();
        let found = (rows.clone().find_map(|(r, c)| Some((r, single(c)?))))
            .or_else(|| rows.find_map(|(r, c)| Some((r, alike(c)?))));
        let Some((r, i)) = found else {
            return Some(out);
        };
        let line = could[r].swap_remove(i);
        could[r].clear();
        could
            .iter_mut()
            .for_each(|c| c.retain(|l| l.own != line.own));
        out.push(line);
    }
}

impl Line {
    /// What the row `p` says of the column `own`, if that is its total flow times `own`, equal to what
    /// comes with each flow and what the volumes make.
    fn of(
        p: &BTreeMap<usize, Poly>,
        own: usize,
        volume: &BTreeSet<usize>,
        one: usize,
    ) -> Option<Line> {
        let flows = || p.iter().filter(|(e, _)| !volume.contains(e));
        let scale = Q::one() / flows().find_map(|(_, c)| c.0.get(&vec![(own, 1)]))?;
        let mut line = Line {
            own,
            total: Poly::default(),
            from: BTreeMap::new(),
            supply: BTreeMap::new(),
            rate: BTreeMap::new(),
        };
        for (&e, c) in flows() {
            for (m, a) in &c.0 {
                let a = a * &scale;
                match m[..] {
                    [] => {
                        line.supply.insert(e, -a);
                    }
                    [(j, 1)] if j == own && a.is_positive() => {
                        line.total = std::mem::take(&mut line.total).plus(flow(e, one), &a);
                    }
                    [(j, 1)] if j != own && a.is_negative() => {
                        if line.from.insert(e, (-a, j)).is_some() {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
        }
        for (&v, c) in p.iter().filter(|(e, _)| volume.contains(e)) {
            let rate = Poly::default().plus(c.clone(), &-scale.clone());
            line.rate.insert(v, rate);
        }
        // A flow is from a place or from a supply.
        let apart = line.supply.keys().all(|e| !line.from.contains_key(e));
        apart.then_some(line)
    }

    /// The flows of its place.
    fn key(&self) -> String {
        let from: BTreeMap<usize, &Q> = self.from.iter().map(|(&e, t)| (e, &t.0)).collect();
        format!("{:?} {from:?}", self.total.0)
    }
}

/// The most that the volumes add up to, by a row that has them all, each counted once.
fn most_volume(
    rows: &Rows,
    volumes: &BTreeMap<usize, usize>,
    low: &dyn Fn(usize) -> f64,
) -> Option<Q> {
    let of = |p: &Poly, turned: bool| -> Option<Q> {
        let sign = if turned { -Q::one() } else { Q::one() };
        let mut least: Option<Q> = None;
        let mut seen = 0;
        for (m, a) in p.0.iter().filter(|(m, _)| !m.is_empty()) {
            let [(j, 1)] = m[..] else { return None };
            let a = a * &sign;
            if !a.is_positive() || low(j) < 0.0 {
                return None;
            }
            if volumes.contains_key(&j) {
                seen += 1;
                least = Some(least.map_or(a.clone(), |l| l.min(a)));
            }
        }
        let most = -p.0.get(&Vec::new()).cloned().unwrap_or_else(Q::zero) * sign;
        (seen == volumes.len()).then(|| most / least.expect("there are volumes"))
    };
    let less = rows.less.iter().filter_map(|p| of(p, false));
    let equal = (rows.equal.iter())
        .flat_map(|p| [of(p, false), of(p, true)])
        .flatten();
    less.chain(equal).filter(|v| !v.is_negative()).min()
}

/// A range of numbers.
#[derive(Clone, Copy, Debug)]
struct R(f64, f64);

impl std::ops::Add for R {
    type Output = R;
    fn add(self, o: R) -> R {
        R(self.0 + o.0, self.1 + o.1)
    }
}
impl std::ops::Sub for R {
    type Output = R;
    fn sub(self, o: R) -> R {
        R(self.0 - o.1, self.1 - o.0)
    }
}
impl std::ops::Mul for R {
    type Output = R;
    fn mul(self, o: R) -> R {
        let p = [self.0 * o.0, self.0 * o.1, self.1 * o.0, self.1 * o.1];
        R(
            p[0].min(p[1]).min(p[2]).min(p[3]),
            p[0].max(p[1]).max(p[2]).max(p[3]),
        )
    }
}
impl R {
    fn times(self, k: f64) -> R {
        self * R(k, k)
    }
    /// Over a range above 0.
    fn over(self, o: R) -> R {
        self * R(1.0 / o.1, 1.0 / o.0)
    }
}

/// A polynomial in one number, from the constant up.
#[derive(Clone, Debug, Default)]
struct Line1(Vec<f64>);

impl Line1 {
    fn at(&self, x: f64) -> f64 {
        self.0.iter().rev().fold(0.0, |v, a| v * x + a)
    }
    fn slope(&self) -> Line1 {
        let rest = self.0.iter().enumerate().skip(1);
        Line1(rest.map(|(k, a)| k as f64 * a).collect())
    }
    /// Its range between `a >= 0` and `b`.
    fn range(&self, a: f64, b: f64) -> R {
        let (middle, half) = (0.5 * (a + b), 0.5 * (b - a));
        let first = self.slope();
        let second: f64 = (first.slope().0.iter().enumerate())
            .map(|(k, c)| c.abs() * b.powi(k as i32))
            .sum();
        let off = first.at(middle).abs() * half + 0.5 * second * half * half;
        let v = self.at(middle);
        R(v - off, v + off)
    }
    fn is_zero(&self) -> bool {
        self.0.iter().all(|a| *a == 0.0)
    }
    /// That it is not below 0 from 0 on shows.
    fn is_above(&self) -> bool {
        self.0.iter().all(|a| *a >= 0.0)
    }
}

/// How `s` falls and `y` grows in a tank: `s' = -rho(s)`, `y' = p(s) - q(s) y - w(s) y^2`, with `s`
/// counted from the least that there is.
struct Kinetics {
    rho: Line1,
    p: Line1,
    q: Line1,
    w: Line1,
    /// Where `s` does not fall at its least any more, the `y` that a tank tends to there.
    rest: Option<f64>,
}

/// Values of a [`Line1`] and of its first two derivatives on a part of the range.
#[derive(Clone, Copy)]
struct Jet([R; 3]);

impl Jet {
    fn of(f: &[Line1; 3], a: f64, b: f64) -> Jet {
        Jet([0, 1, 2].map(|k| {
            let r = f[k].range(a, b);
            R(if f[k].is_above() { r.0.max(0.0) } else { r.0 }, r.1)
        }))
    }
}

/// The largest root of `c y^2 + b y = d`, for `c >= 0`, or an infinite number where there is none.
fn root(c: f64, b: f64, d: f64) -> f64 {
    if c <= 0.0 {
        return if b > 0.0 { d / b } else { f64::INFINITY };
    }
    let r = (b * b + 4.0 * c * d).max(0.0).sqrt();
    if b >= 0.0 {
        if b + r > 0.0 {
            2.0 * d / (b + r)
        } else {
            0.0
        }
    } else {
        (r - b) / (2.0 * c)
    }
}

/// A concave function by its values at some points, `-inf` where there is none yet.
struct Curve {
    x: Vec<f64>,
    y: Vec<f64>,
}

/// The upper concave hull of points in order, at all of them.
fn hull(x: &[f64], y: &mut [f64]) {
    let mut top: Vec<usize> = Vec::with_capacity(x.len());
    for i in (0..x.len())
        .filter(|&i| y[i] > f64::NEG_INFINITY)
        .collect::<Vec<_>>()
    {
        while let [.., a, b] = top[..] {
            if (y[b] - y[a]) * (x[i] - x[a]) <= (y[i] - y[a]) * (x[b] - x[a]) {
                top.pop();
            } else {
                break;
            }
        }
        top.push(i);
    }
    for w in top.windows(2) {
        let (a, b) = (w[0], w[1]);
        for i in a + 1..b {
            let t = (x[i] - x[a]) / (x[b] - x[a]);
            y[i] = y[i].max(y[a] + t * (y[b] - y[a]));
        }
    }
}

impl Curve {
    /// What a tank makes at the end `a` of the part `(a, b)` and at `b`, at most, of the point `i` of
    /// the curve: the line between the two is not below what it makes anywhere between them.
    ///
    /// With `d = s - a` the equation of the tank is `w d y^2 + (rho + q d) y = y_i rho + p d`. Its
    /// second derivative along `a` is bounded from below by ranges of all its parts.
    fn cell(&self, i: usize, (a, b): (f64, f64), k: &Cell) -> (f64, f64) {
        let (s, g) = (self.x[i], self.y[i]);
        let d = R((s - b).max(0.0), s - a);
        let [rho, p, q, w] = [k.rho.0, k.p.0, k.q.0, k.w.0];
        let (lin, square) = (rho[0] + q[0] * d, w[0] * d);
        let right = rho[0].times(g) + p[0] * d;
        let square = R(square.0.max(0.0), square.1.max(0.0));
        // `y` goes from where it came in towards where the tank would leave it.
        let top = g.max(k.rest);
        let y = if k.squares {
            let low = root(square.1, lin.1, right.0.max(0.0));
            R(low, root(square.0, lin.0, right.1.max(0.0)))
        } else if lin.0 > 0.0 {
            right.over(lin)
        } else {
            return (top, top);
        };
        let y = R(y.0.min(top), y.1.min(top));
        let by_y = lin + square * y.times(2.0);
        if !(by_y.0 > 0.0 && y.1 < f64::MAX) {
            return (top, top);
        }
        // Each `d` in turn: `d' = -1`.
        let minus = R(-1.0, -1.0);
        let lin1 = rho[1] - q[0] + q[1] * d;
        let lin2 = rho[2] - q[1].times(2.0) + q[2] * d;
        let square1 = w[1] * d - w[0];
        let square2 = w[2] * d - w[1].times(2.0);
        let right1 = rho[1].times(g) + p[1] * d - p[0];
        let right2 = rho[2].times(g) + p[2] * d - p[1].times(2.0);
        let yy = y * y;
        let yy = R(yy.0.max(0.0), yy.1);
        let slope = ((lin1 * y + square1 * yy - right1) * minus).over(by_y);
        let size = slope.0.abs().max(slope.1.abs());
        let all = lin2 * y + square2 * yy - right2
            + (lin1 + square1 * y.times(2.0)) * slope.times(2.0)
            + square.times(2.0) * R(0.0, size * size);
        let bent = all.over(by_y).1.max(0.0);
        let off = bent * (b - a) * (b - a) / 8.0;
        let ends = [(a, k.ends[0]), (b, k.ends[1])].map(|(at, [rho, p, q, w])| {
            let d = (s - at).max(0.0);
            root(w * d, rho + q * d, rho * g + p * d).min(top)
        });
        if ends[0].max(ends[1]) + off <= y.1 {
            (ends[0] + off, ends[1] + off)
        } else {
            (y.1, y.1)
        }
    }

    /// The hull of this and of what one more tank makes of it, at most.
    fn with_a_tank(&self, cells: &[Cell], cap: f64, rest: Option<f64>) -> Curve {
        let n = self.x.len();
        let mut y = self.y.clone();
        // Where `s` does not fall any more, a tank moves `y` alone.
        if let (Some(rest), true) = (rest, self.y[0] > f64::NEG_INFINITY) {
            y[0] = y[0].max(rest.min(cap));
        }
        let first = (0..n).find(|&i| self.y[i] > f64::NEG_INFINITY).unwrap_or(n);
        for (c, k) in cells.iter().enumerate() {
            let part = (self.x[c], self.x[c + 1]);
            let (mut left, mut right) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            for i in first.max(c + 1)..n {
                let (l, r) = self.cell(i, part, k);
                (left, right) = (left.max(l.min(cap)), right.max(r.min(cap)));
            }
            (y[c], y[c + 1]) = (y[c].max(left), y[c + 1].max(right));
        }
        // What the sums are rounded by.
        for v in y.iter_mut().filter(|v| **v > f64::NEG_INFINITY) {
            *v += 1e-12 * (1.0 + v.abs());
        }
        hull(&self.x, &mut y);
        Curve {
            x: self.x.clone(),
            y,
        }
    }
}

/// The kinetics on a part of the range and at its ends.
struct Cell {
    rho: Jet,
    p: Jet,
    q: Jet,
    w: Jet,
    ends: [[f64; 4]; 2],
    squares: bool,
    /// No `y` grows beyond it here.
    rest: f64,
}

impl Kinetics {
    fn new(mut all: [Line1; 4]) -> Kinetics {
        let [rho, p, q, w] = all.each_ref().map(|f| f.at(0.0));
        let moves = q != 0.0 || w != 0.0 || p > 0.0;
        let rest = (rho == 0.0 && moves).then(|| root(w, q, p));
        // The time in a tank has no scale of its own, so what all have in common can go.
        while !all[0].is_zero() && all.iter().all(|f| f.0.first().is_none_or(|a| *a == 0.0)) {
            for f in &mut all {
                f.0.drain(..1.min(f.0.len()));
            }
        }
        let [rho, p, q, w] = all;
        Kinetics { rho, p, q, w, rest }
    }

    fn all(&self) -> [&Line1; 4] {
        [&self.rho, &self.p, &self.q, &self.w]
    }

    /// The parts between the points `x`; `None` if the rates are not as they have to be there: `rho`
    /// above 0 but at the least `s`, `w` not below 0, and if it is not 0 everywhere `p` neither. If it
    /// is, `q` may not be below 0.
    fn cells(&self, x: &[f64]) -> Option<Vec<Cell>> {
        // `s^k` out of `rho`, the rest of which is above 0 at 0 as well.
        let zeros = self.rho.0.iter().take_while(|a| **a == 0.0).count();
        let rest = Line1(self.rho.0[zeros..].to_vec());
        let jets = self.all().map(|f| {
            let first = f.slope();
            let second = first.slope();
            [f.clone(), first, second]
        });
        let squares = !self.w.is_zero();
        let mut out = Vec::with_capacity(x.len() - 1);
        for c in x.windows(2) {
            let [rho, p, q, w] = [0, 1, 2, 3].map(|k| Jet::of(&jets[k], c[0], c[1]));
            let parts = [rho, p, q, w];
            let fine = |k: usize| self.all()[k].is_above() || parts[k].0[0].0 >= 0.0;
            let fine = if squares { fine(1) && fine(3) } else { fine(2) };
            if rest.range(c[0], c[1]).0 <= 0.0 || !fine {
                return None;
            }
            let most = p.0[0].1;
            let rest = match squares {
                true => root(w.0[0].0.max(0.0), q.0[0].0, most.max(0.0)),
                false if most < 0.0 && q.0[0].1 > 0.0 => most / q.0[0].1,
                false => root(0.0, q.0[0].0, most),
            };
            out.push(Cell {
                rho,
                p,
                q,
                w,
                ends: [c[0], c[1]].map(|at| self.all().map(|f| f.at(at))),
                squares,
                rest,
            });
        }
        Some(out)
    }
}

/// What a bound is computed from: `s` from the supplies and its range, and `y`.
struct Task {
    kinetics: Kinetics,
    /// The supplies, `s` counted from its least.
    supplies: Vec<(f64, f64)>,
    width: f64,
    /// No `y` is greater.
    cap: f64,
    /// Where `s` is a time: that of the product, counted from the least `s`.
    product: Option<f64>,
}

impl Task {
    /// The most `y` of the product, with `n` points.
    fn bound(&self, tanks: usize, n: usize, deadline: Option<Instant>) -> Option<f64> {
        let power = if self.product.is_some() { 1.0 } else { 1.5 };
        let mut x: Vec<f64> = (0..=n)
            .map(|i| self.width * (i as f64 / n as f64).powf(power))
            .collect();
        x.extend(self.supplies.iter().map(|t| t.0));
        x.extend(self.product);
        x.sort_by(f64::total_cmp);
        x.dedup();
        let mut y = vec![f64::NEG_INFINITY; x.len()];
        for &(s, v) in &self.supplies {
            let i = x.partition_point(|t| *t < s);
            y[i] = y[i].max(v);
        }
        if !self.kinetics.w.is_zero() && self.supplies.iter().any(|t| t.1 < 0.0) {
            return None;
        }
        hull(&x, &mut y);
        let cells = self.kinetics.cells(&x)?;
        let mut curve = Curve { x, y };
        for _ in 0..tanks {
            if clock::over(deadline) {
                return None;
            }
            curve = curve.with_a_tank(&cells, self.cap, self.kinetics.rest);
            if curve.y.contains(&f64::INFINITY) {
                return None;
            }
        }
        let Some(at) = self.product else {
            return curve.y.iter().copied().reduce(f64::max);
        };
        // Tanks with more time than the curve has make no more than the cap.
        curve.y[0] = curve.y[0].max(self.cap);
        hull(&curve.x, &mut curve.y);
        // The time of the product is at most that: a greater `s` is less time.
        (curve.x.iter().zip(&curve.y))
            .filter(|(x, _)| **x >= at)
            .map(|(_, y)| *y)
            .reduce(f64::max)
    }
}

/// The coefficients of `p` by the powers of `s`, counted from `low`, if it has nothing else.
fn in_one(p: &Poly, s: usize, low: &Q, work: &mut usize) -> Option<Line1> {
    let p = put(p, s, &Poly::line(s, Q::one(), low.clone()), work)?;
    let mut out = vec![0.0; 1];
    for (m, a) in &p.0 {
        let power = match m[..] {
            [] => 0,
            [(j, k)] if j == s && k as usize <= POWER => k as usize,
            _ => return None,
        };
        if out.len() <= power {
            out.resize(power + 1, 0.0);
        }
        out[power] = a.to_f64().filter(|v| v.is_finite())?;
    }
    Some(Line1(out))
}

impl Network {
    /// Weights of the components whose sum no reaction moves.
    fn constants(&self) -> Vec<(Vec<Q>, Q)> {
        // Equations `sum_q l_q r_q = 0`, one for each monomial.
        let mut rows: BTreeMap<&Vec<(usize, u32)>, Poly> = BTreeMap::new();
        for (q, r) in self.rates.iter().enumerate() {
            for (m, a) in &r.0 {
                rows.entry(m).or_default().add(vec![(q, 1)], a.clone());
            }
        }
        let mut equal = Equal::default();
        rows.values().for_each(|p| equal.with(p));
        let mut out = Vec::new();
        for free in (0..self.rates.len()).filter(|q| !equal.0.contains_key(q)) {
            let of = |q: usize| match equal.0.get(&q) {
                Some(p) => p.0.get(&vec![(free, 1)]).cloned().unwrap_or_else(Q::zero),
                None if q == free => Q::one(),
                None => Q::zero(),
            };
            let l: Vec<Q> = (0..self.rates.len()).map(of).collect();
            let value = |k: &Vec<Q>| k.iter().zip(&l).fold(Q::zero(), |v, (k, l)| v + k * l);
            let first = value(&self.supplies[0]);
            if self.supplies.iter().all(|k| value(k) == first) {
                out.push((l, first));
            }
        }
        out
    }

    /// The ways to bound it.
    fn tasks(&self) -> Vec<Task> {
        let n = self.rates.len();
        let constants = self.constants();
        let states = (0..n).map(Some).chain([None]);
        states.filter_map(|s| self.task(s, &constants)).collect()
    }

    /// The bound by the component `s`, or by the time.
    fn task(&self, s: Option<usize>, constants: &[(Vec<Q>, Q)]) -> Option<Task> {
        let n = self.rates.len();
        // `n` stands for `y`. Other components by `s` and `y`, as far as what does not change says.
        let y = n;
        let sum = |l: &[Q]| {
            let terms = l.iter().enumerate();
            terms.fold(Poly::default(), |p, (q, a)| p.plus(column(q), a))
        };
        let mut equal: Vec<Poly> = vec![sum(&self.make).plus(column(y), &-Q::one())];
        for (l, value) in constants {
            equal.push(sum(l).plus(Poly::constant(value.clone()), &-Q::one()));
        }
        let mut work = 0;
        let mut rate_y = Poly::default();
        for (r, a) in self.rates.iter().zip(&self.make) {
            rate_y = rate_y.plus(r.clone(), a);
        }
        let mut rate_s = s.map_or_else(Poly::default, |s| self.rates[s].clone());
        while let Some(row) = equal.pop() {
            let of = |m: &Vec<(usize, u32)>| m.first().map(|t| t.0);
            let Some(j) = row
                .0
                .keys()
                .filter_map(of)
                .find(|&j| j != y && Some(j) != s)
            else {
                continue;
            };
            let mut row = row;
            let a = row.0.remove(&vec![(j, 1)])?;
            let of = Poly::default().plus(row, &(-Q::one() / a));
            for p in equal.iter_mut().chain([&mut rate_y, &mut rate_s]) {
                *p = put(p, j, &of, &mut work)?;
            }
        }
        let made = |k: &Vec<Q>| {
            k.iter()
                .zip(&self.make)
                .fold(Q::zero(), |v, (k, a)| v + k * a)
        };
        // By powers of `y`.
        let mut by: [Poly; 3] = Default::default();
        for (m, a) in &rate_y.0 {
            let power = m.iter().find(|t| t.0 == y).map_or(0, |t| t.1) as usize;
            let rest = m.iter().filter(|t| t.0 != y).copied().collect();
            by.get_mut(power)?.add(rest, a.clone());
        }
        let negated = |p: &Poly| Poly::default().plus(p.clone(), &-Q::one());
        let (low, rho, supplies, width, product);
        if let Some(s) = s {
            low = exact(self.ends[s].0).filter(|_| self.ends[s].0 > -1e15)?;
            rho = negated(&rate_s);
            supplies = (self.supplies.iter())
                .map(|k| (&k[s] - &low, made(k)))
                .collect::<Vec<_>>();
            width = supplies.iter().map(|t| t.0.clone()).max()?;
            product = None;
        } else {
            // The time up to some limit, from there on.
            let time = self.time.as_ref().filter(|t| t.is_positive())?;
            width = time * exact(TIMES)?;
            low = Q::zero();
            rho = Poly::constant(Q::one());
            supplies = (self.supplies.iter())
                .map(|k| (width.clone(), made(k)))
                .collect();
            product = Some(&width - time);
        }
        if !width.is_positive() || supplies.iter().any(|t| t.0.is_negative()) {
            return None;
        }
        let s = s.unwrap_or(n + 1);
        let mut line = |p: &Poly| in_one(p, s, &low, &mut work);
        let rates = [
            line(&rho)?,
            line(&by[0])?,
            line(&negated(&by[1]))?,
            line(&negated(&by[2]))?,
        ];
        let kinetics = Kinetics::new(rates);
        // A sum of components that are not below 0, each with a weight that is not.
        let mut cap = (self.make.iter().zip(&self.ends)).fold(0.0, |v, (a, &(l, u))| {
            let a = a.to_f64().unwrap_or(f64::NAN);
            v + if a == 0.0 { 0.0 } else { (a * l).max(a * u) }
        });
        let open = |q: usize| self.ends[q].0 >= 0.0;
        for (l, value) in constants {
            for sign in [Q::one(), -Q::one()] {
                let l: Vec<Q> = l.iter().map(|a| a * &sign).collect();
                let fits = (0..n).all(|q| !l[q].is_negative() && (l[q].is_zero() || open(q)));
                let parts = (0..n).filter(|&q| self.make[q].is_positive());
                let ratio = parts
                    .clone()
                    .map(|q| (!l[q].is_zero()).then(|| &self.make[q] / &l[q]));
                let below = (0..n).all(|q| !self.make[q].is_negative() || open(q));
                if let (true, true, Some(ratio)) = (fits, below, ratio.collect::<Option<Vec<_>>>())
                {
                    if let Some(most) = ratio.into_iter().max() {
                        let most = (most * value * &sign).to_f64().unwrap_or(f64::INFINITY);
                        cap = cap.min(most + 1e-12 * most.abs());
                    }
                }
            }
        }
        if cap.is_nan() {
            return None;
        }
        let number = |(a, b): &(Q, Q)| Some((a.to_f64()?, b.to_f64()?));
        Some(Task {
            kinetics,
            supplies: supplies.iter().map(number).collect::<Option<_>>()?,
            width: width.to_f64()?,
            cap,
            product: product.and_then(|p| p.to_f64()),
        })
    }
}

/// A bound for `model`, if it is such a network; `None` where it is of another kind. The status is
/// `Unresolved`: a point is for the search ([`crate::then_search`]).
pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.tanks || hooked {
        return None;
    }
    let started = Instant::now();
    let time = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let deadline = time.and_then(|t| started.checked_add(t));
    let network = {
        let _until = crate::poly::until(deadline);
        Network::of(model)?
    };
    let _part = within("network of stirred tanks");
    let number = network.number.to_f64()?;
    let mut best: Option<(f64, usize)> = None;
    for task in network.tasks() {
        let mut last = f64::INFINITY;
        for n in POINTS {
            let Some(y) = task.bound(network.tanks, n, deadline) else {
                break;
            };
            let now = y + number + 1e-12 * (y.abs() + number.abs());
            if now.is_finite() && best.is_none_or(|b| now < b.0) {
                best = Some((now, n));
            }
            let gap = (opts.rel_gap * now.abs()).max(opts.abs_gap);
            if last - now <= WORTH * gap {
                break;
            }
            last = now;
        }
    }
    let (most, points) = best?;
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    out.bound = Some(match model.objective_sense {
        ObjectiveSense::Maximize => most,
        ObjectiveSense::Minimize => -most,
    });
    if let Some(log) = &opts.log {
        log.line(&format!(
            "a network of {} stirred tanks, by curves with {points} points: bound {}",
            network.tanks,
            crate::shown(out.bound),
        ));
    }
    Some(out)
}

#[cfg(test)]
#[path = "tanks_tests.rs"]
mod tests;
