//! Interchangeable blocks of an assignment model (#2914), after
//! `_relax/block_symmetry.py` (#2838).
//!
//! Items that go to clusters which are all alike give every point one copy for each
//! numbering of the clusters, and a tree proves them all. The MILP engine breaks this in a
//! linear model, but not in the master of a convex one, whose terms it does not see.
//!
//! **What is claimed.** Bodies are read as polynomials with exact coefficients; the
//! variables of any other row, and of the other terms of the objective, are *pinned*. A
//! permutation of the variables is an **automorphism** if it moves no pinned one, maps each
//! to one with the same box and type, keeps the objective and maps the rows onto the rows.
//! It takes points to points with the same value. Colour refinement only proposes such maps;
//! each one that is used is checked against that definition.
//!
//! **Breaking.** Let `s_0 .. s_k` be binaries of a row that lets at most one of its
//! binaries be 1, such that for each `b > 0` an automorphism `p_b` swaps `s_0` and `s_b`
//! and leaves the other `s` alone. Take more such rows on whose entries all `p_b` act the
//! same way. Number the clusters by the first row in which their entry is 1: at most `i` of
//! them come before row `i`, so some image of each point has the entries `c > i` of row `i`
//! at 0, and they are fixed there (the upper triangle of the partitioning orbitope, Kaibel
//! and Pfetsch 2008). A second group is used only if it moves no variable that an earlier
//! one moves.
//!
//! **Dominated bounds.** Bounds that do not matter can hide a symmetry: `netmod_kar1`
//! declares some of its edges free and others nonnegative, though nothing gains from an edge
//! below 0. Where raising a continuous variable that occurs only linearly never worsens the
//! objective, and every row that limits it holds up to a level `L` for all values of the
//! others, a point with `x_j < L` can be raised to `L`, so `x_j >= L` keeps the optimum. An
//! equation that defines a free variable of the objective, and of no other row, is
//! substituted out first.

use crate::poly::{exact, until, Monomial};
use crate::symmetry::split;
use discopt_core::clock;
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet, HashMap};

type Q = BigRational;
/// A polynomial, its monomials in order.
type Terms = BTreeMap<Monomial, Q>;
/// A map of the variables.
type Map = Vec<usize>;

/// A bound from here on is none.
const OPEN: f64 = 1e19;
/// Most variables and terms of a model that is looked at.
const MAX_SIZE: usize = 200_000;
/// Terms the refinement may read. The most any of 29 models of MINLPLib took is 370,020.
const MAX_READ: usize = 1_000_000;

/// The model as read here: the objective, to be minimised, and rows `terms sense 0`.
struct Read {
    goal: Terms,
    rows: Vec<(ConstraintSense, Terms)>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    integer: Vec<bool>,
    pinned: Vec<bool>,
}

/// Rows that let at most one of their binaries be 1, by their entries for each cluster,
/// and the automorphisms that swap the first cluster with each of the others.
struct Group {
    rows: Vec<Vec<usize>>,
    swaps: Vec<Map>,
}

/// A model with a smaller box and the same optimal value.
pub(crate) struct Numbered {
    pub(crate) model: ModelRepr,
    groups: Vec<Group>,
    /// Entries fixed at 0, and bounds moved by dominance.
    pub(crate) fixed: usize,
    pub(crate) moved: usize,
}

impl Numbered {
    /// The image of the point `x` whose clusters come in order.
    pub(crate) fn image(&self, mut x: Vec<f64>) -> Vec<f64> {
        for g in &self.groups {
            for (i, row) in g.rows.iter().enumerate() {
                let Some(c) = row.iter().position(|&j| x[j] > 0.5).filter(|c| *c > i) else {
                    continue;
                };
                // Neither `i` nor `c` is in an earlier row. By way of the first cluster.
                for b in [i, c, i] {
                    if b > 0 {
                        let old = x.clone();
                        (g.swaps[b - 1].iter().enumerate()).for_each(|(j, &to)| x[to] = old[j]);
                    }
                }
            }
        }
        x
    }

    pub(crate) fn clusters(&self) -> Vec<usize> {
        self.groups.iter().map(|g| g.rows[0].len()).collect()
    }
}

/// `model` with its interchangeable blocks in one order, `None` if none are found. The columns
/// `loose` stay as they are ([`discopt_core::bnb::point_check::Completion::with_loose`]).
pub(crate) fn numbered(
    model: &ModelRepr,
    loose: &[usize],
    deadline: Option<Instant>,
) -> Option<Numbered> {
    let mut read = Read::of(model, deadline)?;
    loose.iter().for_each(|&j| read.pinned[j] = true);
    let moved = read.dominated();
    let groups = read.groups(deadline);
    if groups.is_empty() {
        return None;
    }
    let mut fixed = 0;
    for g in &groups {
        for (i, row) in g.rows.iter().enumerate() {
            for &j in row.iter().skip(i + 1) {
                read.hi[j] = 0.0;
                fixed += 1;
            }
        }
    }
    let mut own = model.clone();
    for (j, v) in own.variables.iter_mut().enumerate() {
        (v.lb[0], v.ub[0]) = (v.lb[0].max(read.lo[j]), v.ub[0].min(read.hi[j]));
    }
    Some(Numbered {
        model: own,
        groups,
        fixed,
        moved,
    })
}

fn single(m: &Monomial) -> Option<usize> {
    matches!(m[..], [(_, 1)]).then(|| m[0].0)
}

impl Read {
    /// `None` when it is too large, has no row that a cluster could come from, or
    /// `deadline` passes.
    fn of(model: &ModelRepr, deadline: Option<Instant>) -> Option<Self> {
        let n = model.n_vars;
        if n > MAX_SIZE || model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let end = |f: fn(&discopt_core::expr::VarInfo) -> f64| model.variables.iter().map(f);
        let whole = |v: &discopt_core::expr::VarInfo| v.var_type != VarType::Continuous;
        let mut read = Read {
            goal: Terms::new(),
            rows: Vec::new(),
            // One zero.
            lo: end(|v| v.lb[0] + 0.0).collect(),
            hi: end(|v| v.ub[0] + 0.0).collect(),
            integer: model.variables.iter().map(whole).collect(),
            pinned: vec![false; n],
        };
        if !read.integer.contains(&true) {
            return None;
        }
        let _until = until(deadline);
        let mut work = 0;
        let (goal, rest) = split(model, model.objective, &mut work)?;
        rest.into_iter().for_each(|j| read.pinned[j] = true);
        let turn = match model.objective_sense {
            ObjectiveSense::Minimize => Q::one(),
            ObjectiveSense::Maximize => -Q::one(),
        };
        read.goal = goal.0.into_iter().map(|(m, c)| (m, c * &turn)).collect();
        let mut size = n + read.goal.len();
        for c in &model.constraints {
            if clock::over(deadline) {
                return None;
            }
            let (p, rest) = split(model, c.body, &mut work)?;
            size += p.0.len();
            if size > MAX_SIZE {
                return None;
            }
            if !rest.is_empty() {
                let known = p.0.keys().flatten().map(|t| t.0);
                known.chain(rest).for_each(|j| read.pinned[j] = true);
                continue;
            }
            let mut p = p;
            p.add(Vec::new(), -exact(c.rhs)?);
            read.rows.push((c.sense, p.0.into_iter().collect()));
        }
        (!read.packing().is_empty()).then_some(read)
    }

    /// The rows that let at most one of their binaries be 1, as those binaries.
    fn packing(&self) -> Vec<Vec<usize>> {
        let binary =
            |j: usize| self.integer[j] && !self.pinned[j] && self.lo[j] == 0.0 && self.hi[j] == 1.0;
        let one = |(sense, terms): &(ConstraintSense, Terms)| -> Option<Vec<usize>> {
            let constant = terms.get(&Vec::new())?;
            let c = -constant;
            let fits = match sense {
                ConstraintSense::Eq => true,
                ConstraintSense::Le => c.is_positive(),
                ConstraintSense::Ge => c.is_negative(),
            };
            let of = |(m, a): (&Monomial, &Q)| single(m).filter(|&j| *a == c && binary(j));
            let rest = terms.iter().filter(|t| !t.0.is_empty());
            let all: Option<Vec<usize>> = rest.map(of).collect();
            all.filter(|all| fits && all.len() > 1)
        };
        self.rows.iter().filter_map(one).collect()
    }

    /// Whether `p` is an automorphism.
    fn keeps(&self, p: &Map) -> bool {
        let mut hit = vec![false; p.len()];
        p.iter().for_each(|&j| hit[j] = true);
        let same = |j: usize, q: usize| {
            !self.pinned[j]
                && self.lo[j] == self.lo[q]
                && self.hi[j] == self.hi[q]
                && self.integer[j] == self.integer[q]
        };
        if hit.contains(&false) || !p.iter().enumerate().all(|(j, &q)| j == q || same(j, q)) {
            return false;
        }
        let image = |terms: &Terms| -> Terms {
            let to = |m: &Monomial| {
                let mut m: Monomial = m.iter().map(|t| (p[t.0], t.1)).collect();
                m.sort_unstable();
                m
            };
            terms.iter().map(|(m, c)| (to(m), c.clone())).collect()
        };
        if image(&self.goal) != self.goal {
            return false;
        }
        // It maps a row without a moved variable to itself, and any other to one with one.
        let touched = |r: &&(ConstraintSense, Terms)| r.1.keys().flatten().any(|t| p[t.0] != t.0);
        let rows: Vec<_> = self.rows.iter().filter(touched).collect();
        let kind = |s: ConstraintSense| s as u8;
        let mut count: HashMap<(u8, &Terms), i64> = HashMap::new();
        let images: Vec<_> = rows.iter().map(|r| (r.0, image(&r.1))).collect();
        for r in &rows {
            *count.entry((kind(r.0), &r.1)).or_default() += 1;
        }
        for r in &images {
            *count.entry((kind(r.0), &r.1)).or_default() -= 1;
        }
        count.values().all(|c| *c == 0)
    }

    /// Move the bounds that dominance allows; how many.
    fn dominated(&mut self) -> usize {
        let n = self.lo.len();
        let mut places: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut nonlinear = self.pinned.clone();
        for (i, (_, terms)) in self.rows.iter().enumerate() {
            for m in terms.keys() {
                for &(j, _) in m {
                    if places[j].last() != Some(&i) {
                        places[j].push(i);
                    }
                    nonlinear[j] |= single(m).is_none();
                }
            }
        }
        for m in self.goal.keys().filter(|m| single(m).is_none()) {
            m.iter().for_each(|t| nonlinear[t.0] = true);
        }
        let linear = |terms: &Terms| -> Vec<(usize, Q)> {
            let one = |(m, c): (&Monomial, &Q)| Some((single(m)?, c.clone()));
            terms.iter().filter_map(one).collect()
        };
        let cost = linear(&self.goal);
        let mut slope: Vec<Q> = vec![Q::zero(); n];
        // Free variables of one equation and the objective.
        let mut defines: BTreeMap<usize, (usize, &Q)> = BTreeMap::new();
        for (y, c) in &cost {
            slope[*y] += c;
            let free = self.lo[*y] <= -OPEN && self.hi[*y] >= OPEN;
            if let ([i], false) = (&places[*y][..], nonlinear[*y] || self.integer[*y] || !free) {
                if self.rows[*i].0 == ConstraintSense::Eq {
                    defines.entry(*i).or_insert((*y, c));
                }
            }
        }
        let mut gone = vec![false; n];
        for (i, (y, c)) in &defines {
            gone[*y] = true;
            let own = &self.rows[*i].1[&vec![(*y, 1)]];
            for (j, a) in linear(&self.rows[*i].1) {
                if j != *y {
                    slope[j] -= *c * a / own;
                }
            }
        }
        let (mut lo, mut hi) = (self.lo.clone(), self.hi.clone());
        let mut moved = 0;
        for j in 0..n {
            if self.integer[j] || nonlinear[j] || gone[j] || places[j].is_empty() {
                continue;
            }
            for up in [true, false] {
                let worse = if up {
                    slope[j].is_positive()
                } else {
                    slope[j].is_negative()
                };
                let rows = places[j].iter().filter(|i| !defines.contains_key(i));
                if worse {
                    continue;
                }
                let Some(room) = self.level(j, up, rows, &lo, &hi) else {
                    continue;
                };
                let Some(mut to) = room.to_f64().filter(|t| t.is_finite()) else {
                    continue;
                };
                if exact(to).is_none_or(|t| t > room) {
                    to = to.next_down();
                }
                // A level outside the box says nothing: the other end still holds.
                if up && lo[j] < to && to <= hi[j] {
                    (lo[j], moved) = (to + 0.0, moved + 1);
                } else if !up && lo[j] <= -to && -to < hi[j] {
                    (hi[j], moved) = (0.0 - to, moved + 1);
                }
            }
        }
        (self.lo, self.hi) = (lo, hi);
        moved
    }

    /// How far `x_j`, or `-x_j` if not `up`, can rise while `rows` hold for all values of
    /// the others in the box. `None` without a finite level.
    fn level<'a>(
        &self,
        j: usize,
        up: bool,
        rows: impl Iterator<Item = &'a usize>,
        lo: &[f64],
        hi: &[f64],
    ) -> Option<Q> {
        let mut best: Option<Q> = None;
        for &i in rows {
            let (sense, terms) = &self.rows[i];
            // The row as `s terms <= 0`.
            let s = match sense {
                ConstraintSense::Eq => return None,
                ConstraintSense::Le => Q::one(),
                ConstraintSense::Ge => -Q::one(),
            };
            let own = &terms[&vec![(j, 1)]] * &s;
            let own = if up { own } else { -own };
            if own.is_negative() {
                continue;
            }
            let mut worst = Q::zero();
            for (m, c) in terms.iter().filter(|t| single(t.0) != Some(j)) {
                let c = c * &s;
                if m.is_empty() {
                    worst += c;
                    continue;
                }
                let k = single(m)?;
                let end = if c.is_positive() { hi[k] } else { lo[k] };
                if end.is_nan() || end.abs() >= OPEN {
                    return None;
                }
                worst += c * exact(end)?;
            }
            let room = -worst / own;
            best = Some(best.map_or(room.clone(), |b| b.min(room)));
        }
        best
    }

    /// The groups of clusters that are found before the work or the time is up.
    fn groups(&self, deadline: Option<Instant>) -> Vec<Group> {
        let mut out = Vec::new();
        let mut packing = self.packing();
        let Some(mut refiner) = Refiner::new(self, deadline) else {
            return out;
        };
        // The entries at 0 say most about the items that are in most rows.
        let weight = |r: &Vec<usize>| r.iter().map(|&j| refiner.occurs[j].len()).max();
        packing.sort_by_key(|r| std::cmp::Reverse(weight(r)));
        let (mut seen, mut taken) = (BTreeSet::new(), BTreeSet::new());
        for (at, first) in packing.iter().enumerate() {
            if first.iter().any(|j| seen.contains(j)) {
                continue;
            }
            seen.extend(first);
            // The largest set of its entries with one colour, the first of them.
            let mut alike: Vec<(usize, Vec<usize>)> = Vec::new();
            for &j in first {
                let colour = refiner.base[j];
                match alike.iter_mut().find(|a| a.0 == colour) {
                    Some(a) => a.1.push(j),
                    None => alike.push((colour, vec![j])),
                }
            }
            alike.sort_by_key(|a| std::cmp::Reverse(a.1.len()));
            let seeds = &alike[0].1;
            let mut entries = vec![seeds[0]];
            let mut swaps: Vec<Map> = Vec::new();
            for &b in &seeds[1..] {
                let p = match refiner.swap(seeds[0], b) {
                    Ok(Some(p)) => p,
                    Ok(None) => continue,
                    Err(OutOfWork) => return out,
                };
                let fits = entries[1..].iter().all(|&s| p[s] == s)
                    && swaps.iter().all(|q| q[b] == b)
                    && !taken.iter().any(|&j: &usize| p[j] != j);
                if fits {
                    swaps.push(p);
                    entries.push(b);
                }
            }
            if swaps.is_empty() {
                continue;
            }
            let mut used: BTreeSet<usize> = entries.iter().copied().collect();
            let mut rows = vec![entries];
            for (k, other) in packing.iter().enumerate() {
                if rows.len() >= swaps.len() {
                    break;
                }
                if k == at || other.iter().any(|j| used.contains(j)) {
                    continue;
                }
                if let Some(entries) = aligned(other, &swaps) {
                    used.extend(&entries);
                    rows.push(entries);
                }
            }
            for p in &swaps {
                let moved = (0..p.len()).filter(|&j| p[j] != j);
                moved.for_each(|j| {
                    taken.insert(j);
                    seen.insert(j);
                });
            }
            out.push(Group { rows, swaps });
        }
        out
    }
}

/// The entries of `row` on which each of `swaps` exchanges the first with its own and
/// leaves the others.
fn aligned(row: &[usize], swaps: &[Map]) -> Option<Vec<usize>> {
    row.iter().find_map(|&first| {
        let entries: Vec<usize> = std::iter::once(first)
            .chain(swaps.iter().map(|p| p[first]))
            .collect();
        let distinct: BTreeSet<usize> = entries.iter().copied().collect();
        let fits = distinct.len() == entries.len()
            && entries.iter().all(|j| row.contains(j))
            && swaps.iter().enumerate().all(|(b, p)| {
                p[entries[b + 1]] == first
                    && (entries.iter().enumerate()).all(|(c, &t)| c == 0 || c == b + 1 || p[t] == t)
            });
        fits.then_some(entries)
    })
}

struct OutOfWork;

/// Where a variable occurs: a row, the number of the coefficient, the power, and the rest
/// of the monomial.
type Place = (usize, usize, u32, Monomial);

/// Colours of variables and rows: the numbers of their signatures in one table, so that
/// equal colours mean equal signatures, over several refinements too.
struct Refiner<'a> {
    read: &'a Read,
    deadline: Option<Instant>,
    left: usize,
    /// The first entry of a signature says what kind it is.
    known: HashMap<Vec<usize>, usize>,
    /// The terms of the objective and of each row, with the number of the coefficient.
    rows: Vec<Vec<(usize, &'a Monomial)>>,
    occurs: Vec<Vec<Place>>,
    base: Vec<usize>,
}

impl<'a> Refiner<'a> {
    fn new(read: &'a Read, deadline: Option<Instant>) -> Option<Self> {
        let n = read.lo.len();
        let mut numbers: HashMap<&Q, usize> = HashMap::new();
        let mut rows = Vec::new();
        let mut occurs: Vec<Vec<Place>> = vec![Vec::new(); n];
        for (i, terms) in std::iter::once(&read.goal)
            .chain(read.rows.iter().map(|r| &r.1))
            .enumerate()
        {
            let mut row = Vec::new();
            for (m, c) in terms {
                let next = numbers.len();
                let number = *numbers.entry(c).or_insert(next);
                row.push((number, m));
                for (k, &(j, power)) in m.iter().enumerate() {
                    let mut rest = m.clone();
                    rest.remove(k);
                    occurs[j].push((i, number, power, rest));
                }
            }
            rows.push(row);
        }
        let mut out = Refiner {
            read,
            deadline,
            left: MAX_READ,
            known: HashMap::new(),
            rows,
            occurs,
            base: Vec::new(),
        };
        let bits = |v: f64| v.to_bits() as usize;
        let first = (0..n)
            .map(|j| match read.pinned[j] {
                true => out.number(vec![0, j]),
                false => out.number(vec![
                    1,
                    bits(read.lo[j]),
                    bits(read.hi[j]),
                    usize::from(read.integer[j]),
                ]),
            })
            .collect();
        out.base = out.refine(first).ok()?;
        Some(out)
    }

    fn number(&mut self, signature: Vec<usize>) -> usize {
        let next = self.known.len();
        *self.known.entry(signature).or_insert(next)
    }

    /// Split the colours until none splits more.
    fn refine(&mut self, mut colour: Vec<usize>) -> Result<Vec<usize>, OutOfWork> {
        let count = |c: &[usize]| c.iter().collect::<BTreeSet<_>>().len();
        let whole = |m: &Monomial, colour: &[usize]| -> Vec<usize> {
            let mut m: Vec<(usize, u32)> = m.iter().map(|t| (colour[t.0], t.1)).collect();
            m.sort_unstable();
            m.into_iter().flat_map(|t| [t.0, t.1 as usize]).collect()
        };
        // Parts of any length, each behind its own.
        let joined = |mut head: Vec<usize>, mut parts: Vec<Vec<usize>>| {
            parts.sort_unstable();
            for p in parts {
                head.push(p.len());
                head.extend(p);
            }
            head
        };
        let sweep = colour.len() + self.occurs.iter().map(Vec::len).sum::<usize>();
        let mut cells = count(&colour);
        loop {
            if self.left < sweep || clock::over(self.deadline) {
                return Err(OutOfWork);
            }
            self.left -= sweep;
            let mut rows = Vec::with_capacity(self.rows.len());
            for i in 0..self.rows.len() {
                let parts = (self.rows[i].iter())
                    .map(|(c, m)| [vec![*c], whole(m, &colour)].concat())
                    .collect();
                let sense = i.checked_sub(1).map_or(3, |i| match self.read.rows[i].0 {
                    ConstraintSense::Eq => 0,
                    ConstraintSense::Le => 1,
                    ConstraintSense::Ge => 2,
                });
                rows.push(self.number(joined(vec![2, sense], parts)));
            }
            let mut next = Vec::with_capacity(colour.len());
            for j in 0..colour.len() {
                let parts = (self.occurs[j].iter())
                    .map(|(i, c, power, rest)| {
                        [vec![*c, rows[*i], *power as usize], whole(rest, &colour)].concat()
                    })
                    .collect();
                next.push(self.number(joined(vec![3, colour[j]], parts)));
            }
            colour = next;
            let now = count(&colour);
            if now == cells {
                return Ok(colour);
            }
            cells = now;
        }
    }

    /// An automorphism that swaps `a` and `b`, if the refinement proposes one.
    fn swap(&mut self, a: usize, b: usize) -> Result<Option<Map>, OutOfWork> {
        if self.base[a] != self.base[b] {
            return Ok(None);
        }
        let (one, two) = (self.number(vec![4]), self.number(vec![5]));
        let (mut here, mut there) = (self.base.clone(), self.base.clone());
        (here[a], here[b]) = (one, two);
        (there[a], there[b]) = (two, one);
        let (here, there) = (self.refine(here)?, self.refine(there)?);
        let mut cells: BTreeMap<usize, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
        for j in 0..here.len() {
            cells.entry(here[j]).or_default().0.push(j);
            cells.entry(there[j]).or_default().1.push(j);
        }
        let mut p: Map = (0..here.len()).collect();
        for (from, to) in cells.values() {
            if from.len() != to.len() {
                return Ok(None);
            }
            // A cell that did not split: move as little as possible.
            let only = |of: &[usize], other: &[usize]| -> Vec<usize> {
                let rest = of.iter().filter(|j| other.binary_search(j).is_err());
                rest.copied().collect()
            };
            for (j, q) in only(from, to).into_iter().zip(only(to, from)) {
                p[j] = q;
            }
        }
        Ok((p[a] == b && p[b] == a && self.read.keeps(&p)).then_some(p))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{Expr, Model, SolveStatus, Var};

    /// Edges of six nodes and their weights.
    const EDGES: [(usize, usize, f64); 8] = [
        (0, 1, 3.0),
        (0, 2, 2.0),
        (1, 2, 4.0),
        (2, 3, 1.0),
        (3, 4, 3.0),
        (4, 5, 2.0),
        (3, 5, 2.0),
        (0, 5, 1.0),
    ];
    const N: usize = 6;
    const K: usize = 3;
    const INF: f64 = f64::INFINITY;

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    /// Nodes to three clusters that are alike: what is kept of the edges, less the squared
    /// sizes. The first 18 variables say which node is where. With `free`, some of the edges
    /// have no lower bound, though that matters to none.
    pub(crate) fn clusters(free: bool, more: &dyn Fn(&mut Model, &[Var]) -> Expr) -> Model {
        nodes(free, more).0
    }

    fn nodes(free: bool, more: &dyn Fn(&mut Model, &[Var]) -> Expr) -> (Model, Vec<Var>) {
        let mut m = Model::new();
        let x: Vec<Var> = (0..N * K)
            .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
            .collect();
        for i in 0..N {
            let all: Expr = (0..K).map(|k| 1.0 * x[i * K + k]).sum();
            m.add_constraint(1.0, all, 1.0).unwrap();
        }
        let mut cost = more(&mut m, &x);
        for k in 0..K {
            let s = m.add_var(VarType::Continuous, 0.0, 6.0).unwrap();
            let y = m.add_var(VarType::Continuous, -INF, INF).unwrap();
            let size: Expr = (0..N).map(|i| 1.0 * x[i * K + k]).sum();
            m.add_constraint(0.0, size - s, 0.0).unwrap();
            let mut kept = -1.0 * y;
            for (i, (a, b, w)) in EDGES.into_iter().enumerate() {
                let low = if free && (i + k) % 3 == 0 { -INF } else { 0.0 };
                let e = m.add_var(VarType::Continuous, low, INF).unwrap();
                for end in [a, b] {
                    m.add_constraint(-INF, e - x[end * K + k], 0.0).unwrap();
                }
                kept = kept + w * e;
            }
            m.add_constraint(0.0, kept, 0.0).unwrap();
            cost = cost + 0.4 * (s + 0.0).pow(2.0) - y;
        }
        m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
        (m, x)
    }

    pub(crate) fn plain(_: &mut Model, _: &[Var]) -> Expr {
        Expr::from(0.0)
    }

    fn all() -> impl Iterator<Item = [usize; N]> {
        (0..K.pow(N as u32)).map(|mut c| {
            std::array::from_fn(|_| {
                let k = c % K;
                c /= K;
                k
            })
        })
    }

    fn value(at: &[usize; N]) -> f64 {
        let size = |k| at.iter().filter(|a| **a == k).count() as f64;
        let kept = EDGES.iter().filter(|e| at[e.0] == at[e.1]).map(|e| e.2);
        0.4 * (0..K).map(|k| size(k).powi(2)).sum::<f64>() - kept.sum::<f64>()
    }

    fn allowed(m: &ModelRepr, at: &[usize; N]) -> bool {
        (at.iter().enumerate()).all(|(i, k)| m.variables[i * K + k].ub[0] == 1.0)
    }

    /// The sets of nodes, whatever their numbers.
    fn sets(at: &[usize; N]) -> BTreeSet<Vec<usize>> {
        (0..K)
            .map(|k| (0..N).filter(|&i| at[i] == k).collect())
            .collect()
    }

    /// Every partition is still there, fewer numberings are, and the image of any point is
    /// one of them. A free edge is found to be nonnegative first.
    #[test]
    fn every_partition_keeps_a_numbering() {
        for free in [false, true] {
            let m = repr(&clusters(free, &plain));
            let own = numbered(&m, &[], None).expect("three clusters");
            assert_eq!((own.clusters(), own.fixed), (vec![3], 3));
            let open = (0..8 * K).filter(|i| free && i % 8 % 3 == (3 - i / 8) % 3);
            assert_eq!(own.moved, open.count());
            let kept: Vec<_> = all().filter(|a| allowed(&own.model, a)).collect();
            assert!(kept.len() < K.pow(N as u32) / 2);
            let of = |a: &mut dyn Iterator<Item = [usize; N]>| -> BTreeSet<_> {
                a.map(|a| sets(&a)).collect()
            };
            assert_eq!(of(&mut kept.iter().copied()), of(&mut all()));
            for a in all() {
                let mut x = vec![0.0; m.n_vars];
                a.iter().enumerate().for_each(|(i, k)| x[i * K + k] = 1.0);
                let y = own.image(x);
                let b: [usize; N] =
                    std::array::from_fn(|i| (0..K).find(|k| y[i * K + k] == 1.0).unwrap());
                assert!(allowed(&own.model, &b), "{a:?} {b:?}");
                assert_eq!(sets(&a), sets(&b));
            }
        }
    }

    /// One changed coefficient: what is still found has the same optimum.
    #[test]
    fn near_misses_find_nothing_wrong() {
        type More = fn(&mut Model, &[Var]) -> Expr;
        let more: [(More, usize); 4] = [
            (|_, x| 1e-9 * x[4 * K + 2], 1),
            (|_, x| 0.1 * x[0] * x[1] + 0.1 * x[K], 0),
            (
                |_, x| (0..N * K).map(|j| (j % K + 1) as f64 * x[j]).sum(),
                0,
            ),
            (
                |m, x| {
                    // Not read, so its variables stay where they are.
                    let row = (x[0] + 0.0).exp() + (x[K] + 0.0).exp();
                    m.add_constraint(-INF, row, 9.0).unwrap();
                    Expr::from(0.0)
                },
                1,
            ),
        ];
        for (case, (more, fixed)) in more.into_iter().enumerate() {
            let m = repr(&clusters(false, &more));
            let own = numbered(&m, &[], None);
            assert_eq!(own.as_ref().map_or(0, |o| o.fixed), fixed, "{case}");
            let Some(own) = own else { continue };
            let cost = |a: &[usize; N]| {
                let extra = if case == 0 && a[4] == 2 { 1e-9 } else { 0.0 };
                value(a) + extra
            };
            let best =
                |a: &mut dyn Iterator<Item = [usize; N]>| a.map(|a| cost(&a)).fold(INF, f64::min);
            let (whole, less) = (
                best(&mut all()),
                best(&mut all().filter(|a| allowed(&own.model, a))),
            );
            assert_eq!(whole, less, "{case}");
        }
    }

    /// An edge that costs, that an equation holds down, or whose square is bounded keeps its
    /// bound; one that a row lets rise to -1.5 whatever the rest is gets that.
    #[test]
    fn only_a_bound_that_does_not_matter_moves() {
        for case in 0..4 {
            let mut m = Model::new();
            let x: Vec<Var> = (0..2)
                .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
                .collect();
            let e = m.add_var(VarType::Continuous, -INF, INF).unwrap();
            m.add_constraint(1.0, x[0] + x[1], 1.0).unwrap();
            let mut goal = -1.0 * e;
            match case {
                0 => goal = e - x[0],
                1 => drop(m.add_constraint(0.0, e + x[0], 0.0).unwrap()),
                2 => drop(m.add_constraint(-INF, (e + 0.0).pow(2.0), 4.0).unwrap()),
                _ => drop(m.add_constraint(-INF, 2.0 * e - x[0], -3.0).unwrap()),
            }
            if case < 3 {
                m.add_constraint(-INF, e - x[0], 0.0).unwrap();
            }
            m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
            let mut read = Read::of(&repr(&m), None).unwrap();
            read.dominated();
            assert_eq!(read.lo[2], if case == 3 { -1.5 } else { -INF }, "{case}");
        }
    }

    #[test]
    fn a_swap_that_is_none_is_refused() {
        let read = Read::of(&repr(&clusters(false, &plain)), None).unwrap();
        let same: Map = (0..read.lo.len()).collect();
        assert!(read.keeps(&same));
        let mut one = same.clone();
        one.swap(0, 1); // a node changes its cluster and its edges do not
        assert!(!read.keeps(&one));
        assert!(!read.keeps(&vec![0; same.len()]));
    }

    /// The same optimum by the convex method, from a start outside the smaller box too, and
    /// a model without a point stays one.
    #[test]
    fn the_solve_keeps_its_answer() {
        let best = all().map(|a| value(&a)).fold(INF, f64::min);
        for free in [false, true] {
            let (mut m, nodes) = nodes(free, &plain);
            for start in [false, true] {
                if start {
                    let x: Vec<(Var, f64)> = (nodes.iter().enumerate())
                        .map(|(j, v)| (*v, f64::from(u8::from(j % K == 2))))
                        .collect();
                    m.set_start(&x).unwrap();
                    m.forget();
                }
                let s = m.solve().unwrap();
                assert_eq!(s.status, SolveStatus::Optimal);
                assert!((s.objective.unwrap() - best).abs() < 1e-5);
                assert!(s.bound.unwrap() <= best + 1e-6);
            }
        }
        let none = clusters(false, &|m, x| {
            for k in 0..K {
                let size: Expr = (0..N).map(|i| 1.0 * x[i * K + k]).sum();
                m.add_constraint(-INF, size, 1.0).unwrap();
            }
            Expr::from(0.0)
        });
        assert_eq!(none.solve().unwrap().status, SolveStatus::Infeasible);
    }

    #[test]
    fn without_time_nothing_is_found() {
        let m = repr(&clusters(false, &plain));
        assert!(numbered(&m, &[], Some(Instant::now())).is_none());
    }
}
