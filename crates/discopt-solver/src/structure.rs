//! Which constraints or variables hold the blocks of a model together (#2610):
//! [`Model::find_coupling`] and [`Model::find_first_stage`].
//!
//! Everything here only proposes. Each proposal is measured on the model, so its blocks are
//! real ones, and the decompositions are exact for any choice: a poor one costs time.
//!
//! A proposal is judged by its white area (Bergner et al. 2015), the share of the matrix
//! that is in neither the border nor a block. A border that leaves blocks whose relaxation
//! is whole already comes last, because pricing such blocks gains nothing over an LP
//! (Geoffrion 1974). The proposals are rows of a kind (partitioning rows, one pattern of
//! coefficients, long ones), the rows between the stages of a staircase (columns in
//! reverse Cuthill-McKee order), the rows that a partition of the columns cuts (Fiduccia and
//! Mattheyses 1982), and a separator from a MILP over a coarsened graph (Kalamaris and
//! Maravelias 2026, arXiv:2611.23472).
//!
//! After `discopt/decomposition/dantzig_wolfe/detect.py`, `payoff.py`, `structure.py` and
//! `graph/separator.py`. Other than there, a constraint that is not linear may couple
//! blocks too, if it is a sum of terms of one block each.

use crate::blocks::{columns as reads, terms};
use crate::files::bad;
use crate::kept::Kept;
use crate::logic::{Logic, Writer};
use crate::lots::factors;
use crate::model::{first_part, sum_of};
use crate::{
    columns, Constr, Expr, Model, ModelError, ModelFile, ObjectiveSense, SolveStatus, Var,
};
use discopt_core::expr::{ConstraintSense, ModelRepr, VarType};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Duration;

/// Proposals that are kept.
const KEPT: usize = 10;
/// Kinds of rows that are tried in pairs.
const KINDS: usize = 24;
/// Steps over entries of the matrix before the search takes what it has: a count, so that
/// the answer does not depend on the machine.
const WORK: usize = 200_000_000;
/// The other ways are only tried while no border has less than this share of the rows.
const THIN: f64 = 0.2;
/// Vertices the separator is searched on, blocks it is asked for, the weight of a vertex in
/// it against an imbalance of one, and the limits of a search.
const VERTICES: usize = 60;
const PARTS: usize = 4;
const WEIGHT: f64 = 2.0;
const NODES: usize = 200;
const TIME: Duration = Duration::from_secs(30);
/// A vertex with more neighbours is not looked through for a partner.
const HUB: usize = 64;

/// Constraints or variables that hold the blocks of a model together.
#[derive(Clone, Debug)]
pub struct Structure<T> {
    /// The constraints to price, or the variables to choose first. Empty if the model
    /// falls into blocks as it is.
    pub linking: Vec<T>,
    /// The variables of each block that has a constraint of its own.
    pub blocks: Vec<Vec<Var>>,
    /// Higher is better, between 0 and 1. It orders the proposals and predicts no speed.
    pub score: f64,
    /// How it was found.
    pub found_by: &'static str,
    /// The blocks are knapsacks, each with copies of itself. Of 158 models with a border,
    /// branch and price was measured to beat a whole solve on these only
    /// (`docs/dev/performance-plan.md`, section 204).
    pub copies: bool,
}

/// A constraint of the model.
struct Row {
    slot: usize,
    /// Its rows in the form the solver reads.
    at: std::ops::Range<usize>,
    /// All columns it reads, and those of each of its terms.
    on: Vec<usize>,
    terms: Vec<Vec<usize>>,
    /// Its factors, if it is linear.
    linear: Option<Vec<(usize, f64)>>,
    lo: f64,
    hi: f64,
}

/// The model as sets of columns.
struct Shape {
    n: usize,
    integer: Vec<bool>,
    /// Integer and never negative.
    counts: Vec<bool>,
    rows: Vec<Row>,
    /// Terms of the objective and rows that are always inside the blocks.
    joined: Vec<Vec<usize>>,
}

/// The blocks that a set of linking rows or columns leaves.
struct Parts {
    /// The block of each column, `usize::MAX` for a linking one.
    of: Vec<usize>,
    count: usize,
}

fn root_of(parent: &mut [usize], mut j: usize) -> usize {
    while parent[j] != j {
        parent[j] = parent[parent[j]];
        j = parent[j];
    }
    j
}

impl Shape {
    fn of(model: &ModelRepr, slots: &[(usize, usize)]) -> Option<Shape> {
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let read = |id| -> Option<Vec<Vec<usize>>> {
            (terms(&model.arena, id).into_iter())
                .map(|t| Some(reads(&model.arena, t.1)?.into_iter().collect()))
                .collect()
        };
        let whole = |terms: &[Vec<usize>]| -> Vec<usize> {
            let all: BTreeSet<usize> = terms.iter().flatten().copied().collect();
            all.into_iter().collect()
        };
        let mut rows = Vec::new();
        let mut at = 0;
        for &(slot, count) in slots {
            let own = &model.constraints[at..at + count];
            at += count;
            let Some(first) = own.first() else { continue };
            let terms = read(first.body)?;
            let mut row = Row {
                slot,
                at: at - count..at,
                on: whole(&terms),
                terms,
                linear: factors(&model.arena, first.body)
                    .map(|f| f.0.into_iter().map(|(j, v)| (j, v.0)).collect()),
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
            };
            for c in own {
                if c.sense != ConstraintSense::Le {
                    row.lo = row.lo.max(c.rhs);
                }
                if c.sense != ConstraintSense::Ge {
                    row.hi = row.hi.min(c.rhs);
                }
            }
            rows.push(row);
        }
        let mut joined = read(model.objective)?;
        for c in &model.constraints[at..] {
            joined.push(reads(&model.arena, c.body)?.into_iter().collect());
        }
        let integer: Vec<bool> = (model.variables.iter())
            .map(|v| v.var_type != VarType::Continuous)
            .collect();
        let least = |j: usize| model.variables[j].lb[0] >= 0.0;
        Some(Shape {
            n: model.n_vars,
            counts: (0..model.n_vars).map(|j| integer[j] && least(j)).collect(),
            integer,
            rows,
            joined,
        })
    }

    /// The blocks without the rows of which `row` is true and the columns in `first`.
    fn parts(&self, row: &[bool], first: &[bool]) -> Parts {
        let mut parent: Vec<usize> = (0..self.n).collect();
        let mut join = |on: &[usize]| {
            let mut own = on.iter().filter(|j| !first[**j]);
            if let Some(&a) = own.next() {
                for &b in own {
                    let (a, b) = (root_of(&mut parent, a), root_of(&mut parent, b));
                    parent[a.max(b)] = a.min(b);
                }
            }
        };
        self.joined.iter().for_each(|on| join(on));
        for (r, linking) in self.rows.iter().zip(row) {
            match linking {
                true => r.terms.iter().for_each(|on| join(on)),
                false => join(&r.on),
            }
        }
        let mut number = BTreeMap::new();
        let of = (0..self.n)
            .map(|j| match first[j] {
                true => usize::MAX,
                false => {
                    let next = number.len();
                    *number.entry(root_of(&mut parent, j)).or_insert(next)
                }
            })
            .collect();
        Parts {
            of,
            count: number.len(),
        }
    }

    /// What the linking `row`s and `first` columns leave: the score, and the blocks that
    /// hold a row and two columns; `None` with fewer than two of these.
    fn judge(&self, row: &[bool], first: &[bool]) -> Option<(f64, Vec<Vec<usize>>)> {
        let parts = self.parts(row, first);
        let mut blocks = vec![Vec::new(); parts.count];
        for (j, &k) in parts.of.iter().enumerate().filter(|p| *p.1 != usize::MAX) {
            blocks[k].push(j);
        }
        let mut rows = vec![0usize; parts.count];
        let block = |on: &[usize]| on.iter().map(|&j| parts.of[j]).find(|k| *k != usize::MAX);
        let inner = || self.rows.iter().zip(row).filter(|r| !r.1).map(|r| r.0);
        inner()
            .filter_map(|r| block(&r.on))
            .for_each(|k| rows[k] += 1);
        let hard = self.hard(&parts, inner());
        let m = self.rows.len().max(1) as f64;
        let share = |of: &[bool], all: f64| of.iter().filter(|l| **l).count() as f64 / all;
        let border = share(row, m) + share(first, self.n.max(1) as f64);
        let area: f64 = (rows.iter().zip(&blocks))
            .map(|(r, c)| (r * c.len()) as f64)
            .sum();
        let kept: Vec<usize> = (0..parts.count)
            .filter(|&k| rows[k] > 0 && blocks[k].len() > 1)
            .collect();
        if kept.len() < 2 {
            return None;
        }
        let gain = kept.iter().filter(|&&k| hard[k]).count() as f64 / kept.len() as f64;
        let white = (1.0 - border - area / (m * self.n as f64)).max(0.0);
        let score = gain * (0.3 + 0.7 * white) + (1.0 - gain) * 0.2 * white;
        Some((
            score,
            kept.iter()
                .map(|&k| std::mem::take(&mut blocks[k]))
                .collect(),
        ))
    }

    /// Per block whether its relaxation may have corners that are not whole. It has none
    /// without integers, or as a network: factors of 1 and -1 with whole sides, and at
    /// most one of each sign per column.
    fn hard<'a>(&self, parts: &Parts, rows: impl Iterator<Item = &'a Row>) -> Vec<bool> {
        let mut hard = vec![false; parts.count];
        let mut curved = hard.clone();
        let mut signs = vec![[0u8; 2]; self.n];
        let own = |on: &[usize]| on.iter().map(|&j| parts.of[j]).find(|k| *k != usize::MAX);
        for r in rows {
            let Some(k) = own(&r.on) else { continue };
            let Some(linear) = &r.linear else {
                curved[k] = true;
                continue;
            };
            let whole = |v: f64| !v.is_finite() || v == v.round();
            if linear.iter().any(|t| t.1.abs() != 1.0) || !whole(r.lo) || !whole(r.hi) {
                hard[k] |= linear.len() > 1;
                continue;
            }
            for &(j, v) in linear {
                let sign = &mut signs[j][usize::from(v < 0.0)];
                *sign = sign.saturating_add(1);
            }
        }
        for (j, &k) in parts.of.iter().enumerate().filter(|p| *p.1 != usize::MAX) {
            hard[k] |= signs[j][0] > 1 || signs[j][1] > 1;
        }
        let mut whole = vec![false; parts.count];
        for (j, &k) in parts.of.iter().enumerate().filter(|p| *p.1 != usize::MAX) {
            whole[k] |= self.integer[j];
        }
        (0..parts.count)
            .map(|k| hard[k] && whole[k] || curved[k])
            .collect()
    }

    /// Rows `sum x = 1`, `>= 1` or `<= 1` over whole variables, by sense.
    fn units(&self) -> [Vec<usize>; 3] {
        let mut out = [Vec::new(), Vec::new(), Vec::new()];
        for (i, r) in self.rows.iter().enumerate() {
            let Some(linear) = &r.linear else { continue };
            let sign = linear.first().map_or(1.0, |t| t.1);
            let (lo, hi) = if sign < 0.0 {
                (-r.hi, -r.lo)
            } else {
                (r.lo, r.hi)
            };
            if linear.len() < 2
                || sign.abs() != 1.0
                || linear.iter().any(|t| t.1 != sign || !self.counts[t.0])
            {
                continue;
            }
            match (lo == 1.0, hi == 1.0) {
                (true, true) => out[0].push(i),
                (true, false) if hi == f64::INFINITY => out[1].push(i),
                (false, true) if lo == f64::NEG_INFINITY || lo == 0.0 => out[2].push(i),
                _ => {}
            }
        }
        out
    }

    /// The rows by what their factors and sides look like.
    fn kinds(&self) -> Vec<Vec<usize>> {
        let mut out: BTreeMap<(bool, u8, u8, [bool; 6]), Vec<usize>> = BTreeMap::new();
        for (i, r) in self.rows.iter().enumerate() {
            let ends = [r.lo.is_finite(), r.hi.is_finite()];
            let zero = r.lo == 0.0 || r.hi == 0.0;
            let key = match &r.linear {
                None => (false, 0, 0, [ends[0], ends[1], zero, false, false, false]),
                Some(linear) => {
                    let whole = linear.iter().filter(|t| self.integer[t.0]).count();
                    let kind = match whole {
                        0 => 0,
                        w if w == linear.len() => 1,
                        _ => 2,
                    };
                    let size = linear.first().map_or(1.0, |t| t.1.abs());
                    let factors = match linear.iter().all(|t| t.1.abs() == size) {
                        true if size == 1.0 => 0,
                        true => 1,
                        false => 2,
                    };
                    let sign = |s: f64| linear.iter().any(|t| t.1 * s > 0.0);
                    let two = linear.len() == 2;
                    let equal = r.lo == r.hi;
                    let ends = [ends[0], ends[1], zero, sign(1.0), sign(-1.0), two != equal];
                    (true, kind, factors * 2 + u8::from(two), ends)
                }
            };
            out.entry(key).or_default().push(i);
        }
        out.into_values().collect()
    }

    /// The rows between `stages` groups of columns in reverse Cuthill-McKee order.
    fn staircase(&self, stages: usize) -> Vec<usize> {
        let of: Vec<usize> = (0..self.rows.len())
            .filter(|&i| self.rows[i].on.len() > 1)
            .collect();
        let (n, all) = (self.n, self.n + of.len());
        let mut near: Vec<Vec<usize>> = vec![Vec::new(); all];
        for (k, &i) in of.iter().enumerate() {
            for &j in &self.rows[i].on {
                near[j].push(n + k);
                near[n + k].push(j);
            }
        }
        let place = cuthill_mckee(&near);
        // Rows that span the gap after each place.
        let ends: Vec<(usize, usize)> = (of.iter())
            .map(|&i| {
                let at = self.rows[i].on.iter().map(|&j| place[j]);
                (at.clone().min().unwrap_or(0), at.max().unwrap_or(0))
            })
            .collect();
        let mut spans = vec![0i64; all + 1];
        for &(a, b) in &ends {
            spans[a] += 1;
            spans[b] -= 1;
        }
        for p in 1..=all {
            spans[p] += spans[p - 1];
        }
        let width = all as f64 / stages as f64;
        let gaps: Vec<usize> = (1..stages)
            .map(|s| {
                let a = ((s as f64 - 0.4) * width) as usize;
                let z = (((s as f64 + 0.4) * width) as usize).clamp(a + 1, all.max(a + 1));
                (a..z.min(all)).min_by_key(|&p| spans[p]).unwrap_or(a)
            })
            .collect();
        (of.iter().zip(&ends))
            .filter(|(_, e)| gaps.iter().any(|&p| e.0 <= p && p < e.1))
            .map(|(&i, _)| i)
            .collect()
    }

    /// The rows that a partition of the columns into `k` groups of like size cuts.
    fn cut(&self, k: usize, work: &mut usize) -> Vec<usize> {
        // A row over most columns is cut by any partition and would only hide the others.
        let long = (self.n / 2).max(10);
        let nets: Vec<&[usize]> = (self.rows.iter())
            .map(|r| &r.on[..])
            .chain(self.joined.iter().map(|on| &on[..]))
            .filter(|on| on.len() > 1 && on.len() <= long)
            .collect();
        let mut groups: Vec<Vec<usize>> = vec![(0..self.n).collect()];
        while groups.len() < k && *work < WORK {
            groups.sort_by_key(|g| g.len());
            let g = groups.pop().expect("one group");
            if g.len() < 4 {
                groups.push(g);
                break;
            }
            let side = halve(&nets, &g, self.n, work);
            let half = |s: bool| {
                (g.iter().zip(&side))
                    .filter(move |t| *t.1 == s)
                    .map(|t| *t.0)
            };
            groups.push(half(false).collect());
            groups.push(half(true).collect());
        }
        let mut part = vec![0; self.n];
        for (t, g) in groups.iter().enumerate() {
            g.iter().for_each(|&j| part[j] = t);
        }
        (0..self.rows.len())
            .filter(|&i| {
                let on = &self.rows[i].on;
                on.iter().any(|&j| part[j] != part[on[0]])
            })
            .collect()
    }
}

/// The place of each vertex in reverse Cuthill-McKee order.
fn cuthill_mckee(near: &[Vec<usize>]) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::with_capacity(near.len());
    let mut by: Vec<usize> = (0..near.len()).collect();
    by.sort_by_key(|&v| (near[v].len(), v));
    let mut seen = vec![false; near.len()];
    // From `start` in rings, neighbours by rising degree.
    let walk = |start: usize, seen: &mut [bool]| -> Vec<usize> {
        let mut out = vec![start];
        seen[start] = true;
        let mut at = 0;
        while at < out.len() {
            let mut next: Vec<usize> = (near[out[at]].iter().copied())
                .filter(|&w| !seen[w])
                .collect();
            next.sort_by_key(|&w| (near[w].len(), w));
            for w in next {
                if !std::mem::replace(&mut seen[w], true) {
                    out.push(w);
                }
            }
            at += 1;
        }
        out
    };
    for v in by {
        if seen[v] {
            continue;
        }
        // Twice to the far end, which gives a start near the rim of the graph.
        let mut start = v;
        for _ in 0..2 {
            let ring = walk(start, &mut seen);
            start = *ring.last().expect("the start");
            ring.iter().for_each(|&w| seen[w] = false);
        }
        order.extend(walk(start, &mut seen));
    }
    let mut place = vec![0; near.len()];
    for (p, &v) in order.iter().rev().enumerate() {
        place[v] = p;
    }
    place
}

/// The side of each of `own` in a bisection, each side 0.4 to 0.6 of them, that few `nets` cross:
/// passes of Fiduccia and Mattheyses from a breadth-first start.
fn halve(nets: &[&[usize]], own: &[usize], n: usize, work: &mut usize) -> Vec<bool> {
    let mut at = vec![usize::MAX; n];
    own.iter().enumerate().for_each(|(t, &j)| at[j] = t);
    let pins: Vec<Vec<usize>> = (nets.iter())
        .map(|net| {
            let inside = net.iter().map(|&j| at[j]).filter(|t| *t != usize::MAX);
            inside.collect::<Vec<usize>>()
        })
        .filter(|p| p.len() > 1)
        .collect();
    *work += nets.iter().map(|p| p.len()).sum::<usize>();
    let size = own.len();
    let mut of: Vec<Vec<usize>> = vec![Vec::new(); size];
    for (e, p) in pins.iter().enumerate() {
        p.iter().for_each(|&v| of[v].push(e));
    }
    let mut side = vec![true; size];
    let (mut queue, mut seen, mut read) = (Vec::new(), vec![false; size], vec![false; pins.len()]);
    let (mut head, mut start) = (0, 0);
    for _ in 0..size / 2 {
        if head == queue.len() {
            while seen[start] {
                start += 1;
            }
            seen[start] = true;
            queue.push(start);
        }
        let v: usize = queue[head];
        head += 1;
        side[v] = false;
        for &e in &of[v] {
            if !std::mem::replace(&mut read[e], true) {
                for &w in &pins[e] {
                    if !std::mem::replace(&mut seen[w], true) {
                        queue.push(w);
                    }
                }
            }
        }
    }
    let least = (0.4 * size as f64).floor() as usize;
    let entries: usize = pins.iter().map(Vec::len).sum();
    for _ in 0..8 {
        *work += entries + size;
        let mut count: Vec<[usize; 2]> = (pins.iter())
            .map(|p| {
                let on = p.iter().filter(|&&v| side[v]).count();
                [p.len() - on, on]
            })
            .collect();
        // Nets that a move of `v` closes, less those it opens.
        let gain = |v: usize, count: &[[usize; 2]], side: &[bool]| -> i64 {
            let s = usize::from(side[v]);
            (of[v].iter())
                .map(|&e| i64::from(count[e][s] == 1) - i64::from(count[e][1 - s] == 0))
                .sum()
        };
        let mut gains: Vec<i64> = (0..size).map(|v| gain(v, &count, &side)).collect();
        let mut open: BTreeSet<(i64, usize)> = (0..size).map(|v| (-gains[v], v)).collect();
        let mut sizes = [0, 0];
        side.iter().for_each(|&s| sizes[usize::from(s)] += 1);
        let (mut moved, mut total, mut best) = (Vec::new(), 0, (0, 0));
        while let Some((_, v)) = open.pop_first() {
            let s = usize::from(side[v]);
            if *work > WORK {
                break;
            }
            if sizes[s] <= least || sizes[1 - s] + 1 > size - least {
                continue;
            }
            side[v] = !side[v];
            sizes[s] -= 1;
            sizes[1 - s] += 1;
            total += gains[v];
            moved.push(v);
            let mut touched = BTreeSet::new();
            for &e in &of[v] {
                // Only then does the move change what another pin gains.
                if count[e][0].min(count[e][1]) <= 2 {
                    touched.extend(pins[e].iter().copied());
                }
                count[e][s] -= 1;
                count[e][1 - s] += 1;
            }
            *work += 1 + touched.iter().map(|&w| of[w].len()).sum::<usize>();
            for w in touched {
                if open.remove(&(-gains[w], w)) {
                    gains[w] = gain(w, &count, &side);
                    open.insert((-gains[w], w));
                }
            }
            if total > best.0 {
                best = (total, moved.len());
            }
        }
        moved[best.1..].iter().for_each(|&v| side[v] = !side[v]);
        if best.0 <= 0 || *work > WORK {
            break;
        }
    }
    side
}

/// A graph whose vertices are single columns or rows, or groups of them.
struct Graph {
    /// The group of each vertex there was at first.
    group: Vec<usize>,
    weight: Vec<usize>,
    edges: BTreeMap<(usize, usize), usize>,
}

impl Graph {
    /// Vertices that meet in one of `cliques`; `None` if that takes too many steps.
    fn of(n: usize, cliques: &[Vec<usize>], work: &mut usize) -> Option<Graph> {
        *work += cliques.iter().map(|c| c.len() * c.len()).sum::<usize>();
        if *work > WORK / 10 {
            return None;
        }
        let mut edges = BTreeMap::new();
        for c in cliques {
            for (k, &a) in c.iter().enumerate() {
                for &b in &c[k + 1..] {
                    *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
        }
        Some(Graph {
            group: (0..n).collect(),
            weight: vec![1; n],
            edges,
        })
    }

    /// Merge pairs of a kind that share the most, or whose neighbours do, until few are left
    /// (heavy-edge matching, Karypis and Kumar 1998).
    fn coarsen(&mut self, mut kind: Vec<usize>) {
        while self.weight.len() > VERTICES {
            let n = self.weight.len();
            let mut near: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
            for (&(a, b), &w) in &self.edges {
                near[a].push((b, w));
                near[b].push((a, w));
            }
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by_key(|&v| (near[v].len(), v));
            let mut mate = vec![usize::MAX; n];
            for v in order {
                if mate[v] != usize::MAX {
                    continue;
                }
                mate[v] = v;
                let free = |u: usize| mate[u] == usize::MAX && kind[u] == kind[v];
                let mut score: BTreeMap<usize, usize> =
                    near[v].iter().copied().filter(|e| free(e.0)).collect();
                if score.is_empty() {
                    for &(x, w) in near[v].iter().filter(|e| near[e.0].len() <= HUB) {
                        for &(u, w2) in near[x].iter().filter(|e| e.0 != v && free(e.0)) {
                            *score.entry(u).or_insert(0) += w.min(w2);
                        }
                    }
                }
                let better = |u: &usize| (std::cmp::Reverse(score[u]), self.weight[*u], *u);
                if let Some(&u) = score.keys().min_by_key(|u| better(u)) {
                    (mate[v], mate[u]) = (u, v);
                }
            }
            let mut to = vec![0; n];
            let mut count = 0;
            for v in 0..n {
                to[v] = if mate[v] < v { to[mate[v]] } else { count };
                count += usize::from(mate[v] >= v);
            }
            if count == n {
                break;
            }
            let (mut weight, mut kinds) = (vec![0; count], vec![0; count]);
            for v in 0..n {
                weight[to[v]] += self.weight[v];
                kinds[to[v]] = kind[v];
            }
            let mut edges = BTreeMap::new();
            for (&(a, b), &w) in &self.edges {
                let (a, b) = (to[a], to[b]);
                if a != b {
                    *edges.entry((a.min(b), a.max(b))).or_insert(0) += w;
                }
            }
            self.group.iter_mut().for_each(|g| *g = to[*g]);
            (self.weight, self.edges, kind) = (weight, edges, kinds);
        }
    }

    /// Vertices without which the rest falls into `parts` of like weight, of least weight
    /// themselves. Vertex `v` may only be in the parts up to `v`, as their names mean
    /// nothing.
    fn separator(&self, parts: usize) -> Result<Option<Vec<bool>>, ModelError> {
        let n = self.weight.len();
        let mut m = Model::new();
        let mut binary = |most: f64| m.add_var(VarType::Binary, 0.0, most);
        let mut out = Vec::new();
        let mut within = Vec::new();
        for v in 0..n {
            out.push(binary(1.0)?);
            let own = (0..parts).map(|c| binary(f64::from(u8::from(c <= v))));
            within.push(own.collect::<Result<Vec<Var>, _>>()?);
        }
        let none = f64::NEG_INFINITY;
        for v in 0..n {
            let all: Expr = within[v].iter().chain([&out[v]]).map(|&x| 1.0 * x).sum();
            m.add_constraint(1.0, all, 1.0)?;
        }
        for &(a, b) in self.edges.keys() {
            for c in 0..parts {
                let apart = within[a][c] - within[b][c];
                let border = out[a] + out[b];
                m.add_constraint(none, apart.clone() - border.clone(), 0.0)?;
                m.add_constraint(0.0, apart + border, f64::INFINITY)?;
            }
        }
        let all: f64 = self.weight.iter().sum::<usize>() as f64;
        let mut size = Vec::new();
        for c in 0..parts {
            let s = m.add_var(VarType::Continuous, 1.0, all)?;
            let here = within.iter().zip(&self.weight);
            let sum: Expr = here.map(|(w, &size)| size as f64 * w[c]).sum();
            m.add_constraint(0.0, sum - s, 0.0)?;
            size.push(s);
        }
        let mut cost: Expr = (0..n)
            .map(|v| WEIGHT * self.weight[v] as f64 * out[v])
            .sum();
        for a in 0..parts {
            for b in a + 1..parts {
                let d = m.add_var(VarType::Continuous, 0.0, all)?;
                m.add_constraint(none, size[a] - size[b] - d, 0.0)?;
                m.add_constraint(none, size[b] - size[a] - d, 0.0)?;
                cost += 1.0 / (parts - 1) as f64 * d;
            }
        }
        m.set_objective(ObjectiveSense::Minimize, cost)?;
        m.set_option("max_nodes", NODES as f64)?;
        m.set_option("threads", 1)?;
        m.set_option("time_limit", TIME.as_secs_f64())?;
        let s = m.solve()?;
        if s.status == SolveStatus::Infeasible || s.objective.is_none() {
            return Ok(None);
        }
        let chosen = out.iter().map(|&v| s.value(v).map(|x| x > 0.5));
        chosen.collect::<Result<Vec<bool>, _>>().map(Some)
    }
}

/// A score, how it was found, and the blocks.
type Judged = (f64, &'static str, Vec<Vec<usize>>);

/// A search over linking rows (`true`) or columns, by what was tried.
struct Search<'a> {
    shape: &'a Shape,
    rows: bool,
    found: HashMap<Vec<usize>, Judged>,
    tried: BTreeSet<Vec<usize>>,
    work: usize,
}

impl Search<'_> {
    fn propose(&mut self, linking: &[usize], how: &'static str) {
        let mut key = linking.to_vec();
        key.sort_unstable();
        key.dedup();
        let (m, n) = (self.shape.rows.len(), self.shape.n);
        let all = if self.rows { m } else { n };
        // Rows alone are a decomposition only if something is left to price.
        if key.len() == all || self.work > WORK || !self.tried.insert(key.clone()) {
            return;
        }
        self.work += n + self.shape.rows.iter().map(|r| r.on.len()).sum::<usize>();
        let mark = |here: bool, size: usize| {
            let mut out = vec![false; size];
            if here {
                key.iter().for_each(|&k| out[k] = true);
            }
            out
        };
        let judged = self.shape.judge(&mark(self.rows, m), &mark(!self.rows, n));
        if let Some((score, blocks)) = judged {
            self.found.insert(key, (score, how, blocks));
        }
    }

    /// Whether some proposal has a small border.
    fn thin(&self) -> bool {
        let all = if self.rows {
            self.shape.rows.len()
        } else {
            self.shape.n
        };
        self.found
            .keys()
            .any(|k| k.len() as f64 <= THIN * all as f64)
    }

    fn separators(&mut self) -> Result<(), ModelError> {
        let shape = self.shape;
        let mut on: Vec<Vec<usize>> = shape.rows.iter().map(|r| r.on.clone()).collect();
        let kind: Vec<usize>;
        if self.rows {
            // Rows meet in columns; rows over like columns are of a kind.
            let mut of = vec![Vec::new(); shape.n];
            for (i, r) in on.iter().enumerate() {
                r.iter().for_each(|&j| of[j].push(i));
            }
            let mut by = BTreeMap::new();
            for (k, rows) in shape.kinds().into_iter().enumerate() {
                rows.into_iter().for_each(|i| {
                    by.insert(i, k);
                });
            }
            kind = by.into_values().collect();
            on = of;
        } else {
            on.extend(shape.joined.iter().cloned());
            let mut signature: Vec<(bool, Vec<usize>)> =
                shape.integer.iter().map(|&i| (i, Vec::new())).collect();
            for (k, rows) in shape.kinds().into_iter().enumerate() {
                for j in rows.iter().flat_map(|&i| &shape.rows[i].on) {
                    signature[*j].1.push(k);
                }
            }
            let mut number = BTreeMap::new();
            kind = (signature.into_iter())
                .map(|s| {
                    let next = number.len();
                    *number.entry(s).or_insert(next)
                })
                .collect();
        }
        // What nothing touches would be a part of its own.
        let busy: Vec<usize> = (0..kind.len())
            .filter(|&v| match self.rows {
                true => !shape.rows[v].on.is_empty(),
                false => on.iter().any(|c| c.contains(&v)),
            })
            .collect();
        let mut at = vec![usize::MAX; kind.len()];
        busy.iter().enumerate().for_each(|(t, &v)| at[v] = t);
        on.iter_mut()
            .for_each(|c| c.iter_mut().for_each(|v| *v = at[*v]));
        let Some(mut graph) = Graph::of(busy.len(), &on, &mut self.work) else {
            return Ok(());
        };
        graph.coarsen(busy.iter().map(|&v| kind[v]).collect());
        if graph.weight.len() > 4 * VERTICES {
            return Ok(());
        }
        let mut most = 1;
        for parts in 2..=PARTS.min(graph.weight.len()) {
            if parts <= most {
                continue;
            }
            let Some(out) = graph.separator(parts)? else {
                continue;
            };
            let linking: Vec<usize> = (busy.iter().zip(&graph.group))
                .filter(|(_, g)| out[**g])
                .map(|(&v, _)| v)
                .collect();
            // Half of the model in the border splits it, but is of no use.
            if 2 * linking.len() <= busy.len() {
                self.propose(&linking, "separator");
                most = most.max(self.found.get(&linking).map_or(0, |f| f.2.len()));
            }
        }
        Ok(())
    }

    /// The proposals, best first.
    fn ranked(self) -> Vec<(Vec<usize>, Judged)> {
        let mut out: Vec<_> = self.found.into_iter().collect();
        // Partitioning rows are what the branching and the cuts are made for: they win a
        // near tie.
        let of = |(_, s): &(Vec<usize>, Judged)| {
            s.0 + if s.1 == "partitioning rows" {
                0.05
            } else {
                0.0
            }
        };
        out.sort_by(|a, b| of(b).total_cmp(&of(a)).then_with(|| a.0.cmp(&b.0)));
        out.truncate(KEPT);
        out
    }
}

/// Without digits and brackets, so that the rows of one family are called the same.
fn stem(name: &str) -> String {
    let mark = |c: char| c.is_ascii_digit() || "_[]().,-".contains(c);
    let mut out = String::new();
    for c in name.chars() {
        match mark(c) {
            false => out.push(c),
            true if !out.ends_with('#') => out.push('#'),
            true => {}
        }
    }
    out
}

impl Model {
    /// Constraints that hold blocks of the model together, for
    /// [`solve_dantzig_wolfe`](Self::solve_dantzig_wolfe) and
    /// [`solve_lagrangian`](Self::solve_lagrangian), best first; none if no set of
    /// constraints was found that leaves two blocks. One with an empty list stands for a
    /// model in blocks that nothing connects.
    ///
    /// ```
    /// use discopt_solver::{Model, ObjectiveSense, VarType};
    ///
    /// // Three items in two knapsacks, each item once.
    /// let mut m = Model::new();
    /// let x: Vec<_> = (0..6)
    ///     .map(|_| m.add_var(VarType::Binary, 0.0, 1.0))
    ///     .collect::<Result<_, _>>()?;
    /// for k in 0..2 {
    ///     let load = 3.0 * x[3 * k] + 4.0 * x[3 * k + 1] + 5.0 * x[3 * k + 2];
    ///     m.add_constraint(f64::NEG_INFINITY, load, 8.0)?;
    /// }
    /// let once = (0..3)
    ///     .map(|i| m.add_constraint(1.0, x[i] + x[i + 3], 1.0))
    ///     .collect::<Result<Vec<_>, _>>()?;
    /// m.set_objective(ObjectiveSense::Minimize, 2.0 * x[0] + x[4] + 3.0 * x[5])?;
    /// let found = &m.find_coupling()?[0];
    /// assert_eq!((&found.linking, found.blocks.len()), (&once, 2));
    /// assert_eq!(m.solve_dantzig_wolfe(&found.linking)?.objective, Some(1.0));
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn find_coupling(&self) -> Result<Vec<Structure<Constr>>, ModelError> {
        self.coupling_by(&[])
    }

    /// [`find_coupling`](Self::find_coupling) with the names of the constraints, by slot:
    /// families of names are one more thing to go by.
    pub(crate) fn coupling_by(
        &self,
        names: &[(String, Constr)],
    ) -> Result<Vec<Structure<Constr>>, ModelError> {
        let Some(seen) = self.shape()? else {
            return Ok(Vec::new());
        };
        let shape = &seen.shape;
        let mut s = Search {
            shape,
            rows: true,
            found: HashMap::new(),
            tried: BTreeSet::new(),
            work: 0,
        };
        s.propose(&[], "no coupling");
        if s.found.is_empty() {
            let units = shape.units();
            for u in &units {
                s.propose(u, "partitioning rows");
            }
            s.propose(&units.concat(), "partitioning rows");
            let mut families = Vec::new();
            if !names.is_empty() {
                let at: HashMap<usize, usize> = (shape.rows.iter().enumerate())
                    .map(|(i, r)| (r.slot, i))
                    .collect();
                let mut by: BTreeMap<String, Vec<usize>> = BTreeMap::new();
                for (name, c) in names {
                    if let Some(&i) = at.get(&c.slot) {
                        by.entry(stem(name)).or_default().push(i);
                    }
                }
                families.push(by.into_values().collect());
            }
            families.push(shape.kinds());
            for mut kinds in families {
                kinds.sort_by_key(|k: &Vec<usize>| k.len());
                kinds.truncate(KINDS);
                kinds.iter().for_each(|k| s.propose(k, "rows of a kind"));
                for (t, a) in kinds.iter().enumerate() {
                    for b in &kinds[t + 1..] {
                        s.propose(&[&a[..], b].concat(), "rows of a kind");
                    }
                }
            }
            let sizes: BTreeSet<usize> = shape.rows.iter().map(|r| r.on.len()).collect();
            for &least in sizes.iter().rev().take(8) {
                let long: Vec<usize> = (0..shape.rows.len())
                    .filter(|&i| shape.rows[i].on.len() >= least)
                    .collect();
                s.propose(&long, "long rows");
            }
        }
        if !s.thin() && shape.n > 3 {
            for stages in [2, 4, 8] {
                s.propose(&shape.staircase(stages), "staircase");
            }
            for k in [2, 4, 8, 16] {
                if k <= shape.n / 4 && s.work < WORK {
                    let cut = shape.cut(k, &mut s.work);
                    s.propose(&cut, "partition of the columns");
                }
            }
            s.separators()?;
        }
        let row = |&i: &usize| shape.rows[i].slot;
        let rows =
            |linking: &[usize]| (linking.iter().flat_map(|&i| shape.rows[i].at.clone())).collect();
        let of = |blocks: Vec<Vec<usize>>| self.vars_of(&seen.columns, blocks);
        Ok((s.ranked().into_iter())
            .map(|(linking, (score, found_by, blocks))| Structure {
                copies: columns::knapsack_copies(&seen.model, &rows(&linking)),
                linking: (linking.iter().map(row))
                    .map(|slot| Constr {
                        model: self.id,
                        slot,
                    })
                    .collect(),
                blocks: of(blocks),
                score,
                found_by,
            })
            .collect())
    }

    /// Variables without which the model falls into blocks, for
    /// [`solve_benders`](Self::solve_benders), best first: the integer variables if that
    /// does it, and separators of the graph in which two variables meet that share a
    /// constraint or a term.
    pub fn find_first_stage(&self) -> Result<Vec<Structure<Var>>, ModelError> {
        let Some(seen) = self.shape()? else {
            return Ok(Vec::new());
        };
        let shape = &seen.shape;
        let mut s = Search {
            shape,
            rows: false,
            found: HashMap::new(),
            tried: BTreeSet::new(),
            work: 0,
        };
        s.propose(&[], "no coupling");
        if s.found.is_empty() {
            let integer: Vec<usize> = (0..shape.n).filter(|&j| shape.integer[j]).collect();
            if !integer.is_empty() {
                s.propose(&integer, "integer variables");
            }
            s.separators()?;
        }
        Ok((s.ranked().into_iter())
            .map(|(linking, (score, found_by, blocks))| Structure {
                linking: self.vars_of(&seen.columns, vec![linking]).remove(0),
                blocks: self.vars_of(&seen.columns, blocks),
                score,
                found_by,
                copies: false,
            })
            .collect())
    }

    /// The variables of columns; those the model wrote itself, or that are deleted, have
    /// none.
    fn vars_of(&self, columns: &[usize], groups: Vec<Vec<usize>>) -> Vec<Vec<Var>> {
        let var = |j: usize| {
            let slot = *columns.get(j)?;
            self.vars[slot]?;
            let model = self.id;
            Some(Var { model, slot })
        };
        (groups.into_iter())
            .map(|g| g.into_iter().filter_map(var).collect())
            .collect()
    }

    /// The form the solver reads, by what each of its parts reads; `None` if that has
    /// array-valued parts.
    fn shape(&self) -> Result<Option<Seen>, ModelError> {
        let (mut base, places) = Kept::of(self, None).split();
        let logic = self.logic(&mut base.arena, &places)?;
        let (lowered, open) = first_part(base, logic)?;
        let mut w = Writer::new(lowered.model().clone());
        // A condition that is no rows connects what is in it as one row would.
        for item in &open {
            let Logic::Either { alternatives, .. } = item else {
                continue;
            };
            let (mut terms, mut rest) = (Vec::new(), Vec::new());
            for row in alternatives.iter().flatten() {
                terms.extend(row.terms.iter().map(|t| (t.0, 1.0)));
                rest.extend(row.rest);
            }
            terms.sort_unstable_by_key(|t| t.0);
            terms.dedup_by_key(|t| t.0);
            let rest = (!rest.is_empty()).then(|| sum_of(&mut w.model.arena, rest));
            w.whole_row(&terms, rest, f64::NEG_INFINITY, 0.0, "a condition");
        }
        let model = w.model;
        let count = |&slot: &usize| (slot, places.rows[slot].map_or(0, |r| r.1));
        let slots: Vec<(usize, usize)> = places.order.iter().map(count).collect();
        Ok(Shape::of(&model, &slots).map(|shape| Seen {
            shape,
            model: model.clone(),
            columns: places.columns,
        }))
    }
}

/// A model as [`Model::find_coupling`] sees it.
struct Seen {
    shape: Shape,
    model: ModelRepr,
    /// The slot of each column.
    columns: Vec<usize>,
}

impl ModelFile {
    /// [`Model::find_coupling`], which also goes by families of names here: constraints
    /// whose names differ in their numbers only.
    pub fn find_coupling(&self) -> Result<Vec<Structure<Constr>>, ModelError> {
        self.model.coupling_by(&self.constraints)
    }

    /// The decomposition with the constraints `coupling` in the master as the text of a
    /// `.dec` file, the format of GCG and SCIP. SOS sets, indicators and disjunctions are
    /// not in it.
    pub fn to_dec(&self, coupling: &[Constr]) -> Result<String, ModelError> {
        let slots = (coupling.iter())
            .map(|&c| self.model.row(c))
            .collect::<Result<BTreeSet<usize>, _>>()?;
        let seen = self.model.shape()?.ok_or_else(|| bad("no scalar model"))?;
        let names = self.row_names(&seen.shape)?;
        if slots
            .iter()
            .any(|s| seen.shape.rows.iter().all(|r| r.slot != *s))
        {
            return Err(bad("only constraints with sides can be priced"));
        }
        let mut name = HashMap::new();
        for (text, i) in &names {
            if text.is_empty() || text.contains(char::is_whitespace) {
                return Err(bad(format!("`{text}` is no name for a .dec file")));
            }
            name.insert(*i, *text);
        }
        let linking: Vec<bool> = (seen.shape.rows.iter())
            .map(|r| slots.contains(&r.slot))
            .collect();
        let parts = seen.shape.parts(&linking, &vec![false; seen.shape.n]);
        let mut blocks: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
        let mut master = Vec::new();
        for (i, row) in seen.shape.rows.iter().enumerate() {
            let text = *name
                .get(&i)
                .ok_or_else(|| bad("a constraint has no name"))?;
            match linking[i] {
                true => master.push(text),
                // One without variables fits anywhere.
                false => (blocks.entry(row.on.first().map_or(0, |&j| parts.of[j])))
                    .or_default()
                    .push(text),
            }
        }
        let mut out = format!("PRESOLVED\n0\nNBLOCKS\n{}\n", blocks.len());
        for (k, names) in blocks.values().enumerate() {
            out += &format!("BLOCK {}\n{}\n", k + 1, names.join("\n"));
        }
        out += "MASTERCONSS\n";
        master.iter().for_each(|text| out += &format!("{text}\n"));
        Ok(out)
    }

    /// The constraints that the text of a `.dec` file has in the master. A file that names
    /// a constraint the model does not have, leaves one out, or whose blocks share a
    /// variable is refused; one that lists only the master may do so.
    pub fn from_dec(&self, text: &str) -> Result<Vec<Constr>, ModelError> {
        enum At {
            Outside,
            Number(&'static str),
            Block(usize),
            Master,
        }
        let seen = self.model.shape()?.ok_or_else(|| bad("no scalar model"))?;
        let shape = &seen.shape;
        let names = self.row_names(shape)?;
        // The block of each row, `None` for the master.
        let mut of: Vec<Option<Option<usize>>> = vec![None; shape.rows.len()];
        let (mut at, mut count, mut blocks) = (At::Outside, None, BTreeSet::new());
        for line in text.lines() {
            let line = line.split('\\').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let upper = line.to_ascii_uppercase();
            let mut words = upper.split_whitespace();
            let word = words.next().unwrap_or("");
            let rest: Vec<&str> = words.collect();
            match (word, &rest[..]) {
                ("PRESOLVED", []) => at = At::Number("PRESOLVED"),
                ("NBLOCKS", []) => at = At::Number("NBLOCKS"),
                ("BLOCK", [k]) => {
                    let k = k.parse().map_err(|_| bad(format!("`{line}`")))?;
                    if !blocks.insert(k) {
                        return Err(bad(format!("block {k} is there twice")));
                    }
                    at = At::Block(k);
                }
                ("MASTERCONSS", []) => at = At::Master,
                _ => {
                    let block = match at {
                        At::Outside => return Err(bad(format!("`{line}` is in no section"))),
                        At::Number(what) => {
                            let v: usize = line.parse().map_err(|_| bad(format!("`{line}`")))?;
                            match what {
                                "NBLOCKS" => count = Some(v),
                                _ if v != 0 => {
                                    return Err(bad("the file is about the presolved model"))
                                }
                                _ => {}
                            }
                            at = At::Outside;
                            continue;
                        }
                        At::Block(k) => Some(k),
                        At::Master => None,
                    };
                    let Some(&i) = names.get(line) else {
                        // One without sides, or that is not a row, may be in a block.
                        let known = self.constraint(line).is_some();
                        if known && block.is_some() {
                            continue;
                        }
                        let why = if known {
                            "priced"
                        } else {
                            "found in the model"
                        };
                        return Err(bad(format!("`{line}` cannot be {why}")));
                    };
                    if of[i].replace(block).is_some_and(|old| old != block) {
                        return Err(bad(format!("`{line}` is in two places")));
                    }
                }
            }
        }
        if count.is_some_and(|n| !blocks.is_empty() && n != blocks.len()) {
            return Err(bad("NBLOCKS is not the number of blocks"));
        }
        let linking: Vec<bool> = of.iter().map(|b| *b == Some(None)).collect();
        if !blocks.is_empty() {
            let parts = shape.parts(&linking, &vec![false; shape.n]);
            let mut named = HashMap::new();
            let text = |i: usize| names.iter().find(|t| *t.1 == i).map_or("", |t| t.0);
            for (i, b) in of.iter().enumerate() {
                let Some(b) = b else {
                    return Err(bad(format!("`{}` is in no block", text(i))));
                };
                if let (Some(b), Some(&j)) = (b, shape.rows[i].on.first()) {
                    if *named.entry(parts.of[j]).or_insert(*b) != *b {
                        return Err(bad(format!(
                            "a variable or term connects the block of `{}` to another",
                            text(i)
                        )));
                    }
                }
            }
        }
        let model = self.model.id;
        Ok((shape.rows.iter().zip(&linking))
            .filter(|r| *r.1)
            .map(|(r, _)| Constr {
                model,
                slot: r.slot,
            })
            .collect())
    }

    /// The row of each name. Two of one name are refused.
    fn row_names(&self, shape: &Shape) -> Result<HashMap<&str, usize>, ModelError> {
        let at: HashMap<usize, usize> = (shape.rows.iter().enumerate())
            .map(|(i, r)| (r.slot, i))
            .collect();
        let mut out = HashMap::new();
        for (name, c) in &self.constraints {
            if let Some(&i) = at.get(&c.slot) {
                if out.insert(&name[..], i).is_some() {
                    return Err(bad(format!("two constraints are called `{name}`")));
                }
            }
        }
        Ok(out)
    }
}
