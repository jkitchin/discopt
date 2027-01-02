//! Models in few variables with many terms in a row, such as trained surrogates, by a tree that
//! bounds each row as a whole.
//!
//! A relaxation has a column for each term, and bounds it alone. A Gaussian process with 100
//! data points has 100 bells with weights of both signs, which nearly cancel. The bound of their sum
//! from the bounds of each is off by the sum of all weights, until a box is so small that each bell is
//! a line on it; the tree also splits on columns that only follow from the few true variables.
//!
//! Here the tree splits the true variables alone, and each row is its Taylor polynomial of degree 3
//! at the middle of the box, with a bound for the rest ([`crate::taylor`]). The derivatives of all
//! terms are added first, so what cancels does so before anything is bounded. What is missed falls with
//! the fourth power of the box. Columns that equations define by others are no variables here: they
//! are written out.
//!
//! On a box, each row gives a bound and cuts the box by its linear part. What none of them closes
//! may still fall by a weighted sum of them, with the weights of a linear program on their linear parts.
//! It is taken of the whole rows, so a wrong weight makes it weak and not false.

use crate::linear::gap_closed;
use crate::taylor::{Form, Program, Writer, MOST};
use crate::{PounceLocal, Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{LocalSolver, SolveMethod};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{
    BinOp, ConstraintSense, ExprId, ExprNode, ModelRepr, ObjectiveSense, UnOp, VarType,
};
use discopt_core::lp::simplex::primal::solve_lp_cols;
use discopt_core::lp::simplex::{LpStatus, SimplexOptions, SparseCols};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// Most columns and rows of a model that is read.
const COLUMNS: usize = 20_000;
/// A model has to have this many terms for each of its variables: with few, a relaxation is as good.
const TERMS: usize = 10;
/// Most levels of columns that are written out.
const LEVELS: usize = 100;
/// A bound from here on is none.
const WIDE: f64 = 1e6;
/// Part of the time for this, unless the tree is on its way to end in the rest.
const SHARE: u32 = 2;
/// From `EARLY` boxes on, a tree that would need more than `BOXES` at the rate so far is given up:
/// that is one that splits for ever at a place where no polynomial fits, such as `x log x` at 0.
const EARLY: usize = 8192;
const BOXES: f64 = 3e5;
/// Points that are looked at for each variable, and local solves from the best of them.
const SAMPLES: usize = 100;
const STARTS: usize = 8;
/// Local solves from points of the tree.
const MORE: usize = 30;
/// A box is looked at once more when a side has lost this part, at most so often.
const LOST: f64 = 0.25;
const AGAIN: usize = 10;

/// A row as a number and weighted nodes: `low <= number + sum w node <= high`.
struct Body {
    terms: Vec<(ExprId, f64)>,
    low: f64,
    high: f64,
}

/// The nodes that `root` is a sum of.
pub(crate) fn terms(model: &ModelRepr, root: ExprId) -> (Vec<(ExprId, f64)>, f64) {
    let (mut out, mut number, mut open) = (Vec::new(), 0.0, vec![(root, 1.0)]);
    while let Some((id, w)) = open.pop() {
        match model.arena.get(id) {
            &ExprNode::BinaryOp {
                op: BinOp::Add,
                left,
                right,
            } => {
                open.extend([(right, w), (left, w)]);
            }
            &ExprNode::BinaryOp {
                op: BinOp::Sub,
                left,
                right,
            } => {
                open.extend([(right, -w), (left, w)]);
            }
            &ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => open.push((operand, -w)),
            ExprNode::SumOver { terms } => open.extend(terms.iter().rev().map(|&t| (t, w))),
            ExprNode::Constant(v) => number += w * v,
            _ => out.push((id, w)),
        }
    }
    (out, number)
}

/// `w x_j` as a node.
pub(crate) fn line(model: &ModelRepr, (id, w): (ExprId, f64)) -> Option<(usize, f64)> {
    match model.arena.get(id) {
        ExprNode::Variable { index, .. } => Some((*index, w)),
        &ExprNode::BinaryOp {
            op: BinOp::Mul,
            left,
            right,
        } => {
            let number = |id| match model.arena.get(id) {
                ExprNode::Constant(v) => Some(*v),
                _ => None,
            };
            match (number(left), number(right)) {
                (Some(a), None) => line(model, (right, w * a)),
                (None, Some(a)) => line(model, (left, w * a)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The columns below a node.
pub(crate) fn columns(model: &ModelRepr, root: ExprId, to: &mut BTreeSet<usize>) -> Option<()> {
    let mut open = vec![root];
    while let Some(id) = open.pop() {
        match model.arena.get(id) {
            ExprNode::Constant(_) => {}
            ExprNode::Variable { index, .. } => {
                to.insert(*index);
            }
            &ExprNode::BinaryOp { left, right, .. } => open.extend([left, right]),
            &ExprNode::UnaryOp { operand, .. } => open.push(operand),
            ExprNode::FunctionCall { args, .. } => open.extend(args),
            ExprNode::SumOver { terms } => open.extend(terms),
            _ => return None,
        }
    }
    Some(())
}

/// `sign part <= side`, where `side` of a row of the objective is what a better point has.
#[derive(Clone, Copy)]
struct Row {
    part: usize,
    sign: f64,
    side: f64,
    objective: bool,
}

/// The model: the least of the largest `objective` row.
struct Few {
    program: Program,
    /// The columns of the variables, and whether each is whole.
    columns: Vec<usize>,
    whole: Vec<bool>,
    low: Vec<f64>,
    high: Vec<f64>,
    rows: Vec<Row>,
    /// What each row needs.
    needs: Vec<Vec<usize>>,
    /// Other columns by their parts, and the one that only the objective has.
    defined: Vec<(usize, usize)>,
    top: Option<usize>,
    /// The objective of the model is `sign` times what is made the least here.
    sign: f64,
    /// No point of the model is worse than this.
    most: f64,
}

impl Few {
    fn of(model: &ModelRepr) -> Option<Few> {
        let size = model.n_vars.max(model.constraints.len());
        if size > COLUMNS || !model.variables.iter().all(|v| v.size == 1) {
            return None;
        }
        let mut bodies: Vec<Body> = Vec::with_capacity(model.constraints.len());
        for c in &model.constraints {
            let (terms, number) = terms(model, c.body);
            let side = c.rhs - number;
            let (low, high) = match c.sense {
                ConstraintSense::Le => (f64::NEG_INFINITY, side),
                ConstraintSense::Ge => (side, f64::INFINITY),
                ConstraintSense::Eq => (side, side),
            };
            bodies.push(Body { terms, low, high });
        }
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let goal = terms(model, model.objective);
        let goal: (Vec<(ExprId, f64)>, f64) = (
            goal.0.iter().map(|t| (t.0, sign * t.1)).collect(),
            sign * goal.1,
        );
        let plan = Plan::of(model, &bodies, &goal.0)?;
        let mut w = Writer::new(model, &plan.free);
        let mut defined = Vec::new();
        for level in &plan.levels {
            for &(j, r) in level {
                let b = &bodies[r];
                let a = b
                    .terms
                    .iter()
                    .filter_map(|&t| line(model, t))
                    .find(|t| t.0 == j)?
                    .1;
                let rest: Vec<(ExprId, f64)> = (b.terms.iter())
                    .filter(|&&t| line(model, t).is_none_or(|l| l.0 != j))
                    .map(|t| (t.0, -t.1 / a))
                    .collect();
                defined.push((j, w.define(j, &rest, b.low / a)?));
            }
            w.settle();
        }
        let mut rows = Vec::new();
        let used: BTreeSet<usize> = plan.levels.iter().flatten().map(|t| t.1).collect();
        for (r, b) in bodies.iter().enumerate().filter(|(r, _)| !used.contains(r)) {
            let _ = r;
            let top = |t: &&(ExprId, f64)| line(model, **t).is_some_and(|l| Some(l.0) == plan.top);
            let Some(&(id, v)) = b.terms.iter().find(top) else {
                let part = w.part(&b.terms, 0.0)?;
                let both = [(1.0, b.high), (-1.0, -b.low)];
                rows.extend(both.iter().filter(|s| s.1 < 1e20).map(|&(sign, side)| Row {
                    part,
                    sign,
                    side,
                    objective: false,
                }));
                continue;
            };
            // `goal z + number` with `a z >= side - rest` or so: what the rest makes of the objective.
            let a = line(model, (id, v))?.1;
            let side = if b.low > -1e20 { b.low } else { b.high };
            let by = plan.weight / a;
            let rest: Vec<(ExprId, f64)> = (b.terms.iter())
                .filter(|t| !top(t))
                .map(|t| (t.0, -by * t.1))
                .collect();
            rows.push(Row {
                part: w.part(&rest, by * side + goal.1)?,
                sign: 1.0,
                side: 0.0,
                objective: true,
            });
        }
        let mut most = f64::INFINITY;
        if let Some(z) = plan.top {
            let v = &model.variables[z];
            let end = |v: f64| plan.weight * v + goal.1;
            let (low, high) = if plan.weight > 0.0 {
                (v.lb[0], v.ub[0])
            } else {
                (v.ub[0], v.lb[0])
            };
            if high.abs() < 1e20 {
                most = end(high);
            }
            if low.abs() < 1e20 {
                rows.push(Row {
                    part: w.part(&[], end(low))?,
                    sign: 1.0,
                    side: 0.0,
                    objective: true,
                });
            }
        } else {
            rows.push(Row {
                part: w.part(&goal.0, goal.1)?,
                sign: 1.0,
                side: 0.0,
                objective: true,
            });
        }
        for &(j, part) in &defined {
            let v = &model.variables[j];
            let both = [(1.0, v.ub[0]), (-1.0, -v.lb[0])];
            rows.extend(both.iter().filter(|s| s.1 < 1e20).map(|&(sign, side)| Row {
                part,
                sign,
                side,
                objective: false,
            }));
        }
        let program = w.done();
        if program.terms() < TERMS * plan.free.len() {
            return None;
        }
        let of = |&j: &usize| &model.variables[j];
        Some(Few {
            needs: rows.iter().map(|r| program.needs(r.part)).collect(),
            program,
            whole: plan
                .free
                .iter()
                .map(|j| of(j).var_type != VarType::Continuous)
                .collect(),
            low: plan.free.iter().map(|j| of(j).lb[0]).collect(),
            high: plan.free.iter().map(|j| of(j).ub[0]).collect(),
            columns: plan.free,
            rows,
            defined,
            top: plan.top,
            sign,
            most,
        })
    }
}

/// Which columns are variables, and which rows define the others.
struct Plan {
    free: Vec<usize>,
    /// Columns and their rows, each after those that it is made of.
    levels: Vec<Vec<(usize, usize)>>,
    /// A column that only stands for the objective, and its weight there.
    top: Option<usize>,
    weight: f64,
}

impl Plan {
    fn of(model: &ModelRepr, bodies: &[Body], goal: &[(ExprId, f64)]) -> Option<Plan> {
        // The columns of each row, and those that it could define.
        let mut all: Vec<BTreeSet<usize>> = Vec::with_capacity(bodies.len());
        let mut lines: Vec<BTreeMap<usize, f64>> = Vec::with_capacity(bodies.len());
        for b in bodies {
            let (mut whole, mut alone, mut bent) =
                (BTreeSet::new(), BTreeMap::new(), BTreeSet::new());
            for &t in &b.terms {
                match line(model, t) {
                    Some((j, a)) => {
                        // Twice in one row is left to the polynomial.
                        if alone.insert(j, a).is_some() {
                            bent.insert(j);
                        }
                        whole.insert(j);
                    }
                    None => columns(model, t.0, &mut bent)?,
                }
            }
            alone.retain(|j, a| !bent.contains(j) && *a != 0.0);
            whole.extend(&bent);
            all.push(whole);
            lines.push(alone);
        }
        let mut seen: BTreeSet<usize> = all.iter().flatten().copied().collect();
        let mut of_goal = BTreeSet::new();
        for t in goal {
            columns(model, t.0, &mut of_goal)?;
        }
        seen.extend(&of_goal);
        let is_eq = |r: usize| bodies[r].low == bodies[r].high;
        // `z` with `z >= rest` in each of its rows.
        let mut top = None;
        if let [(j, weight)] = goal
            .iter()
            .filter_map(|&t| line(model, t))
            .collect::<Vec<_>>()[..]
        {
            let rows: Vec<usize> = (0..bodies.len()).filter(|&r| all[r].contains(&j)).collect();
            let fits = |&r: &usize| {
                lines[r].get(&j).is_some_and(|a| {
                    let low = bodies[r].low > -1e20;
                    let high = bodies[r].high < 1e20;
                    // `a z >= low` or `a z <= high`, whichever keeps `z` up.
                    low != high && low == (a * weight > 0.0)
                })
            };
            let plain = model.variables[j].var_type == VarType::Continuous;
            if goal.len() == 1 && plain && !rows.is_empty() && rows.iter().all(fits) {
                top = Some((j, weight));
            }
        }
        if let Some((j, _)) = top {
            seen.remove(&j);
        }
        // Rows that could define each column.
        let mut by: BTreeMap<usize, usize> = BTreeMap::new();
        for r in (0..bodies.len()).filter(|&r| is_eq(r)) {
            for &j in lines[r].keys() {
                if model.variables[j].var_type == VarType::Continuous {
                    *by.entry(j).or_default() += 1;
                }
            }
        }
        let mut free: Vec<usize> = seen
            .iter()
            .filter(|j| !by.contains_key(j))
            .copied()
            .collect();
        let mut known: BTreeSet<usize> = free.iter().copied().collect();
        let mut open: BTreeSet<usize> = (0..bodies.len()).filter(|&r| is_eq(r)).collect();
        let mut levels: Vec<Vec<(usize, usize)>> = Vec::new();
        let bounded = |&j: &usize| {
            let v = &model.variables[j];
            v.lb[0].abs() < WIDE && v.ub[0].abs() < WIDE
        };
        let mut rows_of: BTreeMap<usize, usize> = BTreeMap::new();
        for &j in all.iter().flatten() {
            *rows_of.entry(j).or_default() += 1;
        }
        loop {
            // All that the columns known so far define.
            let mut level: BTreeMap<usize, usize> = BTreeMap::new();
            for &r in &open {
                let mut left = all[r].iter().filter(|j| !known.contains(j));
                if let (Some(j), None) = (left.next(), left.next()) {
                    let could = lines[r].contains_key(j) && by.contains_key(j);
                    if could && !level.contains_key(j) {
                        level.insert(*j, r);
                    }
                }
            }
            if !level.is_empty() {
                known.extend(level.keys());
                level.values().for_each(|r| {
                    open.remove(r);
                });
                levels.push(level.into_iter().collect());
                if levels.len() > LEVELS {
                    return None;
                }
                continue;
            }
            let left: Vec<usize> = seen
                .iter()
                .filter(|j| !known.contains(j))
                .copied()
                .collect();
            if free.len() + usize::from(!left.is_empty()) > MOST {
                return None;
            }
            // One more is free: the one in the most rows, of those with ends.
            let many = |j: &usize| (bounded(j), rows_of.get(j));
            let Some(j) = left.into_iter().rev().max_by_key(many) else {
                break;
            };
            free.push(j);
            known.insert(j);
        }
        if free.is_empty() || !free.iter().all(bounded) {
            return None;
        }
        Some(Plan {
            free,
            levels,
            top: top.map(|t| t.0),
            weight: top.map_or(1.0, |t| t.1),
        })
    }
}

/// A box of the tree, and a bound for it.
#[derive(Clone)]
struct Node {
    low: [f64; MOST],
    high: [f64; MOST],
    bound: f64,
    depth: u32,
    /// Of the first 128 rows, those that hold on all of it: they say nothing of a part of it.
    idle: u128,
}

impl Node {
    fn is_idle(&self, r: usize) -> bool {
        r < 128 && self.idle >> r & 1 == 1
    }
}

/// SplitMix64 (Steele, Lea and Flood 2014).
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Points for the model.
struct Points<'m> {
    few: &'m Few,
    model: &'m ModelRepr,
    local: PounceLocal,
    check: PointCheck<'m>,
    /// The best one and its value, as it is made the least here.
    best: Option<(Vec<f64>, f64)>,
    calls: usize,
    found: usize,
    deadline: Option<Instant>,
}

impl Points<'_> {
    /// All columns where the variables are `y`.
    fn all(&self, y: &[f64]) -> Vec<f64> {
        let values = self.few.program.values(y);
        let mut x: Vec<f64> = (self.model.variables.iter())
            .map(|v| 0f64.max(v.lb[0]).min(v.ub[0]))
            .collect();
        (self.few.columns.iter().zip(y)).for_each(|(&j, v)| x[j] = *v);
        for &(j, part) in &self.few.defined {
            x[j] = values[part];
        }
        if let Some(z) = self.few.top {
            let worst = self.worth(&values).1;
            let (weight, number) = self.few.scale(self.model, z);
            x[z] = (worst - number) / weight;
        }
        x
    }

    /// What the rows miss, and the objective.
    fn worth(&self, values: &[f64]) -> (f64, f64) {
        let (mut miss, mut value) = (0.0f64, f64::NEG_INFINITY);
        for r in &self.few.rows {
            let v = r.sign * values[r.part];
            if r.objective {
                value = value.max(v);
            } else {
                miss = miss.max((v - r.side) / r.side.abs().max(1.0));
            }
        }
        if miss.is_nan() || value.is_nan() {
            return (f64::INFINITY, f64::INFINITY);
        }
        (miss, value)
    }

    fn take(&mut self, x: &[f64]) {
        let Ok(point) = self.check.check(x) else {
            return;
        };
        let value = self.few.sign * point.objective;
        if self.best.as_ref().is_none_or(|b| value < b.1) {
            self.best = Some((point.x, value));
            self.found += 1;
        }
    }

    /// A local solve from `y`, with whole variables at their places.
    fn solve(&mut self, y: &[f64]) {
        let mut y = y.to_vec();
        let ends = |end: fn(&discopt_core::expr::VarInfo) -> f64| -> Vec<f64> {
            self.model.variables.iter().map(end).collect()
        };
        let (mut lo, mut hi) = (ends(|v| v.lb[0]), ends(|v| v.ub[0]));
        for (i, &j) in self.few.columns.iter().enumerate() {
            if self.few.whole[i] {
                y[i] = y[i].round().clamp(lo[j].ceil(), hi[j].floor());
                (lo[j], hi[j]) = (y[i], y[i]);
            }
        }
        let x = self.all(&y);
        self.take(&x);
        let left = match self.deadline {
            Some(d) => d.saturating_duration_since(Instant::now()),
            None => Duration::MAX,
        };
        self.calls += 1;
        if let Some((x, _)) = self.local.solve_dual(&x, &lo, &hi, left) {
            self.take(&x);
        }
    }

    /// Local solves from the best of many points, no two of them close.
    fn sample(&mut self) {
        let few = self.few;
        let n = few.columns.len();
        let (mut r, mut seen) = (Rng(1), Vec::new());
        for _ in 0..SAMPLES * n {
            if clock::over(self.deadline) {
                break;
            }
            let y: Vec<f64> = (0..n)
                .map(|i| {
                    let v = few.low[i] + r.unit() * (few.high[i] - few.low[i]);
                    if few.whole[i] {
                        v.round()
                    } else {
                        v
                    }
                })
                .collect();
            let (miss, value) = self.worth(&few.program.values(&y));
            seen.push((miss.max(0.0), value, y));
        }
        seen.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let mut from: Vec<Vec<f64>> = Vec::new();
        for (_, _, y) in seen {
            let far = |z: &Vec<f64>| {
                (0..n).any(|i| (y[i] - z[i]).abs() > 0.15 * (few.high[i] - few.low[i]))
            };
            if from.iter().all(far) {
                from.push(y);
            }
            if from.len() == STARTS {
                break;
            }
        }
        for y in from {
            if clock::over(self.deadline) {
                break;
            }
            self.solve(&y);
        }
    }
}

impl Few {
    /// The objective as it is made the least, `weight z + number`.
    fn scale(&self, model: &ModelRepr, z: usize) -> (f64, f64) {
        let (terms, number) = terms(model, model.objective);
        let weight = terms
            .iter()
            .find_map(|&t| line(model, t).filter(|l| l.0 == z));
        (self.sign * weight.map_or(1.0, |l| l.1), self.sign * number)
    }
}

/// How a look at a box ended.
enum Look {
    Closed,
    /// The variable to split, and whether its lower half is the better one.
    Open(usize, bool),
}

/// The tree.
struct Tree<'f> {
    few: &'f Few,
    forms: Vec<Form>,
    /// The look for which each part was last filled.
    filled: Vec<u64>,
    look: u64,
    /// The rows, those that closed a box lately first.
    order: Vec<usize>,
    /// A better point has less than this.
    cutoff: f64,
    lps: usize,
    /// Boxes that a sum of rows closed.
    summed: usize,
    /// A point that a linear program likes.
    hint: Option<Vec<f64>>,
}

impl Tree<'_> {
    fn side(&self, r: usize) -> f64 {
        let row = &self.few.rows[r];
        if row.objective {
            self.cutoff
        } else {
            row.side
        }
    }

    fn fill(&mut self, r: usize, m: &[f64], h: &[f64]) {
        for &k in &self.few.needs[r] {
            if self.filled[k] != self.look {
                self.few.program.fill(k, m, h, &mut self.forms);
                self.filled[k] = self.look;
            }
        }
    }

    /// Draws the sides of whole variables in; `false` if nothing is left.
    fn snap(&self, b: &mut Node) -> bool {
        (0..self.few.columns.len()).all(|i| {
            if self.few.whole[i] {
                b.low[i] = (b.low[i] - 1e-7).ceil();
                b.high[i] = (b.high[i] + 1e-7).floor();
            }
            b.low[i] <= b.high[i]
        })
    }

    fn visit(&mut self, b: &mut Node) -> Look {
        let few = self.few;
        let (s, n) = (&few.program.space, few.columns.len());
        for round in 0.. {
            if !self.snap(b) {
                return Look::Closed;
            }
            self.look += 1;
            let (mut m, mut h) = ([0.0; MOST], [0.0; MOST]);
            for i in 0..n {
                m[i] = 0.5 * (b.low[i] + b.high[i]);
                h[i] = (0.5 * (b.high[i] - b.low[i])) * (1.0 + 1e-15) + 1e-16 * m[i].abs();
            }
            let mut value = f64::NEG_INFINITY;
            for k in 0..self.order.len() {
                let r = self.order[k];
                if b.is_idle(r) {
                    continue;
                }
                let row = few.rows[r];
                self.fill(r, &m[..n], &h[..n]);
                let low = self.forms[row.part].low(s, row.sign);
                if low > self.side(r) {
                    self.order[..=k].rotate_right(1);
                    return Look::Closed;
                }
                if row.objective {
                    value = value.max(low);
                }
                if r < 128 && -self.forms[row.part].low(s, -row.sign) <= self.side(r) {
                    b.idle |= 1 << r;
                }
            }
            b.bound = b.bound.max(value);
            // Each row takes off what its linear part cannot reach.
            let (mut from, mut to) = ([-1.0; MOST], [1.0; MOST]);
            for (r, row) in few.rows.iter().enumerate().filter(|t| !b.is_idle(t.0)) {
                let form = &self.forms[row.part];
                let g = &form.c[1..=n];
                let all: f64 = g.iter().map(|v| v.abs()).sum();
                let room = self.side(r) - form.linear(s, row.sign) + all;
                if !room.is_finite() {
                    continue;
                }
                for i in 0..n {
                    let a = row.sign * g[i];
                    let end = (room - a.abs()) / a.abs() + 1e-9;
                    if end < 1.0 && a > 0.0 {
                        to[i] = f64::min(to[i], end);
                    } else if end < 1.0 && a < 0.0 {
                        from[i] = f64::max(from[i], -end);
                    }
                }
            }
            let mut lost = 0.0f64;
            for i in 0..n {
                if from[i] > to[i] {
                    return Look::Closed;
                }
                if h[i] > 0.0 && (from[i] > -1.0 || to[i] < 1.0) {
                    lost = lost.max(1.0 - 0.5 * (to[i] - from[i]));
                    b.low[i] = b.low[i].max(m[i] + h[i] * from[i]);
                    b.high[i] = b.high[i].min(m[i] + h[i] * to[i]);
                }
            }
            if lost > LOST && round < AGAIN {
                continue;
            }
            if !self.snap(b) {
                return Look::Closed;
            }
            return self.sum_up(b, &m[..n], &h[..n]);
        }
        unreachable!("the last round returns")
    }

    /// The weighted sum of the rows that a linear program finds the best, and where to split.
    fn sum_up(&mut self, b: &Node, m: &[f64], h: &[f64]) -> Look {
        let few = self.few;
        let (s, n) = (&few.program.space, few.columns.len());
        let weights = self.weights(b, n);
        if let Some(t) = &mut self.hint {
            (0..n).for_each(|i| t[i] = (m[i] + h[i] * t[i]).clamp(b.low[i], b.high[i]));
        }
        let mut bent = [0.0; MOST];
        let mut slopes = [0.0; MOST];
        if weights.len() > 1 {
            let mut sum = Form::zero(s);
            let mut side = 0.0;
            for &(r, w) in &weights {
                let row = few.rows[r];
                sum.add(w * row.sign, &self.forms[row.part], 1e-15);
                side += w * self.side(r);
            }
            if sum.low(s, 1.0) > side + 1e-14 * side.abs() {
                self.summed += 1;
                return Look::Closed;
            }
            sum.bent(s, 1.0, 1.0, &mut bent);
            slopes[..n].copy_from_slice(&sum.c[1..=n]);
        } else {
            // The row that is nearest to close the box.
            let near = |r: &usize| {
                let row = few.rows[*r];
                let form = &self.forms[row.part];
                let size: f64 = form.c[1..].iter().map(|v| v.abs()).sum::<f64>() + form.rest;
                (self.side(*r) - form.low(s, row.sign)) / (size + f64::MIN_POSITIVE)
            };
            let best = (0..few.rows.len())
                .filter(|&r| !b.is_idle(r))
                .min_by(|a, b| near(a).total_cmp(&near(b)));
            if let Some(r) = weights.first().map(|w| w.0).or(best) {
                let (sign, form) = (few.rows[r].sign, &self.forms[few.rows[r].part]);
                form.bent(s, sign, 1.0, &mut bent);
                (0..n).for_each(|i| slopes[i] = sign * form.c[1 + i]);
            }
        }
        let width = |i: usize| b.high[i] - b.low[i];
        let mut split: Option<(usize, f64)> = None;
        for i in (0..n).filter(|&i| width(i) > 1e-13 * (1.0 + m[i].abs())) {
            // What is not finite says nothing but that the box is too large.
            let size = if bent[i].is_finite() { bent[i] } else { 1.0 };
            let share = width(i) / (few.high[i] - few.low[i]).max(1e-12);
            let now = size * width(i) / (2.0 * h[i]) + 1e-12 * share;
            if split.is_none_or(|t| now > t.1) {
                split = Some((i, now));
            }
        }
        match split {
            Some((i, _)) => Look::Open(i, slopes[i] >= 0.0),
            // A point: it is no better than what the rows say, or the search has to see it.
            None => Look::Open(0, true),
        }
    }

    /// `min z` with `(row - side) / size <= z` for the linear part of each row: its multipliers.
    fn weights(&mut self, b: &Node, n: usize) -> Vec<(usize, f64)> {
        let few = self.few;
        let s = &few.program.space;
        let mut rows = Vec::new();
        for (r, row) in few.rows.iter().enumerate().filter(|t| !b.is_idle(t.0)) {
            let form = &self.forms[row.part];
            let number = form.linear(s, row.sign) - self.side(r);
            let size = form.c[1..=n].iter().fold(0.0f64, |v, g| v.max(g.abs()));
            let reach: f64 = form.c[1..=n].iter().map(|v| v.abs()).sum();
            // One that holds on the whole box has no part.
            if number.is_finite() && size > 0.0 && number + reach > 0.0 {
                rows.push((r, number / size, 1.0 / size));
            }
        }
        if rows.len() < 2 {
            return rows.iter().map(|r| (r.0, 1.0)).collect();
        }
        // Columns `t`, `z` and a slack for each row.
        let many = rows.len();
        let columns = n + 1 + many;
        let (mut ptr, mut index, mut value) = (vec![0], Vec::new(), Vec::new());
        for i in 0..n {
            for (k, &(r, _, by)) in rows.iter().enumerate() {
                let row = few.rows[r];
                let a = by * row.sign * self.forms[row.part].c[1 + i];
                if a.abs() > 1e-9 {
                    index.push(k);
                    value.push(a);
                }
            }
            ptr.push(index.len());
        }
        for k in 0..many {
            index.push(k);
            value.push(-1.0);
        }
        ptr.push(index.len());
        for k in 0..many {
            index.push(k);
            value.push(1.0);
            ptr.push(index.len());
        }
        let wide = 1e3 + rows.iter().fold(0.0f64, |v, r| v.max(r.1.abs()));
        let mut c = vec![0.0; columns];
        c[n] = 1.0;
        let mut low = vec![-1.0; n];
        low.push(-wide);
        low.resize(columns, 0.0);
        let mut high = vec![1.0; n];
        high.push(wide);
        high.resize(columns, 1e20);
        let side: Vec<f64> = rows.iter().map(|r| -r.1).collect();
        self.lps += 1;
        let a = SparseCols::from_csc(ptr, index, value);
        let found = solve_lp_cols(
            a,
            many,
            columns,
            &c,
            &low,
            &high,
            &side,
            &SimplexOptions::default(),
        );
        if found.status != LpStatus::Optimal || found.dual.len() != many {
            return Vec::new();
        }
        self.hint = Some(found.x[..n].to_vec());
        (rows.iter().zip(&found.dual))
            .map(|(r, y)| (r.0, y.abs() * r.2))
            .filter(|t| t.1 > 0.0)
            .collect()
    }
}

/// `model` by the tree; `None` where it is of another kind. The status is `Unresolved` where a gap is
/// left.
pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.whole_rows || hooked {
        return None;
    }
    let started = Instant::now();
    let limit = opts.time_limit.map(clock::budget);
    let end = limit.and_then(|t| started.checked_add(t));
    let half = limit.and_then(|t| started.checked_add(t / SHARE));
    let few = {
        let _until = crate::poly::until(half);
        Few::of(model)?
    };
    let _part = within("a tree with whole rows");
    let local = PounceLocal::new(model).ok()?;
    let mut points = Points {
        few: &few,
        model,
        local: local.with_options(&crate::briefly(opts)).ok()?,
        check: PointCheck::new(model).ok()?,
        best: None,
        calls: 0,
        found: 0,
        deadline: half,
    };
    if let Some(x) = &opts.start {
        points.take(x);
    }
    points.sample();
    let n = few.columns.len();
    let mut root = Node {
        low: [0.0; MOST],
        high: [0.0; MOST],
        bound: f64::NEG_INFINITY,
        depth: 0,
        idle: 0,
    };
    root.low[..n].copy_from_slice(&few.low);
    root.high[..n].copy_from_slice(&few.high);
    let parts = few.program.forms();
    let mut tree = Tree {
        few: &few,
        filled: vec![0; parts.len()],
        forms: parts,
        look: 0,
        order: (0..few.rows.len()).collect(),
        cutoff: few.most,
        lps: 0,
        summed: 0,
        hint: None,
    };
    let cut = |best: &Option<(Vec<f64>, f64)>| {
        best.as_ref().map_or(few.most, |b| {
            let gap = (opts.rel_gap * b.1.abs()).max(opts.abs_gap);
            (b.1 - 0.9 * gap).min(few.most)
        })
    };
    tree.cutoff = cut(&points.best);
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
        if b.bound > tree.cutoff {
            closed += share;
            continue;
        }
        tree.hint = None;
        let Look::Open(i, lower) = tree.visit(&mut b) else {
            closed += share;
            continue;
        };
        // A better point, where the linear parts of the rows or the middle have one.
        if more < MORE {
            let middle = (0..n).map(|i| 0.5 * (b.low[i] + b.high[i])).collect();
            for mut y in tree.hint.take().into_iter().chain([middle]) {
                for (i, v) in y.iter_mut().enumerate().filter(|t| few.whole[t.0]) {
                    *v = v.round().clamp(few.low[i], few.high[i]);
                }
                let (miss, value) = points.worth(&few.program.values(&y));
                if miss <= 0.0 && value < tree.cutoff {
                    more += 1;
                    points.solve(&y);
                    tree.cutoff = cut(&points.best);
                }
            }
        }
        if b.high[i] - b.low[i] <= 1e-13 * (1.0 + b.low[i].abs()) {
            // A point that no row closes: what it is worth is for the search to say.
            open.push(b);
            break;
        }
        let middle = 0.5 * (b.low[i] + b.high[i]);
        let (mut left, mut right) = (b.clone(), b);
        if few.whole[i] {
            left.high[i] = middle.floor();
            right.low[i] = middle.floor() + 1.0;
        } else {
            (left.high[i], right.low[i]) = (middle, middle);
        }
        (left.depth, right.depth) = (left.depth + 1, right.depth + 1);
        open.extend(if lower { [right, left] } else { [left, right] });
    }
    let bound = open.iter().fold(tree.cutoff, |v, b| v.min(b.bound));
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    (out.nodes, out.local_calls, out.solutions) = (nodes, points.calls, points.found);
    out.local_iterations = points.local.iterations();
    // Without a point, a tree that is done says that there is none, within the tolerance of a row.
    if bound.is_finite() && (points.best.is_some() || !open.is_empty()) {
        out.bound = Some(few.sign * bound);
    }
    if let Some((x, value)) = &points.best {
        (out.x, out.objective) = (Some(x.clone()), Some(few.sign * value));
        if out.bound.is_some() && gap_closed(*value, bound, opts) {
            out.status = SolveStatus::Optimal;
        }
    }
    if let Some(log) = &opts.log {
        log.line(&format!(
            "a tree in {n} variables with {} whole rows of {} terms: {nodes} boxes, {} left, {:.4} \
             done, {} closed by sums of rows, {} linear programs, bound {}, point {}",
            few.rows.len(),
            few.program.terms(),
            open.len(),
            closed,
            tree.summed,
            tree.lps,
            crate::shown(out.bound),
            crate::shown(out.objective),
        ));
    }
    Some(out)
}

#[cfg(test)]
#[path = "whole_rows_tests.rs"]
mod tests;
