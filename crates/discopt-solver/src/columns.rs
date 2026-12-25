//! Lagrangian relaxation and branch and price (#2610), for a model that falls into blocks
//! without a few coupling rows.
//!
//! With multipliers `u` for the coupling rows `sum_k g_k(x_k) <= r`, signed by their sense,
//!
//! ```text
//! L(u) = sum_k min { f_k(x_k) + u g_k(x_k) : x_k in block k } - u r
//! ```
//!
//! is a bound of the model for every `u`, and here it is made of proven bounds of the
//! blocks, which can be anything the crate solves. The points the blocks give are the
//! columns of a linear master problem whose duals are the next `u` (Dantzig and Wolfe
//! 1960); smoothing them towards the best `u` so far steadies them (Wentges 1997). The
//! best `L(u)` is the Lagrangian bound. Where a gap is left the box is split, and the
//! blocks are solved in each half (Barnhart et al. 1998); splitting a continuous
//! variable closes the gap of a block that is not convex.
//!
//! After `discopt/decomposition/lagrangian` and `discopt/decomposition/dantzig_wolfe`.
//! Those have more for one kind of model, where the blocks are all alike: one block for
//! all of them, cuts on the master, and pricing by dynamic programming.

use crate::benders::near;
use crate::benders::{arrays, lowered, sign, Run};
use crate::blocks::{split, Split, Writer};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::expr::{ConstraintSense, ExprId, ModelRepr, VarType};
use discopt_core::lp::simplex::dual::solve_lp_warm_csc;
use discopt_core::lp::simplex::{LpStatus, SimplexOptions, SparseCols};
use std::collections::{BTreeMap, BTreeSet};

/// The LP layer's infinity.
const INF: f64 = 1e20;
/// Of the master's multipliers and the best so far, the share of the best.
const SMOOTHING: f64 = 0.5;
/// Rounds of columns at one node.
const ROUNDS: usize = 1000;
/// A coupling row is met when it misses by less, relative to its side.
const TOL: f64 = 1e-6;
/// An integer variable is one within this.
const WHOLE: f64 = 1e-5;
/// Points of the rest of the model tried at each node.
const TRIES: usize = 3;

/// A point of a block.
struct Column {
    block: usize,
    /// The values of the block's variables, in their order.
    x: Vec<f64>,
    cost: f64,
    /// What it adds to each coupling row.
    adds: Vec<f64>,
}

struct Node {
    /// The box: columns whose bounds differ from the model's.
    lo: BTreeMap<usize, f64>,
    hi: BTreeMap<usize, f64>,
    bound: f64,
    u: Vec<f64>,
}

/// What the master says: multipliers, weights of the columns, the value of its
/// artificials.
struct Master {
    u: Vec<f64>,
    weights: Vec<(usize, f64)>,
    value: f64,
    missing: f64,
}

struct Pricing<'a> {
    model: &'a ModelRepr,
    split: Split,
    /// Sense and side of each coupling row, less its constant terms.
    sides: Vec<(ConstraintSense, f64)>,
    /// Objective without the blocks.
    constant: f64,
    columns: Vec<Column>,
}

/// What a node ends with.
struct Priced {
    bound: f64,
    /// The mean of the blocks' points, and the point of the most weight in each.
    mean: Option<(Vec<f64>, Vec<f64>)>,
    u: Vec<f64>,
    stopped: Option<SolveStatus>,
}

impl Pricing<'_> {
    /// The master over the columns inside `node`; the artificials cost `penalty`, and the
    /// columns nothing if `violations`.
    fn master(&self, node: &Node, penalty: f64, violations: bool, run: &Run) -> Option<Master> {
        let m = self.sides.len();
        let rows = m + self.split.blocks.len();
        let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
        let (mut c, mut l, mut u) = (Vec::new(), Vec::new(), Vec::new());
        let mut column = |entries: &[(usize, f64)], cost: f64, hi: f64| {
            for &(i, v) in entries.iter().filter(|e| e.1 != 0.0) {
                idx.push(i);
                val.push(v);
            }
            ptr.push(idx.len());
            c.push(cost);
            l.push(0.0);
            u.push(hi);
        };
        let inside: Vec<usize> = (0..self.columns.len())
            .filter(|&p| self.inside(&self.columns[p], node))
            .collect();
        for &p in &inside {
            let p = &self.columns[p];
            let mut entries: Vec<(usize, f64)> = p.adds.iter().copied().enumerate().collect();
            entries.push((m + p.block, 1.0));
            column(&entries, if violations { 0.0 } else { p.cost }, INF);
        }
        for (i, (sense, _)) in self.sides.iter().enumerate() {
            if *sense != ConstraintSense::Ge {
                column(
                    &[(i, 1.0)],
                    0.0,
                    if *sense == ConstraintSense::Le {
                        INF
                    } else {
                        0.0
                    },
                );
                column(&[(i, -1.0)], penalty, INF);
            }
            if *sense != ConstraintSense::Le {
                column(
                    &[(i, -1.0)],
                    0.0,
                    if *sense == ConstraintSense::Ge {
                        INF
                    } else {
                        0.0
                    },
                );
                column(&[(i, 1.0)], penalty, INF);
            }
        }
        let n = c.len();
        let mut b: Vec<f64> = self.sides.iter().map(|s| s.1).collect();
        b.resize(rows, 1.0);
        let options = SimplexOptions {
            deadline: run.deadline,
            ..SimplexOptions::default()
        };
        let a = SparseCols::from_csc(ptr, idx, val);
        let r = solve_lp_warm_csc(a, rows, n, &c, &l, &u, &b, None, &options);
        if r.status != LpStatus::Optimal || r.dual.len() != rows || r.x.len() != n {
            return None;
        }
        // The duals are rates of the value with the sides; `u` is their negative.
        let u = (r.dual.iter().zip(&self.sides))
            .map(|(y, (sense, _))| match sense {
                ConstraintSense::Le => (-y).max(0.0),
                ConstraintSense::Ge => (-y).min(0.0),
                ConstraintSense::Eq => -y,
            })
            .collect();
        let missing = (inside.len()..n).map(|j| if c[j] > 0.0 { r.x[j] } else { 0.0 });
        Some(Master {
            u,
            missing: missing.sum(),
            value: r.x.iter().zip(&c).map(|(x, c)| x * c).sum::<f64>() + self.constant,
            weights: (inside.iter().zip(&r.x))
                .filter(|(_, w)| **w > 1e-9)
                .map(|(&p, &w)| (p, w))
                .collect(),
        })
    }

    fn inside(&self, column: &Column, node: &Node) -> bool {
        let own = self.split.blocks[column.block].own.iter().zip(&column.x);
        own.into_iter().all(|(j, x)| {
            node.lo.get(j).is_none_or(|lo| x >= lo) && node.hi.get(j).is_none_or(|hi| x <= hi)
        })
    }

    /// `L(u)` over the box of `node`, with the points found added as columns. `None` where
    /// a block is empty; the costs count for nothing if `violations`.
    fn relax(
        &mut self,
        node: &Node,
        u: &[f64],
        violations: bool,
        run: &mut Run,
    ) -> Result<Option<f64>, BuildRefusal> {
        let (mut total, mut size) = (0.0, 0.0);
        for (k, block) in self.split.blocks.iter().enumerate() {
            let mut w = Writer::new(self.model, block.own.iter().copied());
            for (j, here) in w.at.clone() {
                let v = &mut w.out.variables[here];
                v.lb[0] = node.lo.get(&j).map_or(v.lb[0], |lo| v.lb[0].max(*lo));
                v.ub[0] = node.hi.get(&j).map_or(v.ub[0], |hi| v.ub[0].min(*hi));
                if v.lb[0] > v.ub[0] {
                    return Ok(None);
                }
            }
            if !violations {
                for &t in &block.goal {
                    let t = w.term(t);
                    w.aim(t);
                }
            }
            for ((_, terms), &u) in self.split.coupling.iter().zip(u).filter(|r| *r.1 != 0.0) {
                let own: Vec<ExprId> = (terms.iter())
                    .filter(|t| t.1 == Some(k))
                    .map(|t| w.term(t.0))
                    .collect();
                if !own.is_empty() {
                    // The multiplier outside of the sum, so that nothing is rounded.
                    let sum = crate::model::sum_of(&mut w.out.arena, own);
                    let priced = crate::model::scaled(&mut w.out.arena, u, sum);
                    w.aim(priced);
                }
            }
            block.rows.iter().for_each(|&i| w.copy_row(i, vec![]));
            let s = run.solve(&w.finish())?;
            if s.status == SolveStatus::Infeasible {
                return Ok(None);
            }
            let bound = s.bound.unwrap_or(f64::NEG_INFINITY);
            total += bound;
            size += bound.abs();
            if let Some(x) = s.x {
                let mut at = vec![0.0; self.model.n_vars];
                block.own.iter().zip(&x).for_each(|(&j, &x)| at[j] = x);
                let value = |t: &(f64, ExprId)| t.0 * self.model.arena.evaluate(t.1, &at);
                let column = Column {
                    block: k,
                    cost: block.goal.iter().map(value).sum(),
                    adds: (self.split.coupling.iter())
                        .map(|(_, terms)| {
                            let own = terms.iter().filter(|t| t.1 == Some(k));
                            own.map(|t| value(&t.0)).sum()
                        })
                        .collect(),
                    x,
                };
                let known = |c: &Column| c.block == k && c.x == column.x;
                let usable = column.cost.is_finite() && column.adds.iter().all(|a| a.is_finite());
                if usable && !self.columns.iter().any(known) {
                    self.columns.push(column);
                }
            }
        }
        for ((_, side), u) in self.sides.iter().zip(u) {
            total -= u * side;
            size += (u * side).abs();
        }
        if !violations {
            total += self.constant;
            size += self.constant.abs();
        }
        Ok(Some(lowered(total, size)))
    }

    /// The best `L(u)` of `node`. `cutoff`: a bound of this is enough.
    fn price(&mut self, node: &Node, cutoff: f64, run: &mut Run) -> Result<Priced, BuildRefusal> {
        let mut out = Priced {
            bound: node.bound,
            mean: None,
            u: node.u.clone(),
            stopped: None,
        };
        let done = |bound: f64| bound >= cutoff || near(cutoff, bound, run.opts);
        let empty = |mut out: Priced| {
            (out.bound, out.mean) = (f64::INFINITY, None);
            Ok(out)
        };
        // At this node; the bound the parent leaves is another box's.
        let mut best = f64::NEG_INFINITY;
        let (mut violations, mut penalty) = (false, 0.0f64);
        let mut next = node.u.clone();
        for round in 0..ROUNDS {
            out.stopped = run.over();
            if out.stopped.is_some() {
                break;
            }
            let count = self.columns.len();
            let Some(l) = self.relax(node, &next, violations, run)? else {
                return empty(out);
            };
            if violations {
                // The least violation of the coupling rows is positive.
                let scale = (self.sides.iter()).fold(1.0f64, |t, s| t.max(s.1.abs()));
                if l > TOL * scale {
                    return empty(out);
                }
            } else {
                if l > best || round == 0 {
                    (best, out.u) = (l, next.clone());
                }
                out.bound = out.bound.max(l);
                if done(out.bound) {
                    break;
                }
            }
            let added = self.columns.len() > count;
            if penalty == 0.0 {
                let largest = self.columns.iter().fold(1.0f64, |t, c| t.max(c.cost.abs()));
                penalty = 10.0 * largest;
            }
            let cost = if violations { 1.0 } else { penalty };
            let Some(master) = self.master(node, cost, violations, run) else {
                out.stopped = Some(run.over().unwrap_or(SolveStatus::Unresolved));
                break;
            };
            let feasible = master.missing <= TOL;
            if feasible {
                out.mean = Some(self.mean(&master));
            }
            if violations && feasible {
                (violations, next) = (false, out.u.clone());
                penalty *= 100.0;
                continue;
            }
            let closed = |l: f64| near(master.value, l, run.opts) || l >= master.value;
            if !violations && closed(best) || !added && next == master.u {
                if feasible {
                    break;
                }
                if violations {
                    // No column helps, and the bound does not prove it.
                    out.stopped = Some(SolveStatus::Unresolved);
                    break;
                }
                violations = true;
                next = vec![0.0; next.len()];
                continue;
            }
            // Without a new column the smoothed multipliers said nothing.
            let share = if added && feasible && !violations {
                SMOOTHING
            } else {
                0.0
            };
            next = (master.u.iter().zip(&out.u))
                .map(|(u, best)| (1.0 - share) * u + share * best)
                .collect();
        }
        Ok(out)
    }

    /// The mean of the columns by weight, and the heaviest of each block.
    fn mean(&self, master: &Master) -> (Vec<f64>, Vec<f64>) {
        let mut sum = vec![0.0; self.split.blocks.len()];
        let mut most = vec![0.0; sum.len()];
        let mut mean = vec![0.0; self.model.n_vars];
        let mut heavy = mean.clone();
        for &(p, w) in &master.weights {
            sum[self.columns[p].block] += w;
        }
        for &(p, w) in &master.weights {
            let c = &self.columns[p];
            let own = &self.split.blocks[c.block].own;
            for (&j, x) in own.iter().zip(&c.x) {
                mean[j] += w / sum[c.block] * x;
                if w > most[c.block] {
                    heavy[j] = *x;
                }
            }
            most[c.block] = w.max(most[c.block]);
        }
        (mean, heavy)
    }

    /// Points of the model near what a node ended with, best first tried first.
    fn points(
        &self,
        mean: &[f64],
        heavy: &[f64],
        run: &mut Run,
    ) -> Result<Vec<Vec<f64>>, BuildRefusal> {
        let integer = |j: usize| self.model.variables[j].var_type != VarType::Continuous;
        let rounded = |x: &[f64]| -> Vec<f64> {
            (0..x.len())
                .map(|j| if integer(j) { x[j].round() } else { x[j] })
                .collect()
        };
        let mut out = vec![rounded(mean), heavy.to_vec()];
        // One column of each block, together the best.
        let all = Node::root(self.sides.len());
        let mut pick = Writer::new(self.model, []);
        let mut one = vec![Vec::new(); self.split.blocks.len()];
        let mut rows = vec![Vec::new(); self.sides.len()];
        for c in &self.columns {
            debug_assert!(self.inside(c, &all));
            let z = pick.variable(VarType::Binary, 0.0, 1.0);
            let cost = pick.times(c.cost, z);
            pick.aim(cost);
            one[c.block].push(pick.times(1.0, z));
            for (row, &a) in rows.iter_mut().zip(&c.adds).filter(|r| *r.1 != 0.0) {
                row.push(pick.times(a, z));
            }
        }
        if one.iter().all(|o| !o.is_empty()) {
            for terms in one {
                pick.row(terms, ConstraintSense::Eq, 1.0);
            }
            for (terms, &(sense, side)) in rows.into_iter().zip(&self.sides) {
                if !terms.is_empty() {
                    pick.row(terms, sense, side);
                }
            }
            if let Some(z) = run.solve(&pick.finish())?.x {
                let mut x = vec![0.0; self.model.n_vars];
                for (c, _) in self.columns.iter().zip(z).filter(|c| c.1 > 0.5) {
                    let own = self.split.blocks[c.block].own.iter();
                    own.zip(&c.x).for_each(|(&j, v)| x[j] = *v);
                }
                out.push(x);
            }
        }
        // The integers of each kept, the rest is solved again.
        for k in (0..out.len().min(TRIES)).rev() {
            if run.over().is_some() || (0..self.model.n_vars).all(integer) {
                break;
            }
            if out[..k]
                .iter()
                .any(|x| (0..x.len()).all(|j| !integer(j) || x[j] == out[k][j]))
            {
                continue;
            }
            let mut fixed = self.model.clone();
            for (j, v) in fixed.variables.iter_mut().enumerate() {
                if v.var_type != VarType::Continuous {
                    let x = out[k][j].clamp(v.lb[0], v.ub[0]);
                    (v.lb[0], v.ub[0]) = (x, x);
                }
            }
            out.extend(run.solve(&fixed)?.x);
        }
        Ok(out)
    }

    /// Where to split a node: an integer variable that is not one in the mean, or the one
    /// whose columns are farthest apart.
    fn branch(&self, node: &Node, mean: &[f64]) -> Option<(usize, f64, bool)> {
        let own = |j: usize| {
            let v = &self.model.variables[j];
            let lo = node.lo.get(&j).map_or(v.lb[0], |lo| v.lb[0].max(*lo));
            let hi = node.hi.get(&j).map_or(v.ub[0], |hi| v.ub[0].min(*hi));
            (lo, hi)
        };
        let part = |j: usize| (mean[j] - mean[j].round()).abs();
        let integer = |j: &usize| self.model.variables[*j].var_type != VarType::Continuous;
        let split = (0..mean.len()).filter(integer).filter(|&j| part(j) > WHOLE);
        if let Some(j) = split.max_by(|&a, &b| part(a).total_cmp(&part(b)).then(b.cmp(&a))) {
            return Some((j, mean[j], true));
        }
        let width = |j: usize| {
            let (lo, hi) = own(j);
            let v = &self.model.variables[j];
            let whole = v.ub[0] - v.lb[0];
            let share = if whole < INF {
                (hi - lo) / whole.max(1e-300)
            } else {
                hi - lo
            };
            (hi - lo > 1e-9 * lo.abs().max(hi.abs()).max(1.0)).then_some(share)
        };
        let j = (0..mean.len())
            .filter(|&j| width(j).is_some())
            .max_by(|&a, &b| {
                width(a)
                    .partial_cmp(&width(b))
                    .expect("a number")
                    .then(b.cmp(&a))
            })?;
        let (lo, hi) = own(j);
        let inner = |x: f64| x.clamp(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo));
        let at = if hi - lo < INF {
            inner(mean[j])
        } else {
            mean[j]
        };
        Some((j, at, integer(&j)))
    }
}

impl Node {
    fn root(rows: usize) -> Node {
        Node {
            lo: BTreeMap::new(),
            hi: BTreeMap::new(),
            bound: f64::NEG_INFINITY,
            u: vec![0.0; rows],
        }
    }
}

/// Solve `model` with the rows `coupling` priced. Only the Lagrangian bound, and a point
/// if one is found with it, where `branch` is not asked for.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    coupling: &BTreeSet<usize>,
    branch: bool,
) -> Result<Solution, BuildRefusal> {
    let mut run = Run::new(opts);
    let mut check = PointCheck::new(model).map_err(|detail| BuildRefusal {
        kind: RefusalKind::Function,
        detail,
    })?;
    let sign = sign(model);
    let split = split(model, &BTreeSet::new(), coupling).ok_or_else(arrays)?;
    let nothing = vec![0.0; model.n_vars];
    let value = |t: &(f64, ExprId)| t.0 * model.arena.evaluate(t.1, &nothing);
    let sides = (split.coupling.iter())
        .map(|(i, terms)| {
            let c = &model.constraints[*i];
            let fixed: f64 = (terms.iter().filter(|t| t.1.is_none()))
                .map(|t| value(&t.0))
                .sum();
            (c.sense, c.rhs - fixed)
        })
        .collect::<Vec<_>>();
    let mut best = (opts.start.as_ref())
        .and_then(|s| check.check(s).ok())
        .map(|p| (sign * p.objective, p.x));
    let mut p = Pricing {
        model,
        constant: split.goal.iter().map(value).sum(),
        split,
        sides,
        columns: Vec::new(),
    };
    // A row without variables decides by itself.
    let broken = p.split.rows.iter().any(|&i| {
        let c = &model.constraints[i];
        let v = model.arena.evaluate(c.body, &nothing) - c.rhs;
        match c.sense {
            ConstraintSense::Le => v > TOL,
            ConstraintSense::Ge => v < -TOL,
            ConstraintSense::Eq => v.abs() > TOL,
        }
    });
    if broken {
        return Ok(run.finish(model, SolveStatus::Infeasible, f64::INFINITY, None));
    }
    let mut open = vec![Node::root(p.sides.len())];
    // The least bound of what was closed without a proof that it holds nothing better.
    let mut closed = f64::INFINITY;
    let mut status = SolveStatus::Infeasible;
    while let Some(k) = (0..open.len()).min_by(|&a, &b| open[a].bound.total_cmp(&open[b].bound)) {
        let cutoff = best.as_ref().map_or(f64::INFINITY, |b| b.0);
        if open[k].bound >= cutoff || near(cutoff, open[k].bound, opts) {
            closed = closed.min(open[k].bound);
            break; // and so do all others
        }
        let node = open.swap_remove(k);
        let found = p.price(&node, cutoff, &mut run)?;
        if let Some((mean, heavy)) = &found.mean {
            for x in p.points(mean, heavy, &mut run)? {
                if let Ok(q) = check.check(&x) {
                    let value = sign * q.objective;
                    if best.as_ref().is_none_or(|b| value < b.0) {
                        best = Some((value, q.x));
                    }
                }
            }
        }
        let cutoff = best.as_ref().map_or(f64::INFINITY, |b| b.0);
        if found.bound >= cutoff {
            closed = closed.min(found.bound);
            continue;
        }
        if found.stopped.is_some() || !branch {
            status = found.stopped.unwrap_or(SolveStatus::Feasible);
            closed = closed.min(found.bound);
            break;
        }
        if near(cutoff, found.bound, opts) {
            closed = closed.min(found.bound);
            continue;
        }
        let at = found.mean.as_ref().and_then(|m| p.branch(&node, &m.0));
        let Some((j, at, integer)) = at else {
            status = SolveStatus::Unresolved;
            closed = closed.min(found.bound);
            continue;
        };
        for up in [false, true] {
            let mut child = Node {
                lo: node.lo.clone(),
                hi: node.hi.clone(),
                bound: found.bound,
                u: found.u.clone(),
            };
            match (up, integer) {
                (false, true) => child.hi.insert(j, at.floor()),
                (false, false) => child.hi.insert(j, at),
                (true, true) => child.lo.insert(j, at.floor() + 1.0),
                (true, false) => child.lo.insert(j, at),
            };
            open.push(child);
        }
    }
    let bound = open.iter().map(|n| n.bound).fold(closed, f64::min);
    let status = match (status, &best) {
        (SolveStatus::Infeasible, Some(_)) => SolveStatus::Unresolved,
        (SolveStatus::Feasible, None) => SolveStatus::Unresolved,
        (other, _) => other,
    };
    Ok(run.finish(model, status, bound, best))
}
