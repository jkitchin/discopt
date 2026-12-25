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
//! Blocks that are the same but for the names of their variables are priced once, and
//! share a row of the master that asks for as many points as there are blocks. So that a
//! split does not tell them apart, it is made on the sum of a variable over all of them,
//! or on whether two rows that hold at most 1 are served by the same block (Ryan and
//! Foster 1981), and on one block's variable only when neither is left. At the root,
//! subset-row cuts (Jepsen et al. 2008) are added to the master.
//!
//! A block that is one item's lot sizing or a knapsack is priced by dynamic programming
//! ([`crate::lots`], [`crate::knapsack`]).
//!
//! After `discopt/decomposition/lagrangian` and `discopt/decomposition/dantzig_wolfe`.

use crate::benders::near;
use crate::benders::{arrays, lowered, sign, Run};
use crate::blocks::{columns, split, Placed, Split, Writer};
use crate::{knapsack, lots};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::expr::{ConstraintSense, ExprId, ExprNode, ModelRepr, VarType};
use discopt_core::lp::simplex::dual::solve_lp_warm_csc;
use discopt_core::lp::simplex::{LpStatus, SimplexOptions, SparseCols};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The LP layer's infinity.
const INF: f64 = 1e20;
/// Of the master's multipliers and the best so far, the greatest share of the best. It
/// shrinks while the bound still rises on the way to the master's (Pessoa et al. 2018).
const SMOOTHING: f64 = 0.5;
/// Rounds of cuts at the root, most cuts in one, and least violation of one.
const CUT_ROUNDS: usize = 10;
const CUTS: usize = 10;
const VIOLATED: f64 = 0.02;
/// Most rows whose triples are tried.
const CUT_ROWS: usize = 100;
/// Rounds of columns at one node.
const ROUNDS: usize = 1000;
/// A coupling row is met when it misses by less, relative to its side.
const TOL: f64 = 1e-6;
/// An integer variable is one within this.
const WHOLE: f64 = 1e-5;
/// Points of the rest of the model tried at each node.
const TRIES: usize = 3;

/// A point of a block, and of every block that is the same.
struct Column {
    /// The first block of its kind.
    kind: usize,
    /// The values of the block's variables, in their order.
    x: Vec<f64>,
    cost: f64,
    /// What it adds to each coupling row.
    adds: Vec<f64>,
}

/// What a row that a node adds to the master counts.
#[derive(Clone)]
enum Count {
    /// The sum of one variable over blocks that are the same.
    Sum(BTreeSet<usize>),
    /// Of each block, what it adds to three coupling rows, halved and rounded down. The
    /// rows hold at most 1 and all in them is whole and not negative, so that at most one
    /// block counts, and that once.
    Triple([usize; 3]),
}

#[derive(Clone)]
struct Extra {
    count: Count,
    side: (ConstraintSense, f64),
}

#[derive(Clone)]
struct Node {
    /// The box: columns whose bounds differ from the model's.
    lo: BTreeMap<usize, f64>,
    hi: BTreeMap<usize, f64>,
    /// Pairs of coupling rows that no block adds to both of, or, with `true`, to only one of.
    pairs: Vec<(usize, usize, bool)>,
    extra: Vec<Extra>,
    bound: f64,
    /// The multipliers of the coupling rows, then those of `extra`.
    u: Vec<f64>,
}

/// A column with a weight in the master, for the blocks of an entry of [`Pricing::kinds`].
type Weight = (usize, usize, f64);

/// What the master says: multipliers, weights of the columns, the value of its
/// artificials.
struct Master {
    u: Vec<f64>,
    weights: Vec<Weight>,
    value: f64,
    missing: f64,
}

struct Pricing<'a> {
    model: &'a ModelRepr,
    split: Split,
    /// The first block that is the same as this one, variable by variable.
    same: Vec<usize>,
    /// Sense and side of each coupling row, less its constant terms.
    sides: Vec<(ConstraintSense, f64)>,
    /// Coupling rows with unit factors, side 1 and only whole, nonnegative variables, not
    /// "at least".
    units: Vec<usize>,
    /// Variables the objective reads.
    costly: BTreeSet<usize>,
    /// Objective without the blocks.
    constant: f64,
    columns: Vec<Column>,
}

/// What a node ends with, besides its bound.
struct Priced {
    /// The weights of the last master that met all rows.
    weights: Option<Vec<Weight>>,
    stopped: Option<SolveStatus>,
}

/// `L(u)`, and its slope if every block gave a point.
struct Relaxed {
    value: f64,
    slope: Option<Vec<f64>>,
}

/// Per block the first one that is the same: written with its goal, rows and part of the
/// coupling rows, not one character differs.
fn alike(model: &ModelRepr, split: &Split) -> Vec<usize> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    (split.blocks.iter().enumerate())
        .map(|(k, block)| {
            let mut w = Writer::new(model, block.own.iter().copied());
            for &t in &block.goal {
                let t = w.term(t);
                w.aim(t);
            }
            block.rows.iter().for_each(|&i| w.copy_row(i, vec![]));
            for (i, (_, terms)) in split.coupling.iter().enumerate() {
                let own = own_terms(&mut w, terms, k);
                if !own.is_empty() {
                    w.row(own, ConstraintSense::Eq, i as f64);
                }
            }
            *seen.entry(format!("{:?}", w.finish())).or_insert(k)
        })
        .collect()
}

/// Whether every block without the rows `coupling` is a knapsack and has a copy of itself.
pub(crate) fn knapsack_copies(model: &ModelRepr, coupling: &BTreeSet<usize>) -> bool {
    let Some(p) = Pricing::new(model, coupling) else {
        return false;
    };
    let root = Node::root(p.sides.len());
    p.kinds(&root).iter().all(|blocks| {
        let part = p.part(blocks[0], &root, &root.u, false);
        blocks.len() > 1 && part.is_some_and(|part| knapsack::price(&part).is_some())
    })
}

/// The terms of block `k` among those of a coupling row, written.
fn own_terms(w: &mut Writer, terms: &[Placed], k: usize) -> Vec<ExprId> {
    (terms.iter().filter(|t| t.1 == Some(k)))
        .map(|t| w.term(t.0))
        .collect()
}

impl<'a> Pricing<'a> {
    /// `None` when `model` has array-valued parts.
    fn new(model: &'a ModelRepr, coupling: &BTreeSet<usize>) -> Option<Self> {
        let split = split(model, &BTreeSet::new(), coupling)?;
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
        let units = (0..split.coupling.len()).filter(|&i| {
            let whole = |&((factor, id), block): &Placed| {
                let of = columns(&model.arena, id).unwrap_or_default();
                let known = matches!(model.arena.get(id), ExprNode::Variable { .. });
                let least = |&j: &usize| {
                    let v = &model.variables[j];
                    v.var_type != VarType::Continuous && v.lb[0] >= 0.0
                };
                factor == 1.0 && block.is_some() && known && of.iter().all(least)
            };
            sides[i].0 != ConstraintSense::Ge
                && sides[i].1 == 1.0
                && split.coupling[i].1.iter().all(whole)
        });
        let goal = split.blocks.iter().flat_map(|b| &b.goal);
        let costly = goal.filter_map(|t| columns(&model.arena, t.1)).flatten();
        Some(Pricing {
            model,
            units: units.collect(),
            costly: costly.collect(),
            same: alike(model, &split),
            constant: split.goal.iter().map(value).sum(),
            split,
            sides,
            columns: Vec::new(),
        })
    }

    /// The blocks by what `node` leaves the same.
    fn kinds(&self, node: &Node) -> Vec<Vec<usize>> {
        type Key = (usize, Vec<(usize, u64, u64)>, Vec<Vec<usize>>);
        let mut number: HashMap<Key, usize> = HashMap::new();
        let mut out: Vec<Vec<usize>> = Vec::new();
        for (k, block) in self.split.blocks.iter().enumerate() {
            let bits = |side: &BTreeMap<usize, f64>, j: &usize| {
                side.get(j).copied().unwrap_or(f64::NAN).to_bits()
            };
            let own = block.own.iter().enumerate();
            let ends = (own.clone())
                .filter(|(_, j)| node.lo.contains_key(j) || node.hi.contains_key(j))
                .map(|(t, j)| (t, bits(&node.lo, j), bits(&node.hi, j)));
            let sums = (node.extra.iter()).filter_map(|e| match &e.count {
                Count::Sum(of) => Some(
                    (own.clone().filter(|(_, j)| of.contains(j)))
                        .map(|(t, _)| t)
                        .collect(),
                ),
                Count::Triple(_) => None,
            });
            let key = (self.same[k], ends.collect(), sums.collect());
            let at = *number.entry(key).or_insert_with(|| {
                out.push(Vec::new());
                out.len() - 1
            });
            out[at].push(k);
        }
        out
    }

    /// Sense and side of all rows of the master at `node`.
    fn sides(&self, node: &Node) -> Vec<(ConstraintSense, f64)> {
        let extra = node.extra.iter().map(|e| e.side);
        self.sides.iter().copied().chain(extra).collect()
    }

    /// What `column` adds to each of those rows if block `k` takes it.
    fn adds(&self, column: &Column, k: usize, node: &Node) -> Vec<f64> {
        let extra = node.extra.iter().map(|e| match &e.count {
            Count::Sum(of) => {
                let own = self.split.blocks[k].own.iter().zip(&column.x);
                own.filter(|(j, _)| of.contains(j)).map(|(_, x)| x).sum()
            }
            Count::Triple(rows) => {
                let sum: f64 = rows.iter().map(|&i| column.adds[i]).sum();
                (sum.round() / 2.0).floor()
            }
        });
        column.adds.iter().copied().chain(extra).collect()
    }

    /// The master over the columns inside `node`; the artificials cost `penalty`, and the
    /// columns nothing if `violations`.
    fn master(&self, node: &Node, penalty: f64, violations: bool, run: &Run) -> Option<Master> {
        let sides = self.sides(node);
        let kinds = self.kinds(node);
        let m = sides.len();
        let rows = m + kinds.len();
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
        let mut inside = Vec::new();
        for (g, blocks) in kinds.iter().enumerate() {
            for (p, col) in self.columns.iter().enumerate() {
                if col.kind != self.same[blocks[0]] || !self.inside(col, blocks[0], node) {
                    continue;
                }
                let adds = self.adds(col, blocks[0], node).into_iter().enumerate();
                let entries: Vec<(usize, f64)> = adds.chain([(m + g, 1.0)]).collect();
                column(&entries, if violations { 0.0 } else { col.cost }, INF);
                inside.push((p, g));
            }
        }
        for (i, (sense, _)) in sides.iter().enumerate() {
            if *sense != ConstraintSense::Ge {
                let slack = if *sense == ConstraintSense::Le {
                    INF
                } else {
                    0.0
                };
                column(&[(i, 1.0)], 0.0, slack);
                column(&[(i, -1.0)], penalty, INF);
            }
            if *sense != ConstraintSense::Le {
                let slack = if *sense == ConstraintSense::Ge {
                    INF
                } else {
                    0.0
                };
                column(&[(i, -1.0)], 0.0, slack);
                column(&[(i, 1.0)], penalty, INF);
            }
        }
        let n = c.len();
        let mut b: Vec<f64> = sides.iter().map(|s| s.1).collect();
        b.extend(kinds.iter().map(|blocks| blocks.len() as f64));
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
        let u = (r.dual.iter().zip(&sides))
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
                .map(|(&(p, g), &w)| (p, g, w))
                .collect(),
        })
    }

    /// Whether block `k` may take `column` at `node`.
    fn inside(&self, column: &Column, k: usize, node: &Node) -> bool {
        let mut own = self.split.blocks[k].own.iter().zip(&column.x);
        own.all(|(j, x)| {
            node.lo.get(j).is_none_or(|lo| x >= lo) && node.hi.get(j).is_none_or(|hi| x <= hi)
        }) && node.pairs.iter().all(|&(i, j, both)| {
            let (a, b) = (column.adds[i], column.adds[j]);
            if both {
                (a - b).abs() < 0.5
            } else {
                a + b < 1.5
            }
        })
    }

    /// Block `k` as a model of its own at `node`, with the rows of the master priced.
    fn part(&self, k: usize, node: &Node, u: &[f64], violations: bool) -> Option<ModelRepr> {
        let block = &self.split.blocks[k];
        let mut w = Writer::new(self.model, block.own.iter().copied());
        for (j, here) in w.at.clone() {
            let v = &mut w.out.variables[here];
            v.lb[0] = node.lo.get(&j).map_or(v.lb[0], |lo| v.lb[0].max(*lo));
            v.ub[0] = node.hi.get(&j).map_or(v.ub[0], |hi| v.ub[0].min(*hi));
            if v.lb[0] > v.ub[0] {
                return None;
            }
        }
        if !violations {
            for &t in &block.goal {
                let t = w.term(t);
                w.aim(t);
            }
        }
        let coupling = &self.split.coupling;
        for ((_, terms), &u) in coupling.iter().zip(u).filter(|r| *r.1 != 0.0) {
            let own = own_terms(&mut w, terms, k);
            if !own.is_empty() {
                // The multiplier outside of the sum, so that nothing is rounded.
                let sum = crate::model::sum_of(&mut w.out.arena, own);
                let priced = crate::model::scaled(&mut w.out.arena, u, sum);
                w.aim(priced);
            }
        }
        block.rows.iter().for_each(|&i| w.copy_row(i, vec![]));
        for &(i, j, both) in &node.pairs {
            let mut on = own_terms(&mut w, &coupling[i].1, k);
            let factor = if both { -1.0 } else { 1.0 };
            for t in coupling[j].1.iter().filter(|t| t.1 == Some(k)) {
                on.push(w.term((factor * t.0 .0, t.0 .1)));
            }
            if !on.is_empty() {
                let (sense, side) = if both {
                    (ConstraintSense::Eq, 0.0)
                } else {
                    (ConstraintSense::Le, 1.0)
                };
                w.row(on, sense, side);
            }
        }
        let extra = node.extra.iter().zip(&u[coupling.len()..]);
        for (e, &u) in extra.filter(|e| *e.1 != 0.0) {
            match &e.count {
                Count::Sum(of) => {
                    for j in block.own.iter().filter(|j| of.contains(j)) {
                        let t = w.times(u, w.at[j]);
                        w.aim(t);
                    }
                }
                Count::Triple(rows) => {
                    let mut on = Vec::new();
                    for &i in rows {
                        on.extend(own_terms(&mut w, &coupling[i].1, k));
                    }
                    if on.len() > 1 {
                        // `u >= 0`, so 1 only where two or three of the rows are served. More
                        // than 1 in one of them has no use for the model.
                        let z = w.variable(VarType::Binary, 0.0, 1.0);
                        on.push(w.times(-2.0, z));
                        w.row(on, ConstraintSense::Le, 1.0);
                        let t = w.times(u, z);
                        w.aim(t);
                    }
                }
            }
        }
        Some(w.finish())
    }

    /// `L(u)` over the box of `node`, with the points found added as columns. `None` where
    /// a block is empty; the costs count for nothing if `violations`.
    fn relax(
        &mut self,
        node: &Node,
        u: &[f64],
        violations: bool,
        run: &mut Run,
    ) -> Result<Option<Relaxed>, BuildRefusal> {
        let (mut total, mut size) = (0.0, 0.0);
        let sides = self.sides(node);
        let mut slope = Some(sides.iter().map(|s| -s.1).collect::<Vec<f64>>());
        for blocks in self.kinds(node) {
            let (k, count) = (blocks[0], blocks.len() as f64);
            let Some(part) = self.part(k, node, u, violations) else {
                return Ok(None);
            };
            let (bound, x) = match lots::price(&part).or_else(|| knapsack::price(&part)) {
                Some(None) => return Ok(None),
                Some(Some((bound, x))) => {
                    run.nodes += 1; // for the node limit
                    (Some(bound), Some(x))
                }
                None => {
                    let s = run.solve(&part)?;
                    if s.status == SolveStatus::Infeasible {
                        return Ok(None);
                    }
                    (s.bound, s.x)
                }
            };
            let bound = count * bound.unwrap_or(f64::NEG_INFINITY);
            total += bound;
            size += bound.abs();
            let Some(mut x) = x else {
                slope = None;
                continue;
            };
            let block = &self.split.blocks[k];
            x.truncate(block.own.len());
            let mut at = vec![0.0; self.model.n_vars];
            block.own.iter().zip(&x).for_each(|(&j, &x)| at[j] = x);
            let value = |t: &(f64, ExprId)| t.0 * self.model.arena.evaluate(t.1, &at);
            let column = Column {
                kind: self.same[k],
                cost: block.goal.iter().map(value).sum(),
                adds: (self.split.coupling.iter())
                    .map(|(_, terms)| {
                        let own = terms.iter().filter(|t| t.1 == Some(k));
                        own.map(|t| value(&t.0)).sum()
                    })
                    .collect(),
                x,
            };
            let adds = self.adds(&column, k, node);
            if let Some(slope) = &mut slope {
                let each = slope.iter_mut().zip(adds);
                each.for_each(|(s, a)| *s += count * a);
            }
            let known = |c: &Column| c.kind == column.kind && c.x == column.x;
            let usable = column.cost.is_finite() && column.adds.iter().all(|a| a.is_finite());
            if usable && !self.columns.iter().any(known) {
                self.columns.push(column);
            }
        }
        for ((_, side), u) in sides.iter().zip(u) {
            total -= u * side;
            size += (u * side).abs();
        }
        if !violations {
            total += self.constant;
            size += self.constant.abs();
        }
        Ok(Some(Relaxed {
            value: lowered(total, size),
            slope,
        }))
    }

    /// Price until the bound of `node` is the best `L(u)`, and then with up to `cuts` rounds
    /// of cuts, which stay in `node`. `cutoff`: a bound of this is enough.
    fn price(
        &mut self,
        node: &mut Node,
        cutoff: f64,
        mut cuts: usize,
        run: &mut Run,
    ) -> Result<Priced, BuildRefusal> {
        let mut out = Priced {
            weights: None,
            stopped: None,
        };
        let done = |bound: f64| bound >= cutoff || near(cutoff, bound, run.opts);
        let empty = |node: &mut Node| {
            node.bound = f64::INFINITY;
            Ok(Priced {
                weights: None,
                stopped: None,
            })
        };
        // At this node; the bound the parent leaves is another box's.
        let mut best = f64::NEG_INFINITY;
        let (mut violations, mut penalty) = (false, 0.0f64);
        let mut next = node.u.clone();
        let (mut smoothing, mut missed) = (SMOOTHING, 0);
        // The last master's multipliers, and which way they are from the best ones.
        let mut ahead: Option<Vec<f64>> = None;
        for round in 0..ROUNDS {
            out.stopped = run.over();
            if out.stopped.is_some() {
                break;
            }
            let count = self.columns.len();
            let Some(l) = self.relax(node, &next, violations, run)? else {
                return empty(node);
            };
            if violations {
                // The least violation of the coupling rows is positive.
                let scale = (self.sides(node).iter()).fold(1.0f64, |t, s| t.max(s.1.abs()));
                if l.value > TOL * scale {
                    return empty(node);
                }
            } else {
                if let (Some(slope), Some(ahead), 0) = (&l.slope, &ahead, missed) {
                    let rise: f64 = slope.iter().zip(ahead).map(|(s, a)| s * a).sum();
                    smoothing = if rise <= 0.0 {
                        (smoothing + 0.1 * (1.0 - smoothing)).min(SMOOTHING)
                    } else if smoothing > 0.1 {
                        smoothing - 0.1
                    } else {
                        0.0
                    };
                }
                if l.value > best || round == 0 {
                    (best, node.u) = (l.value, next.clone());
                }
                node.bound = node.bound.max(l.value);
                if done(node.bound) {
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
                out.weights = Some(master.weights.clone());
            }
            if violations && feasible {
                (violations, next) = (false, node.u.clone());
                penalty *= 100.0;
                continue;
            }
            let closed = |l: f64| near(master.value, l, run.opts) || l >= master.value;
            if !violations && closed(best) || !added && next == master.u {
                if feasible {
                    let found = if cuts > 0 {
                        self.triples(node, &master.weights)
                    } else {
                        Vec::new()
                    };
                    if found.is_empty() {
                        break;
                    }
                    cuts -= 1;
                    node.u.resize(node.u.len() + found.len(), 0.0);
                    node.extra.extend(found);
                    let Some(master) = self.master(node, cost, false, run) else {
                        out.stopped = Some(run.over().unwrap_or(SolveStatus::Unresolved));
                        break;
                    };
                    (next, ahead, missed) = (master.u, None, 0);
                    continue;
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
            // Without a new column the smoothed multipliers said nothing: twice as near to
            // the master's each time, until they are the master's.
            missed = if added { 0 } else { missed + 1 };
            let share = if feasible && !violations && missed < 30 {
                (1.0 - f64::from(1u32 << missed) * (1.0 - smoothing)).max(0.0)
            } else {
                0.0
            };
            let pairs = || master.u.iter().zip(&node.u);
            next = pairs()
                .map(|(u, b)| (1.0 - share) * u + share * b)
                .collect();
            ahead = (share > 0.0).then(|| pairs().map(|(u, b)| u - b).collect());
        }
        Ok(out)
    }

    /// The cuts of three rows that `weights` breaks most.
    fn triples(&self, node: &Node, weights: &[Weight]) -> Vec<Extra> {
        let whole = |w: f64| (w - w.round()).abs() <= 1e-7;
        let units: Vec<usize> = (self.units.iter().copied())
            .filter(|&i| {
                let mut met = weights.iter().filter(|w| self.columns[w.0].adds[i] > 0.5);
                met.any(|w| !whole(w.2))
            })
            .take(CUT_ROWS)
            .collect();
        let on: Vec<(f64, Vec<bool>)> = (weights.iter())
            .map(|&(p, _, w)| {
                let adds = &self.columns[p].adds;
                (w, units.iter().map(|&i| adds[i] > 0.5).collect())
            })
            .filter(|(w, on): &(f64, Vec<bool>)| {
                !whole(*w) && on.iter().filter(|o| **o).count() > 1
            })
            .collect();
        let known = |rows: [usize; 3]| {
            let same = |e: &Extra| matches!(e.count, Count::Triple(r) if r == rows);
            node.extra.iter().any(same)
        };
        let mut found = Vec::new();
        for a in 0..units.len() {
            for b in a + 1..units.len() {
                for c in b + 1..units.len() {
                    let two = |on: &[bool]| {
                        usize::from(on[a]) + usize::from(on[b]) + usize::from(on[c]) > 1
                    };
                    let sum: f64 = on.iter().filter(|(_, on)| two(on)).map(|o| o.0).sum();
                    let rows = [units[a], units[b], units[c]];
                    if sum > 1.0 + VIOLATED && !known(rows) {
                        found.push((sum, rows));
                    }
                }
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        (found.iter().take(CUTS))
            .map(|&(_, rows)| Extra {
                count: Count::Triple(rows),
                side: (ConstraintSense::Le, 1.0),
            })
            .collect()
    }

    /// The mean of the columns by weight in each block, and the heaviest. Blocks that are the
    /// same take the columns in the order of their values, one weight 1 after the other, so
    /// that whole weights give each a column of its own (Vanderbeck 2011).
    fn mean(&self, node: &Node, weights: &[Weight]) -> (Vec<f64>, Vec<f64>) {
        let mut mean = vec![0.0; self.model.n_vars];
        let mut heavy = mean.clone();
        for (g, blocks) in self.kinds(node).iter().enumerate() {
            let mut own: Vec<(&[f64], f64)> = (weights.iter().filter(|w| w.1 == g))
                .map(|&(p, _, w)| (&self.columns[p].x[..], w))
                .collect();
            own.sort_by(|a, b| b.0.partial_cmp(a.0).expect("points of a model"));
            let each = own.iter().map(|o| o.1).sum::<f64>() / blocks.len() as f64;
            let mut at = 0;
            for &k in blocks {
                let (mut left, mut most) = (each, 0.0);
                while at < own.len() && left > 1e-9 * each {
                    let (x, w) = own[at];
                    let take = w.min(left);
                    for (&j, x) in self.split.blocks[k].own.iter().zip(x) {
                        mean[j] += take / each * x;
                        if take > most {
                            heavy[j] = *x;
                        }
                    }
                    most = take.max(most);
                    left -= take;
                    own[at].1 -= take;
                    if own[at].1 <= 1e-9 * each {
                        at += 1;
                    }
                }
            }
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
        // As many columns of each kind as it has blocks, together the best.
        let kinds = self.kinds(&Node::root(self.sides.len()));
        let mut pick = Writer::new(self.model, []);
        let mut chosen = vec![Vec::new(); kinds.len()];
        let mut rows = vec![Vec::new(); self.sides.len()];
        let mut of = Vec::new();
        for c in &self.columns {
            let kind = |blocks: &Vec<usize>| self.same[blocks[0]] == c.kind;
            let g = kinds.iter().position(kind).expect("a kind of the model");
            let z = pick.variable(VarType::Integer, 0.0, kinds[g].len() as f64);
            let cost = pick.times(c.cost, z);
            pick.aim(cost);
            chosen[g].push(pick.times(1.0, z));
            of.push(g);
            for (row, &a) in rows.iter_mut().zip(&c.adds).filter(|r| *r.1 != 0.0) {
                row.push(pick.times(a, z));
            }
        }
        if chosen.iter().all(|o| !o.is_empty()) {
            for (terms, blocks) in chosen.into_iter().zip(&kinds) {
                pick.row(terms, ConstraintSense::Eq, blocks.len() as f64);
            }
            for (terms, &(sense, side)) in rows.into_iter().zip(&self.sides) {
                if !terms.is_empty() {
                    pick.row(terms, sense, side);
                }
            }
            if let Some(z) = run.solve(&pick.finish())?.x {
                let mut x = vec![0.0; self.model.n_vars];
                let mut left: Vec<_> = kinds.iter().map(|blocks| blocks.iter()).collect();
                for ((c, &g), z) in self.columns.iter().zip(&of).zip(z) {
                    for &k in left[g].by_ref().take(z.round() as usize) {
                        let own = self.split.blocks[k].own.iter();
                        own.zip(&c.x).for_each(|(&j, v)| x[j] = *v);
                    }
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

    /// The two halves of `node`, by the first of these that is not whole: a sum over blocks
    /// that are the same, one block being the sum itself, of a variable with a cost; what
    /// two rows are served by the same block; any other such sum.
    fn halves(&self, node: &Node, weights: &[Weight], mean: &[f64]) -> Option<[Node; 2]> {
        let integer = |j: usize| self.model.variables[j].var_type != VarType::Continuous;
        let part = |v: f64| (v - v.round()).abs();
        // Distance from a whole number, the sum, whose sum.
        let mut sums: [Option<(f64, f64, BTreeSet<usize>)>; 2] = [None, None];
        for blocks in self.kinds(node) {
            let own = |k: &usize| &self.split.blocks[*k].own;
            for t in (0..own(&blocks[0]).len()).filter(|&t| integer(own(&blocks[0])[t])) {
                let of: BTreeSet<usize> = blocks.iter().map(|k| own(k)[t]).collect();
                let v: f64 = of.iter().map(|&j| mean[j]).sum();
                let later = of.len() > 1 && of.iter().all(|j| !self.costly.contains(j));
                let slot = &mut sums[usize::from(later)];
                if part(v) > WHOLE && slot.as_ref().is_none_or(|s| part(v) > s.0) {
                    *slot = Some((part(v), v, of));
                }
            }
        }
        let [first, last] = sums;
        let by_sum = |(_, v, of): (f64, f64, BTreeSet<usize>)| {
            let one = |up: bool| {
                let mut child = node.clone();
                let at = if up { v.floor() + 1.0 } else { v.floor() };
                let mut of = of.clone();
                if of.len() == 1 {
                    let j = of.pop_first().expect("one");
                    let ends = if up { &mut child.lo } else { &mut child.hi };
                    ends.insert(j, at);
                } else {
                    let sense = if up {
                        ConstraintSense::Ge
                    } else {
                        ConstraintSense::Le
                    };
                    child.extra.push(Extra {
                        count: Count::Sum(of),
                        side: (sense, at),
                    });
                    child.u.push(0.0);
                }
                child
            };
            [one(false), one(true)]
        };
        if let Some(first) = first {
            return Some(by_sum(first));
        }
        self.pair(node, weights).or_else(|| last.map(by_sum))
    }

    /// Two rows that a block serves together with a weight that is not whole: together
    /// always, or never.
    fn pair(&self, node: &Node, weights: &[Weight]) -> Option<[Node; 2]> {
        let mut best: Option<(f64, usize, usize)> = None;
        for (a, &i) in self.units.iter().enumerate() {
            for &j in &self.units[a + 1..] {
                let on = |p: usize, i: usize| self.columns[p].adds[i] > 0.5;
                let both = weights.iter().filter(|w| on(w.0, i) && on(w.0, j));
                let v: f64 = both.map(|w| w.2).sum();
                let part = v.min(1.0 - v);
                let new = !node.pairs.iter().any(|p| (p.0, p.1) == (i, j));
                if new && part > WHOLE && best.is_none_or(|b| part > b.0) {
                    best = Some((part, i, j));
                }
            }
        }
        best.map(|(_, i, j)| {
            [false, true].map(|both| {
                let mut child = node.clone();
                child.pairs.push((i, j, both));
                child
            })
        })
    }

    /// Where to split the box of a node: an integer variable that is not one in the mean, or
    /// the one whose bounds are farthest apart.
    fn cut(&self, node: &Node, mean: &[f64]) -> Option<[Node; 2]> {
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
            return Some(node.split(j, mean[j], true));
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
        Some(node.split(j, at, integer(&j)))
    }
}

impl Node {
    /// The box below and above `at` in column `j`.
    fn split(&self, j: usize, at: f64, integer: bool) -> [Node; 2] {
        let (mut down, mut up) = (self.clone(), self.clone());
        let (below, above) = match integer {
            true => (at.floor(), at.floor() + 1.0),
            false => (at, at),
        };
        down.hi.insert(j, below);
        up.lo.insert(j, above);
        [down, up]
    }

    fn root(rows: usize) -> Node {
        Node {
            lo: BTreeMap::new(),
            hi: BTreeMap::new(),
            pairs: Vec::new(),
            extra: Vec::new(),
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
    let mut p = Pricing::new(model, coupling).ok_or_else(arrays)?;
    let mut best = (opts.start.as_ref())
        .and_then(|s| check.check(s).ok())
        .map(|p| (sign * p.objective, p.x));
    // A row without variables decides by itself.
    let broken = p.split.rows.iter().any(|&i| {
        let c = &model.constraints[i];
        let v = model.arena.evaluate(c.body, &vec![0.0; model.n_vars]) - c.rhs;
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
        let mut node = open.swap_remove(k);
        // The first node is the only one without a parent's bound.
        let first = branch && node.bound == f64::NEG_INFINITY;
        let cuts = if first { CUT_ROUNDS } else { 0 };
        let found = p.price(&mut node, cutoff, cuts, &mut run)?;
        let mean = found.weights.as_ref().map(|w| p.mean(&node, w));
        if let Some((mean, heavy)) = &mean {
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
        if node.bound >= cutoff {
            closed = closed.min(node.bound);
            continue;
        }
        if found.stopped.is_some() || !branch {
            status = found.stopped.unwrap_or(SolveStatus::Feasible);
            closed = closed.min(node.bound);
            break;
        }
        if near(cutoff, node.bound, opts) {
            closed = closed.min(node.bound);
            continue;
        }
        let halves = (found.weights.as_ref().zip(mean.as_ref()))
            .and_then(|(w, (mean, _))| p.halves(&node, w, mean).or_else(|| p.cut(&node, mean)));
        match halves {
            Some(halves) => open.extend(halves),
            None => {
                status = SolveStatus::Unresolved;
                closed = closed.min(node.bound);
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, ObjectiveSense, Var};

    /// Three items, two bins that are the same and one that is not. The two halves of a
    /// node hold every point of it, cuts take none away, and no `L(u)` is above the best
    /// point: over all kinds of splits, for multipliers at random.
    #[test]
    fn halves_cuts_and_multipliers_leave_every_point() {
        let mut m = Model::new();
        let v: Vec<Var> = (0..12)
            .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
            .collect();
        let bins: Vec<&[Var]> = v.chunks(4).collect();
        let mut cost = Expr::from(0.0);
        for (k, x) in bins.iter().enumerate() {
            let (size, price) = if k == 2 { (9.0, 3.0) } else { (7.0, 2.0) };
            let load = 3.0 * x[1] + 4.0 * x[2] + 3.0 * x[3] - size * x[0];
            m.add_constraint(f64::NEG_INFINITY, load, 0.0).unwrap();
            cost += price * x[0] + 0.1 * x[2] * x[3];
        }
        for i in 1..4 {
            let sum: Expr = bins.iter().map(|x| 1.0 * x[i]).sum();
            m.add_constraint(1.0, sum, 1.0).unwrap();
        }
        m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
        let model = crate::kept::Kept::of(&m, None).split().0;
        let coupling = BTreeSet::from([3, 4, 5]);
        let mut p = Pricing::new(&model, &coupling).unwrap();
        let mut check = PointCheck::new(&model).unwrap();
        let points: Vec<(f64, Vec<f64>)> = (0..1u32 << 12)
            .map(|bits| (0..12).map(|j| f64::from(bits >> j & 1)).collect())
            .filter_map(|x: Vec<f64>| check.check(&x).ok().map(|q| (q.objective, q.x)))
            .collect();
        assert!(p.units.len() == 3 && points.len() > 10);
        let holds = |p: &Pricing, node: &Node, x: &[f64]| {
            let mut sums = vec![0.0; p.sides(node).len()];
            let mut inside = true;
            for (k, block) in p.split.blocks.iter().enumerate() {
                let own: Vec<f64> = block.own.iter().map(|&j| x[j]).collect();
                let adds = |i: usize| -> f64 {
                    let terms = p.split.coupling[i].1.iter().filter(|t| t.1 == Some(k));
                    terms
                        .map(|t| t.0 .0 * model.arena.evaluate(t.0 .1, x))
                        .sum()
                };
                let column = Column {
                    kind: p.same[k],
                    cost: 0.0,
                    adds: (0..3).map(adds).collect(),
                    x: own,
                };
                inside &= p.inside(&column, k, node);
                let adds = p.adds(&column, k, node);
                sums.iter_mut().zip(adds).for_each(|(s, a)| *s += a);
            }
            inside
                && (sums.iter().zip(p.sides(node))).all(|(v, (sense, side))| match sense {
                    ConstraintSense::Le => *v <= side + 1e-9,
                    ConstraintSense::Ge => *v >= side - 1e-9,
                    ConstraintSense::Eq => (v - side).abs() <= 1e-9,
                })
        };
        let opts = SolveOptions::default();
        let mut run = Run::new(&opts);
        let mut state = 5u64;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let (mut pairs, mut sums, mut boxes) = (0, 0, 0);
        for start in 0..8 {
            let mut node = Node::root(3);
            if start % 2 == 1 {
                let triple = Extra {
                    count: Count::Triple([0, 1, 2]),
                    side: (ConstraintSense::Le, 1.0),
                };
                node.extra.push(triple);
                node.u.push(0.0);
                assert!(points.iter().all(|x| holds(&p, &node, &x.1)));
            }
            loop {
                let here: Vec<&(f64, Vec<f64>)> =
                    points.iter().filter(|x| holds(&p, &node, &x.1)).collect();
                let best = here.iter().fold(f64::INFINITY, |t, x| t.min(x.0));
                for _ in 0..3 {
                    let u: Vec<f64> = (p.sides(&node).iter())
                        .map(|(sense, _)| match sense {
                            ConstraintSense::Le => 3.0 * unit(),
                            ConstraintSense::Ge => -3.0 * unit(),
                            ConstraintSense::Eq => 6.0 * unit() - 3.0,
                        })
                        .collect();
                    match p.relax(&node, &u, false, &mut run).unwrap() {
                        Some(l) => assert!(l.value <= best + 1e-9, "{} {best}", l.value),
                        None => assert!(here.is_empty()),
                    }
                }
                // Weights at random over the columns that the node allows.
                let kinds = p.kinds(&node);
                let mut weights = Vec::new();
                for (g, blocks) in kinds.iter().enumerate() {
                    let of = (0..p.columns.len()).filter(|&c| {
                        let column = &p.columns[c];
                        column.kind == p.same[blocks[0]] && p.inside(column, blocks[0], &node)
                    });
                    let of: Vec<(usize, f64)> = of.map(|c| (c, unit())).collect();
                    let all: f64 = of.iter().map(|o| o.1).sum();
                    let scale = blocks.len() as f64 / all;
                    weights.extend(of.into_iter().map(|(c, w)| (c, g, scale * w)));
                }
                let (mean, _) = p.mean(&node, &weights);
                let halves = match start % 4 {
                    0 | 1 => p.halves(&node, &weights, &mean),
                    2 => p.pair(&node, &weights),
                    _ => p.cut(&node, &mean),
                };
                let Some([a, b]) = halves else { break };
                pairs += usize::from(a.pairs.len() > node.pairs.len());
                sums += usize::from(a.extra.len() > node.extra.len());
                boxes += usize::from(a.hi != node.hi);
                assert!((here.iter()).all(|x| holds(&p, &a, &x.1) || holds(&p, &b, &x.1)));
                node = if unit() < 0.5 { a } else { b };
                if here.is_empty() {
                    break;
                }
            }
        }
        assert!(pairs > 2 && sums > 2 && boxes > 2, "{pairs} {sums} {boxes}");
    }
}
