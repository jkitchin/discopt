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
//! ([`crate::lots`], [`crate::knapsack`]), or by a method of the caller
//! ([`crate::PricingOracle`]). What else [`DantzigWolfeOptions`](crate::DantzigWolfeOptions)
//! offers is in the modules below.
//!
//! After `discopt/decomposition/lagrangian` and `discopt/decomposition/dantzig_wolfe`.

use crate::benders::near;
use crate::benders::{arrays, lowered, sign, Run};
use crate::blocks::{columns, split, Placed, Split, Writer};
use crate::pricing::{BlockPricer, How, Stabilization};
use crate::{knapsack, DantzigWolfeOptions};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::expr::{ConstraintSense, ExprId, ExprNode, ModelRepr, VarType};
use discopt_core::lp::simplex::dual::solve_lp_warm_csc;
use discopt_core::lp::simplex::{LpStatus, SimplexOptions, SparseCols};
use std::collections::{BTreeMap, BTreeSet, HashMap};

mod ask;
mod cuts;
mod dive;
mod end;
mod sets;
mod steady;

use dive::Probed;
use sets::Within;
pub(crate) use steady::signed;
use steady::{Round, Steady};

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
    /// A sum over the model's variables, the same for blocks that are the same.
    Linear(BTreeMap<usize, f64>),
    /// The blocks of one kind whose point lies within bounds.
    Set(Within),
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
    /// Its multipliers would be elsewhere without `around`, and its weights break rows.
    held: bool,
    u: Vec<f64>,
    weights: Vec<Weight>,
    value: f64,
    missing: f64,
}

struct Pricing<'a> {
    model: &'a ModelRepr,
    how: &'a How<'a>,
    /// The caller's method for each block that is the first of its kind, if it has one.
    pricers: Vec<Option<Box<dyn BlockPricer>>>,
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
    /// `L(u)` at the node's multipliers and what each kind of block adds to it, if there was
    /// one.
    at: Option<(f64, Vec<Low>)>,
}

/// The least cost of blocks that are the same: a proven bound of it, and a point.
#[derive(Clone)]
struct Low {
    blocks: Vec<usize>,
    bound: f64,
    x: Option<Vec<f64>>,
}

/// `L(u)`, and its slope if every block gave a point.
struct Relaxed {
    value: f64,
    slope: Option<Vec<f64>>,
    lows: Vec<Low>,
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
    let options = DantzigWolfeOptions::default();
    let how = How::plain(&options, model.n_vars);
    let Some(p) = Pricing::new(model, coupling, &how) else {
        return false;
    };
    let root = Node::root(p.sides.len());
    p.kinds(&root).iter().all(|blocks| {
        let part = p.part(blocks[0], &root, &root.u, false);
        blocks.len() > 1 && part.is_some_and(|part| knapsack::price(&part).is_some())
    })
}

/// The blocks of `model` without the rows `coupling`, one of each kind and how many it stands
/// for, with these rows at the multipliers `u`.
pub(crate) fn blocks(
    model: &ModelRepr,
    coupling: &BTreeSet<usize>,
    u: &[f64],
) -> Option<Vec<(ModelRepr, usize)>> {
    let options = DantzigWolfeOptions::default();
    let how = How::plain(&options, model.n_vars);
    let p = Pricing::new(model, coupling, &how)?;
    let root = Node::root(p.sides.len());
    (p.kinds(&root).iter())
        .map(|blocks| Some((p.part(blocks[0], &root, u, false)?, blocks.len())))
        .collect()
}

/// What the blocks give at some multipliers of the rows between them, as the model is minimised.
pub(crate) struct AtPrices {
    /// A bound of the model, minus infinity where a block has none.
    pub(crate) bound: f64,
    /// What a bound from these multipliers is at most, by the points found.
    pub(crate) most: f64,
    pub(crate) blocks: Vec<BlockAt>,
    pub(crate) nodes: usize,
}

/// A block there.
pub(crate) struct BlockAt {
    /// Its columns.
    pub(crate) own: Vec<usize>,
    /// The best point found for it.
    pub(crate) x: Vec<f64>,
    /// By how much that costs less than the given point.
    pub(crate) gain: f64,
}

/// The blocks of `model` without the rows `coupling`, with these at the multipliers `u`, each kind
/// of block solved to the absolute gap `gap` with at most `nodes` nodes. `x` is a point to compare
/// with. `None` where a block is empty, or has neither a point nor a proof that it has none.
pub(crate) fn at_prices(
    model: &ModelRepr,
    opts: &SolveOptions,
    coupling: &BTreeSet<usize>,
    (u, x): (&[f64], &[f64]),
    (gap, nodes): (f64, usize),
) -> Option<AtPrices> {
    let options = DantzigWolfeOptions::default();
    let how = How::plain(&options, model.n_vars);
    let mut p = Pricing::new(model, coupling, &how)?;
    let mut run = Run::new(opts);
    (run.part_gap, run.part_nodes) = (Some(gap), nodes);
    let root = Node::root(p.sides.len());
    let u: Vec<f64> = (p.sides.iter().zip(u))
        .map(|(s, &u)| signed(u, s.0))
        .collect();
    let found = p.relax(&root, &u, false, &mut run).ok()??;
    let given = p.sides.iter().zip(&u);
    let mut most = p.constant - given.map(|(s, u)| s.1 * u).sum::<f64>();
    let mut blocks = Vec::new();
    for low in found.lows {
        let point = low.x?;
        let cost = |k: usize, x: Vec<f64>| p.value(&p.column(k, x), k, &root, &u, false)[0];
        let least = cost(low.blocks[0], point.clone());
        most += low.blocks.len() as f64 * least;
        blocks.extend(low.blocks.iter().map(|&k| {
            let own = p.split.blocks[k].own.clone();
            let here = own.iter().map(|&j| x[j]).collect();
            BlockAt {
                gain: cost(k, here) - least,
                x: point[..own.len()].to_vec(),
                own,
            }
        }));
    }
    Some(AtPrices {
        bound: found.value,
        most,
        blocks,
        nodes: run.nodes,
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
    fn new(model: &'a ModelRepr, coupling: &BTreeSet<usize>, how: &'a How<'a>) -> Option<Self> {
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
        let mut p = Pricing {
            model,
            how,
            pricers: Vec::new(),
            units: units.collect(),
            costly: costly.collect(),
            same: alike(model, &split),
            constant: split.goal.iter().map(value).sum(),
            split,
            sides,
            columns: Vec::new(),
        };
        p.ask_oracles();
        Some(p)
    }

    /// The blocks by what `node` leaves the same.
    fn kinds(&self, node: &Node) -> Vec<Vec<usize>> {
        type Key = (usize, Vec<(usize, u64, u64)>, Vec<Vec<(usize, u64)>>);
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
                        .map(|(t, _)| (t, 0))
                        .collect(),
                ),
                Count::Linear(of) => Some(
                    (own.clone())
                        .filter_map(|(t, j)| Some((t, of.get(j)?.to_bits())))
                        .collect(),
                ),
                Count::Triple(_) | Count::Set(_) => None,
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
            Count::Linear(of) => {
                let own = self.split.blocks[k].own.iter().zip(&column.x);
                own.filter_map(|(j, x)| Some(of.get(j)? * x)).sum()
            }
            Count::Set(set) => f64::from(u8::from(set.kind == column.kind && set.holds(&column.x))),
        });
        column.adds.iter().copied().chain(extra).collect()
    }

    /// The master over the columns inside `node`; the artificials cost `penalty`, and the
    /// columns nothing if `violations`. With `around`, multipliers and distances from them,
    /// its own stay as near.
    fn master(
        &self,
        node: &Node,
        penalty: f64,
        violations: bool,
        around: Option<&[(f64, f64)]>,
        run: &Run,
    ) -> Option<Master> {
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
        let each = |s: &(ConstraintSense, f64)| if s.0 == ConstraintSense::Eq { 4 } else { 2 };
        let artificial = inside.len()..inside.len() + sides.iter().map(each).sum::<usize>();
        // A multiplier `u <= c + d` is a column of the row `-u y`, and `u >= c - d` one of
        // the other sign.
        for (i, &(center, far)) in around.unwrap_or(&[]).iter().enumerate() {
            column(&[(i, -1.0)], center + far, INF);
            column(&[(i, 1.0)], far - center, INF);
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
        let held = r.x[artificial.end..].iter().sum::<f64>() > TOL;
        let missing = artificial.map(|j| if c[j] > 0.0 { r.x[j] } else { 0.0 });
        Some(Master {
            held,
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
                Count::Linear(of) => {
                    let own = block.own.iter();
                    let own: Vec<(usize, f64)> =
                        own.filter_map(|j| Some((w.at[j], *of.get(j)?))).collect();
                    if !own.is_empty() {
                        let own = own.into_iter().map(|(here, a)| w.times(a, here)).collect();
                        let sum = crate::model::sum_of(&mut w.out.arena, own);
                        let priced = crate::model::scaled(&mut w.out.arena, u, sum);
                        w.aim(priced);
                    }
                }
                Count::Set(set) if set.kind == self.same[k] => {
                    set.write(&mut w, self.model, &block.own, u);
                }
                Count::Set(_) => {}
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
        let mut lows = Vec::new();
        for blocks in self.kinds(node) {
            let (k, count) = (blocks[0], blocks.len() as f64);
            let Some((bound, x)) = self.cheapest(k, node, u, violations, run)? else {
                return Ok(None);
            };
            lows.push(Low {
                blocks,
                bound,
                x: x.clone(),
            });
            let bound = count * bound;
            total += bound;
            size += bound.abs();
            let Some(x) = x else {
                slope = None;
                continue;
            };
            let column = self.column(k, x);
            let adds = self.adds(&column, k, node);
            if let Some(slope) = &mut slope {
                let each = slope.iter_mut().zip(adds);
                each.for_each(|(s, a)| *s += count * a);
            }
            self.add(column);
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
            lows,
        }))
    }

    /// The point `x` of block `k` as a column.
    fn column(&self, k: usize, mut x: Vec<f64>) -> Column {
        let block = &self.split.blocks[k];
        x.truncate(block.own.len());
        let mut at = vec![0.0; self.model.n_vars];
        block.own.iter().zip(&x).for_each(|(&j, &x)| at[j] = x);
        let value = |t: &(f64, ExprId)| t.0 * self.model.arena.evaluate(t.1, &at);
        Column {
            kind: self.same[k],
            cost: block.goal.iter().map(value).sum(),
            adds: (self.split.coupling.iter())
                .map(|(_, terms)| {
                    let own = terms.iter().filter(|t| t.1 == Some(k));
                    own.map(|t| value(&t.0)).sum()
                })
                .collect(),
            x,
        }
    }

    /// Keep `column` for the master, unless it is there or no number.
    fn add(&mut self, column: Column) {
        let known = |c: &Column| c.kind == column.kind && c.x == column.x;
        let usable = column.cost.is_finite() && column.adds.iter().all(|a| a.is_finite());
        if usable && !self.columns.iter().any(known) {
            self.columns.push(column);
        }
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
            at: None,
        };
        let done = |bound: f64| bound >= cutoff || near(cutoff, bound, run.opts);
        let empty = |node: &mut Node| {
            node.bound = f64::INFINITY;
            Ok(Priced {
                weights: None,
                stopped: None,
                at: None,
            })
        };
        // At this node; the bound the parent leaves is another box's.
        let mut best = f64::NEG_INFINITY;
        let (mut violations, mut penalty) = (false, 0.0f64);
        let mut next = node.u.clone();
        let mut steady = Steady::new(self.how.options.stabilization, &node.u);
        let rounds = if self.how.at.is_some() { 1 } else { ROUNDS };
        for round in 0..rounds {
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
                steady.learn(&l, &next, l.value > best);
                if l.value > best || round == 0 {
                    (best, node.u) = (l.value, next.clone());
                    out.at = l.value.is_finite().then_some((l.value, l.lows));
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
            let around = (!violations).then(|| steady.around(&node.u)).flatten();
            let mut master = self.master(node, cost, violations, around.as_deref(), run);
            // Where the box says that this is all, or nothing new was found, without it.
            let enough = |m: &Master| {
                !added || m.missing > TOL || m.value <= best || near(m.value, best, run.opts)
            };
            if around.is_some() && master.as_ref().is_none_or(enough) {
                master = self.master(node, cost, violations, None, run);
            }
            let Some(master) = master else {
                out.stopped = Some(run.over().unwrap_or(SolveStatus::Unresolved));
                break;
            };
            let feasible = master.missing <= TOL && !master.held;
            if feasible {
                out.weights = Some(master.weights.clone());
            }
            if violations && feasible {
                (violations, next) = (false, node.u.clone());
                penalty *= 100.0;
                continue;
            }
            let closed =
                |l: f64| !master.held && (near(master.value, l, run.opts) || l >= master.value);
            if !violations && closed(best) || !added && next == master.u {
                if feasible {
                    let mut found = Vec::new();
                    if cuts > 0 {
                        found = self.triples(node, &master.weights);
                        if self.how.options.cuts {
                            found.extend(self.row_cuts(node, &master.weights));
                        }
                    }
                    if found.is_empty() {
                        break;
                    }
                    cuts -= 1;
                    node.u.resize(node.u.len() + found.len(), 0.0);
                    node.extra.extend(found);
                    let Some(master) = self.master(node, cost, false, None, run) else {
                        out.stopped = Some(run.over().unwrap_or(SolveStatus::Unresolved));
                        break;
                    };
                    next = master.u;
                    steady.restart(&next);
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
            let round = Round {
                steer: feasible && !violations,
                added,
                best,
                cutoff,
            };
            next = steady.next(self, node, &master, &round, run);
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
        let root = Node::root(self.sides.len());
        out.extend(self.choice(&root, &self.columns, run)?.1);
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
            let more = self.rest_solved(&out[k], run)?;
            out.extend(more);
        }
        Ok(out)
    }

    /// As many of `of` for each kind of block as it has blocks, together the best with the
    /// rows of the master at `node`: a proven bound, infinite if there is no choice, and the
    /// point. Not a number stands for no answer.
    fn choice(
        &self,
        node: &Node,
        of: &[Column],
        run: &mut Run,
    ) -> Result<(f64, Option<Vec<f64>>), BuildRefusal> {
        let kinds = self.kinds(node);
        let sides = self.sides(node);
        let mut pick = Writer::new(self.model, []);
        let mut chosen = vec![Vec::new(); kinds.len()];
        let mut rows = vec![Vec::new(); sides.len()];
        let mut from = Vec::new();
        let mut size = self.constant.abs();
        for c in of {
            for (g, blocks) in kinds.iter().enumerate() {
                let k = blocks[0];
                if self.same[k] != c.kind || !self.inside(c, k, node) {
                    continue;
                }
                let z = pick.variable(VarType::Integer, 0.0, blocks.len() as f64);
                let cost = pick.times(c.cost, z);
                pick.aim(cost);
                size += c.cost.abs() * blocks.len() as f64;
                chosen[g].push(pick.times(1.0, z));
                from.push((c, g));
                let adds = self.adds(c, k, node);
                for (row, &a) in rows.iter_mut().zip(&adds).filter(|r| *r.1 != 0.0) {
                    row.push(pick.times(a, z));
                }
            }
        }
        if chosen.iter().any(|o| o.is_empty()) {
            return Ok((f64::INFINITY, None));
        }
        for (terms, blocks) in chosen.into_iter().zip(&kinds) {
            pick.row(terms, ConstraintSense::Eq, blocks.len() as f64);
        }
        for (terms, (sense, side)) in rows.into_iter().zip(sides) {
            if !terms.is_empty() {
                pick.row(terms, sense, side);
            }
        }
        let s = run.solve(&pick.finish())?;
        let bound = match (s.status, s.bound) {
            (SolveStatus::Infeasible, _) => f64::INFINITY,
            (_, Some(b)) => lowered(b + self.constant, size),
            _ => f64::NAN,
        };
        let point = s.x.map(|z| {
            let mut x = vec![0.0; self.model.n_vars];
            let mut left: Vec<_> = kinds.iter().map(|blocks| blocks.iter()).collect();
            for (&(c, g), z) in from.iter().zip(z) {
                for &k in left[g].by_ref().take(z.round() as usize) {
                    let own = self.split.blocks[k].own.iter();
                    own.zip(&c.x).for_each(|(&j, v)| x[j] = *v);
                }
            }
            x
        });
        Ok((bound, point))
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
        Some(node.split(j, inside(mean[j], lo, hi), integer(&j)))
    }
}

/// `x` moved off the ends of `[lo, hi]`, where a split would leave one side as it was. Off
/// the one end of an open side by at least 1 and by its own size.
fn inside(x: f64, lo: f64, hi: f64) -> f64 {
    match (lo > -INF, hi < INF) {
        (true, true) => x.clamp(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo)),
        (true, false) => x.max(lo + lo.abs().max(1.0)),
        (false, true) => x.min(hi - hi.abs().max(1.0)),
        (false, false) => x,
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

/// A point of the model with its value as it is minimised.
type Best = Option<(f64, Vec<f64>)>;

/// Take the best of `points` that are ones of the model; its value.
fn keep(p: &mut Pricing, check: &mut PointCheck, best: &mut Best, points: Vec<Vec<f64>>) -> f64 {
    for x in points {
        if let Ok(q) = check.check(&x) {
            let value = sign(p.model) * q.objective;
            if best.as_ref().is_none_or(|b| value < b.0) {
                p.remember(&q.x);
                *best = Some((value, q.x));
            }
        }
    }
    best.as_ref().map_or(f64::INFINITY, |b| b.0)
}

/// Solve `model` with the rows `coupling` priced. Only the Lagrangian bound, and a point
/// if one is found with it, where `how` does not ask for branching.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    coupling: &BTreeSet<usize>,
    how: &How,
) -> Result<Solution, BuildRefusal> {
    let mut run = Run::new(opts);
    run.part_gap = how.at.as_ref().map(|at| at.gap);
    let mut check = PointCheck::new(model).map_err(|detail| BuildRefusal {
        kind: RefusalKind::Function,
        detail,
    })?;
    let sign = sign(model);
    let mut p = Pricing::new(model, coupling, how).ok_or_else(arrays)?;
    let mut best = (opts.start.as_ref())
        .and_then(|s| check.check(s).ok())
        .map(|p| (sign * p.objective, p.x));
    let options = how.options;
    if let Some((_, x)) = &best {
        p.remember(x);
    }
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
    let mut root = Node::root(p.sides.len());
    if let Some(at) = &how.at {
        let given = p.sides.iter().zip(&at.u);
        root.u = given.map(|(s, &u)| signed(u, s.0)).collect();
    }
    let mut open = vec![root];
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
        let first = node.bound == f64::NEG_INFINITY;
        let cuts = if first && (how.branch || options.cuts) {
            CUT_ROUNDS
        } else {
            0
        };
        let found = p.price(&mut node, cutoff, cuts, &mut run)?;
        let mean = found.weights.as_ref().map(|w| p.mean(&node, w));
        let mut cutoff = cutoff;
        if let (Some((mean, heavy)), true) = (&mean, how.at.is_none()) {
            let points = p.points(mean, heavy, &mut run)?;
            cutoff = keep(&mut p, &mut check, &mut best, points);
        }
        let more = |node: &Node, cutoff: f64| {
            found.stopped.is_none() && node.bound < cutoff && !near(cutoff, node.bound, opts)
        };
        if let (true, Some(weights)) = (
            options.diving && first && more(&node, cutoff),
            &found.weights,
        ) {
            let points = p.dive(&node, weights, cutoff, &mut run)?;
            cutoff = keep(&mut p, &mut check, &mut best, points);
        }
        if let (true, Some(at)) = (options.enumerate > 0 && more(&node, cutoff), &found.at) {
            let (bound, points) = p.end(&node, at, cutoff, &mut run)?;
            node.bound = node.bound.max(bound);
            cutoff = keep(&mut p, &mut check, &mut best, points);
        }
        if options.hand_over > 0 && first && how.branch && more(&node, cutoff) {
            let (bound, point) = p.hand_over(best.as_ref().map(|b| b.1.clone()), &mut run)?;
            node.bound = node.bound.max(bound);
            cutoff = keep(&mut p, &mut check, &mut best, point.into_iter().collect());
        }
        if node.bound >= cutoff {
            closed = closed.min(node.bound);
            continue;
        }
        if found.stopped.is_some() || !how.branch {
            status = found.stopped.unwrap_or(SolveStatus::Feasible);
            closed = closed.min(node.bound);
            break;
        }
        if near(cutoff, node.bound, opts) {
            closed = closed.min(node.bound);
            continue;
        }
        if let (true, Some(at)) = (options.probing && cutoff.is_finite(), &found.at) {
            match p.probe(&mut node, at, cutoff, &mut run)? {
                Probed::Fixed(0) => {}
                Probed::Fixed(_) => {
                    open.push(node); // to be priced again
                    continue;
                }
                Probed::Nothing => {
                    closed = closed.min(cutoff);
                    continue;
                }
            }
        }
        let halves = (found.weights.as_ref().zip(mean.as_ref())).and_then(|(w, (mean, _))| {
            let sets = || options.bound_sets.then(|| p.bound_sets(&node, w)).flatten();
            (p.halves(&node, w, mean).or_else(sets)).or_else(|| p.cut(&node, mean))
        });
        match halves {
            Some(halves) => open.extend(halves),
            None => {
                status = SolveStatus::Unresolved;
                closed = closed.min(node.bound);
            }
        }
    }
    let bound = open.iter().map(|n| n.bound).fold(closed, f64::min);
    if let (true, Some((value, _))) = (p.asks(), &best) {
        // Some node holds that point.
        if bound > value + 1e-5 * value.abs().max(1.0) {
            return Err(BuildRefusal {
                kind: RefusalKind::Operator,
                detail: format!(
                    "the claims of a pricing oracle add up to {}, and a point has the value {}",
                    sign * bound,
                    sign * value
                ),
            });
        }
    }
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

    /// A mean that stands on an end of an open side gave a child equal to its parent.
    #[test]
    fn a_split_leaves_neither_side_as_it_was() {
        let ends = [(0.0, INF), (-3.0, INF), (-INF, 7.0), (2.0, 4.0), (1e6, INF)];
        for (lo, hi) in ends {
            for x in [lo, hi].into_iter().filter(|x| x.abs() < INF) {
                let at = inside(x, lo, hi);
                assert!(lo < at && at < hi, "{x} in [{lo}, {hi}] gave {at}");
                assert!(at.floor() < hi && at.floor() + 1.0 > lo + 0.5, "{at}");
            }
        }
        assert_eq!(inside(5.0, 0.0, INF), 5.0);
        assert_eq!(inside(-5.0, -INF, INF), -5.0);
    }
    use crate::{Expr, Model, ObjectiveSense, Var};

    fn dice(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        }
    }

    /// Whether `node` holds `x`, a point of the model.
    fn holds(p: &Pricing, node: &Node, x: &[f64]) -> bool {
        let mut sums = vec![0.0; p.sides(node).len()];
        let mut inside = true;
        for (k, block) in p.split.blocks.iter().enumerate() {
            let column = p.column(k, block.own.iter().map(|&j| x[j]).collect());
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
    }

    /// Weights at random over the columns that `node` allows.
    fn weights(p: &Pricing, node: &Node, unit: &mut impl FnMut() -> f64) -> Vec<Weight> {
        let mut weights = Vec::new();
        for (g, blocks) in p.kinds(node).iter().enumerate() {
            let of = (0..p.columns.len()).filter(|&c| {
                let column = &p.columns[c];
                column.kind == p.same[blocks[0]] && p.inside(column, blocks[0], node)
            });
            let of: Vec<(usize, f64)> = of.map(|c| (c, unit())).collect();
            let all: f64 = of.iter().map(|o| o.1).sum();
            let scale = blocks.len() as f64 / all;
            weights.extend(of.into_iter().map(|(c, w)| (c, g, scale * w)));
        }
        weights
    }

    /// Multipliers at random with the signs of the rows.
    fn multipliers(p: &Pricing, node: &Node, unit: &mut impl FnMut() -> f64) -> Vec<f64> {
        (p.sides(node).iter())
            .map(|(sense, _)| match sense {
                ConstraintSense::Le => 3.0 * unit(),
                ConstraintSense::Ge => -3.0 * unit(),
                ConstraintSense::Eq => 6.0 * unit() - 3.0,
            })
            .collect()
    }

    /// Two blocks that are the same and one that is not, of whole variables up to 2 and rows
    /// that are not all partitions: splits on sets of bounds keep every point, cuts from the
    /// rows take none away, what is priced with them is a bound, and nothing that probing
    /// fixes was better than the cutoff.
    #[test]
    fn sets_row_cuts_and_probing_leave_every_point() {
        let mut unit = dice(11);
        let (mut sets, mut cuts, mut bounds, mut fixed) = (0, 0, 0, 0);
        for round in 0..12 {
            let mut m = Model::new();
            let size = [1.0, 2.0][round % 2];
            let v: Vec<Var> = (0..9)
                .map(|_| m.add_var(VarType::Integer, 0.0, size).unwrap())
                .collect();
            let own = [2.0, 3.0, 4.0 + (3.0 * unit()).floor()];
            let mut cost = Expr::from(0.0);
            for (k, x) in v.chunks(3).enumerate() {
                let more = if k == 2 { 1.0 } else { 0.0 };
                let more = if round > 5 { 0.7 * k as f64 } else { more };
                let load = (own[0] + more) * x[0] + own[1] * x[1] + own[2] * x[2];
                m.add_constraint(f64::NEG_INFINITY, load, 7.0 * size)
                    .unwrap();
                cost -= 5.0 * x[0] + (6.0 + more) * x[1] + 7.0 * x[2];
            }
            let mut linking = |a: [f64; 3], b: [f64; 3], side: f64| {
                let same = v.chunks(3).take(2).flat_map(|x| x.iter().zip(a));
                let sum: Expr = same.chain(v[6..].iter().zip(b)).map(|(&x, a)| a * x).sum();
                m.add_constraint(f64::NEG_INFINITY, sum, side).unwrap();
            };
            linking(
                [3.0, 5.0, 7.0],
                [4.0, 5.0, 6.0],
                (15.0 + 5.0 * unit()) * size,
            );
            linking([1.0, 1.0, 0.0], [1.0, 1.0, 1.0], size);
            linking([0.0, 1.0, 1.0], [1.0, 1.0, 0.0], size);
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            let model = crate::kept::Kept::of(&m, None).split().0;
            let coupling = BTreeSet::from([3, 4, 5]);
            let options = DantzigWolfeOptions::default();
            let how = How::plain(&options, 9);
            let mut p = Pricing::new(&model, &coupling, &how).unwrap();
            assert_eq!(p.same, if round > 5 { [0, 1, 2] } else { [0, 0, 2] });
            let mut check = PointCheck::new(&model).unwrap();
            let base = size as usize + 1;
            let points: Vec<(f64, Vec<f64>)> = (0..base.pow(9))
                .map(|c| (0..9).map(|j| (c / base.pow(j) % base) as f64).collect())
                .filter_map(|x: Vec<f64>| check.check(&x).ok().map(|q| (q.objective, q.x)))
                .collect();
            assert!(points.len() > 10);
            let opts = SolveOptions::default();
            let mut run = Run::new(&opts);
            for j in 0..9 {
                let mut node = Node::root(3);
                node.lo.insert(j, 1.0);
                let here = || points.iter().filter(|x| x.1[j] >= 1.0);
                let best = here().fold(f64::INFINITY, |t, x| t.min(x.0));
                let found = p.price(&mut node, f64::INFINITY, 0, &mut run).unwrap();
                assert!(node.bound <= best + 1e-9);
                let (Some(at), true) = (found.at, round > 5) else {
                    continue;
                };
                let cutoff = best + 0.5;
                let done = p.probe(&mut node, &at, cutoff, &mut run).unwrap();
                if let Probed::Fixed(n) = done {
                    fixed += n;
                }
                let gone = |x: &[f64]| match done {
                    Probed::Nothing => true,
                    Probed::Fixed(_) => !holds(&p, &node, x),
                };
                assert!(here().all(|x| !gone(&x.1) || x.0 >= cutoff - 1e-9));
            }
            for _ in 0..if round > 5 { 0 } else { 4 } {
                let mut node = Node::root(3);
                for _ in 0..4 {
                    let here: Vec<&(f64, Vec<f64>)> =
                        points.iter().filter(|x| holds(&p, &node, &x.1)).collect();
                    let best = here.iter().fold(f64::INFINITY, |t, x| t.min(x.0));
                    for _ in 0..3 {
                        node.u = multipliers(&p, &node, &mut unit);
                        let u = node.u.clone();
                        match p.relax(&node, &u, false, &mut run).unwrap() {
                            Some(l) => {
                                assert!(l.value <= best + 1e-9, "{} {best}", l.value);
                                bounds += 1;
                            }
                            None => assert!(here.is_empty()),
                        }
                    }
                    let w = weights(&p, &node, &mut unit);
                    let found = p.row_cuts(&node, &w);
                    for cut in found {
                        cuts += 1;
                        node.extra.push(cut);
                        node.u.push(0.0);
                        assert!(here.iter().all(|x| holds(&p, &node, &x.1)));
                    }
                    let Some([a, b]) = p.bound_sets(&node, &w) else {
                        break;
                    };
                    sets += 1;
                    assert!((here.iter()).all(|x| holds(&p, &a, &x.1) || holds(&p, &b, &x.1)));
                    node = if unit() < 0.5 { a } else { b };
                }
            }
        }
        let counts = (sets, cuts, bounds, fixed);
        assert!(
            sets > 20 && cuts > 20 && bounds > 50 && fixed > 5,
            "{counts:?}"
        );
    }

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
        let options = DantzigWolfeOptions::default();
        let how = How::plain(&options, 12);
        let mut p = Pricing::new(&model, &coupling, &how).unwrap();
        let mut check = PointCheck::new(&model).unwrap();
        let points: Vec<(f64, Vec<f64>)> = (0..1u32 << 12)
            .map(|bits| (0..12).map(|j| f64::from(bits >> j & 1)).collect())
            .filter_map(|x: Vec<f64>| check.check(&x).ok().map(|q| (q.objective, q.x)))
            .collect();
        assert!(p.units.len() == 3 && points.len() > 10);
        let opts = SolveOptions::default();
        let mut run = Run::new(&opts);
        let mut unit = dice(5);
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
                    let u = multipliers(&p, &node, &mut unit);
                    match p.relax(&node, &u, false, &mut run).unwrap() {
                        Some(l) => assert!(l.value <= best + 1e-9, "{} {best}", l.value),
                        None => assert!(here.is_empty()),
                    }
                }
                let weights = weights(&p, &node, &mut unit);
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
