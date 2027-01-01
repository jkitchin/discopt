//! Benders decomposition (#2610): the variables of a first stage are chosen by a master
//! problem, and what is left falls into blocks.
//!
//! The master holds the rows and terms of the first stage `x` and an estimate `t_k` of
//! each block's value `v_k(x)`. Its bound is a bound of the model, and grows with cuts.
//! A cut is made at the master's point by any slopes `p`:
//!
//! ```text
//! v_k(x) >= p x + c,   c <= min over (z, y) in the block of f_k(z, y) - p z
//! ```
//!
//! where `c` is the proven bound of a solve. So it holds whatever the slopes are, also
//! for blocks that are not convex or have integers. For a convex block, linear ones among
//! them, the multipliers give slopes with which it is tight at the point (Benders 1962,
//! Geoffrion 1972). Where a gap is left and the first stage is 0/1, the value itself,
//! proven by a solve, is used at that point only (Laporte and Louveaux 1993). A block
//! without a solution is treated the same with the sum of its violations, or its point is
//! excluded.
//!
//! After `discopt/decomposition/benders`.

use crate::blocks::{split, Block, Split, Writer};
use crate::linear::gap_closed;
use crate::PounceLocal;
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{Solution, SolveMethod, SolveOptions, SolveStatus};
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ExprId, ModelRepr, ObjectiveSense, VarType};
use std::collections::BTreeSet;
use std::time::Duration;

/// Parts are solved this much more exactly than the whole.
const FINER: f64 = 0.1;
/// Most time for the multipliers of a block.
const SLOPES: Duration = Duration::from_secs(10);
/// A violation below this is none, relative to 1.
const TOL: f64 = 1e-6;

/// `sum a x + b t <= rhs` over columns of the model and, if `b` is there, an estimate.
struct Cut {
    slopes: Vec<(usize, f64)>,
    estimate: Option<(usize, f64)>,
    rhs: f64,
}

/// Counts and limits of one run.
pub(crate) struct Run<'a> {
    pub(crate) opts: &'a SolveOptions,
    pub(crate) deadline: Option<Instant>,
    pub(crate) nodes: usize,
    /// The absolute gap of a part, where it is not [`FINER`] than that of the whole.
    pub(crate) part_gap: Option<f64>,
    /// Most nodes of a part.
    pub(crate) part_nodes: usize,
}

impl<'a> Run<'a> {
    pub(crate) fn new(opts: &'a SolveOptions) -> Self {
        Run {
            opts,
            deadline: opts.time_limit.and_then(|t| Instant::now().checked_add(t)),
            nodes: 0,
            part_gap: None,
            part_nodes: usize::MAX,
        }
    }

    /// Whether to stop, and why.
    pub(crate) fn over(&self) -> Option<SolveStatus> {
        let flag = self.opts.interrupt.as_ref();
        if flag.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
            return Some(SolveStatus::Interrupted);
        }
        if self.nodes >= self.opts.max_nodes {
            return Some(SolveStatus::NodeLimit);
        }
        crate::direct::over(self.deadline).then_some(SolveStatus::TimeLimit)
    }

    /// The options of a part.
    pub(crate) fn of_part(&self) -> SolveOptions {
        SolveOptions {
            time_limit: (self.deadline).map(|d| d.saturating_duration_since(Instant::now())),
            max_nodes: (self.opts.max_nodes.saturating_sub(self.nodes)).min(self.part_nodes),
            rel_gap: FINER * self.opts.rel_gap,
            abs_gap: (self.part_gap).unwrap_or(FINER * self.opts.abs_gap),
            start: None,
            log: None,
            first_point: None, // a part's is none of the model
            ..self.opts.clone()
        }
    }

    /// A part, minimised.
    pub(crate) fn solve(&mut self, part: &ModelRepr) -> Result<Solution, BuildRefusal> {
        let s = crate::solve(part, &self.of_part())?;
        self.nodes += s.nodes;
        Ok(s)
    }

    /// The answer: `bound` and `best` in the sense of a minimisation.
    pub(crate) fn finish(
        &self,
        model: &ModelRepr,
        status: SolveStatus,
        bound: f64,
        best: Option<(f64, Vec<f64>)>,
    ) -> Solution {
        let sign = sign(model);
        let value = best.as_ref().map(|b| b.0);
        let bound = value.map_or(bound, |v| v.min(bound));
        let closed = value.is_some_and(|v| near(v, bound, self.opts));
        Solution {
            method: SolveMethod::Decomposition,
            status: if closed { SolveStatus::Optimal } else { status },
            objective: value.map(|v| sign * v),
            solutions: usize::from(best.is_some()),
            x: best.map(|b| b.1),
            bound: (bound.is_finite()).then_some(sign * bound),
            nodes: self.nodes,
            rejected_points: 0,
            local_calls: 0,
            local_improvements: 0,
            local_iterations: 0,
            root_bound: None,
            root_at: None,
            infeasible_how: None,
            refuted: None,
            bound_contradicted: false,
            warning: None,
        }
    }
}

/// Whether the gap between two numbers is closed; not where one is infinite.
pub(crate) fn near(value: f64, bound: f64, opts: &SolveOptions) -> bool {
    value.is_finite() && bound.is_finite() && gap_closed(value, bound, opts)
}

pub(crate) fn sign(model: &ModelRepr) -> f64 {
    match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    }
}

pub(crate) fn arrays() -> BuildRefusal {
    BuildRefusal {
        kind: RefusalKind::Array,
        detail: "a decomposition takes scalar variables and expressions only".into(),
    }
}

/// `bound` less the rounding of a sum of numbers of size `size`.
pub(crate) fn lowered(bound: f64, size: f64) -> f64 {
    bound - 1e-12 * size.max(1.0)
}

/// How a block is written.
enum As<'a> {
    /// With the first stage fixed at this point.
    At(&'a [f64]),
    /// Without the integrality of the first stage and with these slopes subtracted.
    Sloped(&'a [f64]),
}

/// `block` as a model: its value, or the least sum of violations of its rows.
fn part<'a>(model: &'a ModelRepr, block: &Block, how: &As, violations: bool) -> Writer<'a> {
    let mut w = Writer::new(model, block.shared.iter().chain(&block.own).copied());
    for (k, &j) in block.shared.iter().enumerate() {
        let here = w.at[&j];
        let v = &mut w.out.variables[here];
        match how {
            As::At(x) => (v.lb[0], v.ub[0]) = (x[j], x[j]),
            As::Sloped(p) => {
                v.var_type = VarType::Continuous;
                if p.get(k).is_some_and(|p| *p != 0.0) {
                    let t = w.times(-p[k], here);
                    w.aim(t);
                }
            }
        }
    }
    if !violations {
        for &t in &block.goal {
            let t = w.term(t);
            w.aim(t);
        }
    }
    for &i in &block.rows {
        let mut more = Vec::new();
        if violations {
            let sense = model.constraints[i].sense;
            let signs = [
                (sense != ConstraintSense::Ge).then_some(-1.0),
                (sense != ConstraintSense::Le).then_some(1.0),
            ];
            for sign in signs.into_iter().flatten() {
                let slack = w.variable(VarType::Continuous, 0.0, f64::INFINITY);
                let one = w.times(1.0, slack);
                w.aim(one);
                more.push(w.times(sign, slack));
            }
        }
        w.copy_row(i, more);
    }
    w
}

/// The change of the best value of `fixed` with each of the first `count` variables, which
/// are fixed there; the integers stay as in `x`.
fn slopes(mut fixed: ModelRepr, x: &[f64], count: usize, time: Duration) -> Vec<f64> {
    for (v, &x) in fixed.variables.iter_mut().zip(x) {
        if v.var_type != VarType::Continuous {
            v.var_type = VarType::Continuous;
            (v.lb[0], v.ub[0]) = (x.round(), x.round());
        }
    }
    let found = match crate::linear::multipliers(&fixed, time) {
        Some(found) => found,
        None => (PounceLocal::new(&fixed).ok()).and_then(|mut l| l.multipliers(x, &fixed, time)),
    };
    let mut out = found.map_or(Vec::new(), |f| f.1);
    out.resize(count, 0.0);
    out.iter_mut()
        .filter(|p| !p.is_finite() || p.abs() > 1e12)
        .for_each(|p| *p = 0.0);
    out
}

struct Benders<'a> {
    model: &'a ModelRepr,
    split: Split,
    first: BTreeSet<usize>,
    cuts: Vec<Cut>,
    /// A bound of each block's value over all of the first stage.
    floor: Vec<f64>,
}

impl Benders<'_> {
    /// The master, and the column of each estimate in it.
    fn master(&self) -> (Writer<'_>, Vec<usize>) {
        let mut w = Writer::new(self.model, self.first.iter().copied());
        let mut estimates = Vec::new();
        for floor in &self.floor {
            let t = w.variable(VarType::Continuous, *floor, f64::INFINITY);
            let one = w.times(1.0, t);
            w.aim(one);
            estimates.push(t);
        }
        for &t in &self.split.goal {
            let t = w.term(t);
            w.aim(t);
        }
        self.split.rows.iter().for_each(|&i| w.copy_row(i, vec![]));
        for cut in &self.cuts {
            let mut terms: Vec<ExprId> = (cut.slopes.iter())
                .map(|&(j, a)| {
                    let here = w.at[&j];
                    w.times(a, here)
                })
                .collect();
            if let Some((k, b)) = cut.estimate {
                terms.push(w.times(b, estimates[k]));
            }
            w.row(terms, ConstraintSense::Le, cut.rhs);
        }
        (w, estimates)
    }

    /// Whether the variables `block` shares are all 0/1.
    fn binary(&self, block: &Block) -> bool {
        block.shared.iter().all(|&j| {
            let v = &self.model.variables[j];
            v.var_type != VarType::Continuous && v.lb[0] >= 0.0 && v.ub[0] <= 1.0
        })
    }

    /// The number of variables `block` shares that differ from `x`: slopes and a constant.
    fn distance(&self, block: &Block, x: &[f64]) -> (Vec<(usize, f64)>, f64) {
        let one = |j: &usize| x[*j] > 0.5;
        let slopes = |j: &usize| (*j, if one(j) { -1.0 } else { 1.0 });
        let count = block.shared.iter().filter(|j| one(j)).count();
        (block.shared.iter().map(slopes).collect(), count as f64)
    }

    /// A cut on the value of block `k`, or on its violation, at `x`, where it is `value`
    /// at least and `estimate` is the master's. Whether the cut moves the master.
    fn cut(
        &mut self,
        (k, value, estimate): (usize, f64, f64),
        x: &[f64],
        y: &[f64],
        violations: bool,
        run: &mut Run,
    ) -> Result<bool, BuildRefusal> {
        let block = &self.split.blocks[k];
        let time = run.deadline.map_or(SLOPES, |d| {
            SLOPES.min(d.saturating_duration_since(Instant::now()))
        });
        let time = discopt_core::clock::budget(time); // under `determine`, the solves' own caps
        let count = block.shared.len();
        let fixed = part(self.model, block, &As::At(x), violations).finish();
        let p = slopes(fixed, y, count, time);
        let sloped = part(self.model, block, &As::Sloped(&p), violations).finish();
        let c = run.solve(&sloped)?.bound.unwrap_or(f64::NEG_INFINITY);
        let own = |j: usize, p: f64| (p * x[j]).abs();
        let size: f64 = block.shared.iter().zip(&p).map(|(&j, &p)| own(j, p)).sum();
        let c = lowered(c, c.abs() + size);
        let there = c
            + (block.shared.iter().zip(&p))
                .map(|(&j, p)| p * x[j])
                .sum::<f64>();
        let tol = TOL * value.abs().max(1.0);
        let mut moved = false;
        if c.is_finite() && there > estimate + tol {
            self.cuts.push(Cut {
                slopes: block.shared.iter().copied().zip(p).collect(),
                estimate: (!violations).then_some((k, -1.0)),
                rhs: -c,
            });
            moved = true;
        }
        if there < value - tol && value > estimate + tol && self.binary(&self.split.blocks[k]) {
            let (mut slopes, count) = self.distance(&self.split.blocks[k], x);
            let cut = if violations {
                // At least one of them differs.
                slopes.iter_mut().for_each(|s| s.1 = -s.1);
                let (estimate, rhs) = (None, count - 1.0);
                Cut {
                    slopes,
                    estimate,
                    rhs,
                }
            } else {
                let drop = value - self.floor[k];
                slopes.iter_mut().for_each(|s| s.1 *= -drop);
                Cut {
                    slopes,
                    estimate: Some((k, -1.0)),
                    rhs: drop * count - lowered(value, value.abs() + drop * count),
                }
            };
            self.cuts.push(cut);
            moved = true;
        }
        Ok(moved)
    }
}

/// Solve `model` with the columns `first` in the master.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    first: BTreeSet<usize>,
) -> Result<Solution, BuildRefusal> {
    let mut run = Run::new(opts);
    let mut check = PointCheck::new(model)
        .map_err(|detail| BuildRefusal {
            kind: RefusalKind::Function,
            detail,
        })?
        .switched(opts.switched);
    let sign = sign(model);
    let split = split(model, &first, &BTreeSet::new()).ok_or_else(arrays)?;
    let mut b = Benders {
        model,
        split,
        first,
        cuts: Vec::new(),
        floor: Vec::new(),
    };
    let mut best = (opts.start.as_ref())
        .and_then(|s| check.check(s).ok())
        .map(|p| (sign * p.objective, p.x));
    for block in &b.split.blocks {
        let s = run.solve(&part(model, block, &As::Sloped(&[]), false).finish())?;
        if s.status == SolveStatus::Infeasible {
            return Ok(run.finish(model, SolveStatus::Infeasible, f64::INFINITY, None));
        }
        let floor = s.bound.unwrap_or(f64::NEG_INFINITY);
        b.floor.push(lowered(floor, floor.abs()));
    }
    let mut bound = f64::NEG_INFINITY;
    let status = loop {
        if let Some(why) = run.over() {
            break why;
        }
        let (w, estimates) = b.master();
        let at = w.at.clone();
        let s = run.solve(&w.finish())?;
        if s.status == SolveStatus::Infeasible {
            // Every point left out was no better than the best.
            bound = best.as_ref().map_or(f64::INFINITY, |b| b.0);
            break SolveStatus::Infeasible;
        }
        bound = s.bound.map_or(bound, |b| lowered(b, b.abs()).max(bound));
        let closed = |best: &Option<(f64, Vec<f64>)>| {
            (best.as_ref()).is_some_and(|b| b.0 <= bound || near(b.0, bound, opts))
        };
        if closed(&best) {
            break SolveStatus::Optimal;
        }
        let Some(z) = s.x else {
            break run.over().unwrap_or(SolveStatus::Unresolved);
        };
        let mut x = vec![0.0; model.n_vars];
        at.iter().for_each(|(&j, &here)| x[j] = z[here]);
        let (mut whole, mut moved) = (true, false);
        for k in 0..b.split.blocks.len() {
            let estimate = z[estimates[k]];
            let w = part(model, &b.split.blocks[k], &As::At(&x), false);
            let at = w.at.clone();
            let s = run.solve(&w.finish())?;
            if let Some(y) = s.x {
                b.split.blocks[k].own.iter().for_each(|j| x[*j] = y[at[j]]);
                let value = s.bound.unwrap_or(f64::NEG_INFINITY);
                moved |= b.cut((k, value, estimate), &x, &y, false, &mut run)?;
            } else {
                whole = false;
                if s.status != SolveStatus::Infeasible {
                    continue;
                }
                let s = run.solve(&part(model, &b.split.blocks[k], &As::At(&x), true).finish())?;
                if let Some(y) = s.x {
                    // Proven infeasible: at least a little violation.
                    let value = s.bound.unwrap_or(0.0).max(1.0);
                    moved |= b.cut((k, value, 0.0), &x, &y, true, &mut run)?;
                }
            }
        }
        if whole {
            if let Ok(p) = check.check(&x) {
                let value = sign * p.objective;
                if best.as_ref().is_none_or(|b| value < b.0) {
                    best = Some((value, p.x));
                }
            }
        }
        if closed(&best) {
            break SolveStatus::Optimal;
        }
        if !moved {
            break run.over().unwrap_or(SolveStatus::Unresolved);
        }
    };
    let status = match (status, &best) {
        // Closed by a bound, not by the gap: `finish` says if it is one.
        (SolveStatus::Optimal, _) | (SolveStatus::Infeasible, Some(_)) => SolveStatus::Unresolved,
        (other, _) => other,
    };
    Ok(run.finish(model, status, bound, best))
}
