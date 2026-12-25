//! Outer approximation over several MILPs for a convex MINLP (#2610).
//!
//! [`crate::bnb::convex_solve`] refines one MILP inside its tree. Here each round solves a
//! MILP over the cuts so far to the end, the *master*, and cuts its point off (Duran and
//! Grossmann 1986, Fletcher and Leyffer 1994). The rows, the cuts and the check of points
//! are those of `convex_solve`: every cut holds on the whole box, so the bound of every
//! master is one of the model, a master without a point proves that the model has none,
//! and no claim rests on the NLP solver.
//!
//! The variants differ in where the terms are linearised ([`OaCuts`]) and in a second MILP
//! that picks the integers for the NLP ([`OaStep`], and [`OaOptions::pump`]). A choice of
//! integers is never excluded: the tangents at the master's own point cut it off if it
//! breaks a term. If a round finds neither a new cut nor a better point, nothing would
//! change in the next, and the solve ends with the bound it has.
//!
//! After `discopt/solvers/oa.py`.

use crate::bnb::convex_model::{LinearRow, Tangent};
use crate::bnb::convex_solve::{
    milp_options, working_form, Master, ProvenConvex, State, INF, VIOLATION,
};
use crate::bnb::milp_driver::{solve_milp_hooked, MilpResult, MilpStatus};
use crate::bnb::spatial_build::BuildRefusal;
use crate::bnb::spatial_solve::{LocalSolver, Solution, SolveOptions, SolveStatus};
use std::collections::BTreeMap;
use std::time::Instant;

/// Where the terms that the master's point breaks are linearised.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OaCuts {
    /// At that point, and all terms at the solution of the NLP with its integers fixed:
    /// outer approximation.
    FixedNlp,
    /// At that point only, with no NLP in the rounds: the extended cutting plane method
    /// (Westerlund and Pettersson 1995).
    MasterPoint,
    /// Where the line from an inner point to that point leaves the set the term allows,
    /// and at the solution of the NLP: extended supporting hyperplanes (Kronqvist,
    /// Lundell and Westerlund 2016).
    Boundary,
}

/// What a second MILP minimises over the points whose estimated objective is at least
/// [`OaOptions::level`] of the way from the best point to the bound (Kronqvist, Bernal and
/// Grossmann 2020). Distances are those of the integer variables from the best point: the
/// NLP takes nothing else from the MILP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OaStep {
    /// The sum of the distances.
    L1,
    /// The sum of their squares.
    L2,
    /// The largest distance.
    Infinity,
    /// The slope of the Lagrangian at the best point.
    Lagrangian,
    /// That slope and half the sum of the squared distances.
    Proximal,
}

/// How [`ProvenConvex::outer_approximation`] works.
#[derive(Clone, Debug)]
pub struct OaOptions {
    /// Where terms are linearised.
    pub cuts: OaCuts,
    /// Take the integers for the NLP from a second MILP near the best point.
    pub step: Option<OaStep>,
    /// How far that MILP goes from the best value to the bound, between 0 and 1.
    pub level: f64,
    /// While there is no point, take the integers nearest to the solution of the
    /// relaxation: a feasibility pump.
    pub pump: bool,
    /// How many of the points a master found on its way are used, its last one among them.
    pub points: usize,
    /// Relative gap at which a master ends, until a round brings nothing new. The last ones
    /// are solved to the gap asked of the solve.
    pub master_gap: f64,
    /// Most rounds. When they are used up the solve ends as at a node limit.
    pub max_rounds: usize,
}

impl Default for OaOptions {
    fn default() -> Self {
        OaOptions {
            cuts: OaCuts::FixedNlp,
            step: None,
            level: 0.5,
            pump: false,
            points: 1,
            master_gap: 0.0,
            max_rounds: 1000,
        }
    }
}

/// The second MILP serves only to find a point: its gap and its nodes.
const STEP_GAP: f64 = 0.05;
const STEP_NODES: usize = 500;
/// Lines that describe a square; they are exact up to this distance.
const SQUARE_LINES: usize = 4;
/// Halvings of the line to the master's point.
const HALVINGS: usize = 50;

impl<'a> ProvenConvex<'a> {
    /// Solve by outer approximation over several trees; it ends by `deadline`, whatever
    /// `opts.time_limit` says. `max_nodes` is for all trees together.
    pub fn outer_approximation(
        self,
        how: &OaOptions,
        opts: &SolveOptions,
        local: Option<&'a mut (dyn LocalSolver + Send + 'a)>,
        deadline: Option<Instant>,
    ) -> Result<Solution, BuildRefusal> {
        self.with_master(opts, local, deadline, |master| {
            Rounds {
                master,
                how,
                opts,
                nodes: 0,
                slope: None,
            }
            .run()
        })
    }
}

/// The objective of a second MILP, with the columns and rows it adds to the master's.
struct Aim {
    cost: Vec<(usize, f64)>,
    columns: usize,
    rows: Vec<LinearRow>,
}

struct Rounds<'m, 'c, 'a> {
    master: &'m Master<'c, 'a>,
    how: &'m OaOptions,
    opts: &'m SolveOptions,
    nodes: usize,
    /// The slope of the Lagrangian at a point.
    slope: Option<(Vec<f64>, Vec<f64>)>,
}

impl Rounds<'_, '_, '_> {
    fn run(mut self) -> Solution {
        let master = self.master;
        master.root(self.opts);
        let n_struct = master.convex.lo.len();
        let mut bound = f64::NEG_INFINITY;
        let mut gap = self.how.master_gap;
        let mut round = 0;
        let status = loop {
            if let Some(why) = self.over(bound) {
                break why;
            }
            if round == self.how.max_rounds {
                break SolveStatus::NodeLimit;
            }
            round += 1;
            let found = self.solve(gap, None);
            let before = master.lock().points.value();
            if found.status == MilpStatus::Infeasible {
                // The best point is one of the master's: with one, this is rounding.
                break match before {
                    None => SolveStatus::Infeasible,
                    Some(_) => SolveStatus::Unresolved,
                };
            }
            bound = bound.max(found.bound);
            if self.closed(bound) {
                break SolveStatus::Optimal;
            }
            if found.x.len() < n_struct || !found.obj.is_finite() {
                break self.over(bound).unwrap_or(SolveStatus::Unresolved);
            }
            // The integers nearest the best point go to the NLP first; the master's own
            // point is always cut, which is what moves the bound.
            let (mut new, mut solved) = (false, false);
            if let Some(x) = self.steered(bound) {
                (new, solved) = self.refine(&x, true);
            }
            let earlier = found.incumbent_pool.iter().rev().map(|p| &p.0);
            let points = std::iter::once(&found.x).chain(earlier.filter(|x| **x != found.x));
            for x in points.take(self.how.points) {
                new |= self.refine(x, !solved).0;
            }
            if self.closed(bound) {
                break SolveStatus::Optimal;
            }
            if new || master.lock().points.value() != before {
                continue;
            }
            if gap > 0.0 {
                gap = 0.0;
                continue;
            }
            break self.over(bound).unwrap_or(SolveStatus::Unresolved);
        };
        let known = status != SolveStatus::Infeasible && bound.is_finite();
        let mut st = master.lock();
        master.answer(&mut st, status, known.then_some(bound), None, self.nodes)
    }

    /// Report, and say whether to stop and why.
    fn over(&self, bound: f64) -> Option<SolveStatus> {
        let best = self.master.lock().points.value();
        let own = |v: f64| self.master.convex.sign * v;
        let mut monitor = (self.master.monitor.lock()).expect("the log callback panicked");
        if monitor.step(self.nodes, 0, own(bound), best.map(own)) || crate::clock::raised() {
            return Some(SolveStatus::Interrupted);
        }
        if self.master.left().is_zero() {
            return Some(SolveStatus::TimeLimit);
        }
        (self.nodes >= self.opts.max_nodes).then_some(SolveStatus::NodeLimit)
    }

    fn closed(&self, bound: f64) -> bool {
        let best = self.master.lock().points.value();
        best.is_some_and(|v| bound.is_finite() && self.master.closed(v, bound))
    }

    /// The MILP over every cut found so far, to a relative gap, or with the objective and
    /// rows of `aim`.
    fn solve(&mut self, gap: f64, aim: Option<&Aim>) -> MilpResult {
        let c = self.master.convex;
        let (mut rows, seed) = {
            let mut st = self.master.lock();
            let seed = self.master.lifted_best(&mut st);
            (self.master.rows(&st.cuts, &st.hull_rows), seed)
        };
        let n_struct = c.lo.len() + aim.map_or(0, |a| a.columns);
        rows.extend(aim.iter().flat_map(|a| a.rows.iter().cloned()));
        let (matrix, b, n) = working_form(&rows, n_struct);
        let (l, u) = self.master.box_of(n);
        let mut cost = vec![0.0; n];
        for &(j, a) in aim.map_or(&c.cost, |a| &a.cost) {
            cost[j] += a;
        }
        let time = (self.master.left() != std::time::Duration::MAX)
            .then(|| self.master.left().as_secs_f64());
        let seed = seed.filter(|_| aim.is_none());
        let mut options = milp_options(n_struct, self.opts, time, seed, Vec::new());
        options.relaxable_rows = None; // for a tree that calls back only
        options.integer_cols = c.integer.clone();
        options.max_nodes = self.opts.max_nodes.saturating_sub(self.nodes);
        if aim.is_some() {
            options.gap_tol = STEP_GAP;
            options.max_nodes = options.max_nodes.min(STEP_NODES);
            (options.root_cuts, options.cut_rounds) = (16, 1);
            options.caller_rechecks_points = true;
        } else {
            options.gap_tol = options.gap_tol.max(gap);
            options.incumbent_pool = if self.how.points > 1 {
                self.how.points
            } else {
                0
            };
        }
        let offset = if aim.is_some() { 0.0 } else { c.offset };
        let m = rows.len();
        let found = solve_milp_hooked(matrix, m, n, &cost, &l, &u, &b, offset, &options, None);
        self.nodes += found.nodes;
        found
    }

    /// Judge a point of a MILP and cut it, and if `nlp`, solve the NLP with its integers,
    /// once for each choice of them. Whether that brought a new cut, and whether an NLP was
    /// solved.
    fn refine(&self, x: &[f64], nlp: bool) -> (bool, bool) {
        let c = self.master.convex;
        let st = &mut *self.master.lock();
        if self.master.offer(st, &x[..c.n_vars]).is_none() {
            st.rejected += 1;
        }
        let need = |v: f64| VIOLATION * v.abs().max(1.0);
        let (cuts, _) = self.master.separate_at(st, x, need);
        let mut new = false;
        for (k, cut) in cuts {
            let better = (self.how.cuts == OaCuts::Boundary)
                .then(|| self.support(st, k, x))
                .flatten();
            new |= st.keep(k, better.as_ref().unwrap_or(&cut));
        }
        if !nlp || self.how.cuts == OaCuts::MasterPoint {
            return (new, false);
        }
        let at = c.integer.iter().map(|&j| x[j].round() as i64).collect();
        if !st.solved.insert(at) {
            return (new, false);
        }
        if let Some(y) = self.master.fixed_nlp(st, x) {
            let before = st.points.value();
            self.master.offer(st, &y);
            if st.points.value() != before {
                st.search.iter_mut().for_each(|s| s.improvements += 1);
            }
            new |= !self.master.tangents(st, &y).is_empty();
        }
        (new, true)
    }

    /// The tangent of term `k` where the line from an inner point to `x`, with the term's
    /// column, leaves the points on or above the term. `None` if that is not there or
    /// does not cut `x`; and for a term of one integer, whose lines are exact at `x`.
    fn support(&self, st: &mut State, k: usize, x: &[f64]) -> Option<Tangent> {
        let c = self.master.convex;
        if c.is_whole(k) {
            return None;
        }
        let n = c.n_vars;
        let inner = st.interior.clone();
        let low = c.value(k, &inner, &mut st.work)?;
        let top = low + low.abs().max(1.0);
        let t = x[n + k];
        let at = |s: f64| -> Vec<f64> {
            let step = |(&a, &b): (&f64, &f64)| a + s * (b - a);
            inner.iter().zip(&x[..n]).map(step).collect()
        };
        let (mut inside, mut outside) = (0.0, 1.0);
        for _ in 0..HALVINGS {
            let s = 0.5 * (inside + outside);
            match c.value(k, &at(s), &mut st.work) {
                Some(v) if v <= top + s * (t - top) => inside = s,
                _ => outside = s,
            }
        }
        let cut = c.cuts(k, &at(inside), &mut st.work).pop()?;
        let there = cut.constant + cut.slopes.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
        (there - t > VIOLATION * there.abs().max(1.0)).then_some(cut)
    }

    /// The point of the second MILP, if one is asked for.
    fn steered(&mut self, bound: f64) -> Option<Vec<f64>> {
        let c = self.master.convex;
        if c.integer.is_empty() {
            return None;
        }
        let best = {
            let st = self.master.lock();
            let x = st.points.best.as_ref().map(|b| b.x.clone());
            x.zip(st.points.value())
        };
        let aim = match (best, self.how.step) {
            (Some((x, value)), Some(step)) if bound.is_finite() => {
                let slope = match step {
                    OaStep::Lagrangian | OaStep::Proximal => Some(self.slope_at(&x)?),
                    _ => None,
                };
                let level = value + self.how.level * (bound - value);
                self.aim(step, &x, slope.as_deref(), Some(level))
            }
            (None, _) if self.how.pump => {
                let relaxed = self.master.lock().interior.clone();
                self.aim(OaStep::L1, &relaxed, None, None)
            }
            _ => return None,
        };
        let found = self.solve(0.0, Some(&aim));
        let n_struct = c.lo.len();
        (found.obj.is_finite() && found.x.len() >= n_struct).then(|| found.x[..n_struct].to_vec())
    }

    /// The slope of the Lagrangian by each variable at the best point `x`: the reduced
    /// costs of the NLP with its integers fixed.
    fn slope_at(&mut self, x: &[f64]) -> Option<Vec<f64>> {
        if self.slope.as_ref().is_none_or(|(at, _)| at != x) {
            let st = &mut *self.master.lock();
            if let Some(search) = &mut st.search {
                search.solver.reduced_costs(); // those of an earlier call
            }
            self.master.fixed_nlp(st, x);
            let slope = (st.search.as_mut()).and_then(|s| s.solver.reduced_costs());
            let slope = slope.filter(|s| s.iter().all(|v| v.abs() < INF));
            self.slope = Some((x.to_vec(), slope.unwrap_or_default()));
        }
        let (_, slope) = self.slope.as_ref()?;
        (!slope.is_empty()).then(|| slope.clone())
    }

    /// The second MILP's objective: the distance from `target`, the `slope`, or both, over
    /// the points estimated at `level` or better.
    fn aim(&self, step: OaStep, target: &[f64], slope: Option<&[f64]>, level: Option<f64>) -> Aim {
        let c = self.master.convex;
        let first = c.lo.len();
        let mut aim = Aim {
            cost: Vec::new(),
            columns: 0,
            rows: Vec::new(),
        };
        if let Some(level) = level {
            let mut terms = BTreeMap::new();
            for &(j, a) in &c.cost {
                *terms.entry(j).or_insert(0.0) += a;
            }
            aim.rows.push(LinearRow {
                terms: terms.into_iter().collect(),
                rhs: level - c.offset,
                eq: false,
            });
        }
        if let Some(slope) = slope {
            aim.cost.extend(c.integer.iter().map(|&j| (j, slope[j])));
        }
        let (weight, lines) = match step {
            OaStep::Lagrangian => return aim,
            OaStep::L1 | OaStep::Infinity => (1.0, 1),
            OaStep::L2 => (1.0, SQUARE_LINES),
            OaStep::Proximal => (0.5, SQUARE_LINES),
        };
        for &j in &c.integer {
            let t = target[j];
            if step != OaStep::Infinity && c.lo[j] >= 0.0 && c.hi[j] <= 1.0 {
                // `|x - t|` and its square are linear over 0 and 1, up to a constant.
                aim.cost.push((j, weight * (1.0 - 2.0 * t)));
                continue;
            }
            if step != OaStep::Infinity || aim.columns == 0 {
                aim.cost.push((first + aim.columns, weight));
                aim.columns += 1;
            }
            let distance = first + aim.columns - 1;
            for m in 0..lines {
                // The line through the squares of `m` and `m + 1`; the first is `|x - t|`.
                let (slope, less) = ((2 * m + 1) as f64, (m * (m + 1)) as f64);
                for side in [slope, -slope] {
                    aim.rows.push(LinearRow {
                        terms: vec![(j, side), (distance, -1.0)],
                        rhs: less + side * t,
                        eq: false,
                    });
                }
            }
        }
        aim
    }
}
