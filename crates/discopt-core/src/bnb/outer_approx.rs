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
//! that picks the integers for the NLP ([`OaStep`], and [`OaOptions::pump`]). The tangents
//! at the master's own point cut it off if it breaks a term. If a round finds neither a new
//! cut nor a better point, nothing would change in the next, and the solve ends with the
//! bound it has.
//!
//! Two options give the master rows that points of the model may break: it leaves out
//! choices of integers that are settled ([`OaOptions::exclude`]) or asks for a better point
//! ([`OaOptions::reduction`]). Its bound is then one for the points that keep them. The
//! bound of the model is the least of it, the bounds of the choices left out and the value
//! asked for, and only that one is ever compared or reported.
//!
//! After `discopt/solvers/oa.py`.

use crate::bnb::convex_model::{LinearRow, Tangent};
use crate::bnb::convex_solve::{
    milp_options, prove_convex, working_form, Master, ProvenConvex, State, INF, VIOLATION,
};
use crate::bnb::milp_driver::{solve_milp_hooked, MilpResult, MilpStatus};
use crate::bnb::spatial_build::{BuildRefusal, RefusalKind};
use crate::bnb::spatial_solve::{box_centre, LocalSolver, Solution, SolveOptions, SolveStatus};
use crate::clock::Instant;
use crate::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr, ObjectiveSense,
    VarInfo, VarType,
};
use std::collections::{BTreeMap, HashSet};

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
    /// That slope and the curvature of the Lagrangian there: its second-order model, over
    /// all variables. This MILP has a convex quadratic objective. Where the curvature does
    /// not show to be convex, the round has no such step.
    Newton,
    /// The curvature without the slope.
    Curvature,
}

/// Where the first NLP with fixed integers is solved, besides those at the caller's start
/// and at the solution of the relaxation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OaStart {
    /// Nowhere.
    Relaxation,
    /// At the caller's start with its integers rounded; the middle of the box where that
    /// says nothing.
    Rounded,
    /// At the largest value of every integer that has one of less than a million, and
    /// elsewhere as in [`Self::Rounded`].
    Largest,
}

impl OaStart {
    /// The point in this box; [`Self::Relaxation`] has that of [`Self::Rounded`].
    pub fn point(
        self,
        lo: &[f64],
        hi: &[f64],
        integer: &[usize],
        given: Option<&[f64]>,
    ) -> Vec<f64> {
        let mut x = box_centre(lo, hi);
        for (x, &given) in x.iter_mut().zip(given.iter().copied().flatten()) {
            if given.is_finite() {
                *x = given;
            }
        }
        for &j in integer {
            if self == OaStart::Largest && hi[j] < PRACTICAL {
                x[j] = hi[j];
            }
            x[j] = x[j].round();
        }
        for (j, x) in x.iter_mut().enumerate() {
            *x = x.max(lo[j]).min(hi[j]);
        }
        x
    }
}

/// What a round of [`ProvenConvex::outer_approximation`] shows its caller, in the model's
/// own objective.
#[derive(Debug)]
pub struct OaRound<'a> {
    /// Rounds so far, this one among them.
    pub round: usize,
    /// The bound of the model.
    pub bound: Option<f64>,
    /// The bound of this round's master, over the points that keep its rows: with
    /// [`OaOptions::exclude`] or [`OaOptions::reduction`] it is none of the model, and
    /// infinite where the master has no point.
    pub master_bound: f64,
    /// The best point and its value.
    pub best: Option<(&'a [f64], f64)>,
    /// The points of the master, its last one first. None if it has none.
    pub points: Vec<&'a [f64]>,
}

/// What the caller adds to a round.
#[derive(Clone, Debug, Default)]
pub struct OaReply {
    /// End the solve, as an interrupt does.
    pub stop: bool,
    /// Points, one value per variable: each is judged, and the NLP is solved with its
    /// integers. NaN where nothing is known.
    pub points: Vec<Vec<f64>>,
    /// Rows `terms <= side` that every point of the model keeps. Nothing checks that.
    pub rows: Vec<(Vec<(usize, f64)>, f64)>,
    /// A bound of the model in its own objective. Nothing checks it.
    pub bound: Option<f64>,
}

/// Called once a round, after its master.
pub type OaHook<'h> = dyn FnMut(&OaRound<'_>) -> OaReply + 'h;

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
    /// relaxation: a feasibility pump. By the distance `step` names, else the sum.
    pub pump: bool,
    /// How many of the points a master found on its way are used, its last one among them.
    pub points: usize,
    /// Relative gap at which a master ends, until a round brings nothing new. The last ones
    /// are solved to the gap asked of the solve.
    pub master_gap: f64,
    /// Most rounds. When they are used up the solve ends as at a node limit.
    pub max_rounds: usize,
    /// Where the first NLP is solved.
    pub start: OaStart,
    /// Leave a choice of the integers out of the master once it is settled: no point has it,
    /// or by the bound of its LP none is better than the best one. The integers need bounds
    /// less than 32,768 apart, else the solve is refused.
    pub exclude: bool,
    /// Ask the master for a point that is better than the best one by this share of the way
    /// to the bound, from 0 (off) to below 1. A master without one proves a bound.
    pub reduction: f64,
    /// End a master after this many points, 0 for never. After a round that brings nothing
    /// new the next one is solved to the end.
    pub first_points: usize,
    /// Cut the solution of the relaxation too in every round.
    pub relax: bool,
    /// Most cuts at a point of the master, 0 for no limit, and the share of them that is
    /// used, above 0 and at most 1. Those it breaks the most are.
    pub max_cuts: usize,
    /// See [`Self::max_cuts`].
    pub cut_share: f64,
    /// End as at a node limit after this many rounds without a better point, 0 for never.
    pub stall_rounds: usize,
    /// End as at a node limit when a master repeats a choice of the integers.
    pub stop_on_repeat: bool,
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
            start: OaStart::Relaxation,
            exclude: false,
            reduction: 0.0,
            first_points: 0,
            relax: false,
            max_cuts: 0,
            cut_share: 1.0,
            stall_rounds: 0,
            stop_on_repeat: false,
        }
    }
}

impl OaOptions {
    /// The way SHOT works (Lundell, Kronqvist and Westerlund 2022): supporting hyperplanes
    /// and masters that end at their first point. It asks for better points as well, by a
    /// tenth of the way to the bound.
    pub fn shot() -> Self {
        OaOptions {
            cuts: OaCuts::Boundary,
            first_points: 1,
            reduction: 0.1,
            ..OaOptions::default()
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
/// Largest value [`OaStart::Largest`] takes.
const PRACTICAL: f64 = 1e6;
/// Widest range of an integer that is written in binaries: the tolerance of each, 1e-6,
/// counts as often as its value, and together they must stay far below 1.
const MAX_WIDTH: f64 = 32767.0;
/// Most columns of a curvature that is factorised, a pivot that counts as 0 beside the
/// largest, and the share of the time for the MILP over it.
const MAX_CURVED: usize = 500;
const FLAT: f64 = 1e-7;
const CURVED_SHARE: f64 = 0.1;

impl<'a> ProvenConvex<'a> {
    /// Solve by outer approximation over several trees; it ends by `deadline`, whatever
    /// `opts.time_limit` says. `max_nodes` is for all trees together.
    pub fn outer_approximation(
        self,
        how: &OaOptions,
        opts: &SolveOptions,
        local: Option<&'a mut (dyn LocalSolver + Send + 'a)>,
        deadline: Option<Instant>,
        hook: Option<&mut OaHook<'_>>,
    ) -> Result<Solution, BuildRefusal> {
        let c = self.parts();
        let wanted: &[usize] = if how.exclude { &c.integer } else { &[] };
        let left_out = LeftOut::new(&c.lo, &c.hi, wanted)?;
        let mut contradicted = false;
        let found = self.with_master(opts, local, deadline, false, |master| {
            Rounds {
                master,
                how,
                opts,
                hook,
                nodes: 0,
                derived: None,
                left_out,
                rest: f64::INFINITY,
                given: Vec::new(),
                trusts: false,
            }
            .run(&mut contradicted)
        })?;
        if contradicted {
            return Err(BuildRefusal {
                kind: RefusalKind::Option,
                detail: "a bound or row of the round's hook is wrong: a point is better".into(),
            });
        }
        Ok(found)
    }
}

/// An integer in binaries: `x = low + sum 2^k b_k`.
struct Digits {
    column: usize,
    low: f64,
    /// The first of its binaries and their number. One that takes two values is its own.
    first: usize,
    count: usize,
}

/// The choices of the integers that a master leaves out.
pub struct LeftOut {
    digits: Vec<Digits>,
    /// How many binaries follow the columns of the model.
    pub columns: usize,
    /// They tie the binaries to their integers.
    ties: Vec<LinearRow>,
    /// One for each choice left out.
    rows: Vec<LinearRow>,
    known: HashSet<Vec<i64>>,
}

impl LeftOut {
    /// Nothing is left out yet. The columns `integer` of a model with this box are the
    /// choice; refused if one has no bounds close enough.
    pub fn new(lo: &[f64], hi: &[f64], integer: &[usize]) -> Result<Self, BuildRefusal> {
        let mut out = LeftOut {
            digits: Vec::new(),
            columns: 0,
            ties: Vec::new(),
            rows: Vec::new(),
            known: HashSet::new(),
        };
        for &column in integer {
            let low = (lo[column] - 1e-6).ceil();
            let width = (hi[column] + 1e-6).floor() - low;
            if width.is_nan() || width > MAX_WIDTH {
                return Err(BuildRefusal {
                    kind: RefusalKind::BadBox,
                    detail: format!(
                        "the integer variable {column} has no bounds close enough to leave \
                         out choices of the integers"
                    ),
                });
            }
            if width < 1.0 {
                continue;
            }
            let first = lo.len() + out.columns;
            let mut digits = Digits {
                column,
                low,
                first: column,
                count: 1,
            };
            if width > 1.0 {
                digits.first = first;
                digits.count = (width as u32).ilog2() as usize + 1;
                out.columns += digits.count;
                let power = |k: usize| (first + k, -f64::from(1u32 << k));
                out.ties.push(LinearRow {
                    terms: std::iter::once((column, 1.0))
                        .chain((0..digits.count).map(power))
                        .collect(),
                    rhs: low,
                    eq: true,
                });
            }
            out.digits.push(digits);
        }
        Ok(out)
    }

    /// The rows `(terms, side, equation)` a master needs, `terms <= side` or `= side`.
    pub fn rows(&self) -> impl Iterator<Item = (&[(usize, f64)], f64, bool)> {
        let all = self.ties.iter().chain(&self.rows);
        all.map(|r| (&r.terms[..], r.rhs, r.eq))
    }

    /// The value of every binary at `x`.
    fn read<'x>(&'x self, x: &'x [f64]) -> impl Iterator<Item = (usize, f64, bool)> + 'x {
        self.digits.iter().flat_map(move |d| {
            let v = (x[d.column].round() - d.low).max(0.0) as u32;
            let shift = if d.first == d.column { d.low } else { 0.0 };
            (0..d.count).map(move |k| (d.first + k, shift, v >> k & 1 == 1))
        })
    }

    /// Append the binaries' values to `x`, which has the columns of the model.
    fn extend(&self, x: &mut Vec<f64>) {
        let more: Vec<f64> = (self.read(x))
            .filter(|b| b.0 >= x.len())
            .map(|b| if b.2 { 1.0 } else { 0.0 })
            .collect();
        x.extend(more);
    }

    /// Leave out the integers of `x`: one binary at least is another.
    pub fn push(&mut self, x: &[f64]) {
        let (mut terms, mut rhs) = (Vec::new(), -1.0);
        for (column, shift, on) in self.read(x) {
            let sign = if on { 1.0 } else { -1.0 };
            terms.push((column, sign));
            rhs += sign * shift + if on { 1.0 } else { 0.0 };
        }
        let eq = false;
        self.rows.push(LinearRow { terms, rhs, eq });
    }
}

/// The objective of a second MILP, with the columns and rows it adds to the master's.
struct Aim {
    cost: Vec<(usize, f64)>,
    columns: usize,
    rows: Vec<LinearRow>,
}

/// Which problem over the rows of the master is solved.
enum Want<'w> {
    /// The master, to a relative gap, until some points are found, with a value it has to
    /// reach.
    Master(f64, usize, Option<f64>),
    /// Its relaxation.
    Relaxed,
    /// The LP with the integers of a point.
    Fixed(&'w [f64]),
    /// With the objective and rows of an aim.
    Aim(&'w Aim),
}

/// The slope and the curvature of the Lagrangian at a point; the solver may not have them.
struct Derived {
    at: Vec<f64>,
    slope: Option<Vec<f64>>,
    curvature: Option<Vec<(usize, usize, f64)>>,
}

struct Rounds<'m, 'c, 'a, 'h, 'k> {
    master: &'m Master<'c, 'a>,
    how: &'m OaOptions,
    opts: &'m SolveOptions,
    hook: Option<&'h mut OaHook<'k>>,
    nodes: usize,
    derived: Option<Derived>,
    left_out: LeftOut,
    /// The least bound of a choice left out.
    rest: f64,
    /// The rows of the hook.
    given: Vec<LinearRow>,
    /// Whether the hook gave rows or a bound.
    trusts: bool,
}

impl Rounds<'_, '_, '_, '_, '_> {
    fn run(mut self, contradicted: &mut bool) -> Solution {
        let master = self.master;
        master.root(self.opts);
        self.begin();
        let n_struct = master.convex.lo.len();
        let mut bound = f64::NEG_INFINITY;
        let mut gap = self.how.master_gap;
        let (mut reduce, mut whole) = (self.how.reduction > 0.0, false);
        let (mut round, mut idle) = (0, 0);
        let mut seen = HashSet::new();
        let status = loop {
            if let Some(why) = self.over(bound) {
                break why;
            }
            if round == self.how.max_rounds {
                break SolveStatus::NodeLimit;
            }
            round += 1;
            let before = master.lock().points.value();
            let mut new = self.how.relax && self.cut_relaxed();
            let asked = before.filter(|_| reduce).map(|v| self.asked(v, bound));
            let limit = if whole { 0 } else { self.how.first_points };
            let found = self.solve(&Want::Master(gap, limit, asked));
            let none = found.status == MilpStatus::Infeasible;
            let has_point = !none && found.x.len() >= n_struct && found.obj.is_finite();
            let own = if none { f64::INFINITY } else { found.bound };
            // What holds without the rows that the model's points may break.
            let earlier = bound;
            let proven = own.min(self.rest).min(asked.unwrap_or(f64::INFINITY));
            if proven.is_finite() {
                bound = bound.max(proven);
            }
            let earlier_points = found.incumbent_pool.iter().rev().map(|p| &p.0);
            let mut points: Vec<&Vec<f64>> = Vec::new();
            if has_point {
                points.push(&found.x);
                points.extend(earlier_points.filter(|x| **x != found.x));
                points.truncate(self.how.points);
            }
            let (more, stop) = self.tell(round, own, &points, &mut bound);
            new |= more;
            if self.closed(bound) {
                break SolveStatus::Optimal;
            }
            if stop {
                break SolveStatus::Interrupted;
            }
            if none && asked.is_some() {
                // Nothing as good as that. Ask for less, or if that shows nothing, for any.
                reduce = bound > earlier;
                continue;
            }
            if none {
                // The best point is one of the master's or one of a choice left out: with
                // one, this is rounding.
                break match before {
                    None if self.rest == f64::INFINITY => SolveStatus::Infeasible,
                    _ => SolveStatus::Unresolved,
                };
            }
            if !has_point && asked.is_some() {
                reduce = false;
                continue;
            }
            if !has_point {
                break self.over(bound).unwrap_or(SolveStatus::Unresolved);
            }
            // The integers nearest the best point go to the NLP first; the master's own
            // point is always cut, which is what moves the bound.
            let mut solved = false;
            if let Some(x) = self.steered(bound) {
                let (more, done) = self.refine(&x, true);
                (new, solved) = (new | more, done);
            }
            for x in points {
                new |= self.refine(x, !solved).0;
            }
            // Leaving a choice out may raise it.
            if self.closed(bound) {
                break SolveStatus::Optimal;
            }
            let after = master.lock().points.value();
            idle = if after == before && after.is_some() {
                idle + 1
            } else {
                0
            };
            let repeated = !seen.insert(self.choice(&found.x));
            if (self.how.stall_rounds > 0 && idle >= self.how.stall_rounds)
                || (self.how.stop_on_repeat && repeated)
            {
                break SolveStatus::NodeLimit;
            }
            if new || after != before || (asked.is_some() && bound > earlier) {
                whole = false;
                continue;
            }
            if gap > 0.0 || limit > 0 {
                (gap, whole) = (0.0, true);
                continue;
            }
            if asked.is_some() {
                reduce = false;
                continue;
            }
            break self.over(bound).unwrap_or(SolveStatus::Unresolved);
        };
        let known = status != SolveStatus::Infeasible && bound.is_finite();
        let mut st = master.lock();
        if status != SolveStatus::Infeasible {
            master.polish(&mut st);
        }
        *contradicted = self.trusts
            && (st.points.value()).is_some_and(|v| bound - v > master.tolerance(v) + VIOLATION);
        master.answer(&mut st, status, known.then_some(bound), None, self.nodes)
    }

    /// The value the next master has to reach, with the best one and the bound of the model;
    /// rounded down, as a master without a point makes it the bound.
    fn asked(&self, best: f64, bound: f64) -> f64 {
        let least = 0.5 * self.master.tolerance(best);
        let step = self.how.reduction * (best - bound);
        let step = if step.is_finite() {
            step.max(least)
        } else {
            least
        };
        best - step - 1e-9 * best.abs().max(1.0)
    }

    /// The NLP that [`OaOptions::start`] asks for.
    fn begin(&mut self) {
        let c = self.master.convex;
        let n = c.n_vars;
        if self.how.start == OaStart::Relaxation {
            return;
        }
        let given = self.opts.start.as_deref();
        let x = (self.how.start).point(&c.lo[..n], &c.hi[..n], &c.integer, given);
        self.master.offer(&mut self.master.lock(), &x);
        self.settle(&x);
    }

    /// Ask the hook. Whether it gave anything that changes the next master, and whether it
    /// wants to stop.
    fn tell(
        &mut self,
        round: usize,
        master_bound: f64,
        points: &[&Vec<f64>],
        bound: &mut f64,
    ) -> (bool, bool) {
        let master = self.master;
        let c = master.convex;
        let Some(hook) = self.hook.as_mut() else {
            return (false, false);
        };
        let best = {
            let st = master.lock();
            (st.points.best.as_ref()).map(|b| (b.x.clone(), b.objective))
        };
        let reply = hook(&OaRound {
            round,
            bound: bound.is_finite().then_some(c.sign * *bound),
            master_bound: c.sign * master_bound,
            best: best.as_ref().map(|(x, v)| (&x[..], *v)),
            points: points.iter().map(|x| &x[..c.n_vars]).collect(),
        });
        if let Some(b) = reply.bound.filter(|b| b.is_finite()) {
            *bound = bound.max(c.sign * b);
            self.trusts = true;
        }
        let mut new = !reply.rows.is_empty();
        self.trusts |= new;
        let rows = reply.rows.into_iter();
        self.given.extend(rows.map(|(terms, rhs)| LinearRow {
            terms,
            rhs,
            eq: false,
        }));
        for mut x in reply.points {
            x.resize(c.n_vars, f64::NAN);
            let there = master.lock().interior.clone();
            for (j, x) in x.iter_mut().enumerate() {
                let v = if x.is_finite() { *x } else { there[j] };
                *x = v.max(c.lo[j]).min(c.hi[j]);
            }
            master.offer(&mut master.lock(), &x);
            new |= self.settle(&x).0;
        }
        (new, reply.stop)
    }

    /// The integers of `x`.
    fn choice(&self, x: &[f64]) -> Vec<i64> {
        let round = |&j: &usize| x[j].round() as i64;
        self.master.convex.integer.iter().map(round).collect()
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

    /// The rows of the master and the number of its columns, without slacks.
    fn problem(&self) -> (Vec<LinearRow>, usize) {
        let mut rows = {
            let st = self.master.lock();
            self.master.rows(&st.cuts, &st.hull_rows)
        };
        rows.extend_from_slice(&self.given);
        let out = &self.left_out;
        rows.extend(out.ties.iter().chain(&out.rows).cloned());
        (rows, self.master.convex.lo.len() + out.columns)
    }

    /// The box of the problem's columns, up to `n`.
    fn columns(&self, n: usize) -> (Vec<f64>, Vec<f64>) {
        let (l, mut u) = self.master.box_of(n);
        let first = self.master.convex.lo.len();
        u[first..first + self.left_out.columns].fill(1.0);
        (l, u)
    }

    /// `objective <= value` as a row.
    fn at_most(&self, value: f64) -> LinearRow {
        let c = self.master.convex;
        let mut terms = BTreeMap::new();
        for &(j, a) in &c.cost {
            *terms.entry(j).or_insert(0.0) += a;
        }
        LinearRow {
            terms: terms.into_iter().collect(),
            rhs: value - c.offset,
            eq: false,
        }
    }

    /// Solve what is wanted over every row found so far.
    fn solve(&mut self, want: &Want) -> MilpResult {
        let c = self.master.convex;
        let (mut rows, mut n_struct) = self.problem();
        let mut options = {
            let time = (self.master.left() != std::time::Duration::MAX)
                .then(|| self.master.left().as_secs_f64());
            milp_options(n_struct, self.opts, time, None, Vec::new())
        };
        options.relaxable_rows = None; // for a tree that calls back only
        let bits = c.lo.len()..n_struct;
        options.integer_cols = c.integer.iter().copied().chain(bits).collect();
        options.max_nodes = self.opts.max_nodes.saturating_sub(self.nodes);
        let mut offset = c.offset;
        let mut cost_of = &c.cost;
        match want {
            Want::Master(gap, limit, asked) => {
                options.gap_tol = options.gap_tol.max(*gap);
                options.max_improving_sols = *limit;
                if self.how.points > 1 {
                    options.incumbent_pool = self.how.points;
                }
                match asked {
                    Some(value) => rows.push(self.at_most(*value)),
                    None => {
                        let mut seed = self.master.lifted_best(&mut self.master.lock());
                        seed.iter_mut().for_each(|x| self.left_out.extend(x));
                        // It counts as a point.
                        options.max_improving_sols += usize::from(*limit > 0 && seed.is_some());
                        options.initial_incumbent = seed;
                    }
                }
            }
            Want::Relaxed => options.integer_cols.clear(),
            Want::Fixed(_) => {}
            Want::Aim(aim) => {
                n_struct += aim.columns;
                options.n_struct = n_struct;
                rows.extend(aim.rows.iter().cloned());
                options.gap_tol = STEP_GAP;
                options.max_nodes = options.max_nodes.min(STEP_NODES);
                (options.root_cuts, options.cut_rounds) = (16, 1);
                options.caller_rechecks_points = true;
                offset = 0.0;
                cost_of = &aim.cost;
            }
        }
        let (matrix, b, n) = working_form(&rows, n_struct);
        let (mut l, mut u) = self.columns(n);
        if let Want::Fixed(x) = want {
            for &j in &c.integer {
                let v = x[j].round().max(l[j]).min(u[j]);
                (l[j], u[j]) = (v, v);
            }
        }
        let mut cost = vec![0.0; n];
        for &(j, a) in cost_of {
            cost[j] += a;
        }
        let m = rows.len();
        let found = solve_milp_hooked(matrix, m, n, &cost, &l, &u, &b, offset, &options, None)
            .tallied(&options);
        self.nodes += found.nodes;
        found
    }

    /// Cut the solution of the master's relaxation.
    fn cut_relaxed(&mut self) -> bool {
        let found = self.solve(&Want::Relaxed);
        let has_point = found.obj.is_finite() && found.x.len() >= self.master.convex.lo.len();
        has_point && self.cut(&mut self.master.lock(), &found.x)
    }

    /// Cut a point of a MILP. Whether a cut is new.
    fn cut(&self, st: &mut State, x: &[f64]) -> bool {
        let need = |v: f64| VIOLATION * v.abs().max(1.0);
        let (cuts, _) = self.master.separate_at(st, x, need);
        let mut cuts: Vec<(f64, usize, Tangent)> = (cuts.into_iter())
            .map(|(k, cut)| {
                let there = cut.slopes.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
                (
                    there + cut.constant - x[self.master.convex.n_vars + k],
                    k,
                    cut,
                )
            })
            .collect();
        let mut most = (cuts.len() as f64 * self.how.cut_share).ceil() as usize;
        if self.how.max_cuts > 0 {
            most = most.min(self.how.max_cuts);
        }
        if most < cuts.len() {
            cuts.sort_by(|a, b| b.0.total_cmp(&a.0));
        }
        // One that is known does not count: the others would never have their turn.
        let mut kept = 0;
        for (_, k, cut) in cuts {
            if kept == most {
                break;
            }
            let better = (self.how.cuts == OaCuts::Boundary)
                .then(|| self.support(st, k, x))
                .flatten();
            kept += usize::from(st.keep(k, better.as_ref().unwrap_or(&cut)));
        }
        kept > 0
    }

    /// Judge a point of a MILP and cut it, and if `nlp`, [`Self::settle`] its integers.
    /// Whether that brought a new cut, and whether an NLP was solved.
    fn refine(&mut self, x: &[f64], nlp: bool) -> (bool, bool) {
        let new = {
            let st = &mut *self.master.lock();
            if self
                .master
                .offer(st, &x[..self.master.convex.n_vars])
                .is_none()
            {
                st.rejected += 1;
            }
            self.cut(st, x)
        };
        if !nlp {
            return (new, false);
        }
        let (more, solved) = self.settle(x);
        (new | more, solved)
    }

    /// Solve the NLP with the integers of `x`, once for each choice of them, and leave the
    /// choice out of the master if that settles it. The two of [`Self::refine`].
    fn settle(&mut self, x: &[f64]) -> (bool, bool) {
        let at = self.choice(x);
        let (mut new, mut solved) = (false, false);
        if self.how.cuts != OaCuts::MasterPoint {
            let st = &mut *self.master.lock();
            if st.solved.insert(at.clone()) {
                solved = true;
                if let Some(y) = self.master.fixed_nlp(st, x) {
                    let before = st.points.value();
                    self.master.offer(st, &y);
                    if st.points.value() != before {
                        st.search.iter_mut().for_each(|s| s.improvements += 1);
                    }
                    new |= !self.master.tangents(st, &y).is_empty();
                }
            }
        }
        if self.left_out.digits.is_empty() || self.left_out.known.contains(&at) {
            return (new, solved);
        }
        let found = self.solve(&Want::Fixed(x));
        let floor = match found.status {
            MilpStatus::Infeasible => f64::INFINITY,
            _ if found.bound.is_finite() => found.bound,
            _ => f64::NEG_INFINITY,
        };
        let (best, own) = {
            let st = self.master.lock();
            let b = st.points.best.as_ref();
            (
                st.points.value(),
                b.is_some_and(|b| self.choice(&b.x) == at),
            )
        };
        // The best point has this choice, so that is rounding.
        if floor == f64::INFINITY && own {
            return (new, solved);
        }
        let beaten = |v: f64| v - floor <= 0.5 * self.master.tolerance(v);
        if floor == f64::INFINITY || best.is_some_and(beaten) {
            self.rest = self.rest.min(floor);
            self.left_out.push(x);
            self.left_out.known.insert(at);
            new = true;
        }
        (new, solved)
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
                let level = value + self.how.level * (bound - value);
                let slope = match step {
                    OaStep::L1 | OaStep::L2 | OaStep::Infinity => None,
                    OaStep::Curvature => {
                        let squares = squares(&self.derived_at(&x).curvature.clone()?)?;
                        return self.quadratic(&x, level, None, &squares);
                    }
                    _ => Some(self.derived_at(&x).slope.clone()?),
                };
                if step == OaStep::Newton {
                    let squares = squares(&self.derived_at(&x).curvature.clone()?)?;
                    if !squares.is_empty() {
                        return self.quadratic(&x, level, slope.as_deref(), &squares);
                    }
                }
                self.aim(step, &x, slope.as_deref(), Some(level))
            }
            (None, step) if self.how.pump => {
                let relaxed = self.master.lock().interior.clone();
                let step = match step {
                    Some(OaStep::L2 | OaStep::Infinity) => step?,
                    _ => OaStep::L1,
                };
                self.aim(step, &relaxed, None, None)
            }
            _ => return None,
        };
        let found = self.solve(&Want::Aim(&aim));
        let n_struct = c.lo.len();
        (found.obj.is_finite() && found.x.len() >= n_struct).then(|| found.x[..n_struct].to_vec())
    }

    /// The slope of the Lagrangian by each variable at the best point `x`, which is the
    /// reduced costs of the NLP with its integers fixed, and its curvature.
    fn derived_at(&mut self, x: &[f64]) -> &Derived {
        if self.derived.as_ref().is_none_or(|d| d.at != x) {
            let st = &mut *self.master.lock();
            if let Some(search) = &mut st.search {
                search.solver.reduced_costs(); // those of an earlier call
            }
            self.master.fixed_nlp(st, x);
            let mut derived = Derived {
                at: x.to_vec(),
                slope: None,
                curvature: None,
            };
            if let Some(search) = st.search.as_mut() {
                // The costs are taken out by the call.
                derived.curvature =
                    (search.solver.curvature()).filter(|h| h.iter().all(|e| e.2.abs() < INF));
                derived.slope =
                    (search.solver.reduced_costs()).filter(|s| s.iter().all(|v| v.abs() < INF));
            }
            self.derived = Some(derived);
        }
        self.derived.as_ref().expect("set above")
    }

    /// The master's point of least `slope (x - at) + 1/2 sum (squares (x - at))^2` over
    /// those estimated at `level` or better. Its objective is a sum of squares as written,
    /// so the convex method takes it.
    fn quadratic(
        &mut self,
        at: &[f64],
        level: f64,
        slope: Option<&[f64]>,
        squares: &[Vec<(usize, f64)>],
    ) -> Option<Vec<f64>> {
        if squares.is_empty() {
            return None;
        }
        let (mut rows, n) = self.problem();
        rows.push(self.at_most(level));
        let (l, u) = self.columns(n);
        let c = self.master.convex;
        let whole: HashSet<usize> = (c.integer.iter().copied()).chain(c.lo.len()..n).collect();
        let mut arena = ExprArena::new();
        let nodes: Vec<ExprId> = (0..n)
            .map(|index| {
                arena.add(ExprNode::Variable {
                    name: format!("x{index}"),
                    index,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        let sum = |arena: &mut ExprArena, terms: &[(usize, f64)], constant: f64| {
            let mut parts = vec![arena.add(ExprNode::Constant(constant))];
            for &(j, a) in terms {
                let (op, right) = (BinOp::Mul, nodes[j]);
                let left = arena.add(ExprNode::Constant(a));
                parts.push(arena.add(ExprNode::BinaryOp { op, left, right }));
            }
            arena.add(ExprNode::SumOver { terms: parts })
        };
        let slope = slope.unwrap_or_default().iter().copied().enumerate();
        let slope: Vec<_> = slope.filter(|s| s.1 != 0.0).collect();
        let mut goal = vec![sum(&mut arena, &slope, 0.0)];
        for square in squares {
            let there = square.iter().map(|&(j, a)| a * at[j]).sum::<f64>();
            let left = sum(&mut arena, square, -there);
            let two = arena.add(ExprNode::Constant(2.0));
            let (op, right) = (BinOp::Pow, two);
            let square = arena.add(ExprNode::BinaryOp { op, left, right });
            let half = arena.add(ExprNode::Constant(0.5));
            let (op, left, right) = (BinOp::Mul, half, square);
            goal.push(arena.add(ExprNode::BinaryOp { op, left, right }));
        }
        let objective = arena.add(ExprNode::SumOver { terms: goal });
        let constraints = (rows.iter())
            .map(|row| ConstraintRepr {
                body: sum(&mut arena, &row.terms, 0.0),
                sense: match row.eq {
                    true => ConstraintSense::Eq,
                    false => ConstraintSense::Le,
                },
                rhs: row.rhs,
                name: None,
            })
            .collect();
        let end = |v: f64| {
            if v.abs() >= INF {
                v.signum() * f64::INFINITY
            } else {
                v
            }
        };
        let model = ModelRepr {
            arena,
            objective,
            objective_sense: ObjectiveSense::Minimize,
            constraints,
            variables: (0..n)
                .map(|j| VarInfo {
                    name: format!("x{j}"),
                    var_type: match whole.contains(&j) {
                        true => VarType::Integer,
                        false => VarType::Continuous,
                    },
                    offset: j,
                    size: 1,
                    shape: vec![],
                    lb: vec![end(l[j])],
                    ub: vec![end(u[j])],
                })
                .collect(),
            n_vars: n,
        };
        let opts = SolveOptions {
            time_limit: None,
            rel_gap: STEP_GAP,
            max_nodes: STEP_NODES.min(self.opts.max_nodes.saturating_sub(self.nodes)),
            start: None,
            log: None,
            ..self.opts.clone()
        };
        let left = self.master.left();
        let deadline =
            (left != std::time::Duration::MAX).then(|| Instant::now() + left.mul_f64(CURVED_SHARE));
        // A proposal: without a proof, or on any refusal, the round goes on with the
        // master's own point.
        let proven = prove_convex(&model, deadline).ok()??;
        let found = proven.solve(&opts, None, deadline).ok()?;
        self.nodes += found.nodes;
        found.x.map(|mut x| {
            x.truncate(c.lo.len());
            x
        })
    }

    /// The second MILP's objective: the distance from `target`, the `slope`, or both, over
    /// the points estimated at `level` or better.
    fn aim(&self, step: OaStep, target: &[f64], slope: Option<&[f64]>, level: Option<f64>) -> Aim {
        let c = self.master.convex;
        let first = c.lo.len() + self.left_out.columns;
        let mut aim = Aim {
            cost: Vec::new(),
            columns: 0,
            rows: Vec::new(),
        };
        aim.rows.extend(level.map(|v| self.at_most(v)));
        if let Some(slope) = slope {
            aim.cost.extend(c.integer.iter().map(|&j| (j, slope[j])));
        }
        let (weight, lines) = match step {
            // With no curvature the second-order model is the slope.
            OaStep::Lagrangian | OaStep::Newton | OaStep::Curvature => return aim,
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

/// The symmetric matrix of `entries`, each pair of columns once, as `sum l l'` with rows
/// `l`, by a Cholesky factorisation that takes the largest pivot first. `None` if it is not
/// positive semidefinite, or too large.
fn squares(entries: &[(usize, usize, f64)]) -> Option<Vec<Vec<(usize, f64)>>> {
    let mut columns: Vec<usize> = (entries.iter().filter(|e| e.2 != 0.0))
        .flat_map(|e| [e.0, e.1])
        .collect();
    columns.sort_unstable();
    columns.dedup();
    let n = columns.len();
    if n > MAX_CURVED {
        return None;
    }
    let mut a = vec![0.0; n * n];
    for &(i, j, v) in entries.iter().filter(|e| e.2 != 0.0) {
        let (i, j) = (
            columns.binary_search(&i).ok()?,
            columns.binary_search(&j).ok()?,
        );
        a[i * n + j] += v;
        if i != j {
            a[j * n + i] += v;
        }
    }
    let flat = FLAT * a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut out = Vec::new();
    for _ in 0..n {
        let k = (0..n).max_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]))?;
        let pivot = a[k * n + k];
        if pivot <= flat {
            break;
        }
        let row: Vec<f64> = (0..n).map(|j| a[k * n + j] / pivot.sqrt()).collect();
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] -= row[i] * row[j];
            }
        }
        for j in 0..n {
            (a[k * n + j], a[j * n + k]) = (0.0, 0.0);
        }
        let parts = columns.iter().copied().zip(row);
        out.push(parts.filter(|t| t.1 != 0.0).collect());
    }
    a.iter().all(|v| v.abs() <= flat).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_matrix_is_a_sum_of_squares_or_refused() {
        // [[2, 1, 1], [1, 2, -1], [1, -1, 2]] is singular.
        let h = |last: f64| {
            let off = [(1, 4, 1.0), (1, 7, 1.0), (4, 7, -1.0)];
            [(1, 1, 2.0), (4, 4, 2.0), (7, 7, last)]
                .into_iter()
                .chain(off)
                .collect::<Vec<_>>()
        };
        let found = squares(&h(2.0)).unwrap();
        assert_eq!(found.len(), 2);
        let mut checks = 0;
        for (i, j, v) in h(2.0) {
            let at = |s: &Vec<(usize, f64)>, k| s.iter().find(|t| t.0 == k).map_or(0.0, |t| t.1);
            let sum: f64 = found.iter().map(|s| at(s, i) * at(s, j)).sum();
            assert!((sum - v).abs() < 1e-6, "{i} {j}: {sum}");
            checks += 1;
        }
        assert_eq!(checks, 6);
        assert!(squares(&h(1.9)).is_none());
        // No pivot at all.
        assert!(squares(&[(0, 1, 1.0)]).is_none());
        assert!(squares(&[]).unwrap().is_empty());
    }
}
