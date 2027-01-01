//! Outer approximation as a search for good points of any model (#2610): the tangents of a
//! nonconvex row cut points of the model off, so nothing is proven, and no bound is given.
//!
//! The rounds are those of Viswanathan and Grossmann (1990): a MILP over first-order cuts
//! at the solutions of the NLPs with fixed integers. Two things keep it from losing good
//! points at once. Every cut may be missed at a price, and an equation is cut on the side
//! that holds the objective up only (Kocis and Grossmann 1987). A choice of integers that was
//! tried is left out of the later MILPs.

use crate::cases::Way;
use crate::logic::{implied_bounds, Writer};
use crate::pounce_local::PounceLocal;
use crate::{Model, ModelError, Outcome};
use discopt_core::bnb::outer_approx::{LeftOut, OaStart};
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{
    check_nesting, LocalSolver, Solution, SolveMethod, SolveOptions, SolveStatus,
};
use discopt_core::clock;
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use std::collections::HashSet;
use std::time::Duration;

/// A multiplier this small beside the largest says nothing about the side.
const NO_SIDE: f64 = 1e-6;
/// Largest coefficient of a cut.
const STEEP: f64 = 1e9;
/// The box of a variable without bounds in the MILP.
const WIDE: f64 = 1e6;
/// Relative gap of the MILPs.
const GAP: f64 = 1e-3;

/// The rounds of [`Model::solve_outer_point`].
#[derive(Clone, Debug)]
pub struct OaPointOptions {
    /// Where the first NLP is solved.
    pub start: OaStart,
    /// Let the cuts be missed at the price `penalty`. Without, they are from the first MILP
    /// that has no point on.
    pub slacks: bool,
    /// The price of a unit by which a cut is missed, as a multiple of the largest cost.
    pub penalty: f64,
    /// Cut an equation on the side its multiplier names, else on both.
    pub relax_equalities: bool,
    /// Ask the MILP for a point better than the best one, by this share of the way to its
    /// last value; 0 is off. Dropped when there is none.
    pub reduction: f64,
    /// Most rounds.
    pub max_rounds: usize,
    /// End after this many rounds without a better point.
    pub stall_rounds: usize,
}

impl Default for OaPointOptions {
    fn default() -> Self {
        OaPointOptions {
            start: OaStart::Relaxation,
            slacks: true,
            penalty: 1000.0,
            relax_equalities: true,
            reduction: 0.0,
            max_rounds: 50,
            stall_rounds: 5,
        }
    }
}

impl Model {
    /// Look for a good point by outer approximation, convex or not. The outcome is
    /// `Feasible` with a point and `Unresolved` without, as that of
    /// [`solve_local`](Self::solve_local): there is no bound and no claim that the point is
    /// the best or that there is none. A linear model is solved as by
    /// [`solve`](Self::solve).
    ///
    /// For a proof use `solve`, or for a convex model
    /// [`solve_outer_approximation`](Self::solve_outer_approximation).
    pub fn solve_outer_point(&self, how: &OaPointOptions) -> Result<Outcome, ModelError> {
        let bad = |name: &str, value: f64, why: &str| ModelError::BadOption {
            name: name.into(),
            value: value.to_string(),
            why: why.into(),
        };
        if !(how.penalty > 0.0 && how.penalty.is_finite()) {
            return Err(bad("penalty", how.penalty, "it is a number above 0"));
        }
        if !(how.reduction >= 0.0 && how.reduction < 1.0) {
            let why = "it is a share from 0 to below 1";
            return Err(bad("reduction", how.reduction, why));
        }
        self.solve_way(Way::Point, |model, opts| {
            if crate::linear::is_linear(model) {
                return crate::solve(model, opts);
            }
            let refuse = |detail| BuildRefusal {
                kind: RefusalKind::Function,
                detail,
            };
            check_nesting(model)?;
            let local = (PounceLocal::new(model).map_err(refuse)?)
                .with_options(&opts.local_options)
                .map_err(refuse)?;
            let check = (PointCheck::new(model).map_err(refuse)?).switched(opts.switched);
            let _watching = clock::watch(opts.interrupt.clone());
            let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
            Search::new(model, opts, how, local, check, deadline).run()
        })
    }
}

/// `terms <= rhs`, a cut.
struct Cut {
    terms: Vec<(usize, f64)>,
    rhs: f64,
}

struct Search<'m> {
    model: &'m ModelRepr,
    opts: &'m SolveOptions,
    how: &'m OaPointOptions,
    local: PounceLocal,
    check: PointCheck<'m>,
    deadline: Option<Instant>,
    /// 1, or -1 for a maximum.
    sign: f64,
    lo: Vec<f64>,
    hi: Vec<f64>,
    integer: Vec<usize>,
    /// `None` where an integer has too wide a range: a choice met again ends the search.
    left_out: Option<LeftOut>,
    known: HashSet<Vec<i64>>,
    cuts: Vec<Cut>,
    /// Cuts `slope x - eta <= rhs` of a nonlinear objective.
    goals: Vec<Cut>,
    best: Option<CheckedPoint>,
    points: usize,
    calls: usize,
    improvements: usize,
    nodes: usize,
}

impl<'m> Search<'m> {
    fn new(
        model: &'m ModelRepr,
        opts: &'m SolveOptions,
        how: &'m OaPointOptions,
        local: PounceLocal,
        check: PointCheck<'m>,
        deadline: Option<Instant>,
    ) -> Self {
        let (mut lo, mut hi): (Vec<f64>, Vec<f64>) =
            implied_bounds(model, deadline).into_iter().unzip();
        let whole = |k: &usize| model.variables[*k].var_type != VarType::Continuous;
        let integer: Vec<usize> = (0..model.n_vars).filter(whole).collect();
        for &j in &integer {
            let (l, u) = ((lo[j] - 1e-6).ceil(), (hi[j] + 1e-6).floor());
            if l <= u {
                (lo[j], hi[j]) = (l, u);
            }
        }
        Search {
            model,
            opts,
            how,
            local,
            check,
            deadline,
            sign: match model.objective_sense {
                ObjectiveSense::Minimize => 1.0,
                ObjectiveSense::Maximize => -1.0,
            },
            left_out: LeftOut::new(&lo, &hi, &integer).ok(),
            lo,
            hi,
            integer,
            known: HashSet::new(),
            cuts: Vec::new(),
            goals: Vec::new(),
            best: None,
            points: 0,
            calls: 0,
            improvements: 0,
            nodes: 0,
        }
    }

    fn left(&self) -> Duration {
        self.deadline.map_or(Duration::MAX, |d| {
            d.saturating_duration_since(Instant::now())
        })
    }

    fn over(&self) -> bool {
        self.left().is_zero() || clock::raised() || self.nodes >= self.opts.max_nodes
    }

    fn run(mut self) -> Result<Solution, BuildRefusal> {
        let given = self.opts.start.as_deref();
        let first = (self.how.start).point(&self.lo, &self.hi, &self.integer, given);
        self.offer(given.unwrap_or(&first));
        if !self.over() {
            // The NLP without integrality.
            let (lo, hi) = (self.lo.clone(), self.hi.clone());
            let x = self.nlp(&first, &lo, &hi).unwrap_or(first.clone());
            self.cut(&x);
        }
        if self.how.start != OaStart::Relaxation && !self.over() {
            self.settle(&first);
        }
        let (mut slacks, mut reduce) = (self.how.slacks, self.how.reduction > 0.0);
        let (mut idle, mut last) = (0, f64::NEG_INFINITY);
        for _ in 0..self.how.max_rounds {
            if self.over() || idle >= self.how.stall_rounds {
                break;
            }
            let value = self.best.as_ref().map(|b| self.sign * b.objective);
            let asked = value.filter(|_| reduce).map(|v| {
                let step = Some(self.how.reduction * (v - last));
                let least = 1e-6 * (1.0 + v.abs());
                v - step
                    .filter(|s| s.is_finite())
                    .map_or(least, |s| s.max(least))
            });
            let Some((x, estimate)) = self.master(slacks, asked)? else {
                // Repair it, what is most likely wrong first.
                match (asked, slacks) {
                    (Some(_), _) => reduce = false,
                    (None, false) => slacks = true,
                    (None, true) => break,
                }
                continue;
            };
            last = estimate;
            self.offer(&x);
            if self.known.contains(&self.choice(&x)) {
                break;
            }
            self.settle(&x);
            let now = self.best.as_ref().map(|b| self.sign * b.objective);
            idle = if now == value { idle + 1 } else { 0 };
        }
        Ok(Solution {
            method: SolveMethod::Local,
            status: match self.best {
                Some(_) => SolveStatus::Feasible,
                None => SolveStatus::Unresolved,
            },
            objective: self.best.as_ref().map(|p| p.objective),
            x: self.best.map(|p| p.x),
            bound: None,
            nodes: self.nodes,
            rejected_points: 0,
            local_calls: self.calls,
            local_improvements: self.improvements,
            local_iterations: self.local.iterations(),
            root_bound: None,
            root_at: None,
            infeasible_how: None,
            refuted: None,
            bound_contradicted: false,
            warning: None,
            solutions: self.points,
        })
    }

    fn choice(&self, x: &[f64]) -> Vec<i64> {
        self.integer.iter().map(|&j| x[j].round() as i64).collect()
    }

    /// Keep `x` if it is a point of the model and better.
    fn offer(&mut self, x: &[f64]) -> bool {
        let Ok(point) = self.check.check(x) else {
            return false;
        };
        let value = self.sign * point.objective;
        let better = (self.best.as_ref()).is_none_or(|b| value < self.sign * b.objective);
        if value.is_finite() && better {
            self.best = Some(point);
            self.points += 1;
            return true;
        }
        false
    }

    fn nlp(&mut self, x: &[f64], lo: &[f64], hi: &[f64]) -> Option<Vec<f64>> {
        self.calls += 1;
        self.local.solve(x, lo, hi, self.left().into())
    }

    /// The NLP with the integers of `x`, the cuts at its last point, feasible or not, and
    /// the choice left out.
    fn settle(&mut self, x: &[f64]) {
        let (mut lo, mut hi, mut x) = (self.lo.clone(), self.hi.clone(), x.to_vec());
        for &j in &self.integer {
            x[j] = x[j].round().max(lo[j]).min(hi[j]);
            (lo[j], hi[j]) = (x[j], x[j]);
        }
        self.known.insert(self.choice(&x));
        if let Some(out) = &mut self.left_out {
            out.push(&x);
        }
        let y = self.nlp(&x, &lo, &hi).unwrap_or(x);
        self.improvements += usize::from(self.offer(&y));
        self.cut(&y);
    }

    /// The first-order cuts of every nonlinear row and objective at `x`. One without a finite
    /// slope there is left out.
    fn cut(&mut self, x: &[f64]) {
        let multipliers = self.local.row_multipliers();
        let largest = (multipliers.iter().flatten()).fold(0.0f64, |m, v| m.max(v.abs()));
        for (k, row) in self.model.constraints.iter().enumerate() {
            if self.model.arena.is_linear(row.body) {
                continue;
            }
            let (value, slopes) = self.check.linearize(Some(k), x);
            let (below, above) = match row.sense {
                ConstraintSense::Le => (true, false),
                ConstraintSense::Ge => (false, true),
                ConstraintSense::Eq => {
                    let m = multipliers.as_ref().map_or(0.0, |m| m[k]);
                    let known = self.how.relax_equalities && m.abs() > NO_SIDE * largest;
                    (!known || m > 0.0, !known || m < 0.0)
                }
            };
            for (wanted, sign) in [(below, 1.0), (above, -1.0)] {
                if wanted {
                    self.cuts.extend(tangent(sign, value, &slopes, x, row.rhs));
                }
            }
        }
        if !self.model.arena.is_linear(self.model.objective) {
            let (value, slopes) = self.check.linearize(None, x);
            self.goals
                .extend(tangent(self.sign, value, &slopes, x, 0.0));
        }
    }

    /// A point of the MILP and its value without the price of what it misses.
    fn master(
        &mut self,
        slacks: bool,
        asked: Option<f64>,
    ) -> Result<Option<(Vec<f64>, f64)>, BuildRefusal> {
        let n = self.model.n_vars;
        let mut base = self.model.clone();
        let linear = |c: &discopt_core::expr::ConstraintRepr| self.model.arena.is_linear(c.body);
        base.constraints.retain(linear);
        for (j, v) in base.variables.iter_mut().enumerate() {
            v.lb[0] = self.lo[j].max(-WIDE).min(self.hi[j]);
            v.ub[0] = self.hi[j].min(WIDE).max(self.lo[j]);
        }
        let mut w = Writer::new(base);
        if let Some(out) = &self.left_out {
            for k in 0..out.columns {
                w.binary(format!("digit{k}"), 0.0);
            }
            for (terms, rhs, eq) in out.rows() {
                let lower = if eq { rhs } else { f64::NEG_INFINITY };
                w.row(terms, lower, rhs, "left out");
            }
        }
        let (mut goal, mut constant) = (Vec::new(), 0.0);
        if self.model.arena.is_linear(self.model.objective) {
            let (value, slopes) = self.check.linearize(None, &vec![0.0; n]);
            goal = slopes.iter().map(|&(j, a)| (j, self.sign * a)).collect();
            constant = self.sign * value;
        } else if !self.goals.is_empty() {
            let open = f64::INFINITY;
            goal.push((w.column("eta", VarType::Continuous, -open, open), 1.0));
        }
        if let (Some(value), false) = (asked, goal.is_empty()) {
            w.row(&goal, f64::NEG_INFINITY, value - constant, "better");
        }
        let most = goal.iter().fold(1.0f64, |m, t| m.max(t.1.abs()));
        let price = self.how.penalty * most;
        let mut cost = goal.clone();
        let eta = goal.first().map(|t| (t.0, -1.0));
        let goals = self.goals.iter().map(|c| (c, eta));
        for (cut, eta) in self.cuts.iter().map(|c| (c, None)).chain(goals) {
            let mut terms = cut.terms.clone();
            terms.extend(eta);
            if slacks {
                let slack = w.column("missed", VarType::Continuous, 0.0, f64::INFINITY);
                terms.push((slack, -1.0));
                cost.push((slack, price));
            }
            w.row(&terms, f64::NEG_INFINITY, cut.rhs, "cut");
        }
        let mut model = w.model.clone();
        let objective = w.sum(&cost, constant);
        model.arena = w.model.arena;
        (model.objective, model.objective_sense) = (objective, ObjectiveSense::Minimize);
        let opts = SolveOptions {
            time_limit: self.deadline.map(|_| self.left()),
            max_nodes: self.opts.max_nodes.saturating_sub(self.nodes),
            rel_gap: self.opts.rel_gap.max(GAP),
            start: None,
            log: None,
            ..self.opts.clone()
        };
        let found = crate::solve(&model, &opts)?;
        self.nodes += found.nodes;
        let Some(mut x) = found.x else {
            return Ok(None);
        };
        let value = constant + goal.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
        x.truncate(n);
        Ok(Some((x, value)))
    }
}

/// `sign * body <= sign * rhs` to first order at `x`.
fn tangent(sign: f64, value: f64, slopes: &[(usize, f64)], x: &[f64], rhs: f64) -> Option<Cut> {
    let there: f64 = slopes.iter().map(|&(j, a)| a * x[j]).sum();
    let rhs = sign * (rhs - value + there);
    let terms: Vec<_> = slopes.iter().map(|&(j, a)| (j, sign * a)).collect();
    let fine = rhs.is_finite() && terms.iter().all(|t| t.1.abs() <= STEEP);
    (fine && terms.iter().any(|t| t.1 != 0.0)).then_some(Cut { terms, rhs })
}
