//! What a [`Model`] can be asked besides one global solve: multipliers, constraints added
//! as they are needed, the best few solutions, a local solve, and why it is infeasible.

use crate::cases::{with_names, Refusal, Search, Way};
use crate::conditions::Conditions;
use crate::direct::{over, Direct, DirectOptions};
use crate::kept::{Kept, Part, Places};
use crate::linear;
use crate::logic::Lowered;
use crate::model::ConstrData;
use crate::surrogate::{self, SurrogateOptions};
use crate::{benders, DantzigWolfeOptions};
use crate::{Constr, Expr, Model, ModelError, Outcome, PounceLocal, SolveStatus, Var};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{
    first_point, LocalSolver, Solution, SolveMethod, SolveOptions,
};
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use std::time::Duration;

/// Time for the multipliers of a model without a time limit.
const MULTIPLIER_TIME: Duration = Duration::from_secs(60);
/// Most time of one local solve inside DIRECT.
const LOCAL_MAX: Duration = Duration::from_secs(5);

/// The multipliers of a point, with every integer and choice fixed as it has them.
///
/// Each is the rate at which the best objective changes: a constraint's with its side, a
/// variable's with its bound. The signs are those of the objective as it was written,
/// minimised or maximised.
#[derive(Clone, Debug)]
pub struct Multipliers {
    pub(crate) model: u64,
    pub(crate) by_constraint: Vec<Option<f64>>,
    pub(crate) by_variable: Vec<Option<f64>>,
}

impl Multipliers {
    /// The dual value of a constraint added by [`Model::add_constraint`] or one of the
    /// calls that write such a constraint. The others have none ([`ModelError::NoSides`]).
    pub fn dual(&self, c: Constr) -> Result<f64, ModelError> {
        if c.model != self.model {
            return Err(ModelError::ForeignHandle);
        }
        let value = self.by_constraint.get(c.slot);
        (*value.ok_or(ModelError::ForeignHandle)?).ok_or(ModelError::NoSides)
    }

    /// The reduced cost of a variable. That of an integer is the rate at its fixed value.
    pub fn reduced_cost(&self, v: Var) -> Result<f64, ModelError> {
        if v.model != self.model {
            return Err(ModelError::ForeignHandle);
        }
        let value = self.by_variable.get(v.slot);
        (*value.ok_or(ModelError::ForeignHandle)?).ok_or(ModelError::DeletedHandle)
    }
}

/// What moves in [`Model::sensitivity`].
#[derive(Clone, Copy, Debug)]
pub enum Moved {
    /// The sides of a constraint.
    Side(Constr),
    /// The bounds of a variable.
    Bound(Var),
}

/// The rate of each variable per unit of what [`Moved`].
#[derive(Clone, Debug)]
pub struct Sensitivity(Multipliers);

impl Sensitivity {
    /// The rate of `v`.
    pub fn value(&self, v: Var) -> Result<f64, ModelError> {
        self.0.reduced_cost(v)
    }
}

/// Constraints that together have no solution.
#[derive(Clone, Debug)]
pub struct InfeasibleSubsystem {
    /// The constraints, in the order they were added. With none, the variables' bounds
    /// and types alone have no solution.
    pub constraints: Vec<Constr>,
    /// Whether every one of them is needed: without it the rest was solved. Where a limit
    /// ended such a solve the constraint stays in and this is `false`.
    pub minimal: bool,
}

/// A first point of `model`, as [`Model::solve_local`] says.
pub(crate) fn local(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    if linear::is_linear(model) {
        return crate::solve(model, opts);
    }
    let refuse = |detail| BuildRefusal {
        kind: RefusalKind::Function,
        detail,
    };
    let mut local = PounceLocal::new(model)
        .and_then(|l| l.with_options(&opts.local_options))
        .map_err(refuse)?;
    first_point(model, opts, &mut local)
}

impl Model {
    /// The multipliers at the point of `at`, an outcome of this model as it is now.
    ///
    /// A linear model takes them from the LP that is left with the integers fixed, a
    /// nonlinear one from the local solver started at the point, and held there where it
    /// would go on to another solution. Where they are not unique these are some of them.
    ///
    /// ```
    /// use discopt_solver::{Model, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, 0.0, 10.0)?;
    /// let c = m.add_constraint(f64::NEG_INFINITY, 2.0 * x, 6.0)?;
    /// m.set_objective(ObjectiveSense::Maximize, 5.0 * x)?;
    /// let s = m.solve()?;
    /// assert_eq!(m.multipliers(&s)?.dual(c)?, 2.5);
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn multipliers(&self, at: &Outcome) -> Result<Multipliers, ModelError> {
        let (model, x, places) = self.at(at)?;
        let time = self.options.time_limit.unwrap_or(MULTIPLIER_TIME);
        let found = match linear::multipliers(&model, time) {
            Some(found) => found,
            None => self
                .local(&model)?
                .multipliers_at(&x[..model.n_vars], &model, time),
        };
        let (rows, reduced) = found.ok_or(ModelError::NoPoint)?;
        Ok(self.by_slot(&places, rows, reduced))
    }

    /// The duals of the rows and the reduced costs of the columns that this model became, as
    /// those of its constraints and variables.
    pub(crate) fn by_slot(
        &self,
        places: &Places,
        rows: Vec<f64>,
        reduced: Vec<f64>,
    ) -> Multipliers {
        let mut out = Multipliers {
            model: self.id,
            by_constraint: vec![None; self.constraints.len()],
            by_variable: vec![None; self.vars.len()],
        };
        let mut rows = rows.into_iter();
        for &slot in &places.order {
            let count = places.rows[slot].map_or(0, |r| r.1);
            out.by_constraint[slot] = Some(rows.by_ref().take(count).sum());
        }
        for (&slot, d) in places.columns.iter().zip(reduced) {
            out.by_variable[slot] = self.vars[slot].and(Some(d));
        }
        out
    }

    /// How the solution of `at`, an outcome of this model as it is now, moves with a side
    /// or a bound, integers and choices held. `None` where it has no one answer: at a point
    /// where a constraint is just about to hold or to let go, or where the solution is not
    /// unique. The solution is a global one before the move, and after it the same local one.
    ///
    /// For the rate by a parameter, make the parameter a variable that its bounds fix. For
    /// the rate of the objective see [`multipliers`](Self::multipliers).
    ///
    /// ```
    /// use discopt_solver::{Model, Moved, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let p = m.add_var(VarType::Continuous, 2.0, 2.0)?;
    /// let x = m.add_var(VarType::Continuous, 0.0, 10.0)?;
    /// m.set_objective(ObjectiveSense::Minimize, x * x - 6.0 * p * x)?;
    /// let s = m.solve()?;
    /// let by = m.sensitivity(&s, Moved::Bound(p))?.expect("a rate"); // x = 3 p
    /// assert!((by.value(x)? - 3.0).abs() < 1e-6);
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn sensitivity(
        &self,
        at: &Outcome,
        moved: Moved,
    ) -> Result<Option<Sensitivity>, ModelError> {
        let (model, x, places) = self.at(at)?;
        let (rows, column) = match moved {
            Moved::Bound(v) => (0..0, Some(places.column[self.var(v)?])),
            Moved::Side(c) => {
                let slot = self.row(c)?;
                let count = |slot: usize| places.rows[slot].map_or(0, |r| r.1);
                let before = places.order.iter().take_while(|&&s| s != slot);
                let first = before.map(|&s| count(s)).sum();
                if !places.order.contains(&slot) {
                    return Err(ModelError::NoSides);
                }
                (first..first + count(slot), None)
            }
        };
        let time = self.options.time_limit.unwrap_or(MULTIPLIER_TIME);
        let mut local = self.local(&model)?;
        let rates = local.rates(&x[..model.n_vars], &model, time, rows, column);
        Ok(rates.map(|rates| {
            let mut by_variable = vec![None; self.vars.len()];
            for (&slot, d) in places.columns.iter().zip(rates) {
                by_variable[slot] = self.vars[slot].and(Some(d));
            }
            Sensitivity(Multipliers {
                model: self.id,
                by_constraint: Vec::new(),
                by_variable,
            })
        }))
    }

    fn local(&self, model: &ModelRepr) -> Result<PounceLocal, ModelError> {
        PounceLocal::new(model)
            .and_then(|l| l.with_options(&self.options.local_options))
            .map_err(|detail| {
                let kind = RefusalKind::Function;
                ModelError::Refused(BuildRefusal { kind, detail })
            })
    }

    /// The continuous model with integers and choices as `at` has them, and its point.
    fn at(&self, at: &Outcome) -> Result<(ModelRepr, Vec<f64>, Places), ModelError> {
        if at.model != self.id || at.edits != self.edits {
            return Err(ModelError::Outdated);
        }
        let values = at.values.as_ref().ok_or(ModelError::NoPoint)?;
        let (mut base, places) = Kept::of(self, None).split();
        let logic = self.logic(&mut base.arena, &places)?;
        let mut x: Vec<f64> = (places.columns.iter())
            .map(|&slot| values[slot].unwrap_or(0.0))
            .collect();
        let chosen = if let Some(full) = &at.full {
            // The point itself, with the choices the search made.
            let lowered = Lowered::new(base, logic, None).map_err(ModelError::NoFiniteBound)?;
            x.extend(full.get(x.len()..).unwrap_or_default());
            lowered.chosen(&x)
        } else {
            // A best point is one of each choice that has it.
            let rows = Vec::new();
            Conditions { rows, logic }.applied(&base, &x)
        };
        let mut model = chosen.ok_or(ModelError::NoPoint)?;
        for (v, &x) in model.variables.iter_mut().zip(&x) {
            if v.var_type != VarType::Continuous {
                v.var_type = VarType::Continuous;
                (v.lb[0], v.ub[0]) = (x.round(), x.round());
            }
        }
        Ok((model, x, places))
    }

    /// Solve the model together with constraints that are only written where they are
    /// needed: `separate` is given the best point found and returns constraints
    /// `(lower, body, upper)` it breaks, or none if it keeps them all.
    ///
    /// Those it returns stay in the model, and the model is solved again until nothing is
    /// returned that the point breaks. So the answer is a global one for any model, at
    /// the price of a solve per round. A point that still breaks something when a limit
    /// is reached is not reported; the bound is valid all the same. `time_limit` and
    /// `max_nodes` hold for all rounds together. A model without an end that no constraint
    /// was written for ends as `Unresolved`: give its variables bounds.
    pub fn solve_with(
        &mut self,
        mut separate: impl FnMut(&Outcome) -> Vec<(f64, Expr, f64)>,
    ) -> Result<Outcome, ModelError> {
        let begun = Instant::now();
        let (time, nodes) = (self.options.time_limit, self.options.max_nodes);
        let (mut used, mut local, mut steps) = (0, 0, 0);
        let answer = loop {
            self.options.time_limit = time.map(|t| t.saturating_sub(begun.elapsed()));
            self.options.max_nodes = nodes.saturating_sub(used);
            let mut found = match self.solve() {
                Ok(found) => found,
                Err(why) => break Err(why),
            };
            used += found.nodes;
            local += found.local_solves;
            steps += found.nlp_iterations;
            if found.values.is_none() {
                break Ok(found);
            }
            match self.adds(separate(&found), &found) {
                Err(why) => break Err(why),
                Ok(false) => {
                    // A constraint not written yet may give it an end.
                    if found.status == SolveStatus::Unbounded {
                        found.status = SolveStatus::Unresolved;
                    }
                    break Ok(found);
                }
                Ok(true) => {}
            }
            // An unbounded model may get an end from the new constraints.
            if !matches!(found.status, SolveStatus::Optimal | SolveStatus::Unbounded) {
                (found.values, found.full, found.objective) = (None, None, None);
                found.solutions = 0;
                break Ok(found);
            }
        };
        (self.options.time_limit, self.options.max_nodes) = (time, nodes);
        answer.map(|mut a| {
            // What `multipliers` compares with: the constraints were added since.
            a.edits = if a.values.is_some() {
                self.edits
            } else {
                a.edits
            };
            (a.nodes, a.local_solves, a.nlp_iterations) = (used, local, steps);
            a.time = begun.elapsed();
            a
        })
    }

    /// The `count` best solutions, best first, any two of which differ in an integer
    /// variable. Each is a solve of its own, a global optimum among the points that
    /// remain. The list ends early at the first solve that is not `Optimal`; that outcome
    /// is its last entry (`Infeasible` when there are no more).
    ///
    /// An integer variable without finite bounds, given or implied, is slower. The model is as
    /// before afterwards. The option `time_limit` holds for all of the solves together, `max_nodes`
    /// for each.
    pub fn solve_pool(&mut self, count: usize) -> Result<Vec<Outcome>, ModelError> {
        self.pool_by(count, Model::solve)
    }

    /// [`solve_pool`](Self::solve_pool) with `by` for each solve.
    fn pool_by(
        &mut self,
        count: usize,
        mut by: impl FnMut(&Model) -> Result<Outcome, ModelError>,
    ) -> Result<Vec<Outcome>, ModelError> {
        let first_added = self.constraints.len();
        let edits = self.edits;
        let begun = Instant::now();
        let time = self.options.time_limit;
        let mut out: Vec<Outcome> = Vec::new();
        let answer = loop {
            if out.len() == count {
                break Ok(());
            }
            self.options.time_limit = time.map(|t| t.saturating_sub(begun.elapsed()));
            match by(self) {
                Ok(found) => out.push(found),
                Err(why) => break Err(why),
            }
            let last = out.last_mut().expect("just added");
            last.edits = edits;
            if last.status != SolveStatus::Optimal {
                break Ok(());
            }
            let values = last.values.clone().expect("an optimum has a point");
            if out.len() == count {
                break Ok(());
            }
            if let Err(why) = self.exclude(&values) {
                break Err(why);
            }
        };
        for slot in first_added..self.constraints.len() {
            self.constraints[slot] = None;
            self.touch(Part::Constraint(slot));
        }
        self.edits = edits;
        self.options.time_limit = time;
        if let Err(why) = answer {
            let Some(best) = out.first() else {
                return Err(why);
            };
            if let Some(log) = &self.options.log {
                let found = out.len();
                log.line(&format!("no more solutions after {found}: {why}"));
            }
            out.push(Outcome {
                status: SolveStatus::Unresolved,
                objective: None,
                bound: None,
                nodes: 0,
                local_solves: 0,
                nlp_iterations: 0,
                solutions: 0,
                time: Duration::ZERO,
                values: None,
                full: None,
                steered: Vec::new(),
                warning: None,
                ..best.clone()
            });
        }

        Ok(out)
    }

    /// Leave out every point with the integers of `values`.
    fn exclude(&mut self, values: &[Option<f64>]) -> Result<(), ModelError> {
        let mut away = Expr::from(0.0);
        let mut sides = Vec::new();
        for (slot, value) in values.iter().enumerate() {
            let Some(data) = self.vars[slot].filter(|d| d.kind != VarType::Continuous) else {
                continue;
            };
            let x = Var {
                model: self.id,
                slot,
            };
            let v = value.expect("the variable was there");
            if self.is_switch(slot) {
                away += if v == 1.0 { 1.0 - x } else { x.into() };
                continue;
            }
            if v - 1.0 >= data.lower {
                sides.push(vec![(f64::NEG_INFINITY, x.into(), v - 1.0)]);
            }
            if v + 1.0 <= data.upper {
                sides.push(vec![(v + 1.0, x.into(), f64::INFINITY)]);
            }
        }
        sides.push(vec![(1.0, away, f64::INFINITY)]);
        self.add_either(sides).map(|_| ())
    }

    /// Look for one good point with the local solver, from the start if there is one. The
    /// outcome is `Feasible` with a point and `Unresolved` without; there is no bound and
    /// no claim that the point is the best, or that there is none. A linear model is
    /// solved as by [`solve`](Self::solve).
    pub fn solve_local(&self) -> Result<Outcome, ModelError> {
        self.solve_way(Way::Point, local)
    }

    /// Look for a good point by evaluating the model at points alone, with the DIRECT method:
    /// for functions that nothing else is known of, as those of a
    /// [`Function`](crate::Function) without bounds. The outcome is that of
    /// [`solve_local`](Self::solve_local): there is no bound. The variables need finite
    /// bounds, and more than about six make it slow. Evaluations are counted as nodes.
    pub fn solve_direct(&self, how: &DirectOptions) -> Result<Outcome, ModelError> {
        self.solve_way(Way::Samples, |model, opts| {
            sampled(model, opts, &How::Direct(how))
        })
    }

    /// [`solve_direct`](Self::solve_direct) for a model that is expensive to evaluate: most of
    /// the work goes into the choice of the next point, by a function put through the points
    /// so far. Tens of evaluations, at most a few hundred.
    pub fn solve_surrogate(&self, how: &SurrogateOptions) -> Result<Outcome, ModelError> {
        self.solve_way(Way::Samples, |model, opts| {
            sampled(model, opts, &How::Surrogate(how))
        })
    }

    /// Solve the model by branch and bound over the cases of its disjunctions
    /// ([`add_disjunction`](Self::add_disjunction), [`add_either`](Self::add_either)).
    ///
    /// Each node is a global solve with the rows of the cases chosen so far, so the answer
    /// is a global one. The rows need no bounds and are never evaluated outside their
    /// case. [`solve`](Self::solve) does this itself for the choices that have no finite
    /// bounds. With many disjunctions, or cases that bind little, it is the faster one.
    ///
    /// ```
    /// use discopt_solver::{Model, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, f64::NEG_INFINITY, f64::INFINITY)?;
    /// let no_end = f64::INFINITY;
    /// m.add_either(vec![vec![(5.0, x.into(), no_end)], vec![(-no_end, x.exp(), 0.5)]])?;
    /// m.set_objective(ObjectiveSense::Minimize, (x - 1.0).pow(2.0))?;
    /// assert!((m.solve_cases()?.value(x)? - 0.5f64.ln()).abs() < 1e-3);
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn solve_cases(&self) -> Result<Outcome, ModelError> {
        self.by_cases(|search, _| search.run())
    }

    /// Give the disjunctions to `by`, with the start if it is whole, and read its answer back.
    pub(crate) fn by_cases(
        &self,
        by: impl FnOnce(&Search, Option<&[f64]>) -> Result<Solution, Refusal>,
    ) -> Result<Outcome, ModelError> {
        self.by_picks(None, by)
    }

    /// [`by_cases`](Self::by_cases), or by the one of each of `picks`, slots of variables, that
    /// is 1.
    pub(crate) fn by_picks(
        &self,
        picks: Option<&[Vec<usize>]>,
        by: impl FnOnce(&Search, Option<&[f64]>) -> Result<Solution, Refusal>,
    ) -> Result<Outcome, ModelError> {
        let begun = Instant::now();
        let (mut base, places) = Kept::of(self, None).split();
        let logic = self.logic(&mut base.arena, &places)?;
        let start: Vec<f64> = (places.columns.iter())
            .map(|slot| match self.vars[*slot] {
                Some(_) => self.start.get(slot).copied().unwrap_or(f64::NAN),
                None => 0.0,
            })
            .collect();
        let base = with_names(base, &logic);
        let at = |all: &Vec<usize>| all.iter().map(|&s| places.column[s]).collect();
        let picks: Option<Vec<Vec<usize>>> = picks.map(|p| p.iter().map(at).collect());
        let search = Search::new(&base, logic, picks.as_deref(), &self.options);
        // The distance to a case is read off all variables, or off those it is made of.
        let whole = match &picks {
            Some(picks) => picks.iter().flatten().all(|&j| !start[j].is_nan()),
            None => start.iter().all(|x| !x.is_nan()),
        };
        let found = by(&search, whole.then_some(&start[..])).map_err(|why| match why {
            Refusal::NoFiniteBound(what) => ModelError::NoFiniteBound(what),
            Refusal::Model(why) => ModelError::Refused(why),
        })?;
        let mut outcome = self.outcome(&places, found, None);
        self.ended(&mut outcome, begun);
        Ok(outcome)
    }

    /// Solve by Benders decomposition, with the variables `first` chosen by a master
    /// problem. Without them the rest should fall into blocks that no constraint and no
    /// term of the objective connects; the blocks are solved one by one for each choice.
    ///
    /// The bound is valid for any model. It closes when the blocks are convex, or linear,
    /// in all variables together, or when `first` are all 0/1; otherwise the outcome is
    /// `Unresolved` with the bound and point it got to.
    pub fn solve_benders(&self, first: &[Var]) -> Result<Outcome, ModelError> {
        let first = (first.iter())
            .map(|&v| self.var(v))
            .collect::<Result<Vec<usize>, _>>()?;
        self.solve_placed(Way::Bound, |model, opts, places| {
            let first = first.iter().map(|&slot| places.column[slot]).collect();
            benders::solve(model, opts, first)
        })
    }

    /// Solve by Dantzig-Wolfe decomposition, that is branch and price: the constraints
    /// `coupling` get multipliers, and without them the model should fall into blocks,
    /// which are solved one by one. The blocks can be anything [`solve`](Self::solve)
    /// takes, and need bounded solutions.
    ///
    /// Worth it where the blocks are hard to describe but easy to solve, so that the
    /// bound is better than that of the whole model's relaxation. Blocks that are the same
    /// when written out, with their variables in the same order, are solved once for all.
    pub fn solve_dantzig_wolfe(&self, coupling: &[Constr]) -> Result<Outcome, ModelError> {
        self.priced(coupling, &DantzigWolfeOptions::default(), true)
    }

    /// The best bound by Lagrangian relaxation of the constraints `coupling`, which is the
    /// first bound of [`solve_dantzig_wolfe`](Self::solve_dantzig_wolfe), and a point if
    /// one is found with it. The outcome is `Optimal` if the two meet.
    pub fn solve_lagrangian(&self, coupling: &[Constr]) -> Result<Outcome, ModelError> {
        self.priced(coupling, &DantzigWolfeOptions::default(), false)
    }

    /// For a model without a solution, constraints that alone already have none. `None`
    /// when the model is not proven infeasible.
    ///
    /// Every constraint is left out in turn, and stays out while the rest is still proven
    /// infeasible, so there is a solve per constraint. `time_limit` holds for all of them
    /// together. The variables' bounds and types stay in force throughout.
    pub fn infeasible_subsystem(&mut self) -> Result<Option<InfeasibleSubsystem>, ModelError> {
        let begun = Instant::now();
        let time = self.options.time_limit;
        let first = self.solve()?;
        if first.status != SolveStatus::Infeasible {
            return Ok(None);
        }
        let edits = self.edits;
        let slots: Vec<usize> = (0..self.constraints.len())
            .filter(|&k| self.constraints[k].is_some())
            .collect();
        let mut needed = Vec::new();
        let mut taken: Vec<(usize, ConstrData)> = Vec::new();
        let mut minimal = true;
        // Half of what is left goes at once where that works.
        let mut open = slots.as_slice();
        let mut size = open.len().div_ceil(2);
        let mut fault = None;
        while !open.is_empty() {
            size = size.clamp(1, open.len());
            let (trial, rest) = open.split_at(size);
            let out_before = taken.len();
            for &slot in trial {
                taken.push((slot, self.constraints[slot].take().expect("still there")));
                self.touch(Part::Constraint(slot));
            }
            self.options.time_limit = time.map(|t| t.saturating_sub(begun.elapsed()));
            let status = match self.solve() {
                Ok(s) => s.status,
                // A bound the constraint implied is gone: it stays in.
                Err(ModelError::NoFiniteBound(_)) => SolveStatus::Unresolved,
                Err(why) => {
                    fault = Some(why);
                    break;
                }
            };
            if status == SolveStatus::Infeasible {
                open = rest;
                size *= 2;
                continue;
            }
            for (slot, data) in taken.drain(out_before..) {
                self.constraints[slot] = Some(data);
                self.touch(Part::Constraint(slot));
            }
            if size > 1 {
                size /= 2;
                continue;
            }
            let solved = matches!(status, SolveStatus::Optimal | SolveStatus::Unbounded);
            minimal &= solved;
            needed.push(trial[0]);
            open = rest;
        }
        for (slot, data) in taken {
            self.constraints[slot] = Some(data);
            self.touch(Part::Constraint(slot));
        }
        self.options.time_limit = time;
        self.edits = edits;
        if let Some(why) = fault {
            return Err(why);
        }
        let model = self.id;
        Ok(Some(InfeasibleSubsystem {
            constraints: needed
                .into_iter()
                .map(|slot| Constr { model, slot })
                .collect(),
            minimal,
        }))
    }
}
/// A search that evaluates points only.
enum How<'a> {
    Direct(&'a DirectOptions),
    Surrogate(&'a SurrogateOptions),
}

/// [`Model::solve_direct`] and [`Model::solve_surrogate`] on a lowered model.
fn sampled(model: &ModelRepr, opts: &SolveOptions, how: &How) -> Result<Solution, BuildRefusal> {
    let refuse = |kind| move |detail: String| BuildRefusal { kind, detail };
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    let (lo, hi) = (model.variables.iter())
        .flat_map(|v| v.lb.iter().copied().zip(v.ub.iter().copied()))
        .unzip::<f64, f64, Vec<_>, Vec<_>>();
    if lo.iter().chain(&hi).any(|v| v.abs() >= 1e20) {
        let detail = "a search by points needs finite bounds on every variable".to_string();
        return Err(refuse(RefusalKind::BadBox)(detail));
    }
    let integer: Vec<bool> = (model.variables.iter())
        .flat_map(|v| std::iter::repeat_n(v.var_type != VarType::Continuous, v.size))
        .collect();
    let mut check = PointCheck::new(model).map_err(refuse(RefusalKind::Function))?;
    let mut local = PounceLocal::new(model)
        .and_then(|l| l.with_options(&opts.local_options))
        .ok();
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let mut oracle = |x: &[f64]| {
        let broken = model.constraints.iter().map(|c| {
            let v = model.arena.evaluate(c.body, x) - c.rhs;
            match c.sense {
                ConstraintSense::Le => v.max(0.0),
                ConstraintSense::Ge => (-v).max(0.0),
                ConstraintSense::Eq => v.abs(),
            }
            .max(if v.is_nan() { f64::INFINITY } else { 0.0 })
        });
        let broken = broken.sum::<f64>();
        // What counts as feasible is the model's own check.
        let broken = match broken <= 1e-3 && check.check(x).is_ok() {
            true => 0.0,
            false => broken.max(1e-5),
        };
        (sign * model.arena.evaluate(model.objective, x), broken)
    };
    let mut calls = 0;
    let mut refine = |x: &[f64]| {
        let left = deadline.map_or(LOCAL_MAX, |d| d.saturating_duration_since(Instant::now()));
        let (mut l, mut u) = (lo.clone(), hi.clone());
        for j in (0..x.len()).filter(|&j| integer[j]) {
            (l[j], u[j]) = (x[j], x[j]);
        }
        calls += 1;
        local.as_mut()?.solve(
            x,
            &l,
            &u,
            discopt_core::clock::budget(left.min(LOCAL_MAX)).into(),
        )
    };
    let interrupted =
        || (opts.interrupt.as_ref()).is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed));
    let stop = || over(deadline) || interrupted();
    let start = (opts.start.as_deref()).filter(|x| {
        let inside = |(x, (l, u)): (&f64, (&f64, &f64))| x >= l && x <= u;
        x.len() == lo.len() && x.iter().zip(lo.iter().zip(&hi)).all(inside)
    });
    let (method, nodes, best) = match how {
        How::Direct(how) => {
            let mut search = Direct::new((&lo, &hi), &integer, how);
            if let Some(start) = start {
                search.offer(start, &mut oracle);
            }
            search.run(&mut oracle, &mut refine, &stop);
            (SolveMethod::Direct, search.evaluations, search.best)
        }
        How::Surrogate(how) => {
            let ends = (&lo[..], &hi[..]);
            let found =
                surrogate::search(ends, &integer, how, start, &mut oracle, &mut refine, &stop);
            (SolveMethod::Surrogate, found.evaluations, found.best)
        }
    };
    let best = best.and_then(|(_, x)| check.check(&x).ok());
    Ok(Solution {
        method,
        status: match (&best, interrupted(), over(deadline)) {
            (_, true, _) => SolveStatus::Interrupted,
            (_, _, true) => SolveStatus::TimeLimit,
            (Some(_), ..) => SolveStatus::Feasible,
            _ => SolveStatus::Unresolved,
        },
        objective: best.as_ref().map(|b| b.objective),
        solutions: usize::from(best.is_some()),
        x: best.map(|b| b.x),
        bound: None,
        nodes,
        rejected_points: 0,
        local_calls: calls,
        local_improvements: 0,
        local_iterations: 0,
        root_bound: None,
        root_at: None,
        infeasible_how: None,
        refuted: None,
        bound_contradicted: false,
        warning: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_error_leaves_the_solutions_before_it() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Integer, 0.0, 9.0).unwrap();
        m.set_objective(ObjectiveSense::Maximize, 2.0 * x).unwrap();
        let lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let sink = lines.clone();
        let log = crate::Log::new(move |line: &str| sink.lock().unwrap().push(line.into()));
        m.set_log(Some(log));
        for good in 0..3 {
            let mut calls = 0;
            let found = m.pool_by(5, |m| {
                calls += 1;
                match calls > good {
                    true => Err(ModelError::NoFiniteBound("a test".into())),
                    false => m.solve(),
                }
            });
            if good == 0 {
                assert!(matches!(found, Err(ModelError::NoFiniteBound(_))));
                continue;
            }

            let found = found.unwrap();
            let values: Vec<_> = found.iter().map(|o| o.objective).collect();
            let all = [Some(18.0), Some(16.0)];
            assert_eq!(values, [&all[..good], &[None]].concat());

            let last = &found[good];
            assert_eq!((last.status, last.bound), (SolveStatus::Unresolved, None));
            assert!(last.value(x).is_err());

            let said = format!("no more solutions after {good}: no finite bound for a test");
            assert!(lines.lock().unwrap().contains(&said));
            assert_eq!(m.solve().unwrap().objective, Some(18.0));
            assert!(m.multipliers(&found[0]).is_ok());
        }
    }
}
