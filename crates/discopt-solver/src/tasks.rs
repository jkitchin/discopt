//! What a [`Model`] can be asked besides one global solve: multipliers, constraints added
//! as they are needed, the best few solutions, a local solve, and why it is infeasible.

use crate::kept::Kept;
use crate::kept::Part;
use crate::linear;
use crate::logic::Lowered;
use crate::model::ConstrData;
use crate::{Constr, Expr, Model, ModelError, Outcome, PounceLocal, SolveStatus, Var};
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::first_point;
use discopt_core::expr::VarType;
use std::time::{Duration, Instant};

/// Time for the multipliers of a model without a time limit.
const MULTIPLIER_TIME: Duration = Duration::from_secs(60);
/// A row counts as cutting a point off when it misses by more than this, relative to its
/// side: the tolerance a point is accepted with.
const CUT_TOL: f64 = 1e-6;

/// The multipliers of a point, with every integer and choice fixed as it has them.
///
/// Each is the rate at which the best objective changes: a constraint's with its side, a
/// variable's with its bound. The signs are those of the objective as it was written,
/// minimised or maximised.
#[derive(Clone, Debug)]
pub struct Multipliers {
    model: u64,
    by_constraint: Vec<Option<f64>>,
    by_variable: Vec<Option<f64>>,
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

impl Model {
    /// The multipliers at the point of `at`, an outcome of this model as it is now.
    ///
    /// A linear model takes them from the LP that is left with the integers fixed, a
    /// nonlinear one from the local solver started at the point. Where they are not
    /// unique these are some of them.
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
        if at.model != self.id || at.edits != self.edits {
            return Err(ModelError::Outdated);
        }
        let (Some(values), Some(full)) = (&at.values, &at.full) else {
            return Err(ModelError::NoPoint);
        };
        let (mut base, places) = Kept::of(self, None).split();
        let logic = self.logic(&mut base.arena, &places)?;
        let lowered = Lowered::new(base, logic, None).map_err(ModelError::NoFiniteBound)?;
        // The point itself, with the choices the search made.
        let mut x: Vec<f64> = (places.columns.iter())
            .map(|&slot| values[slot].unwrap_or(0.0))
            .collect();
        x.extend(full.get(x.len()..).unwrap_or_default());
        let mut model = lowered.chosen(&x).ok_or(ModelError::NoPoint)?;
        for (v, &x) in model.variables.iter_mut().zip(&x) {
            if v.var_type != VarType::Continuous {
                v.var_type = VarType::Continuous;
                (v.lb[0], v.ub[0]) = (x.round(), x.round());
            }
        }
        let time = self.options.time_limit.unwrap_or(MULTIPLIER_TIME);
        let found = match linear::multipliers(&model, time) {
            Some(found) => found,
            None => {
                let refuse = |detail| {
                    let kind = RefusalKind::Function;
                    ModelError::Refused(BuildRefusal { kind, detail })
                };
                let mut local = PounceLocal::new(&model)
                    .and_then(|l| l.with_options(&self.options.local_options))
                    .map_err(refuse)?;
                local.multipliers(&x[..model.n_vars], &model, time)
            }
        };
        let (rows, reduced) = found.ok_or(ModelError::NoPoint)?;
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
        Ok(out)
    }

    /// Solve the model together with constraints that are only written where they are
    /// needed: `separate` is given the best point found and returns constraints
    /// `(lower, body, upper)` it breaks, or none if it keeps them all.
    ///
    /// Those it returns stay in the model, and the model is solved again until nothing is
    /// returned that the point breaks. So the answer is a global one for any model, at
    /// the price of a solve per round. A point that still breaks something when a limit
    /// is reached is not reported; the bound is valid all the same. `time_limit` and
    /// `max_nodes` hold for all rounds together.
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
            let mut broken = Ok(false);
            for (lower, body, upper) in separate(&found) {
                broken = found.evaluate(&body).and_then(|v| {
                    self.add_constraint(lower, body, upper)?;
                    let off = |by: f64, side: f64| by > CUT_TOL * side.abs().max(1.0);
                    let cut = v.is_nan() || off(lower - v, lower) || off(v - upper, upper);
                    Ok(cut || matches!(broken, Ok(true)))
                });
                if broken.is_err() {
                    break;
                }
            }
            match broken {
                Err(why) => break Err(why),
                Ok(false) => break Ok(found),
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
    /// An integer variable needs finite bounds, given or implied. The model is as before
    /// afterwards.
    pub fn solve_pool(&mut self, count: usize) -> Result<Vec<Outcome>, ModelError> {
        let first_added = self.constraints.len();
        let edits = self.edits;
        let mut out: Vec<Outcome> = Vec::new();
        let answer = loop {
            if out.len() == count {
                break Ok(());
            }
            match self.solve() {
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
        answer.map(|()| out)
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
        self.solve_by(|model, opts| {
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
        })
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
