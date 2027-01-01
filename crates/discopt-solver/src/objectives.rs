//! Several objectives, taken in the order of their priorities (#3020).

use crate::kept::Part;
use crate::{Constr, Expr, Model, ModelError, ObjectiveSense, Outcome, SolveStatus};
use discopt_core::clock::Instant;
use std::cmp::Reverse;

/// The room that an objective at its best value is given where a proof fails without it, as a
/// share of the value, or of 1 if that is less. A point may miss any constraint by as much.
const ROOM: f64 = 1e-6;

/// One of several objectives, for [`Model::solve_objectives`].
#[derive(Clone, Debug)]
pub struct Objective {
    body: Expr,
    weight: f64,
    priority: i32,
    tolerance: (f64, f64),
}

impl Objective {
    /// `body` with weight 1, priority 0 and no tolerance.
    pub fn new(body: impl Into<Expr>) -> Self {
        Objective {
            body: body.into(),
            weight: 1.0,
            priority: 0,
            tolerance: (0.0, 0.0),
        }
    }

    /// The factor of this one in the sum with those of the same priority. A negative one turns
    /// its sense around.
    pub fn weight(self, weight: f64) -> Self {
        Objective { weight, ..self }
    }

    /// The largest priority goes first.
    pub fn priority(self, priority: i32) -> Self {
        Objective { priority, ..self }
    }

    /// How much worse than its best value those of lower priority may make this one: by no more
    /// than `absolute`, and by no more than the share `relative` of the value. One that is
    /// infinite does not count.
    pub fn tolerance(self, absolute: f64, relative: f64) -> Self {
        Objective {
            tolerance: (absolute, relative),
            ..self
        }
    }
}

impl Model {
    /// Solve for several objectives, linear or not, in place of the one of the model. The one
    /// with the largest priority is solved first, and then each next one among the points that
    /// keep those before it at their best values, up to their tolerances. Those with the same
    /// priority are one objective, the sum of each times its weight, with the least of their
    /// tolerances.
    ///
    /// There is an outcome per priority, in that order; the last one has the solution, and
    /// [`Outcome::evaluate`] gives the value of each objective there. The list ends early at the
    /// first solve that is not `Optimal`; that outcome is its last entry.
    ///
    /// Without a tolerance a nonlinear objective leaves a set without an inside, and a point
    /// that is in it up to the tolerance of a constraint can be better than any that is exactly
    /// in it. A solve that ends without a proof there is repeated with the objectives before it
    /// allowed to be worse by a millionth of their values, or of 1 if that is more.
    ///
    /// The model is as before afterwards. The option `time_limit` holds for all of the solves
    /// together, `max_nodes` for each.
    ///
    /// ```
    /// use discopt_solver::{Model, Objective, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, 0.0, 10.0)?;
    /// let y = m.add_var(VarType::Continuous, 0.0, 10.0)?;
    /// m.add_constraint(10.0, x + y, f64::INFINITY)?;
    /// let cost = Objective::new(x + 2.0 * y).priority(2).tolerance(3.0, f64::INFINITY);
    /// let load = Objective::new(x).priority(1);
    /// let found = m.solve_objectives(ObjectiveSense::Minimize, &[load, cost])?;
    /// assert_eq!(found[0].objective, Some(10.0)); // x = 10, y = 0
    /// assert_eq!(found[1].objective, Some(7.0)); // y = 3, for a cost of 13
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn solve_objectives(
        &mut self,
        sense: ObjectiveSense,
        objectives: &[Objective],
    ) -> Result<Vec<Outcome>, ModelError> {
        for o in objectives {
            let (absolute, relative) = o.tolerance;
            let numbers = [o.weight, absolute, relative];
            if !o.weight.is_finite() || !(absolute >= 0.0 && relative >= 0.0) {
                return Err(ModelError::BadNumber(format!(
                    "{numbers:?} of an objective"
                )));
            }
        }
        let mut order: Vec<&Objective> = objectives.iter().collect();
        order.sort_by_key(|o| Reverse(o.priority));
        let levels = order.chunk_by(|a, b| a.priority == b.priority);
        let levels = levels.map(|level| {
            let body: Expr = match level {
                [one] if one.weight == 1.0 => one.body.clone(),
                _ => level.iter().map(|o| o.weight * o.body.clone()).sum(),
            };
            let least = |of: fn(&Objective) -> f64| {
                let all = level.iter().map(|o| of(o));
                all.fold(f64::INFINITY, f64::min)
            };
            (body, least(|o| o.tolerance.0), least(|o| o.tolerance.1))
        });
        let levels: Vec<(Expr, f64, f64)> = levels.collect();

        let first_added = self.constraints.len();
        let (objective, own_sense) = (self.objective.clone(), self.sense);
        let (start, time) = (self.start.clone(), self.options.time_limit);
        let answer = self.in_turn(sense, &levels);
        for slot in first_added..self.constraints.len() {
            self.constraints[slot] = None;
            self.touch(Part::Constraint(slot));
        }
        self.replace_objective(own_sense, objective);
        (self.start, self.options.time_limit) = (start, time);
        answer
    }

    /// The solves of [`Self::solve_objectives`]: `levels` are bodies with their tolerances.
    fn in_turn(
        &mut self,
        sense: ObjectiveSense,
        levels: &[(Expr, f64, f64)],
    ) -> Result<Vec<Outcome>, ModelError> {
        let begun = Instant::now();
        let time = self.options.time_limit;
        let mut out: Vec<Outcome> = Vec::new();
        // The levels held so far: their best values and what they may lose.
        let mut held: Vec<(Constr, f64, f64)> = Vec::new();
        let sides = |best: f64, give: f64| match sense {
            ObjectiveSense::Minimize => (f64::NEG_INFINITY, best + give),
            ObjectiveSense::Maximize => (best - give, f64::INFINITY),
        };
        for (k, (body, absolute, relative)) in levels.iter().enumerate() {
            self.set_objective(sense, body.clone())?;
            self.options.time_limit = time.map(|t| t.saturating_sub(begun.elapsed()));
            let mut found = self.solve()?;
            if found.status == SolveStatus::Unresolved {
                let mut wider = false;
                for (row, best, give) in &mut held {
                    let room = ROOM * best.abs().max(1.0);
                    if *give < room {
                        (*give, wider) = (room, true);
                        let (lower, upper) = sides(*best, room);
                        self.set_sides(*row, lower, upper)?;
                    }
                }
                let left = time.map(|t| t.saturating_sub(begun.elapsed()));
                if wider && left.is_none_or(|t| !t.is_zero()) {
                    self.options.time_limit = left;
                    let again = self.solve()?;
                    let (nodes, time) = (found.nodes + again.nodes, found.time + again.time);
                    // One without a point says less than the first, unless it is a proof.
                    if again.values.is_some() || again.status != SolveStatus::Unresolved {
                        found = again;
                    }
                    (found.nodes, found.time) = (nodes, time);
                }
            }
            let best = (found.objective).filter(|_| found.status == SolveStatus::Optimal);
            let values = found.values.clone();
            out.push(found);
            let (Some(best), Some(values)) = (best, values) else {
                break;
            };
            if k + 1 == levels.len() {
                break;
            }
            let give = absolute.min(match relative.is_finite() {
                true => relative * best.abs(),
                false => f64::INFINITY,
            });
            if give.is_finite() {
                let (lower, upper) = sides(best, give);
                held.push((self.add_constraint(lower, body.clone(), upper)?, best, give));
            }
            let known = values.into_iter().enumerate();
            self.start = known.filter_map(|(slot, v)| Some((slot, v?))).collect();
        }
        Ok(out)
    }
}
