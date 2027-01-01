//! Outcomes of the solver as a result of oximo.

use crate::expression::rounding;
use crate::solve::{Clock, Engine};
use crate::translate::{Problem, Resident};
use crate::{backend, Discopt, DiscoptOptions};
use discopt_solver::{ModelError, Outcome, SolveStatus};
use oximo_core::{ConstraintId, ModelCore, SocConstraintId, SocHead, VarId};
use oximo_expr::{evaluate, ExprId, WithParameters};
use oximo_solver::reconstruct::{finalize_result, require_active_dual_evidence};
use oximo_solver::{
    DualStatus, PrimalStatus, SolutionValues, SolverError, SolverResult, TerminationStatus,
};

/// Below this a norm has no direction.
const APEX: f64 = 1e-9;

/// The result of `outcomes`, which `engine` found for `model`. `result` holds the parameters the
/// model was read with.
pub(crate) fn collect(
    model: &ModelCore,
    engine: &mut Engine,
    outcomes: Vec<Outcome>,
    mut result: SolverResult,
    opts: &DiscoptOptions,
    clock: Clock,
) -> Result<SolverResult, SolverError> {
    use TerminationStatus as T;
    let mut notes: Vec<String> = Vec::new();
    let (problem, resident) = engine.last();
    let best = &outcomes[0];
    notes.extend(best.warning.map(String::from));
    result.termination = termination(best);
    result.raw_status = Some(best.status.name().into());
    result.solver_name = Some(Discopt::NAME.into());
    for outcome in &outcomes {
        if outcome.objective.is_some() && outcome.status != SolveStatus::Unbounded {
            let (primal, objective, moved) = point(model, resident, outcome, &result)?;
            let bound = outcome
                .bound
                .filter(|_| moved && result.result_count() == 0);
            // The solver proved this point optimal by its own value.
            if let (Some(b), T::Optimal) = (bound, &result.termination) {
                let (absolute, relative) = opts.gaps();
                if (objective - b).abs() > absolute.max(relative * objective.abs().max(b.abs())) {
                    result.termination = T::Feasible;
                    let own = outcome.objective.unwrap_or(f64::NAN);
                    notes.push(format!(
                        "optimal by the solver's own value of the objective, {own}; at the same \
                         point oximo's is {objective}, by rounding inside it, and that is not \
                         within the gap of the bound"
                    ));
                }
            }
            result.add_solution(primal, Some(objective));
        }
    }
    let end = outcomes.last().expect("at least one").status;
    if outcomes.len() > 1 && !matches!(end, SolveStatus::Optimal | SolveStatus::Infeasible) {
        notes.push(format!(
            "there may be more or better solutions after the first {}: the next solve ended as {}",
            outcomes.len() - 1,
            end.name()
        ));
    }

    result.primal_status = PrimalStatus::infer(&result.termination, result.result_count() > 0);
    result.best_bound = best.bound.filter(|b| b.is_finite()).map(|b| {
        // The objective is evaluated here, and may differ from the solver's in the last digit.
        match (result.objective(), problem.maximize) {
            (Some(v), true) => b.max(v),
            (Some(v), false) => b.min(v),
            _ => b,
        }
    });
    result.gap = result.objective().zip(result.best_bound).map(|(v, b)| {
        let scale = v.abs().max(b.abs());
        if v == b {
            0.0
        } else {
            (v - b).abs() / scale
        }
    });
    result.node_count = Some(outcomes.iter().map(|o| o.nodes as u64).sum());
    result.iterations = outcomes.iter().map(|o| o.nlp_iterations as u64).sum();
    if opts.duals.unwrap_or(!problem.has_choices()) && result.has_solution() {
        if clock.left().is_some_and(|t| t.is_zero()) {
            notes.push("no duals: the time is over".into());
        } else {
            let seconds = clock.left().map_or(f64::INFINITY, |t| t.as_secs_f64());
            let set = resident.native.set_option("time_limit", seconds);
            set.map_err(backend)?;
            match add_duals(model, problem, resident, best, &mut result) {
                Err(why) => notes.push(format!("no duals: {why}")),
                Ok(()) if problem.has_choices() => {
                    notes.push("the duals are those with every choice fixed".into());
                }
                Ok(()) => {}
            }
        }
    }
    if !notes.is_empty() {
        let own = result.raw_log.take();
        notes.extend(own);
        result.raw_log = Some(notes.join("\n"));
    }
    result.solve_time = clock.begun.elapsed();
    Ok(finalize_result(result, model, problem.columns.len()))
}

fn termination(outcome: &Outcome) -> TerminationStatus {
    use TerminationStatus as T;
    match outcome.status {
        SolveStatus::Optimal => T::Optimal,
        SolveStatus::Infeasible => T::Infeasible,
        SolveStatus::Unbounded => T::Unbounded,
        SolveStatus::InfeasibleOrUnbounded => T::InfeasibleOrUnbounded,
        SolveStatus::TimeLimit => T::TimeLimit,
        SolveStatus::NodeLimit => T::NodeLimit,
        SolveStatus::Interrupted => T::Interrupted,
        SolveStatus::Feasible => T::Feasible,
        SolveStatus::Unresolved if outcome.objective.is_some() => T::Feasible,
        SolveStatus::Unresolved => T::Other(outcome.status.name().into()),
    }
}

/// The point of `outcome` with the value that oximo gives the objective there, and whether that is
/// the solver's only up to what rounding does on the way to it. Where the two differ by more, the
/// model was not the same.
fn point(
    model: &ModelCore,
    resident: &Resident,
    outcome: &Outcome,
    result: &SolverResult,
) -> Result<(SolutionValues<VarId>, f64, bool), SolverError> {
    let values = resident.vars.iter().map(|&v| outcome.value(v));
    let values: Vec<f64> = values.collect::<Result<_, _>>().map_err(backend)?;
    let own = outcome.objective.expect("the caller looked");
    let Some(e) = model.objective().as_ref().map(|o| o.expr) else {
        return Ok((SolutionValues::from_dense(values), 0.0, false));
    };
    let primal = SolutionValues::from_dense(values);
    let context = WithParameters::new(&primal, &result.parameters);
    let arena = model.arena();
    let objective = evaluate(&arena, e, &context).map_err(backend)?;
    let near = |room: f64| (objective - own).abs() <= 1e-6 + 1e-6 * own.abs() + room;
    let moved = !near(0.0);
    let room = match moved {
        true => rounding(&arena, e, &context).map_err(backend)?,
        false => 0.0,
    };
    // Not a number is near nothing, and there the room is infinite.
    if room < f64::INFINITY && !near(room) {
        return Err(backend(format!(
            "the objective is {own} in the solver's model and {objective} in oximo's at the same \
             point; please report this"
        )));
    }
    // Where a part of it is too large or small for a number, as `log(normcdf(-40))`, oximo has
    // no value and the solver may.
    let (objective, moved) = match objective.is_finite() {
        true => (objective, moved),
        false => (own, false),
    };
    drop(arena);
    Ok((primal, objective, moved))
}

fn at(
    model: &ModelCore,
    e: ExprId,
    primal: &SolutionValues<VarId>,
    result: &SolverResult,
) -> Result<f64, SolverError> {
    let context = WithParameters::new(primal, &result.parameters);
    evaluate(&model.arena(), e, &context).map_err(backend)
}

fn add_duals(
    model: &ModelCore,
    problem: &Problem,
    resident: &Resident,
    best: &Outcome,
    result: &mut SolverResult,
) -> Result<(), String> {
    let found = resident.native.multipliers(best).map_err(|why| match why {
        ModelError::NoPoint => "no multipliers were found for the solution".to_string(),
        other => other.to_string(),
    })?;
    let said = |why: ModelError| why.to_string();
    let mut dual = SolutionValues::default();
    let mut active = Vec::new();
    for (k, row) in problem.rows.iter().enumerate() {
        if row.is_none() {
            continue;
        }
        let id = ConstraintId(u32::try_from(k).expect("oximo's identifiers are u32"));
        // A row without sides holds nothing.
        let value = match resident.rows[k] {
            Some(c) => found.dual(c).map_err(said)?,
            None => 0.0,
        };
        dual.insert(id, value);
        active.push(id);
    }
    let mut reduced = Vec::with_capacity(resident.vars.len());
    for &v in &resident.vars {
        reduced.push(found.reduced_cost(v).map_err(said)?);
    }
    if !reduced
        .iter()
        .copied()
        .chain(dual.values())
        .all(f64::is_finite)
    {
        return Err("a multiplier is not finite".into());
    }
    let cones = model.soc_constraints();
    for (k, made) in resident.cones.iter().enumerate() {
        let Some(made) = *made else { continue };
        let force = found.dual(made).map_err(said)?.abs();
        let of = |e: ExprId| at(model, e, result.primal().expect("a point"), result);
        let text = |why: SolverError| why.to_string();
        let terms: Vec<f64> = (cones[k].terms().iter())
            .map(|&t| of(t))
            .collect::<Result<_, _>>()
            .map_err(text)?;
        let head = cones[k].head().try_map(of).map_err(text)?;
        let id = SocConstraintId(u32::try_from(k).expect("oximo's identifiers are u32"));
        // At the apex there is no telling; oximo then has no entry for the cone.
        if let Some(z) = cone_dual(&head, &terms, force) {
            result.soc_dual.insert(id, &z);
        }
    }
    result.dual = dual;
    result.reduced_costs = SolutionValues::from_dense(reduced);
    result.dual_status = DualStatus::FeasiblePoint;
    require_active_dual_evidence(result, active, &cones);
    Ok(())
}

/// The dual vector of a cone from the multiplier `force` of the row that says it to the
/// solver, `|w| - t <= 0` or `|(2 w, 2 u - v)| - (2 u + v) <= 0`
/// ([`add_rotated_norm`](discopt_solver::Model::add_rotated_norm)): `-force` times the row's
/// gradient in the cone's components. The gradient has no value where the norm is 0.
fn cone_dual(head: &SocHead<f64>, terms: &[f64], force: f64) -> Option<Vec<f64>> {
    let (scale, last, size) = match *head {
        SocHead::Standard(t) => (1.0, 0.0, t.abs()),
        SocHead::Rotated(u, v) => (2.0, 2.0 * u - v, 2.0 * u + v),
    };
    let norm = terms.iter().fold(last, |r, w| r.hypot(scale * w));
    let heads = match head {
        SocHead::Standard(_) => 1,
        SocHead::Rotated(..) => 2,
    };
    if force <= APEX {
        return Some(vec![0.0; heads + terms.len()]);
    }
    if norm <= APEX * size.max(1.0) {
        return None;
    }
    let mut z = match head {
        SocHead::Standard(_) => vec![force],
        SocHead::Rotated(..) => {
            let last = last / norm;
            vec![2.0 * force * (1.0 - last), force * (1.0 + last)]
        }
    };
    z.extend(terms.iter().map(|w| -force * scale * scale * w / norm));
    Some(z)
}
