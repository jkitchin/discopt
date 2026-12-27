//! Outcomes of the solver as a result of oximo.

use crate::solve::{Clock, Engine, Solved};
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

/// The result of `solved`, which `engine` found for `model`. `result` holds the parameters the
/// model was read with.
pub(crate) fn collect(
    model: &ModelCore,
    engine: &mut Engine,
    mut solved: Solved,
    mut result: SolverResult,
    opts: &DiscoptOptions,
    clock: Clock,
) -> Result<SolverResult, SolverError> {
    let mut notes: Vec<String> = solved.note.take().into_iter().collect();
    let outcomes = solved.outcomes.clone();
    let (problem, resident) = engine.model_of(&mut solved);
    let best = &outcomes[0];
    result.termination = termination(best);
    result.raw_status = Some(best.status.name().into());
    result.solver_name = Some(Discopt::NAME.into());
    for outcome in &outcomes {
        if outcome.objective.is_some() && outcome.status != SolveStatus::Unbounded {
            let (primal, objective) = point(model, resident, outcome, &result)?;
            result.add_solution(primal, Some(objective));
        }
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

/// The point of `outcome` with the value that oximo gives the objective there. The two agree,
/// or the model was not the same.
fn point(
    model: &ModelCore,
    resident: &Resident,
    outcome: &Outcome,
    result: &SolverResult,
) -> Result<(SolutionValues<VarId>, f64), SolverError> {
    let values = resident.vars.iter().map(|&v| outcome.value(v));
    let values: Vec<f64> = values.collect::<Result<_, _>>().map_err(backend)?;
    let own = outcome.objective.expect("the caller looked");
    let Some(e) = model.objective().as_ref().map(|o| o.expr) else {
        return Ok((SolutionValues::from_dense(values), 0.0));
    };
    let value = |values: &[f64]| {
        at(
            model,
            e,
            &SolutionValues::from_dense(values.to_vec()),
            result,
        )
    };
    let objective = value(&values)?;
    let agree = |v: f64, room: f64| (v - own).abs() <= 1e-6 + 1e-6 * own.abs() + room;
    if !agree(objective, 0.0) {
        // Near a pole or in the sine of a large number the last digit of a variable is worth
        // more than that, and the solver keeps digits that oximo rounds away.
        let mut room = 0.0;
        for k in 0..values.len() {
            for by in [-4.0 * f64::EPSILON, 4.0 * f64::EPSILON] {
                let mut near = values.clone();
                near[k] += by * near[k];
                let off = (value(&near)? - objective).abs();
                // Without a value the point is at the edge of the domain.
                room += if off.is_nan() { f64::INFINITY } else { off };
            }
        }
        if !agree(objective, room) {
            return Err(backend(format!(
                "the objective is {own} in the solver's model and {objective} in oximo's at the \
                 same point; please report this"
            )));
        }
    }
    Ok((SolutionValues::from_dense(values), objective))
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
/// solver, `|w| - t <= 0` or `|(2 w, 2 u - v)| - (2 u + v) <= 0`: `-force` times the row's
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
