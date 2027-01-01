//! An irreducible infeasible subsystem, by leaving parts out while the rest stays infeasible.

use crate::expression::Step;
use crate::solve::{Clock, Engine};
use crate::translate::Problem;
use crate::{backend, DiscoptOptions};
use discopt_solver::SolveStatus;
use oximo_core::{
    ConstraintId, Domain, IndicatorConstraintId, ModelCore, SocConstraintId, SosConstraintId, VarId,
};
use oximo_solver::{Iis, SolverError, VarBoundKind};
use std::time::Duration;

/// A part that can be left out.
#[derive(Clone, Copy)]
enum Member {
    Row(usize),
    Cone(usize),
    Set(usize),
    Indicator(usize),
    Bound(usize, VarBoundKind),
}

/// Least and most time for one solve, the most as a multiple of the first solve's time.
const PROBE: (Duration, u32) = (Duration::from_secs(10), 20);

pub(crate) fn compute(model: &ModelCore, opts: &DiscoptOptions) -> Result<Iis, SolverError> {
    let clock = Clock::new(opts);
    let mut whole = Problem::of(model)?;
    // Only whether there is a point matters.
    whole.objective = vec![Step::Number(0.0)];
    whole.columns.iter_mut().for_each(|c| c.start = None);
    let mut engine = Engine::default();
    let mut ask = |problem: &Problem, clock: Clock| -> Result<Option<bool>, SolverError> {
        let solved = engine.solve(problem.clone(), opts, clock, 1)?;
        let outcome = &solved.outcomes[0];
        Ok(match outcome.status {
            SolveStatus::Infeasible => Some(false),
            _ if outcome.objective.is_some() => Some(true),
            _ => None,
        })
    };
    match ask(&whole, clock)? {
        Some(false) => {}
        Some(true) => return Err(backend("the model has a solution, so there is no IIS")),
        None => return Err(backend("the model was not proven infeasible")),
    }
    let most = PROBE.0.max(clock.begun.elapsed() * PROBE.1);
    let probe = || Clock {
        limit: Some(clock.left().map_or(most, |left| left.min(most))),
        ..Clock::new(opts)
    };

    // Constraints go first: with fewer bounds the rest is harder to solve.
    let all = members(&whole);
    let mut open = all.as_slice();
    let mut size = open.len().div_ceil(2);
    let (mut rest, mut needed, mut unsure) = (whole, Vec::new(), 0);
    while !open.is_empty() {
        size = size.clamp(1, open.len());
        let (trial, others) = open.split_at(size);
        let mut less = rest.clone();
        trial.iter().for_each(|&m| remove(&mut less, m));
        let answer = match ask(&less, probe()) {
            // Without these a function leaves the part of its domain it is solved on.
            Err(SolverError::IncompatibleModel(_)) => Some(true),
            answer => answer?,
        };
        if answer == Some(false) {
            (rest, open) = (less, others);
            size *= 2;
        } else if size > 1 {
            size /= 2;
        } else {
            unsure += usize::from(answer.is_none());
            needed.push(trial[0]);
            open = others;
        }
    }
    let iis = named(&needed);
    if unsure > 0 {
        return Err(backend(format!(
            "{unsure} of these were not proven necessary in the time given, so the subsystem is \
             infeasible and may not be irreducible: {}",
            iis.report(model)
        )));
    }
    Ok(iis)
}

/// Everything that can be left out: active constraints, and the bounds that hold more than the
/// variable's domain does.
fn members(problem: &Problem) -> Vec<Member> {
    let places = |all: Vec<bool>| (0..all.len()).filter(move |&k| all[k]);
    let rows = places(problem.rows.iter().map(Option::is_some).collect());
    let cones = places(problem.cones.iter().map(Option::is_some).collect());
    let sets = places(problem.sets.iter().map(Option::is_some).collect());
    let indicators = places(problem.indicators.iter().map(Option::is_some).collect());
    let mut out: Vec<Member> = rows.map(Member::Row).collect();
    out.extend(cones.map(Member::Cone));
    out.extend(sets.map(Member::Set));
    out.extend(indicators.map(Member::Indicator));
    for (k, c) in problem.columns.iter().enumerate() {
        let (low, high) = match c.domain {
            Domain::Binary => (c.ends.0 > 0.0, c.ends.1 < 1.0),
            Domain::SemiContinuous { threshold } | Domain::SemiInteger { threshold } => {
                (c.ends.0 > threshold, c.ends.1 < f64::INFINITY)
            }
            _ => (c.ends.0 > f64::NEG_INFINITY, c.ends.1 < f64::INFINITY),
        };
        if low {
            out.push(Member::Bound(k, VarBoundKind::Lower));
        }
        if high {
            out.push(Member::Bound(k, VarBoundKind::Upper));
        }
    }
    out
}

fn remove(problem: &mut Problem, member: Member) {
    match member {
        Member::Row(k) => problem.rows[k] = None,
        Member::Cone(k) => problem.cones[k] = None,
        Member::Set(k) => problem.sets[k] = None,
        Member::Indicator(k) => problem.indicators[k] = None,
        Member::Bound(k, side) => {
            let c = &problem.columns[k];
            let ends = match side {
                VarBoundKind::Lower => (f64::NEG_INFINITY, c.ends.1),
                VarBoundKind::Upper => (c.ends.0, f64::INFINITY),
            };
            problem.columns[k] = c.with_ends(ends);
        }
    }
}

fn named(needed: &[Member]) -> Iis {
    let id = |k: usize| u32::try_from(k).expect("oximo's identifiers are u32");
    let mut out = Iis::default();
    for &member in needed {
        match member {
            Member::Row(k) => out.constraints.push(ConstraintId(id(k))),
            Member::Cone(k) => out.soc_constraints.push(SocConstraintId(id(k))),
            Member::Set(k) => out.sos_constraints.push(SosConstraintId(id(k))),
            Member::Indicator(k) => {
                out.indicator_constraints.push(IndicatorConstraintId(id(k)));
            }
            Member::Bound(k, side) => out.var_bounds.push((VarId(id(k)), side)),
        }
    }
    out
}
