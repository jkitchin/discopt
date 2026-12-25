//! Solve a nonconvex MINLP to a global certificate with no Python (#2610).
//!
//! The search, the relaxation and the check of every point live in
//! [`discopt_core::bnb::spatial_solve`]. This crate adds what they lack, a local NLP
//! solver ([`PounceLocal`]), and ties the two together in [`solve`]. [`Model`] is the
//! way to build a model in a program, and [`Function`] puts a function of your own in it.
//! With such a function a certificate is only as good as the range and the estimators you
//! give it; see [`Operator`].
//!
//! The crate builds for `wasm32-wasip1` as it does natively:
//! `cargo build --release --target wasm32-wasip1 -p discopt-solver`. A module has one
//! thread, so `threads` has no effect there and an interrupt flag can only be set from
//! the log callback. A panic aborts the module.
#![deny(missing_docs)]

mod kept;
mod lifted;
mod linear;
mod logic;
mod model;
mod nl;
mod pounce_local;

/// The README's example is a test.
#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct Readme;

pub use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
pub use discopt_core::bnb::spatial_solve::{Log, Solution, SolveMethod, SolveOptions, SolveStatus};
pub use discopt_core::expr::{ObjectiveSense, VarType};
pub use discopt_core::operator::{check as check_operator, Operator};
pub use model::{Constr, Expr, Function, Model, ModelError, OptionValue, Outcome, Var};
pub use nl::solve_nl;
pub use pounce_local::PounceLocal;

use discopt_core::bnb::convex_solve::solve_convex;
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{check_nesting, solve_spatial_with};
use discopt_core::clock;
use discopt_core::expr::ModelRepr;
use std::time::Instant;

/// Solve `model` to global optimality, or refuse it by name. A linear model goes to the
/// MILP engine and one proven convex to a MILP with tangent cuts
/// ([`discopt_core::bnb::convex_solve`]); any other to the spatial search. For both of
/// these POUNCE finds the feasible points.
///
/// A model with an [`Operator`] is refused if the solve found its answers to contradict
/// each other.
pub fn solve(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    let watching = clock::watch(opts.interrupt.clone());
    let mut answer = search(model, opts);
    if let Ok(s) = &mut answer {
        // The flag ends a search as a time limit does.
        if clock::raised() && matches!(s.status, SolveStatus::TimeLimit | SolveStatus::Unresolved) {
            s.status = SolveStatus::Interrupted;
        }
    }
    if let Err(why) = &answer {
        // Out of time before there was anything to search.
        if why.kind == RefusalKind::Deadline {
            answer = Ok(unstarted(model, opts));
        }
    }
    drop(watching);
    match discopt_core::operator::fault(model) {
        Some(detail) => Err(BuildRefusal {
            kind: RefusalKind::Operator,
            detail,
        }),
        None => answer,
    }
}

/// The answer when the time ran out first: the caller's start, if it is a point.
fn unstarted(model: &ModelRepr, opts: &SolveOptions) -> Solution {
    let given = opts.start.as_deref().and_then(|s| {
        let mut check = PointCheck::new(model).ok()?;
        check.check(s).ok()
    });
    Solution {
        method: SolveMethod::Spatial,
        status: if clock::raised() {
            SolveStatus::Interrupted
        } else {
            SolveStatus::TimeLimit
        },
        objective: given.as_ref().map(|p| p.objective),
        solutions: usize::from(given.is_some()),
        x: given.map(|p| p.x),
        bound: None,
        nodes: 0,
        rejected_points: 0,
        local_calls: 0,
        local_improvements: 0,
        local_iterations: 0,
    }
}

fn search(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    if let Some(answer) = linear::solve_linear(model, opts) {
        return answer;
    }
    check_nesting(model)?;
    let refusal = |kind| move |detail| BuildRefusal { kind, detail };
    let mut local = PounceLocal::new(model)
        .map_err(refusal(RefusalKind::Function))?
        .with_options(&opts.local_options)
        .map_err(refusal(RefusalKind::Option))?;
    let started = Instant::now();
    let Some(convex) = solve_convex(model, opts, Some(&mut local))? else {
        let rest = remaining(opts, started);
        return solve_spatial_with(model, &rest, Some(&mut local));
    };
    if convex.status != SolveStatus::Unresolved {
        return Ok(convex);
    }
    // Valid but open: the spatial search has the rest of the time, from there. It
    // covers fewer functions.
    let mut rest = remaining(opts, started);
    rest.start = convex.x.clone().or(rest.start);
    let Ok(mut spatial) = solve_spatial_with(model, &rest, Some(&mut local)) else {
        return Ok(convex);
    };
    let closed = matches!(
        spatial.status,
        SolveStatus::Optimal | SolveStatus::Infeasible
    );
    if !closed {
        spatial.bound = match (spatial.bound, convex.bound, model.objective_sense) {
            (Some(a), Some(b), ObjectiveSense::Minimize) => Some(a.max(b)),
            (Some(a), Some(b), ObjectiveSense::Maximize) => Some(a.min(b)),
            (a, b, _) => a.or(b),
        };
    }
    // The convex search's checked point is a point of this model, whatever the second
    // search says.
    if let (None, Some(x)) = (&spatial.x, &convex.x) {
        spatial.x = Some(x.clone());
        spatial.objective = convex.objective;
        if closed {
            spatial.status = SolveStatus::Unresolved;
            spatial.bound = convex.bound;
        }
    }
    spatial.nodes += convex.nodes;
    spatial.rejected_points += convex.rejected_points;
    spatial.local_calls += convex.local_calls;
    spatial.local_improvements += convex.local_improvements;
    // Its best point is counted again as the start of the second search.
    spatial.solutions += convex
        .solutions
        .saturating_sub(usize::from(convex.x.is_some()));
    Ok(spatial)
}

fn remaining(opts: &SolveOptions, started: Instant) -> SolveOptions {
    let left = |t: std::time::Duration| t.saturating_sub(started.elapsed());
    SolveOptions {
        time_limit: opts.time_limit.map(left),
        ..opts.clone()
    }
}
