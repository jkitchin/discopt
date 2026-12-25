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

mod boolean;
mod files;
mod kept;
mod lifted;
mod linear;
mod logic;
mod model;
mod nl;
mod poly;
mod pounce_local;
mod products;
mod rewrite;
mod tasks;

/// The README's example is a test.
#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct Readme;

pub use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
pub use discopt_core::bnb::spatial_solve::{Log, Solution, SolveMethod, SolveOptions, SolveStatus};
pub use discopt_core::expr::{ObjectiveSense, VarType};
pub use discopt_core::operator::{check as check_operator, Operator};
pub use files::ModelFile;
pub use model::{Constr, Expr, Function, Model, ModelError, OptionValue, Outcome, Var};
pub use nl::solve_nl;
pub use pounce_local::PounceLocal;
pub use tasks::{InfeasibleSubsystem, Multipliers};

use crate::rewrite::Rewritten;
use discopt_core::bnb::convex_solve::solve_convex;
use discopt_core::bnb::in_tree_presolve::one_per_scalar;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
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
    let expanded = one_per_scalar(model).transpose().map_err(|detail| {
        let kind = RefusalKind::Array;
        BuildRefusal { kind, detail }
    })?;
    let model = expanded.as_ref().unwrap_or(model);
    let folded = (check_nesting(model).is_err()).then(|| rewrite::chains_as_sums(model));
    let model = folded.as_ref().unwrap_or(model);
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
    let started = Instant::now();
    let first = match linear::solve_linear(model, opts) {
        Some(answer) => answer?,
        None => match special(model, opts, started) {
            Some(answer) => answer,
            None => return search_nonlinear(model, &remaining(opts, started)),
        },
    };
    if first.status != SolveStatus::Unresolved {
        return Ok(first);
    }
    // The LP engine could not decide. The others solve the model with POUNCE and an LP
    // of their own.
    let mut rest = remaining(opts, started);
    rest.start = first.x.clone().or(rest.start);
    let second = search_nonlinear(model, &rest);
    Ok(second.map_or(first.clone(), |s| combine(first, s, model.objective_sense)))
}

/// The nonlinear models with a method of their own: polynomials over 0/1 variables, and
/// products with such variables.
fn special(model: &ModelRepr, opts: &SolveOptions, started: Instant) -> Option<Solution> {
    if check_nesting(model).is_err() {
        return None; // refused by name in the search
    }
    if let Some(answer) = boolean::solve_boolean(model, opts) {
        return Some(answer);
    }
    let deadline = opts.time_limit.map(|t| started + t);
    let lowered = products::linearized(model, deadline)?;
    let mut inner = remaining(opts, started);
    inner.start = inner.start.map(|s| lowered.extend(s));
    let found = linear::solve_linear(lowered.model(), &inner)?.ok()?;
    let mut found = lowered.judge(found, opts, deadline);
    if found.x.is_none() && found.status != SolveStatus::Infeasible {
        // A MILP far larger than the model may find nothing where the point 0 will do.
        if let Some(p) = corner(model) {
            (found.x, found.objective) = (Some(p.x), Some(p.objective));
            found.solutions += 1;
        }
    }
    Some(found)
}

/// The point of the box nearest 0 or its upper corner, whichever is the better of those
/// that `model` accepts.
fn corner(model: &ModelRepr) -> Option<CheckedPoint> {
    let mut check = PointCheck::new(model).ok()?;
    let ends = || (model.variables.iter()).flat_map(|v| v.lb.iter().zip(&v.ub));
    let near: Vec<f64> = ends().map(|(&l, &u)| 0f64.max(l).min(u)).collect();
    let far = (ends().zip(&near))
        .map(|((_, &u), &x)| if u.is_finite() { u } else { x })
        .collect();
    let better = |a: &CheckedPoint, b: &CheckedPoint| match model.objective_sense {
        ObjectiveSense::Minimize => a.objective < b.objective,
        ObjectiveSense::Maximize => a.objective > b.objective,
    };
    ([near, far].iter())
        .filter_map(|x| check.check(x).ok())
        .reduce(|a, b| if better(&b, &a) { b } else { a })
}

fn search_nonlinear(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    search_as_is(model, opts, true)
}

/// The convex method if `model` is proven convex, else the spatial search, with `rewrite`
/// on the model as [`Rewritten`] writes it.
fn search_as_is(
    model: &ModelRepr,
    opts: &SolveOptions,
    rewrite: bool,
) -> Result<Solution, BuildRefusal> {
    check_nesting(model)?;
    let refusal = |kind| move |detail| BuildRefusal { kind, detail };
    let mut local = PounceLocal::new(model)
        .map_err(refusal(RefusalKind::Function))?
        .with_options(&opts.local_options)
        .map_err(refusal(RefusalKind::Option))?;
    let started = Instant::now();
    let Some(convex) = solve_convex(model, opts, Some(&mut local))? else {
        let rest = remaining(opts, started);
        if !rewrite {
            return solve_spatial_with(model, &rest, Some(&mut local));
        }
        let deadline = opts.time_limit.map(|t| started + t);
        let Some(other) = Rewritten::of(model, deadline) else {
            return solve_spatial_with(model, &rest, Some(&mut local));
        };
        // A number of the rewritten model may be too large for the search.
        if let Ok(found) = search_as_is(other.model(), &remaining(opts, started), false) {
            return Ok(other.judge(found, opts, deadline));
        }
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
    let Ok(spatial) = solve_spatial_with(model, &rest, Some(&mut local)) else {
        return Ok(convex);
    };
    Ok(combine(convex, spatial, model.objective_sense))
}

/// What an open search and the one that followed it, started from its point, say
/// together.
fn combine(first: Solution, mut second: Solution, sense: ObjectiveSense) -> Solution {
    let closed = matches!(
        second.status,
        SolveStatus::Optimal | SolveStatus::Infeasible
    );
    if !closed {
        second.bound = match (second.bound, first.bound, sense) {
            (Some(a), Some(b), ObjectiveSense::Minimize) => Some(a.max(b)),
            (Some(a), Some(b), ObjectiveSense::Maximize) => Some(a.min(b)),
            (a, b, _) => a.or(b),
        };
    }
    // The first search's checked point is a point of this model, whatever the second
    // says.
    if let (None, Some(x)) = (&second.x, &first.x) {
        second.x = Some(x.clone());
        second.objective = first.objective;
        if closed {
            second.status = SolveStatus::Unresolved;
            second.bound = first.bound;
        }
    }
    second.nodes += first.nodes;
    second.rejected_points += first.rejected_points;
    second.local_calls += first.local_calls;
    second.local_improvements += first.local_improvements;
    // Its best point is counted again as the start of the second search.
    second.solutions += first
        .solutions
        .saturating_sub(usize::from(first.x.is_some()));
    second
}

fn remaining(opts: &SolveOptions, started: Instant) -> SolveOptions {
    let left = |t: std::time::Duration| t.saturating_sub(started.elapsed());
    SolveOptions {
        time_limit: opts.time_limit.map(left),
        ..opts.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use discopt_core::expr::{
        BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprNode, IndexSpec, MathFunc, VarInfo,
    };

    /// `min x[0] + 2 x[1]` over `exp(x) >= [2, 3]`, `x` one variable of two entries.
    #[test]
    fn an_array_model_is_solved_row_by_row() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 2,
            shape: vec![2],
        });
        let entry = |arena: &mut ExprArena, i| {
            let index = IndexSpec::Scalar(i);
            arena.add(ExprNode::Index { base: x, index })
        };
        let (a, b) = (entry(&mut arena, 0), entry(&mut arena, 1));
        let two = arena.add(ExprNode::Constant(2.0));
        let binary = |op, left, right| ExprNode::BinaryOp { op, left, right };
        let b = arena.add(binary(BinOp::Mul, two, b));
        let objective = arena.add(binary(BinOp::Add, a, b));
        let (func, args) = (MathFunc::Exp, vec![x]);
        let exp = arena.add(ExprNode::FunctionCall { func, args });
        let least = arena.add(ExprNode::ConstantArray(vec![2.0, 3.0], vec![2]));
        let model = ModelRepr {
            objective,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: arena.add(binary(BinOp::Sub, exp, least)),
                sense: ConstraintSense::Ge,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 2,
                shape: vec![2],
                lb: vec![0.0; 2],
                ub: vec![4.0; 2],
            }],
            n_vars: 2,
            arena,
        };
        let s = solve(&model, &SolveOptions::default()).unwrap();
        assert_eq!(s.status, SolveStatus::Optimal);
        assert!((s.objective.unwrap() - (2f64.ln() + 2.0 * 3f64.ln())).abs() < 1e-3);
        assert_eq!(s.x.unwrap().len(), 2);
    }

    fn answer(status: SolveStatus, objective: Option<f64>, bound: Option<f64>) -> Solution {
        Solution {
            method: SolveMethod::Linear,
            status,
            x: objective.map(|v| vec![v]),
            objective,
            bound,
            nodes: 1,
            rejected_points: 0,
            local_calls: 0,
            local_improvements: 0,
            local_iterations: 0,
            solutions: usize::from(objective.is_some()),
        }
    }

    #[test]
    fn a_second_search_adds_to_the_first() {
        use SolveStatus::*;
        let run = |a, b| combine(a, b, ObjectiveSense::Minimize);
        // It closes what the first left open.
        let s = run(
            answer(Unresolved, Some(3.0), Some(1.0)),
            answer(Optimal, Some(2.0), Some(2.0)),
        );
        assert_eq!(
            (s.status, s.objective, s.bound),
            (Optimal, Some(2.0), Some(2.0))
        );
        assert_eq!((s.nodes, s.solutions), (2, 1));
        // The better bound stands.
        let s = run(
            answer(Unresolved, None, Some(1.0)),
            answer(TimeLimit, None, Some(0.0)),
        );
        assert_eq!((s.status, s.bound), (TimeLimit, Some(1.0)));
        // A checked point is not argued away.
        let s = run(
            answer(Unresolved, Some(3.0), Some(1.0)),
            answer(Infeasible, None, None),
        );
        assert_eq!(
            (s.status, s.objective, s.bound),
            (Unresolved, Some(3.0), Some(1.0))
        );
    }
}
