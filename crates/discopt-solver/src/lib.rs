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

mod again;
mod arrays;
mod benders;
mod blocks;
mod boolean;
mod case_search;
mod cases;
mod certificate;
mod columns;
mod complementarity;
mod conditions;
mod cones;
mod curves;
mod cut_proofs;
mod cuts;
#[cfg(test)]
mod cuts_tests;
#[cfg(test)]
mod debug_tests;
mod direct;
mod disjunct;
mod dyadic;
mod eliminate;
mod ends;
mod exact_sums;
#[cfg(test)]
mod extra_tests;
mod falls;
#[cfg(test)]
mod far_tests;
mod files;
mod first_order;
mod flips;
mod forms;
mod formula;
mod geometric;
mod growth;
mod interchange;
mod kept;
mod kinks;
mod knapsack;
mod level;
mod lifted;
mod linear;
mod linked;
mod logic;
mod logic_oa;
mod lots;
mod lp_answer;
mod matrix;
mod model;
mod moments;
mod moves;
mod nl;
mod nodes;
#[cfg(test)]
mod nodes_tests;
mod objectives;
mod once;
mod one_sided;
mod outer;
mod outer_point;
mod pairs;
mod pieces;
mod piecewise;
mod polar;
mod poly;
mod pounce_local;
mod presolved;
mod pricing;
mod products;
mod program;
mod ranging;
mod ratios;
mod reach;
mod relaxation;
mod rewrite;
mod routes;
mod running;
mod scale;
mod second_order;
mod separate;
mod shares;
mod shrink;
mod spins;
mod stages;
mod structure;
mod surrogate;
mod switched;
mod symmetry;
mod tableau;
mod tables;
mod tasks;
mod thin;
mod through;
mod timestep;
mod twins;
mod valid;
mod verdict;
#[cfg(test)]
mod verdict_tests;

/// The README's example is a test.
#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct Readme;

pub mod cli;
pub mod debug;

pub use arrays::Array;
pub use case_search::ChoiceOptions;
pub use cuts::{cut_at_nodes, CutNode, CutReport, CutsAtNodes, Excluded, OnCut};
pub use direct::DirectOptions;
pub use discopt_core::bnb::outer_approx::{OaCuts, OaOptions, OaStart, OaStep};
pub use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
pub use discopt_core::bnb::spatial_solve::{
    FirstPoint, Log, PointFinder, PointJudge, PointVerdict, Solution, SolveMethod, SolveOptions,
    SolveStatus, Standing,
};
pub use discopt_core::expr::{ObjectiveSense, VarType};
pub use discopt_core::operator::{check as check_operator, Operator};
pub use files::ModelFile;
pub use formula::Formula;
pub use geometric::solve_geometric;
pub use linear::{solve_lp, Vertex};
pub use lp_answer::{Basis, BasisStatus, DualRay, LpAnswer, PrimalRay};
pub use matrix::{Compressed, ModelArrays};
pub use model::{Case, Constr, Expr, Function, Model, ModelError, OptionValue, Outcome, Var};
pub use nl::solve_nl;
pub use nodes::{watch_nodes, NodeDone, Watching};
pub use objectives::Objective;
pub use once::{solve_convex_once, OnePoint};
pub use outer::{OaAnswer, OaEvent};
pub use outer_point::OaPointOptions;
pub use pieces::PieceOptions;
pub use piecewise::Piecewise;
pub use poly::plainly_nonconvex;
pub use pounce_local::{Duals, LocalRun, PounceLocal};
pub use presolved::PresolvedModel;
pub use pricing::{
    BlockPricer, BlockRow, DantzigWolfeOptions, PricingAnswer, PricingBlock, PricingOracle,
    PricingProblem, Restriction, Stabilization,
};
pub use ranging::{Range, RangeEnd, Ranging};
pub use relaxation::{solve_relaxation, RelaxationOptions};
pub use routes::RouteOracle;
pub use separate::{Point, Rows, Separator};
pub use structure::Structure;
pub use surrogate::{Surrogate, SurrogateOptions};
pub use tableau::{Member, Tableau};
pub use tasks::{InfeasibleSubsystem, Moved, Multipliers, Sensitivity};
pub use verdict::{solve_judged, Caller, Judge, JudgedAnswer, OnNode, Row, SoFar, Verdict};

use crate::eliminate::Shrunk;
use crate::exact_sums::{exact_sums, with_columns};
use crate::logic::{Lowered, Writer};
use crate::rewrite::Rewritten;
use crate::shrink::Small;
use discopt_core::bnb::convex_solve::{is_convex_with, is_empty, prove_convex_with, ProvenConvex};
use discopt_core::bnb::in_tree_presolve::one_per_scalar;
use discopt_core::bnb::outer_approx::{OaHook, OaRound};
use discopt_core::bnb::pattern_bounds::{self, PatternBounds};
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::root_cuts;
use discopt_core::bnb::search_memory::SearchMemory;
use discopt_core::bnb::spatial_solve::LocalSolver as _;
use discopt_core::bnb::spatial_solve::{
    box_centre, check_nesting, first_point, root_box, solve_spatial_with,
};
use discopt_core::bnb::vertex_cuts::Product;
use discopt_core::clock;
use discopt_core::clock::Instant;
use discopt_core::debug::{first, stands_as_it_is, stands_for, within, Columns, Stands};
use discopt_core::expr::{ConstraintSense, ExprNode, ModelRepr, VarInfo};
use std::sync::Arc;
use std::time::Duration;

/// Parts of a solve that a debugger knows by name.
pub(crate) const A_POINT: &str = "a point of the linear rows";
pub(crate) const FIRST_POINT: &str = "a first point";
pub(crate) const NO_END: &str = "directions without an end";
pub(crate) const IN_LOGS: &str = "in the logarithms of the variables";
/// Most time for each of two forms of a model before the choice between them, and the share of
/// the time and of `max_nodes` that it is.
const RACE_MAX: Duration = Duration::from_secs(5);
const RACE_SHARE: usize = 10;
/// Most time for a point to fall back on ([`some_point`]), with a twentieth of the whole.
const SPARE_MAX: Duration = Duration::from_secs(1);
/// The part, one in so many, of the nodes of the first search that its tree gets to go on from
/// a point moved onto its rows ([`again_from`]), beside [`AGAIN_NODES`].
const RESUMED_SHARE: usize = 4;
/// Nodes for a search from a point moved onto its rows ([`again_from`]), beside twice those of
/// the search before. On 300 models with a row like `x^2 <= 0`, at gaps of 1e-4, 2e-5 and 1e-6,
/// a search that closed the gap took 14 at most (`docs/dev/performance-plan.md`, section 301).
const AGAIN_NODES: usize = 100;
/// Most time for a first point before the convex method, with a quarter of the whole.
const FIRST_MAX: Duration = Duration::from_secs(10);

/// Solve `model` to global optimality, or refuse it by name. A linear model goes to the
/// MILP engine and one proven convex to a MILP with tangent cuts
/// ([`discopt_core::bnb::convex_solve`]); any other to the spatial search. For both of
/// these POUNCE finds the feasible points.
///
/// A model with an [`Operator`] is refused if the solve found its answers to contradict
/// each other.
pub fn solve(whole: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    let _scope = opts.scope();
    let started = Instant::now();
    let expanded = one_per_scalar(whole).transpose().map_err(|detail| {
        let kind = RefusalKind::Array;
        BuildRefusal { kind, detail }
    })?;
    let model = expanded.as_ref().unwrap_or(whole);
    let folded = (check_nesting(model).is_err()).then(|| rewrite::chains_as_sums(model));
    let model = folded.as_ref().unwrap_or(model);
    let fitted = forms::by_range(model)?;
    if forms::has_angle(model) {
        let Some(fitted) = &fitted else {
            // The bounds and rows leave no point, as this search finds before it reads a function.
            return solve_spatial_with(model, &remaining(opts, started), None);
        };
        let _form = stands_as_it_is(fitted, whole);
        let mut found = solve(fitted, &remaining(opts, started))?;
        of_angles(&mut found, model, opts);
        return Ok(found);
    }
    let model = fitted.as_ref().unwrap_or(model);
    let _written_out = stands_as_it_is(model, whole);
    let summed = exact_sums(model);
    if let Some((own, numbers)) = summed.inexact.then(|| with_columns(model)).flatten() {
        let _part = within("rounded numbers as columns");
        let _form = stands_as_it_is(&own, model);
        let mut found = solve(&own, &with_numbers(&numbers, remaining(opts, started)))?;
        found.x.iter_mut().for_each(|x| x.truncate(model.n_vars));
        return Ok(found);
    }
    let given = model;
    let model = summed.model.as_ref().unwrap_or(model);
    let _form = stands_for_given(model, given, &summed);
    let watching = clock::watch(opts.interrupt.clone());
    let mut own = with_numbers(&vec![0.0; summed.added], remaining(opts, started));
    // A substitution adds factors up in floating point, which is what this model is not for.
    own.extra.shrink &= !summed.loose && summed.off == 0.0;
    let mut answer = search(model, &own);
    if let Ok(s) = &mut answer {
        // Without a branch the bound is the one of the root, whichever method found it.
        if s.nodes == 0 && s.root_bound.is_none() && s.status != SolveStatus::Unbounded {
            (s.root_bound, s.root_at) = (s.bound, s.bound.map(|_| Instant::now()));
        }
        as_given(s, given, &summed, opts);
    }
    if let Ok(s) = &mut answer {
        // The flag ends a search as a time limit does.
        if clock::raised() && matches!(s.status, SolveStatus::TimeLimit | SolveStatus::Unresolved) {
            s.status = SolveStatus::Interrupted;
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

/// Whether `model` is another one with each factor of a variable rounded to a floating-point
/// number, as `1e16 x + x` is with an integer `x`. [`solve`] allows for that; a method that
/// adds up like terms and does not has proven nothing of the model as given.
pub fn is_rounded(model: &ModelRepr) -> bool {
    let expanded = one_per_scalar(model).and_then(Result::ok);
    let model = expanded.as_ref().unwrap_or(model);
    let folded = (check_nesting(model).is_err()).then(|| rewrite::chains_as_sums(model));
    let summed = exact_sums(folded.as_ref().unwrap_or(model));
    summed.loose || summed.off > 0.0
}

/// Solve `model` by the convex method alone, or `Ok(None)` if that is not the method for it:
/// it is not proven convex within `prove_time`, as it stands or as [`Rewritten`] writes it,
/// or it is linear, or [`solve`] has an exact method for it (products with 0/1 variables).
///
/// It is for a caller with a method of its own for every other model: nothing is spent on
/// one but the proof, and a look for a direction along which the objective has no end: such a
/// model is [`SolveStatus::Unbounded`], convex or not. An answer that is not final
/// ([`SolveStatus::Unresolved`]) is handed back too, with its valid bound, and no other method is
/// tried.
pub fn solve_if_convex(
    model: &ModelRepr,
    opts: &SolveOptions,
    prove_time: Option<Duration>,
) -> Result<Option<Solution>, BuildRefusal> {
    convex_only(model, opts, prove_time, None)
}

/// [`solve_if_convex`], or with `how` outer approximation, which takes the models with
/// another exact method too.
fn convex_only(
    whole: &ModelRepr,
    opts: &SolveOptions,
    prove_time: Option<Duration>,
    how: Option<(&OaOptions, Option<&mut OaHook>)>,
) -> Result<Option<Solution>, BuildRefusal> {
    let _scope = opts.scope();
    let started = Instant::now();
    let expanded = one_per_scalar(whole).transpose().map_err(|detail| {
        let kind = RefusalKind::Array;
        BuildRefusal { kind, detail }
    })?;
    let model = expanded.as_ref().unwrap_or(whole);
    let folded = (check_nesting(model).is_err()).then(|| rewrite::chains_as_sums(model));
    let model = folded.as_ref().unwrap_or(model);
    if linear::is_linear(model) {
        return Ok(None);
    }
    let fitted = forms::by_range(model)?;
    if forms::has_angle(model) {
        let Some(fitted) = &fitted else {
            return Ok(None); // the model has no point
        };
        let _form = stands_as_it_is(fitted, whole);
        let mut found = convex_only(fitted, &remaining(opts, started), prove_time, how)?;
        if let Some(s) = &mut found {
            of_angles(s, model, opts);
        }
        return Ok(found);
    }
    let model = fitted.as_ref().unwrap_or(model);
    let _written_out = stands_as_it_is(model, whole);
    let summed = exact_sums(model);
    if let Some((own, numbers)) = summed.inexact.then(|| with_columns(model)).flatten() {
        let _form = stands_as_it_is(&own, model);
        // The columns of the model as given come first, for the hook too.
        let opts = with_numbers(&numbers, remaining(opts, started));
        let mut found = convex_only(&own, &opts, prove_time, how)?;
        (found.iter_mut().flat_map(|s| &mut s.x)).for_each(|x| x.truncate(model.n_vars));
        return Ok(found);
    }
    let given = model;
    let model = summed.model.as_ref().unwrap_or(model);
    check_nesting(model)?;
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    // How long the proof may take is a share (role 2).
    let prove_time = prove_time.map(clock::budget);
    let prove_by = match (deadline, prove_time.and_then(|t| started.checked_add(t))) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let _form = stands_for_given(model, given, &summed);
    let watching = clock::watch(opts.interrupt.clone());
    let own = with_numbers(&vec![0.0; summed.added], opts.clone());
    let reading = poly::until(prove_by);
    let alone = how.is_none();
    let mut answer = if_convex(model, &own, prove_by, deadline, how);
    drop(reading);
    if let Ok(Some(s)) = answer.as_mut().map(|s| s.as_mut().filter(|_| alone)) {
        if hangs_on_rounding(model, s, &own) {
            *s = with_rows_together(model, s.clone(), &remaining(&own, started));
        }
        if let Some(p) = point_on_rows(model, s, &own) {
            *s = again_from(p, model, s.clone(), &remaining(&own, started));
        }
    }
    let interrupted = clock::raised();
    drop(watching);
    let mut answer = match answer {
        // The proof was not done in its time.
        Err(why) if why.kind == RefusalKind::Deadline => return Ok(None),
        other => other?,
    };
    if let Some(s) = &mut answer {
        as_given(s, given, &summed, opts);
        if interrupted && matches!(s.status, SolveStatus::TimeLimit | SolveStatus::Unresolved) {
            s.status = SolveStatus::Interrupted;
        }
    }
    match discopt_core::operator::fault(model) {
        Some(detail) => Err(BuildRefusal {
            kind: RefusalKind::Operator,
            detail,
        }),
        None => Ok(answer),
    }
}

fn if_convex(
    model: &ModelRepr,
    opts: &SolveOptions,
    prove_by: Option<Instant>,
    deadline: Option<Instant>,
    how: Option<(&OaOptions, Option<&mut OaHook>)>,
) -> Result<Option<Solution>, BuildRefusal> {
    let (more, outer) = (opts.extra, how.is_some());
    let solve = |proven: ProvenConvex,
                 model,
                 opts: &SolveOptions,
                 how: Option<(_, Option<&mut OaHook>)>|
     -> Result<Solution, BuildRefusal> {
        let refusal = |kind| move |detail| BuildRefusal { kind, detail };
        let mut local = PounceLocal::new(model)
            .map_err(refusal(RefusalKind::Function))?
            .with_options(&opts.local_options)
            .map_err(refusal(RefusalKind::Option))?;
        match how {
            Some((how, hook)) => {
                proven.outer_approximation(how, opts, Some(&mut local), deadline, hook)
            }
            None => in_order(proven, model, opts, prove_by, deadline, &mut local),
        }
    };
    // Convex or not. Not for outer approximation, whose rounds the hook hears of.
    if !outer {
        let left = deadline.map(|d| d.saturating_duration_since(Instant::now()));
        let own = SolveOptions {
            time_limit: left.or(opts.time_limit),
            ..opts.clone()
        };
        if let Some(answer) = falls::no_end(model, &own) {
            return Ok(Some(answer));
        }
        if let Some(less) = level::Level::of(model, &own) {
            let answer = less.solve(model, &own, |m, opts| {
                match if_convex(m, opts, prove_by, deadline, None)? {
                    // The caller has methods for such a model, but has only the given one.
                    None if as_milp(m, prove_by).is_some() => search_methods(m, opts).map(Some),
                    answer => Ok(answer),
                }
            });
            if answer.is_some() {
                return Ok(answer);
            }
        }
    }
    let curve = || {
        let left = deadline.map(|d| d.saturating_duration_since(Instant::now()));
        let own = SolveOptions {
            time_limit: left.or(opts.time_limit),
            ..opts.clone()
        };
        (!outer).then(|| curves::no_end(model, &own)).flatten()
    };
    if let Some(proven) = prove_convex_with(model, more, prove_by)? {
        if !outer && as_milp(model, prove_by).is_some() {
            return Ok(None);
        }
        if let Some(answer) = curve() {
            return Ok(Some(answer));
        }
        if let Some(mut answer) = (!outer).then(|| no_integer_point(model, opts)).flatten() {
            answer.method = SolveMethod::Convex;
            return Ok(Some(answer));
        }
        return solve(proven, model, opts, how).map(Some);
    }
    if outer && is_empty(model, prove_by) {
        let mut answer = unstarted(model, opts);
        answer.method = SolveMethod::Convex;
        answer.status = match answer.x {
            None => SolveStatus::Infeasible,
            Some(_) => SolveStatus::Unresolved,
        };
        return Ok(Some(answer));
    }
    let Some(other) = Rewritten::of(model, prove_by) else {
        return Ok(None);
    };
    let Some(proven) = prove_convex_with(other.model(), more, prove_by)? else {
        return Ok(None);
    };
    if let Some(answer) = curve() {
        return Ok(Some(answer));
    }
    // The columns of the model as given come first, and all its points are points of the
    // other form, so that the hook's rows hold there too.
    let own = other.with_points(opts.clone());
    let _form = other.stands_for(model);
    let found = match how {
        Some((how, Some(hook))) => {
            let mut hook = |round: &OaRound<'_>| {
                let mut reply = hook(&OaRound {
                    bound: round.bound.map(|b| other.shift(b)),
                    master_bound: other.shift(round.master_bound),
                    points: round.points.clone(),
                    ..*round
                });
                reply.bound = reply.bound.map(|b| other.shift(b));
                reply
            };
            solve(proven, other.model(), &own, Some((how, Some(&mut hook))))?
        }
        how => solve(proven, other.model(), &own, how)?,
    };
    Ok(Some(other.judge(found, opts, deadline)))
}

/// The convex method, or `None` where `model` is not proven convex. `whole`: it is the model that
/// the answer is for, and not one that stands for it, so that one without an end is the answer.
fn by_convex(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
    whole: bool,
) -> Result<Option<Solution>, BuildRefusal> {
    let started = Instant::now();
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    let proof = {
        let _part = within("convexity proof");
        prove_convex_with(model, opts.extra, deadline)?
    };
    let curve = || curves::no_end(model, &remaining(opts, started));
    if let Some(answer) = (whole && proof.is_some()).then(curve).flatten() {
        return Ok(Some(answer));
    }
    match proof {
        Some(proven) => in_order(proven, model, opts, deadline, deadline, local).map(Some),
        None => Ok(None),
    }
}

/// The convex method, on the box with the [`interchange`]able blocks of `model` in one order
/// where it has some. The optimal value of that box is the model's.
fn in_order(
    proven: ProvenConvex<'_>,
    model: &ModelRepr,
    opts: &SolveOptions,
    look_until: Option<Instant>,
    deadline: Option<Instant>,
    local: &mut PounceLocal,
) -> Result<Solution, BuildRefusal> {
    let Some(own) = interchange::numbered(model, loose(opts), look_until).map(Arc::new) else {
        return proven.solve(opts, Some(local), deadline);
    };
    let Ok(Some(smaller)) = prove_convex_with(&own.model, opts.extra, look_until) else {
        return proven.solve(opts, Some(local), deadline);
    };
    if let Some(log) = &opts.log {
        log.line(&format!(
            "interchangeable blocks: {:?}, {} variables fixed, {} bounds that do not matter moved",
            own.clusters(),
            own.fixed,
            own.moved
        ));
    }
    let _part = within("interchangeable blocks in one order");
    let _form = stands_as_it_is(&own.model, model);
    let to = Arc::clone(&own);
    let inner = SolveOptions {
        start: opts.start.clone().map(|x| own.image(x)),
        finder: (opts.finder.clone()).map(|f| f.then(move |x| to.image(x.to_vec()))),
        ..opts.clone()
    };
    // The local solver takes the box with each call.
    let mut found = smaller.solve(&inner, Some(local), deadline)?;
    // The caller's point may be outside the box, and is not to be lost.
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let given = unstarted(model, opts);
    if let Some(value) = given.objective {
        if (found.objective).is_none_or(|own| sign * value < sign * own) {
            (found.x, found.objective) = (given.x, Some(value));
            found.solutions = found.solutions.max(1);
        }
        if found.status == SolveStatus::Infeasible {
            // The point is one within the tolerances: nothing is claimed.
            (found.status, found.bound) = (SolveStatus::Unresolved, None);
        }
    }
    Ok(found)
}

/// The answer for a model with a row that no integer point keeps
/// ([`pattern_bounds::refuted_on_integers`]).
fn no_integer_point(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let _part = within("rows over integers");
    let deadline = opts
        .time_limit
        .map(|t| Instant::now() + clock::budget(t / 20));
    // An expression this has no rule for is no news here: the search may have one.
    let row = pattern_bounds::refuted_on_integers(model, deadline).ok()??;
    let mut answer = unstarted(model, opts);
    if answer.x.is_some() {
        return None; // a start within the tolerances says otherwise
    }
    if let Some(log) = &opts.log {
        log.line(&format!("no integer point keeps row {row}"));
    }
    answer.status = SolveStatus::Infeasible;
    Some(answer)
}

/// The search on the box that [`pattern_bounds`] leaves. An optimal point of the smaller box
/// is one of `model`.
fn in_pattern_bounds(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    let started = Instant::now();
    check_nesting(model)?;
    // Most of the time is for the search.
    let deadline = opts
        .time_limit
        .and_then(|t| started.checked_add(clock::budget(t / 10)));
    let part = within("bounds from whole rows");
    let tightened = pattern_bounds::tighten(model, loose(opts), deadline);
    drop(part);
    let found = match tightened {
        Ok(Some(found)) => found,
        Ok(None) => return search_nonlinear(model, &remaining(opts, started)),
        Err(why) => {
            // An expression this has no rule for; the search may have one.
            if let Some(log) = &opts.log {
                log.line(&format!("no bounds from whole rows: {why}"));
            }
            return search_nonlinear(model, &remaining(opts, started));
        }
    };
    if let Some(log) = &opts.log {
        log.line(&format!(
            "bounds from whole rows: {} moved, {} variables in one period, {} open sides closed \
             by the objective{}",
            found.moved,
            found.periods.len(),
            found.dominated.len(),
            if found.empty { ", no point" } else { "" }
        ));
    }
    let rest = remaining(opts, started);
    if found.empty {
        let mut answer = unstarted(model, opts);
        // A start within the tolerances says otherwise: then nothing is claimed.
        answer.status = match answer.x {
            None => SolveStatus::Infeasible,
            Some(_) => return search_nonlinear(model, &rest),
        };
        return Ok(answer);
    }
    let (own, rest) = on_box(model, found, rest);
    let _form = stands_as_it_is(&own, model);
    search_nonlinear(&own, &rest)
}

/// `opts` with the caller's points, the start and what the finder finds, moved by `to`. One
/// with not one value per variable of the `n` stays, for the search to refuse.
fn with_points_moved(
    mut opts: SolveOptions,
    n: usize,
    to: impl Fn(Vec<f64>) -> Vec<f64> + Send + Sync + 'static,
) -> SolveOptions {
    let to = move |x: Vec<f64>| if x.len() == n { to(x) } else { x };
    opts.start = opts.start.map(&to);
    opts.finder = opts.finder.map(|f| f.then(move |x| to(x.to_vec())));
    opts
}

/// `model` on the box of `found`, and `opts` with the caller's points moved to where they are
/// in there.
fn on_box(
    model: &ModelRepr,
    found: PatternBounds,
    opts: SolveOptions,
) -> (ModelRepr, SolveOptions) {
    // A box past the LP layer's infinity is refused where a model is given like that, and what
    // only the rows say stops short of it.
    let end = discopt_core::presolve::directed::next_down(1e20);
    let mut own = model.clone();
    for (v, (&l, &u)) in own.variables.iter_mut().zip(found.lo.iter().zip(&found.hi)) {
        (v.lb[0], v.ub[0]) = (v.lb[0].max(l.min(end)), v.ub[0].min(u.max(-end)));
    }
    let ends = |j: usize| (own.variables[j].lb[0], own.variables[j].ub[0]);
    let closed: Vec<_> = found.dominated.iter().map(|&j| (j, ends(j))).collect();
    let opts = with_points_moved(opts, model.n_vars, move |mut x| {
        for &(j, turn) in &found.periods {
            x[j] -= turn * ((x[j] - found.lo[j]) / turn).floor();
        }
        for &(j, (l, u)) in &closed {
            x[j] = x[j].clamp(l, u);
        }
        x
    });
    (own, opts)
}

/// By [`discopt_core::bnb::point_check::Completion::loose`].
fn loose(opts: &SolveOptions) -> &[usize] {
    opts.completion.as_ref().map_or(&[], |c| c.loose())
}

/// The bounds [`pattern_bounds`] has for a model that propagation leaves with an open side,
/// if they close one (#2925). A term over an open variable has no relaxation on that side,
/// and one such side is enough to leave the root, and every node below it, without a bound.
///
/// `None` where every side is closed or none of these rules closes one: the search then
/// has the model as it was.
fn closed_sides(model: &ModelRepr, opts: &SolveOptions) -> Option<PatternBounds> {
    if !opts.extra.open_sides || opts.extra.pattern_bounds {
        return None; // off, or done at the start for every model
    }
    let _part = within("open sides from whole rows");
    let deadline = opts
        .time_limit
        .map(|t| Instant::now() + clock::budget(t / 10));
    let (lo, hi) = root_box(model, deadline)?;
    let open = |v: f64| v.abs() >= 1e20; // the LP layer's infinity
    let loose = loose(opts);
    let counts = |j: usize, v: f64| open(v) && !loose.contains(&j);
    if !(0..lo.len()).any(|j| counts(j, lo[j]) || counts(j, hi[j])) {
        return None;
    }
    // An expression this has no rule for is no news here: the search may have one.
    let found = pattern_bounds::tighten(model, loose, deadline);
    let mut found = found.ok().flatten().unwrap_or_else(|| PatternBounds {
        lo: lo.clone(),
        hi: hi.clone(),
        empty: false,
        periods: Vec::new(),
        dominated: Vec::new(),
        moved: 0,
    });
    if !found.empty {
        ends::close(model, loose, &mut found.lo, &mut found.hi, deadline);
    }
    let closed = (lo.iter().zip(&found.lo).chain(hi.iter().zip(&found.hi)))
        .filter(|(&was, &is)| open(was) && !open(is))
        .count();
    if found.empty || closed == 0 {
        return None; // the verdict "infeasible" is the search's, with its tolerances
    }
    if let Some(log) = &opts.log {
        log.line(&format!("{closed} open sides closed by whole rows"));
    }
    Some(found)
}

/// The answer when the time ran out first: the caller's start, if it is a point.
pub(crate) fn unstarted(model: &ModelRepr, opts: &SolveOptions) -> Solution {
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
        root_bound: None,
        root_at: None,
        infeasible_how: None,
        refuted: None,
        bound_contradicted: false,
        warning: None,
    }
}

/// Whether some function or quotient has a value nowhere in the box, as `log(x)` for
/// `x <= 0`: then the model has no point, unless a start within the tolerances says otherwise.
fn without_value(model: &ModelRepr, opts: &SolveOptions) -> bool {
    PointCheck::new(model).is_ok_and(|mut p| p.without_value())
        && unstarted(model, opts).x.is_none()
}

fn search(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    let started = Instant::now();
    // The search from the moved point goes on from the tree of the first one.
    let memory = opts.memory.clone();
    let own = SolveOptions {
        memory: memory.or_else(|| (!linear::is_linear(model)).then(SearchMemory::of_trees)),
        ..opts.clone()
    };
    let mut answer = by_method(model, &own)?;
    if hangs_on_rounding(model, &answer, opts) {
        answer = with_rows_together(model, answer, &remaining(&own, started));
    }
    if let Some(p) = point_on_rows(model, &answer, opts) {
        answer = again_from(p, model, answer, &remaining(&own, started));
    }
    let open = answer.status == SolveStatus::Unresolved && answer.x.is_none();
    if open && without_value(model, opts) {
        answer.status = SolveStatus::Infeasible;
        answer.bound = None;
    }
    Ok(answer)
}

/// Whether the value of an optimal answer is one of the rounding of large numbers
/// ([`PointCheck::stands`]; #3054). `third y + z = 6` and `y + 3 z >= 10.5` as stored leave
/// `-0.7 y - 2 z` at 4.5e15, and at 1.3e16 no row was missed by more than `third` is off.
fn hangs_on_rounding(model: &ModelRepr, s: &Solution, opts: &SolveOptions) -> bool {
    let (SolveStatus::Optimal, Some(x), Some(v), Some(bound)) =
        (s.status, &s.x, s.objective, s.bound)
    else {
        return false;
    };
    let Ok(check) = PointCheck::new(model) else {
        return false;
    };
    let mut check = (check.switched(opts.switched)).completed(opts.completion.clone());
    !check.stands(x, (v - bound).abs())
}

/// The answer of a search that takes only points near one that keeps all rows, after `first`,
/// whose value [hangs on rounding](hangs_on_rounding): that one's point if it has one, and
/// else the point of `first`, without a claim.
fn with_rows_together(model: &ModelRepr, first: Solution, opts: &SolveOptions) -> Solution {
    let _part = within("points that keep all rows");
    if let Some(log) = &opts.log {
        log.line(
            "the value is one of the rounding of large numbers: the search begins again, for a \
             point that keeps all constraints",
        );
    }
    let own = SolveOptions {
        together: true,
        memory: None,
        max_nodes: opts.max_nodes.saturating_sub(first.nodes),
        ..opts.clone()
    };
    let second = by_method(model, &own).ok();
    let found = second.filter(|s| s.x.is_some() && !hangs_on_rounding(model, s, opts));
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    match found {
        Some(mut s) => {
            // Both bounds are proven.
            s.bound = match (s.bound, first.bound) {
                (Some(a), Some(b)) if sign * b > sign * a => Some(b),
                (a, b) => a.or(b),
            };
            s.nodes += first.nodes;
            s
        }
        None => Solution {
            status: SolveStatus::Unresolved,
            ..first
        },
    }
}

/// The point of an optimal answer moved onto the rows it misses within their tolerance, if the
/// bound does not close the gap on it there (#2999).
///
/// Next to a row without a slope on its boundary, `x^2 <= 0`, a miss of 8e-9 is an error of
/// 9e-5 in `x`, and that can be more of the objective than the gap. The answer is then right
/// for the model with its tolerances and for no caller who moves the point, as
/// `Model.solve()` does: it had to withdraw the proof.
fn point_on_rows(model: &ModelRepr, s: &Solution, opts: &SolveOptions) -> Option<CheckedPoint> {
    let (SolveStatus::Optimal, Some(x), Some(bound)) = (s.status, &s.x, s.bound) else {
        return None;
    };
    if linear::is_linear(model) {
        return None;
    }
    let check = PointCheck::new(model).ok()?;
    let mut check = (check.switched(opts.switched))
        .on_the_way(true)
        .completed(opts.completion.clone());
    let p = check.check(x).ok()?;
    let moved = check.cleaned(&p)?;
    let off = match model.objective_sense {
        ObjectiveSense::Minimize => moved.objective - bound,
        ObjectiveSense::Maximize => bound - moved.objective,
    };
    let gap = opts.abs_gap.max(opts.rel_gap * moved.objective.abs());
    (off > gap).then_some(moved)
}

/// `first`, or the answer of a search that starts from `p`, its point on the rows, and counts
/// every point where the move onto the rows brings it, if that one closes the gap.
///
/// The cutoff of `first` was a value that no point on the rows has, and it cut them off. The
/// tree keeps its rows to a tolerance as well and may never come near the value of `p`, so the
/// search has a number of nodes and `first` stands where they do not do.
///
/// It begins with the leaves of the tree of `first` where [`SolveOptions::memory`] has them: a
/// bound that closes the gap on `p` too is not proved twice (#2610). Those leaves are small
/// boxes about a point that is off its rows, and a search from the root can need fewer nodes
/// than they do. So they get a share of the nodes ([`RESUMED_SHARE`]) and the search from the
/// root follows, with its own number, where they do not do.
fn again_from(
    p: CheckedPoint,
    model: &ModelRepr,
    mut first: Solution,
    opts: &SolveOptions,
) -> Solution {
    let started = Instant::now();
    let proved = first.nodes;
    let resumed = opts.memory.as_ref().filter(|m| m.turn());
    let turns = [
        resumed.map(|m| (Some(m.clone()), proved / RESUMED_SHARE)),
        Some((None, proved.saturating_mul(2))),
    ];
    let mut told = false;
    for (memory, nodes) in turns.into_iter().flatten() {
        let left = opts.max_nodes.saturating_sub(first.nodes);
        let own = SolveOptions {
            max_nodes: AGAIN_NODES.saturating_add(nodes).min(left),
            start: Some(p.x.clone()),
            on_the_way: true,
            first_point: None,
            memory,
            ..remaining(opts, started)
        };
        if own.max_nodes == 0 || own.time_limit.is_some_and(|t| t.is_zero()) {
            break;
        }
        if let Some(log) = opts.log.as_ref().filter(|_| !told) {
            log.line(&format!(
                "the point is worth {} on its rows, which leaves the gap open: the search goes \
                 on from there",
                p.objective
            ));
        }
        told = true;
        let _part = within("from the point on its rows");
        // An error is no news of the model: the first search had it whole.
        let Ok(second) = by_method(model, &own) else {
            continue;
        };
        if second.status == SolveStatus::Optimal && point_on_rows(model, &second, opts).is_none() {
            return combine(first, second, model.objective_sense);
        }
        first.nodes += second.nodes;
        first.rejected_points += second.rejected_points;
        first.local_calls += second.local_calls;
        first.local_improvements += second.local_improvements;
        if second.status == SolveStatus::Interrupted {
            break;
        }
    }
    first
}

/// [`search`] by the first method that takes the model.
fn by_method(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    let started = Instant::now();
    let _until = poly::until(opts.time_limit.and_then(|t| started.checked_add(t)));
    if opts.judge.is_some() {
        return every_point(model, opts);
    }
    // What the other methods make of such a model may take all of the time.
    let spare = some_point(model, opts);
    let mut found = search_methods(model, &remaining(opts, started));
    // Out of time before there was anything to search.
    if matches!(&found, Err(why) if why.kind == RefusalKind::Deadline) {
        found = Ok(unstarted(model, opts));
    }
    if let (Ok(s), Some(p)) = (&mut found, spare) {
        fall_back(s, p, opts);
    }
    found
}

/// The methods that leave no point of the model out because another one is as good, for a caller
/// who may refuse that one ([`SolveOptions::judge`]): no bound from the objective alone, no half
/// of a symmetric box, no order among equal blocks, and no point found beside the search.
fn every_point(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    let started = Instant::now();
    if let Some(answer) = linear::solve_linear(model, opts) {
        return answer;
    }
    check_nesting(model)?;
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    if let Some(lowered) = products::linearized(model, deadline) {
        let mut inner = remaining(opts, started);
        inner.start = inner.start.map(|s| lowered.extend(s));
        let _part = within("as a MILP");
        let _form = stands_as_it_is(lowered.model(), model);
        if let Some(Ok(found)) = linear::solve_linear(lowered.model(), &inner) {
            return Ok(lowered.judge(found, opts, deadline));
        }
    }
    let refusal = |kind| move |detail| BuildRefusal { kind, detail };
    let mut local = PounceLocal::new(model)
        .map_err(refusal(RefusalKind::Function))?
        .with_options(&opts.local_options)
        .map_err(refusal(RefusalKind::Option))?;
    solve_spatial_with(model, &remaining(opts, started), Some(&mut local))
}

/// Give an answer without a point the point `p` of the model.
fn fall_back(s: &mut Solution, p: CheckedPoint, opts: &SolveOptions) {
    if s.x.is_some() {
        return;
    }
    withdraw_infeasible(s, &p, opts);
    (s.x, s.objective) = (Some(p.x), Some(p.objective));
    s.solutions += 1;
}

/// Take back that the model is infeasible, if `s` says so, as `p` is a point of it. Then
/// nothing is known of a bound. A point that needs no tolerance shows a wrong proof: a defect
/// of the method, which a debug build does not survive, or of the rows that a caller wrote for
/// the nodes, which [`cuts::CutsAtNodes::solve`] finds out.
pub(crate) fn withdraw_infeasible(s: &mut Solution, p: &CheckedPoint, opts: &SolveOptions) {
    if s.status != SolveStatus::Infeasible {
        return;
    }
    let (method, off) = (s.method.name(), p.excess);
    let what = format!(
        "WARNING: the method {method} called the model infeasible, and a point that misses a \
         row by {off:.1e} at most passes the check: the proof is withdrawn"
    );
    if let Some(log) = &opts.log {
        log.line(&what);
    }
    debug_assert!(off > 0.0 || cuts::rest_on_rows(), "{what}");
    s.status = SolveStatus::Unresolved;
    s.refuted = Some(s.method);
    (s.bound, s.root_bound, s.infeasible_how) = (None, None, None);
}

/// A point of a nonlinear model of integers with linear rows, by a search for one with those
/// rows alone, in a small part of the time. Variables that only carry the objective may have
/// an equation each.
fn some_point(model: &ModelRepr, opts: &SolveOptions) -> Option<CheckedPoint> {
    if model.variables.iter().any(|v| v.size != 1) || linear::is_linear(model) {
        return None;
    }
    let mut rows = model.clone();
    // An inequality may hold such a variable as well, and at its equation it is met.
    for k in 0..rows.constraints.len() {
        if !rows.arena.is_linear(rows.constraints[k].body) {
            rows.constraints[k].sense = ConstraintSense::Eq;
        }
    }
    let time = clock::budget(opts.time_limit.map_or(SPARE_MAX, |t| SPARE_MAX.min(t / 20)));
    let started = Instant::now();
    let carriers = rewrite::one_sided(&mut rows, started.checked_add(time));
    for &(_, k) in &carriers {
        rows.constraints[k].body = rows.arena.add(ExprNode::Constant(0.0));
        (rows.constraints[k].sense, rows.constraints[k].rhs) = (ConstraintSense::Le, 0.0);
    }
    let whole = |(j, v): (usize, &VarInfo)| {
        v.var_type != VarType::Continuous || carriers.iter().any(|c| c.0 == j)
    };
    let linear = |body| rows.arena.is_linear(body);
    let fits = rows.variables.iter().enumerate().all(whole)
        && rows.constraints.iter().all(|c| linear(c.body));
    if !fits {
        return None;
    }
    rows.objective = rows.arena.add(ExprNode::Constant(0.0));
    let own = SolveOptions {
        time_limit: Some(time.saturating_sub(started.elapsed())),
        max_nodes: opts.max_nodes,
        interrupt: opts.interrupt.clone(),
        ..SolveOptions::default()
    };
    let _part = within(A_POINT);
    let mut x = linear::solve_linear(&rows, &own)?.ok()?.x?;
    rewrite::carry(model, &carriers, &mut x);
    PointCheck::new(model).ok()?.check(&x).ok()
}

fn search_methods(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    let began = Instant::now();
    let mut left = None;
    if let Some(less) = level::Level::of(model, opts) {
        let answer = less.solve(model, opts, |m, opts| search_methods(m, opts).map(Some));
        if let Some(answer) = answer {
            return Ok(answer);
        }
        left = Some(remaining(opts, began));
    } else if let Some(near) = level::Level::near(model, opts) {
        let known = match near.nearly(model, opts, search_methods) {
            Ok(answer) => return Ok(answer),
            Err(known) => known,
        };
        let mut own = remaining(opts, began);
        if let Some(point) = &known.point {
            if known.endless && linear::falls_without_end(model, &own) {
                let mut answer = unstarted(model, &own);
                answer.status = SolveStatus::Unbounded;
                (answer.bound, answer.root_bound) = (None, None);
                return Ok(with_point(answer, point, model.objective_sense));
            }
            own.start = Some(better_start(model, opts, point));
        }
        return Ok(with_known(search_rest(model, &own)?, &known, model, opts));
    }
    search_rest(model, left.as_ref().unwrap_or(opts))
}

/// `found` with what else is known of `model`.
fn with_known(
    mut found: Solution,
    known: &level::Known,
    model: &ModelRepr,
    opts: &SolveOptions,
) -> Solution {
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    if let Some(point) = &known.point {
        found = with_point(found, point, model.objective_sense);
    }
    let Some(bound) = known.bound else {
        return found;
    };
    // A point may be better by the tolerances of its rows, and then the bound says nothing of it.
    let open = !matches!(
        found.status,
        SolveStatus::Optimal | SolveStatus::Infeasible | SolveStatus::Unbounded
    );
    let better = found.bound.is_none_or(|b| sign * b < sign * bound);
    let below = found.objective.is_none_or(|v| sign * bound <= sign * v);
    if open && better && below && !found.bound_contradicted {
        found.bound = Some(bound);
        let Some((value, x)) = found.objective.zip(found.x.as_ref()) else {
            return found;
        };
        let gap = opts.abs_gap.max(opts.rel_gap * value.abs());
        let stands = || PointCheck::new(model).is_ok_and(|mut check| check.stands(x, gap));
        if linear::gap_closed(value, bound, opts) && stands() {
            found.status = SolveStatus::Optimal;
        }
    }
    found
}

/// [`search_methods`] for a model as it stands.
fn search_rest(model: &ModelRepr, opts: &SolveOptions) -> Result<Solution, BuildRefusal> {
    let started = Instant::now();
    let linear = linear::solve_linear(model, opts);
    let mut found = None;
    if linear.is_none() && check_nesting(model).is_ok() {
        match boolean::solve_boolean(model, opts) {
            Some(boolean::Answer::Solved(answer)) => return Ok(answer),
            Some(boolean::Answer::Start(point)) => found = Some(point),
            None => {}
        }
    }
    let with_start = found.as_ref().map(|point| SolveOptions {
        start: Some(better_start(model, opts, point)),
        ..opts.clone()
    });
    let (given, opts) = (opts, with_start.as_ref().unwrap_or(opts));
    let first = match linear {
        Some(answer) => answer?,
        None => match special(model, given, opts, found.as_ref(), started) {
            Some(answer) => answer,
            // Not before: the methods above know their models by variables without bounds.
            None if opts.extra.pattern_bounds => {
                return in_pattern_bounds(model, &remaining(opts, started))
            }
            None => {
                let first = no_integer_point(model, opts)
                    .or_else(|| falls::no_end(model, &remaining(opts, started)));
                return match first {
                    Some(answer) => Ok(answer),
                    None => curves::watched(model, &remaining(opts, started), |opts| {
                        search_nonlinear(model, opts)
                    }),
                };
            }
        },
    };
    if first.status != SolveStatus::Unresolved {
        return Ok(first);
    }
    // The LP engine could not decide. The others solve the model with POUNCE and an LP
    // of their own.
    // Here too there is nothing to split at without an integer.
    let whole = |v: &VarInfo| v.var_type != VarType::Continuous;
    let few = linear::is_linear(model) && !model.variables.iter().any(whole);
    Ok(then_search(first, opts, started, model, |rest| {
        if !few || rest.max_nodes <= linear::LP_NODES {
            return search_nonlinear(model, rest);
        }
        let mut few = rest.clone();
        few.max_nodes = linear::LP_NODES;
        let mut answer = search_nonlinear(model, &few)?;
        if answer.status == SolveStatus::NodeLimit {
            answer.status = SolveStatus::Unresolved; // not the caller's limit
        }
        Ok(answer)
    }))
}

/// `model` as a MILP, where that is better than the convex method.
fn as_milp(model: &ModelRepr, deadline: Option<Instant>) -> Option<Lowered> {
    products::linearized(model, deadline).or_else(|| products::tabulated(model, deadline))
}

/// The nonlinear models with a method of their own: polynomials over 0/1 variables, and
/// products with such variables.
///
/// `found` is a point that [`boolean`] found. `opts` has it as the start, `given` has not.
fn special(
    model: &ModelRepr,
    given: &SolveOptions,
    opts: &SolveOptions,
    found: Option<&CheckedPoint>,
    started: Instant,
) -> Option<Solution> {
    if check_nesting(model).is_err() {
        return None; // refused by name in the search
    }
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    let Some((lowered, products)) = products::linearized_products(model, deadline) else {
        if is_convex_with(model, opts.extra, deadline) {
            // The convex method needs no other help.
            let lowered = products::tabulated(model, deadline)?;
            return by_milp(model, &lowered, given, found, started);
        }
        let lowered = products::expanded(model, deadline)?;
        return raced(model, &lowered, opts, started);
    };
    // The products of a convex row have a column each in the MILP, where nothing says that
    // they are convex together.
    let lowered = match opts.extra.root_cuts {
        true => with_product_rows(
            model,
            with_tangents(model, lowered, opts, deadline),
            products,
            opts,
        ),
        false => lowered,
    };
    by_milp(model, &lowered, given, found, started)
}

/// The better of `point` and the caller's start.
fn better_start(model: &ModelRepr, opts: &SolveOptions, point: &CheckedPoint) -> Vec<f64> {
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let given = unstarted(model, opts);
    match (given.objective, given.x) {
        (Some(v), Some(x)) if sign * v < sign * point.objective => x,
        _ => point.x.clone(),
    }
}

/// `found` with `point`, a checked point of the model, if that is better.
fn with_point(mut found: Solution, point: &CheckedPoint, sense: ObjectiveSense) -> Solution {
    let sign = match sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let value = sign * point.objective;
    if found.objective.is_some_and(|v| sign * v <= value) {
        return found;
    }
    (found.x, found.objective) = (Some(point.x.clone()), Some(point.objective));
    found.solutions += 1;
    let bound = found.bound.map_or(f64::NEG_INFINITY, |b| sign * b);
    if found.status == SolveStatus::Infeasible || bound > value + 1e-6 * value.abs().max(1.0) {
        // The point says otherwise.
        found.status = SolveStatus::Unresolved;
        (found.bound, found.root_bound) = (None, None);
        found.bound_contradicted = true;
    } else if bound > value {
        found.bound = Some(point.objective);
    }
    found
}

/// `model` by the MILP `lowered`. `beside` is a point of the model that the search is not told
/// of: the MILP engine leaves out its presolve and its restarts where it is given a start
/// (performance plan, section 310). The answer has the better of the two points.
fn by_milp(
    model: &ModelRepr,
    lowered: &Lowered,
    opts: &SolveOptions,
    beside: Option<&CheckedPoint>,
    started: Instant,
) -> Option<Solution> {
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    let mut inner = remaining(opts, started);
    inner.start = inner.start.map(|s| lowered.extend(s));
    let part = (within("as a MILP"), stands_as_it_is(lowered.model(), model));
    let found = linear::solve_linear(lowered.model(), &inner)?.ok()?;
    drop(part);
    let mut found = lowered.judge(found, opts, deadline);
    if let Some(point) = beside {
        found = with_point(found, point, model.objective_sense);
    }
    if found.x.is_none() && found.status != SolveStatus::Infeasible {
        // A MILP far larger than the model may find nothing where the point 0 will do.
        if let Some(p) = corner(model) {
            (found.x, found.objective) = (Some(p.x), Some(p.objective));
            found.solutions += 1;
        }
    }
    Some(found)
}

/// `lowered` with rows over several of its products ([`root_cuts::product_rows`]), found in at
/// most a seventh of the time. After `_relax/cycle_cuts.py` (#2590), where they helped on
/// some models of graphs and hurt on dense ones.
fn with_product_rows(
    model: &ModelRepr,
    lowered: Lowered,
    products: Vec<Product>,
    opts: &SolveOptions,
) -> Lowered {
    let limit = (opts.time_limit).and_then(|t| Instant::now().checked_add(clock::budget(t / 7)));
    // The columns were there before the tangents, and keep their places.
    let found = root_cuts::product_rows(lowered.model(), products, limit);
    let rows = match found {
        Ok(rows) => rows,
        Err(why) => {
            // The MILP engine has its own reader.
            if let Some(log) = &opts.log {
                log.line(&format!("no rows over products: {why}"));
            }
            return lowered;
        }
    };
    if let Some(log) = &opts.log {
        log.line(&format!("{} rows over products", rows.len()));
    }
    let mut w = Writer::new(lowered.model().clone());
    for r in rows {
        let terms: Vec<(usize, f64)> = r.cols.into_iter().zip(r.coeffs).collect();
        w.row(&terms, f64::NEG_INFINITY, r.rhs, "products");
    }
    Lowered::rewritten(model.clone(), w.model)
}

/// `lowered` with the tangents of `model`'s rows and objective at the optimum of its continuous
/// relaxation, if `model` is proven convex. They carry that relaxation's bound into the MILP. From
/// `_relax/convex_tangent_rows.py` (#2487).
fn with_tangents(
    model: &ModelRepr,
    lowered: Lowered,
    opts: &SolveOptions,
    deadline: Option<Instant>,
) -> Lowered {
    let point = || -> Option<(ProvenConvex, Vec<f64>)> {
        let proven = prove_convex_with(model, opts.extra, deadline).ok()??;
        let mut local = PounceLocal::new(model).ok()?;
        let (lo, hi) = proven.bounds();
        let left = deadline.map_or(FIRST_MAX, |d| d.saturating_duration_since(Instant::now()));
        let time = clock::budget(FIRST_MAX.min(left / 4));
        let x = local.solve(&box_centre(lo, hi), lo, hi, time.into())?;
        // A poor point only gives a weak tangent.
        let x = (x.iter().zip(lo.iter().zip(hi))).map(|(x, (&l, &u))| x.max(l).min(u));
        let x: Vec<f64> = x.collect();
        x.iter().all(|v| v.is_finite()).then_some((proven, x))
    };
    let Some((proven, x)) = point() else {
        return lowered;
    };
    let (rows, goal) = proven.tangents(&x);
    let mut w = Writer::new(lowered.model().clone());
    let objective = w.model.objective;
    for (terms, rhs) in rows {
        w.row(&terms, f64::NEG_INFINITY, rhs, "tangent");
    }
    if let Some((terms, constant)) = goal {
        // `sign * objective - terms >= constant`
        let up = model.objective_sense == ObjectiveSense::Minimize;
        let own: Vec<(usize, f64)> = (terms.iter())
            .map(|&(j, c)| (j, if up { -c } else { c }))
            .collect();
        let (least, most) = match up {
            true => (constant, f64::INFINITY),
            false => (f64::NEG_INFINITY, -constant),
        };
        w.whole_row(
            &own,
            Some(objective),
            least,
            most,
            "tangent of the objective",
        );
    }
    Lowered::rewritten(model.clone(), w.model)
}

/// A model with integer products or tables, as it is or as the MILP `lowered`. Either may be far
/// better, and no feature of a model is known that tells (performance-plan sections 70
/// and 82), so both get a slice of the time and the one with the smaller gap the rest.
/// Each starts from the best point so far. Of `max_nodes`, which is for all three together
/// (#3017), a slice has the share it has of the time.
fn raced(
    model: &ModelRepr,
    lowered: &Lowered,
    opts: &SolveOptions,
    started: Instant,
) -> Option<Solution> {
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    let mut best: Option<Solution> = None;
    // A slice without a point is measured with this one: the MILP is offered it as well.
    let given = corner(model).map(|p| p.objective);
    let mut run = |linear: bool, time: Option<Duration>| -> Option<(f64, bool)> {
        let mut own = remaining(opts, started);
        let used = best.as_ref().map_or(0, |b| b.nodes);
        own.max_nodes = own.max_nodes.saturating_sub(used);
        if own.max_nodes == 0 && used > 0 {
            return None;
        }
        if time.is_some() {
            own.max_nodes = own.max_nodes.min(opts.max_nodes.div_ceil(RACE_SHARE));
        }
        own.trial = time.is_some() && own.time_limit.is_none();
        own.time_limit = match (own.time_limit, time) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        own.start = (best.as_ref()).and_then(|b| b.x.clone()).or(own.start);
        let _try = time.map(|_| within("a try"));
        let found = if linear {
            let _part = within("as a MILP");
            let _form = stands_as_it_is(lowered.model(), model);
            own.start = own.start.map(|s| lowered.extend(s));
            let found = linear::solve_linear(lowered.model(), &own)?.ok()?;
            lowered.judge(found, &own, deadline)
        } else {
            search_nonlinear(model, &own).ok()?
        };
        let gap = match (found.objective.or(given), found.bound) {
            (Some(v), Some(b)) => (v - b).abs() / v.abs().max(1.0),
            _ => f64::INFINITY,
        };
        let done = matches!(
            found.status,
            SolveStatus::Optimal
                | SolveStatus::Infeasible
                | SolveStatus::Unbounded
                | SolveStatus::Interrupted
        );
        best = Some(match best.take() {
            Some(b) => joined(b, found, model, opts),
            None => found,
        });
        Some((gap, done))
    };
    let share = |t: Duration| RACE_MAX.min(t / RACE_SHARE as u32);
    let slice = clock::budget(opts.time_limit.map_or(RACE_MAX, share));
    let first = run(false, Some(slice));
    if !first.is_some_and(|f| f.1) {
        let second = run(true, Some(slice));
        if !second.is_some_and(|s| s.1) {
            let gap = |r: Option<(f64, bool)>| r.map_or(f64::INFINITY, |r| r.0);
            // Without a point for the model as it is, the MILP: it looks for one in other ways.
            let none = gap(first) == f64::INFINITY;
            run(second.is_some() && (none || gap(second) < gap(first)), None);
        }
    }
    best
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
    let started = Instant::now();
    // Before anything that reads all of a large model again.
    if let Some(first) = pairs::solve(model, opts) {
        if first.status != SolveStatus::Unresolved {
            return Ok(first);
        }
        return Ok(then_search(first, opts, started, model, |rest| {
            let mut whole = rest.clone();
            whole.extra.pairs = false;
            search_nonlinear(model, &whole)
        }));
    }
    if let Some(first) = running::solve(model, &remaining(opts, started)) {
        if first.status != SolveStatus::Unresolved {
            return Ok(first);
        }
        return Ok(then_search(first, opts, started, model, |rest| {
            let mut whole = rest.clone();
            whole.extra.running_sums = false;
            search_nonlinear(model, &whole)
        }));
    }
    if let Some(first) = made_smaller(model, opts) {
        if first.status != SolveStatus::Unresolved {
            return Ok(first);
        }
        return Ok(then_search(first, opts, started, model, |rest| {
            let mut whole = rest.clone();
            whole.extra.shrink = false;
            search_nonlinear(model, &whole)
        }));
    }
    // After it, so that it has the fewest variables that there are.
    if let Some(first) = second_order::solve(model, &remaining(opts, started)) {
        if first.status != SolveStatus::Unresolved {
            return Ok(first);
        }
        return Ok(then_search(first, opts, started, model, |rest| {
            let mut whole = rest.clone();
            whole.extra.second_order = false;
            search_nonlinear(model, &whole)
        }));
    }
    let opts = &remaining(opts, started);
    if let Some(found) = fewer_columns(model, opts) {
        return Ok(found);
    }
    search_as_is(model, &remaining(opts, started), true)
}

/// Most iterations of a local solve for a proof by its multipliers. All such proofs on MINLPLib are
/// found with these, and a model without a feasible point can take far more for nothing.
const BRIEF: usize = 100;

/// A bound in a line of the log.
fn shown(bound: Option<f64>) -> String {
    bound.map_or_else(|| "none".into(), |b| format!("{b:.9e}"))
}

/// The options of the local solver for one solve that is worth a few iterations.
fn briefly(opts: &SolveOptions) -> Vec<(String, String)> {
    let mut options = opts.local_options.clone();
    if !options.iter().any(|o| o.0 == "max_iter") {
        options.push(("max_iter".into(), BRIEF.to_string()));
    }
    options
}

/// The search on the model that [`Small`] makes of it; `None` where it makes none, or where the
/// answer is not one for `model`.
///
/// The answer is open ([`SolveStatus::Unresolved`]) where the best point of the smaller model
/// misses a row of the given one, which happens as a row's tolerance grows by a factor of the
/// substitution. The bound holds.
fn made_smaller(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    if !opts.extra.shrink || opts.switched {
        return None; // the conditions that rows stand for do not survive a substitution
    }
    if discopt_core::caller_cuts::is_on() {
        return None; // a column can be a sum of others, and a row of the caller has no way there
    }
    let started = Instant::now();
    check_nesting(model).ok()?;
    let part = within("a smaller model");
    let share = |t: Duration| started.checked_add(t.mul_f64(shrink::SHARE));
    let mut small = Small::of(model, opts.time_limit.and_then(share))?;
    drop(part);
    let mut summed = exact_sums(&small.model);
    if summed.inexact || summed.loose || summed.off > 0.0 {
        return None;
    }
    if let Some(own) = summed.model.take() {
        small.model = own;
    }
    if let Some(log) = &opts.log {
        log.line(&format!(
            "smaller model: {} of {} columns and {} of {} rows left",
            small.model.n_vars,
            model.n_vars,
            small.model.constraints.len(),
            model.constraints.len()
        ));
    }
    let small = Arc::new(small);
    let mut own = remaining(opts, started);
    own.extra.shrink = false;
    own.start = own.start.map(|x| small.part(&x));
    let to = Arc::clone(&small);
    own.finder = own.finder.map(|f| f.then(move |x| to.part(x)));
    let to = Arc::clone(&small);
    let part = (
        within("smaller model"),
        stands_for(
            &small.model,
            model,
            Columns::Curved,
            // `Small::of` has taken one back, and only the lengths can be wrong.
            move |x, _| to.whole(&x).expect("a point of the smaller model"),
            |b| b,
        ),
    );
    let mut found = search_nonlinear(&small.model, &own).ok()?;
    drop(part);
    if found.status == SolveStatus::Infeasible {
        return None; // for the given model to prove, as `modeling/_presolve_apply.py` has it
    }
    if let Some(x) = found.x.take() {
        let of_small = found.objective.take()?;
        let judged = (small.whole(&x)).and_then(|x| PointCheck::new(model).ok()?.check(&x).ok());
        match judged {
            Some(p) if shrink::same(p.objective, of_small) => {
                (found.x, found.objective) = (Some(p.x), Some(p.objective));
            }
            Some(_) => return None, // not the same model
            None => found.status = SolveStatus::Unresolved,
        }
    }
    let closed = |(v, b)| linear::gap_closed(v, b, opts);
    if found.status == SolveStatus::Optimal && !found.objective.zip(found.bound).is_some_and(closed)
    {
        found.status = SolveStatus::Unresolved;
    }
    Some(found)
}

/// The search on the model without the columns that are another one or a number. `None`
/// where there are none, or where its answer is not one for `model`.
fn fewer_columns(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let started = Instant::now();
    check_nesting(model).ok()?;
    let mut less = Shrunk::of(model, true)?;
    let mut summed = exact_sums(&less.model);
    if summed.inexact {
        // A function of a number is rounded, one of a fixed column is enclosed.
        less = Shrunk::of(model, false)?;
        summed = exact_sums(&less.model);
    }
    let whole = std::mem::take(&mut summed.model).unwrap_or(less.model);
    less.model = whole;
    let less = Arc::new(less);
    let own = with_points_of(&less, remaining(opts, started));
    let own = with_numbers(&vec![0.0; summed.added], own);
    let (whole, given) = (Arc::clone(&less), model.objective_sense);
    let part = (
        within("without fixed and equal columns"),
        stands_for(
            &less.model,
            model,
            Columns::Are(less.columns()),
            move |x, _| whole.whole(&x),
            weaker(summed.off, given),
        ),
    );
    let mut found = search_as_is(&less.model, &own, true).ok()?;
    drop(part);
    if let Some(x) = found.x.take() {
        // A multiple of a variable may miss its own bounds by more than that one does.
        let point = PointCheck::new(model).ok()?.check(&less.whole(&x)).ok()?;
        (found.x, found.objective) = (Some(point.x), Some(point.objective));
    }
    as_given(&mut found, model, &summed, opts);
    Some(found)
}

/// `found` for the rewritten model of `summed`, whose objective may be some way `off` and whose
/// rows may let more points in, as an answer for `given`.
fn as_given(
    found: &mut Solution,
    given: &ModelRepr,
    summed: &exact_sums::Folded,
    opts: &SolveOptions,
) {
    let off = summed.off;
    if off == 0.0 && !summed.loose {
        return;
    }
    let sign = match given.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let judge = |x: Vec<f64>| PointCheck::new(given).ok()?.check(&x).ok();
    let point = found.x.take().and_then(judge);
    let worth = point.as_ref().map(|p| p.objective);
    let out = |b: f64| {
        let b = sign * b - off;
        sign * worth.map_or(b, |v| b.min(sign * v))
    };
    (found.bound, found.root_bound) = (found.bound.map(out), found.root_bound.map(out));
    (found.x, found.objective) = (point.map(|p| p.x), worth);
    if found.status == SolveStatus::Unbounded && summed.loose {
        found.status = SolveStatus::Unresolved;
    }
    if found.status == SolveStatus::Optimal {
        let closed = |(v, b)| linear::gap_closed(v, b, opts);
        if !worth.zip(found.bound).is_some_and(closed) {
            found.status = SolveStatus::Unresolved;
        }
    }
}

/// `found` for `given` with its angles in another form ([`forms`]), which has other values for
/// points that are outside of the bounds by a tolerance: as an answer for `given`.
fn of_angles(found: &mut Solution, given: &ModelRepr, opts: &SolveOptions) {
    let unbounded = found.status == SolveStatus::Unbounded;
    let every_point = exact_sums::Folded {
        loose: true,
        ..Default::default()
    };
    as_given(found, given, &every_point, opts);
    if unbounded {
        found.status = SolveStatus::Unbounded; // inside of the bounds the forms are the same
    }
}

/// `b - off` for a minimum, `b + off` for a maximum: a bound of a model whose objective may be
/// `off` away from that of the bound `b`.
fn weaker(off: f64, sense: ObjectiveSense) -> impl Fn(f64) -> f64 + 'static {
    move |b| match sense {
        _ if off == 0.0 => b,
        ObjectiveSense::Minimize => (b - off).next_down(),
        ObjectiveSense::Maximize => (b + off).next_up(),
    }
}

/// `model`, the one of `summed` or `given` itself, stands for `given`.
fn stands_for_given<'m>(
    model: &'m ModelRepr,
    given: &'m ModelRepr,
    summed: &exact_sums::Folded,
) -> Stands<'m> {
    let bound = weaker(summed.off, given.objective_sense);
    stands_for(model, given, Columns::First, first(given.n_vars), bound)
}

/// `opts` for a model with `numbers` as fixed columns after the others.
fn with_numbers(numbers: &[f64], opts: SolveOptions) -> SolveOptions {
    if numbers.is_empty() {
        return opts;
    }
    let to: Arc<[f64]> = numbers.into();
    SolveOptions {
        start: opts.start.map(|x| [&x[..], numbers].concat()),
        finder: (opts.finder).map(|f| f.then(move |x| [x, &to[..]].concat())),
        ..opts
    }
}

/// `opts` with the caller's points in the columns of `less`.
fn with_points_of(less: &Arc<Shrunk>, opts: SolveOptions) -> SolveOptions {
    let to = Arc::clone(less);
    SolveOptions {
        start: opts.start.map(|x| less.part(&x)),
        finder: opts.finder.map(|f| f.then(move |x| to.part(x))),
        ..opts
    }
}

/// The convex method if `model` is proven convex, else the spatial search, with `rewrite`
/// on the model as [`Rewritten`] writes it.
fn search_as_is(
    model: &ModelRepr,
    opts: &SolveOptions,
    rewrite: bool,
) -> Result<Solution, BuildRefusal> {
    search_with(model, None, opts, rewrite)
}

/// [`search_as_is`], with a form of `model` that the local solver is to read, if that is another:
/// with the same variables and a row for each of its rows.
fn search_with(
    model: &ModelRepr,
    for_local: Option<&ModelRepr>,
    opts: &SolveOptions,
    rewrite: bool,
) -> Result<Solution, BuildRefusal> {
    check_nesting(model)?;
    let started = Instant::now();
    let refusal = |kind| move |detail| BuildRefusal { kind, detail };
    let mut local = PounceLocal::new(for_local.unwrap_or(model))
        .map_err(refusal(RefusalKind::Function))?
        .with_options(&opts.local_options)
        .map_err(refusal(RefusalKind::Option))?;
    let Some(convex) = by_convex(model, &remaining(opts, started), &mut local, true)? else {
        let rest = remaining(opts, started);
        if !rewrite {
            return spatial(model, &rest, &mut local);
        }
        let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
        if let Some(narrow) = ratios::narrowed(model, opts, deadline) {
            let mut rest = remaining(opts, started);
            rest.extra.ratios = false;
            return search_as_is(&narrow, &rest, true);
        }
        if let Some(first) = geometric::solve(model, false, &rest, &mut local) {
            if first.status != SolveStatus::Unresolved {
                return Ok(first);
            }
            return Ok(then_search(first, opts, started, model, |rest| {
                spatial(model, rest, &mut local)
            }));
        }
        if opts.extra.log_space {
            // Half of the time and of the nodes: the form is better for some models and
            // worse for others.
            let mut half = remaining(opts, started);
            half.time_limit = half.time_limit.map(|t| clock::budget(t / 2));
            half.max_nodes /= 2;
            if let Some(first) = geometric::solve(model, true, &half, &mut local) {
                if matches!(
                    first.status,
                    SolveStatus::Optimal | SolveStatus::Infeasible | SolveStatus::Interrupted
                ) {
                    return Ok(first);
                }
                return Ok(then_search(first, opts, started, model, |rest| {
                    spatial(model, rest, &mut local)
                }));
            }
        }
        if let Some(other) = Rewritten::with_cones(model, deadline) {
            let part = (within("with cones"), other.stands_for(model));
            let found = as_convex(model, &other, &mut local, opts, started);
            drop(part);
            if let Some(found) = found {
                let first = other.judge(found, opts, deadline);
                if first.status != SolveStatus::Unresolved {
                    return Ok(first);
                }
                return Ok(then_search(first, opts, started, model, |rest| {
                    spatial(model, rest, &mut local)
                }));
            }
        }
        // As stages with few states. What that leaves open is as open to the other methods.
        let Some(first) = stages::solve(model, &remaining(opts, started), &mut local) else {
            return by_structure(model, &remaining(opts, started), &mut local);
        };
        if first.status != SolveStatus::Unresolved {
            return Ok(first);
        }
        return Ok(then_search(first, opts, started, model, |rest| {
            let mut rest = rest.clone();
            rest.extra.stages = false;
            by_structure(model, &rest, &mut local)
        }));
    };
    if convex.status != SolveStatus::Unresolved {
        return Ok(convex);
    }
    // Valid but open: the spatial search has the rest of the time, from there. It
    // covers fewer functions.
    Ok(then_search(convex, opts, started, model, |rest| {
        spatial(model, rest, &mut local)
    }))
}

/// The spatial search, on half of the box for each change of sign the model allows.
fn spatial(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
) -> Result<Solution, BuildRefusal> {
    let started = Instant::now();
    let (smaller, opts) = match closed_sides(model, opts) {
        Some(found) => {
            let (own, opts) = on_box(model, found, opts.clone());
            (Some(own), opts)
        }
        None => (None, opts.clone()),
    };
    let _form = smaller.as_ref().map(|own| stands_as_it_is(own, model));
    let model = smaller.as_ref().unwrap_or(model);
    // The search needs the time more.
    let share = opts
        .time_limit
        .and_then(|t| started.checked_add(clock::budget(t / 10)));
    let half = symmetry::halved(model, loose(&opts), share);
    let own = remaining(&opts, started);
    let Some(half) = half else {
        return solve_spatial_with(model, &own, Some(local));
    };
    let flips = half.flips.clone();
    let own = with_points_moved(own, model.n_vars, move |x| symmetry::mirror(&flips, x));
    let _part = within("half of the box, the rest is its mirror image");
    let _form = stands_as_it_is(&half.model, model);
    solve_spatial_with(&half.model, &own, Some(local))
}

/// The convex method on `other`, a form of `model`; `None` where that is not proven
/// convex.
///
/// It starts from a point `local` finds in `model` itself: a local solver has more trouble
/// with the norms, and what it finds there may miss the tolerances of the rows as given.
fn as_convex(
    model: &ModelRepr,
    other: &Rewritten,
    local: &mut PounceLocal,
    opts: &SolveOptions,
    started: Instant,
) -> Option<Solution> {
    let form = other.model();
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    if !is_convex_with(form, opts.extra, deadline) {
        return None;
    }
    let mut rest = remaining(opts, started);
    rest.time_limit = Some(clock::budget(
        (rest.time_limit).map_or(FIRST_MAX, |t| FIRST_MAX.min(t / 4)),
    ));
    let part = within(FIRST_POINT);
    let first = first_point(model, &rest, local).ok();
    drop(part);
    let mut rest = remaining(opts, started);
    rest.start = first.and_then(|s| s.x).or(rest.start);
    let rest = other.with_points(rest);
    let mut local = (PounceLocal::new(form).ok()?)
        .with_options(&opts.local_options)
        .ok()?;
    by_convex(form, &rest, &mut local, false).ok()?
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
    let better = |a: f64, b: f64| match sense {
        ObjectiveSense::Minimize => a < b,
        ObjectiveSense::Maximize => a > b,
    };
    if let (Some(a), Some(b), false) = (first.objective, second.objective, closed) {
        if better(a, b) {
            (second.x, second.objective) = (first.x.clone(), first.objective);
        }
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
    // #1296: either search's bounds were found wrong; the other's proof stands, and this is said.
    second.bound_contradicted |= first.bound_contradicted;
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

/// How far a point that keeps the rows may be from one that ends a proof ([`refuted`]): as far as
/// its variables are known.
const TOLD: f64 = 1e-6;

/// The point of `first` on its rows, if the value that `second` has proved is worse than it by
/// more than the gap: then the proof is wrong.
///
/// On its rows, as what a point misses them by can be worth more than the gap. `2 x^2 = 1e-15`
/// holds within the tolerance at `x = 5e-6`, and a proof that `-x` is -2.2e-8 at least is right.
/// Where the point that keeps the rows can be further than [`TOLD`], there is no telling.
fn refuted(
    first: &Solution,
    second: &Solution,
    model: &ModelRepr,
    opts: &SolveOptions,
) -> Option<CheckedPoint> {
    let (SolveStatus::Optimal, Some(bound)) = (second.status, second.bound) else {
        return None;
    };
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let beats = |v: f64| {
        let gap = opts.abs_gap.max(opts.rel_gap * v.abs());
        sign * (bound - v) > gap.max(1e-6 * v.abs().max(1.0))
    };
    let x = first
        .x
        .as_ref()
        .filter(|_| first.objective.is_some_and(beats))?;
    let check = PointCheck::new(model).ok()?;
    let mut check = (check.switched(opts.switched)).completed(opts.completion.clone());
    let p = check.check(x).ok()?;
    let near = check.settled(&p).filter(|s| s.off <= TOLD)?;
    Some(near.point).filter(|p| beats(p.objective))
}

/// [`combine`], and no proof where the point of `first` says otherwise.
fn joined(first: Solution, second: Solution, model: &ModelRepr, opts: &SolveOptions) -> Solution {
    let wrong = refuted(&first, &second, model, opts);
    let bound = first.bound;
    let mut both = combine(first, second, model.objective_sense);
    if let Some(p) = wrong {
        if let Some(log) = &opts.log {
            log.line(&format!(
                "the proof does not hold: a point from before is worth {}",
                p.objective
            ));
        }
        (both.x, both.objective) = (Some(p.x), Some(p.objective));
        (both.status, both.bound) = (SolveStatus::Unresolved, bound);
        (both.root_bound, both.bound_contradicted) = (None, true);
    }
    both
}

/// `first`, an answer that is open, and `second`, a search from its point with what it left of
/// `opts`: the time limit and `max_nodes` are for both together (#3017). `first` alone where
/// `second` refuses the model or has no node left.
///
/// The start of `opts` may be a better point: a method that looks for its own one need not have
/// come as far as the one before it.
fn then_search(
    mut first: Solution,
    opts: &SolveOptions,
    started: Instant,
    model: &ModelRepr,
    second: impl FnOnce(&SolveOptions) -> Result<Solution, BuildRefusal>,
) -> Solution {
    let mut rest = remaining(opts, started);
    rest.start = match (&first.x, first.objective, &rest.start) {
        (Some(x), Some(objective), Some(given)) if x != given => {
            let (x, excess) = (x.clone(), 0.0);
            let point = CheckedPoint {
                x,
                objective,
                excess,
            };
            Some(better_start(model, &rest, &point))
        }
        (x, _, _) => x.clone().or(rest.start),
    };
    rest.max_nodes = rest.max_nodes.saturating_sub(first.nodes);
    // A limit of 0 that `first` has not touched still gives `second` its root.
    if rest.max_nodes == 0 && first.nodes > 0 {
        first.status = SolveStatus::NodeLimit;
        return first;
    }
    let second = match second(&rest) {
        Ok(second) => second,
        Err(why) => {
            if why.kind == RefusalKind::Deadline && first.status == SolveStatus::Unresolved {
                first.status = SolveStatus::TimeLimit;
            }
            return first;
        }
    };
    let mut both = joined(first, second, model, opts);
    // The bound of the one may meet the point of the other.
    let open = !matches!(both.status, SolveStatus::Infeasible | SolveStatus::Optimal);
    if let (true, Some(v), Some(b)) = (open, both.objective, both.bound) {
        if linear::gap_closed(v, b, opts) {
            both.status = SolveStatus::Optimal;
        }
    }
    both
}

/// `model` by semidefinite relaxations; without a scale, by the faces of its box or of those of its
/// blocks; by prices on the rows that link its parts; and by the search.
fn by_structure(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
) -> Result<Solution, BuildRefusal> {
    let started = Instant::now();
    let look = |m: &ModelRepr, o: &SolveOptions, l: &mut PounceLocal| spatial(m, o, l).ok();
    let first = switched::solve(model, opts, local)
        .or_else(|| scale::by_faces(model, &remaining(opts, started), solve))
        .or_else(|| linked::solve(model, opts, local, look))
        .or_else(|| timestep::solve(model, &remaining(opts, started), local))
        .or_else(|| one_sided::solve(model, &remaining(opts, started), local));
    let Some(first) = first else {
        return by_the_tree(model, &remaining(opts, started), local);
    };
    if first.status != SolveStatus::Unresolved {
        return Ok(first);
    }
    Ok(then_search(first, opts, started, model, |rest| {
        by_the_tree(model, rest, local)
    }))
}

/// `model` by the spatial search, rewritten where that helps.
fn by_the_tree(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
) -> Result<Solution, BuildRefusal> {
    let started = Instant::now();
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    let Some(other) = Rewritten::of(model, deadline) else {
        return spatial(model, &remaining(opts, started), local);
    };
    // Rows as they were can close a side that the shorter ones leave open. The box is for the
    // variables of `model` alone: a point of it that is best is there, and with the values of the
    // other columns it is one of the rewritten model. What those stand for may not be the same in
    // two rewritten models, even if they have as many.
    let mut rest = remaining(opts, started);
    let found = (other.is_shorter()).then(|| closed_sides(model, &rest));
    let narrow = found.flatten().map(|found| {
        let (boxed, moved) = on_box(model, found, rest.clone());
        rest = SolveOptions {
            time_limit: remaining(opts, started).time_limit,
            ..moved
        };
        let mut own = other.model().clone();
        for (v, w) in own.variables.iter_mut().zip(&boxed.variables) {
            (v.lb[0], v.ub[0]) = (v.lb[0].max(w.lb[0]), v.ub[0].min(w.ub[0]));
        }
        own
    });
    // A number of the rewritten model may be too large for the search.
    let rest = other.with_points(rest);
    let part = (within("rewritten"), other.stands_for(model));
    let _form = (narrow.as_ref()).map(|own| stands_as_it_is(own, other.model()));
    let own = narrow.as_ref().unwrap_or(other.model());
    let found = search_with(own, other.for_local(), &rest, false);
    drop(part);
    match found {
        Ok(found) => Ok(other.judge(found, opts, deadline)),
        Err(_) => spatial(model, &remaining(opts, started), local),
    }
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

    /// `min (x - 2)^2 + (y - 2)^2` with `x^2 <= 9 b` and `y <= 3 (1 - b)`, or the maximum of
    /// the negative. The optimum is 4, at `(0, 2)` and at `(2, 0)`.
    fn beside_a_square(maximize: bool) -> ModelRepr {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, -3.0, 3.0).unwrap();
        let y = m.add_var(VarType::Continuous, 0.0, 3.0).unwrap();
        let b = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
        m.add_constraint(f64::NEG_INFINITY, x * x - 9.0 * b, 0.0)
            .unwrap();
        m.add_constraint(f64::NEG_INFINITY, y + 3.0 * b, 3.0)
            .unwrap();
        let e = (x - 2.0) * (x - 2.0) + (y - 2.0) * (y - 2.0);
        let sense = match maximize {
            true => ObjectiveSense::Maximize,
            false => ObjectiveSense::Minimize,
        };
        m.set_objective(sense, if maximize { -1.0 * e } else { e })
            .unwrap();
        crate::kept::Kept::of(&m, None).split().0
    }

    #[test]
    fn a_point_beside_the_search_is_kept() {
        let model = beside_a_square(false);
        let point = |objective| CheckedPoint {
            x: vec![1.0],
            objective,
            excess: 0.0,
        };
        let of = |status, objective: Option<f64>, bound| Solution {
            status,
            objective,
            x: objective.map(|_| vec![0.0]),
            bound,
            ..unstarted(&model, &SolveOptions::default())
        };
        let least = ObjectiveSense::Minimize;
        let open = with_point(
            of(SolveStatus::TimeLimit, Some(5.0), Some(1.0)),
            &point(3.0),
            least,
        );
        assert_eq!((open.objective, open.bound), (Some(3.0), Some(1.0)));
        assert_eq!(
            (open.status, open.x),
            (SolveStatus::TimeLimit, Some(vec![1.0]))
        );
        // It is no better, or better by less than the gap at which the search stopped.
        let same = with_point(
            of(SolveStatus::Optimal, Some(3.0), Some(3.0)),
            &point(3.0),
            least,
        );
        assert_eq!(
            (same.status, same.x),
            (SolveStatus::Optimal, Some(vec![0.0]))
        );
        let most = ObjectiveSense::Maximize;
        let near = of(SolveStatus::Optimal, Some(3.0), Some(3.0002));
        let near = with_point(near, &point(3.0001), most);
        assert_eq!(
            (near.status, near.objective),
            (SolveStatus::Optimal, Some(3.0001))
        );
        assert_eq!(near.bound, Some(3.0002));
        // It shows that a claim was wrong.
        for wrong in [
            of(SolveStatus::Infeasible, None, None),
            of(SolveStatus::Optimal, Some(3.0), Some(3.0)),
        ] {
            let s = with_point(wrong, &point(4.0), most);
            assert_eq!(
                (s.status, s.objective),
                (SolveStatus::Unresolved, Some(4.0))
            );
            assert!(s.bound.is_none() && s.bound_contradicted);
        }
    }

    /// #2999: a point that misses `x^2 <= 0` by 3e-8 is worth 3.9993, and the search closed on
    /// that value. On its row it is worth 4, which is 1.8 gaps from the bound.
    #[test]
    fn a_proof_holds_for_the_point_on_its_rows() {
        for maximize in [false, true] {
            let sign = if maximize { -1.0 } else { 1.0 };
            let model = beside_a_square(maximize);
            let opts = SolveOptions::default();
            let once = by_method(&model, &opts).unwrap();
            assert_eq!(once.status, SolveStatus::Optimal);
            assert!(sign * once.objective.unwrap() < 4.0 - 4e-4, "{once:?}");
            assert!(point_on_rows(&model, &once, &opts).is_some());

            let by_convex = solve_if_convex(&model, &opts, None).unwrap().unwrap();
            for s in [solve(&model, &opts).unwrap(), by_convex] {
                assert_eq!(s.status, SolveStatus::Optimal);
                let (value, bound) = (sign * s.objective.unwrap(), sign * s.bound.unwrap());
                assert!((value - 4.0).abs() < 1e-4, "{s:?}");
                assert!(bound <= 4.0 + 1e-9 && bound >= 4.0 - 4.1e-4, "{s:?}");
                assert!(point_on_rows(&model, &s, &opts).is_none());
                assert!(s.nodes > once.nodes);
            }
        }
    }

    /// #2999: what the first search has proved is not lost where the second does not get there.
    #[test]
    fn the_first_answer_stands_without_a_second_proof() {
        let model = beside_a_square(false);
        let opts = SolveOptions::default();
        let once = by_method(&model, &opts).unwrap();
        let p = point_on_rows(&model, &once, &opts).unwrap();
        for more in [0, 1] {
            let few = SolveOptions {
                max_nodes: once.nodes + more,
                ..SolveOptions::default()
            };
            let s = again_from(p.clone(), &model, once.clone(), &few);
            assert_eq!(
                (s.status, s.objective, s.bound, &s.x),
                (once.status, once.objective, once.bound, &once.x)
            );
            assert!(s.nodes >= once.nodes, "{s:?}");
        }
        let s = again_from(p, &model, once.clone(), &opts);
        assert!(s.objective > once.objective && s.nodes > once.nodes);
    }

    /// #2610: the second search goes on from the tree of the first. Where that does not do, it
    /// begins at the root as without the tree, so no proof is lost.
    #[test]
    fn the_second_search_goes_on_from_the_first() {
        let (mut fewer, mut both_proved, mut searched) = (0, 0, 0);
        for (phase, size, gap) in [
            (0.0, 1.0, 1e-4),
            (8.88, 1.0, 1e-4),
            (13.32, 1.0, 1e-4),
            (14.8, 0.3, 1e-5),
            (19.24, 0.3, 1e-4),
            (21.46, 0.3, 1e-4),
        ] {
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, -3.0, 3.0).unwrap();
            let y = m.add_var(VarType::Continuous, 0.0, 3.0).unwrap();
            let b = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
            m.add_constraint(f64::NEG_INFINITY, x * x - 9.0 * b, 0.0)
                .unwrap();
            m.add_constraint(f64::NEG_INFINITY, y + 3.0 * b, 3.0)
                .unwrap();
            // Waves beside it that take a tree.
            let z = m.add_var(VarType::Continuous, -4.0, 4.0).unwrap();
            let w = m.add_var(VarType::Continuous, -4.0, 4.0).unwrap();
            let waves = (2.0 * z + w + phase).sin() * (z - 2.0 * w).cos();
            let cost = (x - 2.0).pow(2.0) + (y - 2.0).pow(2.0) + size * waves + 0.05 * (z * w);
            m.set_objective(ObjectiveSense::Minimize, cost + 1.0)
                .unwrap();
            let model = crate::kept::Kept::of(&m, None).split().0;
            let run = |memory: Option<SearchMemory>| {
                let opts = SolveOptions {
                    memory,
                    deterministic: true,
                    rel_gap: gap,
                    ..SolveOptions::default()
                };
                let first = by_method(&model, &opts).unwrap();
                let p = point_on_rows(&model, &first, &opts)?;
                let s = again_from(p, &model, first.clone(), &opts);
                let proved = point_on_rows(&model, &s, &opts).is_none();
                Some((proved, s.nodes, s.objective.unwrap(), s.bound.unwrap()))
            };
            let Some(anew) = run(None) else { continue };
            let on = run(Some(SearchMemory::of_trees())).unwrap();
            searched += 1;
            assert!(on.0 || !anew.0, "a proof is lost: {on:?} {anew:?}");
            if on.0 && anew.0 {
                both_proved += 1;
                assert!((on.2 - anew.2).abs() <= 2.0 * gap * anew.2.abs().max(1.0));
                assert!(on.3.max(anew.3) <= on.2.min(anew.2) + 1e-6);
            }
            fewer += usize::from(on.0 && on.1 < anew.1);
        }
        assert!(
            searched >= 4 && both_proved >= 2,
            "{searched} {both_proved}"
        );
        assert!(fewer >= 2, "{fewer} of {searched}");
    }

    /// #3017: both forms of a model of integers with functions are tried and one goes on, and
    /// `max_nodes` is for the three searches together.
    #[test]
    fn a_race_keeps_to_the_node_limit() {
        // Sites on a ring, no chosen one with two chosen neighbours, and a gain that is largest
        // where two of four neighbours are chosen.
        let n = 9;
        let mut m = Model::new();
        let x: Vec<_> = (0..n)
            .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
            .collect();
        let at = |i: usize| x[i % n];
        for i in 0..n {
            let row = at(i) * (at(i + 1) + at(i + n - 1) + at(i + 3));
            m.add_constraint(f64::NEG_INFINITY, row, 1.0).unwrap();
        }
        let gain = |i: usize| {
            let near: Expr = [0, 1, 3, 4]
                .map(|k| Expr::from(at(i + k)))
                .into_iter()
                .sum();
            let off = near - 1.7 - 0.1 * i as f64;
            (-1.0 * off.clone() * off).exp()
        };
        m.set_objective(ObjectiveSense::Maximize, (0..n).map(gain).sum::<Expr>())
            .unwrap();
        let model = crate::kept::Kept::of(&m, None).split().0;
        assert!(
            !is_convex_with(&model, SolveOptions::default().extra, None)
                && products::expanded(&model, None).is_some()
        );
        let with = |max_nodes: usize| {
            let opts = SolveOptions {
                max_nodes,
                deterministic: true,
                ..SolveOptions::default()
            };
            solve(&model, &opts).unwrap()
        };
        let whole = with(usize::MAX);
        assert_eq!(whole.status, SolveStatus::Optimal);
        let mut stopped = 0;
        for most in [0, 1, 2, 3, 5, 8, 13, 21, 34] {
            let s = with(most);
            // The MILP engine solves its root under any limit.
            assert!(s.nodes <= most.max(1), "{} nodes of {most}", s.nodes);
            assert!(s.bound.is_none_or(|b| b >= whole.objective.unwrap() - 1e-6));
            stopped += usize::from(s.status == SolveStatus::NodeLimit);
        }
        assert!(stopped >= 5, "{stopped} of the limits were met: {whole:?}");
    }

    /// #3017: the nodes of a search that ends open are not there for the one that follows.
    #[test]
    fn a_search_has_the_nodes_that_the_one_before_left() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, 1.0 * x).unwrap();
        let model = crate::kept::Kept::of(&m, None).split().0;
        let answer = solve(&model, &SolveOptions::default()).unwrap();
        for (most, used, left) in [
            (10, 4, Some(6)),
            (10, 10, None),
            (10, 12, None),
            (0, 0, Some(0)),
            (usize::MAX, 7, Some(usize::MAX - 7)),
        ] {
            let opts = SolveOptions {
                max_nodes: most,
                ..SolveOptions::default()
            };
            let first = Solution {
                status: SolveStatus::Unresolved,
                nodes: used,
                ..answer.clone()
            };
            let (now, mut given) = (Instant::now(), None);
            let both = then_search(first, &opts, now, &model, |rest| {
                given = Some(rest.max_nodes);
                Ok(Solution {
                    nodes: 1,
                    ..answer.clone()
                })
            });
            assert_eq!(given, left);
            let (status, nodes) = match left {
                Some(_) => (SolveStatus::Optimal, used + 1),
                None => (SolveStatus::NodeLimit, used),
            };
            assert_eq!((both.status, both.nodes), (status, nodes));
            assert!(both.x.is_some());
        }
    }

    /// Two searches end open, and the bound of the one is as good as the point of the other.
    #[test]
    fn a_bound_and_a_point_of_two_searches_make_a_proof() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, 1.0 * x).unwrap();
        let model = crate::kept::Kept::of(&m, None).split().0;
        let answer = solve(&model, &SolveOptions::default()).unwrap();
        for (first, second, closed) in [
            ((3.0, 2.0), (2.0, 1.0), true),
            ((2.0, 1.0), (3.0, 1.9999), true),
            ((3.0, 1.9), (2.0, 1.0), false),
        ] {
            let open = |(v, b): (f64, f64)| Solution {
                status: SolveStatus::TimeLimit,
                objective: Some(v),
                bound: Some(b),
                x: Some(vec![v]),
                ..answer.clone()
            };
            let (now, opts) = (Instant::now(), SolveOptions::default());
            let both = then_search(open(first), &opts, now, &model, |_| Ok(open(second)));
            assert_eq!(both.status == SolveStatus::Optimal, closed);
            assert_eq!(both.x, Some(vec![2.0]));
        }
    }

    /// What the first search knows is not lost on the way to the second: the better point is its
    /// start, and a point of the model that is better than a proven value ends the proof. A point
    /// that is better by what it misses its rows by does not.
    #[test]
    fn a_point_from_before_ends_a_wrong_proof() {
        for sense in [ObjectiveSense::Minimize, ObjectiveSense::Maximize] {
            let sign = if sense == ObjectiveSense::Minimize {
                1.0
            } else {
                -1.0
            };
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
            let y = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
            m.add_constraint(0.0, y * y, 1e-15).unwrap();
            m.set_objective(sense, sign * (x - y)).unwrap();
            let model = crate::kept::Kept::of(&m, None).split().0;
            let answer = solve(&model, &SolveOptions::default()).unwrap();
            let found = |status, at: [f64; 2], bound: f64| Solution {
                status,
                objective: Some(sign * (at[0] - at[1])),
                bound: Some(sign * bound),
                x: Some(at.to_vec()),
                ..answer.clone()
            };
            use SolveStatus::{Optimal, Unresolved};
            for (given, first, second, start, holds) in [
                // The start is better than the point of the first search, and the other way round.
                ([1.0, 0.0], [3.0, 0.0], 1.0, 1.0, true),
                ([3.0, 0.0], [1.0, 0.0], 1.0, 1.0, true),
                ([3.0, 0.0], [1.0, 0.0], 2.0, 1.0, false),
                // `y^2` is 1e-10 there, as the tolerance allows, and the value better by 1e-5.
                ([3.0, 0.0], [1.0, 1e-5], 1.0, 1.0, true),
            ] {
                let opts = SolveOptions {
                    start: Some(given.to_vec()),
                    rel_gap: 1e-6,
                    ..SolveOptions::default()
                };
                let mut from = None;
                let first = found(Unresolved, first, -7.0);
                let both = then_search(first, &opts, Instant::now(), &model, |rest| {
                    from = rest.start.as_ref().map(|x| x[0]);
                    Ok(found(Optimal, [second, 0.0], second))
                });
                assert_eq!(from, Some(start));
                assert_eq!(both.status == Optimal, holds, "{both:?}");
                assert_eq!(both.bound_contradicted, !holds);
                let bound = if holds { second } else { -7.0 };
                assert_eq!(both.bound, Some(sign * bound));
                assert!(
                    (sign * both.objective.unwrap() - 1.0).abs() < 1e-12,
                    "{both:?}"
                );
            }
        }
    }

    /// `x + 1.0000000000045521 = log1p(tanh(norm_cdf(6.82 x)))` holds at `x = -1`, but for the last
    /// digit of the number. Interval propagation took that digit for a reason to cut -1 off, and
    /// with it all values of `y` from 0.1219 to 0.1823: -3.9088 was "proved", and -3.93903 is right.
    #[test]
    fn the_last_digit_of_a_number_cuts_no_point_off() {
        let open = f64::INFINITY;
        let mut m = Model::new();
        let y = m.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
        let x = m.add_var(VarType::Continuous, -1.0, 2.0).unwrap();
        let small = (6.82 * x).norm_cdf().tanh().log1p();
        m.add_constraint(0.0, x + small * -1.0 + 1.0000000000045521, 0.0)
            .unwrap();
        let bent = (0.25 * (-1.5 * x + 0.48 * y).pow(5.0)).sinh().pow(2.0);
        let angle = (-0.1 * y).acos().abs().signed_pow(1.852);
        let both = bent * -0.5 + angle * -1.0;
        m.add_constraint(-29.82, both.clone(), open).unwrap();
        m.add_constraint(-open, both, -14.5).unwrap();
        m.set_objective(ObjectiveSense::Minimize, 0.5 * y + 4.0 * x)
            .unwrap();
        let model = crate::kept::Kept::of(&m, None).split().0;
        let best = -3.939031750028747;
        // From a start that is as poor as the value that was proved, too, and by the tree alone.
        for (start, alone) in [(None, false), (None, true), (Some(0.18230136), true)] {
            let mut opts = SolveOptions {
                rel_gap: 1e-6,
                start: start.map(|y| vec![y, -1.0]),
                ..SolveOptions::default()
            };
            (opts.extra.second_order, opts.extra.one_sided) = (!alone, !alone);
            let s = solve(&model, &opts).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal);
            let (value, bound) = (s.objective.unwrap(), s.bound.unwrap());
            assert!(bound <= best + 1e-8, "{bound}");
            assert!((value - best).abs() < 1e-5, "{value}");
        }
    }

    /// The multipliers of one local solve prove its point, in either sense.
    #[test]
    fn a_continuous_convex_model_needs_no_search() {
        for maximize in [false, true] {
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, -5.0, 5.0).unwrap();
            let y = m.add_var(VarType::Continuous, -5.0, 5.0).unwrap();
            m.add_constraint(f64::NEG_INFINITY, x * x + y * y, 1.0)
                .unwrap();
            m.add_constraint(-0.5, x - y, 0.5).unwrap();
            let e = 3.0 * x + y + (0.5 * x).exp();
            let sense = match maximize {
                true => ObjectiveSense::Maximize,
                false => ObjectiveSense::Minimize,
            };
            m.set_objective(sense, if maximize { -1.0 * e } else { e })
                .unwrap();
            let model = crate::kept::Kept::of(&m, None).split().0;
            let s = solve(&model, &SolveOptions::default()).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal);
            assert_eq!((s.method, s.nodes), (SolveMethod::Convex, 0));
            assert!((s.objective.unwrap() - s.bound.unwrap()).abs() < 1e-5);
            // The best point of a grid on the two arcs and the two lines.
            let value = |x: f64, y: f64| 3.0 * x + y + (0.5 * x).exp();
            let best = (0..400_000)
                .map(|k| (f64::from(k) * std::f64::consts::TAU / 4e5).sin_cos())
                .filter(|(y, x)| (x - y).abs() <= 0.5)
                .map(|(y, x)| value(x, y))
                .fold(f64::INFINITY, f64::min);
            let own = s.objective.unwrap() * if maximize { -1.0 } else { 1.0 };
            assert!((own - best).abs() < 1e-4, "{own} {best}");
        }
    }

    /// A point refutes a proof that there is none; it leaves any other answer's bound.
    #[test]
    fn a_point_against_a_proof_of_infeasibility() {
        for (said, bound, then) in [
            (SolveStatus::Infeasible, None, SolveStatus::Unresolved),
            (SolveStatus::TimeLimit, Some(-1.0), SolveStatus::TimeLimit),
        ] {
            let mut s = unstarted(
                &crate::kept::Kept::of(&Model::new(), None).split().0,
                &SolveOptions::default(),
            );
            (s.status, s.bound, s.root_bound) = (said, bound, bound);
            let p = CheckedPoint {
                x: vec![1.0],
                objective: 2.0,
                excess: 5e-7,
            };
            let refuted = (said == SolveStatus::Infeasible).then_some(s.method);
            fall_back(&mut s, p, &SolveOptions::default());
            assert_eq!(s.refuted, refuted);
            assert_eq!((s.status, s.bound, s.root_bound), (then, bound, bound));
            assert_eq!((s.x, s.objective), (Some(vec![1.0]), Some(2.0)));
        }
    }

    /// Three equations of two variables leave one point, and a local solve keeps them to their
    /// tolerance only. What answers first has to answer again from the point on the rows.
    #[test]
    fn a_value_that_no_point_on_the_rows_has_is_not_the_answer() {
        for (k, quartic) in [0.0, 0.1, -0.1].into_iter().enumerate() {
            for lean in [-2.0, -1.0, 1.0, 2.0, 3.0] {
                for (sense, curve) in [
                    (ObjectiveSense::Minimize, 1.0),
                    (ObjectiveSense::Maximize, 1.0),
                    (ObjectiveSense::Maximize, -1.0),
                ] {
                    let mut m = Model::new();
                    let x = m.add_var(VarType::Continuous, 0.0, 4.0).unwrap();
                    let y = m.add_var(VarType::Continuous, 0.0, 4.0).unwrap();
                    for (a, b, c) in [(2.0, -3.0, 2.0), (-1.0, 2.0, -1.0), (-1.0, 3.0, -1.0)] {
                        m.add_constraint(c, a * x + b * y, c).unwrap(); // at (1, 0) alone
                    }
                    let far = curve * ((x - 1.5).pow(2.0) + (y - 1.5).pow(2.0));
                    m.set_objective(sense, lean * x + y + far + quartic * x.pow(4.0))
                        .unwrap();
                    let want = lean + 2.5 * curve + quartic;
                    let opts = SolveOptions {
                        rel_gap: 1e-8,
                        ..SolveOptions::default()
                    };
                    let model = crate::kept::Kept::of(&m, None).split().0;
                    let s = solve(&model, &opts).unwrap();
                    assert_eq!(s.status, SolveStatus::Optimal, "{k} {lean} {curve}");
                    let off = (s.objective.unwrap() - want).abs();
                    // A move that costs less than the tolerance of the rows is not made.
                    let most = 1.01e-6 * want.abs().max(1.0);
                    assert!(off < most, "{k} {lean} {curve} {sense:?}: {off}");
                }
            }
        }
    }

    /// Every method says when it knew the bound of its root, and none after its end.
    #[test]
    fn a_bound_without_a_branch_is_the_one_of_the_root() {
        // By every pair of variables, and by the second derivatives.
        for power in [2.0, 4.0] {
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, 0.1, 2.0).unwrap();
            let cost = match power {
                2.0 => -1.0 * x.pow(2.0),
                _ => x.pow(4.0) - x.pow(2.0),
            };
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            let model = crate::kept::Kept::of(&m, None).split().0;
            let began = Instant::now();
            let s = solve(&model, &SolveOptions::default()).unwrap();
            assert_eq!((s.status, s.nodes), (SolveStatus::Optimal, 0));
            assert!(s.bound.is_some() && s.root_bound == s.bound, "{power}");
            assert!(s.root_time(began).is_some_and(|t| t <= began.elapsed()));
        }
    }

    #[test]
    fn the_time_of_the_root_is_known() {
        let sin = |x: Var| (3.0 * x).sin();
        for (method, integer, curved, wavy) in [
            (SolveMethod::Linear, false, 0.0, 0.0),
            (SolveMethod::Linear, true, 0.0, 0.0),
            (SolveMethod::Convex, false, 1.0, 0.0),
            (SolveMethod::Convex, true, 1.0, 0.0),
            (SolveMethod::Spatial, false, 0.0, 1.0),
            (SolveMethod::Spatial, true, 0.0, 1.0),
        ] {
            let mut m = Model::new();
            let kind = match integer {
                true => VarType::Integer,
                false => VarType::Continuous,
            };
            let x = m.add_var(kind, -5.0, 5.0).unwrap();
            let y = m.add_var(VarType::Continuous, -5.0, 5.0).unwrap();
            m.add_constraint(0.7, x + 2.0 * y, 3.4).unwrap();
            let e = match (curved, wavy) {
                (0.0, 0.0) => x + y,
                (0.0, _) => sin(x) * y,
                _ => (x - 0.4) * (x - 0.4) + y.exp(),
            };
            m.set_objective(ObjectiveSense::Minimize, e).unwrap();
            let model = crate::kept::Kept::of(&m, None).split().0;
            let began = Instant::now();
            let mut s = solve(&model, &SolveOptions::default()).unwrap();
            let all = began.elapsed();
            assert_eq!((s.method, s.status), (method, SolveStatus::Optimal));
            let time = s.root_time(began).expect("a bound of the root");
            assert!(
                time <= all,
                "{method:?}, integers {integer}: {time:?} of {all:?}"
            );
            s.root_bound = None; // as when a proof is withdrawn
            assert_eq!(s.root_time(began), None);
        }
    }

    /// The point needs no tolerance, so the method that says there is none has a defect.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "called the model infeasible")]
    fn a_wrong_proof_of_infeasibility_is_loud() {
        let empty = crate::kept::Kept::of(&Model::new(), None).split().0;
        let mut s = unstarted(&empty, &SolveOptions::default());
        s.status = SolveStatus::Infeasible;
        let p = CheckedPoint {
            x: vec![1.0],
            objective: 2.0,
            excess: 0.0,
        };
        fall_back(&mut s, p, &SolveOptions::default());
    }

    /// Linear rows alone give a point, whatever the objective is.
    #[test]
    fn a_point_to_fall_back_on() {
        let mut m = Model::new();
        let x: Vec<Var> = (0..6)
            .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
            .collect();
        for k in 0..2 {
            let one = x[3 * k] + x[3 * k + 1] + x[3 * k + 2];
            m.add_constraint(1.0, one, 1.0).unwrap();
        }
        m.set_objective(ObjectiveSense::Minimize, x[0] * x[3] + 2.0 * x[1] * x[4])
            .unwrap();
        let model = |m: &Model| crate::kept::Kept::of(m, None).split().0;
        let p = some_point(&model(&m), &SolveOptions::default()).unwrap();
        assert_eq!(p.x.iter().sum::<f64>(), 2.0);
        // The same cost in a row of its own, as an equation and as an inequality.
        let t = m
            .add_var(VarType::Continuous, f64::NEG_INFINITY, f64::INFINITY)
            .unwrap();
        let cost = 1.0 + x[0] * x[3] + 2.0 * x[1] * x[4];
        let row = m.add_constraint(0.0, t - cost, 0.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, 3.0 * t).unwrap();
        for upper in [0.0, f64::INFINITY] {
            m.set_sides(row, 0.0, upper).unwrap();
            let p = some_point(&model(&m), &SolveOptions::default()).unwrap();
            assert_eq!(p.x[..6].iter().sum::<f64>(), 2.0);
            assert!(p.x[6] >= 1.0 && p.objective == 3.0 * p.x[6]);
        }
        m.add_constraint(f64::NEG_INFINITY, x[0] * x[1], 0.0)
            .unwrap();
        assert!(some_point(&model(&m), &SolveOptions::default()).is_none());
    }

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
            root_bound: None,
            root_at: None,
            infeasible_how: None,
            refuted: None,
            bound_contradicted: false,
            warning: None,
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
