//! A continuous convex model by one local solve.
//!
//! The multipliers at its end give a bound (Falk 1969), which is the optimal value where the
//! solve is exact. So the answer is one run of POUNCE, and its multipliers, residuals and
//! iterations are those of the answer, which a search cannot say of any of its runs.

use crate::exact_sums::{exact_sums, with_columns};
use crate::pounce_local::{Duals, LocalRun, PounceLocal};
use crate::rewrite::Rewritten;
use crate::{as_given, curves, falls, linear, point_on_rows, remaining, rewrite, with_numbers};
use discopt_core::bnb::convex_solve::prove_convex_with;
use discopt_core::bnb::in_tree_presolve::one_per_scalar;
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_build::{domain_box, with_domain_rows, BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{
    check_nesting, Solution, SolveMethod, SolveOptions, SolveStatus,
};
use discopt_core::clock::{self, Instant};
use discopt_core::debug;
use discopt_core::expr::{ModelRepr, ObjectiveSense, VarInfo, VarType};
use std::collections::HashMap;
use std::time::Duration;

/// How far from 0 a coordinate starts that the model leaves open: `exp` and `log` overflow
/// from far away.
const START_MAX: f64 = 10.0;
/// Where a coordinate without bounds starts: at 0 many functions have no slope.
const START_FREE: f64 = 0.5;

/// The answer of [`solve_convex_once`].
#[derive(Debug, Clone)]
pub struct OnePoint {
    /// The point and its bound.
    pub solution: Solution,
    /// The run it is from. Its multipliers are those of the constraints as given, one per
    /// scalar row in their order, and of the bounds as declared. `None` where the objective has
    /// no end, which takes no run to say.
    pub run: Option<LocalRun>,
    /// A variable that rests where a function of it ends, as at 2 for `sqrt(x - 2)`, and not at
    /// a bound of its own. No multipliers of the model as declared are known then: `run` has
    /// one for that end.
    pub at_domain_end: Option<usize>,
}

/// Solve a continuous model that is proven convex within `prove_time` by one local solve, from
/// `opts.start` and the multipliers `from` if they are given.
///
/// An answer whose bound does not close the gaps of `opts` is [`SolveStatus::Unresolved`], with
/// its point: another method can go on from it. A model whose objective has no end along columns
/// that occur only linearly, or that is convex and has none along a curve, is answered without a
/// local solve, which would stop wherever its steps had taken it by then, and the first without a
/// proof that it is convex. `Ok(None)` for any other model, a linear one, and a solve without a
/// point.
pub fn solve_convex_once(
    model: &ModelRepr,
    opts: &SolveOptions,
    prove_time: Option<Duration>,
    from: Option<&Duals>,
) -> Result<Option<OnePoint>, BuildRefusal> {
    let _scope = opts.scope();
    let started = Instant::now();
    if (model.variables.iter()).any(|v| v.var_type != VarType::Continuous) {
        return Ok(None);
    }
    let refusal = |kind| move |detail| BuildRefusal { kind, detail };
    let expanded = (one_per_scalar(model).transpose()).map_err(refusal(RefusalKind::Array))?;
    let model = expanded.as_ref().unwrap_or(model);
    if linear::is_linear(model) {
        return Ok(None);
    }
    let folded = (check_nesting(model).is_err()).then(|| rewrite::chains_as_sums(model));
    let model = folded.as_ref().unwrap_or(model);
    let opts = remaining(opts, started);
    let mut found = match with_domain_rows(model) {
        // As the box in [`on_rows`], for an argument of more than one variable.
        Some((own, columns)) => {
            let from = from.map(|d| Duals {
                rows: [&d.rows[..], &vec![0.0; columns.len()]].concat(),
                ..d.clone()
            });
            let mut found = on_rows(&own, &opts, prove_time, from.as_ref())?;
            if let Some(one) = &mut found {
                one.leave_rows(&own, &columns);
            }
            found
        }
        None => on_rows(model, &opts, prove_time, from)?,
    };
    // The value may be one that no point on the rows has: three equations of two variables hold
    // the run to their tolerance only. The caller moves the point and has then no proof.
    if let Some(one) = &mut found {
        if let Some(p) = point_on_rows(model, &one.solution, &opts) {
            one.solution.status = SolveStatus::Unresolved;
            (one.solution.x, one.solution.objective) = (Some(p.x), Some(p.objective));
        }
    }
    // Another method goes on from a point that is not proved.
    if let Some(one) = (found.as_mut()).filter(|one| one.solution.status == SolveStatus::Optimal) {
        debug::at_once("convex", model, &one.solution);
    }
    Ok(found)
}

/// [`solve_convex_once`] on a `model` with one variable per column, whose nesting is no more
/// than the walks of it allow.
fn on_rows(
    model: &ModelRepr,
    opts: &SolveOptions,
    prove_time: Option<Duration>,
    from: Option<&Duals>,
) -> Result<Option<OnePoint>, BuildRefusal> {
    let started = Instant::now();
    let refusal = |kind| move |detail| BuildRefusal { kind, detail };
    let summed = exact_sums(model);
    if let Some((own, numbers)) = summed.inexact.then(|| with_columns(model)).flatten() {
        // The columns and rows of the model as given come first. Multipliers to start from
        // have none for the new columns.
        let mut found = on_rows(
            &own,
            &with_numbers(&numbers, remaining(opts, started)),
            prove_time,
            None,
        )?;
        if let Some(one) = &mut found {
            one.narrow(model.n_vars, model.constraints.len());
        }
        return Ok(found);
    }
    let given = model;
    let model = summed.model.as_ref().unwrap_or(model);
    check_nesting(model)?;
    let _watching = clock::watch(opts.interrupt.clone());
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    let prove_time = prove_time.map(clock::budget); // a share (role 2)
    let prove_by = match (deadline, prove_time.and_then(|t| started.checked_add(t))) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let own = with_numbers(&vec![0.0; summed.added], opts.clone());
    let without_end = |mut solution: Solution| {
        solution.method = SolveMethod::Convex;
        as_given(&mut solution, given, &summed, opts);
        let mut one = OnePoint {
            solution,
            run: None,
            at_domain_end: None,
        };
        one.narrow(given.n_vars, given.constraints.len());
        Ok(Some(one))
    };
    // Convex or not.
    if let Some(answer) = falls::no_end(model, &remaining(&own, started)) {
        return without_end(answer);
    }
    let prove = |m| match prove_convex_with(m, opts.extra, prove_by) {
        Err(why) if why.kind == RefusalKind::Deadline => Ok(None),
        other => other,
    };
    let other;
    // The solve is of the model as given, whatever form the proof is of.
    let (proven, form) = match prove(model)? {
        Some(proven) => (proven, None),
        None => {
            let Some(form) = Rewritten::of(model, prove_by) else {
                return Ok(None);
            };
            other = form;
            let m = other.model();
            let same = |m: &ModelRepr| (m.n_vars, m.constraints.len());
            match (same(m) == same(model)).then(|| prove(m)).transpose()? {
                Some(Some(proven)) => (proven, Some(&other)),
                _ => return Ok(None),
            }
        }
    };
    if let Some(answer) = curves::no_end(model, &remaining(&own, started)) {
        return without_end(answer);
    }
    let mut local = PounceLocal::new(model)
        .map_err(refusal(RefusalKind::Function))?
        .with_options(&opts.local_options)
        .map_err(refusal(RefusalKind::Option))?;
    let time = deadline.map_or(Duration::MAX, |d| {
        d.saturating_duration_since(Instant::now())
    });
    if time.is_zero() || clock::raised() {
        return Ok(None);
    }
    let start = beginning(own.start.as_deref(), proven.bounds());
    // The solve has the box as declared: a multiplier of a bound that only the proof knows
    // would say nothing about the model. The start is in the box of the proof.
    let declared = |of: fn(&VarInfo) -> &Vec<f64>| -> Vec<f64> {
        model.variables.iter().flat_map(|v| of(v).clone()).collect()
    };
    let own_box = (declared(|v| &v.lb), declared(|v| &v.ub));
    // And where a function ends: nothing else keeps an interior point method, whose steps go
    // around a point that is not there, inside of `log(x - 2)` if the optimum is at 2.
    let (mut lo, mut hi) = own_box.clone();
    domain_box(model, &mut lo, &mut hi);
    let from = from.filter(|_| summed.added == 0);
    let Some((x, mut run)) = local.recorded(&start, (&lo, &hi), time, from) else {
        return Ok(None);
    };
    let mut check = PointCheck::new(model).map_err(refusal(RefusalKind::Function))?;
    let Ok(mut point) = check.check(&x) else {
        return Ok(None);
    };
    // An interior point stops short of the bounds that hold it.
    let rested = resting(&x, &run.duals, (&lo, &hi));
    if let Ok(p) = check.check(&rested) {
        let gain = match model.objective_sense {
            ObjectiveSense::Minimize => point.objective - p.objective,
            ObjectiveSense::Maximize => p.objective - point.objective,
        };
        if gain > 0.0 {
            point = p;
        }
    }
    let at_domain_end = without_domain_ends(&x, &mut run.duals, (&lo, &hi), &own_box);
    let weight = match form {
        Some(form) => weights_of(model, form.model(), &mut local, &run.duals.rows, &x),
        None => Some(run.duals.rows.clone()),
    };
    // The objective of the other form may be off by as much as `shift` allows.
    let shift = |b| form.map_or(b, |form| form.shift(b));
    let value = 2.0 * point.objective - shift(point.objective);
    let bound = weight.and_then(|w| proven.bound_from(&w, &x, value, deadline));
    // Within the tolerances of the check a point can beat the bound.
    let bound = bound.map(|b| match model.objective_sense {
        ObjectiveSense::Minimize => shift(b).min(point.objective),
        ObjectiveSense::Maximize => shift(b).max(point.objective),
    });
    if let Some(log) = &opts.log {
        let of = bound.map_or("none".to_string(), |b| format!("{b:.9e}"));
        let value = point.objective;
        log.line(&format!(
            "one local solve: {value:.9e}, bound from its multipliers {of}"
        ));
    }
    let closed = bound.is_some_and(|b| linear::gap_closed(point.objective, b, opts));
    let mut solution = Solution {
        method: SolveMethod::Convex,
        status: if closed {
            SolveStatus::Optimal
        } else {
            SolveStatus::Unresolved
        },
        objective: Some(point.objective),
        x: Some(point.x),
        bound,
        nodes: 0,
        rejected_points: 0,
        local_calls: 1,
        local_improvements: 0,
        local_iterations: usize::try_from(run.stats.iteration_count).unwrap_or(0),
        solutions: 1,
        root_bound: bound,
        root_at: Some(Instant::now()),
        infeasible_how: None,
        refuted: None,
        bound_contradicted: false,
        warning: None,
    };
    as_given(&mut solution, given, &summed, opts);
    if let Some(detail) = discopt_core::operator::fault(model) {
        return Err(refusal(RefusalKind::Operator)(detail));
    }
    if solution.x.is_none() {
        return Ok(None);
    }
    let mut one = OnePoint {
        solution,
        run: Some(run),
        at_domain_end,
    };
    one.narrow(given.n_vars, given.constraints.len());
    Ok(Some(one))
}

impl OnePoint {
    /// Without the last rows of `own`, which say where a function ends, one for each of
    /// `columns`.
    fn leave_rows(&mut self, own: &ModelRepr, columns: &[usize]) {
        let first = own.constraints.len() - columns.len();
        if let Some(run) = &self.run {
            let x = self.solution.x.as_deref().unwrap_or_default();
            let ends = own.constraints[first..].iter().zip(columns);
            // As in [`without_domain_ends`]: the multiplier of a row that holds the point is
            // more than its distance from there.
            let resting = ends
                .zip(&run.duals.rows[first..])
                .find(|((c, _), dual)| dual.abs() > (own.arena.evaluate(c.body, x) - c.rhs).abs());
            self.at_domain_end = self.at_domain_end.or(resting.map(|((_, &j), _)| j));
        }
        self.narrow(own.n_vars, first);
    }

    /// Without the columns and rows past the first `cols` and `rows`.
    fn narrow(&mut self, cols: usize, rows: usize) {
        (self.solution.x.iter_mut()).for_each(|x| x.truncate(cols));
        if let Some(run) = &mut self.run {
            run.duals.lower.truncate(cols);
            run.duals.upper.truncate(cols);
            run.duals.rows.truncate(rows);
        }
        self.at_domain_end = self.at_domain_end.filter(|&j| j < cols);
    }
}

/// `x` with each variable on its bound whose multiplier is more than its distance from there:
/// near the end of an interior point method their product is the same for all bounds, so it
/// is the active ones that have the larger multiplier.
fn resting(x: &[f64], duals: &Duals, (lo, hi): (&[f64], &[f64])) -> Vec<f64> {
    let on = |(j, &v): (usize, &f64)| match (duals.lower[j].abs(), duals.upper[j].abs()) {
        (d, _) if d > v - lo[j] => lo[j],
        (_, d) if d > hi[j] - v => hi[j],
        _ => v,
    };
    x.iter().enumerate().map(on).collect()
}

/// Take out the multipliers of the ends in `lo..hi` that are not those of `own`, the box as
/// declared. The first variable that rests on one, whose multiplier is then no rounding: the
/// others are 0 up to the accuracy of the solve.
fn without_domain_ends(
    x: &[f64],
    duals: &mut Duals,
    (lo, hi): (&[f64], &[f64]),
    own: &(Vec<f64>, Vec<f64>),
) -> Option<usize> {
    let mut resting = None;
    for (j, v) in x.iter().enumerate() {
        for (at, declared, dual) in [
            (lo[j], own.0[j], &mut duals.lower[j]),
            (hi[j], own.1[j], &mut duals.upper[j]),
        ] {
            if at == declared {
                continue;
            }
            match dual.abs() > (v - at).abs() {
                true => resting = resting.or(Some(j)),
                false => *dual = 0.0,
            }
        }
    }
    resting
}

/// The multipliers `rows` of `model` at `x` for the rows of `form`, the same model written
/// otherwise. Where a row has another body, as a cone has a norm for a difference of squares,
/// the slopes of the two are parallel on its boundary, and the multiplier takes up their
/// ratio. A bound from any multipliers holds, so nothing depends on it but its strength.
fn weights_of(
    model: &ModelRepr,
    form: &ModelRepr,
    local: &mut PounceLocal,
    rows: &[f64],
    x: &[f64],
) -> Option<Vec<f64>> {
    let mut weight = rows.to_vec();
    let pairs = model.constraints.iter().zip(&form.constraints);
    let changed: Vec<usize> = (pairs.enumerate())
        .filter(|(i, (a, b))| a.body != b.body && rows[*i] != 0.0)
        .map(|(i, _)| i)
        .collect();
    if changed.is_empty() {
        return Some(weight);
    }
    let given = local.row_slopes(x)?;
    let written = PounceLocal::new(form).ok()?.row_slopes(x)?;
    for i in changed {
        let (a, b): (&HashMap<_, _>, &HashMap<_, _>) = (&given[i], &written[i]);
        let inner: f64 = b.iter().filter_map(|(j, v)| Some(a.get(j)? * v)).sum();
        let ratio = inner / b.values().map(|v| v * v).sum::<f64>();
        // At the tip of a cone the norm has no slope.
        weight[i] = if ratio.is_finite() {
            rows[i] * ratio
        } else {
            0.0
        };
    }
    Some(weight)
}

/// Where the solve begins: `start`, or the middle of the box within [`START_MAX`] of 0, for
/// each coordinate that `start` leaves out.
fn beginning(start: Option<&[f64]>, (lo, hi): (&[f64], &[f64])) -> Vec<f64> {
    let start = start.filter(|s| s.len() == lo.len());
    (lo.iter().zip(hi).enumerate())
        .map(|(j, (&l, &u))| {
            if let Some(v) = start.map(|s| s[j]).filter(|v| v.is_finite()) {
                return v.max(l).min(u);
            }
            if l == f64::NEG_INFINITY && u == f64::INFINITY {
                return START_FREE;
            }
            let (a, b) = (l.max(-START_MAX), u.min(START_MAX));
            // Past `START_MAX` on one side there is one end left.
            if a > b {
                return if l > START_MAX { l } else { u };
            }
            0.5 * a + 0.5 * b
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, ObjectiveSense::*, Var};

    const INF: f64 = f64::INFINITY;

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    /// `x^2 + exp(y) + 7`, or its negative to maximise, with `x + y >= 1` and `x - y == b`.
    fn model(sense: ObjectiveSense, b: f64) -> ModelRepr {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, -5.0, 5.0).unwrap();
        let y = m.add_var(VarType::Continuous, -INF, 4.0).unwrap();
        let f = x.pow(2.0) + y.exp() + 7.0;
        let f = if sense == Minimize { f } else { -f };
        m.set_objective(sense, f).unwrap();
        m.add_constraint(1.0, x + y, INF).unwrap();
        m.add_constraint(b, x - y, b).unwrap();
        repr(&m)
    }

    /// `min (x - a)^2` with `u ln u <= 5`, `u = x / 2 - 1`: at 2, where the logarithm ends, for
    /// `a` below that. The solve had the box as declared and took 3,000 iterations there.
    #[test]
    fn an_optimum_where_a_function_ends_is_found_at_once() {
        for (a, own, at_end) in [
            (0.5, -INF, Some(0)),
            (0.5, 2.0, None),
            (0.5, -7.0, Some(0)),
            (3.0, -INF, None),
        ] {
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, own, INF).unwrap();
            let y = m.add_var(VarType::Continuous, -INF, INF).unwrap();
            let u = 0.5 * x - 1.0;
            m.add_constraint(-INF, u.clone() * u.log(), 5.0).unwrap();
            m.set_objective(Minimize, (x - a).pow(2.0) + (y - 1.0).pow(2.0))
                .unwrap();
            let one = solve_convex_once(&repr(&m), &SolveOptions::default(), None, None);
            let one = one.unwrap().unwrap();
            let s = &one.solution;
            let (best, want) = (a.max(2.0), (a.max(2.0) - a).powi(2));
            assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
            assert!((s.x.as_ref().unwrap()[0] - best).abs() < 1e-5, "{s:?}");
            assert!((s.objective.unwrap() - want).abs() < 1e-6, "{s:?}");
            assert!(s.local_iterations < 100, "{s:?}");
            assert_eq!(
                one.at_domain_end,
                at_end,
                "{own} {:?}",
                one.run.as_ref().unwrap().duals
            );
            let slope = 2.0 * (best - a);
            let lower = one.run.as_ref().unwrap().duals.lower[0];
            assert!((lower - slope).abs() < 1e-5, "{lower} for {slope}");
        }
    }

    /// The same for `u = -0.3 x - 0.7 y - 2` and `v = 2 x + 0.4`, both at 0 or above it: the
    /// solve goes around for 3 s without the rows `u >= 0` and `v >= 0`.
    #[test]
    fn an_optimum_where_a_function_of_two_variables_ends_is_found_at_once() {
        for (a, at_end) in [(-1.0, true), (-9.0, false)] {
            let mut m = Model::new();
            let x = m.add_var(VarType::Continuous, -INF, INF).unwrap();
            let y = m.add_var(VarType::Continuous, -INF, INF).unwrap();
            let (u, v) = (-0.3 * x - 0.7 * y - 2.0, 2.0 * x + 0.4);
            m.add_constraint(-INF, u.clone() * u.log(), 9.0).unwrap();
            let f = 0.5 * (x + 1.0).pow(2.0) + (y - a).pow(2.0) + 2.0 * v.pow(1.5);
            m.set_objective(Minimize, f).unwrap();
            let one = solve_convex_once(&repr(&m), &SolveOptions::default(), None, None);
            let one = one.unwrap().unwrap();
            let s = &one.solution;
            assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
            assert!(s.local_iterations < 100, "{s:?}");
            let (x, d) = (s.x.as_ref().unwrap(), &one.run.as_ref().unwrap().duals);
            assert_eq!((x.len(), d.rows.len(), d.lower.len()), (2, 1, 2));
            // `x` is at its own end in both, and `y` at that of the logarithm in the first.
            let on = (-0.3 * x[0] - 0.7 * x[1] - 2.0).abs() < 1e-5;
            assert!((x[0] + 0.2).abs() < 1e-5 && on == at_end, "{x:?}");
            assert_eq!(one.at_domain_end, Some(0));
        }
    }

    /// Rows that the proof is of in another form: `sqrt(E) <= 3` as `E <= 9`. The multiplier
    /// was left out of the bound then, and each of these went on to a tree.
    #[test]
    fn a_rewritten_row_keeps_its_multiplier() {
        type Row = fn(Var, Var) -> Expr;
        let below: [(&str, Row, f64); 5] = [
            ("sqrt", |x, y| (x.pow(2.0) + y.pow(2.0) + 1.0).sqrt(), 2.0),
            (
                "scaled",
                |x, y| 3.0 * (x.pow(2.0) + y.pow(4.0) + 1.0).sqrt(),
                5.0,
            ),
            ("log", |x, y| (x.pow(2.0) + y.exp()).log(), 1.0),
            ("exp", |x, y| (x.pow(2.0) + y.pow(2.0) - x).exp(), 4.0),
            ("power", |x, y| (x.pow(2.0) + y.exp()).pow(0.7), 2.0),
        ];
        let above: [(&str, Row, f64); 2] = [
            ("product", |x, y| x * y, 2.0),
            (
                "root",
                |x, y| 5.0 * (-x.pow(2.0) - y.pow(2.0) + 4.0).sqrt(),
                3.0,
            ),
        ];
        let ways = below.map(|r| (r, true)).into_iter();
        for ((name, row, side), le) in ways.chain(above.map(|r| (r, false))) {
            for scale in [1.0, 40.0] {
                let mut m = Model::new();
                let x = m.add_var(VarType::Continuous, 0.01, 6.0).unwrap();
                let y = m.add_var(VarType::Continuous, 0.01, 6.0).unwrap();
                let (lo, hi) = if le { (-INF, side) } else { (side, INF) };
                m.add_constraint(lo, row(x, y), hi).unwrap();
                let sense = if le || name == "root" {
                    Maximize
                } else {
                    Minimize
                };
                m.set_objective(sense, scale * (x + 2.0 * y)).unwrap();
                let one = solve_convex_once(&repr(&m), &SolveOptions::default(), None, None);
                let one = one.unwrap().expect(name);
                assert_eq!(one.solution.status, SolveStatus::Optimal, "{name} {one:?}");
                assert!(
                    one.run.as_ref().unwrap().duals.rows[0].abs() > 0.1,
                    "{name}: not at its side"
                );
            }
        }
    }

    #[test]
    fn the_run_is_the_one_of_the_answer() {
        for sense in [Minimize, Maximize] {
            let opts = SolveOptions::default();
            let m = model(sense, 0.5);
            let one = solve_convex_once(&m, &opts, None, None).unwrap().unwrap();
            let run = one.run.unwrap();
            let (x, d) = (one.solution.x.unwrap(), &run.duals);
            assert!(
                (x[0] - 0.75).abs() < 1e-6 && (x[1] - 0.25).abs() < 1e-6,
                "{x:?}"
            );
            // f' + rows A = 0 with no bound in the way: minimised in both senses.
            let slope = [2.0 * x[0], x[1].exp()];
            assert!((slope[0] + d.rows[0] + d.rows[1]).abs() < 1e-6, "{d:?}");
            assert!((slope[1] + d.rows[0] - d.rows[1]).abs() < 1e-6, "{d:?}");
            assert!(d.rows[0] < 0.0 && d.lower.iter().chain(&d.upper).all(|v| *v < 1e-6));
            assert!(run.stats.final_kkt_error < 1e-6);
            assert_eq!(
                run.stats.iterations.len(),
                run.stats.iteration_count as usize + 1
            );
            assert!(run.report.contains(r#""schema":"pounce.solve-report/v1""#));

            // A neighbour from there takes fewer steps than from the middle of the box.
            let near = model(sense, 0.505);
            let steps = |opts: &SolveOptions, from| {
                let one = solve_convex_once(&near, opts, None, from).unwrap().unwrap();
                one.run.as_ref().unwrap().stats.iteration_count
            };
            let start = Some(x);
            let warm = steps(
                &SolveOptions {
                    start,
                    ..opts.clone()
                },
                Some(&d),
            );
            let cold = steps(&opts, None);
            assert!(warm < cold, "{warm} {cold}");
        }
    }

    /// `x^2 + y^2 <= z^2` is convex as a norm only. The multiplier is still of the row as
    /// given: `min 2z - x - y` with `z <= 3` has `x = y = z / sqrt 2` and ends at the tip or
    /// at `z = 1`, the lower bound.
    #[test]
    fn a_cone_keeps_its_own_multiplier() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, -5.0, 5.0).unwrap();
        let y = m.add_var(VarType::Continuous, -5.0, 5.0).unwrap();
        let z = m.add_var(VarType::Continuous, 1.0, 3.0).unwrap();
        m.set_objective(Minimize, 2.0 * z - x - y).unwrap();
        m.add_constraint(-INF, x.pow(2.0) + y.pow(2.0) - z.pow(2.0), 0.0)
            .unwrap();
        let m = repr(&m);
        assert!(prove_convex_with(&m, Default::default(), None)
            .unwrap()
            .is_none());
        let one = solve_convex_once(&m, &SolveOptions::default(), None, None);
        let one = one.unwrap().expect("convex as written otherwise");
        let best = 2.0 - 2f64.sqrt();
        assert!((one.solution.objective.unwrap() - best).abs() < 1e-6);
        // -1 + k 2 x = 0
        let k = 0.5f64.sqrt();
        assert!(
            (one.run.as_ref().unwrap().duals.rows[0] - k).abs() < 1e-5,
            "{:?}",
            one.run.as_ref().unwrap().duals
        );
        assert!((one.run.as_ref().unwrap().duals.lower[2] - (2.0 - 2.0 * k)).abs() < 1e-5);
    }

    /// `min x - log(1 - y)` rests on both lower bounds, and says so to the last digit.
    #[test]
    fn a_point_on_its_bounds() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, 1.0 / 512.0, 1.0).unwrap();
        let y = m.add_var(VarType::Continuous, 0.25, 0.5).unwrap();
        m.set_objective(Minimize, x - (1.0 - y).log()).unwrap();
        let one = solve_convex_once(&repr(&m), &SolveOptions::default(), None, None);
        let one = one.unwrap().expect("convex");
        assert_eq!(one.solution.x.unwrap(), [1.0 / 512.0, 0.25]);
    }

    /// `0.1 + 0.2` and the like cancel with a function of numbers, which has a column.
    #[test]
    fn a_function_of_numbers_in_a_sum() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, -5.0, 5.0).unwrap();
        let big = crate::Expr::from(30.0).exp();
        let f = x.pow(2.0) - 2.0 * x + big.clone() - 30f64.exp() + 1.0;
        m.set_objective(Minimize, f).unwrap();
        m.add_constraint(-INF, big - 30f64.exp() - x, -1.5).unwrap();
        let m = repr(&m);
        assert!(exact_sums(&m).inexact, "the test proves nothing");
        // `e^30` is known to 1e-3 only.
        let opts = SolveOptions {
            abs_gap: 0.1,
            ..SolveOptions::default()
        };
        let one = solve_convex_once(&m, &opts, None, None);
        let one = one.unwrap().expect("convex");
        let x = one.solution.x.unwrap();
        assert!(x.len() == 1 && (x[0] - 1.5).abs() < 1e-2, "{x:?}");
        let d = one.run.unwrap().duals;
        assert_eq!((d.rows.len(), d.lower.len(), d.upper.len()), (1, 1, 1));
    }

    /// More equations than variables hold the run to their tolerance, and its value is then one
    /// that no point on the rows has. The answer was optimal, and the Python package withdrew it
    /// for the point on the rows.
    #[test]
    fn a_value_that_only_the_tolerance_allows_is_not_proved() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, 0.0, 4.0).unwrap();
        let y = m.add_var(VarType::Continuous, 0.0, 4.0).unwrap();
        for (a, b, c) in [(2.0, -3.0, 2.0), (-1.0, 2.0, -1.0), (-1.0, 3.0, -1.0)] {
            m.add_constraint(c, a * x + b * y, c).unwrap();
        }
        let far = (x - 1.5).pow(2.0) + (y - 1.5).pow(2.0);
        m.set_objective(ObjectiveSense::Maximize, 3.0 * x + y - far)
            .unwrap();
        let opts = SolveOptions {
            rel_gap: 1e-8,
            ..SolveOptions::default()
        };
        let one = solve_convex_once(&repr(&m), &opts, None, None).unwrap();
        let s = one.unwrap().solution;
        let gap = s.bound.unwrap() - 0.5;
        assert!(gap >= -1e-12);
        assert_eq!(s.status == SolveStatus::Optimal, gap <= 1e-6, "{s:?}");
        assert!((s.objective.unwrap() - 0.5).abs() <= 1e-6, "{s:?}");
        let whole = crate::solve(&repr(&m), &opts).unwrap();
        assert_eq!(whole.status, SolveStatus::Optimal);
        assert!((whole.objective.unwrap() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn others_are_left_to_the_caller() {
        for (kind, sense, power) in [
            (VarType::Integer, Minimize, 2.0),
            (VarType::Continuous, Maximize, 2.0), // not convex
            (VarType::Continuous, Maximize, 1.0),
        ] {
            let mut m = Model::new();
            let x = m.add_var(kind, -1.0, 2.0).unwrap();
            m.set_objective(sense, x.pow(power)).unwrap();
            let once = solve_convex_once(&repr(&m), &SolveOptions::default(), None, None);
            assert!(once.unwrap().is_none(), "{kind:?} {power}");
        }
    }
}
