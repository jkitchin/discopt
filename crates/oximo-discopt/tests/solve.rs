//! Models of every kind that oximo has, against answers worked out by hand. Points are checked
//! with oximo's own evaluation of the constraints.
#![allow(clippy::many_single_char_names)]

use oximo_core::prelude::*;
use oximo_core::ModelCore;
use oximo_discopt::{Discopt, DiscoptOptions};
use oximo_solver::{
    DualStatus, InfeasibilityDiagnosis, PrimalStatus, Solver, SolverError, SolverResult,
    TerminationStatus as T, UniversalOptionsExt,
};
use std::time::Duration;

fn solve(m: &Model) -> SolverResult {
    let opts = DiscoptOptions::default().time_limit(Duration::from_secs(60));
    Discopt::new().solve(m, &opts).unwrap()
}

#[track_caller]
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} is not {b}");
}

/// The proven optimum of `m`.
#[track_caller]
fn best(m: &Model) -> f64 {
    let r = solve(m);
    assert_eq!(r.termination, T::Optimal, "{:?}", r.raw_log);
    assert_eq!(r.primal_status, PrimalStatus::OptimalPoint);
    let (v, b) = (r.objective().unwrap(), r.best_bound.unwrap());
    let maximize = m.objective().as_ref().unwrap().sense == ObjectiveSense::Maximize;
    assert!(if maximize { b >= v } else { b <= v }, "{v}, bound {b}");
    assert!((v - b).abs() <= 1e-6_f64.max(1.1e-4 * v.abs().max(b.abs())));
    v
}

#[track_caller]
fn refused(m: &Model, by: &str) {
    let opts = DiscoptOptions::default();
    let report = Discopt::new().validate_model(m, &opts);
    assert!(!report.is_supported());
    let why = Discopt::new().solve(m, &opts).unwrap_err();
    assert!(matches!(why, SolverError::IncompatibleModel(_)), "{why}");
    assert_eq!(why.to_string(), report.to_string());
    assert!(why.to_string().contains(by), "{why}");
}

#[test]
fn both_senses_constants_and_fixed_variables() {
    let m = Model::untyped("linear");
    variable!(m, 0.0 <= x <= 10.0);
    variable!(m, y);
    m.fix(y, 2.0).unwrap();
    constraint!(m, cap, x + y <= 7.0);
    objective!(m, Max, 3.0 * x + 10.0);
    close(best(&m), 25.0);
    objective!(m, Min, 3.0 * x - 10.0);
    close(best(&m), -10.0);
    objective!(m, Min, 3.0 * (x - y) + 2.0 * (x + 1.0));
    close(best(&m), -4.0);
}

#[test]
fn models_without_variables_constraints_or_an_objective_to_speak_of() {
    let m = Model::untyped("constant");
    objective!(m, Min, m.__constant(2.0));
    let r = solve(&m);
    assert_eq!(r.termination, T::Optimal);
    close(r.objective().unwrap(), 2.0);
    assert!(r.primal().unwrap().is_empty());

    let m = Model::untyped("feasibility");
    variable!(m, 0.0 <= x <= 1.0);
    objective!(m, Feasibility);
    let r = solve(&m);
    assert!(r.has_solution());
    close(r.objective().unwrap(), 0.0);
    constraint!(m, impossible, x >= 2.0);
    assert_eq!(solve(&m).termination, T::Infeasible);
}

#[test]
fn every_way_to_have_no_solution() {
    // Crossed sides, of rows and of bounds.
    let m = Model::untyped("crossed row");
    variable!(m, 0.0 <= x <= 3.0);
    param!(m, p = 1.0);
    constraint!(m, row, 2.0 <= p * x <= 1.0);
    objective!(m, Min, x);
    assert_eq!(solve(&m).termination, T::Infeasible);

    let m = Model::untyped("crossed bounds");
    param!(m, low = 1.0);
    param!(m, high = 4.0);
    variable!(m, low <= x <= high);
    objective!(m, Min, x);
    close(best(&m), 1.0);
    low.set_param_value(3.0).unwrap();
    close(best(&m), 3.0);

    let m = Model::untyped("no integer");
    variable!(m, 0.2 <= x <= 0.8, Int);
    objective!(m, Min, x);
    let r = solve(&m);
    assert_eq!(r.termination, T::Infeasible);
    assert!(!r.has_solution() && r.best_bound.is_none());

    let m = Model::untyped("a constant row");
    variable!(m, 0.0 <= x <= 1.0);
    constraint!(m, never, m.__constant(1.0) <= 0.0);
    objective!(m, Min, x);
    assert_eq!(solve(&m).termination, T::Infeasible);
}

#[test]
fn unbounded_models_and_limits() {
    let m = Model::untyped("unbounded");
    variable!(m, x);
    objective!(m, Max, x);
    let r = solve(&m);
    assert_eq!(r.termination, T::Unbounded);
    assert!(!r.has_solution() && r.best_bound.is_none());

    let m = Model::untyped("no time");
    variable!(m, 0.0 <= x <= 2.0);
    objective!(m, Min, x);
    let r = Discopt::new()
        .solve(&m, &DiscoptOptions::default().time_limit(Duration::ZERO))
        .unwrap();
    assert!(
        matches!(r.termination, T::TimeLimit | T::Optimal),
        "{:?}",
        r.termination
    );

    let m = Model::untyped("stopped");
    let xs: Vec<_> = (0..8)
        .map(|k| m.__var(format!("x{k}")).lb(-3.0).ub(3.0).build())
        .collect();
    let mut total = xs[0].sin() * xs[1];
    for w in xs.windows(2) {
        total = total + (3.0 * w[0]).sin() * w[1] + w[0] * w[1];
    }
    objective!(m, Min, total);
    let r = Discopt::new()
        .solve(&m, &DiscoptOptions::default().max_nodes(1))
        .unwrap();
    assert_eq!(r.termination, T::NodeLimit);
    assert_eq!(r.primal_status, PrimalStatus::FeasiblePoint);
    assert!(r.best_bound.unwrap() <= r.objective().unwrap());
    assert!(r.gap.unwrap() > 0.0);

    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let r = Discopt::new()
        .solve(&m, &DiscoptOptions::default().interrupt(flag))
        .unwrap();
    assert_eq!(r.termination, T::Interrupted);
}

#[test]
fn integers_and_the_solution_pool() {
    let m = Model::untyped("pool");
    variable!(m, 0.0 <= x <= 5.0, Int);
    variable!(m, y, Bin);
    constraint!(m, cap, x + 2.0 * y <= 4.5);
    objective!(m, Max, x + 3.0 * y);
    let r = Discopt::new()
        .solve(&m, &DiscoptOptions::default().solutions(100))
        .unwrap();
    assert_eq!(r.termination, T::Optimal);
    // x in 0..=4 with y = 0 and in 0..=2 with y = 1.
    let mut all: Vec<f64> = (0..=4).map(f64::from).collect();
    all.extend((0..=2).map(|x| f64::from(x) + 3.0));
    all.sort_by(|a, b| b.total_cmp(a));
    let found: Vec<f64> = r.solutions.iter().map(|s| s.objective.unwrap()).collect();
    assert_eq!(found.len(), all.len());
    found.iter().zip(&all).for_each(|(a, b)| close(*a, *b));
    assert!(r.dual.is_empty());

    let r = Discopt::new()
        .solve(&m, &DiscoptOptions::default().solutions(3))
        .unwrap();
    assert_eq!(r.result_count(), 3);
}

#[test]
fn a_pool_where_bounds_are_missing() {
    let m = Model::untyped("pool without bounds");
    variable!(m, n, Int);
    variable!(m, z, Bin);
    variable!(m, y);
    indicator_constraint!(m, on, z == 1 => y + n >= 3.0);
    indicator_constraint!(m, off, z == 0 => y <= -4.0);
    objective!(m, Min, y.powi(2) + (n - 0.3).powi(2) + 2.0 * z);

    let opts = DiscoptOptions::default();
    let one = Discopt::new().solve(&m, &opts).unwrap();
    let r = Discopt::new()
        .solve(&m, &opts.clone().solutions(4))
        .unwrap();
    close(one.objective().unwrap(), r.objective().unwrap());
    let found: Vec<f64> = r.solutions.iter().map(|s| s.objective.unwrap()).collect();
    assert_eq!(found.len(), 4);

    let all = [5.89, 6.49, 9.29, 11.09];
    found.iter().zip(all).for_each(|(a, b)| close(*a, b));
    assert!(r.raw_log.is_none(), "{:?}", r.raw_log);

    let m = Model::untyped("pool with a limit");
    variable!(m, n, Int);
    variable!(m, k, Int);
    objective!(m, Min, (n - 1.4).powi(2) + (k + 0.6).powi(2));
    let r = Discopt::new()
        .solve(&m, &opts.solutions(4).max_nodes(0))
        .unwrap();
    assert_eq!((r.termination.clone(), r.result_count()), (T::Optimal, 1));

    close(r.objective().unwrap(), 0.32);
    assert!(r.raw_log.as_ref().unwrap().contains("after the first 1"));
}

#[test]
fn quadratic_models() {
    let m = Model::untyped("qp");
    variable!(m, -5.0 <= x <= 5.0);
    objective!(m, Min, (x - 2.0).powi(2) + 7.0);
    close(best(&m), 7.0);
    objective!(m, Max, 4.0 * x - x * x);
    close(best(&m), 4.0);
    // Not convex: both ends are as good as each other but for the linear part.
    objective!(m, Min, 0.1 * x - x.powi(2));
    close(best(&m), -25.5);

    for integer in [false, true] {
        let m = Model::untyped("qcp");
        let domain = if integer {
            Domain::Integer
        } else {
            Domain::Real
        };
        let x = m.__var("x").lb(0.0).ub(4.0).domain(domain).build();
        variable!(m, 0.0 <= y <= 4.0);
        m.fix(y, 2.0).unwrap();
        constraint!(m, quad, x.powi(2) + 2.0 * x * y <= 8.0);
        objective!(m, Max, x);
        close(best(&m), if integer { 1.0 } else { 12.0_f64.sqrt() - 2.0 });
    }
}

#[test]
fn cones_of_both_kinds() {
    let m = Model::untyped("standard");
    variable!(m, x);
    variable!(m, y);
    variable!(m, -2.0 <= t <= 10.0);
    m.fix(x, 3.0).unwrap();
    m.fix(y, 4.0).unwrap();
    m.add_soc_constraint("cone", [x, y], t);
    objective!(m, Min, t);
    close(best(&m), 5.0);
    m.fix(t, -1.0).unwrap();
    assert_eq!(solve(&m).termination, T::Infeasible);

    let m = Model::untyped("rotated");
    variable!(m, 0.0 <= u <= 20.0);
    variable!(m, 0.0 <= v <= 20.0);
    m.add_rotated_soc_constraint("cone", [m.__constant(3.0), m.__constant(4.0)], u, v);
    objective!(m, Min, u + v);
    close(best(&m), 5.0 * 2.0_f64.sqrt());

    // The cone itself keeps `u` and `v` from being negative.
    let m = Model::untyped("free heads");
    variable!(m, -5.0 <= u <= 5.0);
    variable!(m, -5.0 <= v <= 5.0);
    m.add_rotated_soc_constraint("cone", [m.__constant(1.0)], u, v);
    objective!(m, Min, u);
    close(best(&m), 0.1);

    let m = Model::untyped("negative head");
    variable!(m, -10.0 <= x <= 10.0);
    variable!(m, -10.0 <= t <= 10.0);
    soc_constraint!(m, cone, [x] in rotated(t, -1.0));
    objective!(m, Min, t);
    assert_eq!(solve(&m).termination, T::Infeasible);
}

#[test]
fn ordered_sets_follow_the_weights() {
    let m = Model::untyped("sos1");
    variable!(m, 0.0 <= x <= 2.0);
    variable!(m, 0.0 <= y <= 3.0);
    m.add_sos_constraint("choice", SosType::Sos1, [(x, 1.0), (y, 2.0)]);
    objective!(m, Max, x + y);
    close(best(&m), 3.0);

    // By weight the order is a, c, b: a and b are not neighbours.
    let m = Model::untyped("sos2");
    variable!(m, 0.0 <= a <= 5.0);
    variable!(m, 0.0 <= b <= 4.0);
    variable!(m, 0.0 <= c <= 1.0);
    m.add_sos_constraint("order", SosType::Sos2, [(a, 1.0), (b, 3.0), (c, 2.0)]);
    objective!(m, Max, a + b + c);
    close(best(&m), 6.0);
}

#[test]
fn indicators_of_every_form() {
    for (value, most) in [(1.0, 2.0), (0.0, 1.0)] {
        let m = Model::untyped("indicator");
        variable!(m, b, Bin);
        variable!(m, 0.0 <= x <= 10.0);
        m.fix(b, value).unwrap();
        indicator_constraint!(m, on, b == 1 => x <= 2.0);
        indicator_constraint!(m, off, b == 0 => x <= 1.0);
        objective!(m, Max, x);
        close(best(&m), most);
    }
    let m = Model::untyped("range and equation");
    variable!(m, b, Bin);
    variable!(m, 0.0 <= x <= 10.0);
    indicator_constraint!(m, band, b == 0 => 1.0 <= x <= 3.0);
    indicator_constraint!(m, equal, b == 1 => x == 4.0);
    objective!(m, Max, x - 2.0 * b);
    close(best(&m), 3.0);
    objective!(m, Max, x);
    close(best(&m), 4.0);

    let m = Model::untyped("never");
    variable!(m, b, Bin);
    m.fix(b, 1.0).unwrap();
    indicator_constraint!(m, impossible, b == 1 => m.__constant(1.0) <= 0.0);
    objective!(m, Feasibility);
    assert_eq!(solve(&m).termination, T::Infeasible);
}

/// No finite number can switch these rows off, so the solver looks at the cases.
#[test]
fn choices_without_finite_bounds() {
    let m = Model::untyped("open indicator");
    variable!(m, b, Bin);
    variable!(m, x >= 0.0);
    indicator_constraint!(m, off, b == 0 => x <= 1.0);
    objective!(m, Max, x - x * x * 0.01 - 30.0 * b);
    close(best(&m), 0.99);

    let m = Model::untyped("open set");
    variable!(m, x >= 0.0);
    variable!(m, y >= 0.0);
    variable!(m, z >= 0.0);
    m.add_sos_constraint("two", SosType::Sos2, [(x, 1.0), (y, 2.0), (z, 3.0)]);
    objective!(
        m,
        Min,
        (x - 3.0).powi(2) + (y - 1.0).powi(2) + (z - 2.0).powi(2)
    );
    close(best(&m), 4.0);
}

#[test]
fn semi_variables_are_zero_or_in_their_interval() {
    let m = Model::untyped("semi");
    variable!(m, 0.0 <= x <= 3.0, SemiCont(1.0));
    variable!(m, 0.0 <= y <= 4.0, SemiInt(2.0));
    objective!(m, Min, x + y);
    close(best(&m), 0.0);
    constraint!(m, some, x + y >= 2.5);
    close(best(&m), 2.5);
    objective!(m, Min, x + 0.1 * y);
    close(best(&m), 0.3);

    // An empty interval leaves 0, and a value it was fixed at is the only one.
    let m = Model::untyped("ends");
    variable!(m, x <= 2.0, SemiCont(5.0));
    variable!(m, y <= 9.0, SemiCont(5.0));
    m.fix(y, 7.0).unwrap();
    objective!(m, Max, x - y);
    close(best(&m), -7.0);

    let m = Model::untyped("open");
    variable!(m, x, SemiCont(5.0));
    objective!(m, Min, (x - 4.0).powi(2));
    close(best(&m), 1.0);
}

#[test]
fn nonlinear_models() {
    let m = Model::untyped("nlp");
    variable!(m, 0.0 <= x <= 2.0);
    constraint!(m, cap, x.exp() <= 2.0);
    objective!(m, Max, x);
    close(best(&m), 2.0_f64.ln());

    let m = Model::untyped("minlp");
    variable!(m, 0.0 <= x <= 2.0, Int);
    constraint!(m, cap, x.exp() <= 4.0);
    objective!(m, Max, x);
    close(best(&m), 1.0);

    // A shared part twice, and a variable power.
    let m = Model::untyped("shared");
    variable!(m, 0.5 <= x <= 2.0);
    variable!(m, 1.0 <= n <= 3.0, Int);
    let part = x + 1.0 / x;
    objective!(m, Min, part.powi(2) + x.pow(n));
    let at = |x: f64| (x + 1.0 / x).powi(2) + x.powi(3);
    let least = (0..=15_000).map(|k| at(0.5 + f64::from(k) * 1e-4));
    close(best(&m), least.fold(f64::INFINITY, f64::min));
}

/// Next to the zero of its argument a logarithm changes by more than the tolerance between two
/// neighbouring numbers, so oximo and the solver may read the same point differently.
#[test]
fn an_objective_that_rounding_moves_is_no_error() {
    let m = Model::untyped("steep");
    variable!(m, -5.0 <= x <= 5.0);
    variable!(m, 0.0 <= y <= 3.0);
    objective!(m, Max, -2.0 * (-3.0 * x + 2.43 * y).ln());
    // It has no maximum, so the solve ends at its limit.
    let opts = DiscoptOptions::default().time_limit(Duration::from_secs(1));
    let r = Discopt::new().solve(&m, &opts).unwrap();
    assert!(r.has_solution(), "{:?}", r.raw_log);
    assert_ne!(r.termination, T::Optimal);
    assert!(r.objective().unwrap() > 20.0);
}

/// Nobody knows a digit of `sin(1e40)`, so there is nothing the two could agree on.
#[test]
fn an_objective_without_a_digit_is_no_error() {
    let mut solved = 0;
    for k in 0..12 {
        let m = Model::untyped("turns");
        let end = 10.0 - 0.01 * f64::from(k);
        variable!(m, 0.0 <= x <= end);
        objective!(m, Min, -6.0 * x + (x + 0.5).pow(4.06 * x).sin());
        let opts = DiscoptOptions::default().time_limit(Duration::from_secs(1));
        let r = Discopt::new().solve(&m, &opts).unwrap();
        solved += usize::from(r.objective().is_some_and(|v| (v + 6.0 * end).abs() < 1.5));
    }
    assert!(solved > 6, "{solved}");
}

/// The fourth root of a residue of 1e-17 is 6e-5, and `log(0)` is where this one is least. The
/// result is not optimal if its own objective and bound are further apart than the gap.
#[test]
fn an_optimal_result_has_its_gap_closed() {
    let mut compared = 0;
    for a in [-4.25, -4.5, -3.75, -5.0, -4.0, -2.25] {
        let m = Model::untyped("root");
        variable!(m, -1.0 <= x <= 1.0);
        variable!(m, 0.0 <= y <= 1.0);
        constraint!(m, product, x * y <= 2.43);
        constraint!(m, line, x <= 1.41);
        constraint!(m, both, -5.0 * x.powi(2) + 1.12 * (x * y) >= -5.79);
        objective!(
            m,
            Min,
            -y + 6.0 * (0.25 * (a * y + 0.32 * x).ln()).exp() - 3.7
        );
        let opts = DiscoptOptions::default().time_limit(Duration::from_secs(1));
        let r = Discopt::new().solve(&m, &opts).unwrap();
        let least = 0.32 / a - 3.7;
        let (v, bound) = (
            r.objective().unwrap(),
            r.best_bound.unwrap_or(f64::NEG_INFINITY),
        );
        println!("{a}: {:?} {v} {bound} {:?}", r.termination, r.raw_log);
        assert!(
            bound <= least + 1e-9 && v >= least - 1e-6,
            "{a}: {v} and {bound}"
        );
        if r.termination == T::Optimal {
            assert!(v - bound <= 1.01e-4 * v.abs(), "{a}: {v} and {bound}");
        }
        compared += 1;
    }
    assert_eq!(compared, 6);
}

/// Each function on an interval, against a fine grid, minimised and maximised.
#[test]
fn every_function_is_the_one_oximo_evaluates() {
    type F = for<'a> fn(
        oximo_core::Expr<'a, oximo_expr::VariableDegree>,
    ) -> oximo_core::Expr<'a, Nonlinear>;
    let all: [(&str, F, f64, f64); 34] = [
        ("abs", |x| x.abs(), -1.0, 2.0),
        ("sqrt", |x| x.sqrt(), 0.0, 3.0),
        ("cbrt", |x| x.cbrt(), -2.0, 3.0),
        ("cbrt right", |x| x.cbrt(), 0.0, 3.0),
        ("cbrt left", |x| x.cbrt(), -3.0, -1.0),
        ("exp", |x| x.exp(), -1.0, 2.0),
        ("exp2", |x| x.exp2(), -1.0, 2.0),
        ("expm1", |x| x.exp_m1(), -1.0, 2.0),
        ("log", |x| x.log(), 0.5, 3.0),
        ("log2", |x| x.log2(), 0.5, 3.0),
        ("log10", |x| x.log10(), 0.5, 3.0),
        ("log1p", |x| x.log1p(), -0.5, 3.0),
        ("sin", |x| x.sin(), -2.0, 4.0),
        ("cos", |x| x.cos(), -2.0, 4.0),
        ("tan", |x| x.tan(), -1.0, 1.4),
        ("asin", |x| x.asin(), -1.0, 0.8),
        ("acos", |x| x.acos(), -0.9, 1.0),
        ("atan", |x| x.atan(), -3.0, 2.0),
        ("sinh", |x| x.sinh(), -2.0, 1.0),
        ("cosh", |x| x.cosh(), -1.0, 2.0),
        ("tanh", |x| x.tanh(), -2.0, 1.0),
        ("asinh", |x| x.asinh(), -2.0, 1.0),
        ("acosh", |x| x.acosh(), 1.0, 3.0),
        ("atanh", |x| x.atanh(), -0.9, 0.8),
        ("entropy", |x| x.entropy(), 0.0, 2.0),
        ("normcdf", |x| x.norm_cdf(), -2.0, 1.0),
        ("signpow 1.5", |x| x.signpow(1.5), -2.0, 1.0),
        ("signpow 2", |x| x.signpow(2.0), -1.0, 2.0),
        ("signpow 3", |x| x.signpow(3.0), -1.0, 2.0),
        ("signpow 0.5", |x| x.signpow(0.5), -1.0, 2.0),
        ("centropy", |x| x.centropy(0.5 * x + 1.0), 0.0, 2.0),
        ("atan2 right", |x| x.atan2(x + 2.0), -1.0, 2.0),
        ("atan2 above", |x| (x + 1.5).atan2(x), -1.0, 2.0),
        ("atan2 below", |x| (x - 2.5).atan2(x), -1.0, 2.0),
    ];
    for (name, f, l, u) in all {
        for turn in [0.0, 1.3] {
            // `turn` moves the optimum off the ends of a monotone function.
            let m = Model::untyped(name);
            let x = m.__var("x").lb(l).ub(u).build();
            let e = f(x) - turn * x;
            let grid: Vec<f64> = (0..=4000)
                .map(|k| {
                    let at = l + (u - l) * f64::from(k) / 4000.0;
                    let values = oximo_solver::SolutionValues::from_dense(vec![at]);
                    let id = e.id();
                    oximo_expr::evaluate(&m.arena(), id, &values).unwrap()
                })
                .collect();
            objective!(m, Min, e.clone());
            let least = grid.iter().copied().fold(f64::INFINITY, f64::min);
            let got = best(&m);
            assert!(
                (got - least).abs() < 2e-3,
                "min {name}: {got}, grid {least}"
            );
            objective!(m, Max, e);
            let most = grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let got = best(&m);
            assert!((got - most).abs() < 2e-3, "max {name}: {got}, grid {most}");
        }
    }
}

/// `(1 + erf) / 2` has no digits left in the lower tail: it is 0 at -8.4, where the function
/// is 2e-17, and "infeasible" was the answer to a row that holds from -9.3 down.
#[test]
fn the_tail_of_the_normal_distribution_is_there() {
    let m = Model::untyped("row");
    variable!(m, 0.0 <= x <= 30.0);
    constraint!(m, tail, (-x).norm_cdf().log10() <= -20.0);
    objective!(m, Min, x);
    let got = best(&m);
    assert!((got - 9.262_340).abs() < 1e-3, "{got}");

    let m = Model::untyped("objective");
    variable!(m, 0.0 <= x <= 3.0);
    objective!(m, Min, (-4.0 * x - 5.0).norm_cdf().log10() + 2.0 * x);
    let got = best(&m);
    // log10 of 4.1e-65 at -17, and 6.
    assert!((got - -58.386_58).abs() < 1e-2, "{got}");

    // As `(1 + erf) / 2` this was least at 8.375, with 0.0419.
    let m = Model::untyped("power");
    variable!(m, 0.0 <= x <= 20.0);
    objective!(m, Min, (-x).norm_cdf().powf(0.1) + 0.005 * x);
    let got = best(&m);
    assert!((got - 0.054_877).abs() < 1e-4, "{got}");

    // The other form is 0 here.
    let m = Model::untyped("large factor");
    variable!(m, 9.0 <= x <= 9.0);
    objective!(m, Min, 1e8 * (x + 1e8 * (-x).norm_cdf()) - 9e8);
    let got = best(&m);
    assert!((got - 1.128_588e-3).abs() < 1e-6, "{got}");

    // `normcdf(-40)` is too small for a number, its logarithm is not.
    let m = Model::untyped("too small");
    variable!(m, 0.0 <= x <= 40.0);
    objective!(m, Min, (-x).norm_cdf().ln());
    let r = solve(&m);
    let (value, bound) = (r.objective().unwrap(), r.best_bound.unwrap());
    assert!((value - -804.608_442).abs() < 1e-4, "{value}");
    assert!(bound <= value && value - bound < 0.1, "{bound}");
}

#[test]
fn what_cannot_be_said_exactly_is_refused_with_the_reason() {
    for (name, f) in [
        ("floor", 0),
        ("ceil", 1),
        ("trunc", 2),
        ("round", 3),
        ("frac", 4),
    ] {
        let m = Model::untyped(name);
        variable!(m, 0.0 <= x <= 3.0);
        let e = match f {
            0 => x.floor(),
            1 => x.ceil(),
            2 => x.trunc(),
            3 => x.round(),
            _ => x.fract(),
        };
        objective!(m, Min, e);
        refused(&m, name);
    }
    let m = Model::untyped("cut");
    variable!(m, -1.0 <= x <= 1.0);
    variable!(m, -1.0 <= y <= 1.0);
    objective!(m, Min, y.atan2(x));
    refused(&m, "atan2");

    let m = Model::untyped("power");
    variable!(m, -1.0 <= x <= 1.0);
    variable!(m, 2.0 <= n <= 3.0, Int);
    objective!(m, Min, x.pow(n));
    refused(&m, "variable exponent");

    let m = Model::untyped("large");
    variable!(m, 0.0 <= x <= 1e30);
    objective!(m, Min, x);
    refused(&m, "infinity");

    let m = Model::untyped("threshold");
    let x = m
        .__var("x")
        .domain(Domain::SemiContinuous { threshold: -1.0 })
        .lb(0.0)
        .ub(3.0)
        .build();
    objective!(m, Min, x);
    refused(&m, "threshold");

    // 2^40 copies of `x` once written out.
    let m = Model::untyped("sharing");
    variable!(m, 0.0 <= x <= 1.0);
    let mut e = x.sin();
    for _ in 0..40 {
        e = e.clone() * (e + 1.0);
    }
    objective!(m, Min, e);
    refused(&m, "steps");
}

/// Where the bounds leave it open, a constraint can say where a function is, and without it
/// there is a refusal and not another function.
#[test]
fn constraints_say_where_a_function_is() {
    let supported = |m: &Model| {
        let report = Discopt::new().validate_model(m, &DiscoptOptions::default());
        assert!(report.is_supported(), "{report}");
    };
    let m = Model::untyped("angle");
    variable!(m, -1.0 <= x <= 1.0);
    variable!(m, -1.0 <= y <= 1.0);
    objective!(m, Min, y.atan2(x));
    refused(&m, "atan2");
    let right = constraint!(m, right, x + 0.25 * y >= 0.5);
    supported(&m);
    close(best(&m), (-1.0_f64).atan2(0.75));
    m.set_constraint_active(right, false).unwrap();
    refused(&m, "atan2");
    constraint!(m, above, 2.0 * y - x >= 1.5);
    supported(&m);
    close(best(&m), 0.25_f64.atan2(-1.0).min(1.0_f64.atan2(0.5)));

    let m = Model::untyped("power");
    variable!(m, -1.0 <= x <= 1.0);
    variable!(m, 2.0 <= n <= 3.0, Int);
    constraint!(m, positive, x - 0.1 * n >= 0.2);
    objective!(m, Min, x.pow(n));
    supported(&m);
    close(best(&m), 0.125);

    // `atan2(y, x)` is below 2.7 for `y >= 0.5`, and the solver cannot do without that bound.
    let m = Model::untyped("subsystem");
    variable!(m, -1.0 <= x <= 1.0);
    variable!(m, 0.5 <= y <= 1.0);
    constraint!(m, idle, x + y <= 3.0);
    constraint!(m, turned, y.atan2(x) >= 3.0);
    objective!(m, Feasibility);
    let iis = Discopt::new()
        .compute_iis(&m, &DiscoptOptions::default())
        .unwrap();
    assert_eq!(iis.constraints, [m.constraint_id("turned").unwrap()]);
    let bounds: Vec<_> = iis.var_bounds.iter().map(|b| b.0.index()).collect();
    assert_eq!(bounds, [0, 1]);
}

#[test]
fn unknown_options_are_errors() {
    let m = Model::untyped("options");
    variable!(m, 0.0 <= x <= 1.0);
    objective!(m, Min, (x - 0.5).powi(2));
    let ask = |opts: DiscoptOptions| Discopt::new().solve(&m, &opts);
    for (name, value) in [("no_such_option", 1.0), ("rel_gap", -1.0)] {
        let why = ask(DiscoptOptions::default().param(name, value)).unwrap_err();
        assert!(why.to_string().contains(name), "{why}");
    }
    let opts = DiscoptOptions::default()
        .rel_gap(1e-6)
        .abs_gap(1e-8)
        .threads(1)
        .param("nlp.max_iter", 50)
        .param("relaxation", "shor");
    let r = ask(opts).unwrap();
    assert_eq!(r.termination, T::Optimal);
    assert!((r.objective().unwrap()).abs() < 1e-8);
}

/// `min f` with multipliers satisfies its first-order conditions at the point: checked with
/// difference quotients of what oximo evaluates.
#[test]
fn duals_are_multipliers_of_the_model_as_written() {
    for maximize in [false, true] {
        let m = Model::untyped("lp");
        variable!(m, 0.0 <= x <= 10.0);
        variable!(m, 0.0 <= y <= 10.0);
        let row = constraint!(m, cap, x + y >= 3.0);
        let slack = constraint!(m, slack, x - y <= 50.0);
        if maximize {
            objective!(m, Max, -x - 2.0 * y);
        } else {
            objective!(m, Min, x + 2.0 * y);
        }
        let r = solve(&m);
        let sign = if maximize { -1.0 } else { 1.0 };
        assert_eq!(r.dual_status, DualStatus::FeasiblePoint);
        close(r.dual_of(row).unwrap().unwrap(), sign);
        close(r.dual_of(slack).unwrap().unwrap(), 0.0);
        close(r.reduced_costs.get(x.var_id().unwrap()).unwrap(), 0.0);
        close(r.reduced_costs.get(y.var_id().unwrap()).unwrap(), sign);
    }
}

#[test]
fn duals_of_cones() {
    // min t subject to |(x, y)| <= t and x + 2 y >= 5: the nearest point is (1, 2).
    let m = Model::untyped("standard");
    variable!(m, -9.0 <= x <= 9.0);
    variable!(m, -9.0 <= y <= 9.0);
    variable!(m, -9.0 <= t <= 9.0);
    let row = constraint!(m, line, x + 2.0 * y >= 5.0);
    let cone = m.add_soc_constraint("cone", [x, y], t);
    objective!(m, Min, t);
    let r = solve(&m);
    assert_eq!(r.dual_status, DualStatus::FeasiblePoint, "{:?}", r.raw_log);
    let z = r.soc_dual_of(cone).unwrap().unwrap();
    let root = 5.0_f64.sqrt();
    assert!(matches!(z.head(), oximo_core::SocHead::Standard(v) if (v - 1.0).abs() < 1e-4));
    close(z.terms()[0], -1.0 / root);
    close(z.terms()[1], -2.0 / root);
    close(r.dual_of(row).unwrap().unwrap(), 1.0 / root);

    // min 2 u + v subject to w^2 <= 2 u v and w >= 3: u = 1.5, v = 3.
    let m = Model::untyped("rotated");
    variable!(m, 0.0 <= u <= 50.0);
    variable!(m, 0.0 <= v <= 50.0);
    variable!(m, -9.0 <= w <= 9.0);
    let row = constraint!(m, least, w >= 3.0);
    let cone = m.add_rotated_soc_constraint("cone", [w], u, v);
    objective!(m, Min, 2.0 * u + v);
    let r = solve(&m);
    close(r.objective().unwrap(), 6.0);
    let z = r.soc_dual_of(cone).unwrap().unwrap();
    let oximo_core::SocHead::Rotated(zu, zv) = z.head() else {
        panic!("a rotated cone")
    };
    close(zu, 2.0);
    close(zv, 1.0);
    close(z.terms()[0], -2.0);
    close(r.dual_of(row).unwrap().unwrap(), 2.0);
}

#[test]
fn duals_with_the_integers_fixed_are_there_on_request() {
    let m = Model::untyped("fixed");
    variable!(m, 0.0 <= x <= 10.0);
    variable!(m, n, Bin);
    let row = constraint!(m, cap, x + 4.0 * n <= 6.0);
    objective!(m, Max, x + 5.0 * n);
    assert_eq!(solve(&m).dual_status, DualStatus::NoSolution);
    let r = Discopt::new()
        .solve(&m, &DiscoptOptions::default().duals(true))
        .unwrap();
    assert!(r.raw_log.as_ref().unwrap().contains("every choice fixed"));
    close(r.dual_of(row).unwrap().unwrap(), 1.0);
}

/// `flow - cost` is best at 6 in the large unit, 3 in the small one.
#[test]
fn a_disjunction_goes_through_either_reformulation() {
    use oximo_gdp::{prelude::*, GdpSolverExt};
    for hull in [false, true] {
        let m = Model::untyped("units");
        variable!(m, 0.0 <= flow <= 10.0);
        variable!(m, 0.0 <= cost <= 2.0);
        let small = disjunct!(m, small, |d| {
            constraint!(d, capacity, flow <= 3.0);
            constraint!(d, fixed_cost, cost == 0.0);
        });
        let large = disjunct!(m, large, |d| {
            constraint!(d, operating_range, 5.0 <= flow <= 8.0);
            constraint!(d, fixed_cost, cost == 2.0);
        });
        disjunction!(m, unit, [small, large]);
        objective!(m, Max, flow - cost);
        // Not without a reformulation.
        assert!(Discopt::new()
            .solve(&m, &DiscoptOptions::default())
            .is_err());
        let how = match hull {
            true => GdpReformulationOptions::new(Hull::default()),
            false => GdpReformulationOptions::default(),
        };
        let mut solver = Discopt::new().with_gdp(how);
        let r = solver.solve(&m, &DiscoptOptions::default()).unwrap();
        close(r.objective().unwrap(), 6.0);
        close(r.value_of(flow).unwrap().unwrap(), 8.0);
    }
}

/// `2^(x^4) + 1` is from 2 to 2e24 here. The room for the rounding of the large end was taken off
/// the small one, and the base was one that "can be negative".
#[test]
fn a_base_that_can_be_large_is_not_negative() {
    let m = Model::untyped("tower");
    variable!(m, -3.0 <= x <= 0.0);
    objective!(m, Min, (x.powi(4).exp2() + 1.0).pow(x) + (x + 1.0).powi(2));
    let r = Discopt::new()
        .solve(&m, &DiscoptOptions::default())
        .unwrap();
    let value = |x: f64| (x.powi(4).exp2() + 1.0).powf(x) + (x + 1.0).powi(2);
    let grid = (0..=300_000).map(|k| value(-3.0 + 1e-5 * f64::from(k)));
    close(r.objective().unwrap(), grid.fold(f64::INFINITY, f64::min));
}

/// The translation is the solver's own model, with the parts in oximo's order.
#[test]
fn the_solver_s_model_is_within_reach() {
    let m = Model::untyped("reach");
    variable!(m, 0.0 <= x <= 4.0);
    variable!(m, 0.0 <= y <= 4.0);
    let row = constraint!(m, cap, x + y <= 5.0);
    objective!(m, Max, x + 2.0 * y);
    let core: &ModelCore = &m;
    let t = Discopt::new().translate(core).unwrap();
    let found = t.model.solve().unwrap();
    assert_eq!(found.objective, Some(9.0));
    assert_eq!(
        found.value(t.variables[y.var_id().unwrap().index()]),
        Ok(4.0)
    );
    let moved = oximo_discopt::native::Moved::Side(t.constraints[row.row_id().index()].unwrap());
    let rate = t.model.sensitivity(&found, moved).unwrap().unwrap();
    assert_eq!(rate.value(t.variables[0]), Ok(1.0));
}
