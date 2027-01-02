//! The model API against optima worked out by hand and by enumeration.

use discopt_solver::{
    Constr, Expr, Log, Model, ModelError, ObjectiveSense, Outcome, RefusalKind, SolveStatus, Var,
    VarType,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const INF: f64 = f64::INFINITY;
use ObjectiveSense::{Maximize, Minimize};
use VarType::{Binary, Continuous, Integer};

fn optimal(m: &Model, objective: f64) -> Outcome {
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
    let tol = 2e-4 * objective.abs().max(1.0);
    assert!(
        (s.objective.unwrap() - objective).abs() <= tol,
        "{s:?} is not {objective}"
    );
    assert!((s.bound.unwrap() - objective).abs() <= tol, "{s:?}");
    assert!(objective.abs() < 1.0 || s.gap().unwrap() <= 2e-4);
    s
}

fn near(s: &Outcome, v: Var, x: f64) {
    assert!(
        (s.value(v).unwrap() - x).abs() <= 1e-3,
        "{:?} is not {x}",
        s.value(v)
    );
}

#[test]
fn a_linear_program_in_both_senses_with_a_constant() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, INF).unwrap();
    let y = m.add_var(Continuous, 0.0, INF).unwrap();
    m.add_constraint(2.0, x + y, 4.0).unwrap();
    m.add_constraint(-INF, x - y + 3.0, 4.0).unwrap(); // x - y <= 1
    m.set_objective(Maximize, 3.0 * x + y + 10.0).unwrap();
    let s = optimal(&m, 19.0); // x = 2.5, y = 1.5
    near(&s, x, 2.5);
    near(&s, y, 1.5);
    assert!(s.bound.unwrap() >= s.objective.unwrap());
    m.set_objective(Minimize, 3.0 * x + y + 10.0).unwrap();
    let s = optimal(&m, 12.0);
    near(&s, x, 0.0);
    assert!(s.bound.unwrap() <= s.objective.unwrap());
}

#[test]
fn integers_and_equations() {
    // 3a + 5b = 31 over the naturals: (2, 5) and (7, 2).
    let mut m = Model::new();
    let a = m.add_var(Integer, 0.0, INF).unwrap();
    let b = m.add_var(Integer, 0.0, INF).unwrap();
    m.add_constraint(31.0, 3.0 * a + 5.0 * b, 31.0).unwrap();
    m.set_objective(Minimize, a + b).unwrap();
    let s = optimal(&m, 7.0);
    assert_eq!((s.value(a).unwrap(), s.value(b).unwrap()), (2.0, 5.0));
    m.set_objective(Maximize, a + b - 1.0).unwrap();
    let s = optimal(&m, 8.0);
    assert_eq!((s.value(a).unwrap(), s.value(b).unwrap()), (7.0, 2.0));
}

#[test]
fn nonlinear_models_in_both_senses() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 4.0).unwrap();
    let n = m.add_var(Integer, 0.0, 3.0).unwrap();
    m.add_constraint(-INF, x * n, 5.0).unwrap();
    m.set_objective(Maximize, x + 2.0 * n + 1.0).unwrap();
    let s = optimal(&m, 7.0 + 5.0 / 3.0);
    near(&s, n, 3.0);
    // min (x - 1)^2 + e^n with x n >= 2: n = 1, x = 2.
    let mut m = Model::new();
    let x = m.add_var(Continuous, -5.0, 5.0).unwrap();
    let n = m.add_var(Integer, 0.0, 3.0).unwrap();
    m.add_constraint(2.0, x * n, INF).unwrap();
    m.set_objective(Minimize, (x - 1.0).pow(2.0) + n.exp())
        .unwrap();
    let s = optimal(&m, 1.0 + 1f64.exp());
    near(&s, x, 2.0);
    assert!(s.local_solves > 0);
}

/// Every operator and function, at a point its own equation fixes.
#[test]
fn every_operation_means_what_it_says() {
    type Case = (fn(Expr) -> Expr, f64);
    let cases: [Case; 14] = [
        (|x| x.exp(), 1.5f64.exp()),
        (|x| x.log(), 1.5f64.ln()),
        (|x| x.sqrt(), 1.5f64.sqrt()),
        (|x| x.sin(), 1.5f64.sin()),
        (|x| x.cos(), 1.5f64.cos()),
        (|x| x.tanh(), 1.5f64.tanh()),
        (|x| (x - 4.0).abs(), 2.5),
        (|x| x.pow(3.0), 3.375),
        (|x| x.pow(-0.5), 1.5f64.powf(-0.5)),
        (|x| 1.0 / x, 1.0 / 1.5),
        (|x| x.clone() * x.clone() / (x + 1.0), 0.9),
        (|x| -(2.0 * (x.clone() - x.pow(2.0))) / 4.0, 0.375),
        (|x| x.clone() - (x.clone() - x.exp()), 1.5f64.exp()),
        (
            |x| 2.0 * x * Expr::from(1.0).exp() - 0.0 * Expr::from(3.0),
            3.0 * 1f64.exp(),
        ),
    ];
    for (k, (f, want)) in cases.into_iter().enumerate() {
        let mut m = Model::new();
        let x = m.add_var(Continuous, 1.0, 2.0).unwrap();
        let y = m.add_var(Continuous, -10.0, 10.0).unwrap();
        m.add_constraint(1.5, x, 1.5).unwrap();
        m.add_constraint(0.0, f(x.into()) - y, 0.0).unwrap();
        m.set_objective(Minimize, y).unwrap();
        let s = m.solve().unwrap();
        assert_eq!(s.status, SolveStatus::Optimal, "case {k}");
        assert!(
            (s.objective.unwrap() - want).abs() <= 1e-4,
            "case {k}: {s:?} {want}"
        );
    }
}

#[test]
fn a_long_sum_is_not_deep() {
    let mut m = Model::new();
    let xs: Vec<Var> = (0..600)
        .map(|_| m.add_var(Continuous, 0.0, 1.0).unwrap())
        .collect();
    let mut e = Expr::from(0.0);
    for x in &xs {
        e += x.pow(2.0) - *x;
    }
    m.add_constraint(-INF, xs.iter().copied().sum::<Expr>(), 600.0)
        .unwrap();
    m.add_constraint(-INF, e, 1.0).unwrap();
    m.set_objective(Minimize, xs[0]).unwrap();
    optimal(&m, 0.0);
}

#[test]
fn indicators_at_one_and_at_zero() {
    // max x + y - 3 z: z = 0 forces x <= 2, z = 1 forces y = 1.
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 10.0).unwrap();
    let y = m.add_var(Continuous, 0.0, 4.0).unwrap();
    let z = m.add_var(Binary, 0.0, 1.0).unwrap();
    let low = m.add_indicator(z, false, -INF, x, 2.0).unwrap();
    let high = m.add_indicator(z, true, 2.0, 2.0 * y, 2.0).unwrap();
    m.set_objective(Maximize, x + y - 3.0 * z).unwrap();
    let s = optimal(&m, 8.0);
    assert_eq!(s.value(z), Ok(1.0));
    near(&s, y, 1.0);
    // Its own sides, coefficients and life can change like any other constraint's.
    m.set_sides(low, -INF, 7.0).unwrap();
    assert_eq!(optimal(&m, 11.0).value(z), Ok(0.0));
    m.set_coefficient(high, y, 0.5).unwrap(); // z = 1 now needs y = 4
    optimal(&m, 11.0);
    m.set_bounds(x, 0.0, 12.0).unwrap();
    assert_eq!(optimal(&m, 13.0).value(z), Ok(1.0));
    m.delete_constraint(low).unwrap();
    optimal(&m, 16.0);
}

#[test]
fn sos_constraints() {
    let mut m = Model::new();
    let x: Vec<Var> = [3.0, 5.0, 4.0, 2.0]
        .iter()
        .map(|&u| m.add_var(Continuous, 0.0, u).unwrap())
        .collect();
    m.set_objective(Maximize, x[0] + x[1] + x[2] + x[3])
        .unwrap();
    let one = m.add_sos1(&x).unwrap();
    near(&optimal(&m, 5.0), x[1], 5.0);
    m.delete_constraint(one).unwrap();
    let two = m.add_sos2(&[x[1], x[3], x[2], x[0]]).unwrap();
    let s = optimal(&m, 7.0);
    // At most two members are used, and those two are neighbours in the set's order.
    let used: Vec<usize> = [1, 3, 2, 0]
        .iter()
        .enumerate()
        .filter(|(_, &i)| s.value(x[i]).unwrap() != 0.0)
        .map(|(place, _)| place)
        .collect();
    assert!(matches!(used[..], [a, b] if b == a + 1), "{used:?}");
    m.delete_constraint(two).unwrap();
    m.add_sos2(&x).unwrap();
    let s = optimal(&m, 9.0);
    assert_eq!((s.value(x[0]), s.value(x[3])), (Ok(0.0), Ok(0.0)));
    // A member that cannot be 0 rules the others out.
    m.set_bounds(x[3], 1.0, 2.0).unwrap();
    optimal(&m, 6.0);
    m.add_sos1(&[x[0], x[3]]).unwrap();
    m.set_bounds(x[0], 1.0, 3.0).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
}

#[test]
fn a_missing_bound_is_derived_or_a_case() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, INF).unwrap();
    let z = m.add_var(Binary, 0.0, 1.0).unwrap();
    m.add_indicator(z, true, -INF, x, 1.0).unwrap();
    m.set_objective(Maximize, x + 10.0 * z).unwrap();
    // With z at 0 nothing holds x.
    assert_eq!(m.solve().unwrap().status, SolveStatus::Unbounded);
    // Another constraint bounds x by 6.
    m.add_constraint(-INF, 2.0 * x + z, 12.0).unwrap();
    let s = optimal(&m, 11.0);
    near(&s, x, 1.0);
    // The same for SOS. Here zero needs no bound but the other member does.
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, INF).unwrap();
    let y = m.add_var(Continuous, 0.0, 2.0).unwrap();
    m.add_sos1(&[y, x]).unwrap();
    m.set_objective(Minimize, (x - 3.0).pow(2.0) - y).unwrap();
    near(&optimal(&m, 0.0), x, 3.0);
}

#[test]
fn edits_between_solves() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 10.0).unwrap();
    let y = m.add_var(Continuous, 0.0, 10.0).unwrap();
    let c = m.add_constraint(-INF, 2.0 * x + 2.0 * y, 9.0).unwrap();
    m.set_objective(Maximize, 2.0 * x + y).unwrap();
    optimal(&m, 9.0);
    m.set_type(x, Integer).unwrap();
    optimal(&m, 8.5); // x = 4, y = 1/2
    m.set_bounds(x, 0.0, 2.0).unwrap();
    optimal(&m, 6.5); // y = 5/2
    m.set_objective_coefficient(y, 3.0).unwrap();
    optimal(&m, 13.5); // x = 0
    m.set_coefficient(c, y, 6.0).unwrap();
    optimal(&m, 4.0 + 3.0 * 5.0 / 6.0);
    m.set_sides(c, 1.0, 3.0).unwrap();
    optimal(&m, 2.0 + 0.5);
    let z = m.add_var(Integer, 0.0, 3.0).unwrap();
    let d = m.add_constraint(-INF, z * z, 5.0).unwrap(); // now nonlinear
    m.set_objective_coefficient(z, 1.0).unwrap();
    optimal(&m, 2.0 + 0.5 + 2.0);
    assert!(matches!(m.delete_var(z), Err(ModelError::InUse(_))));
    m.set_objective_coefficient(z, 0.0).unwrap();
    assert!(matches!(m.delete_var(z), Err(ModelError::InUse(_))));
    m.delete_constraint(d).unwrap();
    m.delete_var(z).unwrap();
    m.delete_constraint(c).unwrap();
    // The handles that are left still name what they did.
    let s = optimal(&m, 4.0 + 30.0);
    near(&s, x, 2.0);
    near(&s, y, 10.0);
}

#[test]
fn the_linear_part_of_a_nonlinear_body_can_change() {
    // min (x - 2)^2 - x + x*y: with y fixed to 0 the optimum of the first two is 2.5.
    let mut m = Model::new();
    let x = m.add_var(Continuous, -10.0, 10.0).unwrap();
    m.set_objective(Minimize, 2.0 * ((x - 2.0).pow(2.0) - x) + 1.0 + x)
        .unwrap();
    // 2 (x-2)^2 - x + 1 at x = 2.25
    let s = optimal(&m, 0.125 - 2.25 + 1.0);
    near(&s, x, 2.25);
    m.set_objective_coefficient(x, 0.0).unwrap();
    optimal(&m, 1.0);
}

#[test]
fn bad_handles_and_numbers_are_errors() {
    let (mut m, mut other) = (Model::new(), Model::new());
    let x = m.add_var(Continuous, 0.0, 1.0).unwrap();
    let gone = m.add_var(Continuous, 0.0, 1.0).unwrap();
    let c = m.add_constraint(0.0, x, 1.0).unwrap();
    let foreign = other.add_var(Continuous, 0.0, 1.0).unwrap();
    let foreign_c = other.add_constraint(0.0, foreign, 1.0).unwrap();
    m.delete_var(gone).unwrap();
    assert_eq!(m.delete_var(gone), Err(ModelError::DeletedHandle));
    assert_eq!(m.set_bounds(gone, 0.0, 2.0), Err(ModelError::DeletedHandle));
    assert_eq!(m.set_type(foreign, Integer), Err(ModelError::ForeignHandle));
    assert_eq!(
        m.add_constraint(0.0, x + gone, 1.0),
        Err(ModelError::DeletedHandle)
    );
    assert_eq!(
        m.set_objective(Minimize, x * foreign),
        Err(ModelError::ForeignHandle)
    );
    assert_eq!(
        m.set_objective_coefficient(gone, 1.0),
        Err(ModelError::DeletedHandle)
    );
    assert_eq!(
        m.set_sides(foreign_c, 0.0, 1.0),
        Err(ModelError::ForeignHandle)
    );
    assert_eq!(
        m.set_coefficient(c, gone, 1.0),
        Err(ModelError::DeletedHandle)
    );
    assert_eq!(m.add_sos1(&[x, foreign]), Err(ModelError::ForeignHandle));
    assert_eq!(m.add_sos1(&[x, x]), Err(ModelError::Repeated));
    assert_eq!(m.set_start(&[(gone, 1.0)]), Err(ModelError::DeletedHandle));
    assert_eq!(
        m.add_indicator(x, true, 0.0, x, 1.0),
        Err(ModelError::NotBinary)
    );
    let z = m.add_var(Binary, 0.0, 1.0).unwrap();
    let s1 = m.add_sos1(&[x, z]).unwrap();
    assert_eq!(m.set_sides(s1, 0.0, 1.0), Err(ModelError::NoSides));
    m.delete_constraint(s1).unwrap();
    assert_eq!(m.delete_constraint(s1), Err(ModelError::DeletedHandle));

    let crossed = Err(ModelError::Crossed {
        lower: 2.0,
        upper: 1.0,
    });
    assert_eq!(m.set_bounds(x, 2.0, 1.0), crossed);
    let bad = |r: Result<(), ModelError>| assert!(matches!(r, Err(ModelError::BadNumber(_))));
    bad(m.set_bounds(x, f64::NAN, 1.0));
    bad(m.set_bounds(x, 0.0, 1e20)); // the solver would read it as infinite
    bad(m.set_bounds(x, INF, INF));
    bad(m.set_coefficient(c, x, INF));
    bad(m.set_objective(Minimize, f64::NAN * x));
    bad(m.set_objective(Minimize, 1e15 * (1e15 * x)));
    bad(m.set_start(&[(x, f64::NAN)]));

    // Nothing above changed the model, and an outcome keeps to its own handles.
    m.set_objective(Maximize, x).unwrap();
    let s = optimal(&m, 1.0);
    assert_eq!(s.value(gone), Err(ModelError::DeletedHandle));
    assert_eq!(s.value(foreign), Err(ModelError::ForeignHandle));
    let later = m.add_var(Continuous, 0.0, 1.0).unwrap();
    assert_eq!(s.value(later), Err(ModelError::ForeignHandle));
    // A switch that stops being one is caught at the solve.
    m.add_indicator(z, true, 0.0, x, 0.0).unwrap();
    m.set_type(z, Continuous).unwrap();
    assert_eq!(m.solve().unwrap_err(), ModelError::NotBinary);
}

#[test]
fn options() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 1.0).unwrap();
    for name in ["sead", "tol", "nlp.toll"] {
        let r = m.set_option(name, 1.0).unwrap_err();
        assert_eq!(r, ModelError::UnknownOption(name.into()));
        assert_eq!(r.code(), "unknown_option");
    }
    for (name, value) in [
        ("time_limit", -1.0),
        ("time_limit", f64::NAN),
        ("rel_gap", -1e-3),
        ("abs_gap", INF),
        ("max_nodes", 1.5),
        ("threads", 1.5),
        ("random_seed", 0.5),
        ("nlp.tol", -1.0),
        ("nlp.max_iter", 2.5),
        ("nlp.print_level", 5.0),
    ] {
        let r = m.set_option(name, value);
        assert!(
            matches!(r, Err(ModelError::BadOption { .. })),
            "{name} {value}"
        );
    }
    m.set_objective(Maximize, x).unwrap();
    m.set_option("time_limit", INF).unwrap();
    m.set_option("threads", 2).unwrap();
    let word = m.set_option("threads", "many").unwrap_err();
    assert!(word.to_string().contains("many") && word.code() == "bad_option");
    m.set_option("abs_gap", 0.0).unwrap();
    m.set_option("rel_gap", 0.0).unwrap();
    optimal(&m, 1.0);
    m.set_option("time_limit", 0.0).unwrap();
    let y = m.add_var(Continuous, 0.0, 1.0).unwrap();
    m.add_constraint(0.0, x * y - y.pow(3.0), INF).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::TimeLimit);
}

/// The NLP solver's options reach it, and change what it does and not the answer.
#[test]
fn options_of_the_nlp_solver() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.1, 4.0).unwrap();
    let y = m.add_var(Continuous, 0.1, 4.0).unwrap();
    m.add_constraint(3.0, x * y, INF).unwrap();
    m.set_objective(Minimize, x.exp() + y * x.sin()).unwrap();
    m.set_option("keep_search", 0).unwrap();
    let plain = m.solve().unwrap();
    assert!(plain.nlp_iterations > plain.local_solves, "{plain:?}");
    m.set_option("nlp.max_iter", 0).unwrap();
    m.set_option("nlp.mu_strategy", "adaptive").unwrap();
    let none = m.solve().unwrap();
    assert_eq!(none.nlp_iterations, 0, "{none:?}");
    m.set_option("nlp.max_iter", 100).unwrap();
    let again = m.solve().unwrap();
    assert!(again.nlp_iterations > 0);
    for s in [none, again] {
        assert_eq!(s.status, SolveStatus::Optimal);
        let gap = (s.objective.unwrap() - plain.objective.unwrap()).abs();
        assert!(gap <= 1e-3, "{s:?} {plain:?}");
    }
}

#[test]
fn a_seed_changes_the_path_and_not_the_answer() {
    for nonlinear in [false, true] {
        let (mut m, x) = knapsack(nonlinear);
        let (objective, best) = best_knapsack(nonlinear);
        m.set_option("keep_search", 0).unwrap();
        for seed in 0..6 {
            m.set_option("random_seed", seed).unwrap();
            let (a, b) = (optimal(&m, objective), optimal(&m, objective));
            assert_eq!(a.nodes, b.nodes, "one seed is one path");
            for (&x, v) in x.iter().zip(&best) {
                assert_eq!(a.value(x), Ok(*v), "seed {seed}");
            }
        }
    }
}

#[test]
fn the_error_function() {
    // erf(x) = 0.5 at 0.4769362762044699, and the curve bends at 0 on the way.
    let mut m = Model::new();
    let x = m.add_var(Continuous, -3.0, 3.0).unwrap();
    m.add_constraint(0.5, x.erf(), 0.5).unwrap();
    m.set_objective(Minimize, x).unwrap();
    let s = m.solve().unwrap();
    assert!(
        (s.objective.unwrap() - 0.4769362762044699).abs() < 1e-4,
        "{s:?}"
    );
    // The steepest chord of a sum of two: x - erf(2x) is least where 4/sqrt(pi)
    // e^(-4x^2) = 1.
    let mut m = Model::new();
    let x = m.add_var(Continuous, -3.0, 3.0).unwrap();
    m.set_objective(Minimize, x - (2.0 * x).erf()).unwrap();
    let at = -3.0f64;
    let inner = 0.5 * (4.0 / std::f64::consts::PI.sqrt()).ln().sqrt();
    let f = |x: f64| x - libm::erf(2.0 * x);
    optimal(&m, f(at).min(f(inner)));
}

/// No multiple of a floating-point ray keeps a row of decimal data exactly. Each of these ran
/// to its time limit.
#[test]
fn unbounded_over_decimal_data() {
    for c in [0.04, 0.37, 1.0 / 3.0, 1234.567] {
        let mut m = Model::new();
        let x = m.add_var(Continuous, 0.0, INF).unwrap();
        let y = m.add_var(Continuous, 0.0, INF).unwrap();
        let z = m.add_var(Integer, 0.0, INF).unwrap();
        m.add_constraint(0.0, 9.0 * z - c * x, 0.0).unwrap();
        m.add_constraint(-1.3, 0.7 * x - 1.9 * y, INF).unwrap();
        m.set_objective(Maximize, x - 0.1 * y).unwrap();
        m.set_option("time_limit", 20).unwrap();
        let s = m.solve().unwrap();
        assert_eq!(s.status, SolveStatus::Unbounded, "{c}: {s:?}");
        assert!(s.bound.is_none() && s.value(x).is_ok());
        // With an end, it has an optimum.
        m.add_constraint(-INF, z, 12.0).unwrap();
        assert_eq!(m.solve().unwrap().status, SolveStatus::Optimal, "{c}");
    }
}

/// A direction along columns that occur only linearly leads away from every point, whatever the
/// nonlinear terms are. The search over boxes has no bound in any of them, and the first two
/// ended at their time limit.
#[test]
fn unbounded_along_the_linear_columns_of_a_nonlinear_model() {
    let model = |sense, goal: &dyn Fn(Var, Var, Var) -> Expr, most_z: f64| {
        let mut m = Model::new();
        let a = m.add_var(Continuous, -2.0, 2.0).unwrap();
        let y = m.add_var(Continuous, -INF, INF).unwrap();
        let z = m.add_var(Integer, 0.0, most_z).unwrap();
        m.add_constraint(-INF, y - 0.3 * z - a.pow(3.0), 4.0)
            .unwrap();
        m.set_objective(sense, goal(a, y, z)).unwrap();
        m.set_option("time_limit", 20).unwrap();
        (m, a)
    };
    let unbounded = |m: &Model| {
        let s = m.solve().unwrap();
        assert_eq!(s.status, SolveStatus::Unbounded, "{s:?}");
        assert!(s.bound.is_none() && s.objective.is_some());
        assert!(s.nodes < 100, "{}", s.nodes);
    };
    unbounded(&model(Minimize, &|a, y, _| (3.0 * a).sin() + 2.0 * y, INF).0);
    // `y` goes up only with `z`, a whole number.
    unbounded(&model(Maximize, &|a, y, z| (3.0 * a).sin() + y - 0.2 * z, INF).0);
    // Written otherwise, and with a term of the objective that has no value at every point.
    let written = model(
        Minimize,
        &|a, y, _| 0.5 * ((a + 1.9).log() + 4.0 * y) / 3.0,
        INF,
    );
    unbounded(&written.0);
    // `z` costs more than `y` brings, or has an end: these have an optimum.
    let s = model(Maximize, &|a, y, z| a.pow(3.0) + y - 0.31 * z, INF);
    optimal(&s.0, 20.0);
    let s = model(Maximize, &|a, y, z| a.pow(3.0) + y - 0.2 * z, 5.0);
    optimal(&s.0, 20.5);
    // A direction and no point.
    let (mut m, a) = model(Minimize, &|a, y, _| a.exp() + y, INF);
    m.add_constraint(3.0, a.pow(2.0) + a.sin(), INF).unwrap();
    unbounded(&m);
    m.add_constraint(-INF, a, 1.0).unwrap();
    m.add_constraint(-1.0, a, INF).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
    // A product with `y` is no linear column: `x y` has an end for `x = 0`.
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 1.0).unwrap();
    let y = m.add_var(Continuous, 0.0, INF).unwrap();
    m.add_constraint(-INF, x * y, 3.0).unwrap();
    m.add_constraint(1.0, x, INF).unwrap();
    m.set_objective(Maximize, y + x.sin()).unwrap();
    optimal(&m, 3.0 + 1f64.sin());
}

/// The square of a difference, written out. Its matrix is singular, which a factorisation in
/// floating point proves but for a multiple of the squared widths. Over these boxes that is no
/// small number, and the search over boxes ended at its limit or had no bound at all.
#[test]
fn a_singular_square_is_convex_over_any_box() {
    for wide in [10.0, 1e6, INF] {
        let mut m = Model::new();
        let [x, y] = [(); 2].map(|()| m.add_var(Continuous, -wide, wide).unwrap());
        m.set_option("time_limit", 20).unwrap();
        let square = || x.pow(2.0) - 2.0 * x * y + y.pow(2.0);
        m.set_objective(Minimize, square()).unwrap();
        assert!(optimal(&m, 0.0).nodes < 10);
        if wide < INF {
            // Else the multipliers leave a rounding for the whole width.
            m.set_objective(Minimize, square() + x - y).unwrap();
            assert!(optimal(&m, -0.25).nodes < 10);
        }
        m.set_objective(Maximize, 12.0 * x * y - 4.0 * x.pow(2.0) - 9.0 * y.pow(2.0))
            .unwrap();
        m.add_constraint(1.0, x + y, 2.0).unwrap();
        assert!(optimal(&m, 0.0).nodes < 10);
    }
}

/// A cost that ties with a row on a column without a bound: `-0.2333333333333333 y` against a
/// third of `-0.7 y`. Its reduced cost is a rounding, and no multipliers in floating point prove
/// a bound in any box of the other columns. The searches split these to the end of their time
/// (100 and 80000 nodes of them proved nothing), and the first one came back with a point at
/// 1e20 and what the rounding left of its objective.
#[test]
fn a_tie_on_an_open_column_is_bounded_in_every_box() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -INF, INF).unwrap();
    let y = m.add_var(Continuous, -4.0, INF).unwrap();
    let z = m.add_var(Continuous, -2.0, 2.0).unwrap();
    m.add_constraint(9.9, 3.0 * x - 0.7 * y, INF).unwrap();
    let goal = x - 0.2333333333333333 * y + z.pow(3.0) - z;
    m.set_objective(Minimize, goal).unwrap();
    m.set_option("time_limit", 20).unwrap();
    let s = optimal(&m, -2.7);
    assert!(s.nodes < 100 && s.value(x).unwrap().abs() < 1e12, "{s:?}");

    let mut m = Model::new();
    let whole = m.add_var(Integer, -3.0, INF).unwrap();
    let [p, q] = [(); 2].map(|()| m.add_var(Continuous, -INF, INF).unwrap());
    let r = m.add_var(Continuous, -4.0, INF).unwrap();
    let rows = [
        (0.3 * whole - p - r + 0.3333333333333333 * q, -1.9),
        (3.0 * whole - p - 3.0 * r + q, -0.5),
        (-3.0 * p - r + 0.1 * q, -3.0),
    ];
    for (row, low) in rows {
        m.add_constraint(low, row, INF).unwrap();
    }
    m.set_objective(Minimize, 2.0 * whole - 3.0 * p + 0.3 * r + q)
        .unwrap();
    m.set_option("time_limit", 20).unwrap();
    let s = optimal(&m, -17.8);
    assert!(s.nodes < 2000, "{s:?}");
}

#[test]
fn infeasible_and_unbounded() {
    let mut m = Model::new();
    let a = m.add_var(Integer, -INF, INF).unwrap();
    let b = m.add_var(Continuous, 0.0, INF).unwrap();
    let c = m.add_constraint(0.0, a - 3.0 * b, 0.0).unwrap();
    m.set_objective(Maximize, a).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Unbounded, "{s:?}");
    assert!(s.bound.is_none() && s.value(a).is_ok());
    m.set_objective(Minimize, a).unwrap();
    optimal(&m, 0.0);
    let d = m.add_constraint(-INF, a, -1.0).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Infeasible);
    assert_eq!(s.value(a), Err(ModelError::NoPoint));
    assert!(s.bound.is_none() && s.objective.is_none() && s.gap().is_none());
    // An unbounded relaxation with no integer point is not an unbounded model.
    m.delete_constraint(d).unwrap();
    m.delete_constraint(c).unwrap();
    m.set_type(b, Integer).unwrap();
    m.set_bounds(b, -INF, INF).unwrap();
    let odd = m.add_constraint(1.0, 2.0 * a - 2.0 * b, 1.0).unwrap();
    // The divisor of an equality settles it. That of a range is not looked at.
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
    m.delete_constraint(odd).unwrap();
    m.add_constraint(0.5, 2.0 * a - 2.0 * b, 1.5).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::InfeasibleOrUnbounded, "{s:?}");
    assert!(s.objective.is_none() && s.bound.is_none());
    // Nonlinear and infeasible.
    let mut m = Model::new();
    let x = m.add_var(Continuous, -3.0, 3.0).unwrap();
    m.add_constraint(-INF, x.pow(2.0) + x.cos(), 0.5).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
}

#[test]
fn degenerate_models() {
    let mut m = Model::new();
    optimal(&m, 0.0);
    m.set_objective(Maximize, 4.0).unwrap();
    optimal(&m, 4.0);
    let c = m.add_constraint(1.0, 0.0, 2.0).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
    m.delete_constraint(c).unwrap();
    // No constraints, and a feasibility problem without an objective.
    let x = m.add_var(Integer, -2.5, 2.5).unwrap();
    m.set_objective(Minimize, x).unwrap();
    optimal(&m, -2.0);
    m.set_objective(Minimize, 0.0).unwrap();
    m.add_constraint(3.0, x.pow(2.0) + x, INF).unwrap();
    let s = optimal(&m, 0.0);
    assert_eq!(s.value(x), Ok(2.0));
}

#[test]
fn refusals_name_their_reason() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 1.0).unwrap();
    m.set_objective(Minimize, x / 0.0).unwrap();
    match m.solve() {
        Err(ModelError::Refused(why)) => assert_eq!(why.kind, RefusalKind::Division),
        other => panic!("{other:?}"),
    }
}

/// Knapsack with a nonlinear or a linear value, many equal optima avoided.
fn knapsack(nonlinear: bool) -> (Model, Vec<Var>) {
    let mut m = Model::new();
    let x: Vec<Var> = (0..8)
        .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
        .collect();
    let weight = [12.0, 7.0, 11.0, 8.0, 9.0, 6.0, 5.0, 14.0];
    let value = [24.0, 13.0, 23.0, 15.0, 16.0, 11.0, 9.0, 28.0];
    let of = |c: &[f64]| x.iter().zip(c).map(|(&x, &c)| c * x).sum::<Expr>();
    m.add_constraint(-INF, of(&weight), 35.0).unwrap();
    let mut objective = of(&value);
    if nonlinear {
        objective -= 3.0 * (x[0] * x[2] + x[2] * x[7]);
    }
    m.set_objective(Maximize, objective).unwrap();
    (m, x)
}

fn best_knapsack(nonlinear: bool) -> (f64, Vec<f64>) {
    let weight = [12.0, 7.0, 11.0, 8.0, 9.0, 6.0, 5.0, 14.0];
    let value = [24.0, 13.0, 23.0, 15.0, 16.0, 11.0, 9.0, 28.0];
    let mut best = (f64::NEG_INFINITY, vec![]);
    for bits in 0..256u32 {
        let x: Vec<f64> = (0..8).map(|j| f64::from(bits >> j & 1)).collect();
        let dot = |c: &[f64]| x.iter().zip(c).map(|(a, b)| a * b).sum::<f64>();
        let penalty = if nonlinear {
            3.0 * (x[0] * x[2] + x[2] * x[7])
        } else {
            0.0
        };
        let v = dot(&value) - penalty;
        if dot(&weight) <= 35.0 && v > best.0 {
            best = (v, x);
        }
    }
    best
}

#[test]
fn start_points() {
    for nonlinear in [false, true] {
        let (mut m, x) = knapsack(nonlinear);
        m.set_option("keep_search", 0).unwrap();
        let (objective, best) = best_knapsack(nonlinear);
        let pairs = |v: &[f64]| x.iter().copied().zip(v.iter().copied()).collect::<Vec<_>>();
        let all_starts = [
            pairs(&best),
            pairs(&[1.0; 8]),               // too heavy
            pairs(&[0.4; 8]),               // not integral
            pairs(&[50.0; 8]),              // outside the bounds
            pairs(&best)[..3].to_vec(),     // part of the optimum
            vec![(x[5], 1.0), (x[6], 1.0)], // part of something worse
            vec![],
        ];
        for start in &all_starts {
            m.set_start(start).unwrap();
            optimal(&m, objective);
        }
        // With no search at all, a start is what there is.
        m.set_option("max_nodes", 0.0).unwrap();
        m.set_start(&pairs(&best)).unwrap();
        let s = m.solve().unwrap();
        assert!((s.objective.unwrap() - objective).abs() < 1e-9, "{s:?}");
        assert!(s.bound.is_none_or(|b| b >= objective - 1e-9));
    }
}

#[test]
fn a_partial_start_is_completed_by_the_local_solver() {
    // The integer is given, the continuous rest has to be found.
    let mut m = Model::new();
    let n = m.add_var(Integer, 0.0, 5.0).unwrap();
    let k = m.add_var(Integer, 0.0, 5.0).unwrap();
    let x = m.add_var(Continuous, 0.1, 10.0).unwrap();
    m.add_constraint(6.0, x * n, 6.0).unwrap();
    m.add_constraint(-INF, k - x, 0.0).unwrap();
    m.set_objective(Minimize, x + n - 0.1 * k).unwrap();
    m.set_option("max_nodes", 0.0).unwrap();
    m.set_start(&[(n, 4.0)]).unwrap();
    let s = m.solve().unwrap();
    assert!(s.objective.is_some(), "{s:?}");
    m.set_option("max_nodes", INF).unwrap();
    optimal(&m, 4.7); // n = 2, x = 3, k = 3
}

#[test]
fn starts_go_through_indicators_and_sos() {
    let mut m = Model::new();
    let x: Vec<Var> = (0..4)
        .map(|_| m.add_var(Continuous, 0.0, 5.0).unwrap())
        .collect();
    let z = m.add_var(Binary, 0.0, 1.0).unwrap();
    m.add_sos2(&x).unwrap();
    m.add_sos1(&[x[0], x[3], z]).unwrap();
    m.add_indicator(z, false, -INF, x[1] + x[2], 6.0).unwrap();
    m.set_objective(Maximize, x[0] + x[1] + x[2] + x[3] - z)
        .unwrap();
    m.set_option("max_nodes", 0.0).unwrap();
    let mut start = vec![(x[0], 0.0), (x[1], 5.0), (x[2], 4.0), (x[3], 0.0), (z, 1.0)];
    m.set_start(&start).unwrap();
    let s = m.solve().unwrap();
    assert!(s.objective.unwrap() >= 8.0 - 1e-9, "{s:?}");
    m.set_option("max_nodes", INF).unwrap();
    optimal(&m, 10.0); // x0 and x1 at 5
    start[4].1 = 0.0; // breaks the indicator
    m.forget();
    m.set_start(&start).unwrap();
    optimal(&m, 10.0);
}

#[test]
fn interrupt_and_log() {
    for nonlinear in [false, true] {
        let (mut m, _) = knapsack(nonlinear);
        m.set_option("keep_search", 0).unwrap();
        let lines = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = Arc::clone(&lines);
        m.set_log(Some(Log::new(move |l| sink.lock().unwrap().push(l.into()))));
        optimal(&m, best_knapsack(nonlinear).0);
        let text = lines.lock().unwrap().join("\n");
        assert!(
            text.contains("8 variables") && text.contains("optimal"),
            "{text}"
        );
        assert!(text.contains("node "), "{text}");
        let flag = Arc::new(AtomicBool::new(true));
        m.set_interrupt(Some(Arc::clone(&flag)));
        let s = m.solve().unwrap();
        // The linear root may already hold the proof when the flag is first read.
        let proved = !nonlinear && s.status == SolveStatus::Optimal;
        assert!(s.status == SolveStatus::Interrupted || proved, "{s:?}");
        let best = best_knapsack(nonlinear).0;
        assert!(s.bound.is_none_or(|b| b >= best - 1e-6), "{s:?}");
        flag.store(false, Ordering::Relaxed);
        optimal(&m, best);
    }
}

#[test]
#[cfg_attr(target_family = "wasm", ignore = "no threads")]
fn several_solves_at_once() {
    let threads: Vec<_> = (0..6)
        .map(|k| {
            std::thread::spawn(move || {
                let (m, _) = knapsack(k % 2 == 0);
                optimal(&m, best_knapsack(k % 2 == 0).0);
                1
            })
        })
        .collect();
    let done: i32 = threads.into_iter().map(|t| t.join().unwrap()).sum();
    assert_eq!(done, 6);
}

/// xorshift; the tests must not depend on the time.
struct Random(u64);

impl Random {
    fn below(&mut self, n: i64) -> i64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as i64
    }

    fn between(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below(hi - lo + 1)
    }
}

/// Random models over small integer boxes against every point of the box: linear and
/// quadratic, rows with one, two or equal sides, indicators, both kinds of SOS.
#[test]
fn random_models_agree_with_enumeration() {
    let mut r = Random(0x2610);
    let (mut solved, mut empty) = (0, 0);
    for case in 0..120 {
        let quadratic = case % 3 == 0;
        let mut m = Model::new();
        let boxes: Vec<(i64, i64)> = (0..4)
            .map(|_| {
                let lo = r.between(-2, 1);
                (lo, lo + r.between(1, 3))
            })
            .chain([(0, 1), (0, 1)])
            .collect();
        let vars: Vec<Var> = boxes
            .iter()
            .enumerate()
            .map(|(j, &(l, u))| {
                let kind = if j < 4 { Integer } else { Binary };
                m.add_var(kind, l as f64, u as f64).unwrap()
            })
            .collect();
        let n = vars.len();
        let mut points: Vec<Vec<i64>> = vec![vec![]];
        for &(l, u) in &boxes {
            points = points
                .iter()
                .flat_map(|p| (l..=u).map(|v| [&p[..], &[v]].concat()))
                .collect();
        }
        let coefficients = |r: &mut Random| (0..n).map(|_| r.between(-4, 4)).collect::<Vec<_>>();
        let of = |c: &[i64]| {
            vars.iter()
                .zip(c)
                .map(|(&x, &c)| c as f64 * x)
                .sum::<Expr>()
        };
        let dot = |c: &[i64], p: &[i64]| c.iter().zip(p).map(|(a, b)| a * b).sum::<i64>();
        let sides = |r: &mut Random| {
            let lo = r.between(-6, 3);
            match r.below(4) {
                0 => (None, Some(lo + 4)),
                1 => (Some(lo), None),
                2 => (Some(lo), Some(lo + r.between(1, 6))),
                _ => (Some(lo), Some(lo)),
            }
        };
        let end = |s: Option<i64>, open: f64| s.map_or(open, |v| v as f64);
        let inside = |v: i64, s: (Option<i64>, Option<i64>)| {
            s.0.is_none_or(|l| v >= l) && s.1.is_none_or(|u| v <= u)
        };

        let (c, s) = (coefficients(&mut r), sides(&mut r));
        m.add_constraint(end(s.0, -INF), of(&c), end(s.1, INF))
            .unwrap();
        points.retain(|p| inside(dot(&c, p), s));
        for _ in 0..2 {
            let (c, s) = (coefficients(&mut r), sides(&mut r));
            let (z, when) = (4 + r.below(2) as usize, r.below(2) == 1);
            m.add_indicator(vars[z], when, end(s.0, -INF), of(&c), end(s.1, INF))
                .unwrap();
            points.retain(|p| (p[z] == 1) != when || inside(dot(&c, p), s));
        }
        let most = 1 + r.below(2) as usize;
        let mut members: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() {
            members.swap(k, r.below(k as i64 + 1) as usize);
        }
        members.truncate(3 + r.below(2) as usize);
        let handles: Vec<Var> = members.iter().map(|&j| vars[j]).collect();
        if most == 1 {
            m.add_sos1(&handles).unwrap();
        } else {
            m.add_sos2(&handles).unwrap();
        }
        points.retain(|p| {
            let on: Vec<usize> = (0..members.len()).filter(|&k| p[members[k]] != 0).collect();
            on.is_empty() || on[on.len() - 1] - on[0] < most
        });

        let c = coefficients(&mut r);
        let q = if quadratic { r.between(1, 3) } else { 0 };
        let constant = r.between(-9, 9);
        let mut objective = of(&c) + constant as f64;
        if quadratic {
            objective += q as f64 * (vars[0] * vars[1]) - vars[2].pow(2.0);
        }
        let maximize = r.below(2) == 1;
        m.set_objective(if maximize { Maximize } else { Minimize }, objective)
            .unwrap();
        let worth = |p: &Vec<i64>| {
            let extra = if quadratic {
                q * p[0] * p[1] - p[2] * p[2]
            } else {
                0
            };
            dot(&c, p) + constant + extra
        };
        let best = match maximize {
            true => points.iter().map(worth).max(),
            false => points.iter().map(worth).min(),
        };
        let s = m.solve().unwrap();
        match best {
            None => {
                assert_eq!(s.status, SolveStatus::Infeasible, "case {case}");
                empty += 1;
            }
            Some(best) => {
                assert_eq!(s.status, SolveStatus::Optimal, "case {case} {s:?} {best}");
                let found = s.objective.unwrap();
                assert!(
                    (found - best as f64).abs() < 1e-6,
                    "case {case} {s:?} {best}"
                );
                let p: Vec<i64> = vars.iter().map(|&v| s.value(v).unwrap() as i64).collect();
                assert!(points.contains(&p), "case {case}: {p:?} breaks the model");
                solved += 1;
            }
        }
    }
    assert!(solved >= 60 && empty >= 5, "{solved} solved, {empty} empty");
}

/// A function of one variable is defined on part of the variable's box only.
#[test]
fn a_domain_inside_the_box() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -2.0, 3.0).unwrap();
    m.set_objective(Minimize, Expr::from(x).sqrt() + 0.1 * x)
        .unwrap();
    near(&optimal(&m, 0.0), x, 0.0);
    m.set_bounds(x, -2.0, -1.0).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
}

fn xlogx(t: f64) -> f64 {
    if t == 0.0 {
        0.0
    } else {
        t * t.ln()
    }
}

/// `x ln x` and the relative entropy have a value at 0, where `x * log(x)` has none; a
/// number in either folds, and `evaluate` reads them all.
#[test]
fn entropies_are_closed_at_zero() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 1.0).unwrap();
    let y = m.add_var(Continuous, 0.0, 1.0).unwrap();
    let whole = m.add_constraint(1.0, x + y, 1.0).unwrap();
    m.set_objective(Maximize, x.xlogx() + y.xlogx()).unwrap();
    let s = optimal(&m, 0.0);
    assert!(s.value(x).unwrap().min(s.value(y).unwrap()) < 1e-3);
    m.set_objective(Maximize, x.centropy(2.0) + y.xlogx())
        .unwrap();
    let s = optimal(&m, 0.0);
    near(&s, x, 0.0);
    m.set_bounds(x, 0.0, 0.0).unwrap();
    m.set_sides(whole, 0.5, 0.5).unwrap();
    let two = Expr::from(2.0);
    let numbers = two.clone().xlogx() + two.clone().centropy(4.0) + two.log2();
    m.set_objective(Minimize, numbers.clone() + y.log2() + y.log10())
        .unwrap();
    let want = 1.0 + 0.5f64.log2() + 0.5f64.log10();
    let s = optimal(&m, want);
    let read = numbers + x.xlogx() + x.centropy(y) + y.log2() + y.log10();
    assert!((s.evaluate(&read).unwrap() - want).abs() < 1e-6);
    assert!(s.evaluate(&(y - 1.0).xlogx()).unwrap().is_nan());
    assert!(s.evaluate(&y.centropy(x)).unwrap().is_nan());
}

/// Every function the search relaxes by rule, in a product, against a grid.
#[test]
fn each_function_is_solved_to_its_grid_optimum() {
    type F = (&'static str, fn(Expr) -> Expr, fn(f64) -> f64, f64, f64);
    let cases: [F; 28] = [
        ("tan", Expr::tan, f64::tan, -1.2, 1.3),
        ("asin", Expr::asin, f64::asin, -1.0, 0.9),
        ("acos", Expr::acos, f64::acos, -0.9, 1.0),
        ("atan", Expr::atan, f64::atan, -4.0, 3.0),
        ("sinh", Expr::sinh, f64::sinh, -2.0, 1.5),
        ("cosh", Expr::cosh, f64::cosh, -2.0, 1.5),
        ("asinh", Expr::asinh, f64::asinh, -4.0, 3.0),
        ("acosh", Expr::acosh, f64::acosh, 1.0, 5.0),
        ("atanh", Expr::atanh, f64::atanh, -0.9, 0.8),
        ("log1p", Expr::log1p, f64::ln_1p, -0.8, 4.0),
        ("expm1", Expr::expm1, f64::exp_m1, -2.0, 1.0),
        (
            "sigmoid",
            Expr::sigmoid,
            |t| 1.0 / (1.0 + (-t).exp()),
            -5.0,
            6.0,
        ),
        ("softplus", Expr::softplus, |t| t.exp().ln_1p(), -4.0, 3.0),
        (
            "sign",
            Expr::sign,
            |t| f64::from(i8::from(t > 0.0) - i8::from(t < 0.0)),
            -1.0,
            2.0,
        ),
        ("log2", Expr::log2, f64::log2, 0.2, 4.0),
        ("log10", Expr::log10, f64::log10, 0.2, 4.0),
        ("xlogx", Expr::xlogx, xlogx, 0.0, 2.0),
        ("entropy", Expr::entropy, |t| -xlogx(t), 0.0, 2.0),
        ("exp2", Expr::exp2, f64::exp2, -2.0, 1.5),
        (
            "centropy",
            |x| x.clone().centropy(3.0 - x),
            |t| xlogx(t) - t * (3.0 - t).ln(),
            0.0,
            2.5,
        ),
        ("norm_cdf", Expr::norm_cdf, norm_cdf, -3.0, 2.0),
        (
            "log_norm_cdf",
            Expr::log_norm_cdf,
            |t| norm_cdf(t).ln(),
            -3.0,
            2.0,
        ),
        (
            "signed_pow above 1",
            |x| x.signed_pow(1.852),
            |t| t * t.abs().powf(0.852),
            -1.5,
            2.0,
        ),
        (
            "signed_pow below 1",
            |x| x.signed_pow(0.54),
            |t| t.signum() * t.abs().powf(0.54),
            -1.5,
            2.0,
        ),
        (
            "signed_pow of 2",
            |x| x.signed_pow(2.0),
            |t| t * t.abs(),
            -2.0,
            1.0,
        ),
        ("cbrt", Expr::cbrt, f64::cbrt, -2.0, 1.0),
        ("max", |x| x.max(0.4), |t| t.max(0.4), -1.0, 2.0),
        (
            "min",
            |x| x.clone().min(x.pow(2.0)),
            |t| t.min(t * t),
            -1.0,
            2.0,
        ),
    ];
    for (name, make, f, lo, hi) in cases {
        for sense in [Minimize, Maximize] {
            let mut m = Model::new();
            let x = m.add_var(Continuous, lo, hi).unwrap();
            let y = m.add_var(Continuous, -1.0, 2.0).unwrap();
            let cost = make(x.into()) * y + 0.3 * x - 0.2 * y.pow(2.0);
            m.set_objective(sense, cost).unwrap();
            let sign = if sense == Minimize { 1.0 } else { -1.0 };
            let mut best = f64::INFINITY;
            for i in 0..=2000 {
                let t = (lo + (hi - lo) * f64::from(i) / 2000.0).clamp(lo, hi);
                for k in 0..=60 {
                    let y = -1.0 + 3.0 * f64::from(k) / 60.0;
                    best = best.min(sign * (f(t) * y + 0.3 * t - 0.2 * y * y));
                }
            }
            let s = m.solve().unwrap();
            assert_eq!(s.status, SolveStatus::Optimal, "{name}");
            let (v, b) = (sign * s.objective.unwrap(), sign * s.bound.unwrap());
            assert!(b <= v + 1e-9 * (1.0 + v.abs()), "{name}: {b} past {v}");
            let tol = 2e-3 * (1.0 + best.abs());
            assert!(
                b <= best + 1e-9 && v <= best + tol,
                "{name}: {v} {b} {best}"
            );
            assert!(b >= best - tol, "{name}: {b} {best}");
        }
    }
}

/// An angle on each side of its jump, as far as the bounds or the rows tell, against a grid.
#[test]
fn angles_are_solved_to_their_grid_optimum() {
    type Box = [(f64, f64); 2];
    // The box of `y` and `x`, and a row `c . (y, x) >= 0.25`.
    let cases: [(&str, Box, Option<[f64; 2]>); 8] = [
        ("right", [(-2.0, 2.0), (0.2, 3.0)], None),
        ("above", [(0.3, 2.0), (-3.0, 2.0)], None),
        ("below", [(-2.0, -0.3), (-3.0, 2.0)], None),
        ("above and right", [(0.3, 2.0), (1.0, 2.0)], None),
        (
            "right by a row",
            [(-2.0, 2.0), (-1.0, 3.0)],
            Some([0.0, 1.0]),
        ),
        (
            "below by a row",
            [(-2.0, 1.0), (-3.0, 3.0)],
            Some([-1.0, 0.0]),
        ),
        ("x is a number", [(-2.0, 3.0), (2.0, 2.0)], None),
        ("y is a number", [(-1.0, -1.0), (-2.0, 3.0)], None),
    ];
    for (name, [of_y, of_x], row) in cases {
        for sense in [Minimize, Maximize] {
            let mut m = Model::new();
            let y = m.add_var(Continuous, of_y.0, of_y.1).unwrap();
            let x = m.add_var(Continuous, of_x.0, of_x.1).unwrap();
            if let Some([a, b]) = row {
                m.add_constraint(0.25, a * y + b * x, f64::INFINITY)
                    .unwrap();
            }
            let cost = y.atan2(x) * x + 0.3 * y.pow(2.0) - 0.2 * x;
            m.set_objective(sense, cost.clone()).unwrap();
            assert_eq!(m.refusal().unwrap(), None, "{name}");
            let sign = if sense == Minimize { 1.0 } else { -1.0 };
            let at = |(l, u): (f64, f64), k: u32| l + (u - l) * f64::from(k) / 800.0;
            let mut best = f64::INFINITY;
            for (i, k) in (0..=800).flat_map(|i| (0..=800).map(move |k| (i, k))) {
                let (y, x) = (at(of_y, i), at(of_x, k));
                if row.is_none_or(|[a, b]| a * y + b * x >= 0.25) {
                    best = best.min(sign * (y.atan2(x) * x + 0.3 * y * y - 0.2 * x));
                }
            }
            let s = m.solve().unwrap();
            assert_eq!(s.status, SolveStatus::Optimal, "{name}");
            let (v, b) = (sign * s.objective.unwrap(), sign * s.bound.unwrap());
            assert!(
                (s.evaluate(&cost).unwrap() - sign * v).abs() <= 1e-9,
                "{name}"
            );
            let tol = 1e-2 * (1.0 + best.abs());
            assert!(
                b <= best + 1e-9 && v <= best + 1e-6,
                "{name}: {v} {b} {best}"
            );
            assert!(b >= best - tol, "{name}: {b} {best}");
        }
    }
}

/// An angle of fixed variables is a number, and the linear model that is left has no optimum.
#[test]
fn an_angle_does_not_hold_an_unbounded_model() {
    let mut m = Model::new();
    let y = m.add_var(Continuous, 1.0, 1.0).unwrap();
    let x = m.add_var(Continuous, -2.0, -2.0).unwrap();
    let z = m.add_var(Continuous, f64::NEG_INFINITY, 1.0).unwrap();
    m.set_objective(Minimize, y.atan2(x) + z).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Unbounded);
    m.set_objective(Maximize, y.atan2(x) + z).unwrap();
    optimal(&m, 1f64.atan2(-2.0) + 1.0);
}

/// What a function needs of its arguments is asked of the model before a solve, and the solve
/// gives the same answer.
#[test]
fn a_function_outside_of_its_part_is_refused() {
    let same = |m: &Model, what: &str| {
        let why = m.refusal().unwrap().expect(what).to_string();
        assert!(why.contains(what), "{why}");
        match m.solve() {
            Err(ModelError::Refused(by)) => assert_eq!(by.to_string(), why),
            other => panic!("{what}: {other:?}"),
        }
    };
    let solved = |m: &Model, want: f64| {
        assert_eq!(m.refusal().unwrap(), None);
        optimal(m, want);
    };
    let mut m = Model::new();
    let x = m.add_var(Continuous, -1.0, 1.0).unwrap();
    let y = m.add_var(Continuous, -1.0, 1.0).unwrap();
    m.set_objective(Minimize, y.atan2(x)).unwrap();
    same(&m, "atan2");
    // Not read any more, and in a row that says nothing of `x`.
    m.set_objective(Minimize, x).unwrap();
    solved(&m, -1.0);
    let row = m.add_constraint(0.5, y.atan2(x), 1.0).unwrap();
    same(&m, "atan2");
    m.add_constraint(0.5, x + 0.1 * y, 2.0).unwrap();
    solved(&m, 0.5 / (1.0 + 0.1 * 1f64.tan()));
    m.delete_constraint(row).unwrap();
    // No point at all: there is nothing to refuse.
    m.set_objective(Minimize, y.atan2(x - 0.9)).unwrap();
    same(&m, "atan2");
    m.add_constraint(5.0, x + y, 6.0).unwrap();
    assert_eq!(m.refusal().unwrap(), None);
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);

    let mut m = Model::new();
    let x = m.add_var(Continuous, -1.0, 1.0).unwrap();
    let n = m.add_var(Integer, 2.0, 3.0).unwrap();
    m.set_objective(Minimize, x.powf(n)).unwrap();
    same(&m, "variable exponent");
    m.add_constraint(0.5, x, 1.0).unwrap();
    solved(&m, 0.125);
    // Two values, which a table has.
    m.set_objective(Minimize, Expr::from(-2.0).powf(n)).unwrap();
    solved(&m, -8.0);
    m.set_objective(Minimize, Expr::from(2.0).powf(-n)).unwrap();
    solved(&m, 0.125);
}

/// The angle of two numbers or fixed variables. Zero has no sign, as the numbers 0 and -0 are the same.
#[test]
fn angles_of_numbers() {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    let mut m = Model::new();
    let t = m.add_var(Continuous, 2.0, 3.0).unwrap();
    let a = m.add_var(Continuous, 0.0, 0.0).unwrap();
    let b = m.add_var(Continuous, 0.0, 0.0).unwrap();
    for (y, x, angle) in [
        (1.0, 1.0, FRAC_PI_4),
        (-1.0, -1.0, -3.0 * FRAC_PI_4),
        (0.0, -1.0, PI),
        (-0.0, -1.0, PI),
        (0.0, -0.0, 0.0),
        (-3.0, 0.0, -FRAC_PI_2),
    ] {
        let want = angle * if angle < 0.0 { 3.0 } else { 2.0 };
        let of_numbers = Expr::from(y).atan2(x);
        m.set_bounds(a, y, y).unwrap();
        m.set_bounds(b, x, x).unwrap();
        for of in [of_numbers, a.atan2(b)] {
            m.set_objective(Minimize, t * of).unwrap();
            let s = m.solve().unwrap();
            assert!((s.objective.unwrap() - want).abs() < 1e-9, "{y} {x}");
        }
        let s = m.solve().unwrap();
        assert_eq!(s.evaluate(&(y * t / t).atan2(x * t / t)).unwrap(), angle);
    }
}

/// A rotated cone holds no point with two negative sides, whose product is as good.
#[test]
fn a_rotated_cone_has_one_half() {
    let mut m = Model::new();
    let u = m.add_var(Continuous, -10.0, 10.0).unwrap();
    let v = m.add_var(Continuous, -10.0, 10.0).unwrap();
    let w = m.add_var(Continuous, 3.0, 9.0).unwrap();
    let cone = m
        .add_rotated_norm([w.into(), Expr::from(4.0)], u, v)
        .unwrap();
    m.set_objective(Minimize, u + v).unwrap();
    let s = optimal(&m, 50f64.sqrt());
    near(&s, u, 12.5f64.sqrt());
    near(&s, w, 3.0);
    // `|(2 w, 8, 2 u - v)| <= 2 u + v`: moving that side by `d` moves `u + v` by `d * force`.
    let force = m.multipliers(&s).unwrap().dual(cone).unwrap().abs();
    let less = |d: f64| {
        let mut m = Model::new();
        let u = m.add_var(Continuous, 0.0, 10.0).unwrap();
        let v = m.add_var(Continuous, 0.0, 10.0).unwrap();
        m.add_norm([Expr::from(6.0), 8.0.into(), 2.0 * u - v], 2.0 * u + v - d)
            .unwrap();
        m.set_objective(Minimize, u + v).unwrap();
        m.solve().unwrap().objective.unwrap()
    };
    let slope = (less(1e-2) - less(-1e-2)) / 2e-2;
    assert!((force - slope).abs() < 1e-3, "{force} {slope}");
    m.set_bounds(v, -10.0, -1.0).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
}

/// `(1 + erf(t / sqrt(2))) / 2` by the series of `erf`, for `|t| <= 3`.
fn norm_cdf(t: f64) -> f64 {
    let (mut term, mut sum) = (t, t);
    for k in 1..60 {
        term *= -t * t / (2.0 * f64::from(k));
        sum += term / f64::from(2 * k + 1);
    }
    0.5 + sum / (2.0 * std::f64::consts::PI).sqrt()
}

/// The exponent of a signed power decides what it is, and the logarithm of a normal distribution
/// has a value where the distribution function has none.
#[test]
fn signed_powers_and_normal_distributions_by_value() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -50.0, 50.0).unwrap();
    m.set_objective(Minimize, 0.0 * x).unwrap();
    let mut at = |t: f64| {
        m.set_bounds(x, t, t).unwrap();
        let s = m.solve().unwrap();
        move |e: Expr| s.evaluate(&e).unwrap()
    };
    let near = |a: f64, b: f64| assert!((a - b).abs() <= 1e-13 * b.abs(), "{a} is not {b}");
    for t in [-8.0, -0.3, 0.0, 0.3, 8.0] {
        let of = at(t);
        near(of(x.signed_pow(1.0)), t);
        near(of(x.signed_pow(3.0)), t * t * t);
        near(of(x.signed_pow(2.0)), t * t.abs());
        near(of(x.cbrt()), t.cbrt());
    }
    // By mpmath.
    let of = at(-10.0);
    near(of(x.norm_cdf()), 7.619_853_024_160_527e-24);
    near(of(x.log_norm_cdf()), -53.231_285_150_512_47);
    near(of(x.norm_cdf().log()), -53.231_285_150_512_47);
    let of = at(-40.0);
    assert_eq!(of(x.norm_cdf()), 0.0);
    near(of(x.log_norm_cdf()), -804.608_442_013_753_8);
    near(of(x.norm_cdf().log()), -804.608_442_013_753_8);
    let ln_10 = std::f64::consts::LN_10;
    near(of(x.norm_cdf().log10()), -804.608_442_013_753_8 / ln_10);
    for p in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let refused = m.add_constraint(0.0, x.signed_pow(p), 1.0);
        assert!(matches!(refused, Err(ModelError::BadNumber(_))), "{p}");
    }
}

/// The flows of a looped water network by the Hazen-Williams law, with pipes whose direction is
/// not known beforehand: the heads lost around the loop add up to 0.
#[test]
fn flows_in_a_loop_balance_their_heads() {
    let mut m = Model::new();
    let ab = m.add_var(Continuous, -10.0, 10.0).unwrap();
    let ac = m.add_var(Continuous, -10.0, 10.0).unwrap();
    let bc = m.add_var(Continuous, -10.0, 10.0).unwrap();
    // 5 in at a, 2 out at b and 3 at c.
    m.add_constraint(5.0, ab + ac, 5.0).unwrap();
    m.add_constraint(2.0, ab - bc, 2.0).unwrap();
    let lost = |q: Var, k: f64| k * q.signed_pow(1.852);
    m.add_constraint(0.0, lost(ab, 1.0) + lost(bc, 2.0) - lost(ac, 0.5), 0.0)
        .unwrap();
    // The flow on the third pipe, by bisection.
    let law = |q: f64| q.signum() * q.abs().powf(1.852);
    let (mut low, mut high) = (-10.0, 10.0);
    for _ in 0..100 {
        let q = 0.5 * (low + high);
        match law(q + 2.0) + 2.0 * law(q) - 0.5 * law(3.0 - q) < 0.0 {
            true => low = q,
            false => high = q,
        }
    }
    for sense in [Minimize, Maximize] {
        m.set_objective(sense, bc).unwrap();
        let s = optimal(&m, low);
        near(&s, bc, low);
    }
}

/// Multipliers of the new functions are slopes, and where a slope is infinite there are none.
#[test]
fn multipliers_of_signed_powers_and_tails() {
    let slope = |f: fn(Expr) -> Expr, lo: f64, hi: f64| {
        let mut m = Model::new();
        let x = m.add_var(Continuous, lo, hi).unwrap();
        m.set_objective(Minimize, f(x.into())).unwrap();
        let s = m.solve().unwrap();
        m.multipliers(&s).and_then(|d| d.reduced_cost(x))
    };
    let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-3 * b.abs(), "{a} is not {b}");
    close(slope(|x| x.cbrt(), -8.0, 1.0).unwrap(), 1.0 / 12.0);
    close(slope(|x| x.signed_pow(1.5), 4.0, 9.0).unwrap(), 3.0);
    // `1 / F(-6)` is 1e9, and its cube root has a slope of 2e3.
    let rate = slope(|x| -(1.0 / (-x).norm_cdf()).cbrt(), 1.0, 6.0);
    close(rate.unwrap(), -2_062.088_214_624_774);
    // At 0, held by a bound and by a row.
    for (lo, by_row) in [(0.0, false), (-1.0, true)] {
        let mut m = Model::new();
        let x = m.add_var(Continuous, lo, 1.0).unwrap();
        if by_row {
            m.add_constraint(0.0, x, 0.0).unwrap();
        }
        m.set_objective(Minimize, x.cbrt()).unwrap();
        let s = optimal(&m, 0.0);
        assert_eq!(s.value(x).unwrap(), 0.0);
        let none = m.multipliers(&s);
        assert!(matches!(none, Err(ModelError::NoPoint)), "{lo}: {none:?}");
    }
}

/// A chance constraint far in the tail: `P(a x + z > 20) <= 1e-9`, whose answer is a quantile.
#[test]
fn a_chance_constraint_reaches_its_quantile() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 30.0).unwrap();
    let risk = (x - 20.0).norm_cdf().log10();
    m.add_constraint(-INF, risk, -9.0).unwrap();
    m.set_objective(Maximize, x).unwrap();
    optimal(&m, 20.0 - 5.997_807_015_007_687);
}

/// Free variables in products, an objective without a bound of its own, a product of
/// five variables and a variable power.
#[test]
fn open_boxes_and_wide_products_are_solved() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -INF, INF).unwrap();
    let y = m.add_var(Continuous, -INF, INF).unwrap();
    // The three-hump camel function.
    let hump = 2.0 * x.pow(2.0) - 1.05 * x.pow(4.0) + x.pow(6.0) / 6.0 - x * y + y.pow(2.0);
    m.set_objective(Minimize, hump).unwrap();
    let s = optimal(&m, 0.0);
    near(&s, x, 0.0);

    let mut m = Model::new();
    let v: Vec<Var> = (0..5)
        .map(|_| m.add_var(Integer, 1.0, 4.0).unwrap())
        .collect();
    let product = v[1..].iter().fold(Expr::from(v[0]), |p, &v| p * v);
    m.add_constraint(-INF, v.iter().copied().sum::<Expr>(), 12.0)
        .unwrap();
    m.set_objective(Maximize, product).unwrap();
    optimal(&m, 72.0); // 3 3 2 2 2

    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.1, 3.0).unwrap();
    let y = m.add_var(Continuous, -1.0, 2.0).unwrap();
    m.set_objective(Minimize, Expr::from(x).powf(y) + (y - 1.0).pow(2.0))
        .unwrap();
    let grid = (0..=300).flat_map(|i| (0..=300).map(move |k| (i, k)));
    let best = grid
        .map(|(i, k)| {
            (
                0.1 + 2.9 * f64::from(i) / 300.0,
                -1.0 + f64::from(k) / 100.0,
            )
        })
        .map(|(x, y)| x.powf(y) + (y - 1.0) * (y - 1.0))
        .fold(INF, f64::min);
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!((s.objective.unwrap() - best).abs() <= 1e-3, "{s:?} {best}");
}

#[test]
fn no_time_is_an_answer_not_a_refusal() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.5, 3.0).unwrap();
    m.set_objective(Minimize, x.sin() * x).unwrap();
    m.set_option("time_limit", 0.0).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::TimeLimit);
}

/// `min j + 2 b` over `64 j + 63 x b >= 65536 + 2^-15`: 1025, as `j = 1024, b = 0` misses the
/// row by more than its tolerance. The MILP of the products took that point, and the model
/// with the integers fixed at it was solved again by the same way, without end: a stack
/// overflow.
#[test]
fn a_point_that_fixing_the_integers_does_not_repair_ends_the_repair() {
    let mut m = Model::new();
    let j = m.add_var(Integer, 0.0, 1026.0).unwrap();
    let b = m.add_var(Binary, 0.0, 1.0).unwrap();
    let x = m.add_var(Continuous, 0.0, 1.0).unwrap();
    let least = 65536.0 + 2f64.powi(-15);
    m.add_constraint(least, 64.0 * j + 63.0 * x * b, f64::INFINITY)
        .unwrap();
    m.set_objective(Minimize, j + 2.0 * b).unwrap();
    m.set_option("max_nodes", 200).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.objective, Some(1025.0), "{s:?}");
    assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
    assert!(s.bound.unwrap() <= 1025.0);
    // The LP takes the point of `j = 1024, b = 1` that the check refuses.
    let mut m = Model::new();
    let j = m.add_var(Integer, 1023.0, 1024.0).unwrap();
    let b = m.add_var(Integer, 0.0, 1.0).unwrap();
    let x = m.add_var(Continuous, 0.0, 1.0).unwrap();
    m.add_constraint(least, 64.0 * j + 63.0 * x.powf(1.5) * b, f64::INFINITY)
        .unwrap();
    m.set_objective(Minimize, j + 2.0 * b).unwrap();
    m.set_option("max_nodes", 200).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.objective, Some(1026.0), "{s:?}");
    assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
}

/// `z >= log10(10^x + 10^y)` with `x + y >= -14`: the root closes with a point at hand, and the
/// middle of the box leads to none (41,884 nodes in 3 s, open, before it tried others).
#[test]
fn a_model_gets_its_first_point_before_the_root() {
    for kind in [None, Some(Binary)] {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -9.0, -6.0).unwrap();
        let y = m.add_var(Continuous, -9.0, -6.0).unwrap();
        let z = m.add_var(Continuous, -20.0, 0.0).unwrap();
        m.add_constraint(-14.0, x + y, f64::INFINITY).unwrap();
        let ten = |v: Var| (10f64.ln() * v).exp();
        let mut row = ten(x) + ten(y) - ten(z);
        if let Some(kind) = kind {
            row = row + m.add_var(kind, 0.0, 1.0).unwrap();
        }
        m.add_constraint(f64::NEG_INFINITY, row, 0.0).unwrap();
        m.set_objective(Minimize, z).unwrap();
        m.set_option("max_nodes", 200).unwrap();
        let s = m.solve().unwrap();
        assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
        assert!((s.objective.unwrap() - 2e-7f64.log10()).abs() < 1e-5);
    }
}

/// `x^6` near the optimum is past the LP's infinity, so no LP point matches its column. The
/// search never asked about one and split boxes to its limit (510,000 nodes in 8 s).
#[test]
fn an_optimum_where_a_term_is_past_the_lps_infinity_is_found() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 2e3, 1e4).unwrap();
    let y = m.add_var(Continuous, 0.0, 10.0).unwrap();
    let row = 1.0 * y - (1.0 * x).pow(6.0);
    m.add_constraint(-INF, row, 0.0).unwrap();
    m.set_objective(Minimize, 1e-6 * (x - 5e3).pow(2.0) - y)
        .unwrap();
    m.set_option("max_nodes", 200.0).unwrap();
    optimal(&m, -10.0);
}

/// A function without a value anywhere in the box leaves no point, whatever is round it.
/// Refused before, or not decided.
#[test]
fn a_function_without_any_value_is_infeasible() {
    let mut m = Model::new();
    let x = m.add_var(Integer, 1.0, 3.0).unwrap();
    m.add_constraint(-1.0, (x - 4.0).log().atan(), INF).unwrap();
    m.set_objective(Minimize, x * x).unwrap();
    let s = m.solve().unwrap();
    assert_eq!((s.status, s.objective), (SolveStatus::Infeasible, None));
}

/// `max(-1 / x, -5)` is a number in floating point at `x = 0`, and another one at `-0`.
#[test]
fn a_pole_is_no_point() {
    let mut m = Model::new();
    let x = m.add_var(Integer, 0.0, 3.0).unwrap();
    m.add_constraint(-INF, (-1.0 / x).max(-5.0), 1.0).unwrap();
    m.set_objective(Minimize, x).unwrap();
    near(&optimal(&m, 1.0), x, 1.0);
}

/// `1e6 / 3` as rounded is short of `3 x >= 1e6` by 5.8e-11, so the model has no point. The value
/// of `x` counted as a decimal that is off by a rounding, and the solve ended `Optimal`.
#[test]
fn a_bound_that_a_row_just_misses_is_not_optimal() {
    for convex in [false, true] {
        let mut m = Model::new();
        let x = m.add_var(Continuous, 0.0, 1e6 / 3.0).unwrap();
        let y = m.add_var(Continuous, 0.0, 0.0).unwrap();
        let (mut row, mut cost) = (3.0 * x, 1.0 * x);
        if convex {
            row = row + y.pow(2.0);
            cost = cost + y.pow(2.0).exp();
        }
        m.add_constraint(1e6, row, INF).unwrap();
        m.set_objective(Minimize, cost).unwrap();
        m.set_option("max_nodes", 100.0).unwrap();
        let s = m.solve().unwrap();
        assert!(
            s.status != SolveStatus::Optimal && s.objective.is_none(),
            "{s:?}"
        );
    }
}

/// The largest cosh here is 1e271, and what it rounds off is far more than a turn.
#[test]
fn the_sine_of_a_large_number_is_between_minus_one_and_one() {
    for sense in [ObjectiveSense::Minimize, ObjectiveSense::Maximize] {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, 0.0, 5.0).unwrap();
        m.set_objective(sense, x.pow(4.0).cosh().sin()).unwrap();
        let s = m.solve().unwrap();
        let (v, b) = (s.objective.unwrap(), s.bound.unwrap());
        assert!(v.abs() <= 1.0 && b.abs() <= 1.0 + 1e-9, "{v}, bound {b}");
        assert!((v.abs() - 1.0).abs() < 1e-3, "{v}");
    }
}

/// A grid of 3.3 million points with every row kept has 1.058 as its best. The solver took
/// 1.4019 for a point where the third row is off by 2.6: the slope of the root is 1e9 there.
#[test]
fn a_root_near_zero_buys_no_slack() {
    let mut m = Model::new();
    let x = m.add_var(VarType::Continuous, -2.0, 0.0).unwrap();
    let y = m.add_var(VarType::Continuous, -2.0, 3.0).unwrap();
    m.set_objective(ObjectiveSense::Maximize, -3.0 * x - 2.5 * y)
        .unwrap();
    let row = -3.0 * x - 2.0 * y;
    m.add_constraint(f64::NEG_INFINITY, row, 1.8193727070786263)
        .unwrap();
    let root = ((4.45 * y - 1.5 * y).pow(2.0) - 6.0).sqrt();
    let row = x + y - 0.39 * (x * y) + 6.0 * root.sin();
    m.add_constraint(f64::NEG_INFINITY, row, -2.58).unwrap();
    let row = -1.0 * x.pow(2.0) + 4.21 * (x * y);
    m.add_constraint(f64::NEG_INFINITY, row, 11.21).unwrap();
    let s = m.solve().unwrap();
    let (v, bound) = (s.objective.unwrap(), s.bound.unwrap());
    assert!((1.058..1.07).contains(&v), "{v}");
    assert!((v - 1e-9..v + 1e-3).contains(&bound), "{v}, bound {bound}");
}

/// `(1 - 3 x) y` is never positive in the box, and is so at `y = -2e-12`.
#[test]
fn a_logarithm_with_a_value_outside_the_box_only_has_no_point() {
    let mut m = Model::new();
    let x = m.add_var(VarType::Continuous, 1.0, 4.0).unwrap();
    let y = m.add_var(VarType::Continuous, 0.0, 2.0).unwrap();
    let value = ((1.0 - 3.0 * x) * (4.0 * y)).log();
    m.set_objective(ObjectiveSense::Minimize, y - x + x * y - value)
        .unwrap();
    let row = (0.25 * (4.89 * x)).exp() - 1.82 * x + 4.7 * y;
    m.add_constraint(34.29903965983885, row, f64::INFINITY)
        .unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Infeasible, "{s:?}");
}

/// `-x y` over `[-1, 0] x [0, 1]` is 0 at best, at every point of two edges. The multipliers
/// belong to the one that was found: there the slopes of the objective are `-y` and `-x`.
#[test]
fn multipliers_are_those_of_the_point_among_many() {
    for scale in [1.0, 25.0] {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -1.0, 0.0).unwrap();
        let y = m.add_var(Continuous, 0.0, 1.0).unwrap();
        m.set_objective(Minimize, -scale * (x * y)).unwrap();
        for start in [(-1.0, 0.0), (-0.25, 0.0), (0.0, 0.75), (0.0, 1.0)] {
            m.set_start(&[(x, start.0), (y, start.1)]).unwrap();
            let s = m.solve().unwrap();
            let (at_x, at_y) = (s.value(x).unwrap(), s.value(y).unwrap());
            let found = m.multipliers(&s).unwrap();
            let own = (
                found.reduced_cost(x).unwrap(),
                found.reduced_cost(y).unwrap(),
            );
            let want = (-scale * at_y, -scale * at_x);
            let off = (own.0 - want.0).abs().max((own.1 - want.1).abs());
            assert!(
                off <= 3e-3 * scale,
                "{own:?} for {want:?} at ({at_x}, {at_y})"
            );
        }
    }
}

/// `|x|` is a column of its own to the local solver, free at `x = 0` as nothing there depends
/// on it, and the reduced cost of `x` was whatever that column was: 92.7 for 0.
#[test]
fn multipliers_do_not_come_from_a_kink_nobody_feels() {
    type Shape = fn(Expr) -> Expr;
    // At a kink any slope between those of the two sides will do.
    let shapes: [(Shape, f64, f64); 3] = [
        (|x| x.clone().abs() * x, 0.0, 0.0),
        (|x| x.clone().abs() * x.clone() + 3.0 * x, 3.0, 3.0),
        (|x| x.clone().abs() + x.clone().abs() * x.pow(2.0), 0.0, 1.0),
    ];
    for (shape, least, most) in shapes {
        for (sense, sign) in [(Minimize, 1.0), (Maximize, -1.0)] {
            let mut m = Model::new();
            let x = m.add_var(Continuous, 0.0, 1.0).unwrap();
            m.set_objective(sense, sign * shape(x.into())).unwrap();
            let s = m.solve().unwrap();
            assert!(s.value(x).unwrap().abs() < 1e-3);
            let found = sign * m.multipliers(&s).unwrap().reduced_cost(x).unwrap();
            assert!(
                (least - 2e-2..=most + 2e-2).contains(&found),
                "{found} for {least} to {most}"
            );
        }
    }
}

/// A million points, one solve each: without a common limit this takes hours.
#[test]
fn the_time_limit_holds_for_a_whole_pool() {
    let mut m = Model::new();
    let x = m.add_vars(Integer, 0.0, 9.0, &[6]).unwrap();
    m.set_objective(Minimize, x.iter().map(|&x| 1.0 * x).sum::<Expr>())
        .unwrap();
    m.set_option("time_limit", 0.5).unwrap();
    let begun = std::time::Instant::now();
    let pool = m.solve_pool(1_000_000).unwrap();
    assert!(
        begun.elapsed().as_secs_f64() < 10.0,
        "{:?}",
        begun.elapsed()
    );
    let (last, rest) = pool.split_last().unwrap();
    assert_eq!(last.status, SolveStatus::TimeLimit);
    assert!(rest.iter().all(|s| s.status == SolveStatus::Optimal));
    // The limit is the caller's again, and no constraint is left behind.
    assert_eq!(m.solve().unwrap().objective, Some(0.0));
}

/// A cut is derived on columns shifted by their bounds. Two of these are 1e9 and one is
/// infinite: the shifts' rounding stayed in the cut, a restart rounded it to integers, and
/// the solve proved 452.
#[test]
fn large_bounds_keep_the_optimum() {
    let mut m = Model::new();
    let boxes = [
        (0.0, INF),
        (-INF, 1e6),
        (0.0, INF),
        (1.0, 1e9),
        (1.0, 50.0),
        (0.0, 1e9),
        (1.0, 1000.0),
    ];
    let x: Vec<Var> = boxes
        .iter()
        .map(|&(l, u)| m.add_var(Integer, l, u).unwrap())
        .collect();
    let row = |c: [f64; 7]| x.iter().zip(c).map(|(&x, c)| c * x).sum::<Expr>();
    m.add_constraint(
        -273.0,
        row([-5.0, 11.0, 13.0, 0.0, 0.0, 101.0, -5.0]),
        -273.0,
    )
    .unwrap();
    m.add_constraint(
        -264.0,
        row([10.0, 0.0, 17.0, -9.0, 13.0, 0.0, 13.0]),
        -262.0,
    )
    .unwrap();
    m.add_constraint(-191.5, 1.0 * x[5], 24.5).unwrap();
    m.set_objective(Minimize, row([3.0, -8.0, -1.0, 6.0, 6.0, 9.0, 7.0]))
        .unwrap();
    let s = optimal(&m, 430.0);
    for (&x, v) in x.iter().zip([1.0, -23.0, 0.0, 36.0, 1.0, 0.0, 3.0]) {
        near(&s, x, v);
    }
}

/// Convex models over variables without bounds had their optimum at once and no bound of it,
/// however long they ran: a slope with a rounding error is no tangent on such a variable.
#[test]
fn convex_models_without_bounds_are_certified() {
    let free = |m: &mut Model| m.add_var(Continuous, -INF, INF).unwrap();
    let solved = |mut m: Model, objective: Expr, want: f64| {
        m.set_objective(Minimize, objective).unwrap();
        m.set_option("max_nodes", 2000).unwrap();
        let s = optimal(&m, want);
        let bound = s.bound.expect("a bound");
        assert!((bound - want).abs() < 1e-3, "{bound} for {want}");
    };

    let mut m = Model::new();
    let (x, y) = (free(&mut m), free(&mut m));
    solved(m, (x + y).pow(2.0) + y.pow(2.0) - x - y, -0.25);

    let mut m = Model::new();
    let (x, y) = (free(&mut m), free(&mut m));
    let bent = (x + y).exp() + (x - y).pow(2.0) - x;
    // `u = x + y`, `v = x - y`: `exp(u) - u / 2` and `v^2 - v / 2`.
    let want = 0.5 - 0.5 * 0.5f64.ln() - 1.0 / 16.0;
    solved(m, bent, want);

    // Every `x = 3 y + 4` is optimal: no box holds those.
    let mut m = Model::new();
    let (x, y) = (free(&mut m), free(&mut m));
    solved(m, (x - 3.0 * y - 4.0).pow(4.0), 0.0);

    // With a row that holds, and a variable that only the row bounds.
    let mut m = Model::new();
    let (x, y, t) = (free(&mut m), free(&mut m), free(&mut m));
    let square = (x - 2.0 * y).pow(2.0) + (x + y - 3.0).pow(2.0);
    m.add_constraint(-INF, square - t, 0.0).unwrap();
    m.add_constraint(-INF, x + y, 1.0).unwrap();
    solved(m, 1.0 * t, 4.0);

    // With an integer.
    let mut m = Model::new();
    let (x, y) = (free(&mut m), free(&mut m));
    let k = m.add_var(Integer, -3.0, 3.0).unwrap();
    let square = (x + y - k).pow(2.0) + (x - y).pow(2.0) + (2.0 * k - 2.6).pow(2.0) + x;
    // `x + y = k - 1/4` and `x - y = -1/4` leave `k / 2 - 1/8`, and `k` is 1.
    solved(m, square, 0.735);
}

/// The same with functions whose slopes are always rounded, some of them 0 or infinite a
/// thousand away, and with rows of them.
#[test]
fn rounded_slopes_over_open_variables_have_a_bound() {
    type Bent = fn(Expr, Expr) -> Expr;
    let ln2 = 2f64.ln();
    let cases: [(&str, Bent, f64); 7] = [
        (
            "log",
            |u, v| 0.5 * u.clone() - (u + 3.0).log() + v.pow(2.0),
            -0.5 - ln2,
        ),
        (
            "sqrt",
            |u, v| 0.25 * u.clone() - (u + 3.0).sqrt() + v.pow(2.0),
            -1.75,
        ),
        (
            "power",
            |u, v| (u.clone() + 3.0).pow(1.5) - 3.0 * u + v.pow(2.0),
            5.0,
        ),
        (
            "entropy",
            |u, v| u.clone() * u.log() + v.pow(2.0),
            -(-1f64).exp(),
        ),
        (
            "with a factor",
            |u, v| 1.2 * u.clone() * u.log() + v.pow(2.0),
            -1.2 * (-1f64).exp(),
        ),
        (
            "divided",
            |u, v| u.clone() / 3.0 * u.log() + v.pow(2.0),
            -(-1f64).exp() / 3.0,
        ),
        (
            "exponentials",
            |u, v| (u.clone().exp() + v.clone().exp()).log() + u.pow(2.0) + v.pow(2.0),
            // `u = v = -1/4`
            ln2 - 0.125,
        ),
    ];
    for (name, bent, want) in cases {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -INF, INF).unwrap();
        let y = m.add_var(Continuous, -INF, INF).unwrap();
        m.set_objective(Minimize, bent(2.0 * x - 0.6, 0.3 * x - y))
            .unwrap();
        m.set_option("max_nodes", 200).unwrap();
        eprintln!("{name}");
        optimal(&m, want);
    }

    // `u = v = 1 + ln 2`, and the row is read as `exp(-u) + exp(-v) <= 1 / e`.
    let mut m = Model::new();
    let x = m.add_var(Continuous, -INF, INF).unwrap();
    let y = m.add_var(Continuous, -INF, INF).unwrap();
    let (u, v) = (0.3 * x + 0.1 * y, x - y);
    let row = ((-1.0 * u.clone()).exp() + (-1.0 * v.clone()).exp()).log();
    m.add_constraint(-INF, row, -1.0).unwrap();
    m.set_objective(Minimize, u.pow(2.0) + v.pow(2.0)).unwrap();
    m.set_option("max_nodes", 200).unwrap();
    optimal(&m, 2.0 * (1.0 + ln2).powi(2));
}

/// Rows without a point, over variables without bounds. Propagation moved one end of the box
/// past 1e20 and the model was refused: "column 0 lies wholly past the LP infinity".
#[test]
fn rows_without_a_point_over_open_variables_are_infeasible() {
    let rows: [fn(Expr) -> Expr; 4] = [
        |x| ((0.5 * x.clone() + 1.0).pow(2.0) + 0.3 * x + 1.0).sqrt() - 0.2,
        |x| x.clone().pow(2.0) + 2.0 * x + 3.0,
        |x| 2.0 * ((0.5 * x.clone()).pow(2.0) + x + 1.0).exp() - 0.2,
        |x| ((-1.0 * x.clone()).exp() + 1.0).pow(3.0) + x + 1.0,
    ];
    for (k, row) in rows.into_iter().enumerate() {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -INF, INF).unwrap();
        m.add_constraint(-INF, row(1.0 * x), 0.0).unwrap();
        m.set_objective(Minimize, (x - 2.0).pow(2.0)).unwrap();
        m.set_option("max_nodes", 200).unwrap();
        let s = m.solve().unwrap_or_else(|e| panic!("row {k}: {e:?}"));
        // The last one is out of reach of the tangents: a cube of an exponential.
        let proven = s.status == SolveStatus::Infeasible;
        assert!(proven || k == 3 && s.objective.is_none(), "row {k}: {s:?}");
    }
}

/// `1 / x` for `x` up to 1e-21 lies past the infinity of the LP. The model was refused.
#[test]
fn a_reciprocal_past_the_lp_infinity_is_no_refusal() {
    for (k, end) in [1e-21, 1e-160, 5e-324].into_iter().enumerate() {
        let mut m = Model::new();
        let x = m.add_var(Continuous, 0.0, end).unwrap();
        let y = m.add_var(Continuous, -1.0, 1.0).unwrap();
        m.add_constraint(-INF, 1.0 / x + y * y * y, 7.0).unwrap();
        m.set_objective(Minimize, 1.0 * y).unwrap();
        m.set_option("max_nodes", 50).unwrap();
        let s = m.solve().unwrap_or_else(|e| panic!("{k}: {e:?}"));
        assert!(s.objective.is_none(), "{k}: {s:?}");
    }
}

/// `x >= 3 + 2 exp(x)` for no `x`, and each round of tightening puts `x` further up, in the end
/// past the LP infinity. That was refused, as a box that is given like that is.
#[test]
fn a_variable_past_the_lp_infinity_by_its_rows_is_no_refusal() {
    let mut m = Model::new();
    let [x, y] = [(); 2].map(|()| m.add_var(Continuous, -1.0, INF).unwrap());
    m.add_constraint(3.0, x - 2.0 * x.exp(), INF).unwrap();
    m.set_objective(Maximize, x - y + 0.5 * (1.0 + x.exp()).log())
        .unwrap();
    m.set_option("max_nodes", 100).unwrap();
    let s = m.solve().unwrap();
    assert!(s.objective.is_none() && s.bound.is_none(), "{s:?}");
    let undecided = [SolveStatus::Infeasible, SolveStatus::NodeLimit];
    assert!(undecided.contains(&s.status), "{s:?}");
}

/// A lifted column past the infinity of the LP is held just short of it, at 9.99e19, and the
/// envelopes that read it have entries of that size. On a fixed box the bound of the root, and
/// of a few nodes, stays at or below the value of every feasible point.
#[test]
fn a_column_held_short_of_the_lp_infinity_leaves_the_bound_below_every_point() {
    let mut compared = 0;
    let ends = [1e-19, 1e-20, 9e-21, 1e-30, 1e-160];
    for (case, end) in (0..6).flat_map(|c| ends.map(|e| (c, e))) {
        // The square of `1 / x` is no number there. Cases 1 and 3 fall without end where `x` can
        // be 0, and have a bound at no size of the box that is worth its time.
        let at = end == 9e-21;
        if case == 5 && end < 1e-150 || matches!(case, 1 | 3) && !at {
            continue;
        }
        for (box_lo, nodes) in [(0.0, 1), (0.1, 1), (0.0, 20), (0.1, 20)] {
            if nodes > 1 && !at {
                continue;
            }
            let lo = box_lo * end;
            // `k / x` is of size 1 near the upper end, whatever the size of `x`.
            let k = end * 0.5;
            let row = |x: f64, y: f64| match case {
                0 => k * (1.0 / x) + y.powi(3),
                1 => k * (y / x) + y,
                2 => k * ((y - 0.3).powi(2) / x) - y,
                3 => y.powi(3) - k * (1.0 / x),
                4 => (y - 0.3).powi(2) + k * ((1.0 + y) / x),
                _ => k * k * (1.0 / x).powi(2) + y,
            };
            let mut m = Model::new();
            let x = m.add_var(Continuous, lo, end).unwrap();
            let y = m.add_var(Continuous, -1.0, 1.0).unwrap();
            let body = match case {
                0 => k * (1.0 / x) + y.pow(3.0),
                1 => k * (y / x) + y,
                2 => k * ((y - 0.3).pow(2.0) / x) - y,
                3 => y.pow(3.0) - k * (1.0 / x),
                4 => (y - 0.3).pow(2.0) + k * ((1.0 + y) / x),
                _ => k * k * (1.0 / x).pow(2.0) + y,
            };
            m.set_objective(Minimize, body.clone()).unwrap();
            m.add_constraint(-INF, body, 40.0).unwrap();
            m.set_option("max_nodes", nodes).unwrap();
            let s = m
                .solve()
                .unwrap_or_else(|e| panic!("{case} {end:e}: {e:?}"));
            assert_ne!(s.status, SolveStatus::Infeasible, "{case} {end:e}: {s:?}");
            let grid = |l: f64, u: f64, i: i32| l + (u - l) * f64::from(i) / 40.0;
            let least = (0..=40)
                .flat_map(|i| (0..=40).map(move |j| (i, j)))
                .map(|(i, j)| (grid(lo, end, i), grid(-1.0, 1.0, j)))
                .filter(|&(x, _)| x > 0.0)
                .map(|(x, y)| row(x, y))
                .filter(|v| *v <= 40.0)
                .fold(f64::INFINITY, f64::min);
            assert!(least.is_finite());
            if let Some(bound) = s.bound {
                assert!(
                    bound <= least + 1e-6,
                    "{case} {end:e} {nodes}: {bound} above {least}, {s:?}"
                );
                compared += 1;
            }
        }
    }
    assert!(compared >= 30, "{compared}");
}

/// `x` falls without end. A row with a coefficient below 1 on it gave the relaxation a bound
/// near -1e20, and the models were "optimal" there.
#[test]
fn a_model_without_a_least_value_has_no_bound() {
    for case in 0..12 {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -INF, 4.0).unwrap();
        let y = m
            .add_var(Continuous, if case % 4 < 2 { -3.0 } else { -INF }, 4.0)
            .unwrap();
        let bent = |k: i32| match k {
            0 => y.exp(),
            _ => (y - 1.0).pow(2.0),
        };
        // From 4 on with an integer, from 8 on one that is unbounded too.
        let least = if case < 8 { 0.0 } else { -INF };
        let k = if case < 4 { Continuous } else { Integer };
        let k = m.add_var(k, least, 3.0).unwrap();
        m.add_constraint(-INF, bent(0) + 0.25 * x - 1.5 * k, 4.0)
            .unwrap();
        m.set_objective(Minimize, 0.5 * x + 0.75 * k + bent(case % 2))
            .unwrap();
        m.set_option("max_nodes", 500).unwrap();
        let s = m.solve().unwrap();
        assert_ne!(s.status, SolveStatus::Optimal, "{case}: {s:?}");
        assert_ne!(s.status, SolveStatus::Infeasible, "{case}: {s:?}");
        assert!(s.bound.is_none(), "{case}: {s:?}");
    }
}

/// The rates of `m` at its solution `s` as the objective of nearby models has them: every
/// multiplier lies between the slopes to both sides, `slopes` per constraint.
fn rates_within(m: &Model, s: &Outcome, rows: &[Constr], slopes: &[(f64, f64)]) {
    let found = m.multipliers(s).unwrap();
    for (k, (&c, &(least, most))) in rows.iter().zip(slopes).enumerate() {
        let y = found.dual(c).unwrap();
        let tol = 1e-3 * (1.0 + y.abs());
        assert!(
            least - tol <= y && y <= most + tol,
            "constraint {k}: {y} is not in {least} to {most}"
        );
    }
}

/// `-4 y = 2` fixes `y`, the last constraint then holds with equality for `x = 0` alone, with
/// no slope in `x`: its multiplier and that of the first have no limit. They were `3e8` and
/// `-1.7e8`, and those that are unique 23 % too large.
#[test]
fn multipliers_without_a_limit_leave_the_others_right() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -INF, 0.0).unwrap();
    let y = m.add_var(Continuous, -1.0, 0.0).unwrap();
    let sq = |e: Expr| e.pow(2.0);
    let rows = [
        m.add_constraint(2.0, -4.0 * y, 2.0),
        m.add_constraint(-INF, sq(1.0 * y) + 3.0 * x + 4.0 * y, -1.75),
        m.add_constraint(-INF, sq(2.0 * y) + 0.5 * x, 1.25),
        m.add_constraint(-INF, sq(1.0 * x) + 1.0 * x, 1.25),
        m.add_constraint(-INF, sq(-0.25 * x) - 7.0 * y, 3.5),
    ]
    .map(Result::unwrap);
    let objective = -4.0 * x + y + sq(-0.25 * y - 2.0) + 2.0 * sq(-0.5 * y + 1.0);
    m.set_objective(Minimize, objective).unwrap();
    let s = optimal(&m, 6.140625);
    // By hand: at `y` the objective is `6.140625 - 4 x`, and `x <= 0` as `y^2 + 4 y = -1.75`.
    let free = (-4.0 / 3.0, 0.0);
    rates_within(
        &m,
        &s,
        &rows,
        &[(-0.86, INF), free, (0.0, 0.0), (0.0, 0.0), (-INF, 0.0)],
    );
    let r = m.multipliers(&s).unwrap();
    let (rx, y1) = (r.reduced_cost(x).unwrap(), r.dual(rows[1]).unwrap());
    // What balances: `-4 = 3 y1 + rx`.
    assert!(
        (3.0 * y1 + rx + 4.0).abs() < 1e-3 && rx <= 1e-6,
        "{y1} {rx}"
    );
}

/// The first point of a model without a least value may lie past 1e20, the infinity of the LP.
/// The box of the points as good as that one was `[-1e20, -8.6e23]` there, and the LP empty.
#[test]
fn a_point_past_the_lp_infinity_is_no_box() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -INF, INF).unwrap();
    let y = m.add_var(Continuous, -INF, -1.0).unwrap();
    m.add_constraint(-INF, x + y + x.exp(), -1.0).unwrap();
    m.set_objective(Minimize, 1.0 * x).unwrap();
    m.set_option("max_nodes", 200).unwrap();
    let s = m.solve().unwrap();
    eprintln!("{s:?}");
    let claims = [SolveStatus::Optimal, SolveStatus::Infeasible];
    assert!(!claims.contains(&s.status) && s.bound.is_none(), "{s:?}");

    // `x <= -1e22`, by the rows.
    let mut m = Model::new();
    let x = m.add_var(Continuous, -INF, INF).unwrap();
    let y = m.add_var(Continuous, -1.0, 1.0).unwrap();
    m.add_constraint(-INF, 1e-12 * x + y, -1e10).unwrap();
    m.set_objective(Minimize, (y - 0.3).pow(2.0)).unwrap();
    // With `y` in a fixed box the first relaxation is below the optimum too.
    m.set_option("max_nodes", 1).unwrap();
    let s = m.solve().unwrap();
    assert!(s.bound.is_none_or(|b| b <= 1e-9), "{s:?}");
    m.set_option("max_nodes", 200).unwrap();
    // It was refused. An end of the box past 1e20 is left out of the LP, where `x` is free.
    let s = optimal(&m, 0.0);
    assert!(s.objective.unwrap() < 1e-6, "{s:?}");
    near(&s, y, 0.3);
}

/// 20 sources feed 3 demands, and the demands take `over` more than there is. Every source
/// runs in one of two modes, and the modes share two resources, so that the relaxation is
/// fractional in many of them. With the variables of the flows, source by source, and those of
/// the modes.
fn short_of_supply(over: f64, sense: ObjectiveSense) -> (Model, Vec<Var>) {
    let mut state = 0x2f6e_2b1bu64;
    let mut from = |low: u64, high: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (low + state % (high - low + 1)) as f64
    };
    let mut m = Model::new();
    let (sources, demands) = (20, 3);
    let (mut flows, mut modes, mut cost) = (Vec::new(), Vec::new(), Vec::new());
    let (mut taken, mut supply) = (vec![Vec::new(); demands], 0.0);
    for _ in 0..sources {
        let most = from(20, 80);
        supply += most;
        let modes_of: Vec<_> = (0..2)
            .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
            .collect();
        let flows_of: Vec<_> = (0..demands)
            .map(|_| m.add_var(Continuous, 0.0, INF).unwrap())
            .collect();
        for (t, &x) in flows_of.iter().enumerate() {
            taken[t].push(1.0 * x);
            cost.push(from(1, 9) * x);
        }
        cost.extend(modes_of.iter().map(|&z| from(10, 40) * z));
        let on = modes_of.iter().map(|&z| 1.0 * z).sum::<Expr>();
        let out = flows_of.iter().map(|&x| 1.0 * x).sum::<Expr>();
        m.add_constraint(-INF, out - most * on.clone(), 0.0)
            .unwrap();
        m.add_constraint(1.0, on, 1.0).unwrap();
        flows.extend(flows_of);
        modes.extend(modes_of);
    }
    for (t, terms) in taken.into_iter().enumerate() {
        let part = (supply / 3.0).floor();
        let part = if t == 0 {
            supply - 2.0 * part + over
        } else {
            part
        };
        m.add_constraint(part, terms.into_iter().sum::<Expr>(), part)
            .unwrap();
    }
    for _ in 0..2 {
        let uses: Vec<f64> = modes.iter().map(|_| from(1, 30)).collect();
        let most = (0.45 * uses.iter().sum::<f64>()).floor();
        let used = modes.iter().zip(&uses).map(|(&z, &r)| r * z).sum::<Expr>();
        m.add_constraint(-INF, used, most).unwrap();
    }
    let cost = cost.into_iter().sum::<Expr>();
    let cost = if sense == Maximize { -1.0 * cost } else { cost };
    m.set_objective(sense, cost).unwrap();
    flows.extend(modes);
    (m, flows)
}

/// #3021: rows without a point that have one within their tolerances, or nearly so. The
/// heuristics find nothing and no node was closed before its integers were all set, so that
/// the search went through the whole tree: 10,000 nodes and more.
#[test]
fn a_model_at_the_edge_of_feasibility_ends_at_the_root() {
    use SolveStatus::{Infeasible, Optimal};
    let whole = short_of_supply(0.0, Minimize).0.solve().unwrap();
    assert_eq!(whole.status, Optimal);
    let mut ended = 0;
    // The tolerances take up to about 3e-4. What they may miss is no reason for a claim.
    for (over, status) in [
        (1e-5, Optimal),
        (1e-4, Optimal),
        (6e-4, Infeasible),
        (1.3e-3, Infeasible),
        (5e-3, Infeasible),
        (1.0, Infeasible),
    ] {
        let mut m = short_of_supply(over, Minimize).0;
        m.set_option("max_nodes", 200).unwrap();
        let s = m.solve().unwrap();
        assert_eq!(s.status, status, "{over}: {s:?}");
        assert!(s.nodes <= 50, "{over}: {s:?}");
        if status == Optimal {
            let (v, w) = (s.objective.unwrap(), whole.objective.unwrap());
            assert!((v - w).abs() <= 1e-3 * w, "{over}: {v} {w}");
            assert!(s.bound.unwrap() <= v, "{over}: {s:?}");
        }
        ended += 1;
    }
    assert_eq!(ended, 6);
}

/// #3021: the check takes the start, by the size of its row, and the engine does not. The
/// search went on as without a start, and the start came back at its end, "optimal" with a
/// value below what the search had proved.
#[test]
fn a_start_that_only_the_check_takes_counts_in_the_search() {
    let mut read = 0;
    for sense in [Minimize, Maximize] {
        let (m, vars) = short_of_supply(0.0, sense);
        let whole = m.solve().unwrap();
        let start: Vec<_> = (vars.iter())
            .map(|&v| (v, whole.value(v).unwrap()))
            .collect();
        for over in [2e-6, 2e-5, 6e-5] {
            let (mut m, vars) = short_of_supply(over, sense);
            let start: Vec<_> = vars.iter().zip(&start).map(|(&v, s)| (v, s.1)).collect();
            m.set_start(&start).unwrap();
            m.set_option("max_nodes", 200).unwrap();
            let lines = Arc::new(Mutex::new(Vec::new()));
            let kept = lines.clone();
            m.set_log(Some(Log::new(move |line: &str| {
                kept.lock().unwrap().push(line.to_string());
            })));
            let s = m.solve().unwrap();
            let lines = lines.lock().unwrap().join("\n");
            assert_eq!(s.status, SolveStatus::Optimal, "{over}: {s:?}");
            assert!(s.nodes <= 50, "{over}: {s:?}\n{lines}");
            let (v, b) = (s.objective.unwrap(), s.bound.unwrap());
            let (v, b, w) = match sense {
                Minimize => (v, b, whole.objective.unwrap()),
                Maximize => (-v, -b, -whole.objective.unwrap()),
            };
            assert!(v <= w + 1e-9 * w && v >= w - 1e-3 * w, "{over}: {v} {w}");
            assert!(b <= v && s.gap().unwrap() <= 1.01e-4, "{over}: {s:?}");
            read += 1;
        }
    }
    assert_eq!(read, 6);
}

/// `x` over 12 binaries with one equality row, and the best cost of a point that meets the row
/// exactly, by enumeration. Every number is a small multiple of 2^-20, so the sums are exact.
fn one_row_of_binaries(row: [f64; 12], cost: [f64; 12], point: [f64; 12]) -> (Model, f64) {
    let dot = |c: &[f64; 12], x: &[f64; 12]| c.iter().zip(x).map(|(c, x)| c * x).sum::<f64>();
    let b = dot(&row, &point);
    let best = (0..1u32 << 12)
        .map(|k| std::array::from_fn(|j| f64::from(k >> j & 1)))
        .filter(|x| dot(&row, x) == b)
        .map(|x| dot(&cost, &x))
        .fold(f64::NEG_INFINITY, f64::max);
    let mut m = Model::new();
    let x: Vec<_> = (0..12)
        .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
        .collect();
    let sum = |c: [f64; 12]| c.iter().zip(&x).map(|(c, x)| *c * *x).sum::<Expr>();
    m.add_constraint(b, sum(row), b).unwrap();
    m.set_objective(Maximize, sum(cost)).unwrap();
    (m, best)
}

/// #3023: a row of integers only, with a point that meets it exactly. The engine holds a point
/// that misses it by 2^-20, which the check does not take. What is left of the box without the
/// points that are no better says nothing about the row, and the model was called infeasible.
/// The model of the review first, then others like it.
#[test]
fn a_row_of_integers_with_a_point_is_not_infeasible() {
    let e = 2f64.powi(-20);
    let row = [
        [-4.0, 0.0, 7.0, 1.0, -1.0, 8.0],
        [-6.0, 5.0 + e, 9.0, 2.0 + 2.0 * e, -4.0, -3.0],
    ];
    let cost = [
        [-15.0, -10.0, 2.0, -1.0, -7.0, -17.0],
        [-4.0, -7.0, -9.0, 1.0, 0.0, -1.0],
    ];
    let point = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0];
    let mut state = 0x2f6e_2b1bu64;
    let mut below = |k: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) % k
    };
    let mut ran = 0;
    for k in 0..200 {
        let flat = |a: [[f64; 6]; 2]| -> [f64; 12] { a.concat().try_into().unwrap() };
        let (mut row, mut cost) = (flat(row), flat(cost));
        if k > 0 {
            for _ in 0..below(4) {
                let off = e * below(4) as f64;
                row[below(12) as usize] = below(19) as f64 - 9.0 + off;
            }
            for _ in 0..below(5) {
                cost[below(12) as usize] = below(35) as f64 - 17.0;
            }
        }
        let (m, best) = one_row_of_binaries(row, cost, point);
        let s = m.solve().unwrap();
        assert_eq!(s.status, SolveStatus::Optimal, "{k}: {s:?}");
        let v = s.objective.unwrap();
        assert!(
            (v - best).abs() <= 1.1e-4 * best.abs().max(1.0),
            "{k}: {v} {best}"
        );
        ran += usize::from(k > 0 || best == -5.0);
    }
    assert_eq!(ran, 200);
}
