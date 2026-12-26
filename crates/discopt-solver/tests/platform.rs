//! What must hold wherever the crate builds, `wasm32-wasip1` included, where a module
//! has one thread, a 32-bit `usize` and a 1 MB stack.

use discopt_core::clock::Instant;
use discopt_core::nl_parser::parse_nl_file;
use discopt_solver::{
    solve, Expr, Model, ModelError, ObjectiveSense, RefusalKind, Solution, SolveMethod,
    SolveOptions, SolveStatus, VarType,
};
use std::time::Duration;

fn load(name: &str) -> discopt_core::expr::ModelRepr {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../python/tests/data/minlplib_nl"
    );
    parse_nl_file(&format!("{dir}/{name}.nl")).unwrap()
}

fn run(name: &str) -> Solution {
    solve(&load(name), &SolveOptions::default()).unwrap()
}

/// `minlplib.solu` optima, two methods. A second solve in the same process finds
/// nothing left behind by the first one or by the others. After a second on the clock a
/// solve looks for better points for a share of its time, so only two that end before are
/// alike to the last bit: a slower one is solved again, and has the right answer.
#[test]
fn known_optima_twice_in_one_process() {
    let models = [
        ("nvs13", SolveMethod::Spatial, -585.2),
        ("alan", SolveMethod::Convex, 2.925),
        ("ex1226", SolveMethod::Spatial, -17.0),
        ("flay02m", SolveMethod::Convex, 37.94733192),
    ];
    let solved = |(name, method, optimum): (&str, SolveMethod, f64)| {
        let begun = Instant::now();
        let s = run(name);
        let quick = begun.elapsed() < Duration::from_secs(1);
        assert_eq!((s.status, s.method), (SolveStatus::Optimal, method));
        for v in [s.objective, s.bound] {
            let off = (v.unwrap() - optimum).abs();
            assert!(off <= 1.1e-4 * optimum.abs(), "{name}: {s:?}");
        }
        (quick, s)
    };
    let first = models.map(solved);
    let mut compared = 0;
    for (model, first) in models.into_iter().zip(first) {
        let again = |mut one: (bool, Solution)| {
            for _ in 0..3 {
                if !one.0 {
                    one = solved(model);
                }
            }
            one
        };
        let (a, b) = (again(first), again(solved(model)));
        if a.0 && b.0 {
            let (a, b) = (a.1, b.1);
            assert_eq!(
                (a.nodes, a.objective, a.bound, a.x),
                (b.nodes, b.objective, b.bound, b.x),
                "{}",
                model.0
            );
            compared += 1;
        }
    }
    assert!(compared > 0, "no model was solved twice in under a second");
}

/// More threads than the platform has are not an error.
#[test]
fn a_thread_count_is_a_wish() {
    let mut m = Model::new();
    let vars: Vec<_> = (0..12)
        .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
        .collect();
    let sum = |w: fn(usize) -> f64| -> Expr {
        let terms = vars.iter().enumerate().map(|(k, &v)| w(k) * v);
        terms.sum()
    };
    m.add_constraint(0.0, sum(|k| (7 * k % 11 + 3) as f64), 31.0)
        .unwrap();
    m.set_objective(ObjectiveSense::Maximize, sum(|k| (5 * k % 13 + 4) as f64))
        .unwrap();
    let serial = m.solve().unwrap();
    m.set_option("threads", 4.0).unwrap();
    let wide = m.solve().unwrap();
    assert_eq!(serial.status, SolveStatus::Optimal);
    assert_eq!(wide.status, SolveStatus::Optimal);
    assert!((serial.objective.unwrap() - wide.objective.unwrap()).abs() < 1e-6);
}

/// A long sum is solved and a deep nest is refused; neither overflows the stack.
#[test]
fn long_sums_and_deep_nests() {
    let model = |n: usize, step: fn(Expr, Expr) -> Expr| {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
        let e = (0..n).fold(Expr::from(1.0), |e, _| step(e, x * x));
        m.set_objective(ObjectiveSense::Minimize, e).unwrap();
        m.solve()
    };
    let s = model(20_000, |e, y| e + y).unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!((s.objective.unwrap() - 1.0).abs() < 1e-5);
    // The builder refuses the shorter ones, after everything that recurses has run.
    type Step = fn(Expr, Expr) -> Expr;
    let nests: [(usize, Step); 4] = [
        (249, |e, y| (e + y).sqrt()),
        (249, |e, y| (e + y.clone()).max(y)),
        (249, |e, y| (e + y.clone()).powf(1.0 + y)),
        (20_000, |e, y| (e + y).sqrt()),
    ];
    for (n, step) in nests {
        match model(n, step) {
            Err(ModelError::Refused(r)) => assert_eq!(r.kind, RefusalKind::TooDeep),
            other => panic!("{other:?}"),
        }
    }
}
