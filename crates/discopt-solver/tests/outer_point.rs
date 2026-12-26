//! The search for points by outer approximation on models that are not convex: what it finds
//! is a point, never better than the optimum, and it claims nothing else.

use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::{Binary, Continuous, Integer};
use discopt_solver::{Model, ModelError, OaPointOptions, OaStart, SolveStatus};

const INF: f64 = f64::INFINITY;

fn variants() -> Vec<OaPointOptions> {
    let base = OaPointOptions::default;
    vec![
        base(),
        OaPointOptions {
            start: OaStart::Rounded,
            reduction: 0.5,
            ..base()
        },
        OaPointOptions {
            start: OaStart::Largest,
            slacks: false,
            relax_equalities: false,
            ..base()
        },
    ]
}

/// An equation, a product and a row with a hole, over integers; some without a point.
fn curved(seed: u64) -> Model {
    let r = |k: u64, m: u64| ((seed * 7919 + k * 104729) % 1009 % m) as f64;
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 5.0).unwrap();
    let z = m.add_var(Continuous, 0.0, 20.0).unwrap();
    let n = m.add_var(Integer, 0.0, 5.0).unwrap();
    let y = m.add_var(Binary, 0.0, 1.0).unwrap();
    m.add_constraint(0.0, x * n - z, 0.0).unwrap();
    let hole = (x - 2.0).pow(2.0) + (n - 2.0).pow(2.0);
    m.add_constraint(1.0 + r(1, 3), hole + 2.0 * y, INF)
        .unwrap();
    m.add_constraint(-INF, z + 3.0 * x, 8.0 + r(2, 6)).unwrap();
    if seed % 4 == 0 {
        // The product is at most 16 there.
        m.add_constraint(17.0 + r(3, 3), x * n, INF).unwrap();
    }
    let cost = (1.0 + r(4, 5)) * z + r(5, 6) * x - (r(6, 9) + 1.0) * y + (0.3 * x).sin();
    match seed % 2 {
        0 => m.set_objective(Maximize, cost).unwrap(),
        _ => m
            .set_objective(Minimize, (4.0 - r(7, 3)) * x - cost)
            .unwrap(),
    }
    m
}

#[test]
fn it_finds_points_and_claims_nothing() {
    let (mut found, mut good, mut empty) = (0, 0, 0);
    for seed in 1..=12 {
        let m = curved(seed);
        let whole = m.solve().unwrap();
        let sign = if seed % 2 == 0 { -1.0 } else { 1.0 };
        for how in variants() {
            let s = m.solve_outer_point(&how).unwrap();
            assert_eq!(s.bound, None, "{s:?}");
            let Some(v) = s.objective else {
                assert_eq!(s.status, SolveStatus::Unresolved);
                empty += usize::from(whole.status == SolveStatus::Infeasible);
                continue;
            };
            assert_eq!(s.status, SolveStatus::Feasible);
            let best = whole.objective.expect("a point of an infeasible model");
            let room = 1e-3 * best.abs().max(1.0);
            assert!(sign * v >= sign * best - room, "{seed} {how:?} {v} {best}");
            found += 1;
            good += usize::from((v - best).abs() <= room);
        }
    }
    println!("{found} {good} {empty}");
    assert!(
        found >= 20 && good >= found / 2 && empty > 0,
        "{found} {good} {empty}"
    );
}

#[test]
fn wide_integers_and_options() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.5, 9.0).unwrap();
    let n = m.add_var(Integer, -INF, INF).unwrap();
    m.add_constraint(6.0, x * n, 6.0).unwrap();
    m.set_objective(Minimize, x + 1.0 * n).unwrap();
    let s = m.solve_outer_point(&OaPointOptions::default()).unwrap();
    assert_eq!(s.status, SolveStatus::Feasible, "{s:?}");
    assert!((s.value(x).unwrap() * s.value(n).unwrap() - 6.0).abs() < 1e-5);
    let bad = OaPointOptions {
        penalty: 0.0,
        ..OaPointOptions::default()
    };
    let found = m.solve_outer_point(&bad);
    assert!(matches!(found, Err(ModelError::BadOption { .. })));
}
