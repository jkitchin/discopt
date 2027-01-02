//! Models whose best points are 1e14 and more away, or that have columns without bounds: what is
//! said of them has to be so for the numbers as they are stored (#3054, #3055).

use crate::nodes_tests::whole as repr;
use crate::poly::exact;
use crate::{solve, Expr, Model, ObjectiveSense, SolveOptions, SolveStatus, Var, VarType};
use std::time::Duration;
use ObjectiveSense::{Maximize, Minimize};
use VarType::{Continuous, Integer};

const OPEN: f64 = f64::INFINITY;
/// What is nearest to a third, which is 1.9e-17 short of it.
const THIRD: f64 = 1.0 / 3.0;

fn opts(seconds: u64) -> SolveOptions {
    SolveOptions {
        time_limit: Some(Duration::from_secs(seconds)),
        ..SolveOptions::default()
    }
}

/// `max -0.7 y - 2 z` with `y / 3 + z + bend(x) = 6` and `y + 3 z >= 10.5`. In thirds the two rows
/// keep `bend(x) <= 2.5` and are level along `(3, -1)`. As stored, the first is worth 1 more to
/// the second at `y = -5e16`, and that is where the best point is.
fn two_rows(bend: impl Fn(Var) -> Expr) -> Model {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -2.0, 2.0).unwrap();
    let y = m.add_var(Continuous, -OPEN, OPEN).unwrap();
    let z = m.add_var(Continuous, 0.0, OPEN).unwrap();
    m.add_constraint(6.0, THIRD * y + z + bend(x), 6.0).unwrap();
    m.add_constraint(10.5, y + 3.0 * z, OPEN).unwrap();
    m.set_objective(Maximize, -0.7 * y - 2.0 * z).unwrap();
    m
}

/// A proven value is one that the rows allow. The best of the first model is 6.305e15 in exact
/// arithmetic, and it was "proved" to be 6.568e15, at a point that misses a row by 4.6.
#[test]
fn a_point_that_misses_its_rows_proves_no_value() {
    let best = 6_305_039_478_318_679.0;
    let bends: [fn(Var) -> Expr; 2] = [|x| (3.0 * x).sin(), |x| 0.5 * x];
    for bend in bends {
        let s = solve(&repr(&two_rows(bend)), &opts(2)).unwrap();
        if let Some(bound) = s.bound {
            assert!(bound >= best * (1.0 - 1e-9), "a false bound {bound}");
        }
        if s.status == SolveStatus::Optimal {
            let value = s.objective.unwrap();
            assert!((value / best - 1.0).abs() < 1e-4, "{value} is not the best");
        }
    }
}

/// The MILP of #3054. Its cuts had coefficients 3e-15 off on the columns without an end, which
/// gave a bound of 3.0197. The point below keeps all rows exactly and is better.
#[test]
fn a_cut_on_columns_without_an_end_gives_no_false_bound() {
    let mut m = Model::new();
    let v0 = m.add_var(Integer, -OPEN, 4.0).unwrap();
    let v1 = m.add_var(Integer, -3.0, OPEN).unwrap();
    let v2 = m.add_var(Continuous, -3.0, 4.0).unwrap();
    let v3 = m.add_var(Integer, -3.0, 5.0).unwrap();
    let sum = |a: [f64; 4]| a[0] * v0 + a[1] * v1 + a[2] * v2 + a[3] * v3;
    let rows = [
        ([1.0, THIRD, 2.0, 0.3], 5.566666666666666),
        ([0.3, 0.1, 0.3, 0.0], 0.5999999999999999),
    ];
    for (a, rhs) in rows {
        m.add_constraint(rhs, sum(a), OPEN).unwrap();
    }
    let cost = [
        0.9333333333333333,
        0.3111111111111111,
        1.2666666666666666,
        0.09999999999999999,
    ];
    m.set_objective(Minimize, sum(cost)).unwrap();
    let far = [
        -3_002_399_000_980_393.0,
        9_007_197_002_941_173.0,
        3.7222222916666667,
        1.0,
    ];
    for (a, rhs) in rows {
        let own = (a.iter().zip(&far)).map(|(a, x)| exact(*a).unwrap() * exact(*x).unwrap());
        assert!(own.sum::<num_rational::BigRational>() >= exact(rhs).unwrap());
    }
    let s = solve(&repr(&m), &opts(5)).unwrap();
    assert!(s.bound.unwrap() <= 2.948_148_236, "{:?}", s.bound);
}
