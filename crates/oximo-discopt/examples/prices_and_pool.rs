//! More than one number from a solve: the prices of a linear model's constraints, and the five
//! best choices of an integer one.
//!
//! `cargo run --release -p oximo-discopt --example prices_and_pool`

use oximo_core::prelude::*;
use oximo_discopt::{Discopt, DiscoptOptions};
use oximo_solver::{Solver, SolverError};

/// Two products on three machines. An hour more on the second is worth 1.5, on the third 1.
fn prices() -> Result<(), SolverError> {
    let m = Model::untyped("machines");
    variable!(m, doors >= 0.0);
    variable!(m, windows >= 0.0);
    let first = constraint!(m, first, doors <= 4.0);
    let second = constraint!(m, second, 2.0 * windows <= 12.0);
    let third = constraint!(m, third, 3.0 * doors + 2.0 * windows <= 18.0);
    objective!(m, Max, 3.0 * doors + 5.0 * windows);

    let r = Discopt::new().solve(&m, &DiscoptOptions::default())?;
    println!("profit {}", r.objective().unwrap());
    for (row, name, worth) in [
        (first, "first", 0.0),
        (second, "second", 1.5),
        (third, "third", 1.0),
    ] {
        let price = r.dual_of(row).unwrap().unwrap();
        println!("  an hour more on the {name} machine: {price:.2}");
        assert!((price - worth).abs() < 1e-6, "{name}: {price}");
    }
    Ok(())
}

/// A knapsack, and what is nearly as good.
fn pool() -> Result<(), SolverError> {
    let (worth, weight) = ([10.0, 13.0, 7.0, 8.0], [5.0, 7.0, 4.0, 3.0]);
    let m = Model::untyped("knapsack");
    variable!(m, a, Bin);
    variable!(m, b, Bin);
    variable!(m, c, Bin);
    variable!(m, d, Bin);
    let sum = |w: [f64; 4]| w[0] * a + w[1] * b + w[2] * c + w[3] * d;
    constraint!(m, capacity, sum(weight) <= 14.0);
    objective!(m, Max, sum(worth));

    let r = Discopt::new().solve(&m, &DiscoptOptions::default().solutions(5))?;
    let mut last = f64::INFINITY;
    for k in 0..r.result_count() {
        let point = r.solution(k).unwrap();
        let taken = [(a, "a"), (b, "b"), (c, "c"), (d, "d")]
            .into_iter()
            .filter(|(v, _)| point.value_of(*v).unwrap().unwrap() > 0.5)
            .map(|(_, name)| name);
        let value = point.objective.unwrap();
        println!("{value}: {}", taken.collect::<Vec<_>>().join(" "));
        assert!(value <= last + 1e-9);
        last = value;
    }
    assert_eq!(r.result_count(), 5);
    assert_eq!(r.objective().map(f64::round), Some(28.0));
    Ok(())
}

fn main() -> Result<(), SolverError> {
    prices()?;
    pool()
}

#[test]
fn runs() {
    main().unwrap();
}
