//! Haverly's pooling problem: a local solver can stop at a profit of 0 or 100, and the best is
//! 400. The products of a quality and a flow make it nonconvex; the bound proves the 400.
//!
//! `cargo run --release -p oximo-discopt --example pooling`

use oximo_core::prelude::*;
use oximo_discopt::{Discopt, DiscoptOptions};
use oximo_solver::{Solver, SolverError, TerminationStatus, UniversalOptionsExt};
use std::time::Duration;

fn main() -> Result<(), SolverError> {
    let m = Model::untyped("haverly");
    // Two crudes with 3 % and 1 % sulfur go into the pool, a third with 2 % does not.
    variable!(m, 0.0 <= a <= 300.0);
    variable!(m, 0.0 <= b <= 300.0);
    // From the pool and from the third crude to the products x and y.
    variable!(m, 0.0 <= pool_x <= 100.0);
    variable!(m, 0.0 <= pool_y <= 200.0);
    variable!(m, 0.0 <= direct_x <= 100.0);
    variable!(m, 0.0 <= direct_y <= 200.0);
    variable!(m, 1.0 <= sulfur <= 3.0);

    constraint!(m, mass, a + b == pool_x + pool_y);
    constraint!(m, quality, 3.0 * a + b == sulfur * (pool_x + pool_y));
    constraint!(m, demand_x, pool_x + direct_x <= 100.0);
    constraint!(m, demand_y, pool_y + direct_y <= 200.0);
    let limit_x = 2.5 * (pool_x + direct_x);
    constraint!(m, sulfur_x, sulfur * pool_x + 2.0 * direct_x <= limit_x);
    let limit_y = 1.5 * (pool_y + direct_y);
    constraint!(m, sulfur_y, sulfur * pool_y + 2.0 * direct_y <= limit_y);

    let income = 9.0 * (pool_x + direct_x) + 15.0 * (pool_y + direct_y);
    let crude = 6.0 * a + 16.0 * b + 10.0 * (direct_x + direct_y);
    objective!(m, Max, income - crude);

    let opts = DiscoptOptions::default().time_limit(Duration::from_secs(60));
    let r = Discopt::new().solve(&m, &opts)?;
    let (profit, bound) = (r.objective().unwrap(), r.best_bound.unwrap());
    println!("profit {profit:.2}, and no plan makes more than {bound:.2}");
    for (name, v) in [("crude a", a), ("crude b", b), ("pool sulfur", sulfur)] {
        println!("  {name:<12} {:8.2}", r.value_of(v).unwrap().unwrap());
    }

    assert_eq!(r.termination, TerminationStatus::Optimal);
    assert!((profit - 400.0).abs() < 0.1 && bound >= profit);
    Ok(())
}

#[test]
fn runs() {
    main().unwrap();
}
