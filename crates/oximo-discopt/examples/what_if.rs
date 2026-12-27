//! One model solved again and again with other data: the solver keeps it between solves and starts
//! from the last solution.
//!
//! `cargo run --release -p oximo-discopt --example what_if`

use oximo_core::prelude::*;
use oximo_discopt::{Discopt, DiscoptOptions};
use oximo_solver::{PersistentSolver, Solver, SolverError};

fn main() -> Result<(), SolverError> {
    // How many batches to make, and how long to run each: the yield levels off with the time.
    let m = Model::untyped("batches");
    param!(m, price = 1.0);
    param!(m, hours = 40.0);
    variable!(m, 0 <= batches <= 12, Int);
    variable!(m, 0.0 <= time <= 10.0);
    constraint!(m, plant, batches * (time + 2.0) <= hours);
    let output = batches * (10.0 * (1.0 - (-0.3 * time).exp()));
    objective!(m, Max, price * output - 4.0 * batches);

    let mut kept = Discopt::new().persistent();
    let opts = DiscoptOptions::default();
    let mut last = f64::NEG_INFINITY;
    for p in [0.4, 1.0, 1.5, 2.5] {
        price.set_param_value(p).unwrap();
        let r = kept.solve(&m, &opts)?;
        let profit = r.objective().unwrap();
        let at = |v| r.value_of(v).unwrap().unwrap();
        let (n, t) = (r.value_of(batches).unwrap().unwrap(), at(time));
        println!("price {p}: {n} batches of {t:.2} h, profit {profit:.2}");
        assert!(profit >= last - 1e-6, "a higher price is never worse");
        last = profit;
    }
    // More hours, on the same model.
    hours.set_param_value(60.0).unwrap();
    let r = kept.solve(&m, &opts)?;
    println!("with 60 h: profit {:.2}", r.objective().unwrap());
    assert!(r.objective().unwrap() > last);

    println!(
        "built {} time, kept {} times",
        kept.build_count(),
        kept.reuse_count()
    );
    assert_eq!((kept.build_count(), kept.reuse_count()), (1, 4));
    Ok(())
}

#[test]
fn runs() {
    main().unwrap();
}
