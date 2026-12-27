//! Why a model has no solution: a smallest set of constraints and bounds that contradict each
//! other.
//!
//! `cargo run --release -p oximo-discopt --example infeasible`

use std::f64::consts::PI;

use oximo_core::prelude::*;
use oximo_discopt::{Discopt, DiscoptOptions};
use oximo_solver::{InfeasibilityDiagnosis, Solver, SolverError, TerminationStatus};

fn main() -> Result<(), SolverError> {
    let m = Model::untyped("tank");
    variable!(m, 0.5 <= radius <= 2.0);
    variable!(m, 0.5 <= height <= 3.0);
    variable!(m, 1 <= tanks <= 4, Int);
    let volume = constraint!(m, volume, PI * radius.powi(2) * height >= 45.0);
    let slender = constraint!(m, slender, height >= 2.0 * radius);
    constraint!(m, budget, 5.0 * tanks + radius <= 40.0);
    objective!(m, Min, tanks + radius);

    let opts = DiscoptOptions::default();
    let r = Discopt::new().solve(&m, &opts)?;
    println!("{:?}", r.termination);
    assert_eq!(r.termination, TerminationStatus::Infeasible);

    // The volume alone is out of reach within the bounds, so `slender` is not to blame. The lower
    // bound of the radius is: without it the radius could be -4.
    let iis = Discopt::new().compute_iis(&m, &opts)?;
    println!("{}", iis.report(&m));
    assert_eq!(iis.constraints, [volume.row_id()]);
    assert_eq!(iis.var_bounds.len(), 3);

    // A higher tank is enough for the volume, and then for both.
    m.set_bounds(height, 0.5, 5.0).unwrap();
    let r = Discopt::new().solve(&m, &opts)?;
    let (r_at, h_at) = (r.value_of(radius).unwrap(), r.value_of(height).unwrap());
    println!(
        "{:?}: radius {:.2}, height {:.2}",
        r.termination,
        r_at.unwrap(),
        h_at.unwrap()
    );
    assert_eq!(r.termination, TerminationStatus::Optimal);
    assert!(r.constraint_evaluation(&m, slender).is_ok());
    Ok(())
}

#[test]
fn runs() {
    main().unwrap();
}
