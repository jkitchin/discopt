//! Which of two reactors to build, as a disjunction (`oximo-gdp`). Each has its own conversion,
//! cost and limits, and only those of the one that is built hold. A textbook problem; the best
//! plant has the first reactor, for 99.24.
//!
//! `cargo run --release -p oximo-discopt --example disjunction`

use oximo_core::prelude::*;
use oximo_discopt::{Discopt, DiscoptOptions};
use oximo_gdp::{prelude::*, GdpSolverExt};
use oximo_solver::{TerminationStatus, UniversalOptionsExt};
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let m = Model::untyped("reactors");
    variable!(m, 0.0 <= feed <= 20.0);
    variable!(m, 0.0 <= volume <= 10.0);
    variable!(m, 0.0 <= product <= 20.0);
    variable!(m, 0.0 <= reactor_cost <= 100.0);

    let first = disjunct!(m, first, |d| {
        let conversion = 0.9 * (1.0 - (-0.5 * volume).exp());
        constraint!(d, yields, product == conversion * feed);
        constraint!(d, cost, reactor_cost == 7.5 + 7.0 * volume);
    });
    let second = disjunct!(m, second, |d| {
        let conversion = 0.8 * (1.0 - (-0.4 * volume).exp());
        constraint!(d, yields, product == conversion * feed);
        constraint!(d, cost, reactor_cost == 5.5 + 6.0 * volume);
    });
    disjunction!(m, unit, [first, second]);
    constraint!(m, demand, product >= 10.0);
    objective!(m, Min, reactor_cost + 5.0 * feed);

    // oximo writes the disjunction with binaries, here by its big-M reformulation.
    let mut solver = Discopt::new().with_gdp(GdpReformulationOptions::default());
    let opts = DiscoptOptions::default().time_limit(Duration::from_secs(60));
    let r = solver.solve(&m, &opts)?;
    let cost = r.objective().unwrap();
    let at = |v| r.value_of(v).unwrap().unwrap();
    println!(
        "cost {cost:.2}: feed {:.2}, volume {:.2}",
        at(feed),
        at(volume)
    );

    assert_eq!(r.termination, TerminationStatus::Optimal);
    assert!((cost - 99.24).abs() < 0.02, "{cost}");
    Ok(())
}

#[test]
fn runs() {
    main().unwrap();
}
