//! Complementarity, for which oximo has no constraint. Write the model in oximo, translate it and
//! add the condition to the solver's own model.
//!
//! A leader picks a quantity and a follower answers with the best one for itself. The follower's
//! optimality conditions are: its quantity is 0 or its marginal profit is.
//!
//! `cargo run --release -p oximo-discopt --example complementarity`

use oximo_core::prelude::*;
use oximo_discopt::native::SolveStatus;
use oximo_discopt::Discopt;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let m = Model::untyped("stackelberg");
    // The price is 100 - leader - follower, and a unit costs both of them 10.
    variable!(m, 0.0 <= leader <= 100.0);
    variable!(m, 0.0 <= follower <= 100.0);
    // What the follower would lose by one more unit.
    variable!(m, 0.0 <= loss <= 200.0);
    constraint!(m, marginal, loss == leader + 2.0 * follower - 90.0);
    objective!(m, Max, (90.0 - leader - follower) * leader);

    let mut t = Discopt::new().translate(&m)?;
    // The variables come in the order they have in oximo.
    let (leader, follower, loss) = (t.variables[0], t.variables[1], t.variables[2]);
    // follower >= 0, loss >= 0, and one of the two is 0.
    t.model
        .add_complementarity(0.0, follower, f64::INFINITY, loss)?;
    let found = t.model.solve()?;

    let (q, answer) = (found.value(leader)?, found.value(follower)?);
    let profit = found.objective.unwrap();
    println!("leader {q:.2}, follower {answer:.2}, profit of the leader {profit:.2}");

    assert_eq!(found.status, SolveStatus::Optimal);
    assert!((profit - 1012.5).abs() < 0.2, "{profit}");
    assert!(answer * found.value(loss)? < 1e-4);
    Ok(())
}

#[test]
fn runs() {
    main().unwrap();
}
