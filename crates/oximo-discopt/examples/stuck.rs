//! A solve that does not end: write down what happens in it, let the debugger say what holds it
//! back, and give the model what is missing.
//!
//! `cargo run --release -p oximo-discopt --example stuck`

use oximo_core::prelude::*;
use oximo_discopt::native::debug::{self, paint::Depth, Debug};
use oximo_discopt::native::SolveStatus;
use oximo_discopt::{Discopt, DiscoptOptions};
use oximo_solver::Solver;

/// The cube of a difference has no lower end, and no variable has a bound.
///
/// The bounds come from the model. Let `s = b - a`. By the equation the last term is
/// `(s + (b - 1)^2)^4`, at least `s^4` for a positive `s`. The point `a = b = c = 1` has the
/// value 0. A better one needs the cube to be negative, so `s > 0`, and `s^3 > s^4`, so `s < 1`.
/// Then the cube is above -1, so `(a - 1)^2 < 1`: `a` is in [0, 2], and `b` in [0, 3].
fn model(bounds: bool) -> Model {
    let m = Model::untyped("cube");
    let open = f64::INFINITY;
    let (low, high) = if bounds { (0.0, 3.0) } else { (-open, open) };
    variable!(m, low <= a <= high);
    variable!(m, low <= b <= high);
    variable!(m, c);
    constraint!(m, balance, c == b.powi(2) - a + 1.0);
    objective!(
        m,
        Min,
        (a - 1.0).powi(2) + (a - b).powi(3) + (b - c).powi(4)
    );
    m
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let trace = std::env::temp_dir().join(format!("stuck-{}.jsonl", std::process::id()));

    // The debugger takes the solver's own model. This one only writes the trace.
    let mut t = Discopt::new().translate(&model(false))?;
    t.model.set_option("max_nodes", 200.0)?;
    let how = Debug::quiet().trace(&trace);
    let found = debug::solve(&mut t.model, Some("cube"), &[], how)?;
    println!(
        "{} after {} nodes, bound {:?}\n",
        found.status.name(),
        found.nodes,
        found.bound
    );
    assert_eq!(found.status, SolveStatus::NodeLimit);
    assert!(found.bound.is_none());

    // Any command that does not need the solver works on the trace. In Python,
    // `discopt report run.jsonl --explain` makes a page of it.
    debug::replay(
        &trace,
        Debug::in_color(Depth::None, false).script("diagnose"),
    )?;
    std::fs::remove_file(&trace)?;

    let r = Discopt::new().solve(&model(true), &DiscoptOptions::default())?;
    let value = r.objective().unwrap();
    println!("\nwith bounds for two variables: {value:.6}, proved");
    assert!(r.best_bound.unwrap() <= value && value < -1e-3);
    Ok(())
}

#[test]
fn runs() {
    main().unwrap();
}
