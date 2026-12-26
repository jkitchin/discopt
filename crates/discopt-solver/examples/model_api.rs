//! Choose which pumps to run and how hard, twice.
//!
//! ```text
//! cargo run --release -p discopt-solver --example model_api
//! ```

use discopt_solver::{Expr, Log, Model, ModelError, ObjectiveSense, Outcome, Var, VarType};

const OPEN: f64 = f64::INFINITY;

fn main() -> Result<(), ModelError> {
    let mut m = Model::new();
    m.set_option("time_limit", 60.0)?;
    m.set_log(Some(Log::new(|line| eprintln!("{line}"))));

    // Three pumps: a running one gives between 1 and 5, a stopped one nothing.
    let flow = [0; 3].map(|_| m.add_var(VarType::Continuous, 0.0, 5.0));
    let on = [0; 3].map(|_| m.add_var(VarType::Binary, 0.0, 1.0));
    let (mut flows, mut runs): (Vec<Var>, Vec<Var>) = (vec![], vec![]);
    for (f, z) in flow.into_iter().zip(on) {
        let (f, z) = (f?, z?);
        m.add_indicator(z, false, 0.0, f, 0.0)?;
        m.add_indicator(z, true, 1.0, f, OPEN)?;
        flows.push(f);
        runs.push(z);
    }
    let total: Expr = flows.iter().copied().sum();
    let demand = m.add_constraint(7.0, total, OPEN)?;

    // Power grows with the square of the flow; starting a pump costs as well.
    let mut cost = Expr::from(0.0);
    for (k, (&f, &z)) in flows.iter().zip(&runs).enumerate() {
        cost += (1.0 + k as f64) * f.pow(2.0) + 6.0 * z;
    }
    m.set_objective(ObjectiveSense::Minimize, cost)?;

    let show = |title: &str, s: &Outcome| -> Result<(), ModelError> {
        println!(
            "{title}: {} {:?} (bound {:?})",
            s.status.name(),
            s.objective,
            s.bound
        );
        for (f, z) in flows.iter().zip(&runs) {
            println!("  on {} flow {:.4}", s.value(*z)?, s.value(*f)?);
        }
        Ok(())
    };
    show("demand 7", &m.solve()?)?;

    m.set_sides(demand, 10.0, OPEN)?;
    m.set_bounds(flows[0], 0.0, 3.0)?;
    show("demand 10, first pump throttled", &m.solve()?)
}
