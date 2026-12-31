//! The smaller model that a nonlinear search works on (`shrink=1`) against the model as given.

use discopt_solver::ObjectiveSense::Minimize;
use discopt_solver::VarType::{Binary, Continuous};
use discopt_solver::{Expr, Model, Outcome, Var};

const INF: f64 = f64::INFINITY;

/// A few flows over links of capacity 40, whose delay `1 / (40 - load)` a path that is taken
/// keeps below a limit. The rows and not the variables hold `1 <= load <= 40`, as in MINLPLib
/// routingdelay_bigm.
fn delays(shrink: bool) -> Outcome {
    let mut m = Model::new();
    let links: Vec<Var> = (0..6)
        .map(|_| m.add_var(Continuous, -INF, INF).unwrap())
        .collect();
    let mut cost = Expr::from(0.0);
    let mut load: Vec<Expr> = vec![Expr::from(0.0); links.len()];
    for k in 0..8 {
        let flow = 3.0 + (5 * k % 7) as f64;
        let paths = [[k % 6, (k + 2) % 6], [(k + 1) % 6, (k + 3) % 6]];
        let taken: Vec<Var> = (0..2)
            .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
            .collect();
        // One of the two, which leaves one column of them.
        m.add_constraint(1.0, taken[0] + taken[1], 1.0).unwrap();
        for (path, &t) in paths.iter().zip(&taken) {
            let delay = 1.0 / (40.0 - links[path[0]]) + 1.0 / (40.0 - links[path[1]]);
            m.add_constraint(-INF, delay + 2.0 * t, 2.09).unwrap();
            for &l in path {
                load[l] = load[l].clone() + flow * t;
            }
        }
    }
    for (l, (&x, used)) in links.iter().zip(load).enumerate() {
        m.add_constraint(1.0, 1.0 * x, INF).unwrap();
        m.add_constraint(-INF, 1.0 * x, 40.0).unwrap();
        m.add_constraint(0.0, x - used, INF).unwrap();
        cost = cost + (1.0 + 0.3 * l as f64) * x + 0.2 / (40.0 - x);
    }
    m.set_objective(Minimize, cost).unwrap();
    m.set_option("shrink", i32::from(shrink)).unwrap();
    m.set_option("max_nodes", 1).unwrap();
    m.solve().unwrap()
}

/// `load <= 40` as a row was stored as `load <= 40 + 4e-8`. That reaches past the pole of the
/// delays, which then had no relaxation at all (#3006).
#[test]
fn a_row_at_the_pole_of_a_term_keeps_the_bound_3006() {
    let (whole, small) = (delays(false), delays(true));
    let (whole, small) = (whole.bound.expect("a bound"), small.bound.expect("a bound"));
    assert!(
        small >= whole - 1e-3 * whole.abs(),
        "{small} against {whole}"
    );
}
