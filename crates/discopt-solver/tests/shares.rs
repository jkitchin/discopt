//! Quotients with a pole in the box, over shares: against a grid of points, and a market.

use discopt_solver::ObjectiveSense::Minimize;
use discopt_solver::VarType::{Continuous, Integer};
use discopt_solver::{Expr, Model, Outcome, SolveStatus, Var};

const INF: f64 = f64::INFINITY;

fn dice(state: &mut u64, n: u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state % n) as f64
}

fn few_nodes(mut m: Model) -> Outcome {
    m.set_option("max_nodes", 60.0).unwrap();
    // Next to `t = 0` a local solve runs to its limit.
    m.set_option("nlp.max_iter", 100).unwrap();
    m.solve().unwrap()
}

/// `min sum (c_i x_i t^-q_i + d_i x_i)` over `[0, 4]^2`, `t` their sum
/// with weights, and a share kept above a number. No point of a grid is better than the bound.
/// Where the least value is only approached, at `t = 0`, there is still a point: the form over
/// shares has one at 0 that the model has not, and the search once ended with it.
#[test]
fn no_point_is_better_than_the_bound() {
    let mut state = 286;
    let mut proven = 0;
    for _ in 0..30 {
        let c: Vec<f64> = (0..2).map(|_| dice(&mut state, 9) - 4.0).collect();
        let d: Vec<f64> = (0..2).map(|_| dice(&mut state, 5) / 4.0).collect();
        let w: Vec<f64> = (0..2).map(|_| 1.0 + dice(&mut state, 3)).collect();
        let q: Vec<f64> = (0..2)
            .map(|_| [0.5, 0.75, 1.0][dice(&mut state, 3) as usize])
            .collect();
        let least = dice(&mut state, 4) / 10.0;
        let mut m = Model::new();
        let x: Vec<Var> = (0..2)
            .map(|_| m.add_var(Continuous, 0.0, 4.0).unwrap())
            .collect();
        let t = || w[0] * x[0] + w[1] * x[1];
        let term = |i: usize| c[i] * x[i] * t().pow(-q[i]) + d[i] * x[i];
        m.add_constraint(least, x[0] / t(), INF).unwrap();
        m.set_objective(Minimize, term(0) + term(1)).unwrap();
        let s = few_nodes(m);
        let mut best = INF;
        for i in 0..=400 {
            for j in 0..=400 {
                let x = [i as f64 / 100.0, j as f64 / 100.0];
                let t = w[0] * x[0] + w[1] * x[1];
                if t > 0.0 && x[0] / t >= least {
                    let f = |i: usize| c[i] * x[i] * t.powf(-q[i]) + d[i] * x[i];
                    best = best.min(f(0) + f(1));
                }
            }
        }
        let bound = s.bound.expect("a bound");
        assert!(
            bound <= best + 1e-6,
            "{bound} over {best}: {c:?} {d:?} {w:?} {q:?} {least}"
        );
        let value = s.objective.expect("a point");
        if s.status == SolveStatus::Optimal {
            proven += 1;
            assert!(
                value <= best + 1e-3,
                "{value} for {best}: {c:?} {d:?} {w:?} {q:?} {least}"
            );
        }
    }
    assert!(proven >= 20, "{proven} of 30");
}

/// A leader and `n` firms that follow, each at its best answer, with demand `a t^-e`:
/// `0 <= x_i <= u` against `cost_i + k_i x_i - p(t) - x_i p'(t)`.
fn market(n: usize, e: f64) -> Model {
    let (a, u) = (5000f64.powf(e), 150.0);
    let mut m = Model::new();
    let x: Vec<Var> = (0..=n)
        .map(|_| m.add_var(Continuous, 0.0, u).unwrap())
        .collect();
    let t = || x.iter().fold(Expr::from(0.0), |s, &x| s + x);
    for i in 1..=n {
        let cost = 2.0 + i as f64 + (0.1 + 0.03 * i as f64) * x[i];
        let body = cost - a * t().pow(-e) + e * a * x[i] * t().pow(-e - 1.0);
        m.add_complementarity(0.0, x[i], u, body).unwrap();
    }
    let revenue = a * x[0] * t().pow(-e);
    m.set_objective(
        Minimize,
        0.14 * x[0].pow(11.0 / 6.0) + 10.0 * x[0] - revenue,
    )
    .unwrap();
    m
}

/// Where an integer of the sum is 0, so is its share. The row `r t = x` does not say so at
/// `t = 0`, and without a word about it the branch `x = 0` stays open for good.
#[test]
fn a_share_is_zero_where_its_variable_is() {
    let c = [-1.0, 3.0, 3.0, -2.0];
    let d = [0.5, 0.75, 0.25, 0.75];
    let q = [1.5, 1.5, 0.75, 0.75];
    let solve = |least: f64| {
        let mut m = Model::new();
        let x: Vec<Var> = (0..4)
            .map(|i| if i == 0 { Integer } else { Continuous })
            .map(|kind| m.add_var(kind, 0.0, 10.0).unwrap())
            .collect();
        let t = || x.iter().fold(Expr::from(0.0), |s, &x| s + 2.0 * x);
        m.add_constraint(least, x[0] / t(), INF).unwrap();
        let term = |i: usize| c[i] * x[i] * t().pow(-q[i]) + d[i] * x[i] + 0.25 * x[i].pow(2.0);
        m.set_objective(Minimize, (1..4).fold(term(0), |s, i| s + term(i)))
            .unwrap();
        few_nodes(m)
    };
    let s = solve(0.3);
    assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
    // x = (1, 0, 0, 0): -1 / 8^0.5 + 0.75.
    let value = s.objective.unwrap();
    assert!((value - (0.75 - 0.125f64.sqrt())).abs() < 1e-4, "{value}");
    // No share is above 1/2. Next to t = 0 a point misses that by less than any tolerance.
    assert_eq!(solve(0.6).status, SolveStatus::Infeasible);
}

#[test]
fn a_market_is_solved() {
    for (n, e) in [(4, 1.0), (4, 10.0 / 11.0), (3, 2.0 / 3.0)] {
        let s = few_nodes(market(n, e));
        assert_eq!(s.status, SolveStatus::Optimal, "{n} {e}: {s:?}");
    }
}
