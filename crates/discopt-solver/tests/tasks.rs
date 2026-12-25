//! The calls beside one global solve, and the constraints that are no rows.

use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::{Binary, Continuous, Integer};
use discopt_solver::{Expr, Model, ModelError, ModelFile, SolveStatus, Var};

const INF: f64 = f64::INFINITY;

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs().max(1.0), "{a} is not {b}");
}

/// Each multiplier against the difference quotient of solves with the side or bound moved,
/// for linear and nonlinear models in both senses.
#[test]
fn multipliers_are_rates_of_the_objective() {
    let mut compared = 0;
    for nonlinear in [false, true] {
        for sense in [Minimize, Maximize] {
            let flip = if sense == Minimize { 1.0 } else { -1.0 };
            let mut m = Model::new();
            m.set_option("rel_gap", 1e-9).unwrap();
            m.set_option("abs_gap", 1e-9).unwrap();
            let x = m.add_var(Continuous, 0.0, 3.0).unwrap();
            let y = m.add_var(Continuous, 0.0, 10.0).unwrap();
            let n = m.add_var(Integer, 0.0, 2.0).unwrap();
            // x + y >= 6, y - x <= 8 (slack), x at its upper bound.
            let cover = m.add_constraint(6.0, x + y + n, INF).unwrap();
            let slack = m.add_constraint(-INF, y - x, 8.0).unwrap();
            let curve = if nonlinear {
                0.25 * y.pow(2.0)
            } else {
                y.into()
            };
            let cost = 0.5 * x + 2.0 * y + curve + 9.0 * n;
            m.set_objective(sense, flip * cost).unwrap();
            let s = m.solve().unwrap();
            let k = m.multipliers(&s).unwrap();
            let base = s.objective.unwrap();
            let h = 1e-3;
            let tol = 2e-3;

            near(k.dual(slack).unwrap(), 0.0, tol);
            m.set_sides(cover, 6.0 + h, INF).unwrap();
            assert!(matches!(m.multipliers(&s), Err(ModelError::Outdated)));
            let rate = (m.solve().unwrap().objective.unwrap() - base) / h;
            near(k.dual(cover).unwrap(), rate, tol);
            m.set_sides(cover, 6.0, INF).unwrap();
            m.set_bounds(x, 0.0, 3.0 + h).unwrap();
            let rate = (m.solve().unwrap().objective.unwrap() - base) / h;
            near(k.reduced_cost(x).unwrap(), rate, tol);
            assert!(rate.abs() > 0.5);
            near(k.reduced_cost(y).unwrap(), 0.0, tol);
            compared += 4;
        }
    }
    assert_eq!(compared, 16);
}

/// Cuts of a travelling salesman's tour, found from the point: against all tours.
#[test]
fn constraints_added_as_needed() {
    let at: [(f64, f64); 7] = [
        (0.0, 0.0),
        (1.0, 0.2),
        (0.3, 1.0),
        (8.0, 8.0),
        (9.0, 8.4),
        (8.2, 9.0),
        (4.0, 9.0),
    ];
    let n = at.len();
    let far = |i: usize, j: usize| (at[i].0 - at[j].0).hypot(at[i].1 - at[j].1);
    let mut m = Model::new();
    let mut edge = vec![vec![None; n]; n];
    let mut cost = Expr::from(0.0);
    for i in 0..n {
        for j in 0..i {
            let v = m.add_var(Binary, 0.0, 1.0).unwrap();
            (edge[i][j], edge[j][i]) = (Some(v), Some(v));
            cost += far(i, j) * v;
        }
    }
    for ends in &edge {
        let degree: Expr = ends.iter().flatten().copied().sum();
        m.add_constraint(2.0, degree, 2.0).unwrap();
    }
    m.set_objective(Minimize, cost).unwrap();
    let mut rounds = 0;
    let s = m
        .solve_with(|s| {
            rounds += 1;
            // The nodes that can be reached from node 0.
            let mut seen = vec![false; n];
            let mut stack = vec![0];
            while let Some(i) = stack.pop() {
                if std::mem::replace(&mut seen[i], true) {
                    continue;
                }
                stack.extend((0..n).filter(|&j| edge[i][j].is_some_and(|v| s.value(v) == Ok(1.0))));
            }
            if seen.iter().all(|&s| s) {
                return vec![];
            }
            let leaving: Expr = (0..n)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .filter(|&(i, j)| seen[i] && !seen[j])
                .filter_map(|(i, j)| edge[i][j])
                .sum();
            vec![(2.0, leaving, INF)]
        })
        .unwrap();
    // All tours from node 0.
    fn best(path: &mut Vec<usize>, n: usize, far: &dyn Fn(usize, usize) -> f64) -> f64 {
        if path.len() == n {
            return (0..n).map(|k| far(path[k], path[(k + 1) % n])).sum();
        }
        let mut least = f64::INFINITY;
        for j in 1..n {
            if !path.contains(&j) {
                path.push(j);
                least = least.min(best(path, n, far));
                path.pop();
            }
        }
        least
    }
    assert!(rounds > 1, "the case needs a cut");
    assert_eq!(s.status, SolveStatus::Optimal);
    near(s.objective.unwrap(), best(&mut vec![0], n, &far), 1e-4);
    assert!(m.multipliers(&s).is_ok());
}

/// A point that breaks a constraint nobody has written yet is not an answer.
#[test]
fn a_limit_leaves_no_broken_point() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 10.0).unwrap();
    let y = m.add_var(Continuous, 0.0, 10.0).unwrap();
    m.add_constraint(-INF, x * y, 9.0).unwrap();
    m.set_objective(Maximize, x + y).unwrap();
    m.set_option("max_nodes", 0).unwrap();
    let s = m.solve_with(|_| vec![(-INF, x + y, 1.0)]).unwrap();
    assert_ne!(s.status, SolveStatus::Optimal);
    assert!(s.objective.is_none() && s.value(x).is_err());
}

/// The pool against every point of the box.
#[test]
fn the_best_few() {
    let mut m = Model::new();
    let a = m.add_var(Integer, -1.0, 2.0).unwrap();
    let b = m.add_var(Integer, 0.0, 3.0).unwrap();
    let z = m.add_var(Binary, 0.0, 1.0).unwrap();
    m.set_option("rel_gap", 1e-7).unwrap();
    m.add_constraint(-INF, a + b + z, 3.0).unwrap();
    m.set_objective(Maximize, 3.1 * a + 2.0 * b + 1.3 * z)
        .unwrap();
    let mut all = Vec::new();
    for i in -1..=2 {
        for j in 0..=3 {
            for k in 0..=1 {
                if i + j + k <= 3 {
                    all.push(3.1 * f64::from(i) + 2.0 * f64::from(j) + 1.3 * f64::from(k));
                }
            }
        }
    }
    all.sort_by(|a, b| b.total_cmp(a));
    let found = m.solve_pool(all.len() + 5).unwrap();
    assert_eq!(found.len(), all.len() + 1);
    for (s, v) in found.iter().zip(&all) {
        near(s.objective.unwrap(), *v, 1e-6);
    }
    assert_eq!(found[all.len()].status, SolveStatus::Infeasible);
    // Nothing is left behind.
    near(m.solve().unwrap().objective.unwrap(), all[0], 1e-6);
    assert!(m.multipliers(&found[0]).is_ok());
}

#[test]
fn a_local_solve_claims_nothing() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -3.0, 3.0).unwrap();
    m.set_objective(Minimize, x.pow(4.0) - 4.0 * x.pow(2.0) + x)
        .unwrap();
    m.set_start(&[(x, 2.0)]).unwrap();
    let s = m.solve_local().unwrap();
    assert_eq!((s.status, s.bound), (SolveStatus::Feasible, None));
    let global = m.solve().unwrap();
    assert_eq!(global.status, SolveStatus::Optimal);
    assert!(s.objective.unwrap() >= global.objective.unwrap() - 1e-6);
}

#[test]
fn why_it_is_infeasible() {
    for nonlinear in [false, true] {
        let mut m = Model::new();
        let x = m.add_var(Continuous, 0.0, 10.0).unwrap();
        let y = m.add_var(Continuous, 0.0, 10.0).unwrap();
        m.set_objective(Minimize, x + y).unwrap();
        assert!(m.infeasible_subsystem().unwrap().is_none());
        let first: Expr = if nonlinear { x * y } else { x.into() };
        let mut rows = Vec::new();
        rows.push(m.add_constraint(-INF, x - y, 5.0).unwrap());
        rows.push(m.add_constraint(4.0, first, INF).unwrap());
        rows.push(m.add_constraint(-INF, x + 2.0 * y, 12.0).unwrap());
        rows.push(m.add_constraint(-INF, x, 1.0).unwrap());
        rows.push(m.add_constraint(-INF, y, 3.0).unwrap());
        let why = m.infeasible_subsystem().unwrap().unwrap();
        let expected = match nonlinear {
            false => vec![rows[1], rows[3]],
            true => vec![rows[1], rows[3], rows[4]],
        };
        assert_eq!((why.constraints, why.minimal), (expected, true));
        // The model is whole again.
        assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
        m.delete_constraint(rows[3]).unwrap();
        assert_eq!(m.solve().unwrap().status, SolveStatus::Optimal);
    }
}

/// Nonlinear indicators and either-or constraints over integers against enumeration.
#[test]
fn conditions_agree_with_enumeration() {
    let mut state = 0x51u64;
    let mut below = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n) as f64
    };
    let (mut solved, mut empty) = (0, 0);
    for case in 0..60 {
        let mut m = Model::new();
        let x = m.add_var(Integer, -2.0, 3.0).unwrap();
        let y = m.add_var(Integer, 0.0, 4.0).unwrap();
        let z = m.add_var(Binary, 0.0, 1.0).unwrap();
        let (a, b, c) = (below(5) - 2.0, below(12) - 4.0, below(9) - 4.0);
        let when = case % 2 == 0;
        m.add_indicator(z, when, b, a * x + x * y, INF).unwrap();
        // Either both rows of the first or the row of the second.
        let first = vec![(c, x + y, INF), (-INF, x.pow(2.0) - y, 1.0)];
        let second = vec![(-INF, (0.3 * x).exp() + y, 2.0 + below(3))];
        let most = second[0].2;
        m.add_either(vec![first, second]).unwrap();
        let (p, q, r) = (below(7) - 3.0, below(7) - 3.0, below(7) - 3.0);
        m.set_objective(Minimize, p * x + q * y + r * z).unwrap();
        let mut best = INF;
        for i in -2..=3 {
            for j in 0..=4 {
                for k in 0..=1 {
                    let (i, j, k) = (f64::from(i), f64::from(j), f64::from(k));
                    let first = i + j >= c && i * i - j <= 1.0;
                    let second = (0.3 * i).exp() + j <= most;
                    let holds = (k == 1.0) != when || a * i + i * j >= b;
                    if holds && (first || second) {
                        best = best.min(p * i + q * j + r * k);
                    }
                }
            }
        }
        let s = m.solve().unwrap();
        if best == INF {
            assert_eq!(s.status, SolveStatus::Infeasible, "{case}");
            empty += 1;
        } else {
            assert_eq!(s.status, SolveStatus::Optimal, "{case}");
            near(s.objective.unwrap(), best, 1e-4);
            solved += 1;
        }
    }
    assert!(solved > 40, "{solved} {empty}");
}

/// A row that has no value where its switch is off cannot be a big-M row.
#[test]
fn a_condition_needs_a_value_everywhere() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -1.0, 5.0).unwrap();
    let z = m.add_var(Binary, 0.0, 1.0).unwrap();
    m.add_indicator(z, true, -INF, x.log(), 1.0).unwrap();
    m.set_objective(Minimize, x + 0.1 * z).unwrap();
    assert!(matches!(m.solve(), Err(ModelError::NoFiniteBound(_))));
    m.set_bounds(x, 0.5, 5.0).unwrap();
    near(m.solve().unwrap().value(x).unwrap(), 0.5, 1e-6);
}

#[test]
fn semicontinuous_complementary_and_conic() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 9.0).unwrap();
    m.add_semicontinuous(x, 3.0, 8.0).unwrap();
    for (target, want) in [(1.0, 0.0), (2.0, 3.0), (8.7, 8.0), (5.5, 5.5)] {
        let y = Expr::from(x) - target;
        m.set_objective(Minimize, y.abs()).unwrap();
        let s = m.solve().unwrap();
        near(s.value(x).unwrap(), want, 1e-4);
    }

    // 0 <= x, w = x + y - 2 >= 0, x w = 0 and the same for y with 2 x - y.
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 5.0).unwrap();
    let y = m.add_var(Continuous, 0.0, 5.0).unwrap();
    m.add_complementarity(0.0, x, INF, x + y - 2.0).unwrap();
    m.add_complementarity(0.0, y, INF, 2.0 * x - y).unwrap();
    m.set_objective(Maximize, x + 3.0 * y).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    near(s.value(x).unwrap(), 2.0 / 3.0, 1e-3);
    near(s.value(y).unwrap(), 4.0 / 3.0, 1e-3);
    // Between two ends: the body is free in sign only at them.
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 4.0).unwrap();
    m.add_complementarity(0.0, x, 4.0, x - 9.0).unwrap();
    m.set_objective(Minimize, x).unwrap();
    near(m.solve().unwrap().value(x).unwrap(), 4.0, 1e-5);

    let mut m = Model::new();
    let v: Vec<Var> = (0..3)
        .map(|_| m.add_var(Continuous, -9.0, 9.0).unwrap())
        .collect();
    m.add_norm(v.iter().map(|&v| v - 1.0), 2.0).unwrap();
    m.set_objective(Maximize, v.iter().copied().sum::<Expr>())
        .unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    near(s.objective.unwrap(), 3.0 + 2.0 * 3f64.sqrt(), 1e-3);
}

#[test]
fn files() {
    let mps = "NAME T\nOBJSENSE\n    MAX\nROWS\n N obj\n L cap\n G low\nCOLUMNS\n x obj 2 cap 1\n \
               x low 1\n y obj 3 cap 1\nRHS\n r cap 4.5 low 1\nBOUNDS\n UP b x 3\n UI b y 3\nENDATA\n";
    let mut f = ModelFile::from_mps(mps).unwrap();
    let s = f.model.solve().unwrap();
    near(s.objective.unwrap(), 12.0, 1e-6);
    assert_eq!(s.value(f.var("y").unwrap()), Ok(3.0));
    f.model
        .set_sides(f.constraint("cap").unwrap(), -INF, 3.5)
        .unwrap();
    near(f.model.solve().unwrap().objective.unwrap(), 9.0, 1e-6);

    // A quadratic objective, and a semi-continuous variable.
    let lp =
        "min\n obj: [ 2 x^2 + 2 x * y + 2 y^2 ] / 2 - 4 x\nst\n c: x + y >= 1\nbounds\n x <= 9\n \
              y >= 2\n y <= 6\nsemi-continuous\n y\nend\n";
    let f = ModelFile::from_lp(lp).unwrap();
    let s = f.model.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    near(s.objective.unwrap(), -4.0, 1e-3);
    near(s.value(f.var("x").unwrap()).unwrap(), 2.0, 1e-2);

    assert!(matches!(
        ModelFile::from_mps("nothing"),
        Err(ModelError::BadFile(_))
    ));
    assert!(matches!(
        ModelFile::read("a.txt"),
        Err(ModelError::BadFile(_))
    ));
    assert!(matches!(
        ModelFile::read("no/such.nl"),
        Err(ModelError::BadFile(_))
    ));
}

/// `.nl` files as a [`Model`] against the solve of the file itself.
#[test]
fn nl_files_agree_with_their_own_solve() {
    let folder = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../python/tests/data/minlplib_nl"
    );
    let mut compared = 0;
    for name in [
        "ex1221", "ex1226", "st_e13", "nvs03", "ex14_1_9", "st_miqp1", "gbd",
    ] {
        let path = format!("{folder}/{name}.nl");
        let Ok(f) = ModelFile::read(&path) else {
            assert!(!std::path::Path::new(&path).exists(), "{name}");
            continue;
        };
        let nl = discopt_core::nl_parser::parse_nl_file_full(&path).unwrap();
        let own = discopt_solver::solve_nl(&nl, &Default::default()).unwrap();
        let s = f.model.solve().unwrap();
        assert_eq!(s.status, own.status, "{name}");
        near(s.objective.unwrap(), own.objective.unwrap(), 2e-4);
        compared += 1;
    }
    assert!(compared >= 4, "{compared}");
}
