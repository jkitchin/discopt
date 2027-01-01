//! The calls beside one global solve, and the constraints that are no rows.

use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::{Binary, Continuous, Integer};
use discopt_solver::{
    Case, DirectOptions, Expr, Model, ModelError, ModelFile, Moved, OaPointOptions, Point, Rows,
    Separator, SolveStatus, SurrogateOptions, Var,
};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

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
fn the_best_few_without_bounds() {
    for how in ["big_m", "hull"] {
        for power in [true, false] {
            let mut m = Model::new();
            let n = m.add_var(Integer, -INF, INF).unwrap();
            let x = m.add_var(Continuous, -10.0, 10.0).unwrap();
            let y = m.add_var(Continuous, 1.0, 2.0).unwrap();
            m.set_option("disjunctions", how).unwrap();
            m.set_option("time_limit", 20.0).unwrap();
            let cases = [(1.0, 3.0), (4.0, 5.0)].map(|(l, u)| vec![(l, x.into(), u)]);
            m.add_either(cases.to_vec()).unwrap();
            let f = if power { x.powf(y) } else { x.log() + 1.0 };
            m.set_objective(Minimize, f + (n - 1.3).pow(2.0)).unwrap();
            let found = m.solve_pool(4).unwrap();
            assert_eq!(found.len(), 4);

            for (s, v) in found.iter().zip([1.0, 2.0, 0.0, 3.0]) {
                assert_eq!(s.status, SolveStatus::Optimal, "{how} {power}");
                assert_eq!(s.value(n).unwrap(), v);
                near(s.objective.unwrap(), 1.0 + (v - 1.3).powi(2), 1e-3);
            }
        }
    }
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

/// A row that has no value where its switch is off cannot be a big-M row: it is a case.
#[test]
fn a_condition_without_a_value_everywhere() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -1.0, 5.0).unwrap();
    let z = m.add_var(Binary, 0.0, 1.0).unwrap();
    m.add_indicator(z, true, -INF, x.log(), 1.0).unwrap();
    m.set_objective(Minimize, x + 0.1 * z).unwrap();
    let s = m.solve().unwrap();
    near(s.value(x).unwrap(), -1.0, 1e-6);
    near(s.value(z).unwrap(), 0.0, 1e-6);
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
        "ex1221", "ex1226", "st_e13", "nvs03", "ex14_1_9", "st_miqp1", "st_miqp5", "gbd",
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

/// A function known by its values only, a constraint and an integer; and no answer where
/// a variable has no end.
#[test]
fn direct_needs_values_only() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -3.0, 3.0).unwrap();
    let k = m.add_var(Integer, 0.0, 6.0).unwrap();
    // Several valleys; the best near x = 1.26 for k = 2 before the constraint.
    let valleys = (5.0 * x).sin() + 0.1 * (x - 1.0).pow(2.0);
    m.set_objective(Maximize, 3.0 - valleys - 0.3 * (k - 2.2).pow(2.0))
        .unwrap();
    m.add_constraint(-INF, x + k, 3.0).unwrap();
    let whole = m.solve().unwrap();
    assert_eq!(whole.status, SolveStatus::Optimal);
    let found = m.solve_direct(&DirectOptions::default()).unwrap();
    assert_eq!(found.status, SolveStatus::Feasible);
    assert_eq!(found.bound, None);
    let (a, b) = (found.objective.unwrap(), whole.objective.unwrap());
    assert!((a - b).abs() < 1e-3, "{a} {b}");
    assert_eq!(found.value(k).unwrap(), whole.value(k).unwrap());
    let few = SurrogateOptions {
        max_evaluations: 80,
        ..SurrogateOptions::default()
    };
    let found = m.solve_surrogate(&few).unwrap();
    assert_eq!((found.status, found.bound), (SolveStatus::Feasible, None));
    let a = found.objective.unwrap();
    assert!((a - b).abs() < 1e-2 && found.nodes <= 81, "{a} {b}");
    // Few evaluations: no more than asked for.
    let few = DirectOptions {
        max_evaluations: 20,
        refine_every: 0,
        ..DirectOptions::default()
    };
    assert!(m.solve_direct(&few).unwrap().nodes <= 20);

    let y = m.add_var(Continuous, 0.0, INF).unwrap();
    m.add_constraint(1.0, y, INF).unwrap();
    assert!(matches!(
        m.solve_direct(&few),
        Err(ModelError::Refused(why)) if why.detail.contains("finite bounds")
    ));
}

/// Random cases within cases, against the best of a solve for every way to choose.
#[test]
fn cases_within_cases() {
    let mut state = 5u64;
    let mut int = |lo: i64, hi: i64| {
        state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (lo + ((state >> 33) as i64) % (hi - lo + 1)) as f64
    };
    let mut infeasible = 0;
    for case in 0..12 {
        // A tree: two cases of one row, each with two of its own, one of which has two more.
        type Row = (f64, [f64; 2], f64);
        let mut row = || -> Row {
            let lower = int(-8, 8);
            (lower, [int(-2, 2), int(-2, 2)], lower + int(0, 3))
        };
        let top = [row(), row()];
        let mid = [[row(), row()], [row(), row()]];
        let low = [row(), row()];
        let goal = [int(-3, 3), int(-3, 3)];
        let build = |ways: Option<(usize, usize, usize)>| {
            let mut m = Model::new();
            let x = m.add_var(Continuous, -4.0, 4.0).unwrap();
            let y = m.add_var(Continuous, -4.0, 4.0).unwrap();
            let curve = if case % 2 == 0 { 0.1 } else { 0.0 };
            let body = |r: &Row| r.1[0] * x + r.1[1] * y + curve * x * y;
            let on = |one: Case, r: &Row| one.row(r.0, body(r), r.2);
            m.set_objective(Minimize, goal[0] * x + goal[1] * y + 0.2 * x * x)
                .unwrap();
            match ways {
                None => {
                    let deepest = low.iter().map(|r| on(Case::new(), r)).collect::<Vec<_>>();
                    let within = |k: usize| -> Vec<Case> {
                        let first = on(Case::new(), &mid[k][0]);
                        let first = if k == 0 {
                            first.either(deepest.clone())
                        } else {
                            first
                        };
                        vec![first, on(Case::new(), &mid[k][1])]
                    };
                    let cases = (0..2).map(|k| on(Case::new(), &top[k]).either(within(k)));
                    m.add_disjunction(cases.collect()).unwrap();
                }
                Some((a, b, c)) => {
                    let mut rows = vec![top[a], mid[a][b]];
                    rows.extend((a == 0 && b == 0).then_some(low[c]));
                    for r in rows {
                        m.add_constraint(r.0, body(&r), r.2).unwrap();
                    }
                }
            }
            let s = m.solve().unwrap();
            if ways.is_none() {
                m.set_option("disjunctions", "hull").unwrap();
                let hull = m.solve().unwrap();
                assert_eq!(hull.status, s.status);
                if let Some(v) = s.objective {
                    near(hull.objective.unwrap(), v, 2e-4);
                }
                let other = m.solve_cases().unwrap();
                assert_eq!(other.status, s.status);
                if let Some(v) = s.objective {
                    near(other.objective.unwrap(), v, 2e-4);
                    near(other.bound.unwrap(), v, 2e-4);
                }
            }
            s
        };
        let found = build(None);
        let ways = (0..8).map(|k| build(Some((k / 4, k / 2 % 2, k % 2))));
        let best = ways.filter_map(|s| s.objective).fold(INF, f64::min);
        match found.objective {
            Some(v) => near(v, best, 2e-4),
            None => {
                assert_eq!((found.status, best), (SolveStatus::Infeasible, INF));
                infeasible += 1;
            }
        }
    }
    assert!(infeasible < 12);
    // No case at all cannot hold; one without conditions always does.
    let mut m = Model::new();
    let c = m.add_disjunction(vec![Case::new().either(vec![])]).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
    assert_eq!(m.solve_cases().unwrap().status, SolveStatus::Infeasible);
    m.delete_constraint(c).unwrap();
    m.add_disjunction(vec![Case::new(), Case::new().either(vec![])])
        .unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Optimal);
}

/// Rows that are only written where a point breaks them.
struct Held {
    rows: Rows,
    asked: AtomicUsize,
    cut: AtomicUsize,
}
impl Held {
    fn broken(&self, x: &Point) -> Rows {
        let off = |r: &&(f64, Expr, f64)| {
            let v = x.evaluate(&r.1).unwrap();
            v.is_nan() || v < r.0 - 1e-6 || v > r.2 + 1e-6
        };
        self.rows.iter().filter(off).take(1).cloned().collect()
    }
}
impl Separator for Held {
    fn separate(&self, x: &Point) -> Rows {
        self.asked.fetch_add(1, Relaxed);
        self.broken(x)
    }
    fn cut(&self, x: &Point) -> Rows {
        let rows = self.broken(x);
        self.cut.fetch_add(rows.len(), Relaxed);
        rows
    }
}

/// Random problems with some rows held back: one tree, rounds and the whole model agree.
#[test]
fn rows_written_inside_the_tree() {
    let mut state = 11u64;
    let mut int = |lo: i64, hi: i64| {
        state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (lo + ((state >> 33) as i64) % (hi - lo + 1)) as f64
    };
    let (mut cuts, mut infeasible) = (0, 0);
    for case in 0..30 {
        let mut m = Model::new();
        let vars: Vec<Var> = (0..8)
            .map(|k| {
                let kind = if k < 6 { Integer } else { Continuous };
                // Without the held rows some have no upper end.
                let top = if case % 5 == 0 { INF } else { 6.0 };
                m.add_var(kind, 0.0, top).unwrap()
            })
            .collect();
        let mut sum =
            |least: i64, most: i64| -> Expr { vars.iter().map(|&v| int(least, most) * v).sum() };
        m.set_objective(Maximize, sum(1, 9)).unwrap();
        m.add_constraint(if case % 4 == 0 { 9.0 } else { 0.0 }, sum(-3, 3), INF)
            .unwrap();
        let mut rows: Rows = (0..6).map(|_| (-INF, sum(1, 7), 0.0)).collect();
        rows.iter_mut().for_each(|r| r.2 = int(5, 40));
        // One of them curved now and then.
        if case % 6 == 5 {
            rows[5].1 = vars[6] * vars[6] + vars[0];
        }
        let extra: Vec<_> = (rows.iter())
            .map(|r| m.add_constraint(r.0, r.1.clone(), r.2).unwrap())
            .collect();
        let whole = m.solve().unwrap();
        extra
            .into_iter()
            .for_each(|c| m.delete_constraint(c).unwrap());
        let held = Held {
            rows,
            asked: AtomicUsize::new(0),
            cut: AtomicUsize::new(0),
        };
        let s = m.solve_separated(&held).unwrap();
        if s.status == SolveStatus::Unresolved {
            // Nothing showed that a row was missing.
            assert!(case % 5 == 0 && s.bound.is_none());
            continue;
        }
        assert_eq!(s.status, whole.status, "{case}");
        match whole.objective {
            Some(v) => {
                near(s.objective.unwrap(), v, 2e-4 * v.abs().max(1.0));
                for r in &held.rows {
                    assert!(s.evaluate(&r.1).unwrap() <= r.2 + 1e-5);
                }
                assert!(held.asked.load(Relaxed) > 0);
            }
            None => infeasible += 1,
        }
        cuts += held.cut.load(Relaxed);
    }
    assert!(
        cuts > 0 && (1..20).contains(&infeasible),
        "{cuts} {infeasible}"
    );
}

/// A model that is not linear without the rows either: it ended as out of time at once.
#[test]
fn separation_solves_a_nonlinear_model() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 9.0).unwrap();
    let n = m.add_var(Integer, 0.0, 9.0).unwrap();
    m.set_objective(Maximize, x * n - x * x).unwrap();
    let held = Held {
        rows: vec![(-INF, x + 2.0 * n, 10.0), (-INF, x.into(), 1.5)],
        asked: AtomicUsize::new(0),
        cut: AtomicUsize::new(0),
    };
    let s = m.solve_separated(&held).unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    near(s.objective.unwrap(), 3.75, 1e-3); // n = 4, x = 1.5
    assert!(held.asked.load(Relaxed) > 1);
}

/// `log(x)` at 0 was `-inf`, `1 / x` was `inf`: rows that a point keeps, with an outcome at a
/// point that the model with the row does not have.
#[test]
fn a_row_without_a_value_at_the_point_is_broken() {
    type Body = fn(Var, Var) -> Expr;
    let rows: [(Body, f64, f64); 4] = [
        (|x, y| 4.0 * y + 2.0 * Expr::from(x).log(), -INF, 2.0),
        (|x, y| 1.0 / x + y, -9.0, INF),
        (|x, y| Expr::from(x).pow(-2.0) + y, -9.0, INF),
        (|x, y| (1.0 / x).max(y), -9.0, INF),
    ];
    for (body, lower, upper) in rows {
        let made = || {
            let mut m = Model::new();
            let x = m.add_var(Integer, 0.0, 2.0).unwrap();
            let y = m.add_var(Integer, -2.0, 1.0).unwrap();
            m.set_objective(Minimize, 2.0 * x + y).unwrap();
            (m, body(x, y))
        };
        let (mut whole, row) = made();
        whole.add_constraint(lower, row, upper).unwrap();
        let whole = whole.solve().unwrap();
        near(whole.objective.unwrap(), 0.0, 1e-6); // x = 1, y = -2

        let (mut m, row) = made();
        let first = m.solve().unwrap();
        assert!(first.evaluate(&row).unwrap().is_nan()); // x = 0
        let s = m.solve_with(|_| vec![(lower, row.clone(), upper)]).unwrap();
        near(s.objective.unwrap(), 0.0, 1e-6);

        let (mut m, row) = made();
        let held = Held {
            rows: vec![(lower, row, upper)],
            asked: AtomicUsize::new(0),
            cut: AtomicUsize::new(0),
        };
        let s = m.solve_separated(&held).unwrap();
        near(s.objective.unwrap(), 0.0, 1e-6);
        assert!(held.asked.load(Relaxed) > 0);
    }
}

/// Limits longer than the clock lasts: they never end a solve, and no solve fails on them.
#[test]
fn a_limit_past_the_end_of_the_clock_is_none() {
    for limit in [9.2e18, 9.3e18, 1.8e19] {
        for linear in [true, false] {
            let mut m = Model::new();
            m.set_option("time_limit", limit).unwrap();
            let n = m.add_var(Integer, 0.0, 4.0).unwrap();
            let y = m.add_var(Continuous, 0.0, 4.0).unwrap();
            let cap = m.add_constraint(-INF, 2.0 * n + 3.0 * y, 11.0).unwrap();
            let product = if linear { 1.0 * n } else { n * y };
            m.set_objective(Maximize, product + y).unwrap();
            let best = m.solve().unwrap();
            assert_eq!(best.status, SolveStatus::Optimal);
            m.multipliers(&best).unwrap();
            m.sensitivity(&best, Moved::Side(cap)).unwrap();
            m.solve_local().unwrap();
            for again in [
                m.solve_with(|_| vec![]),
                m.solve_benders(&[n]),
                m.solve_dantzig_wolfe(&[cap]),
                m.solve_lagrangian(&[cap]),
                m.solve_outer_point(&OaPointOptions::default()),
                m.solve_pool(1).map(|mut found| found.remove(0)),
            ] {
                let again = again.unwrap();
                near(again.objective.unwrap(), best.objective.unwrap(), 1e-3);
            }
        }
    }
}

/// Every rate against the difference of two solves with the side or bound moved.
#[test]
fn solutions_move_as_said() {
    let mut state = 23u64;
    let mut int = |lo: i64, hi: i64| {
        state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (lo + ((state >> 33) as i64) % (hi - lo + 1)) as f64
    };
    let (mut compared, mut moving) = (0, 0);
    for case in 0..12 {
        let mut m = Model::new();
        m.set_option("rel_gap", 1e-9).unwrap();
        m.set_option("abs_gap", 1e-9).unwrap();
        let p = m.add_var(Continuous, 1.0, 1.0).unwrap();
        let x: Vec<Var> = (0..4)
            .map(|k| {
                let kind = if case % 3 == 0 && k == 3 {
                    Integer
                } else {
                    Continuous
                };
                m.add_var(kind, 0.0, int(2, 5)).unwrap()
            })
            .collect();
        let mut goal = Expr::from(0.0);
        for &v in &x {
            goal += int(1, 4) * (v - int(-1, 5) - 0.3 * p).pow(2.0);
        }
        goal += 0.5 * x[0] * x[1] + (0.2 * x[2]).exp();
        m.set_objective(Minimize, goal).unwrap();
        let sum: Expr = x.iter().map(|&v| int(1, 3) * v).sum();
        let first = m.add_constraint(-INF, sum + 0.5 * p * x[1], 9.0).unwrap();
        let second = m.add_constraint(1.0, x[0] + x[2] * x[2], 4.0).unwrap();
        for (moved, k) in [
            (Moved::Bound(p), 0),
            (Moved::Side(first), 1),
            (Moved::Side(second), 2),
        ] {
            let at = m.solve().unwrap();
            assert_eq!(at.status, SolveStatus::Optimal);
            let Some(rates) = m.sensitivity(&at, moved).unwrap() else {
                continue;
            };
            let h = 1e-3;
            let ends = [1.0, -1.0].map(|s| {
                let h = s * h;
                match k {
                    0 => m.set_bounds(p, 1.0 + h, 1.0 + h).unwrap(),
                    1 => m.set_sides(first, -INF, 9.0 + h).unwrap(),
                    _ => m.set_sides(second, 1.0 + h, 4.0 + h).unwrap(),
                }
                let s = m.solve().unwrap();
                m.set_bounds(p, 1.0, 1.0).unwrap();
                m.set_sides(first, -INF, 9.0).unwrap();
                m.set_sides(second, 1.0, 4.0).unwrap();
                x.iter().map(|&v| s.value(v).unwrap()).collect::<Vec<_>>()
            });
            for (j, &v) in x.iter().enumerate() {
                let by = (ends[0][j] - ends[1][j]) / (2.0 * h);
                let said = rates.value(v).unwrap();
                assert!(
                    (by - said).abs() < 0.05,
                    "case {case} moved {k}: {by} is not {said}"
                );
                compared += 1;
                moving += usize::from(said.abs() > 0.05);
            }
            assert_eq!(m.sensitivity(&at, moved).unwrap_err(), ModelError::Outdated);
        }
    }
    assert!(compared >= 60 && moving >= 20, "{compared} {moving}");
    // Two best points, and a constraint that just holds.
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 4.0).unwrap();
    let y = m.add_var(Continuous, 0.0, 4.0).unwrap();
    let c = m.add_constraint(3.0, x + y, INF).unwrap();
    m.set_objective(Minimize, x + y).unwrap();
    let s = m.solve().unwrap();
    assert!(m.sensitivity(&s, Moved::Side(c)).unwrap().is_none());
    m.set_objective(Minimize, (x - 1.0).pow(2.0) + (y - 2.0).pow(2.0))
        .unwrap();
    let s = m.solve().unwrap();
    assert!(m.sensitivity(&s, Moved::Side(c)).unwrap().is_none());
}

/// With every variable an integer nothing is free at the point, and POUNCE takes no such box:
/// the model that was just solved had "no point".
#[test]
fn a_model_of_integers_has_multipliers_and_rates() {
    for sense in [Minimize, Maximize] {
        let sign = if sense == Minimize { 1.0 } else { -1.0 };
        let mut m = Model::new();
        let x = m.add_var(Integer, -3.0, 3.0).unwrap();
        let y = m.add_var(Integer, 0.0, 4.0).unwrap();
        let p = m.add_var(Continuous, 2.0, 2.0).unwrap();
        let slack = m.add_constraint(-INF, x * x + y, 40.0).unwrap();
        let goal = (x - 1.25).pow(2.0) + p * (y - 1.75).pow(2.0) + (x - 4.0).abs();
        m.set_objective(sense, sign * goal).unwrap();
        let s = m.solve().unwrap();
        assert_eq!((s.value(x).unwrap(), s.value(y).unwrap()), (2.0, 2.0));
        let k = m.multipliers(&s).unwrap();
        for (v, slope) in [(x, 0.5), (y, 1.0), (p, 0.0625)] {
            let said = k.reduced_cost(v).unwrap();
            assert!((said - sign * slope).abs() < 1e-5, "{said} is not {slope}");
        }
        assert!(k.dual(slack).unwrap().abs() < 1e-5);
        let by = m.sensitivity(&s, Moved::Bound(p)).unwrap().unwrap();
        let rates = [x, y, p].map(|v| by.value(v).unwrap());
        assert_eq!(rates, [0.0, 0.0, 1.0]);
    }
    // Nor is there a free variable where there is none at all.
    let mut m = Model::new();
    let c = m.add_constraint(0.0, Expr::from(1.0).exp(), 3.0).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(m.multipliers(&s).unwrap().dual(c).unwrap(), 0.0);
}

/// The convex method alone: nothing is solved without its proof or the time for it.
#[test]
fn the_convex_method_takes_only_what_it_proves_convex() {
    use discopt_core::nl_parser::parse_nl_file;
    use discopt_solver::{solve_if_convex, SolveMethod, SolveOptions};
    use std::time::Duration;
    let load = |name: &str| {
        parse_nl_file(&format!(
            "{}/../../python/tests/data/minlplib_nl/{name}.nl",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    };
    let opts = SolveOptions::default();
    for (name, optimum) in [
        ("ex1224", None),
        ("m3", Some(37.8)),
        ("st_miqp2", Some(2.0)),
    ] {
        let model = load(name);
        let found = solve_if_convex(&model, &opts, None).unwrap();
        assert_eq!(found.is_some(), optimum.is_some(), "{name}");
        if let (Some(s), Some(optimum)) = (found, optimum) {
            assert_eq!(s.method, SolveMethod::Convex);
            assert_eq!(s.status, SolveStatus::Optimal);
            near(s.objective.unwrap(), optimum, 2e-4);
            near(s.bound.unwrap(), optimum, 2e-4);
            let no_time = solve_if_convex(&model, &opts, Some(Duration::ZERO)).unwrap();
            assert!(no_time.is_none(), "{name}");
        }
    }
}
