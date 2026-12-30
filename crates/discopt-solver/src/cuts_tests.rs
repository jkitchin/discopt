//! [`cut_at_nodes`](crate::cut_at_nodes) against the enumeration of small models.

use crate::nodes_tests::whole;
use crate::verdict_tests::{best, opts, rule, sign, Random};
use crate::{
    cut_at_nodes, solve, solve_judged, Caller, CutNode, CutReport, Expr, Model, Row, SolveOptions,
    SolveStatus, Var, Verdict,
};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::Solution;
use discopt_core::expr::{ModelRepr, ObjectiveSense, VarType};
use discopt_core::parallel::threads_available;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const INF: f64 = f64::INFINITY;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Linear,
    /// Products of the integers.
    Quadratic,
    /// A sum of squares.
    Convex,
}

const KINDS: [Kind; 3] = [Kind::Linear, Kind::Quadratic, Kind::Convex];

/// Knapsack rows over ten or more 0/1 variables, large enough for a tree, and `y` in `[0, 2]` with a
/// linear term.
fn random(r: &mut Random, kind: Kind, with_y: bool) -> (ModelRepr, Vec<Vec<f64>>) {
    let mut m = Model::new();
    let (n, n_rows) = if kind == Kind::Linear {
        (14, 5)
    } else {
        (10, 3)
    };
    let x: Vec<Var> = (0..n)
        .map(|_| m.add_var(VarType::Integer, 0.0, 1.0).unwrap())
        .collect();
    let (kind_of_y, most) = match with_y {
        true => (VarType::Continuous, 2.0),
        false => (VarType::Integer, 0.0),
    };
    let y = m.add_var(kind_of_y, 0.0, most).unwrap();
    let mut goal: Expr = x.iter().map(|&x| -r.within(5, 40) * x).sum();
    goal += r.within(-9, 9) * y;
    let mut rows = Vec::new();
    for _ in 0..n_rows {
        let a: Vec<f64> = (0..n).map(|_| r.within(5, 40)).collect();
        let row: Expr = x.iter().zip(&a).map(|(&x, &a)| a * x).sum();
        let most = (a.iter().sum::<f64>() * 0.45).floor() + 0.5;
        let of_y = r.within(1, 9);
        m.add_constraint(-INF, row + of_y * y, most).unwrap();
        rows.push([a, vec![of_y, most]].concat());
    }
    match kind {
        Kind::Linear => {}
        Kind::Quadratic => {
            for i in 0..10 {
                goal += r.within(-15, 15) * x[i] * x[(i + 1 + r.below(8) as usize) % 10];
            }
        }
        Kind::Convex => {
            for k in 0..3 {
                goal += (x[k] + x[k + 3] - r.within(0, 9) * x[k + 6] + y).pow(2.0);
            }
        }
    }
    let up = kind != Kind::Convex && r.below(2) == 0;
    let (sense, goal) = match up {
        true => (ObjectiveSense::Maximize, -1.0 * goal),
        false => (ObjectiveSense::Minimize, goal),
    };
    m.set_objective(sense, goal).unwrap();
    let m = whole(&m);
    let all = corners(&m, &rows);
    (m, all)
}

/// For the look after a solve: what is proved does not depend on the machine then.
const ENOUGH: Duration = Duration::from_secs(60);

/// `solve` with a caller who writes the rows that `f` has for a node, and where he was asked.
fn cut(
    m: &ModelRepr,
    opts: &SolveOptions,
    f: impl FnMut(&CutNode) -> Vec<Row> + Send + 'static,
) -> (Solution, CutReport, Vec<CutNode>) {
    cut_within(ENOUGH, m, opts, f)
}

/// [`cut`] with `least` for the look after the solve.
fn cut_within(
    least: Duration,
    m: &ModelRepr,
    opts: &SolveOptions,
    mut f: impl FnMut(&CutNode) -> Vec<Row> + Send + 'static,
) -> (Solution, CutReport, Vec<CutNode>) {
    let seen: Arc<Mutex<Vec<CutNode>>> = Arc::default();
    let to = Arc::clone(&seen);
    let mut cutting = cut_at_nodes(m, opts, move |at| {
        to.lock().unwrap().push(at.clone());
        f(at)
    });
    cutting.least = least;
    let found = cutting.solve(
        opts,
        |s| s,
        |opts| solve(m, opts).map(Some),
        |m, opts| solve(m, opts).ok(),
    );
    let found = found.unwrap().unwrap();
    let report = cutting.report();
    drop(cutting);
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    (found, report, seen)
}

/// For each choice of the integers the ends of what `y` may be, where a linear function is
/// greatest at one of them, and the best `y`.
fn corners(m: &ModelRepr, rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut check = PointCheck::new(m).unwrap();
    let mut all = Vec::new();
    let n = m.n_vars - 1;
    for k in 0..1 << n {
        let x: Vec<f64> = (0..n).map(|i| f64::from(k >> i & 1)).collect();
        let left = |row: &Vec<f64>| row[n + 1] - x.iter().zip(row).map(|(x, a)| x * a).sum::<f64>();
        let high = rows
            .iter()
            .map(|row| left(row) / row[n])
            .fold(m.variables[n].ub[0], f64::min);
        if high < 0.0 {
            continue;
        }
        // The objective is quadratic in `y`.
        let at = |y: f64| [&x[..], &[y]].concat();
        let mut value = |y: f64| check.check(&at(y)).unwrap().objective;
        let (v0, v1, v2) = (value(0.0), value(0.5 * high), value(high));
        let (bend, slope) = (2.0 * (v0 - 2.0 * v1 + v2), 4.0 * v1 - 3.0 * v0 - v2);
        all.extend([at(0.0), at(high)]);
        let stands = -slope / (2.0 * bend);
        if bend > 1e-6 && stands > 0.0 && stands < 1.0 {
            all.push(at(stands * high));
        }
    }
    all
}

/// A row that all of `points` keep and `x` breaks, if a few steps towards the point of their
/// hull that is nearest to `x` lead to one.
fn separates(points: &[Vec<f64>], x: &[f64]) -> Option<Row> {
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    let less = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a - b).collect() };
    let mut near = points.first()?.clone();
    for _ in 0..100 {
        let a = less(x, &near);
        let far = points.iter().map(|p| (dot(&a, p), p));
        let (most, p) = far.max_by(|a, b| a.0.total_cmp(&b.0))?;
        if dot(&a, x) > most + 1e-3 {
            return Some(Row {
                terms: a.iter().copied().enumerate().collect(),
                lower: -INF,
                upper: most,
            });
        }
        let way = less(p, &near);
        let step = (dot(&a, &way) / dot(&way, &way).max(1e-12)).clamp(0.0, 1.0);
        near.iter_mut().zip(&way).for_each(|(v, w)| *v += step * w);
    }
    None
}

#[test]
fn rows_that_hold_change_no_optimum_and_save_nodes() {
    let (mut saved, mut cuts, mut asked) = ([0i64; 3], [0; 3], [0; 3]);
    for (k, kind) in KINDS.into_iter().enumerate() {
        for seed in 1..=30 {
            let (m, all) = random(&mut Random(seed * 7919 + k as u64), kind, true);
            let truth = best(&m, &all, |_| true).unwrap();
            let own = SolveOptions {
                threads: if seed % 3 == 0 { 4 } else { 1 },
                ..opts()
            };
            let plain = cut(&m, &own, |_| Vec::new()).0;
            let write = move |at: &CutNode| separates(&all, &at.x).into_iter().collect();
            let (found, report, seen) = cut(&m, &own, write);
            let what = format!("{kind:?} {seed} {truth:?} {found:?} {report:?}");
            assert!(report.excluded.is_none(), "{what}");
            assert_eq!(found.status, SolveStatus::Optimal, "{what}");
            let miss = (found.objective.unwrap() - truth).abs();
            assert!(miss <= 1e-6 * truth.abs().max(1.0), "{what}");
            told_the_truth(&m, &seen, truth, &what);
            assert_eq!(report.asked, seen.len());
            saved[k] += plain.nodes as i64 - found.nodes as i64;
            cuts[k] += report.rows;
            asked[k] += report.asked;
        }
    }
    println!("{KINDS:?}: {asked:?} asked, {cuts:?} rows, {saved:?} nodes saved");
    assert!(cuts.iter().all(|c| *c > 50), "{cuts:?}");
    assert!(saved.iter().all(|s| *s > 0), "{saved:?}");
}

/// What a caller is told of a node is true of the model as given.
fn told_the_truth(m: &ModelRepr, seen: &[CutNode], v: f64, what: &str) {
    let sign = sign(m);
    let room = |v: f64| 1e-6 * v.abs().max(1.0);
    let mut last = 0;
    for at in seen {
        assert!(at.nodes >= last, "{what}");
        last = at.nodes;
        assert_eq!(at.x.len(), m.n_vars);
        for (j, v) in m.variables.iter().enumerate() {
            assert!(v.lb[0] <= at.lower[j], "{what}: {at:?}");
            assert!(at.lower[j] <= at.x[j] && at.x[j] <= at.upper[j], "{what}");
            assert!(at.upper[j] <= v.ub[0], "{what}: {at:?}");
        }
        if let Some(b) = at.bound {
            assert!(sign * b <= sign * v + room(v), "{what}: {at:?}");
        }
        if let Some(b) = at.best {
            assert!(sign * b >= sign * v - room(v), "{what}: {at:?}");
        }
        if let (0, Some(b)) = (at.node, at.node_bound) {
            assert!(sign * b <= sign * v + room(v), "{what}: {at:?}");
        }
    }
}

/// The most that `x + y` can be where `x y (x + y) <= 2` in `[0, 3]`: it is met at an end.
fn most_of_two() -> f64 {
    3.0 + ((35.0f64 / 3.0).sqrt() - 3.0) / 2.0
}

/// `x y (x + y) <= 2` in `[0, 3]` for the neighbours in a ring of nine. `shift` writes every
/// other `x` as `shift - x'`.
fn hyperbolas(shift: Option<f64>) -> ModelRepr {
    let mut m = Model::new();
    let x: Vec<Expr> = (0..9)
        .map(|k| match shift.filter(|_| k % 2 == 1) {
            Some(s) => s - m.add_var(VarType::Continuous, s - 3.0, s).unwrap(),
            None => Expr::from(m.add_var(VarType::Continuous, 0.0, 3.0).unwrap()),
        })
        .collect();
    for k in 0..9 {
        let (a, b) = (x[k].clone(), x[(k + 1) % 9].clone());
        m.add_constraint(-INF, a.clone() * b.clone() * (a + b), 2.0)
            .unwrap();
    }
    let goal = (0..9)
        .map(|k| (1.0 + 0.1 * k as f64) * x[k].clone())
        .sum::<Expr>();
    m.set_objective(ObjectiveSense::Maximize, goal).unwrap();
    whole(&m)
}

/// `x + y <= ` [`most_of_two`] for the neighbours.
fn facets(shift: Option<f64>) -> Vec<Row> {
    let term = |k: usize| match shift.filter(|_| k % 2 == 1) {
        Some(s) => (-1.0, s),
        None => (1.0, 0.0),
    };
    (0..9)
        .map(|k| {
            let next = (k + 1) % 9;
            let ((a, p), (b, q)) = (term(k), term(next));
            Row {
                terms: vec![(k, a), (next, b)],
                lower: -INF,
                upper: most_of_two() - p - q,
            }
        })
        .collect()
}

#[test]
fn a_row_raises_the_bound_of_a_nonconvex_model() {
    for shift in [None, Some(7.0)] {
        let m = hyperbolas(shift);
        let plain = solve(&m, &opts()).unwrap();
        // One who has nothing to say changes nothing.
        let (same, report, seen) = cut(&m, &opts(), |_| Vec::new());
        assert!(report.asked > 10 && report.rows == 0, "{report:?}");
        let all = |s: &Solution| {
            (
                s.status,
                s.objective,
                s.bound,
                s.root_bound,
                s.nodes,
                s.x.clone(),
            )
        };
        assert_eq!(all(&plain), all(&same));
        told_the_truth(&m, &seen, plain.objective.unwrap(), "hyperbolas");

        let rows = facets(shift);
        let (found, report, seen) = cut(&m, &opts(), move |_| rows.clone());
        println!("{shift:?}: {plain:?}\n{found:?}\n{report:?}");
        assert_eq!(report.rows, 9, "a row is counted once");
        assert!(report.checks > 0 && report.unchecked == 0 && report.excluded.is_none());
        assert_eq!(found.status, SolveStatus::Optimal);
        let miss = (found.objective.unwrap() - plain.objective.unwrap()).abs();
        assert!(miss < 1e-5, "{found:?}");
        assert!(found.root_bound.unwrap() < plain.root_bound.unwrap() - 0.1);
        assert!(found.nodes < plain.nodes);
        told_the_truth(&m, &seen, plain.objective.unwrap(), "hyperbolas");
    }
}

#[test]
fn a_row_that_leaves_out_a_solution_ends_the_solve() {
    // Before and after a solution is known, and one of an integer model.
    let m = hyperbolas(None);
    let wrong = |upper| Row {
        terms: (0..9).map(|j| (j, 1.0)).collect(),
        lower: -INF,
        upper,
    };
    for after in [0, 4, 9] {
        let mut asked = 0;
        let (_, report, _) = cut(&m, &opts(), move |_| {
            asked += 1;
            (asked > after).then(|| wrong(6.0)).into_iter().collect()
        });
        let out = report.excluded.as_ref().expect("the best sum is over 12");
        assert_eq!(out.row, wrong(6.0));
        assert!(out.x.iter().sum::<f64>() > 6.0 && out.by > 0.1, "{out:?}");
        let mut check = PointCheck::new(&m).unwrap();
        assert!(check.check(&out.x).is_ok());
        assert_eq!(report.asked, after + 1, "nothing is asked any more");
    }
    let mut caught = 0;
    for (k, kind) in KINDS.into_iter().enumerate() {
        for seed in 1..=15 {
            let (m, all) = random(&mut Random(seed * 7919 + k as u64), kind, true);
            let truth = best(&m, &all, |_| true).unwrap();
            // Half of the choices of the integers are gone.
            let (found, report, _) = cut(&m, &opts(), |_| {
                let terms = vec![(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)];
                let row = |lower, upper| Row {
                    terms: terms.clone(),
                    lower,
                    upper,
                };
                vec![row(0.0, 1.0)]
            });
            let right = (found.objective).is_some_and(|v| (v - truth).abs() <= 1e-6 * truth.abs());
            let out = report.excluded.as_ref();
            assert!(right || out.is_some() || report.rows > 0, "{found:?}");
            if let Some(out) = out {
                let mut check = PointCheck::new(&m).unwrap();
                assert!(check.check(&out.x).is_ok());
                assert!(out.x[..4].iter().sum::<f64>() > 1.5);
                caught += 1;
            }
        }
    }
    println!("{caught} caught");
    assert!(caught > 5, "{caught}");
}

/// Ten or eleven 0/1 variables that are all alike.
fn alike(kind: Kind) -> (ModelRepr, Vec<Vec<f64>>) {
    let mut m = Model::new();
    let x: Vec<Var> = (0..11)
        .map(|_| m.add_var(VarType::Integer, 0.0, 1.0).unwrap())
        .collect();
    let all: Expr = x.iter().map(|&x| 1.0 * x).sum();
    m.add_constraint(-INF, 3.0 * all.clone(), 20.0).unwrap();
    let mut goal = -5.0 * all.clone();
    match kind {
        Kind::Linear => {}
        Kind::Quadratic => {
            for i in 0..11 {
                (0..i).for_each(|j| goal += 0.7 * x[i] * x[j]);
            }
        }
        Kind::Convex => goal += (all - 5.3).pow(2.0),
    }
    m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
    let m = whole(&m);
    let mut check = PointCheck::new(&m).unwrap();
    let points = (0..1 << 11).map(|k| (0..11).map(|i| f64::from(k >> i & 1)).collect());
    let points = points
        .filter(|x: &Vec<f64>| check.check(x).is_ok())
        .collect();
    (m, points)
}

#[test]
fn a_solution_is_what_the_caller_keeps() {
    let (mut refused, mut rows) = (0, 0);
    for (k, kind) in KINDS.into_iter().enumerate() {
        for seed in 1..=15 {
            // Of points that are all as good the solve has to leave the one that is kept: the
            // rows take the others without a word to the judge.
            let (m, all) = match seed % 3 {
                0 => alike(kind),
                _ => random(&mut Random(seed * 104_729 + k as u64), kind, false),
            };
            let n = m.n_vars.min(10) + usize::from(kind == Kind::Linear);
            let few = seed % 3 == 0;
            let keeps = move |x: &[f64]| rule(seed, &x[..n]) && !(few && x[0] + 2.0 * x[1] != 2.0);
            let truth = best(&m, &all, keeps).unwrap();
            // Rows that hold for the points that are kept, not for all of the model.
            let kept: Vec<_> = all.into_iter().filter(|x| keeps(x)).collect();
            let cutting = cut_at_nodes(&m, &opts(), move |at| {
                separates(&kept, &at.x).into_iter().collect()
            });
            let caller = Caller {
                judge: Box::new(move |_, x| match keeps(x) {
                    true => Verdict::Keep,
                    false => Verdict::Refuse,
                }),
                writes_rows: false,
                on_node: None,
            };
            let found = solve_judged(&m, &opts(), caller, |m, o| solve(m, o).map(Some));
            let (found, report) = (found.unwrap().unwrap(), cutting.report());
            let what = format!("{kind:?} {seed} {truth} {found:?} {report:?}");
            assert!(report.excluded.is_none(), "{what}");
            assert_eq!(found.solution.status, SolveStatus::Optimal, "{what}");
            let miss = (found.solution.objective.unwrap() - truth).abs();
            assert!(miss <= 1e-6 * truth.abs().max(1.0), "{what}");
            refused += found.refused;
            rows += report.rows;
        }
    }
    println!("{refused} refused, {rows} rows");
    assert!(refused > 100 && rows > 100, "{refused} {rows}");
}

#[test]
fn a_row_reaches_a_search_that_has_other_columns() {
    // The ring with `u = -2 x` for each of its variables, whose rows are written in `u`. The
    // search is of a model without half of the columns.
    let mut m = Model::new();
    let x: Vec<Var> = (0..9)
        .map(|_| m.add_var(VarType::Continuous, 0.0, 3.0).unwrap())
        .collect();
    let mut goal = Expr::from(0.0);
    for k in 0..9 {
        let u = m.add_var(VarType::Continuous, -INF, INF).unwrap();
        m.add_constraint(0.0, u + 2.0 * x[k], 0.0).unwrap();
        let (a, b) = (x[k], x[(k + 1) % 9]);
        m.add_constraint(-INF, a * b * (a + b), 2.0).unwrap();
        goal += (1.0 + 0.1 * k as f64) * x[k];
    }
    m.set_objective(ObjectiveSense::Maximize, goal).unwrap();
    let m = whole(&m);
    let plain = solve(&m, &opts()).unwrap();
    let (found, report, seen) = cut(&m, &opts(), |_| {
        let row = |k: usize| Row {
            terms: vec![(9 + k, 1.0), (9 + (k + 1) % 9, 1.0)],
            lower: -2.0 * most_of_two(),
            upper: INF,
        };
        (0..9).map(row).collect()
    });
    println!("{plain:?}\n{found:?}\n{report:?}");
    assert!(report.excluded.is_none() && report.checks > 0, "{report:?}");
    let miss = (found.objective.unwrap() - plain.objective.unwrap()).abs();
    assert!(miss < 1e-5, "{found:?}");
    assert!(found.root_bound.unwrap() < plain.root_bound.unwrap() - 1.0);
    told_the_truth(&m, &seen, plain.objective.unwrap(), "in other columns");
    assert!(seen.len() > 5);
    for at in &seen {
        for k in 0..9 {
            assert!((at.x[9 + k] + 2.0 * at.x[k]).abs() < 1e-6, "{at:?}");
            // An interval turns with the sign.
            assert!((at.lower[9 + k] + 2.0 * at.upper[k]).abs() < 1e-6, "{at:?}");
        }
    }
}

#[test]
fn a_search_in_logarithms_asks_nobody() {
    let mut m = Model::new();
    let [x, y] = [0; 2].map(|_| m.add_var(VarType::Continuous, 0.5, 9.0).unwrap());
    m.add_constraint(1.0, x * y, INF).unwrap();
    m.add_constraint(-INF, x * x * y / 4.0 + 1.0 / y, 3.0)
        .unwrap();
    m.set_objective(ObjectiveSense::Minimize, x * y * y + 1.0 / x)
        .unwrap();
    let mut own = opts();
    own.extra.log_space = true;
    // A row that would leave out every solution if it were taken.
    let wrong = |_: &CutNode| {
        let terms = vec![(0, 1.0)];
        vec![Row {
            terms,
            lower: -INF,
            upper: 0.6,
        }]
    };
    let (found, report, _) = cut(&whole(&m), &own, wrong);
    let plain = solve(&whole(&m), &own).unwrap();
    assert_eq!(report, CutReport::default(), "{found:?}");
    assert_eq!(found.objective, plain.objective);
}

#[test]
fn that_nothing_is_left_is_not_proved_by_rows_alone() {
    let (mut caught, mut confirmed) = (0, 0);
    for seed in 1..=12 {
        // Two equalities that a search has to look for a point of. `shift` leaves none, by the
        // parity of all of the coefficients.
        for shift in [0.0, 1.0] {
            let mut r = Random(seed * 6151);
            let mut m = Model::new();
            let x: Vec<Var> = (0..16)
                .map(|_| m.add_var(VarType::Integer, 0.0, 1.0).unwrap())
                .collect();
            let point: Vec<f64> = (0..16).map(|_| r.within(0, 1)).collect();
            for _ in 0..2 {
                let a: Vec<f64> = (0..16).map(|_| 2.0 * r.within(150, 1500)).collect();
                let side = a.iter().zip(&point).map(|(a, p)| a * p).sum::<f64>() + shift;
                let row: Expr = x.iter().zip(&a).map(|(&x, &a)| a * x).sum();
                m.add_constraint(side, row, side).unwrap();
            }
            let goal: Expr = x.iter().map(|&x| r.within(1, 9) * x).sum();
            m.set_objective(ObjectiveSense::Maximize, goal).unwrap();
            // More than there are.
            let (found, report, _) = cut(&whole(&m), &opts(), |_| {
                let terms = (0..16).map(|j| (j, 1.0)).collect();
                vec![Row {
                    terms,
                    lower: 17.0,
                    upper: INF,
                }]
            });
            let what = format!("{seed} {shift} {found:?} {report:?}");
            if shift == 1.0 {
                assert_eq!(found.status, SolveStatus::Infeasible, "{what}");
                assert!(report.unproved == 0, "{what}");
                confirmed += usize::from(report.proved > 0);
            } else if report.rows > 0 {
                assert!(report.excluded.is_some(), "{what}");
                caught += 1;
            }
        }
    }
    println!("{caught} caught, {confirmed} confirmed");
    assert!(caught > 5, "{caught}");
}

/// The crate looks for a point of a nonlinear model of integers beside the search. With wrong rows
/// the search can say that there is none, and this point shows that it is the rows that are wrong.
#[test]
fn a_point_from_beside_the_search_is_compared_with_the_rows() {
    let mut caught = 0;
    for seed in 1..=400 {
        let mut r = Random(seed * 4409);
        let mut m = Model::new();
        let x: Vec<Var> = (0..5)
            .map(|_| m.add_var(VarType::Integer, -1.0, 2.0).unwrap())
            .collect();
        for _ in 0..3 {
            let row: Expr = x.iter().map(|&x| r.within(-6, 11) * x).sum();
            m.add_constraint(-INF, row, r.within(4, 12)).unwrap();
        }
        let products = x.windows(2).map(|w| r.within(-5, 5) * w[0] * w[1]);
        let products: Expr = products.sum();
        let goal: Expr = x.iter().map(|&x| r.within(-15, 15) * x).sum();
        m.set_objective(ObjectiveSense::Minimize, goal + products)
            .unwrap();
        let rows: Vec<Row> = (0..3)
            .map(|_| {
                let side = r.within(4, 14);
                Row {
                    terms: (0..5).map(|j| (j, r.within(-3, 4))).collect(),
                    lower: side,
                    upper: side,
                }
            })
            .collect();
        // No time to look for a proof afterwards, which may find a point as well.
        let (found, report, _) =
            cut_within(Duration::ZERO, &whole(&m), &opts(), move |_| rows.clone());
        let what = format!("{seed} {found:?} {report:?}");
        if found.refuted.is_some() {
            assert!(report.excluded.is_some(), "{what}");
            caught += 1;
        }
    }
    println!("{caught} caught");
    assert!(caught > 2, "{caught}");
}

/// The box is the same with all signs changed, and so is the model: half of it would do. The
/// caller keeps the other half, and his rows say so before a point is refused.
#[test]
fn rows_for_what_is_kept_leave_the_other_half_of_a_box() {
    let mut told = 0;
    let n = 3;
    for of in 0..n {
        for side in [-1.0, 1.0] {
            let mut m = Model::new();
            let x: Vec<Var> = (0..n)
                .map(|_| m.add_var(VarType::Continuous, -2.0, 2.0).unwrap())
                .collect();
            let mut goal = Expr::from(0.0);
            for i in 0..n {
                for j in 0..i {
                    goal += (1.0 + 0.2 * (i * j) as f64) * x[i] * x[j];
                }
                goal -= 0.1 * (1.0 + i as f64) * x[i] * x[i];
            }
            m.add_constraint(1.0, x.iter().map(|x| *x * *x).sum::<Expr>(), 7.0)
                .unwrap();
            m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
            let m = whole(&m);
            let rows = move || -> Vec<Row> {
                let row = |j| Row {
                    terms: vec![(j, side)],
                    lower: 0.0,
                    upper: INF,
                };
                vec![row(of)]
            };
            let truth = {
                let mut full = m.clone();
                let row = &rows()[0];
                crate::verdict::write(&mut full, row);
                solve(&full, &opts()).unwrap()
            };
            let first = Arc::new(Mutex::new(None));
            let to = Arc::clone(&first);
            let cutting = cut_at_nodes(&m, &opts(), move |at| {
                to.lock().unwrap().get_or_insert_with(|| at.clone());
                rows()
            });
            let caller = Caller {
                judge: Box::new(move |_, x| match side * x[of] >= -1e-9 {
                    true => Verdict::Keep,
                    false => Verdict::Refuse,
                }),
                writes_rows: false,
                on_node: None,
            };
            let found = solve_judged(&m, &opts(), caller, |m, o| solve(m, o).map(Some));
            let found = found.unwrap().unwrap();
            let report = cutting.report();
            let what = format!("{of} {side} {:?} {found:?} {report:?}", truth.objective);
            assert_eq!(found.solution.status, SolveStatus::Optimal, "{what}");
            let miss = found.solution.objective.unwrap() - truth.objective.unwrap();
            assert!(miss.abs() < 1e-5, "{what}");
            told += report.rows;
            let first = first.lock().unwrap().take().unwrap();
            let both = |(l, u): (&f64, &f64)| *l < 0.0 && *u > 0.0;
            assert!(first.lower.iter().zip(&first.upper).all(both), "{first:?}");
        }
    }
    assert_eq!(told, 6);
}

/// A row that leaves out the optimum, where the search meets no solution that says so: it is
/// looked for after the search, and an answer that stands without the rows says that it does.
#[test]
fn a_wrong_row_that_no_search_met_is_found_after_it() {
    let (mut wrong, mut harmless, mut late) = (0, 0, 0);
    for (k, kind) in KINDS.into_iter().enumerate() {
        for seed in 1..=60 {
            let mut r = Random(seed * 7907 + k as u64);
            let (m, all) = random(&mut r, kind, seed % 2 == 0);
            let truth = best(&m, &all, |_| true).unwrap();
            // One without the best point, or with fewer of the others.
            let mut check = PointCheck::new(&m).unwrap();
            let is_best = |x: &&Vec<f64>| (check.check(x).unwrap().objective - truth).abs() < 1e-9;
            let top = all.iter().find(is_best).unwrap().clone();
            let terms: Vec<(usize, f64)> =
                (0..m.n_vars - 1).map(|j| (j, r.within(-3, 3))).collect();
            let at = |x: &[f64]| terms.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
            let upper = match seed % 3 {
                0 => all.iter().map(|x| at(x)).fold(-INF, f64::max) - 1.0,
                _ => at(&top) - 1.0,
            };
            let left = best(&m, &all, |x| at(x) <= upper);
            let row = Row {
                terms: terms.clone(),
                lower: -INF,
                upper,
            };
            let (found, report, seen) = cut(&m, &opts(), move |_| vec![row.clone()]);
            if seen.is_empty() {
                continue;
            }
            let what = format!("{kind:?} {seed} {truth} {left:?} {found:?} {report:?}");
            if let Some(out) = &report.excluded {
                assert!(PointCheck::new(&m).unwrap().check(&out.x).is_ok(), "{what}");
                assert!(at(&out.x) > upper, "{what}");
                wrong += 1;
                // Every solution before it kept the row.
                late += usize::from(report.checks > 1);
                continue;
            }
            let miss = found.objective.map_or(INF, |v| (v - truth).abs());
            assert!(miss <= 1e-6 * truth.abs().max(1.0), "{what}");
            assert_eq!(report.unproved, 0, "{what}");
            harmless += 1;
        }
    }
    println!("{wrong} refused, {late} of them late, {harmless} harmless");
    assert!(
        wrong > 30 && late > 5 && harmless > 5,
        "{wrong} {late} {harmless}"
    );
}

/// A nonconvex quadratic on a ball, with `x <= y` and `y <= x` as one row: `(x - y)^power <= 0`.
fn on_a_line(seed: u64, power: u32) -> ModelRepr {
    let mut r = Random(seed * 104_729);
    let mut m = Model::new();
    let x: Vec<Var> = (0..4)
        .map(|_| m.add_var(VarType::Continuous, -2.0, 2.0).unwrap())
        .collect();
    let mut goal = Expr::from(0.0);
    for i in 0..4 {
        for j in 0..i {
            goal += r.within(-9, 9) / 4.0 * x[i] * x[j];
        }
        goal += r.within(-9, 9) / 4.0 * x[i];
    }
    let off = x[0] - x[1];
    let square = off.clone() * off;
    let row = match power {
        2 => square,
        _ => square.clone() * square,
    };
    m.add_constraint(-INF, row, 0.0).unwrap();
    let ball: Expr = x.iter().map(|&x| x * x).sum();
    m.add_constraint(-INF, ball, 5.0).unwrap();
    m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
    whole(&m)
}

/// `(x - y)^m <= 0` is `x = y`, but a point within the tolerance has `x` and `y` further apart.
/// It does not show that `x <= y` is wrong, and that `x <= y - 0.2` is wrong is still seen.
#[test]
fn a_row_that_holds_is_not_refused_for_a_tolerance() {
    // Nobody can prove a row that is broken by less than the tolerance.
    let short = Duration::from_millis(500);
    let (mut compared, mut refused) = (0, 0);
    for seed in 1..=12 {
        for power in [2, 4] {
            for by in [0.0, 0.2] {
                let m = on_a_line(seed, power);
                let rows = move |_: &CutNode| -> Vec<Row> {
                    let row = |sign: f64| Row {
                        terms: vec![(0, sign), (1, -sign)],
                        lower: -INF,
                        upper: -by,
                    };
                    match by == 0.0 {
                        true => vec![row(1.0), row(-1.0)],
                        false => vec![row(1.0)],
                    }
                };
                let (found, report, _) = cut_within(short, &m, &opts(), rows);
                let what = format!("{seed} {power} {by} {found:?} {report:?}");
                if by == 0.0 {
                    assert!(report.excluded.is_none(), "{what}");
                    compared += report.checks;
                } else if report.rows > 0 {
                    assert!(report.excluded.is_some() || report.unproved > 0, "{what}");
                    refused += usize::from(report.excluded.is_some());
                }
            }
        }
    }
    println!("{compared} comparisons, {refused} refused");
    assert!(compared > 20 && refused > 10);
}

/// Someone who writes rows may solve models himself to find them, the one that is solved as
/// well, on the thread that asks him: that neither waits for the first solve nor asks him.
#[test]
fn he_who_writes_rows_may_solve_a_model_himself() {
    let (done, waits) = std::sync::mpsc::channel();
    let all = move || {
        let r = &mut Random(9);
        // One of each kind where he is asked.
        let mut some = |kind| loop {
            let (m, all) = random(r, kind, false);
            let (found, report, _) = cut(&m, &opts(), |_| Vec::new());
            if report.asked > 0 {
                return (m, all, found.objective.unwrap());
            }
        };
        let models = KINDS.map(&mut some);
        for (m, all, value) in models.clone() {
            let (his, points) = (models.clone(), all);
            let (found, report, seen) = cut(&m, &opts(), move |at| {
                for (m, _, value) in &his {
                    let own = solve(m, &opts()).unwrap();
                    assert!((own.objective.unwrap() - value).abs() < 1e-5, "{own:?}");
                    // It counts as a part of a linear search on this thread, which asks nobody.
                    let (own, report, seen) = cut(m, &opts(), |_| Vec::new());
                    assert!((own.objective.unwrap() - value).abs() < 1e-5, "{own:?}");
                    assert_eq!(report.asked, seen.len());
                }
                separates(&points, &at.x).into_iter().collect()
            });
            assert!(report.asked == seen.len() && report.rows > 0, "{report:?}");
            assert!(report.excluded.is_none(), "{report:?}");
            assert!((found.objective.unwrap() - value).abs() < 1e-5, "{found:?}");
            done.send(report.asked).unwrap();
        }
    };
    if !threads_available() {
        // Without threads a caller from Python is asked like this too. Here a hang is a hang.
        return all();
    }
    let solves = std::thread::spawn(all);
    let limit = Duration::from_secs(120);
    let asked: Vec<usize> = (0..3)
        .map_while(|_| waits.recv_timeout(limit).ok())
        .collect();
    println!("{asked:?} asked");
    assert_eq!(asked.len(), 3, "it hangs or failed after {asked:?}");
    solves.join().unwrap();
}

/// A row that a search was given stays unproved when it is not kept any more.
#[test]
fn a_row_that_is_forgotten_is_not_proved() {
    let m = hyperbolas(None);
    let rounds = || {
        let mut round = 0;
        move |_: &CutNode| {
            round += 1;
            let loose = |k| Row {
                terms: vec![(0, 1.0)],
                lower: -INF,
                upper: 4.0 + f64::from(k),
            };
            match round {
                1 => facets(None),
                2 => (0..20_001).map(loose).collect(),
                _ => Vec::new(),
            }
        }
    };
    // Nobody looks for a solution that breaks one.
    let cutting = cut_at_nodes(&m, &opts(), rounds());
    let by = |opts: &SolveOptions| solve(&m, opts).map(Some);
    let found = cutting.solve(&opts(), |s| s, by, |_, _| None).unwrap();
    let report = cutting.report();
    drop(cutting);
    assert_eq!(found.unwrap().status, SolveStatus::Optimal);
    assert_eq!((report.rows, report.proved), (9 + 20_001, 0));
    assert_eq!(report.unproved, 9);
    // That there is no better solution at all proves them as well.
    let (_, report, _) = cut(&m, &opts(), rounds());
    assert_eq!(report.unproved, 0, "{report:?}");
}

/// With `deterministic` a slow machine proves the same rows as a fast one (#2610). The least look
/// is short here, so that it is what ends the look at some models.
#[test]
fn a_slow_clock_leaves_the_look_at_the_rows_as_it_was() {
    type Write = Arc<dyn Fn(&CutNode) -> Vec<Row> + Send + Sync>;
    let mut models: Vec<(String, ModelRepr, Write)> = Vec::new();
    models.push((
        "hyperbolas".into(),
        hyperbolas(None),
        Arc::new(|_| facets(None)),
    ));
    for (k, kind) in KINDS.into_iter().enumerate() {
        for seed in 1..=4 {
            let (m, all) = random(&mut Random(seed * 7919 + k as u64), kind, true);
            let write = move |at: &CutNode| separates(&all, &at.x).into_iter().collect();
            models.push((format!("{kind:?} {seed}"), m, Arc::new(write)));
        }
    }
    let row = |sign: f64| Row {
        terms: vec![(0, sign), (1, -sign)],
        lower: -INF,
        upper: 0.0,
    };
    for seed in 1..=3 {
        let write = move |_: &CutNode| vec![row(1.0), row(-1.0)];
        models.push((format!("line {seed}"), on_a_line(seed, 2), Arc::new(write)));
    }
    let run = |m: &ModelRepr, write: &Write, slower: f64| {
        let own = SolveOptions {
            deterministic: true,
            time_limit: None,
            ..opts()
        };
        let write = Arc::clone(write);
        let _slow = discopt_core::clock::hasten(slower);
        let (found, report, _) =
            cut_within(Duration::from_millis(50), m, &own, move |at| write(at));
        let bits = |v: Option<f64>| v.map(f64::to_bits);
        let (value, bound) = (bits(found.objective), bits(found.bound));
        (found.status, found.nodes, value, bound, report)
    };
    let (mut proved, mut unproved) = (0, 0);
    for (what, m, write) in &models {
        let fast = run(m, write, 1.0);
        assert_eq!(run(m, write, 100.0), fast, "{what}");
        proved += fast.4.proved;
        unproved += fast.4.unproved;
    }
    println!("{proved} rows proved, {unproved} not");
    assert!(proved > 20 && unproved > 0);
}
