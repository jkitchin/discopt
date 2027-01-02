//! Bounds from relaxations against enumeration, known values and points of the model.

use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::{Binary, Continuous};
use discopt_solver::{Expr, Model, Outcome, RelaxationOptions, SolveStatus, Var};

const INF: f64 = f64::INFINITY;

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn whole(&mut self, lo: i32, hi: i32) -> f64 {
        f64::from(lo) + (self.unit() * f64::from(hi - lo + 1)).floor()
    }
}

fn kinds() -> [RelaxationOptions; 4] {
    let linear = RelaxationOptions {
        rounds: 4,
        ..RelaxationOptions::linear()
    };
    [
        RelaxationOptions::default(),
        RelaxationOptions {
            products: true,
            cycles: true,
            rounds: 4,
            ..RelaxationOptions::default()
        },
        linear,
        RelaxationOptions {
            products: false,
            cycles: false,
            squares: false,
            ..linear
        },
    ]
}

/// `out` claims nothing that the least value `best` contradicts.
fn sound(out: &Outcome, best: Option<f64>, sign: f64) {
    let Some(best) = best else {
        assert!(out.objective.is_none());
        return;
    };
    assert_ne!(out.status, SolveStatus::Infeasible);
    let tol = 1e-5 * (1.0 + best.abs());
    if let Some(b) = out.bound {
        assert!(sign * b <= sign * best + tol, "bound {b}, best {best}");
    }
    if let Some(v) = out.objective {
        assert!(sign * v >= sign * best - tol, "point {v}, best {best}");
    }
    if out.status == SolveStatus::Optimal {
        let v = out.objective.unwrap();
        assert!((v - best).abs() <= 2e-4 * (1.0 + best.abs()), "{v} {best}");
    }
}

fn hyperbola(unit: f64, radius: f64) -> Model {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -4.0 * unit, 4.0 * unit).unwrap();
    let y = m.add_var(Continuous, -4.0 * unit, 4.0 * unit).unwrap();
    m.add_constraint(unit * unit, x * y, unit * unit).unwrap();
    m.add_constraint(-INF, x * x + y * y, radius * unit * unit)
        .unwrap();
    m.set_objective(Minimize, (x * x + y * y) * (1.0 / (unit * unit)))
        .unwrap();
    m
}

#[test]
fn a_hyperbola_is_settled_in_any_unit() {
    for unit in [1.0, 1e3, 1e-3] {
        let s = hyperbola(unit, 9.0)
            .solve_relaxation(&RelaxationOptions::default())
            .unwrap();
        assert_eq!(s.status, SolveStatus::Optimal, "{unit}");
        assert!((s.objective.unwrap() - 2.0).abs() < 1e-4);
        assert!(s.bound.unwrap() <= 2.0 + 1e-6);
    }
}

/// Nowhere is `x^2 + y^2` below 2; at 2 less what a point is accepted with there still is one.
#[test]
fn an_empty_model_is_proved_so_and_a_touching_one_is_not() {
    let how = RelaxationOptions::default();
    let s = hyperbola(1.0, 1.9).solve_relaxation(&how).unwrap();
    assert_eq!(s.status, SolveStatus::Infeasible);
    for less in [0.0, 1e-9, 1e-7, 1e-6] {
        let s = hyperbola(1.0, 2.0 - less).solve_relaxation(&how).unwrap();
        assert_ne!(s.status, SolveStatus::Infeasible, "{less}");
    }
}

/// Two equalities that no point keeps exactly and many keep as well as any solver asks: a
/// proof about the first would contradict the second.
#[test]
fn rows_that_only_just_fit_claim_nothing_wrong() {
    let mut compared = 0;
    for off in [1e-12, 1e-10, 1e-8] {
        for how in kinds() {
            let mut m = Model::new();
            let x = m.add_var(Continuous, 0.5, 2.0).unwrap();
            let y = m.add_var(Continuous, 0.5, 2.0).unwrap();
            m.add_constraint(1.0, x * y, 1.0).unwrap();
            let again = 3.0 * (x * y) + x * x - x * x;
            m.add_constraint(3.0 + off, again, 3.0 + off).unwrap();
            m.set_objective(Minimize, x * x + y).unwrap();
            // x^2 + 1/x is least at x^3 = 1/2.
            let best = 1.5 * 2f64.cbrt();
            let s = m.solve_relaxation(&how).unwrap();
            assert_ne!(s.status, SolveStatus::Infeasible, "{off} {how:?}");
            if let Some(b) = s.bound {
                assert!(b <= best + 1e-3, "{off} {how:?}: {b}");
                compared += 1;
            }
        }
    }
    assert!(compared >= 6, "{compared}");
}

/// A network of voltages: the relaxation is tight on it, and no row or product is convex.
#[test]
fn a_chain_of_products_is_settled() {
    let n = 12;
    let mut m = Model::new();
    let v: Vec<(Var, Var)> = (0..n)
        .map(|_| {
            let mut one = || m.add_var(Continuous, -1.1, 1.1).unwrap();
            (one(), one())
        })
        .collect();
    let mut cost = Expr::from(0.0);
    for (k, &(e, f)) in v.iter().enumerate() {
        m.add_constraint(0.81, e * e + f * f, 1.21).unwrap();
        if k > 0 {
            let (a, b) = v[k - 1];
            // Power along the line, and what is lost on it.
            m.add_constraint(0.02, b * e - a * f, INF).unwrap();
            cost = cost + e * e + f * f + a * a + b * b - 2.0 * (e * a) - 2.0 * (f * b);
        }
    }
    m.set_objective(Minimize, cost).unwrap();
    let s = m.solve_relaxation(&RelaxationOptions::default()).unwrap();
    assert_eq!(
        s.status,
        SolveStatus::Optimal,
        "{:?} {:?}",
        s.objective,
        s.bound
    );
    assert!(s.objective.unwrap() > 0.0);
}

/// A gap that the relaxation has: `-(xy + yz + zx)` over the signs is at least -1 where the
/// product of the signs says so, and -1.5 with matrices.
#[test]
fn a_gap_stays_a_gap() {
    let mut m = Model::new();
    let x: Vec<Var> = (0..3)
        .map(|_| m.add_var(Continuous, -1.0, 1.0).unwrap())
        .collect();
    for v in &x {
        m.add_constraint(1.0, *v * *v, 1.0).unwrap();
    }
    m.set_objective(Minimize, x[0] * x[1] + x[1] * x[2] + x[0] * x[2])
        .unwrap();
    let s = m.solve_relaxation(&RelaxationOptions::default()).unwrap();
    assert_eq!(s.status, SolveStatus::Unresolved);
    let b = s.bound.unwrap();
    assert!(b <= -1.5 && b > -1.502, "{b}");
    m.set_option("relaxation", "shor").unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!((s.objective.unwrap() + 1.0).abs() < 1e-5);
}

/// Quadratic models with a known point, against many points that keep the rows.
#[test]
fn no_point_beats_a_bound() {
    let mut rng = Rng(91);
    let (mut bounds, mut points, mut settled) = (0, 0, 0);
    for case in 0..12 {
        let n = 2 + case % 4;
        let sense = if case % 2 == 0 { Minimize } else { Maximize };
        let sign = if case % 2 == 0 { 1.0 } else { -1.0 };
        let mut m = Model::new();
        let x: Vec<Var> = (0..n)
            .map(|_| m.add_var(Continuous, -2.0, 3.0).unwrap())
            .collect();
        // Coefficients by body: the objective, then the rows.
        let mut bodies = Vec::new();
        for _ in 0..3 {
            let mut c = vec![0.0; n * n + n];
            for c in &mut c {
                if rng.unit() < 0.6 {
                    *c = rng.whole(-3, 3);
                }
            }
            bodies.push(c);
        }
        let value = |c: &[f64], p: &[f64]| -> f64 {
            let q: f64 = (0..n * n).map(|k| c[k] * p[k / n] * p[k % n]).sum();
            q + (0..n).map(|j| c[n * n + j] * p[j]).sum::<f64>()
        };
        let write = |c: &[f64]| {
            let mut e = Expr::from(0.0);
            for k in 0..n * n {
                e = e + c[k] * (x[k / n] * x[k % n]);
            }
            for j in 0..n {
                e = e + c[n * n + j] * x[j];
            }
            e
        };
        let inside: Vec<f64> = (0..n).map(|_| -2.0 + 5.0 * rng.unit()).collect();
        let sides: Vec<f64> = (bodies[1..].iter())
            .map(|c| value(c, &inside) + 0.5)
            .collect();
        for (c, s) in bodies[1..].iter().zip(&sides) {
            m.add_constraint(-INF, write(c), *s).unwrap();
        }
        m.set_objective(sense, write(&bodies[0])).unwrap();
        let mut best = sign * value(&bodies[0], &inside);
        for _ in 0..1500 {
            let p: Vec<f64> = (0..n).map(|_| -2.0 + 5.0 * rng.unit()).collect();
            if (bodies[1..].iter().zip(&sides)).all(|(c, s)| value(c, &p) <= *s) {
                best = best.min(sign * value(&bodies[0], &p));
                points += 1;
            }
        }
        for how in kinds() {
            let s = m.solve_relaxation(&how).unwrap();
            assert_ne!(s.status, SolveStatus::Infeasible);
            if let Some(b) = s.bound {
                assert!(sign * b <= best + 1e-9, "{case} {how:?}: {b} {best}");
                bounds += 1;
            }
            settled += usize::from(s.status == SolveStatus::Optimal);
        }
    }
    assert!(bounds >= 40, "{bounds}");
    assert!(points > 1000 && settled >= 5, "{points} {settled}");
}

/// 0/1 programs with quadratic objectives, among them some that nothing satisfies.
#[test]
fn binary_models_against_enumeration() {
    let mut rng = Rng(17);
    let (mut bounds, mut settled, mut empty) = (0, 0, 0);
    for case in 0..10 {
        let n = 5 + case % 3;
        let sense = if case % 2 == 0 { Minimize } else { Maximize };
        let sign = if case % 2 == 0 { 1.0 } else { -1.0 };
        let mut m = Model::new();
        let x: Vec<Var> = (0..n)
            .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
            .collect();
        let mut q = vec![0.0; n * n];
        let mut cost = Expr::from(0.0);
        for i in 0..n {
            for j in i..n {
                if rng.unit() < 0.7 {
                    q[i * n + j] = rng.whole(-5, 5);
                    cost = cost + q[i * n + j] * (x[i] * x[j]);
                }
            }
        }
        m.set_objective(sense, cost).unwrap();
        let count = if case % 5 == 4 { 0.5 } else { 2.0 };
        let sum = |k: usize| (0..n).step_by(k).fold(Expr::from(0.0), |s, j| s + x[j]);
        m.add_constraint(count, sum(1), count).unwrap();
        m.add_constraint(-INF, sum(2), 1.0).unwrap();
        let mut best: Option<f64> = None;
        for s in 0..1u32 << n {
            let on = |j: usize| f64::from(s >> j & 1);
            let half: f64 = (0..n).step_by(2).map(on).sum();
            if f64::from(s.count_ones()) != count || half > 1.0 {
                continue;
            }
            let v: f64 = (0..n * n).map(|k| q[k] * on(k / n) * on(k % n)).sum();
            best = Some(best.map_or(v, |b| if sign * v < sign * b { v } else { b }));
        }
        empty += usize::from(best.is_none());
        for how in kinds() {
            let s = m.solve_relaxation(&how).unwrap();
            sound(&s, best, sign);
            bounds += usize::from(s.bound.is_some());
            settled += usize::from(s.status == SolveStatus::Optimal);
        }
        m.set_option("keep_search", 0).unwrap();
        for first in ["shor", "linear", "cycles", "off"] {
            m.set_option("relaxation", first).unwrap();
            let s = m.solve().unwrap();
            let want = best.map_or(SolveStatus::Infeasible, |_| SolveStatus::Optimal);
            assert_eq!(s.status, want, "{case} {first}");
            sound(&s, best, sign);
        }
    }
    assert!(bounds >= 25 && settled >= 8, "{bounds} {settled}");
    assert!(empty >= 2, "{empty}");
}

/// Assignment of three to three places: the products of the rows close what the bounds of
/// the products leave open.
#[test]
fn row_products_raise_the_bound_of_an_assignment() {
    let mut rng = Rng(5);
    let n = 3;
    let (mut raised, mut compared) = (0, 0);
    for _ in 0..4 {
        let mut m = Model::new();
        let x: Vec<Var> = (0..n * n)
            .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
            .collect();
        let flow: Vec<f64> = (0..n * n).map(|_| rng.whole(1, 9)).collect();
        let far: Vec<f64> = (0..n * n).map(|_| rng.whole(1, 9)).collect();
        let mut cost = Expr::from(0.0);
        for i in 0..n {
            let row = |f: &dyn Fn(usize) -> usize| (0..n).fold(Expr::from(0.0), |s, k| s + x[f(k)]);
            m.add_constraint(1.0, row(&|k| i * n + k), 1.0).unwrap();
            m.add_constraint(1.0, row(&|k| k * n + i), 1.0).unwrap();
            for j in (0..n).filter(|j| *j != i) {
                for (k, l) in (0..n * n).map(|p| (p / n, p % n)).filter(|p| p.0 != p.1) {
                    cost = cost + flow[i * n + j] * far[k * n + l] * (x[i * n + k] * x[j * n + l]);
                }
            }
        }
        m.set_objective(Minimize, cost).unwrap();
        let mut best = INF;
        for p in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let v: f64 = (0..n * n)
                .filter(|k| k / n != k % n)
                .map(|k| flow[k] * far[p[k / n] * n + p[k % n]])
                .sum();
            best = best.min(v);
        }
        let [.., with, without] = kinds().map(|how| {
            let s = m.solve_relaxation(&how).unwrap();
            sound(&s, Some(best), 1.0);
            s.bound.unwrap_or(-INF)
        });
        compared += 1;
        raised += usize::from(with > without + 0.5 * (best - without));
    }
    assert_eq!((raised, compared), (4, 4));
}

/// The frustrated triangle: envelopes allow every pair to differ, a cycle row two of them.
#[test]
fn a_cycle_row_closes_a_triangle() {
    let mut m = Model::new();
    let x: Vec<Var> = (0..3)
        .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
        .collect();
    let mut cut = Expr::from(0.0);
    for (i, j) in [(0, 1), (1, 2), (0, 2)] {
        cut = cut + x[i] + x[j] - 2.0 * (x[i] * x[j]);
    }
    m.set_objective(Maximize, cut).unwrap();
    let mut how = RelaxationOptions {
        products: false,
        squares: false,
        cycles: false,
        ..RelaxationOptions::linear()
    };
    let without = m.solve_relaxation(&how).unwrap();
    assert!((without.bound.unwrap() - 3.0).abs() < 1e-4);
    how.cycles = true;
    let with = m.solve_relaxation(&how).unwrap();
    assert_eq!(with.status, SolveStatus::Optimal);
    assert!((with.bound.unwrap() - 2.0).abs() < 1e-3);
}

/// Rows and objectives that are not quadratic count with their tangents.
#[test]
fn convex_functions_beside_nonconvex_rows() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.1, 3.0).unwrap();
    let y = m.add_var(Continuous, 0.1, 3.0).unwrap();
    // Not convex on either side, and it decides the solution: no tangent, so it counts for
    // nothing and leaves a gap.
    m.add_constraint(8.0, x * y * y, INF).unwrap();
    m.set_objective(Minimize, x.exp() + y.exp()).unwrap();
    let s = m.solve_relaxation(&RelaxationOptions::default()).unwrap();
    assert_eq!(s.status, SolveStatus::Unresolved);
    assert!(s.bound.unwrap() < s.objective.unwrap() - 1.0);

    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.1, 3.0).unwrap();
    let y = m.add_var(Continuous, 0.1, 3.0).unwrap();
    // The first row holds with room to spare, and is not convex.
    m.add_constraint(-INF, x * y * y - x.log(), 40.0).unwrap();
    m.add_constraint(2.0, x + y, INF).unwrap();
    m.set_objective(Minimize, x.exp() + y.exp()).unwrap();
    let s = m.solve_relaxation(&RelaxationOptions::default()).unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!((s.objective.unwrap() - 2.0 * 1f64.exp()).abs() < 1e-4);
    assert!(s.bound.unwrap() <= 2.0 * 1f64.exp() + 1e-7);
}

#[test]
fn the_option_takes_its_names_only() {
    let mut m = Model::new();
    for name in ["off", "shor", "linear", "cycles"] {
        m.set_option("relaxation", name).unwrap();
    }
    assert!(m.set_option("relaxation", "tight").is_err());
    assert!(m.set_option("relaxation", 1.0).is_err());
}

/// MINLPLib's `wallfix`: six equations over variables without an upper end, which the root's
/// linear programs give all of them. The dual of each was off in its last bits where rows cancel,
/// so none proved its end, and the bound stood at 0 for as long as the solve had.
#[test]
fn an_end_whose_rows_cancel_is_found_at_the_root() {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../python/tests/data/minlplib_nl/wallfix.nl"
    );
    let mut m = discopt_solver::ModelFile::read(file).unwrap().model;
    m.set_option("max_nodes", 200).unwrap();
    let out = m.solve().unwrap();
    assert_eq!(out.status, SolveStatus::Optimal);
    assert!(out.nodes < 20, "{}", out.nodes);
    let (value, bound) = (out.objective.unwrap(), out.bound.unwrap());
    assert!((value - 1.0000046575934).abs() < 1e-8, "{value}");
    assert!(bound <= value && value - bound < 1e-6, "{bound}");
}

/// `sqrt(x^2 + 1) + x <= 3` holds for every `x` below 4/3, and that it does for all large `-x`
/// takes more than the order of its terms, which cancel: [`SolveStatus::Unbounded`] is not proved.
fn is_no_help(m: &mut Model, x: discopt_solver::Var) {
    let row = (x.pow(2.0) + 1.0).sqrt() + x;
    m.add_constraint(-INF, row, 3.0).unwrap();
}

/// `min x - z^2` with `z x <= 3` and `x` free goes down without end. The search held a point
/// worth -1e20 after a few nodes and went on for as long as it had, though no number past 1e20
/// is a bound to its linear programs. A finite side as far out as 9.9e19 still has its bound.
#[test]
fn a_search_ends_where_no_bound_can_follow_its_point() {
    let solve = |low: f64, proven: bool| {
        let mut m = Model::new();
        let x = m.add_var(Continuous, low, INF).unwrap();
        let z = m.add_var(Continuous, -2.0, 2.0).unwrap();
        m.add_constraint(-INF, z * x, 3.0).unwrap();
        m.set_objective(Minimize, x - z * z).unwrap();
        if !proven {
            is_no_help(&mut m, x);
        }
        m.set_option("max_nodes", 50_000).unwrap();
        m.solve().unwrap()
    };
    let out = solve(-INF, true);
    assert_eq!(out.status, SolveStatus::Unbounded);
    assert!(out.objective.is_some() && out.bound.is_none());
    let out = solve(-INF, false);
    assert_eq!(out.status, SolveStatus::Unresolved);
    assert!(out.objective.unwrap() <= -1e19 && out.bound.is_none());
    assert!(out.nodes < 1000, "{}", out.nodes);
    let out = solve(-9.9e19, true);
    assert_eq!(out.status, SolveStatus::Optimal);
    assert!((out.bound.unwrap() / -9.9e19 - 1.0).abs() < 1e-6);
}

/// `min x` with `0.2 x^4 >= 1` has no least value. A row of the linear program that holds `x`
/// with a coefficient of 1e-6 had its slack capped at `1e-6 * 1e20`, the marker of an open
/// side read as a number, and -1e14 was the proven optimum.
#[test]
fn an_open_side_scaled_by_a_small_coefficient_is_still_open() {
    let cases = [(1.0, false), (1.0, true), (-3.0, true)];
    for ((least, curved), proven) in cases.into_iter().flat_map(|c| [(c, true), (c, false)]) {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -INF, INF).unwrap();
        let y = m.add_var(Continuous, -INF, INF).unwrap();
        m.add_constraint(least, 0.2 * x.pow(4.0), INF).unwrap();
        let bowl = if curved { 1.0 } else { 0.0 };
        m.set_objective(Minimize, x + bowl * y.pow(2.0)).unwrap();
        if !proven {
            is_no_help(&mut m, x);
        }
        m.set_option("max_nodes", 2_000).unwrap();
        let out = m.solve().unwrap();
        if proven {
            assert_eq!(out.status, SolveStatus::Unbounded, "{out:?}");
            assert!(out.objective.is_some() && out.bound.is_none());
            continue;
        }
        assert_eq!(out.status, SolveStatus::Unresolved, "{out:?}");
        assert!(out.objective.unwrap() < -1e18 && out.bound.is_none());
    }
}

/// No tangent holds over a column without sides unless its slope is exact: this bowl ran to the
/// limit. The points as good as the first one have a box, and in it there are tangents.
#[test]
fn a_convex_model_without_bounds_is_settled_at_the_root() {
    for far in [0.0, 1e3, -1e5] {
        let mut m = Model::new();
        let b = m.add_var(Binary, 0.0, 1.0).unwrap();
        let x = m.add_var(Continuous, -INF, INF).unwrap();
        let bowl = 0.3 * (x - b - far).pow(2.0) - 0.52 * (x - far);
        m.set_objective(Minimize, bowl).unwrap();
        m.set_option("max_nodes", 2_000).unwrap();
        let out = m.solve().unwrap();
        assert_eq!(out.status, SolveStatus::Optimal, "{far}: {out:?}");
        assert!((out.objective.unwrap() + 0.52 + 0.52 * 0.52 / 1.2).abs() < 1e-4);
        assert!(out.nodes <= 10, "{far}: {}", out.nodes);
    }
}
