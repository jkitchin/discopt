//! The methods of [`Extra`](discopt_core::bnb::spatial_solve::Extra) against answers found
//! another way: a list of integer points, a grid, or the plain search.

use crate::{Expr, Model, SolveStatus, Var};
use discopt_core::bnb::convex_solve::is_convex_with;
use discopt_core::bnb::pattern_bounds::{self, PatternBounds};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{Extra, SolveOptions};
use discopt_core::expr::{ModelRepr, ObjectiveSense, VarType};
use discopt_core::presolve::fbbt::fbbt;
use std::sync::{Arc, Mutex};
use VarType::{Continuous, Integer};

const INF: f64 = f64::INFINITY;

struct Rng(u64);

impl Rng {
    fn int(&mut self, lo: i64, hi: i64) -> f64 {
        self.0 = (self.0.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (lo + ((self.0 >> 33) % (hi - lo + 1) as u64) as i64) as f64
    }
    fn unit(&mut self) -> f64 {
        self.int(0, 1 << 30) / f64::from(1 << 30)
    }
}

fn repr(m: &Model) -> ModelRepr {
    crate::kept::Kept::of(m, None).split().0
}

fn bounds(m: &Model) -> PatternBounds {
    pattern_bounds::tighten(&repr(m), &[], None)
        .unwrap()
        .unwrap()
}

fn vars<const N: usize>(m: &mut Model, kind: VarType, low: f64, high: f64) -> [Var; N] {
    std::array::from_fn(|_| m.add_var(kind, low, high).unwrap())
}

fn sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
    terms.into_iter().fold(Expr::from(0.0), |a, b| a + b)
}

/// Every point of `points` that the model accepts lies in the bounds; how many there were.
fn keeps(m: &Model, b: &PatternBounds, points: impl Iterator<Item = Vec<f64>>) -> usize {
    let own = repr(m);
    let mut check = PointCheck::new(&own).unwrap();
    let mut kept = 0;
    for x in points {
        if check.check(&x).is_err() {
            continue;
        }
        assert!(!b.empty, "{x:?} is a point");
        for (j, v) in x.iter().enumerate() {
            let room = 1e-9 * v.abs().max(1.0);
            assert!(
                b.lo[j] - room <= *v && *v <= b.hi[j] + room,
                "{x:?} {j} {b:?}"
            );
        }
        kept += 1;
    }
    kept
}

/// Widths of the box that propagation alone leaves.
fn plain(m: &Model) -> Vec<f64> {
    let tight = fbbt(&repr(m), 20, 1e-8);
    tight.iter().map(|t| t.hi - t.lo).collect()
}

/// Rows with random quadratics, coupled or not, integer or not, against all of a lattice
/// (integers) or many random points.
#[test]
fn whole_rows_lose_no_point() {
    let mut r = Rng(11);
    let (mut kept, mut empty, mut better) = (0, 0, 0);
    for case in 0..160 {
        let whole = case % 2 == 0;
        let coupled = case % 4 < 2;
        let kind = if whole { Integer } else { Continuous };
        let mut m = Model::new();
        let x: [Var; 3] = vars(&mut m, kind, -6.0, 6.0);
        // `B'B + D` is definite; a negative square now and then.
        let b: Vec<f64> = (0..9).map(|_| r.int(-2, 2)).collect();
        let mut body = sum((0..3).map(|i| {
            let line = sum((0..3).map(|j| b[3 * i + j] * x[j]));
            if coupled {
                line.pow(2.0) + r.int(1, 3) * x[i].pow(2.0)
            } else {
                r.int(-1, 4) * x[i].pow(2.0)
            }
        }));
        body = body + sum(x.map(|x| 0.5 * r.int(-9, 9) * x));
        if case % 5 == 0 {
            body = body + 0.5 * (x[0] + 0.0).sin();
        }
        let side = 0.25 * r.int(-40, 60);
        match case % 3 {
            0 => m.add_constraint(side, body, side + 2.0).unwrap(),
            _ => m.add_constraint(-INF, body, side).unwrap(),
        };
        let found = bounds(&m);
        let old = plain(&m);
        if found.empty {
            empty += 1;
        } else {
            let gain = |j: usize| found.hi[j] - found.lo[j] < old[j] - 1e-3;
            better += usize::from((0..3).any(gain));
        }
        let points: Vec<Vec<f64>> = if whole {
            (0..13 * 13 * 13)
                .map(|k| {
                    [k % 13, k / 13 % 13, k / 169]
                        .map(|v| f64::from(v) - 6.0)
                        .to_vec()
                })
                .collect()
        } else {
            (0..4000)
                .map(|_| (0..3).map(|_| 12.0 * r.unit() - 6.0).collect())
                .collect()
        };
        kept += keeps(&m, &found, points.into_iter());
    }
    assert!(
        kept > 10_000 && empty > 10 && better > 60,
        "{kept} {empty} {better}"
    );
}

/// The box of an ellipse is its exact extent: `x^2 + x y + y^2 <= 3` reaches 2.
#[test]
fn an_ellipse_has_a_box() {
    let mut m = Model::new();
    let [x, y] = vars(&mut m, Continuous, -INF, INF);
    m.add_constraint(-INF, x.pow(2.0) + x * y + y.pow(2.0), 3.0)
        .unwrap();
    let b = bounds(&m);
    for j in 0..2 {
        assert!(
            (b.lo[j] + 2.0).abs() < 1e-5 && (b.hi[j] - 2.0).abs() < 1e-5,
            "{b:?}"
        );
        assert!(b.lo[j] <= -2.0 && b.hi[j] >= 2.0);
    }
    // Not definite: `(x + y)^2 <= 3` bounds neither.
    let mut m = Model::new();
    let [x, y] = vars(&mut m, Continuous, -INF, INF);
    m.add_constraint(-INF, x.pow(2.0) + 2.0 * x * y + y.pow(2.0), 3.0)
        .unwrap();
    assert!(bounds(&m).hi.iter().all(|v| *v == INF));
}

/// No integer point in a ball, as in the `ball_mk4` models: every `x_i (x_i - 1)` is at least 0
/// over the integers, and -1/4 between them.
#[test]
fn a_ball_without_an_integer_is_empty() {
    for (side, empty) in [(-0.5, true), (0.0, false)] {
        let mut m = Model::new();
        let x: [Var; 10] = vars(&mut m, Integer, -5.0, 5.0);
        let body = sum(x.map(|x| x.pow(2.0) - x));
        m.add_constraint(-INF, body, side).unwrap();
        let b = bounds(&m);
        assert_eq!(b.empty, empty);
        assert!(empty || (b.lo[3], b.hi[3]) == (0.0, 1.0), "{b:?}");
        m.set_option("pattern_bounds", 1.0).unwrap();
        m.set_objective(ObjectiveSense::Maximize, sum(x.map(Expr::from)))
            .unwrap();
        let s = m.solve().unwrap();
        assert_eq!(
            s.objective.map(f64::round),
            (!empty).then_some(10.0),
            "{s:?}"
        );
    }
}

/// `x^3 - y x + 1 = 0` with a bounded `y` bounds a free `x`, and a sum of its values does.
#[test]
fn a_polynomial_equation_bounds_its_root() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -INF, INF).unwrap();
    let y = m.add_var(Continuous, -3.0, 3.0).unwrap();
    m.add_constraint(0.0, x.pow(3.0) - y * x + 1.0, 0.0)
        .unwrap();
    let b = bounds(&m);
    // The roots at `y = 3` are -1.879, 0.347, 1.532; 2.104 is that of `x^3 = 3 x + 1`'s mirror.
    assert!(b.lo[0] >= -2.2 && b.hi[0] <= 2.2, "{b:?}");
    let mut kept = 0;
    for k in 0..=6000 {
        let x = -2.0 + f64::from(k) * 6e-4;
        let y = (x.powi(3) + 1.0) / x;
        if y.abs() <= 3.0 {
            assert!(b.lo[0] <= x && x <= b.hi[0]);
            kept += 1;
        }
    }
    assert!(kept > 1000);
    // An inequality of odd degree bounds one side, an even one that opens down none.
    for (p, ends) in [(3.0, (false, true)), (2.0, (false, false))] {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -INF, INF).unwrap();
        let y = m.add_var(Continuous, -3.0, 3.0).unwrap();
        let lead = if p == 2.0 { -1.0 } else { 1.0 };
        m.add_constraint(-INF, lead * x.pow(p) + y * x, 1.0)
            .unwrap();
        let b = bounds(&m);
        assert_eq!((b.lo[0] > -INF, b.hi[0] < INF), ends, "{b:?}");
    }
}

/// A row that fixes the sign of a factor bounds the other: `v (y - z) = 1`, `y - z >= 1/4`.
#[test]
fn an_lp_gives_a_factor_its_sign() {
    let mut m = Model::new();
    let v = m.add_var(Continuous, 0.0, INF).unwrap();
    let [y, z] = vars(&mut m, Continuous, 0.0, 10.0);
    m.add_constraint(0.25, y - z, INF).unwrap();
    m.add_constraint(1.0, v * (y - z), 1.0).unwrap();
    let b = bounds(&m);
    assert!(b.hi[0] >= 4.0 && b.hi[0] < 4.001, "{b:?}");
    // Without that row it stays open.
    let mut m = Model::new();
    let v = m.add_var(Continuous, 0.0, INF).unwrap();
    let [y, z] = vars(&mut m, Continuous, 0.0, 10.0);
    m.add_constraint(1.0, v * (y - z), 1.0).unwrap();
    assert_eq!(bounds(&m).hi[0], INF);
}

/// Angles get one period, and only where nothing but sines and cosines reads them.
#[test]
fn an_angle_needs_one_period() {
    let build = |also: bool, slope: f64| {
        let mut m = Model::new();
        let a = m.add_var(Continuous, -INF, INF).unwrap();
        let [x, y] = vars(&mut m, Continuous, -2.0, 2.0);
        m.add_constraint(0.0, x - (2.0 * a + y).cos(), 0.0).unwrap();
        m.add_constraint(0.5, (slope * a).sin(), 0.6).unwrap();
        let more = if also { 0.01 * a } else { Expr::from(0.0) };
        m.set_objective(ObjectiveSense::Minimize, x + y + more)
            .unwrap();
        (m, a)
    };
    let one = bounds(&build(false, 3.0).0);
    assert!(
        one.periods.is_empty(),
        "2 and 3 have the multiple 1, which is neither"
    );
    let (m, _) = build(false, 4.0);
    let b = bounds(&m);
    let width = b.hi[0] - b.lo[0];
    let turn = std::f64::consts::PI;
    assert!(width >= turn && width < turn + 1e-9, "{b:?}");
    assert!(bounds(&build(true, 4.0).0).periods.is_empty());
    // The same answer as over many periods.
    let (mut wide, _) = build(false, 4.0);
    wide.set_option("pattern_bounds", 1.0).unwrap();
    let (mut told, a) = build(false, 4.0);
    told.set_bounds(a, 40.0, 47.0).unwrap();
    let (s, t) = (wide.solve().unwrap(), told.solve().unwrap());
    let (s, t) = (s.objective.unwrap(), t.objective.unwrap());
    assert!((s - t).abs() < 1e-3, "{s} {t}");
}

/// A variable that never pays to go up is bounded by what its rows ask for.
#[test]
fn an_open_side_that_never_pays_is_closed() {
    let build = |gain: f64| {
        let mut m = Model::new();
        let t = m.add_var(Continuous, 0.0, INF).unwrap();
        let [x, y] = vars(&mut m, Continuous, 1.0, 3.0);
        // `t x >= y`, so `t >= 3` is always enough.
        m.add_constraint(0.0, t * x - y, INF).unwrap();
        m.set_objective(ObjectiveSense::Minimize, gain * t + 0.1 * x * y)
            .unwrap();
        m
    };
    let b = bounds(&build(1.0));
    assert!(
        b.dominated == [0] && b.hi[0] >= 3.0 && b.hi[0] < 3.001,
        "{b:?}"
    );
    assert_eq!(bounds(&build(-1.0)).hi[0], INF);
    let mut m = build(1.0);
    let plain = m.solve().unwrap().objective.unwrap();
    m.set_option("pattern_bounds", 1.0).unwrap();
    let own = m.solve().unwrap().objective.unwrap();
    assert!((plain - own).abs() < 1e-3, "{plain} {own}");
}

/// `sum (100 x^2 - 98 x) - 4 (x0 x1 + x2 x3 + ..) <= side` over integers: each pair is -49 at
/// `(0.5, 0.5)`, and never negative on integers.
fn pairs(n: usize, side: f64) -> Model {
    let mut m = Model::new();
    let x: Vec<Var> = (0..n)
        .map(|_| m.add_var(Integer, -100.0, INF).unwrap())
        .collect();
    let squares = sum(x.iter().map(|&x| 100.0 * x.pow(2.0) - 98.0 * x));
    let cross = sum(x.chunks(2).map(|p| 4.0 * p[0] * p[1]));
    m.add_constraint(-INF, squares - cross, side).unwrap();
    m.set_objective(ObjectiveSense::Minimize, sum(x.iter().map(|&x| 1.0 * x)))
        .unwrap();
    m
}

/// A row that no integer point keeps is seen without a search, which would have to refute
/// every corner around the middle.
#[test]
fn a_row_without_an_integer_point_needs_no_search() {
    let none = pairs(30, -1.0).solve().unwrap();
    assert_eq!((none.status, none.nodes), (SolveStatus::Infeasible, 0));
    // The row is convex, and the search for convex models asks for the same proof first.
    let alone = crate::solve_if_convex(&repr(&pairs(30, -1.0)), &Default::default(), None);
    let alone = alone.unwrap().expect("a convex model");
    assert_eq!((alone.status, alone.nodes), (SolveStatus::Infeasible, 0));
    // Every point with all its pairs at (0, 0) or (1, 1) keeps this one.
    let some = pairs(6, 0.0).solve().unwrap();
    assert_eq!(some.status, SolveStatus::Optimal);
    assert!(some.objective.unwrap().abs() < 1e-6, "{some:?}");
}

/// Linear rows of integers without bounds, among nonlinear ones: each has a point if the
/// continuous variable may take half of a unit, and no search over boxes ends.
#[test]
fn no_whole_sum_lies_between_the_sides_of_a_row() {
    let found = |rows: &[(f64, [f64; 3], f64)], half: f64| {
        let mut m = Model::new();
        let [y, z] = vars(&mut m, Integer, -INF, INF);
        let t = m.add_var(Continuous, -half, half).unwrap();
        for &(lo, [a, b, c], hi) in rows {
            m.add_constraint(lo, a * y + b * z + c * t, hi).unwrap();
        }
        // `y` goes down for ever, if there is a point.
        m.set_objective(ObjectiveSense::Minimize, y + (3.0 * t).sin())
            .unwrap();
        m.set_option("time_limit", 20).unwrap();
        let open = m.solve().unwrap().status;
        let time = SolveOptions {
            time_limit: Some(std::time::Duration::from_secs(20)),
            ..SolveOptions::default()
        };
        let first = crate::solve_if_convex(&repr(&m), &time, None).unwrap();
        assert_eq!(Some(open), first.map(|s| s.status), "{rows:?}");
        m.set_objective(ObjectiveSense::Minimize, y.pow(2.0) + (3.0 * t).sin())
            .unwrap();
        let s = m.solve().unwrap();
        let none = s.status == SolveStatus::Infeasible;
        assert_eq!(none, open == SolveStatus::Infeasible, "{rows:?}");
        assert!(none || open == SolveStatus::Unbounded, "{rows:?}");
        s
    };
    let none = |rows: &[(f64, [f64; 3], f64)]| {
        let s = found(rows, 2.0);
        assert_eq!(s.status, SolveStatus::Infeasible, "{rows:?}: {s:?}");
    };
    none(&[(1.0, [2.0, -2.0, 0.0], 1.0)]);
    none(&[(1.0, [3.0, -3.0, 0.0], 2.0)]);
    // Two rows, the second one the other way round.
    none(&[(1.0, [3.0, -3.0, 0.0], INF), (-2.0, [-3.0, 3.0, 0.0], INF)]);
    none(&[(0.25, [0.5, 1.5, 0.0], 0.375)]);
    let some = |rows: &[(f64, [f64; 3], f64)], half: f64| {
        let s = found(rows, half);
        assert_eq!(s.status, SolveStatus::Optimal, "{rows:?}: {s:?}");
    };
    some(&[(1.0, [2.0, -3.0, 0.0], 1.0)], 2.0);
    some(&[(1.0, [3.0, -3.0, 0.0], 3.0)], 2.0);
    some(&[(1.0, [2.0, -2.0, 1.0], 1.0)], 2.0);
    // Within what a point may miss a row by nothing is claimed.
    let mut m = Model::new();
    let [y, z] = vars(&mut m, Integer, -INF, INF);
    m.add_constraint(1e-7, 2.0 * y - 2.0 * z, 1e-7).unwrap();
    let refuted = pattern_bounds::refuted_on_integers(&repr(&m), None);
    assert_eq!(refuted.unwrap(), None);
}

/// The proof against all of a lattice.
#[test]
fn a_refuted_row_has_no_integer_point() {
    let mut r = Rng(23);
    let (mut refuted, mut plain, mut kept) = (0, 0, 0);
    for case in 0..300 {
        let mut m = Model::new();
        let x: [Var; 3] = vars(&mut m, Integer, -5.0, 5.0);
        let q: Vec<f64> = (0..9).map(|_| r.int(-3, 3)).collect();
        let lines = (0..2 + case % 2).map(|i| {
            let line = sum((0..3).map(|j| q[3 * i + j] * x[j]));
            line.pow(2.0)
        });
        let own = sum(x.map(|x| x.pow(2.0) + 0.5 * r.int(-9, 9) * x));
        let (body, side) = (sum(lines) + own, 0.25 * r.int(-24, 8));
        match case % 3 {
            0 => m.add_constraint(-side, -1.0 * body, INF).unwrap(),
            _ => m.add_constraint(-INF, body, side).unwrap(),
        };
        let model = repr(&m);
        let row = &model.constraints[0];
        let mut points = 0;
        for k in 0..11 * 11 * 11 {
            let at = [k % 11, k / 11 % 11, k / 121].map(|i| f64::from(i) - 5.0);
            let v = model.arena.evaluate(row.body, &at);
            points += usize::from(match case % 3 {
                0 => v >= row.rhs,
                _ => v <= row.rhs,
            });
        }
        match pattern_bounds::refuted_on_integers(&model, None).unwrap() {
            Some(_) => {
                assert_eq!(points, 0, "{case}");
                refuted += 1;
            }
            None if points > 0 => kept += 1,
            None => plain += 1,
        }
    }
    assert!(
        refuted > 40 && kept > 40 && plain < refuted / 4,
        "{refuted} {plain} {kept}"
    );
}

/// The answer is the same with the option, on models with every kind of row.
#[test]
fn pattern_bounds_change_no_answer() {
    let mut r = Rng(5);
    let mut solved = 0;
    for case in 0..24 {
        let mut m = Model::new();
        let n: [Var; 2] = vars(&mut m, Integer, -4.0, 4.0);
        let x: [Var; 2] = vars(&mut m, Continuous, -4.0, 4.0);
        let q = r.int(1, 3) * n[0].pow(2.0) + n[0] * n[1] + r.int(1, 3) * n[1].pow(2.0);
        let body = q + r.int(-3, 3) * n[0] + r.int(1, 2) * x[0].pow(2.0) - r.int(0, 2) * x[1];
        m.add_constraint(-INF, body, 0.5 * r.int(-3, 12)).unwrap();
        m.add_constraint(r.int(-2, 1), x[0] * x[1] + n[1], INF)
            .unwrap();
        let goal = r.int(-3, 3) * n[0] + r.int(-3, 3) * x[1] + x[0].pow(3.0) - x[0] * n[1];
        m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
        let plain = m.solve().unwrap();
        m.set_option("pattern_bounds", 1.0).unwrap();
        let own = m.solve().unwrap();
        assert_eq!(plain.status, own.status, "{case}");
        if let (Some(a), Some(b)) = (plain.objective, own.objective) {
            assert!((a - b).abs() <= 3e-4 * a.abs().max(1.0), "{case} {a} {b}");
            solved += 1;
        }
    }
    assert!(solved >= 15, "{solved}");
}

/// An equation of state: `z^3 - (1 + b) z^2 + (1 + a) z = a b`, `z >= 0.15` with no upper end.
/// Every term of the row is open, so no term by itself bounds `z`; the cubic does (#2925).
fn cubic() -> Model {
    let mut m = Model::new();
    let [z] = vars(&mut m, Continuous, 0.15, INF);
    let [a, b] = vars(&mut m, Continuous, 0.1, 2.0);
    let row = z.pow(3.0) - (1.0 + b) * z.pow(2.0) + (1.0 + a) * z - a * b;
    m.add_constraint(0.0, row, 0.0).unwrap();
    m.add_constraint(1.0, a + b, 1.5).unwrap();
    m.set_objective(ObjectiveSense::Maximize, z * a - b.pow(2.0) * z)
        .unwrap();
    m
}

/// By default a model with an open side has a bound where whole rows close it.
#[test]
fn an_open_side_that_a_whole_row_closes_is_closed() {
    let mut m = cubic();
    m.set_option("keep_search", 0.0).unwrap();
    m.set_option("max_nodes", 1.0).unwrap();
    let found = m.solve().unwrap();
    assert!(found.bound.is_some_and(f64::is_finite), "{found:?}");
    m.set_option("open_sides", 0.0).unwrap();
    let without = m.solve().unwrap();
    assert!(without.bound.is_none(), "{without:?}");

    m.set_option("open_sides", 1.0).unwrap();
    m.set_option("max_nodes", 1e9).unwrap();
    let found = m.solve().unwrap();
    assert_eq!(found.status, SolveStatus::Optimal);
    // Every point of a fine grid that the row allows is no better.
    let best = found.objective.unwrap();
    let mut points = 0;
    for i in 0..=200 {
        for j in 0..=200 {
            let (a, b) = (0.1 + 0.0095 * f64::from(i), 0.1 + 0.0095 * f64::from(j));
            if !(1.0..=1.5).contains(&(a + b)) {
                continue;
            }
            let f = |z: f64| z.powi(3) - (1.0 + b) * z * z + (1.0 + a) * z - a * b;
            let zs = (0..400).map(|k| 0.15 + 0.01 * f64::from(k));
            for z in zs.filter(|&z| f(z) * f(z + 0.01) <= 0.0) {
                let (mut l, mut u) = (z, z + 0.01);
                for _ in 0..50 {
                    let mid = 0.5 * (l + u);
                    if f(l) * f(mid) <= 0.0 {
                        u = mid
                    } else {
                        l = mid
                    }
                }
                assert!(l * a - b * b * l <= best + 1e-3, "{a} {b} {l} {best}");
                points += 1;
            }
        }
    }
    assert!(points > 1000, "{points}");
}

/// `m` solved plainly and with `option`: the same status and, where there is one, the same
/// optimum. The outcomes, plain first.
fn both(m: &mut Model, option: &str) -> [crate::Outcome; 2] {
    // Or the second solve returns the answer of the first.
    m.set_option("keep_search", 0.0).unwrap();
    m.set_option(option, 0.0).unwrap();
    let plain = m.solve().unwrap();
    m.set_option(option, 1.0).unwrap();
    let own = m.solve().unwrap();
    m.set_option(option, 0.0).unwrap();
    assert_eq!(plain.status, own.status, "{option}");
    if let (Some(a), Some(b)) = (plain.objective, own.objective) {
        assert!((a - b).abs() <= 3e-4 * a.abs().max(1.0), "{option} {a} {b}");
    }
    [plain, own]
}

/// A smaller box holds an image of each point, and not the point: MINLPLib case_1scv2 had one
/// from the caller's finder and ended without any, for only the start was moved.
#[test]
fn a_start_and_a_finder_move_into_the_smaller_box() {
    let options = |point: &[f64]| {
        let (start, found) = (point.to_vec(), point.to_vec());
        crate::SolveOptions {
            start: Some(start),
            finder: Some(crate::PointFinder::new(move || Some(found.clone()))),
            ..crate::SolveOptions::default()
        }
    };
    // `x` gains nothing above 1, `t` is read by a sine only, and `y` keeps its place.
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, f64::INFINITY).unwrap();
    let y = m.add_var(Continuous, 1.0, 2.0).unwrap();
    let t = m.add_var(Continuous, 0.0, 1e3).unwrap();
    m.add_constraint(1.0, x * y, f64::INFINITY).unwrap();
    m.set_objective(ObjectiveSense::Minimize, x + t.sin())
        .unwrap();
    let found = bounds(&m);
    let (top, turn) = (found.hi[0], found.periods[0].1);
    assert!(top < 10.0 && found.dominated == [0] && found.periods[0].0 == 2);
    let given = [10.0, 1.5, 1.0 + 3.0 * turn];
    let (own, opts) = crate::on_box(&repr(&m), found, options(&given));
    assert_eq!(own.variables[0].ub[0], top);
    let to = opts.start.unwrap();
    assert_eq!(to[..2], [top, 1.5]);
    assert!((to[2] - 1.0).abs() < 1e-9);
    assert_eq!(opts.finder.unwrap().ask(), Some(to));
    // One that is too short is for the search to refuse.
    let (_, opts) = crate::on_box(&repr(&m), bounds(&m), options(&[1.0]));
    assert_eq!(opts.start, Some(vec![1.0]));
    assert_eq!(opts.finder.unwrap().ask(), Some(vec![1.0]));
    // And into the half of a box that is its own mirror image.
    let flips = vec![(0, vec![0, 2])];
    let to = move |x| crate::symmetry::mirror(&flips, x);
    let opts = crate::with_points_moved(options(&[-1.0, -2.0, 3.0]), 3, to);
    assert_eq!(opts.start, Some(vec![1.0, -2.0, -3.0]));
    assert_eq!(opts.finder.unwrap().ask(), opts.start);
}

/// The sum of the numbers in front of `tail` in the log of `m`.
fn counted(m: &mut Model, tail: &'static str) -> Arc<Mutex<usize>> {
    let sum = Arc::new(Mutex::new(0));
    let seen = sum.clone();
    m.set_log(Some(crate::Log::new(move |line: &str| {
        if let Some(n) = line.strip_suffix(tail) {
            *seen.lock().unwrap() += n.trim().parse::<usize>().expect("a number");
        }
    })));
    sum
}

fn proven(m: &Model, extra: Extra) -> bool {
    is_convex_with(&repr(m), extra, None)
}

const CURVATURE: Extra = Extra {
    pattern_bounds: false,
    open_sides: true,
    curvature: true,
    split: true,
    root_cuts: false,
    log_space: false,
    near_points: true,
    plunge: false,
    shrink: true,
    lp_dive: true,
    relaxation_milp: true,
    faces: true,
    semidefinite: true,
    one_sided: true,
    timestep: true,
    stages: true,
    ratios: true,
    pairs: true,
    running_sums: true,
    second_order: true,
    mixing: false,
    two_sided: false,
    sphere: true,
    tanks: true,
    whole_rows: true,
    places: true,
    layers: true,
    orders: true,
    strips: true,
    assignments: true,
    lists: true,
    facilities: true,
    dense_squares: true,
};

/// Rows that only the Hessian or the set they describe shows to be convex, with integers: the
/// best of a list of all points is the answer.
#[test]
fn rows_proven_by_curvature_give_the_listed_optimum() {
    let mut r = Rng(23);
    let (mut proofs, mut solved, mut empty) = (0, 0, 0);
    for case in 0..24 {
        let mut m = Model::new();
        let [a, b]: [Var; 2] = vars(&mut m, Integer, 1.0, 9.0);
        // A quotient over a line, a product above a number, and a sum that is convex as a
        // whole though `-x y` is not.
        let c = [r.int(1, 4), r.int(4, 20), r.int(1, 3), r.int(-20, 220)];
        let quotient = |x: f64, y: f64| (x * x + c[0]) / (x + y);
        let product = |x: f64, y: f64| x * y;
        let whole = |x: f64, y: f64| c[2] * (x * x + y * y) - x * y + (0.1 * x).exp();
        m.add_constraint(-INF, (a.pow(2.0) + c[0]) / (a + b), 4.0)
            .unwrap();
        m.add_constraint(c[1], a * b, INF).unwrap();
        let body = c[2] * (a.pow(2.0) + b.pow(2.0)) - a * b + (0.1 * a).exp();
        m.add_constraint(-INF, body, c[3]).unwrap();
        let g = [r.int(-5, 5), r.int(-5, 5)];
        m.set_objective(ObjectiveSense::Minimize, g[0] * a + g[1] * b)
            .unwrap();
        proofs += usize::from(proven(&m, CURVATURE) && !proven(&m, Extra::default()));
        let mut best = INF;
        for x in (1..=9).map(f64::from) {
            for y in (1..=9).map(f64::from) {
                if quotient(x, y) <= 4.0 && product(x, y) >= c[1] && whole(x, y) <= c[3] {
                    best = best.min(g[0] * x + g[1] * y);
                }
            }
        }
        m.set_option("curvature", 1.0).unwrap();
        let found = m.solve().unwrap();
        if best < INF {
            assert_eq!(found.status, SolveStatus::Optimal, "{case}");
            assert!(
                (found.objective.unwrap() - best).abs() < 1e-3,
                "{case} {best}"
            );
            assert!(found.bound.unwrap() <= best + 1e-3);
            solved += 1;
        } else {
            assert_eq!(found.status, SolveStatus::Infeasible, "{case}");
            empty += 1;
        }
    }
    assert!(
        proofs > 12 && solved > 8 && empty > 3,
        "{proofs} {solved} {empty}"
    );
}

/// One row over many variables that hides a sum: a product of powers above a number, and a norm.
/// Written with a column per term it has the same optimum.
#[test]
fn split_terms_change_no_answer() {
    let mut r = Rng(31);
    let mut solved = 0;
    for case in 0..12 {
        let mut m = Model::new();
        let n: [Var; 3] = vars(&mut m, Integer, 1.0, 12.0);
        let x: [Var; 3] = vars(&mut m, Continuous, 0.5, 12.0);
        let all: Vec<Var> = n.into_iter().chain(x).collect();
        let body = match case % 3 {
            0 => {
                let scale = r.int(20, 90);
                let powers = all.iter().map(|v| v.pow(-0.25 * r.int(1, 4)));
                scale * powers.fold(Expr::from(1.0), |a, b| a * b)
            }
            1 => sum(all
                .iter()
                .map(|v| r.int(1, 5) * (*v - r.int(1, 9)).pow(2.0)))
            .sqrt(),
            _ => sum(all.iter().map(|v| r.int(1, 5) * (-0.3 * *v).exp())).log(),
        };
        let cost = sum(all.iter().map(|v| 0.1 * r.int(1, 9) * *v));
        let sign = if case % 2 == 0 { 1.0 } else { -1.0 };
        match case % 4 {
            0 | 1 => m.set_objective(ObjectiveSense::Minimize, cost + body),
            _ => {
                let most = if case % 3 == 1 { 6.0 } else { 0.5 };
                m.add_constraint(-INF, body, most).unwrap();
                m.set_objective(ObjectiveSense::Minimize, sign * cost)
            }
        }
        .unwrap();
        let [_, own] = both(&mut m, "split_terms");
        solved += usize::from(own.status == SolveStatus::Optimal);
    }
    assert!(solved >= 9, "{solved}");
}

/// Cuts at the root of the nonconvex search: the cone of a chain of equations, and a convex row
/// beside others that are not.
#[test]
fn root_cuts_change_no_answer() {
    let mut r = Rng(41);
    let (mut solved, mut cut) = (0, 0);
    // Tightening proves most of them at the root, before there is a cut to make.
    for _ in 0..24 {
        let mut m = Model::new();
        let [p, q]: [Var; 2] = vars(&mut m, Continuous, 1.0, 9.0);
        let [s, t]: [Var; 2] = vars(&mut m, Continuous, -90.0, 90.0);
        let k = m.add_var(Integer, 1.0, 4.0).unwrap();
        // `f |f| = p^2 - q^2` with `f = s / k`, in steps.
        m.add_constraint(0.0, s - p.pow(2.0) + q.pow(2.0), 0.0)
            .unwrap();
        m.add_constraint(0.0, t * (t + 0.0).abs() - s * k, 0.0)
            .unwrap();
        let ball = 2.0 * p.pow(2.0) + p * q + 2.0 * q.pow(2.0) + 0.01 * t.pow(4.0);
        m.add_constraint(-INF, ball, r.int(-10, 150)).unwrap();
        let goal = r.int(-3, 3) * p + r.int(-3, 3) * q + r.int(-2, 2) * t + r.int(0, 2) * k;
        m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
        let [_, own] = both(&mut m, "root_cuts");
        solved += usize::from(own.status == SolveStatus::Optimal);
        m.set_option("root_cuts", 1.0).unwrap();
        let lines = counted(&mut m, " cuts of the relaxation");
        m.solve().unwrap();
        cut += usize::from(*lines.lock().unwrap() > 0);
    }
    assert!(solved >= 14 && cut >= 5, "{solved} {cut}");
}

/// A convex quadratic over binaries is solved as a MILP with a column per product, and with the
/// tangents too. Against a list of all points.
#[test]
fn tangents_of_products_of_binaries_keep_the_listed_optimum() {
    let mut r = Rng(43);
    let (mut checked, mut fired) = (0, 0);
    for case in 0..10 {
        let mut m = Model::new();
        let x: [Var; 8] = vars(&mut m, VarType::Binary, 0.0, 1.0);
        let b: Vec<f64> = (0..32).map(|_| r.int(-3, 3)).collect();
        let line: Vec<f64> = (0..8).map(|_| 2.0 * r.int(-9, 2)).collect();
        let square = |at: &dyn Fn(usize) -> Expr| {
            sum((0..4).map(|i| sum((0..8).map(|j| b[8 * i + j] * at(j))).pow(2.0)))
        };
        let linear = sum((0..8).map(|j| line[j] * x[j]));
        let whole = square(&|j| Expr::from(x[j]));
        let up = case % 2 == 0;
        let bound = r.int(-1, 12);
        if case % 3 == 0 {
            m.add_constraint(-INF, whole.clone() + linear.clone(), bound)
                .unwrap();
            m.set_objective(ObjectiveSense::Maximize, sum(x.map(|v| 1.0 * v)))
        } else if up {
            m.set_objective(ObjectiveSense::Minimize, whole + linear)
        } else {
            m.set_objective(ObjectiveSense::Maximize, -whole - linear)
        }
        .unwrap();
        let mut best = INF;
        for k in 0..256u32 {
            let at = |j: usize| f64::from(k >> j & 1);
            let q: f64 = (0..4)
                .map(|i| (0..8).map(|j| b[8 * i + j] * at(j)).sum::<f64>().powi(2))
                .sum();
            let l: f64 = (0..8).map(|j| line[j] * at(j)).sum();
            let ones: f64 = (0..8).map(at).sum();
            match case % 3 {
                0 if q + l <= bound => best = best.min(-ones),
                0 => {}
                _ => best = best.min(q + l),
            }
        }
        let up = case % 3 != 0 && up;
        let best = if up { best } else { -best };
        m.set_option("keep_search", 0.0).unwrap();
        // That step would solve most of these without a column per product.
        m.set_option("dense_squares", 0.0).unwrap();
        for option in [0.0, 1.0] {
            m.set_option("root_cuts", option).unwrap();
            let lines = counted(&mut m, " rows over products");
            let s = m.solve().unwrap();
            fired += usize::from(*lines.lock().unwrap() > 0);
            assert_eq!(s.status, SolveStatus::Optimal);
            assert!(
                (s.objective.unwrap() - best).abs() < 1e-3,
                "{case} {best} {s:?}"
            );
            checked += 1;
        }
    }
    assert!(checked == 20 && fired >= 1, "{checked} {fired}");
}

/// Signomials with terms of both signs, integers, equations and infeasible rows.
#[test]
fn log_space_changes_no_answer() {
    let mut r = Rng(47);
    let (mut solved, mut empty, mut written) = (0, 0, 0);
    for case in 0..20 {
        let mut m = Model::new();
        let [x, y]: [Var; 2] = vars(&mut m, Continuous, 0.5, 6.0);
        let k = m.add_var(Integer, 1.0, 5.0).unwrap();
        let mut term = |low: i64| {
            r.int(low, 5)
                * (x + 0.0).pow(0.5 * r.int(-3, 4))
                * (y + 0.0).pow(0.5 * r.int(-3, 4))
                * (k + 0.0).pow(r.int(-1, 2))
        };
        let (goal, row, equal) = (
            term(-5) + term(-5) + term(1),
            term(-5) + term(1) - term(1),
            x * y - 0.5 * y.pow(2.0) + 0.1 * k,
        );
        let sense = match case % 2 {
            0 => ObjectiveSense::Minimize,
            _ => ObjectiveSense::Maximize,
        };
        m.set_objective(sense, goal).unwrap();
        m.add_constraint(-INF, row, r.int(-12, 6)).unwrap();
        if case % 3 == 0 {
            let side = r.int(-1, 9);
            m.add_constraint(side, equal, side).unwrap();
        }
        written += usize::from(crate::geometric::in_logarithms(&repr(&m), true, None).is_some());
        let [_, own] = both(&mut m, "log_space");
        solved += usize::from(own.status == SolveStatus::Optimal);
        empty += usize::from(own.status == SolveStatus::Infeasible);
    }
    assert!(
        solved >= 10 && empty >= 1 && written >= 15,
        "{solved} {empty} {written}"
    );
}

/// Quadratics over binaries that are not convex: the rows over several products keep the listed
/// optimum, in the MILP of the products, with a row that some models cannot satisfy.
#[test]
fn rows_over_products_keep_the_listed_optimum() {
    let mut r = Rng(53);
    let (mut solved, mut fired, mut empty) = (0, 0, 0);
    for case in 0..14 {
        let mut m = Model::new();
        let x: [Var; 9] = vars(&mut m, VarType::Binary, 0.0, 1.0);
        let mut goal = Vec::new();
        let mut side = Vec::new();
        for i in 0..9 {
            for j in i..9 {
                // A cut of a graph: the relaxation has every variable at 1/2.
                if i != j && r.unit() < 0.6 {
                    let w = r.int(1, 6);
                    goal.extend([(i, i, w), (j, j, w), (i, j, -2.0 * w)]);
                }
                if r.unit() < 0.2 {
                    side.push((i, j, r.int(-5, 3)));
                }
            }
        }
        let write =
            |terms: &[(usize, usize, f64)]| sum(terms.iter().map(|&(i, j, c)| c * (x[i] * x[j])));
        // Beside a product of three, and one that a list of 0/1 points does not solve.
        let z = m.add_var(Continuous, 0.0, 3.0).unwrap();
        let more = 4.0 * (x[0] * x[1] * x[2]) + 2.0 * (z * x[3]) - z;
        m.set_objective(ObjectiveSense::Maximize, write(&goal) + more)
            .unwrap();
        let most = r.int(-14, 0);
        m.add_constraint(-INF, write(&side), most).unwrap();
        let mut best = -INF;
        for k in 0..512u32 {
            let at = |j: usize| f64::from(k >> j & 1);
            let value = |terms: &[(usize, usize, f64)]| -> f64 {
                terms.iter().map(|&(i, j, c)| c * at(i) * at(j)).sum()
            };
            if value(&side) <= most {
                best = best.max(value(&goal) + 4.0 * at(0) * at(1) * at(2) + 3.0 * at(3));
            }
        }
        m.set_option("root_cuts", 1.0).unwrap();
        let lines = counted(&mut m, " rows over products");
        let s = m.solve().unwrap();
        fired += usize::from(*lines.lock().unwrap() > 0);
        if best > -INF {
            assert_eq!(s.status, SolveStatus::Optimal, "{case}");
            assert!(
                (s.objective.unwrap() - best).abs() < 1e-3,
                "{case} {best} {s:?}"
            );
            solved += 1;
        } else {
            assert_eq!(s.status, SolveStatus::Infeasible, "{case}");
            empty += 1;
        }
    }
    assert!(
        solved >= 6 && empty >= 1 && fired >= 6,
        "{solved} {empty} {fired}"
    );
}

/// How often the search had a smaller model.
fn smaller(m: &mut Model) -> Arc<Mutex<usize>> {
    let times = Arc::new(Mutex::new(0));
    let seen = times.clone();
    m.set_log(Some(crate::Log::new(move |line: &str| {
        *seen.lock().unwrap() += usize::from(line.starts_with("smaller model"));
    })));
    times
}

/// Integers, columns that rows make a multiple or a sum of them, a fixed column and rows that
/// the box implies, in nonconvex rows and objectives: with the smaller model as without, the
/// answer is the best of the list of all points.
#[test]
fn a_smaller_model_has_the_listed_optimum_2953() {
    let mut r = Rng(41);
    let (mut solved, mut empty, mut used) = (0, 0, 0);
    for case in 0..60 {
        let mut m = Model::new();
        let x: [Var; 3] = vars(&mut m, Integer, -3.0, 3.0);
        let kind = if case % 2 == 0 { Continuous } else { Integer };
        let k: Vec<f64> = (0..6)
            .map(|_| r.int(1, 3) * r.int(0, 1).mul_add(2.0, -1.0))
            .collect();
        let y: [Var; 3] = vars(&mut m, kind, -40.0, 40.0);
        let held = m.add_var(Continuous, 1.5, 1.5).unwrap();
        // A copy, a copy with a number, and a sum that is in no other row.
        m.add_constraint(0.0, y[0] - k[0] * x[0], 0.0).unwrap();
        m.add_constraint(k[1], 2.0 * y[1] - 2.0 * k[2] * x[1] + k[1], k[1])
            .unwrap();
        m.add_constraint(k[3], y[2] - k[4] * x[0] - k[5] * x[2], k[3])
            .unwrap();
        m.add_constraint(-INF, x[0] + x[1] + x[2], 9.0).unwrap();
        m.add_constraint(-INF, y[0] + y[1], 500.0).unwrap();
        let (a, b, c, d) = (r.int(-3, 3), r.int(-3, 3), r.int(1, 3), r.int(-3, 3));
        let side = r.int(-14, 10);
        m.add_constraint(-INF, a * y[0] * x[2] + b * y[1] * x[0] + held * x[2], side)
            .unwrap();
        let sense = [ObjectiveSense::Minimize, ObjectiveSense::Maximize][case % 2];
        m.set_objective(sense, c * y[0] * y[1] - d * x[2].pow(2.0) + y[2] + held)
            .unwrap();

        let mut best: Option<f64> = None;
        for i in 0..343 {
            let x = [i % 7, i / 7 % 7, i / 49].map(|v| f64::from(v) - 3.0);
            let y = [k[0] * x[0], k[2] * x[1], k[3] + k[4] * x[0] + k[5] * x[2]];
            if a * y[0] * x[2] + b * y[1] * x[0] + 1.5 * x[2] > side {
                continue;
            }
            let v = c * y[0] * y[1] - d * x[2] * x[2] + y[2] + 1.5;
            best = Some(best.map_or(v, |b: f64| if case % 2 == 0 { b.min(v) } else { b.max(v) }));
        }
        let times = smaller(&mut m);
        for own in both(&mut m, "shrink") {
            match best {
                None => assert_eq!(own.status, SolveStatus::Infeasible, "{case}"),
                Some(v) => {
                    assert_eq!(own.status, SolveStatus::Optimal, "{case}");
                    let (found, bound) = (own.objective.unwrap(), own.bound.unwrap());
                    assert!(
                        (found - v).abs() <= 1e-3 * v.abs().max(1.0),
                        "{case} {found} {v}"
                    );
                    assert!(
                        (bound - v).abs() <= 1e-3 * v.abs().max(1.0),
                        "{case} {bound} {v}"
                    );
                }
            }
        }
        used += *times.lock().unwrap();
        solved += usize::from(best.is_some());
        empty += usize::from(best.is_none());
    }
    assert!(
        solved > 30 && empty > 0 && used > 50,
        "{solved} {empty} {used}"
    );
}

/// The point of the smaller model is one of the given one, column by column, and a start for
/// the given model is one for the smaller.
#[test]
fn points_go_to_the_smaller_model_and_back_2953() {
    let mut m = Model::new();
    let x: [Var; 2] = vars(&mut m, Continuous, 0.0, 4.0);
    let y: [Var; 2] = vars(&mut m, Continuous, -20.0, 20.0);
    m.add_constraint(1.0, y[0] - 3.0 * x[0], 1.0).unwrap();
    m.add_constraint(0.0, y[1] + x[0] + 2.0 * x[1], 0.0)
        .unwrap();
    m.add_constraint(-INF, x[0] * x[1], 2.0).unwrap();
    let cost = y[0] * x[1] - x[0].pow(2.0) + 0.5 * y[1];
    m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
    let own = repr(&m);
    let small = crate::shrink::Small::of(&own, None).expect("two columns fewer");
    assert!(small.model.n_vars < own.n_vars);
    let mut check = (
        PointCheck::new(&own).unwrap(),
        PointCheck::new(&small.model).unwrap(),
    );
    let mut points = 0;
    for i in 0..=40 {
        for j in 0..=40 {
            let (a, b) = (0.1 * f64::from(i), 0.1 * f64::from(j));
            let whole = [a, b, 1.0 + 3.0 * a, -a - 2.0 * b];
            let part = small.part(&whole);
            let (given, less) = (check.0.check(&whole), check.1.check(&part));
            assert_eq!(given.is_ok(), less.is_ok(), "{whole:?} {given:?} {less:?}");
            let (Ok(given), Ok(less)) = (given, less) else {
                continue;
            };
            assert!((given.objective - less.objective).abs() < 1e-9);
            for (v, w) in small.whole(&part).unwrap().iter().zip(whole) {
                assert!((v - w).abs() < 1e-9, "{part:?} {whole:?}");
            }
            points += 1;
        }
    }
    assert!(points > 300, "{points}");
}

/// A model whose factors do not add up in floating point is searched as it is.
#[test]
fn a_factor_that_would_be_rounded_keeps_its_model_2953() {
    for (big, taken) in [(4.0, true), (2f64.powi(53), false)] {
        let mut m = Model::new();
        let [x, y] = vars(&mut m, Integer, 0.0, 3.0);
        let z = m.add_var(Continuous, 0.0, 3.0).unwrap();
        m.add_constraint(0.0, z - x, 0.0).unwrap();
        m.add_constraint(0.0, big * x + x - big * y - z * 1.0, INF)
            .unwrap();
        m.set_objective(ObjectiveSense::Minimize, x * y - 2.0 * y)
            .unwrap();
        let times = smaller(&mut m);
        let found = m.solve().unwrap();
        assert_eq!(found.status, SolveStatus::Optimal);
        // `big (x - y) + x - z >= 0` with `z = x`: `x >= y`, and `y (x - 2)` is least at 1, 1.
        assert_eq!(found.objective.map(f64::round), Some(-1.0), "{big}");
        assert_eq!(*times.lock().unwrap() > 0, taken, "{big}");
    }
}

/// Of a variable without bounds a node's relaxation may say nothing. Its other values, with the
/// best point's in that place, are tried before a local solve from where it happens to be.
#[test]
fn the_best_point_fills_in_what_the_relaxation_leaves_open() {
    let mut m = Model::new();
    let [x, y] = vars(&mut m, Continuous, -INF, INF);
    let z = m.add_var(Continuous, 1.0, INF).unwrap();
    m.set_objective(
        ObjectiveSense::Minimize,
        x * x.exp() + y.cos() + z.pow(3.0) - z.pow(2.0),
    )
    .unwrap();
    let found = m.solve().unwrap();
    assert_eq!(found.status, SolveStatus::Optimal);
    let best = -(-1f64).exp() - 1.0;
    assert!((found.objective.unwrap() - best).abs() < 1e-7, "{found:?}");
    assert!(found.nodes <= 5, "{} nodes", found.nodes); // 23 without this
}

/// `max x - 0.01 b` with `x + f y^2 / (z + e) <= 1` and `z <= b`. At `b = 0` the second term is
/// `f / e`, 1e-3 here, however small `f` is. The LP does not see a factor below 1e-10 beside 1, and
/// without a column for the whole term the search took back its bound.
#[test]
fn a_term_with_a_factor_too_small_for_the_lp_counts() {
    let mut checks = 0;
    for f in [1e-9, 1e-10, 1e-11, 1e-12] {
        for shared in [false, true] {
            let e = 1e3 * f;
            let mut m = Model::new();
            let x = m.add_var(Continuous, 0.0, 2.0).unwrap();
            let y = m.add_var(Continuous, 1.0, 2.0).unwrap();
            let z = m.add_var(Continuous, 0.0, 1.0).unwrap();
            let b = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
            let term = || y.pow(2.0) / (z + e);
            m.add_constraint(-INF, x + f * term(), 1.0).unwrap();
            m.add_constraint(-INF, z - b, 0.0).unwrap();
            if shared {
                // It holds everywhere, and the same term has the factor 1 in it.
                m.add_constraint(-INF, term() + x, 5.0 / e).unwrap();
            }
            m.set_objective(ObjectiveSense::Maximize, x - 0.01 * b)
                .unwrap();
            let found = m.solve().unwrap();
            assert_eq!(found.status, SolveStatus::Optimal, "{f} {shared} {found:?}");
            let (value, bound) = (found.objective.unwrap(), found.bound.unwrap());
            assert!((value - 0.999).abs() < 2e-6, "{f} {shared} {value}");
            assert!(bound >= 0.999 - 1e-9 && bound < 0.9992, "{f} {bound}");
            checks += 1;
        }
    }
    assert_eq!(checks, 8);
}
