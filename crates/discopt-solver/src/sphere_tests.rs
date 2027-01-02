//! Points on a sphere: arrangements that are known to be the best, made-up models in which no point
//! may be better than the bound, and models that only look like it.

use super::*;
use crate::nodes_tests::whole;
use crate::{Expr, Model, Var};
use ObjectiveSense::{Maximize, Minimize};

fn options(seconds: f64) -> SolveOptions {
    SolveOptions {
        time_limit: Some(Duration::from_secs_f64(seconds)),
        rel_gap: 1e-4,
        abs_gap: 1e-6,
        ..SolveOptions::default()
    }
}

/// How a model is written.
#[derive(Clone, Copy)]
struct Form {
    /// The square of the radius.
    square: f64,
    /// `|x - y|^2` as the sum of the squares of the differences, not by its terms.
    differences: bool,
    /// What a row is multiplied by.
    times: f64,
    /// The objective is the least distance, negated.
    negated: bool,
    /// The coordinates stand in another order in each point.
    mixed: bool,
}

const PLAIN: Form = Form {
    square: 1.0,
    differences: false,
    times: 1.0,
    negated: false,
    mixed: false,
};

/// The coordinates of `many` points, with their equations.
fn points(m: &mut Model, n: usize, many: usize, form: Form) -> Vec<Vec<Var>> {
    let radius = form.square.sqrt();
    let mut all: Vec<Vec<Var>> = Vec::new();
    for i in 0..many {
        let mut x: Vec<Var> = (0..n)
            .map(|_| m.add_var(VarType::Continuous, -radius, radius).unwrap())
            .collect();
        let sum: Expr = x.iter().map(|&v| v * v).sum();
        m.add_constraint(form.square, sum, form.square).unwrap();
        if form.mixed {
            x.rotate_left(i % n);
        }
        all.push(x);
    }
    all
}

fn distance(a: &[Var], b: &[Var], form: Form) -> Expr {
    let of = a.iter().zip(b);
    if form.differences {
        of.map(|(&a, &b)| (a - b).pow(2.0)).sum()
    } else {
        of.map(|(&a, &b)| a * a - 2.0 * a * b + b * b).sum()
    }
}

/// The largest least distance, squared, of `many` points.
fn apart(n: usize, many: usize, form: Form, left_out: Option<usize>) -> ModelRepr {
    let mut m = Model::new();
    let x = points(&mut m, n, many, form);
    let z = m.add_var(VarType::Continuous, 0.0, 1e3).unwrap();
    let mut k = 0;
    for i in 0..many {
        for j in 0..i {
            if left_out != Some(k) {
                let row = form.times * (distance(&x[i], &x[j], form) - z);
                let (low, high) = if form.times > 0.0 {
                    (0.0, f64::INFINITY)
                } else {
                    (f64::NEG_INFINITY, 0.0)
                };
                m.add_constraint(low, row, high).unwrap();
            }
            k += 1;
        }
    }
    if form.negated {
        m.set_objective(Minimize, 1.0 - 2.0 * z).unwrap();
    } else {
        m.set_objective(Maximize, z).unwrap();
    }
    whole(&m)
}

/// The least energy of `many` points, each two with `|x - y|^(2 power)`.
fn energy(n: usize, many: usize, form: Form, how: usize) -> ModelRepr {
    let mut m = Model::new();
    let x = points(&mut m, n, many, form);
    let mut goal = Expr::from(3.0);
    for i in 0..many {
        for j in 0..i {
            let d = distance(&x[i], &x[j], form);
            goal = goal
                + match how {
                    0 => 1.0 / d.sqrt(),
                    1 => d.pow(-0.5),
                    2 => 2.0 * d.pow(-1.0),
                    _ => 1.0 / d.sqrt().pow(3.0),
                };
        }
    }
    m.set_objective(Minimize, goal).unwrap();
    whole(&m)
}

#[test]
fn arrangements_that_are_known_to_be_the_best() {
    let corner = 2.0 * (1.0 - 1.0 / 5f64.sqrt());
    let forms = [
        PLAIN,
        Form {
            square: 4.0,
            differences: true,
            ..PLAIN
        },
        Form {
            square: 0.3,
            times: -2.5,
            mixed: true,
            ..PLAIN
        },
        Form {
            differences: true,
            negated: true,
            ..PLAIN
        },
    ];
    let mut proved = 0;
    for (n, many, best) in [
        (2, 5, 2.0 * (1.0 - (2.0 * PI / 5.0).cos())),
        (3, 4, 8.0 / 3.0),
        (3, 6, 2.0),
        (4, 8, 2.0),
        (3, 12, corner),
    ] {
        for (k, form) in forms.iter().enumerate() {
            let s = solve(&apart(n, many, *form, None), &options(30.0)).expect("it is for these");
            let best = best * form.square;
            let value = if form.negated { 1.0 - 2.0 * best } else { best };
            assert_eq!(s.status, SolveStatus::Optimal, "{n} {many} {k}");
            let bound = s.bound.unwrap();
            assert!(
                (bound - value).abs() <= 1e-5 * value.abs().max(1.0),
                "{bound} {value}"
            );
            let above = if form.negated {
                value - bound
            } else {
                bound - value
            };
            assert!(
                above >= -1e-12,
                "{n} {many} {k}: {bound} is no bound of {value}"
            );
            proved += 1;
        }
    }
    assert_eq!(proved, 20);
}

/// Four points at the corners of the simplex, and 12 at those of the icosahedron.
#[test]
fn the_least_energy_of_points_that_repel() {
    let d = 8f64 / 3.0;
    for (how, form) in [
        (0, PLAIN),
        (1, PLAIN),
        (2, PLAIN),
        (3, PLAIN),
        (
            0,
            Form {
                square: 2.0,
                mixed: true,
                ..PLAIN
            },
        ),
    ] {
        let at = d * form.square;
        let one = match how {
            0 | 1 => at.powf(-0.5),
            2 => 2.0 / at,
            _ => at.powf(-1.5),
        };
        let s = solve(&energy(3, 4, form, how), &options(30.0)).expect("it is for these");
        let value = 3.0 + 6.0 * one;
        assert_eq!(s.status, SolveStatus::Optimal, "{how}");
        let bound = s.bound.unwrap();
        assert!(
            bound <= value + 1e-12 && bound >= value - 1e-5 * value,
            "{how}: {bound} {value}"
        );
    }
    let s = solve(&energy(3, 12, PLAIN, 0), &options(30.0)).unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!(
        (s.bound.unwrap() - 52.165_253_058).abs() < 1e-3,
        "{:?}",
        s.bound
    );
}

/// No points that a local solve finds are better than the bound.
#[test]
fn no_points_are_better_than_the_bound() {
    let mut closest = f64::INFINITY;
    for n in 2..5 {
        for many in [3, 6, 8] {
            for repel in [false, true] {
                let m = if repel {
                    energy(n, many, PLAIN, 0)
                } else {
                    apart(n, many, PLAIN, None)
                };
                let s = solve(&m, &options(20.0)).expect("it is for these");
                let (value, bound) = (
                    s.objective.unwrap_or_else(|| {
                        panic!(
                            "no points: {n} {many} {repel} {:?} after {} calls",
                            s.bound, s.local_calls
                        )
                    }),
                    s.bound.unwrap(),
                );
                let gap = if repel { value - bound } else { bound - value };
                assert!(
                    gap >= -1e-7 * value,
                    "{n} {many} {repel}: {value} is better than {bound}"
                );
                closest = closest.min(gap / value);
            }
        }
    }
    assert!(closest < 1e-6, "{closest}");
}

#[test]
fn what_it_is_not_for_is_left() {
    let none = |m: &ModelRepr| assert!(solve(m, &options(5.0)).is_none());
    // One pair may be as close as it likes.
    none(&apart(3, 5, PLAIN, Some(4)));
    let mut off = options(5.0);
    off.extra.sphere = false;
    assert!(solve(&apart(3, 5, PLAIN, None), &off).is_none());
    let change = |what: &dyn Fn(&mut Model, &[Vec<Var>], Var)| {
        let mut m = Model::new();
        let x = points(&mut m, 3, 4, PLAIN);
        let z = m.add_var(VarType::Continuous, 0.0, 4.0).unwrap();
        for i in 0..4 {
            for j in 0..i {
                if (i, j) != (1, 0) {
                    m.add_constraint(0.0, distance(&x[i], &x[j], PLAIN) - z, f64::INFINITY)
                        .unwrap();
                }
            }
        }
        m.set_objective(Maximize, z).unwrap();
        what(&mut m, &x, z);
        whole(&m)
    };
    let inf = f64::INFINITY;
    let right = |m: &mut Model, x: &[Vec<Var>], z: Var| {
        m.add_constraint(0.0, distance(&x[1], &x[0], PLAIN) - z, inf)
            .unwrap();
    };
    assert!(solve(&change(&right), &options(5.0)).is_some());
    // The other side, half the distance, a coordinate of one point with another one of the other, a
    // point of its own sphere, and the least of the distances made small.
    none(&change(&|m, x, z| {
        m.add_constraint(-inf, distance(&x[1], &x[0], PLAIN) - z, 0.0)
            .unwrap();
    }));
    none(&change(&|m, x, z| {
        m.add_constraint(0.0, distance(&x[1], &x[0], PLAIN) - 0.5 * z, inf)
            .unwrap();
    }));
    none(&change(&|m, x, z| {
        let turned = [x[0][1], x[0][2], x[0][0]];
        m.add_constraint(0.0, distance(&x[1], &turned, PLAIN) - z, inf)
            .unwrap();
    }));
    none(&change(&|m, x, z| {
        right(m, x, z);
        let y = points(
            m,
            3,
            1,
            Form {
                square: 2.0,
                ..PLAIN
            },
        );
        let _ = y;
    }));
    none(&change(&|m, x, z| {
        right(m, x, z);
        m.set_objective(Minimize, z).unwrap();
    }));
    // Points that attract each other.
    let mut m = Model::new();
    let x = points(&mut m, 3, 3, PLAIN);
    let d = |i: usize, j: usize| 1.0 / distance(&x[i], &x[j], PLAIN).sqrt();
    m.set_objective(Maximize, d(0, 1) + d(0, 2) + d(1, 2))
        .unwrap();
    none(&whole(&m));
}

/// The most of `f - limit` is never below its value at any angle, and close above it.
#[test]
fn what_is_over_the_limit_is_bounded() {
    let (mut r, mut angles) = (Rng(5), 0);
    for case in 0..30 {
        let n = 2 + case % 5;
        let f: Vec<f64> = (0..3 + case)
            .map(|k| r.unit() / (1 + k) as f64 - if k == 0 { 2.0 } else { 0.0 })
            .collect();
        let limit = match case % 3 {
            0 => Limit::Zero(PI * r.unit()),
            1 => Limit::Power(0.3 + r.unit(), -0.5),
            _ => Limit::Power(0.01 * r.unit(), -3.0),
        };
        let (most, _) = over(n, &f, limit);
        let (mut g, mut seen) = (vec![0.0; f.len()], f64::NEG_INFINITY);
        for _ in 0..20_000 {
            let a = limit.from() + (PI - limit.from()) * r.unit();
            if a > 0.0 {
                gegenbauer(n, a.cos(), &mut g);
                let value = g.iter().zip(&f).map(|(g, a)| g * a).sum::<f64>() - limit.at(a).0;
                seen = seen.max(value);
                angles += 1;
            }
        }
        assert!(
            most >= seen && most <= seen.max(0.0) + 1e-4,
            "{case}: {most} {seen}"
        );
    }
    assert!(angles > 500_000);
}
