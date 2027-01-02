//! Made-up squares against what they came from: values on points, rounding that is counted, and whole solves
//! against a list of all integer points.

use super::*;
use crate::nodes_tests::whole as plain;
use crate::{solve, Expr, Model, ObjectiveSense as Sense, SolveStatus, Var};
use discopt_core::expr::VarType::{Continuous, Integer};

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) % n as u64) as usize
    }

    fn from(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.below(1 << 20) as f64 / f64::from(1 << 20)
    }
}

/// `A'A` for `rows` rows of numbers, each rounded to so many digits.
fn matrix(n: usize, rows: usize, digits: i32, dice: &mut Dice) -> Vec<Vec<f64>> {
    let a: Vec<Vec<f64>> = (0..rows)
        .map(|_| (0..n).map(|_| dice.from(-2.0, 2.0)).collect())
        .collect();
    let unit = 10f64.powi(digits);
    let entry = |i: usize, j: usize| a.iter().map(|r| r[i] * r[j]).sum::<f64>();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| (entry(i, j) * unit).round() / unit)
                .collect()
        })
        .collect()
}

/// `min or max` of `x'Q x + c x`, or a level of it in a row, over whole `x` in `-2..=2` and the last one free.
fn made(q: &[Vec<f64>], c: &[f64], large: bool, row: bool) -> Model {
    let n = c.len();
    let mut m = Model::new();
    let x: Vec<Var> = (0..n)
        .map(|j| {
            m.add_var(if j + 1 < n { Integer } else { Continuous }, -2.0, 2.0)
                .unwrap()
        })
        .collect();
    let sign = if large { -1.0 } else { 1.0 };
    let (mut square, mut line) = (Expr::from(0.0), Expr::from(0.5));
    for i in 0..n {
        line += sign * c[i] * x[i];
        for j in 0..n {
            square += sign * q[i][j] * x[i] * x[j];
        }
    }
    let sense = if large {
        Sense::Maximize
    } else {
        Sense::Minimize
    };
    if row {
        let level = m.add_var(Continuous, -1e3, 1e3).unwrap();
        let (low, high) = if large {
            (0.0, f64::INFINITY)
        } else {
            (f64::NEG_INFINITY, 0.0)
        };
        m.add_constraint(low, square - level, high).unwrap();
        m.set_objective(sense, line + level).unwrap();
    } else {
        m.set_objective(sense, line + square).unwrap();
    }
    m
}

/// The best of all: for whole values of all but the last column the best of that one is known.
fn best(q: &[Vec<f64>], c: &[f64]) -> f64 {
    let n = c.len();
    let value = |x: &[f64]| -> f64 {
        let each = (0..n).map(|i| x[i] * (c[i] + (0..n).map(|j| q[i][j] * x[j]).sum::<f64>()));
        each.sum()
    };
    let mut out = f64::INFINITY;
    for k in 0..5usize.pow(n as u32 - 1) {
        let mut x: Vec<f64> = (0..n as u32 - 1)
            .map(|j| (k / 5usize.pow(j) % 5) as f64 - 2.0)
            .chain([0.0])
            .collect();
        let slope = c[n - 1] + 2.0 * (0..n - 1).map(|j| q[n - 1][j] * x[j]).sum::<f64>();
        x[n - 1] = (-slope / (2.0 * q[n - 1][n - 1])).clamp(-2.0, 2.0);
        out = out.min(value(&x));
    }
    out + 0.5
}

#[test]
fn what_is_left_of_a_rounded_matrix_is_counted() {
    let mut dice = Dice(8);
    let (mut seen, mut short) = (0, 0);
    for case in 0..90 {
        let n = 6 + dice.below(20);
        let rows = 1 + dice.below(n);
        let q = matrix(n, rows, [6, 13, 15][case % 3], &mut dice);
        let c: Vec<f64> = (0..n).map(|_| dice.from(-5.0, 5.0)).collect();
        let m = plain(&made(&q, &c, case % 2 == 1, false));
        let line = |j: usize| Poly::line(j, BigRational::one(), BigRational::zero());
        let p = Poly::of(&m, m.objective, &line).unwrap();
        let sign = if case % 2 == 1 { -1.0 } else { 1.0 };
        let parts = Parts::of(&p, sign, &|_| 2.0, f64::INFINITY);
        // Of six digits more is left than rounding, and that is no sum of squares.
        let Some(parts) = parts else {
            assert!(case % 3 == 0 && rows < n, "{case}: {rows} of {n}");
            continue;
        };
        short += usize::from(parts.squares.len() < n);
        for _ in 0..200 {
            let x: Vec<f64> = (0..n).map(|_| dice.from(-2.0, 2.0)).collect();
            let of = |l: &[(usize, f64)]| l.iter().map(|&(j, v)| v * x[j]).sum::<f64>();
            let squares: f64 = parts.squares.iter().map(|(d, l)| d * of(l) * of(l)).sum();
            let own = parts.number + of(&parts.line) + squares;
            let given = sign * m.arena.evaluate(m.objective, &x);
            // What this sum itself rounds off is far less than what is counted.
            assert!(
                (own - given).abs() <= parts.off + 1e-12 * (1.0 + given.abs()),
                "{case}"
            );
            seen += 1;
        }
    }
    assert!(seen >= 8000 && short >= 15, "{seen} {short}");
}

#[test]
fn the_best_integer_point_is_found_and_proved() {
    let mut dice = Dice(3);
    let opts = SolveOptions {
        rel_gap: 1e-7,
        abs_gap: 1e-6,
        threads: 1,
        ..Default::default()
    };
    let mut rewritten = 0;
    for case in 0..24 {
        let n = 5 + dice.below(2);
        let q = matrix(n, n - dice.below(3), 14, &mut dice);
        let c: Vec<f64> = (0..n).map(|_| dice.from(-9.0, 9.0)).collect();
        let (large, row) = (case % 2 == 1, case % 4 > 1);
        let m = plain(&made(&q, &c, large, row));
        let sign = if large { -1.0 } else { 1.0 };
        let right = if large {
            -(best(&q, &c) - 0.5) + 0.5
        } else {
            best(&q, &c)
        };
        let Some(own) = Squares::of(&m, &opts, None) else {
            // Of five columns there are only as many products as that.
            assert!(n == 5, "{case}");
            continue;
        };
        rewritten += 1;
        assert!(own.count() <= n && own.lowered.model().n_vars == m.n_vars + own.count());
        let got = solve(&m, &opts).unwrap();
        let (v, b) = (got.objective.unwrap(), got.bound.unwrap());
        assert_eq!(got.status, SolveStatus::Optimal, "{case}");
        assert!(
            (v - right).abs() <= 2e-5 * (1.0 + right.abs()),
            "{case}: {v} {right}"
        );
        assert!(
            sign * (b - right) <= 1e-6 * (1.0 + right.abs()),
            "{case}: {b} {right}"
        );
    }
    assert!(rewritten >= 8, "{rewritten}");
}

#[test]
fn other_models_are_left_alone() {
    let mut dice = Dice(21);
    let opts = SolveOptions::default();
    let n = 8;
    let c = vec![1.0; n];
    let q = matrix(n, 3, 14, &mut dice);
    let of = |q: &[Vec<f64>]| Squares::of(&plain(&made(q, &c, false, false)), &opts, None);
    assert!(of(&q).is_some());
    // One eigenvalue below 0, and a matrix with few products.
    let mut other = q.clone();
    other[2][2] -= 30.0;
    assert!(of(&other).is_none());
    let mut thin = vec![vec![0.0; n]; n];
    (0..n).for_each(|i| thin[i][i] = 2.0);
    (thin[0][1], thin[1][0]) = (0.5, 0.5);
    assert!(of(&thin).is_none());
    // No integer.
    let mut m = plain(&made(&q, &c, false, false));
    m.variables
        .iter_mut()
        .for_each(|v| v.var_type = VarType::Continuous);
    assert!(Squares::of(&m, &opts, None).is_none());
}
