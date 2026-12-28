//! Random models of integers against an enumeration of their points, solved anew and on the
//! model that is kept. `discopt_benchmarks/scripts/oximo_fuzz` has the larger ones.

use oximo_core::prelude::*;
use oximo_discopt::{Discopt, DiscoptOptions, DiscoptPersistent};
use oximo_solver::{Solver, SolverResult, TerminationStatus as T};

/// SplitMix64.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> usize {
        usize::try_from(self.next() % n).unwrap()
    }

    /// A quarter, from -3 to 3.
    fn number(&mut self) -> f64 {
        self.below(25) as f64 / 4.0 - 3.0
    }
}

/// `scale f(a x_i + b x_j + c)`, or that times `x_j`.
#[derive(Clone, Copy, Debug)]
struct Term {
    kind: usize,
    scale: f64,
    inner: (f64, usize, f64, usize, f64),
}

const KINDS: u64 = 12;

impl Term {
    fn random(dice: &mut Dice, n: usize) -> Self {
        let mut of = || dice.below(n as u64);
        let (i, j) = (of(), of());
        Term {
            kind: dice.below(KINDS),
            scale: dice.number(),
            inner: (dice.number(), i, dice.number(), j, dice.number()),
        }
    }

    fn at(&self, x: &[f64]) -> f64 {
        let (a, i, b, j, c) = self.inner;
        let t = a * x[i] + b * x[j] + c;
        self.scale
            * match self.kind {
                0 => t,
                1 => t * t,
                2 => t * x[j],
                3 => (0.5 * t).exp(),
                4 => t.sin(),
                5 => t.abs(),
                6 => (t * t + 0.5).ln(),
                7 => (t * t + 0.25).sqrt(),
                8 => t.max(x[j]),
                9 => t.tanh(),
                10 => t / (x[j] * x[j] + 1.0),
                _ => t.powi(3),
            }
    }

    fn write<'a>(&self, m: &'a Model, xs: &[Expr<'a>]) -> Expr<'a> {
        let (a, i, b, j, c) = self.inner;
        let number = |v: f64| m.__constant(v).as_dynamic();
        let x = |k: usize| xs[k].clone();
        let t = (number(a) * x(i) + number(b) * x(j) + number(c)).into_dynamic();
        let square = |t: &Expr<'a>| (t.clone() * t.clone()).into_dynamic();
        let f = match self.kind {
            0 => t,
            1 => t.powf(2.0),
            2 => (t * x(j)).into_dynamic(),
            3 => (t * 0.5).exp().into_dynamic(),
            4 => t.sin().into_dynamic(),
            5 => t.abs().into_dynamic(),
            6 => (square(&t) + 0.5).ln().into_dynamic(),
            7 => (square(&t) + 0.25).sqrt().into_dynamic(),
            8 => t.max(x(j)).into_dynamic(),
            9 => t.tanh().into_dynamic(),
            10 => (t / (square(&x(j)) + 1.0)).into_dynamic(),
            _ => t.powf(3.0),
        };
        (number(self.scale) * f).into_dynamic()
    }
}

fn total(terms: &[Term], x: &[f64]) -> f64 {
    terms.iter().map(|t| t.at(x)).sum()
}

/// All integer points of `lo..=hi` in `n` variables.
fn points(n: usize, lo: i32, hi: i32) -> Vec<Vec<f64>> {
    (0..n).fold(vec![Vec::new()], |all, _| {
        let longer = |p: &Vec<f64>, v: i32| [&p[..], &[f64::from(v)]].concat();
        all.iter()
            .flat_map(|p| (lo..=hi).map(move |v| longer(p, v)))
            .collect()
    })
}

#[test]
fn random_models_have_the_best_enumerated_point() {
    const N: usize = 3;
    let all = points(N, -2, 3);
    let opts = DiscoptOptions::default().rel_gap(1e-7);
    let (mut solved, mut empty) = (0, 0);
    for seed in 0..60 {
        let dice = &mut Dice(seed);
        let mut terms = |k: usize| -> Vec<Term> { (0..k).map(|_| Term::random(dice, N)).collect() };
        let (goal, rows) = (terms(3), [terms(2), terms(2)]);
        let maximize = seed % 2 == 1;
        let sign = if maximize { -1.0 } else { 1.0 };

        let m = Model::untyped("random");
        let variable = |k: usize| {
            let x = m.__var(format!("x{k}")).domain(Domain::Integer);
            x.lb(-2.0).ub(3.0).build().as_dynamic()
        };
        let xs: Vec<Expr> = (0..N).map(variable).collect();
        let sum = |terms: &[Term]| {
            let parts = terms.iter().map(|t| t.write(&m, &xs));
            parts.reduce(|a, b| (a + b).into_dynamic()).unwrap()
        };
        param!(m, side = 0.0);
        constraint!(m, first, sum(&rows[0]) <= side);
        constraint!(m, second, sum(&rows[1]) >= -4.0);
        if maximize {
            objective!(m, Max, sum(&goal));
        } else {
            objective!(m, Min, sum(&goal));
        }

        let mut kept = DiscoptPersistent::new();
        for limit in [0.0, -7.5, 5.0] {
            side.set_param_value(limit).unwrap();
            // Where a row is met by a rounding only, either answer is right.
            let room = |x: &[f64], by: f64| {
                let (a, b) = (total(&rows[0], x), total(&rows[1], x));
                a <= limit + by && b >= -4.0 - by
            };
            if all.iter().any(|x| room(x, 1e-3) != room(x, -1e-9)) {
                continue;
            }
            let values = all.iter().filter(|x| room(x, 0.0));
            let best = values.map(|x| sign * total(&goal, x)).reduce(f64::min);
            let check = |how: &str, r: SolverResult| {
                let at = format!("seed {seed}, side {limit}, {how}: {goal:?} {rows:?}");
                let Some(best) = best else {
                    assert_eq!(r.termination, T::Infeasible, "{at}");
                    return;
                };
                assert_eq!(r.termination, T::Optimal, "{at}");
                let (v, bound) = (sign * r.objective().unwrap(), sign * r.best_bound.unwrap());
                let near = 1e-6 * best.abs().max(1.0);
                assert!((v - best).abs() <= near, "{v} for {best}, {at}");
                assert!(bound <= best + near, "bound {bound} for {best}, {at}");
            };
            check("anew", Discopt::new().solve(&m, &opts).unwrap());
            check("kept", kept.solve(&m, &opts).unwrap());
            solved += usize::from(best.is_some());
            empty += usize::from(best.is_none());
        }
        assert!(kept.build_count() <= 1);
    }
    println!("{solved} models with an optimum, {empty} without a point");
    assert!(solved >= 60 && empty >= 10, "{solved} {empty}");
}
