//! Made-up networks of splines, written with 0/1 variables for the pieces, against the same networks worked out
//! without a model, and models that only look like one.

use super::*;
use crate::nodes_tests::whole;
use crate::{Expr, Model, Var};
use std::time::Duration;
use VarType::{Binary, Continuous};

const INF: f64 = f64::INFINITY;

fn between(state: &mut u64, a: f64, b: f64) -> f64 {
    a + (b - a) * unit(state)
}

/// `own x / (1 + exp(-x))` and a spline of degree `c.len() - n` with these coefficients on `n` pieces.
#[derive(Clone, Debug)]
struct Bent {
    low: f64,
    high: f64,
    pieces: usize,
    c: Vec<f64>,
    own: f64,
}

impl Bent {
    fn any(state: &mut u64, (low, high): (f64, f64), pieces: usize, degree: usize) -> Bent {
        Bent {
            low,
            high,
            pieces,
            c: (0..pieces + degree)
                .map(|_| between(state, -1.0, 1.0))
                .collect(),
            own: between(state, -0.5, 0.5),
        }
    }
    fn degree(&self) -> usize {
        self.c.len() - self.pieces
    }
    fn knot(&self, i: usize) -> f64 {
        let step = (self.high - self.low) / self.pieces as f64;
        self.low + step * (i as f64 - self.degree() as f64)
    }
    /// By the recursion of de Boor.
    fn value(&self, x: f64) -> f64 {
        let d = self.degree();
        let k = (d..d + self.pieces - 1).find(|&k| x < self.knot(k + 1));
        let k = k.unwrap_or(d + self.pieces - 1);
        let mut c: Vec<f64> = self.c[k - d..=k].to_vec();
        for r in 1..=d {
            for j in (r..=d).rev() {
                let (a, b) = (self.knot(j + k - d), self.knot(j + 1 + k - r));
                let t = (x - a) / (b - a);
                c[j] = (1.0 - t) * c[j - 1] + t * c[j];
            }
        }
        c[d] + self.own * x / (1.0 + (-x).exp())
    }
}

/// Layers of units: each unit adds up a function of every unit of the layer before.
#[derive(Clone, Debug)]
struct Made {
    inputs: usize,
    /// By layer, unit, and unit before.
    of: Vec<Vec<Vec<Bent>>>,
}

/// What is not as it has to be, or is more than the least.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Odd {
    Nothing,
    /// The first unit of the last layer but one is at most this.
    Most(f64),
    /// A product of two inputs is in the objective.
    Product,
    /// A 0/1 variable is in no choice.
    Free,
}

const ENDS: (f64, f64) = (-1.5, 1.0);

impl Made {
    fn any(state: &mut u64, sizes: &[usize], pieces: usize, degree: usize) -> Made {
        let layers = sizes.windows(2).enumerate().map(|(l, w)| {
            // Wide enough for what the layer before gives, which is up to 2 for each of its units.
            let room = if l == 0 {
                ENDS
            } else {
                (-2.0 * sizes[l - 1] as f64, 2.0 * sizes[l - 1] as f64)
            };
            (0..w[1])
                .map(|_| {
                    (0..w[0])
                        .map(|_| Bent::any(state, room, pieces, degree))
                        .collect()
                })
                .collect()
        });
        Made {
            inputs: sizes[0],
            of: layers.collect(),
        }
    }

    fn value(&self, x: &[f64], most: f64) -> Option<f64> {
        let mut u = x.to_vec();
        for (l, layer) in self.of.iter().enumerate() {
            if l + 1 == self.of.len() && u[0] > most {
                return None;
            }
            u = (layer.iter())
                .map(|f| f.iter().zip(&u).map(|(f, x)| f.value(*x)).sum())
                .collect();
        }
        Some(u[0])
    }

    /// The least on a grid, and by steps from its best points.
    fn least(&self, most: f64) -> f64 {
        let n = self.inputs;
        let each: usize = if n == 1 { 4001 } else { 161 };
        let at = |k: usize| ENDS.0 + (ENDS.1 - ENDS.0) * k as f64 / (each - 1) as f64;
        let mut seen: Vec<(f64, Vec<f64>)> = (0..each.pow(n as u32))
            .filter_map(|k| {
                let x: Vec<f64> = (0..n).map(|i| at(k / each.pow(i as u32) % each)).collect();
                self.value(&x, most).map(|v| (v, x))
            })
            .collect();
        seen.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best = INF;
        for (mut v, mut x) in seen.into_iter().take(20) {
            let mut step = (ENDS.1 - ENDS.0) / each as f64;
            while step > 1e-10 {
                let was = v;
                for k in 0..2 * n {
                    let mut y = x.clone();
                    y[k / 2] = (y[k / 2] + [step, -step][k % 2]).clamp(ENDS.0, ENDS.1);
                    if let Some(w) = self.value(&y, most).filter(|w| *w < v) {
                        (v, x) = (w, y);
                    }
                }
                if v == was {
                    step *= 0.5;
                }
            }
            best = best.min(v);
        }
        best
    }

    /// The model; `outer`: with the pieces that the basis has past the ends.
    fn model(&self, outer: bool, sign: f64, odd: Odd) -> ModelRepr {
        let mut m = Model::new();
        let zero = || Expr::from(0.0);
        let free = |m: &mut Model| m.add_var(Continuous, -50.0, 50.0).unwrap();
        let mut before: Vec<Var> = (0..self.inputs)
            .map(|_| m.add_var(Continuous, ENDS.0, ENDS.1).unwrap())
            .collect();
        let first = before.clone();
        for (l, layer) in self.of.iter().enumerate() {
            if let (Odd::Most(most), true) = (odd, l + 1 == self.of.len()) {
                m.add_constraint(-INF, 1.0 * before[0], most).unwrap();
            }
            let mut next = Vec::new();
            for unit in layer {
                let mut all = zero();
                for (f, &x) in unit.iter().zip(&before) {
                    // A copy of the unit, by another scale, of which the pieces are.
                    let u = free(&mut m);
                    m.add_constraint(0.25, 2.0 * u - x, 0.25).unwrap();
                    let knot = |i: usize| 0.5 * (f.knot(i) + 0.25);
                    let (d, n) = (f.degree(), f.pieces);
                    let (skip, count) = if outer { (0, n + 2 * d) } else { (d, n) };
                    let (low, high) = (knot(0), knot(n + 2 * d));
                    let on: Vec<Var> = (0..count)
                        .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
                        .collect();
                    m.add_constraint(1.0, on.iter().fold(zero(), |s, &b| s + b), 1.0)
                        .unwrap();
                    for (i, &b) in on.iter().enumerate() {
                        let (a, c) = (knot(i + skip), knot(i + skip + 1));
                        m.add_constraint(-INF, (a - low) * b - u, -low).unwrap();
                        m.add_constraint(-INF, (high - c) * b + u, high).unwrap();
                    }
                    let inside = |i: usize| i >= skip && i < skip + count;
                    let mut basis: Vec<Expr> = (0..n + 2 * d)
                        .map(|i| {
                            if inside(i) {
                                on[i - skip].into()
                            } else {
                                zero()
                            }
                        })
                        .collect();
                    for r in 1..=d {
                        basis = (0..n + 2 * d - r)
                            .map(|i| {
                                let up = (u - knot(i)) * (1.0 / (knot(i + r) - knot(i)));
                                let to = knot(i + r + 1);
                                let down = (to - u) * (1.0 / (to - knot(i + 1)));
                                let v = free(&mut m);
                                let is = up * basis[i].clone() + down * basis[i + 1].clone();
                                m.add_constraint(0.0, v - is, 0.0).unwrap();
                                v.into()
                            })
                            .collect();
                        if outer {
                            let all = basis.iter().fold(zero(), |s, b| s + b.clone());
                            m.add_constraint(1.0, all, 1.0).unwrap();
                        }
                    }
                    let spline =
                        (basis.iter().zip(&f.c)).fold(zero(), |s, (b, c)| s + *c * b.clone());
                    let (s, t, y) = (free(&mut m), free(&mut m), free(&mut m));
                    m.add_constraint(0.0, s - spline, 0.0).unwrap();
                    let v = 2.0 * u - 0.25;
                    let own = v.clone() / (1.0 + (-v).exp());
                    m.add_constraint(0.0, t - own, 0.0).unwrap();
                    m.add_constraint(0.0, y - s - f.own * t, 0.0).unwrap();
                    all = all + y;
                }
                let u = free(&mut m);
                m.add_constraint(0.0, u - all, 0.0).unwrap();
                next.push(u);
            }
            before = next;
        }
        let mut goal = sign * before[0];
        if odd == Odd::Product {
            goal = goal + first[0] * first[1];
        }
        if odd == Odd::Free {
            goal = goal + m.add_var(Binary, 0.0, 1.0).unwrap();
        }
        let sense = [ObjectiveSense::Maximize, ObjectiveSense::Minimize][usize::from(sign > 0.0)];
        m.set_objective(sense, goal).unwrap();
        whole(&m)
    }
}

fn run(model: &ModelRepr) -> Option<Solution> {
    let mut opts = SolveOptions::default();
    opts.time_limit = Some(Duration::from_secs(100));
    solve(model, &opts)
}

/// What networks of many forms have as their least value is what the same networks without a model have.
#[test]
fn least_of_networks() {
    let mut state = 5;
    let mut checks = 0;
    for (k, sizes) in [
        &[1, 1][..],
        &[1, 2, 1],
        &[2, 1],
        &[2, 2, 1],
        &[1, 2, 2, 1],
        &[2, 2, 2, 1],
    ]
    .iter()
    .enumerate()
    {
        for (degree, pieces) in [(1, 3), (2, 2), (3, 3)] {
            let made = Made::any(&mut state, sizes, pieces, degree);
            let sign = if (k + degree) % 2 == 0 { 1.0 } else { -1.0 };
            let outer = (k + pieces) % 2 == 0;
            // The least of `v` is minus the most of `-v`.
            let model = made.model(outer, sign, Odd::Nothing);
            let out = run(&model).expect("read");
            let least = made.least(INF);
            let case = format!("{sizes:?} degree {degree} outer {outer} {:?}", out.status);
            assert_eq!(out.status, SolveStatus::Optimal, "{case}");
            let (v, b) = (sign * out.objective.unwrap(), sign * out.bound.unwrap());
            assert!(b <= least + 1e-9, "{case}: bound {b} above {least}");
            assert!(
                (v - least).abs() <= 1e-4 * least.abs().max(1.0),
                "{case}: {v} not {least}"
            );
            let x = out.x.as_ref().unwrap();
            let own = made.value(&x[..made.inputs], INF).unwrap();
            assert!((own - v).abs() <= 1e-7, "{case}: {own} not {v}");
            checks += 4;
        }
    }
    assert_eq!(checks, 72);
}

/// A row on a unit between is kept, and one that no point meets leaves the model to the search.
#[test]
fn rows_on_units() {
    let mut state = 11;
    let mut tight = 0;
    for _ in 0..4 {
        let made = Made::any(&mut state, &[2, 2, 1], 3, 3);
        for most in [-0.5, 0.2] {
            let least = made.least(most);
            let out = run(&made.model(true, 1.0, Odd::Most(most)));
            if least == INF {
                // That there is no point is for the search to say.
                let open = |s: Solution| s.status == SolveStatus::Unresolved && s.x.is_none();
                assert!(out.is_none_or(open));
                continue;
            }
            let out = out.expect("read");
            // The steps along one input at a time may end early at the row, so `least` is no more than near.
            let (value, x) = (out.objective.unwrap(), out.x.unwrap());
            assert!(out.bound.unwrap() <= least + 1e-9);
            assert!(
                value <= least + 1e-4 * least.abs().max(1.0),
                "{value} {least}"
            );
            let own = made.value(&x[..2], most + 1e-5).expect("the row holds");
            assert!((own - value).abs() <= 1e-7, "{own} {value}");
            assert_eq!(out.status, SolveStatus::Optimal);
            tight += usize::from(least > made.least(INF) + 1e-3);
        }
    }
    assert!(tight > 1, "{tight}");
}

/// Models that are no such network are left alone, and so is any with the switch off.
#[test]
fn others_are_left() {
    let mut state = 3;
    let made = Made::any(&mut state, &[2, 2, 1], 3, 2);
    for odd in [Odd::Product, Odd::Free] {
        assert!(run(&made.model(true, 1.0, odd)).is_none(), "{odd:?}");
    }
    let model = made.model(true, 1.0, Odd::Nothing);
    let mut opts = SolveOptions::default();
    opts.extra.layers = false;
    assert!(solve(&model, &opts).is_none());
    assert!(run(&model).is_some());
}

/// A function is nowhere below what its samples say, for curves with and without jumps.
#[test]
fn samples_are_safe() {
    let mut state = 7;
    let mut checks = 0;
    for k in 0..200 {
        let n = 1 + k % 5;
        let mut knots = vec![between(&mut state, -2.0, 0.0)];
        for _ in 0..n {
            knots.push(knots[knots.len() - 1] + between(&mut state, 0.05, 1.0));
        }
        let cubic = (0..n)
            .map(|_| [0; 4].map(|_| between(&mut state, -2.0, 2.0)))
            .collect();
        let f = Curve::of(knots.clone(), cubic, 0.0);
        let (a, b) = (unit(&mut state), unit(&mut state));
        let at = |t: f64| knots[0] + t * (knots[n] - knots[0]);
        let (low, high) = (at(a.min(b)), at(a.max(b)));
        let mut v = [0.0; Z + 1];
        let off = f.sample(low, high, &mut v);
        for _ in 0..500 {
            let t = unit(&mut state) * Z as f64;
            let i = (t as usize).min(Z - 1);
            let y = f.value(low + (high - low) * t / Z as f64);
            assert!(
                y >= v[i].min(v[i + 1]) - off - 1e-12,
                "{k}: {y} {} {} {off}",
                v[i],
                v[i + 1]
            );
            assert!(y <= v[i].max(v[i + 1]) + off + 1e-12);
            checks += 1;
        }
    }
    assert_eq!(checks, 100_000);
}
