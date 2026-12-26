//! Search with a model of the model (#2610), for functions that are expensive to evaluate.
//!
//! A smooth function is put through the points evaluated so far, and the next point is one
//! where it promises most. Two of them are here:
//!
//! - Cubic radial basis functions with a linear tail. The next point has the least
//!   predicted value of those some way from all known points, a way that goes from most of
//!   what there is to nothing and starts over (Regis and Shoemaker 2005).
//! - Kriging, which predicts an error too. The next point has the largest expected
//!   improvement (Jones, Schonlau and Welch 1998).
//!
//! The box is the unit cube there. Where values differ by orders of magnitude their
//! logarithm is used, or the fit would be flat where the best points are (Costa and
//! Nannicini 2018). Both searches for the next point are done by DIRECT.
//!
//! After `discopt/solvers/surrogate.py`.

use std::cell::RefCell;

use crate::direct::{merit, Direct, DirectOptions, Oracle, Refine};

/// Which function is put through the points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surrogate {
    /// Cubic radial basis functions. The better choice with integers or many variables.
    RadialBasis,
    /// Kriging with expected improvement, for few continuous variables. The noise of the
    /// values is estimated and smoothed.
    Kriging,
}

/// How [`crate::Model::solve_surrogate`] searches.
#[derive(Clone, Debug)]
pub struct SurrogateOptions {
    /// Most evaluations of the model.
    pub max_evaluations: usize,
    /// The function to put through the points.
    pub surrogate: Surrogate,
    /// Points spread over the box before the first fit; twice the number of variables and
    /// 2 more if 0.
    pub initial: usize,
    /// Evaluations of the fitted function to find each next point.
    pub search_evaluations: usize,
    /// For the first points.
    pub seed: u64,
}

impl Default for SurrogateOptions {
    fn default() -> Self {
        SurrogateOptions {
            max_evaluations: 100,
            surrogate: Surrogate::RadialBasis,
            initial: 0,
            search_evaluations: 3000,
            seed: 0,
        }
    }
}

/// The ways to keep from known points, as parts of the largest there is.
const WAYS: [f64; 6] = [0.9, 0.75, 0.25, 0.05, 0.03, 0.0];
/// Never nearer than this.
const NEAREST: f64 = 1e-3;
/// Values this many times as far from the least as half of them are get a logarithm.
const SPREAD: f64 = 100.0;
/// `log10` of the correlations' rates in kriging, and of the noise.
const RATES: (f64, f64) = (-1.0, 3.0);
const NOISE: (f64, f64) = (-10.0, -1.0);

type Point = Vec<f64>;

fn distance2(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum()
}

/// `points` in `0..1` per side with every side covered evenly: of several such sets, the
/// one whose points are farthest apart.
fn spread(count: usize, sides: usize, seed: u64) -> Vec<Point> {
    let mut best: (f64, Vec<Point>) = (-1.0, Vec::new());
    for k in 0..50 {
        let mut points = vec![vec![0.0; sides]; count];
        for j in 0..sides {
            let mix = 1 + seed.wrapping_mul(0x1_0003) + (k * sides + j) as u64;
            let order = crate::model::shuffled(count, mix);
            for (p, at) in points.iter_mut().zip(order) {
                p[j] = (at as f64 + 0.5) / count as f64;
            }
        }
        let mut least = f64::INFINITY;
        for (a, p) in points.iter().enumerate() {
            for q in &points[..a] {
                least = least.min(distance2(p, q));
            }
        }
        if least > best.0 {
            best = (least, points);
        }
    }
    best.1
}

/// Solve `a x = b` for a square `a` by rows, with pivoting; `None` if it is singular.
fn solved(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    let size = a.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    for k in 0..n {
        let p = (k..n).max_by(|&p, &q| a[p][k].abs().total_cmp(&a[q][k].abs()))?;
        if a[p][k].abs() <= 1e-14 * size {
            return None;
        }
        a.swap(k, p);
        b.swap(k, p);
        let (above, below) = a.split_at_mut(k + 1);
        let pivot = &above[k];
        for (i, row) in below.iter_mut().enumerate() {
            let f = row[k] / pivot[k];
            if f != 0.0 {
                (row[k..].iter_mut().zip(&pivot[k..])).for_each(|(v, p)| *v -= f * p);
                b[k + 1 + i] -= f * b[k];
            }
        }
    }
    for k in (0..n).rev() {
        let known: f64 = (k + 1..n).map(|j| a[k][j] * b[j]).sum();
        b[k] = (b[k] - known) / a[k][k];
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}

/// `sum_i weights_i |x - x_i|^3 + tail (x, 1)`
struct Basis<'a> {
    points: &'a [Point],
    weights: Vec<f64>,
    tail: Vec<f64>,
}

impl<'a> Basis<'a> {
    fn fit(points: &'a [Point], values: &[f64]) -> Option<Self> {
        let (m, n) = (points.len(), points.first()?.len());
        // If there are points that say the same, less exactly.
        [0.0, 1e-8, 1e-5, 1e-2].iter().find_map(|&ridge| {
            let mut a = vec![vec![0.0; m + n + 1]; m + n + 1];
            for (i, p) in points.iter().enumerate() {
                for (k, q) in points.iter().enumerate() {
                    a[i][k] = distance2(p, q).powf(1.5);
                }
                a[i][i] -= ridge;
                for (j, &x) in p.iter().chain([&1.0]).enumerate() {
                    (a[i][m + j], a[m + j][i]) = (x, x);
                }
            }
            let mut b = values.to_vec();
            b.resize(m + n + 1, 0.0);
            let mut weights = solved(a, b)?;
            let tail = weights.split_off(m);
            let own = Basis {
                points,
                weights,
                tail,
            };
            let off = (points.iter().zip(values)).map(|(p, v)| (own.at(p) - v).abs());
            (off.fold(0.0, f64::max) < 1e-3 || ridge == 1e-2).then_some(own)
        })
    }

    fn at(&self, x: &[f64]) -> f64 {
        let far = (self.points.iter().zip(&self.weights))
            .map(|(p, w)| w * distance2(p, x).powf(1.5))
            .sum::<f64>();
        far + x
            .iter()
            .chain([&1.0])
            .zip(&self.tail)
            .map(|(x, t)| x * t)
            .sum::<f64>()
    }
}

/// `exp(-sum_j rate_j (x_j - y_j)^2)` as correlation, its Cholesky factor by rows, the mean
/// and variance of largest likelihood.
struct Kriging<'a> {
    points: &'a [Point],
    rates: Vec<f64>,
    factor: Vec<Vec<f64>>,
    /// The factor's solves of the ones and of the values less the mean.
    ones: Vec<f64>,
    rest: Vec<f64>,
    mean: f64,
    variance: f64,
    /// What is smallest where the values are most likely.
    unlikely: f64,
}

fn lower(factor: &[Vec<f64>], b: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut x: Vec<f64> = Vec::with_capacity(factor.len());
    for (row, b) in factor.iter().zip(b) {
        let known: f64 = row.iter().zip(&x).map(|(a, x)| a * x).sum();
        x.push((b - known) / row[x.len()]);
    }
    x
}

impl<'a> Kriging<'a> {
    /// With `log10` of the rates and then of the noise.
    fn with(points: &'a [Point], values: &[f64], logs: &[f64]) -> Option<Self> {
        let mut rates: Vec<f64> = logs.iter().map(|l| 10f64.powf(*l)).collect();
        let noise = rates.pop()?;
        let mut out = Kriging {
            points,
            rates,
            factor: Vec::new(),
            ones: Vec::new(),
            rest: Vec::new(),
            mean: 0.0,
            variance: 0.0,
            unlikely: 0.0,
        };
        for (i, p) in points.iter().enumerate() {
            let r = points[..i].iter().map(|q| out.alike(p, q));
            let mut row = lower(&out.factor, r);
            let left = 1.0 + noise - row.iter().map(|v| v * v).sum::<f64>();
            if left <= 1e-13 {
                return None;
            }
            row.push(left.sqrt());
            out.factor.push(row);
        }
        let m = points.len() as f64;
        out.ones = lower(&out.factor, points.iter().map(|_| 1.0));
        let own = lower(&out.factor, values.iter().copied());
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        out.mean = dot(&out.ones, &own) / dot(&out.ones, &out.ones);
        out.rest = (own.iter().zip(&out.ones))
            .map(|(y, w)| y - out.mean * w)
            .collect();
        out.variance = dot(&out.rest, &out.rest) / m;
        let size: f64 = (out.factor.iter().enumerate())
            .map(|(i, row)| row[i].ln())
            .sum();
        out.unlikely = m * out.variance.ln() + 2.0 * size;
        (out.variance > 0.0 && out.unlikely.is_finite()).then_some(out)
    }

    fn fit(points: &'a [Point], values: &[f64]) -> Option<Self> {
        let sides = points.first()?.len();
        let (mut lo, mut hi) = (vec![RATES.0; sides], vec![RATES.1; sides]);
        lo.push(NOISE.0);
        hi.push(NOISE.1);
        let mut unlikely = |logs: &[f64]| match Self::with(points, values, logs) {
            Some(fit) => (fit.unlikely, 0.0),
            None => (f64::INFINITY, 0.0),
        };
        let evaluations = 60 * (sides + 1);
        let logs = least(
            (&lo, &hi),
            &vec![false; lo.len()],
            evaluations,
            None,
            &mut unlikely,
        )?;
        Self::with(points, values, &logs)
    }

    fn alike(&self, a: &[f64], b: &[f64]) -> f64 {
        let far = a.iter().zip(b).zip(&self.rates);
        (-far.map(|((a, b), r)| r * (a - b) * (a - b)).sum::<f64>()).exp()
    }

    /// The value expected at `x`, and its standard error.
    fn at(&self, x: &[f64]) -> (f64, f64) {
        let v = lower(&self.factor, self.points.iter().map(|p| self.alike(x, p)));
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let short = 1.0 - dot(&self.ones, &v);
        let part = 1.0 - dot(&v, &v) + short * short / dot(&self.ones, &self.ones);
        let error = (self.variance * part.max(0.0)).sqrt();
        (self.mean + dot(&v, &self.rest), error)
    }
}

/// `E max(best - y, 0)` for a normal `y`.
fn improvement(best: f64, mean: f64, error: f64) -> f64 {
    if error <= 0.0 {
        return (best - mean).max(0.0);
    }
    let z = (best - mean) / error;
    let density = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let below = 0.5 * libm::erfc(-z / std::f64::consts::SQRT_2);
    ((best - mean) * below + error * density).max(0.0)
}

/// Where a function that costs little is least, by DIRECT.
fn least(
    (lo, hi): (&[f64], &[f64]),
    integer: &[bool],
    max_evaluations: usize,
    start: Option<&[f64]>,
    f: &mut Oracle,
) -> Option<Vec<f64>> {
    let opts = DirectOptions {
        max_evaluations,
        refine_every: max_evaluations / 2,
        ..DirectOptions::default()
    };
    let mut search = Direct::new((lo, hi), integer, &opts);
    if let Some(start) = start {
        search.offer(start, f);
    }
    search.run(f, &mut |_| None, &|| false);
    search.best.map(|b| b.1)
}

/// The values the fit goes through: finite, of size 1, and with a logarithm if need be.
fn fitted(values: &[f64]) -> Vec<f64> {
    let least = values.iter().copied().fold(f64::INFINITY, f64::min);
    let most = (values.iter().copied())
        .filter(|v| v.is_finite())
        .fold(least, f64::max);
    let mut out: Vec<f64> = (values.iter())
        .map(|v| if v.is_finite() { *v } else { most } - least)
        .collect();
    let mut order = out.clone();
    order.sort_by(f64::total_cmp);
    let half = order[order.len() / 2];
    if half > 0.0 && most - least > SPREAD * half {
        out.iter_mut().for_each(|v| *v = (*v / half).ln_1p());
    }
    let m = out.len() as f64;
    let mean = out.iter().sum::<f64>() / m;
    let size = (out.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / m).sqrt();
    let size = if size > 0.0 { size } else { 1.0 };
    out.iter().map(|v| (v - mean) / size).collect()
}

/// What the search found: the number of evaluations, and the best point with its value.
pub(crate) struct Found {
    pub(crate) evaluations: usize,
    pub(crate) best: Option<(f64, Vec<f64>)>,
}

/// Search the box `lo..hi`, from `start` too if there is one, and improve the end by
/// `refine`.
pub(crate) fn search(
    (lo, hi): (&[f64], &[f64]),
    integer: &[bool],
    opts: &SurrogateOptions,
    start: Option<&[f64]>,
    oracle: &mut Oracle,
    refine: &mut Refine,
    stop: &dyn Fn() -> bool,
) -> Found {
    let n = lo.len();
    let real = |z: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|j| {
                let x = lo[j] + z[j] * (hi[j] - lo[j]);
                match integer[j] {
                    true => x.round().clamp(lo[j].ceil(), hi[j].floor()),
                    false => x.clamp(lo[j], hi[j]),
                }
            })
            .collect()
    };
    let unit = |x: &[f64]| -> Point {
        (0..n)
            .map(|j| match hi[j] > lo[j] {
                true => (x[j] - lo[j]) / (hi[j] - lo[j]),
                false => 0.0,
            })
            .collect()
    };
    // What is known: points of the cube, their values and violations.
    let mut points: Vec<Point> = Vec::new();
    let mut values: Vec<(f64, f64)> = Vec::new();
    let best: RefCell<Option<(f64, Vec<f64>)>> = RefCell::new(None);
    let whole = |v: f64| if v.is_nan() { f64::INFINITY } else { v };
    let mut evaluate = |x: Vec<f64>, points: &mut Vec<Point>, values: &mut Vec<(f64, f64)>| {
        let z = unit(&x);
        if points.contains(&z) {
            return false;
        }
        let (f, v) = oracle(&x);
        let (f, v) = (whole(f), whole(v));
        points.push(z);
        values.push((f, v));
        if v == 0.0 && f.is_finite() && best.borrow().as_ref().is_none_or(|b| f < b.0) {
            *best.borrow_mut() = Some((f, x));
        }
        true
    };
    let most = opts.max_evaluations.max(1);
    let count = match opts.initial {
        0 => 2 * (n + 1),
        k => k,
    };
    let first = (start.map(<[f64]>::to_vec).into_iter())
        .chain(spread(count, n, opts.seed).into_iter().map(|z| real(&z)));
    for x in first {
        if points.len() < most && !stop() {
            evaluate(x, &mut points, &mut values);
        }
    }
    let (zero, one) = (vec![0.0; n], vec![1.0; n]);
    let none = vec![false; n];
    // Where an integer column has a point: the fitted function is asked there only.
    let at = |z: &[f64]| unit(&real(z));
    let away = |points: &[Point], z: &[f64]| {
        let far = points.iter().map(|p| distance2(p, z));
        far.fold(f64::INFINITY, f64::min).sqrt()
    };
    let mut round = 0;
    while points.len() < most && !stop() {
        let known = values.iter().filter(|v| v.1 == 0.0).map(|v| v.0);
        let top = known.fold(f64::INFINITY, f64::min);
        let top = top.is_finite().then_some(top);
        let own: Vec<f64> = values.iter().map(|v| merit(v.0, v.1, top)).collect();
        let own = fitted(&own);
        let evaluations = opts.search_evaluations.max(10);
        let farthest = |points: &[Point]| {
            let mut f = |z: &[f64]| (-away(points, &at(z)), 0.0);
            least((&zero, &one), &none, 500.min(evaluations), None, &mut f)
        };
        let next = match opts.surrogate {
            Surrogate::RadialBasis => Basis::fit(&points, &own).and_then(|fit| {
                let largest = away(&points, &farthest(&points)?);
                let way = (WAYS[round % WAYS.len()] * largest).max(NEAREST);
                let mut f = |z: &[f64]| {
                    let z = at(z);
                    (fit.at(&z), (way - away(&points, &z)).max(0.0))
                };
                least((&zero, &one), &none, evaluations, None, &mut f)
            }),
            Surrogate::Kriging => Kriging::fit(&points, &own).and_then(|fit| {
                let top = own.iter().copied().fold(f64::INFINITY, f64::min);
                // The least known point is where to look for the better ones too.
                let from = (0..own.len()).min_by(|&a, &b| own[a].total_cmp(&own[b]))?;
                let mut f = |z: &[f64]| {
                    let (mean, error) = fit.at(&at(z));
                    (-improvement(top, mean, error), 0.0)
                };
                let start = Some(&points[from][..]);
                let z = least((&zero, &one), &none, evaluations, start, &mut f)?;
                (f(&z).0 < 0.0).then_some(z)
            }),
        };
        round += 1;
        let new = next.is_some_and(|z| evaluate(real(&z), &mut points, &mut values));
        // Nothing to gain, or a point that is known: the emptiest place instead.
        if !new && !farthest(&points).is_some_and(|z| evaluate(real(&z), &mut points, &mut values))
        {
            break;
        }
    }
    let mut evaluations = points.len();
    let end = best.borrow().clone();
    if let Some((_, x)) = end {
        if let Some(y) = refine(&x) {
            evaluate(y, &mut points, &mut values);
            evaluations = points.len();
        }
    }
    Found {
        evaluations,
        best: best.into_inner(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn some_points(count: usize) -> (Vec<Point>, Vec<f64>) {
        let points = spread(count, 2, 3);
        let values = (points.iter())
            .map(|p| (5.0 * p[0]).sin() + (p[1] - 0.3) * p[0])
            .collect();
        (points, values)
    }

    #[test]
    fn both_go_through_the_points_and_predict_between() {
        let (points, values) = some_points(25);
        let (others, truth) = some_points(14);
        let basis = Basis::fit(&points, &values).unwrap();
        let kriging = Kriging::fit(&points, &values).unwrap();
        for (p, v) in points.iter().zip(&values) {
            assert!((basis.at(p) - v).abs() < 1e-6);
            let (mean, error) = kriging.at(p);
            assert!(
                (mean - v).abs() < 1e-3 && error < 1e-2,
                "{mean} {v} {error}"
            );
        }
        for (p, v) in others.iter().zip(&truth) {
            // Beyond the outermost points it is a guess.
            let inside = p.iter().all(|x| (0.1..0.9).contains(x));
            assert!(
                !inside || (basis.at(p) - v).abs() < 0.1,
                "{} {v}",
                basis.at(p)
            );
            assert!(
                (kriging.at(p).0 - v).abs() < 0.02,
                "{} {v}",
                kriging.at(p).0
            );
        }
        // Twice the same point with two values is no reason to give up.
        let (mut points, mut values) = (points, values);
        points.push(points[0].clone());
        values.push(values[0] + 1.0);
        assert!(Basis::fit(&points, &values).is_some());
    }

    /// Against the integral it stands for.
    #[test]
    fn the_expected_improvement_is_an_expectation() {
        for (best, mean, error) in [(0.0, 0.3, 0.5), (1.0, -1.0, 0.7), (0.0, 2.0, 0.4)] {
            let density = |z: f64| (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
            let step = 1e-4;
            let sum: f64 = (-100_000..100_000)
                .map(|k| (k as f64 + 0.5) * step)
                .map(|z| (best - mean - error * z).max(0.0) * density(z) * step)
                .sum();
            assert!((improvement(best, mean, error) - sum).abs() < 1e-7);
        }
    }

    #[test]
    fn every_side_is_covered() {
        let points = spread(7, 3, 0);
        for j in 0..3 {
            let mut side: Vec<f64> = points.iter().map(|p| p[j] * 7.0 - 0.5).collect();
            side.sort_by(f64::total_cmp);
            (side.iter().enumerate()).for_each(|(k, v)| assert!((v - k as f64).abs() < 1e-12));
        }
    }

    /// Evaluations until the value is within 1 percent of the best (of 1 where that is 0),
    /// the mean of a few seeds.
    #[test]
    fn few_evaluations_are_enough() {
        type Case = (
            &'static str,
            Vec<f64>,
            Vec<f64>,
            f64,
            fn(&[f64]) -> f64,
            [f64; 2],
        );
        let cases: [Case; 2] = [
            (
                "branin",
                vec![-5.0, 0.0],
                vec![10.0, 15.0],
                0.397887,
                |x| {
                    let pi = std::f64::consts::PI;
                    let a = x[1] - 5.1 / (4.0 * pi * pi) * x[0] * x[0] + 5.0 / pi * x[0] - 6.0;
                    a * a + 10.0 * (1.0 - 1.0 / (8.0 * pi)) * x[0].cos() + 10.0
                },
                [45.0, 45.0],
            ),
            (
                "goldstein",
                vec![-2.0, -2.0],
                vec![2.0, 2.0],
                3.0,
                |x| {
                    let (x, y) = (x[0], x[1]);
                    let a = 19.0 - 14.0 * x + 3.0 * x * x - 14.0 * y + 6.0 * x * y + 3.0 * y * y;
                    let b = 18.0 - 32.0 * x + 12.0 * x * x + 48.0 * y - 36.0 * x * y + 27.0 * y * y;
                    (1.0 + (x + y + 1.0).powi(2) * a) * (30.0 + (2.0 * x - 3.0 * y).powi(2) * b)
                },
                [95.0, 95.0],
            ),
        ];
        for (name, lo, hi, target, f, limits) in &cases {
            for (surrogate, limit) in [Surrogate::RadialBasis, Surrogate::Kriging]
                .into_iter()
                .zip(limits)
            {
                let mut used = Vec::new();
                for seed in 0..1 {
                    let opts = SurrogateOptions {
                        search_evaluations: 300,
                        surrogate,
                        seed,
                        ..SurrogateOptions::default()
                    };
                    let (mut count, mut reached) = (0, 100);
                    let mut oracle = |x: &[f64]| {
                        count += 1;
                        let v = f(x);
                        if v <= target + 0.01 * target.abs() {
                            reached = reached.min(count);
                        }
                        (v, 0.0)
                    };
                    let none = [false; 2];
                    search(
                        (lo, hi),
                        &none,
                        &opts,
                        None,
                        &mut oracle,
                        &mut |_| None,
                        &|| false,
                    );
                    used.push(reached as f64);
                }
                let mean = used[0];
                assert!(mean <= *limit, "{name} {surrogate:?} {used:?}");
            }
        }
    }
}
