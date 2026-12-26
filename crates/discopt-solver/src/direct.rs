//! DIRECT: search a box by evaluating points only (#2610).
//!
//! The box is cut into smaller ones, each known by the value at its middle. A box is cut
//! next if it could hold the best point for some Lipschitz constant: of the boxes of each
//! size the best, those on the lower right hull of value over size (Jones, Perttunen and
//! Stuckman 1993). One long side is cut in three at a time, and one box per size is
//! taken (Jones 2001, Jones and Martins 2021). Infeasible points rank by their violation
//! until there is a feasible one, and then by the objective, the violation and the
//! distance from the best value together (DIRECT-GLce, Stripinis, Paulavicius and
//! Zilinskas 2019).
//!
//! It proves nothing. It is for functions that can be evaluated and nothing else; a model
//! written out in full is better served by [`crate::Model::solve`].
//!
//! After `discopt/solvers/direct.py`.

use discopt_core::clock::Instant;
use std::collections::{BTreeMap, HashMap};

/// How [`crate::Model::solve_direct`] searches.
#[derive(Clone, Debug)]
pub struct DirectOptions {
    /// Most evaluations. A point asked for twice counts once.
    pub max_evaluations: usize,
    /// How much better than the best value a box must be able to be, relative to it.
    pub epsilon: f64,
    /// Also cut boxes near the best point. Better with many local optima, slower with one.
    pub near_best: bool,
    /// Improve the best point after this many evaluations each: by the local solver, or by
    /// steps along the axes where that does not help. 0 never does.
    pub refine_every: usize,
}

impl Default for DirectOptions {
    fn default() -> Self {
        DirectOptions {
            max_evaluations: 5000,
            epsilon: 1e-4,
            near_best: false,
            refine_every: 100,
        }
    }
}

/// The objective, to be small, and by how much the constraints are broken, at a point.
/// A value that is not a number counts as infinite.
pub(crate) type Oracle<'a> = dyn FnMut(&[f64]) -> (f64, f64) + 'a;
/// Improves a point: a better one, or `None`.
pub(crate) type Refine<'a> = dyn FnMut(&[f64]) -> Option<Vec<f64>> + 'a;

/// A violation of this size is none.
const NONE: f64 = 1e-6;
/// Boxes this small are not cut.
const SMALLEST: f64 = 6e-17;

/// What points are compared by, given the best feasible value: the violation while there is
/// none, then the value and by how much a point is broken.
pub(crate) fn merit(value: f64, violation: f64, best: Option<f64>) -> f64 {
    match best {
        None => violation,
        Some(_) if violation == 0.0 => value,
        Some(best) if value.is_finite() => value + violation + (value - best).abs(),
        Some(_) => f64::INFINITY,
    }
}

struct Part {
    middle: Vec<f64>,
    /// How often each side was cut in three.
    cuts: Vec<u32>,
    value: f64,
    violation: f64,
}

impl Part {
    /// From the middle to a corner.
    fn size(&self) -> f64 {
        let square = |t: &u32| 9f64.powi(-(*t as i32));
        // Sorted, so that equal sizes have equal bits.
        let mut cuts = self.cuts.clone();
        cuts.sort_unstable();
        0.5 * cuts.iter().rev().map(square).sum::<f64>().sqrt()
    }
}

/// The search and what it found.
pub(crate) struct Direct<'a> {
    lo: &'a [f64],
    hi: &'a [f64],
    integer: &'a [bool],
    opts: &'a DirectOptions,
    parts: Vec<Part>,
    /// Cuts of each side in all boxes.
    cut: Vec<usize>,
    known: HashMap<Vec<u64>, (f64, f64)>,
    pub(crate) evaluations: usize,
    pub(crate) best: Option<(f64, Vec<f64>)>,
    /// The point nearest to feasible.
    nearest: (f64, Vec<f64>),
}

impl<'a> Direct<'a> {
    /// `lo..hi` must be finite, and hold an integer where `integer`.
    pub(crate) fn new(
        (lo, hi): (&'a [f64], &'a [f64]),
        integer: &'a [bool],
        opts: &'a DirectOptions,
    ) -> Self {
        Direct {
            lo,
            hi,
            integer,
            opts,
            parts: Vec::new(),
            cut: vec![0; lo.len()],
            known: HashMap::new(),
            evaluations: 0,
            best: None,
            nearest: (f64::INFINITY, Vec::new()),
        }
    }

    fn point(&self, unit: &[f64]) -> Vec<f64> {
        (0..unit.len())
            .map(|j| {
                let x = self.lo[j] + unit[j] * (self.hi[j] - self.lo[j]);
                match self.integer[j] {
                    true => x.round().clamp(self.lo[j].ceil(), self.hi[j].floor()),
                    false => x.clamp(self.lo[j], self.hi[j]),
                }
            })
            .collect()
    }

    fn evaluate(&mut self, x: &[f64], oracle: &mut Oracle) -> (f64, f64) {
        let key: Vec<u64> = x.iter().map(|v| (v + 0.0).to_bits()).collect();
        if let Some(&known) = self.known.get(&key) {
            return known;
        }
        let whole = |v: f64| if v.is_nan() { f64::INFINITY } else { v };
        let (value, violation) = oracle(x);
        let (value, violation) = (whole(value), whole(violation));
        self.evaluations += 1;
        self.known.insert(key, (value, violation));
        if violation < self.nearest.0 {
            self.nearest = (violation, x.to_vec());
        }
        let better = self.best.as_ref().is_none_or(|b| value < b.0);
        if violation <= NONE && value.is_finite() && better {
            self.best = Some((value, x.to_vec()));
        }
        (value, violation)
    }

    /// A point of the box to begin with.
    pub(crate) fn offer(&mut self, x: &[f64], oracle: &mut Oracle) {
        self.evaluate(x, oracle);
    }

    /// What boxes and points are compared by.
    fn rank(&self, value: f64, violation: f64) -> f64 {
        let best = self.best.as_ref().map(|b| b.0);
        merit(value, if violation <= NONE { 0.0 } else { violation }, best)
    }

    /// The boxes to cut.
    fn select(&self) -> Vec<usize> {
        let rank = |i: usize| self.rank(self.parts[i].value, self.parts[i].violation);
        let mut levels: BTreeMap<u64, usize> = BTreeMap::new();
        let size: Vec<f64> = self.parts.iter().map(Part::size).collect();
        for (i, size) in size.iter().enumerate() {
            // The bits of positive numbers have their order.
            let own = levels.entry(size.to_bits()).or_insert(i);
            if rank(i) < rank(*own) {
                *own = i;
            }
        }
        let levels: Vec<(f64, f64, usize)> =
            (levels.values()).map(|&i| (size[i], rank(i), i)).collect();
        let least = levels.iter().map(|l| l.1).fold(f64::INFINITY, f64::min);
        let mut out = hull(&levels, self.opts.epsilon, least);
        if self.opts.near_best {
            out.extend(self.nearby(&size));
            out.sort_unstable();
            out.dedup();
        }
        out
    }

    /// Of each size the box nearest to the best point, as long as it is nearer than every
    /// larger one.
    fn nearby(&self, size: &[f64]) -> Vec<usize> {
        let anchor = self.best.as_ref().map_or(&self.nearest.1, |b| &b.1);
        if anchor.is_empty() {
            return Vec::new();
        }
        let away = |i: usize| -> f64 {
            let width = |j: usize| (self.hi[j] - self.lo[j]).max(f64::MIN_POSITIVE);
            (0..anchor.len())
                .map(|j| (anchor[j] - self.lo[j]) / width(j) - self.parts[i].middle[j])
                .map(|d| d * d)
                .sum()
        };
        let mut order: Vec<(f64, f64, usize)> =
            (0..size.len()).map(|i| (size[i], away(i), i)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.total_cmp(&b.1)));
        let mut nearest = f64::INFINITY;
        order.retain(|o| {
            let nearer = o.1 < nearest;
            nearest = nearest.min(o.1);
            nearer
        });
        order.into_iter().map(|o| o.2).collect()
    }

    /// The side of a box to cut: of the longest that can be, the one cut least so far.
    fn side(&self, i: usize) -> Option<usize> {
        let cuts = &self.parts[i].cuts;
        (0..cuts.len())
            .filter(|&j| {
                let width = (self.hi[j] - self.lo[j]) * 3f64.powi(-(cuts[j] as i32));
                width > 0.0 && (!self.integer[j] || width >= 1.0)
            })
            .min_by_key(|&j| (cuts[j], self.cut[j], j))
    }

    /// Search until the evaluations are used up, `stop` says so, or no box is worth
    /// cutting.
    pub(crate) fn run(
        &mut self,
        oracle: &mut Oracle,
        refine: &mut Refine,
        stop: &dyn Fn() -> bool,
    ) {
        let most = self.opts.max_evaluations.max(1);
        let middle = vec![0.5; self.lo.len()];
        let (value, violation) = self.evaluate(&self.point(&middle), oracle);
        let cuts = vec![0; middle.len()];
        self.parts.push(Part {
            middle,
            cuts,
            value,
            violation,
        });
        let every = self.opts.refine_every;
        let mut refine_at = every;
        'search: while self.evaluations < most && !stop() {
            let before = self.evaluations;
            for i in self.select() {
                if self.evaluations + 2 > most || stop() {
                    break 'search;
                }
                let Some(j) = self.side(i) else { continue };
                self.cut[j] += 1;
                self.parts[i].cuts[j] += 1;
                let by = 3f64.powi(-(self.parts[i].cuts[j] as i32));
                for by in [-by, by] {
                    let mut middle = self.parts[i].middle.clone();
                    middle[j] = (middle[j] + by).clamp(0.0, 1.0);
                    let (value, violation) = self.evaluate(&self.point(&middle), oracle);
                    let cuts = self.parts[i].cuts.clone();
                    self.parts.push(Part {
                        middle,
                        cuts,
                        value,
                        violation,
                    });
                }
            }
            if self.evaluations == before {
                break; // every new middle is a point known already
            }
            if every > 0 && self.evaluations >= refine_at {
                self.improve(oracle, refine, stop);
                refine_at = self.evaluations + every;
            }
        }
        if every > 0 && !stop() {
            self.improve(oracle, refine, stop);
        }
    }

    /// A local search from the best point.
    fn improve(&mut self, oracle: &mut Oracle, refine: &mut Refine, stop: &dyn Fn() -> bool) {
        let Some((before, x)) = self.best.clone() else {
            return;
        };
        if let Some(y) = refine(&x) {
            self.evaluate(&y, oracle);
        }
        if self.best.as_ref().is_some_and(|b| b.0 < before) {
            return;
        }
        // Steps along the axes, halved when none helps.
        let free: Vec<usize> = (0..x.len())
            .filter(|&j| !self.integer[j] && self.lo[j] < self.hi[j])
            .collect();
        let most = self
            .opts
            .max_evaluations
            .min(self.evaluations + 200 * free.len());
        let mut step = 0.05;
        while step > 1e-9 {
            let mut better = false;
            for &j in &free {
                for by in [-step, step] {
                    if self.evaluations >= most || stop() {
                        return;
                    }
                    let (value, mut x) = self.best.clone().expect("there is one");
                    let to = x[j] + by * (self.hi[j] - self.lo[j]);
                    x[j] = to.clamp(self.lo[j], self.hi[j]);
                    self.evaluate(&x, oracle);
                    better |= self.best.as_ref().is_some_and(|b| b.0 < value);
                }
            }
            if !better {
                step /= 2.0;
            }
        }
    }
}

/// Of `(size, value, name)` by size, the names that are least in `value - k size` for some
/// `k > 0`, and there below `least` by `epsilon` of it.
fn hull(levels: &[(f64, f64, usize)], epsilon: f64, least: f64) -> Vec<usize> {
    let mut hull: Vec<(f64, f64, usize)> = Vec::new();
    for &p in levels.iter().filter(|l| l.1.is_finite()) {
        while let [.., a, b] = hull[..] {
            if (b.1 - a.1) * (p.0 - a.0) < (p.1 - a.1) * (b.0 - a.0) {
                break;
            }
            hull.pop();
        }
        hull.push(p);
    }
    // From the least value on, the last of equals, the slopes are positive.
    let start = (0..hull.len())
        .rev()
        .min_by(|&a, &b| hull[a].1.total_cmp(&hull[b].1));
    let hull = &hull[start.unwrap_or(0)..];
    let wanted = least - epsilon * least.abs() + 1e-12;
    (0..hull.len())
        .filter(|&k| hull[k].0 >= SMALLEST)
        .filter(|&k| match hull.get(k + 1) {
            None => true, // the largest: any slope will do
            Some(next) => {
                let slope = (next.1 - hull[k].1) / (next.0 - hull[k].0);
                hull[k].1 - slope * hull[k].0 <= wanted
            }
        })
        .map(|k| hull[k].2)
        .collect()
}

/// Whether `deadline` is over.
pub(crate) fn over(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() >= d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hull against a sweep over slopes.
    #[test]
    fn the_hull_holds_what_some_slope_prefers() {
        let mut state = 11u64;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        for _ in 0..200 {
            let levels: Vec<(f64, f64, usize)> = (0..8)
                .map(|i| (0.1 * (i + 1) as f64, unit() * 4.0 - 1.0, i))
                .collect();
            let least = levels.iter().map(|l| l.1).fold(f64::INFINITY, f64::min);
            // No demand on the improvement.
            let own = hull(&levels, -1e9, least.abs().max(1.0));
            let mut swept: Vec<usize> = (1..40_000)
                .map(|k| 1.0003f64.powi(k - 20_000))
                .map(|k| {
                    let at = |l: &&(f64, f64, usize)| l.1 - k * l.0;
                    levels
                        .iter()
                        .min_by(|a, b| at(a).total_cmp(&at(b)))
                        .unwrap()
                        .2
                })
                .collect();
            swept.sort_unstable();
            swept.dedup();
            assert_eq!(own, swept, "{levels:?}");
        }
    }

    fn search(
        (lo, hi): (&[f64], &[f64]),
        integer: &[bool],
        opts: &DirectOptions,
        f: impl Fn(&[f64]) -> (f64, f64),
    ) -> (f64, Vec<f64>, usize) {
        let mut d = Direct::new((lo, hi), integer, opts);
        d.run(&mut |x| f(x), &mut |_| None, &|| false);
        let (value, x) = d.best.expect("a point");
        assert_eq!(f(&x).0, value);
        (value, x, d.evaluations)
    }

    /// The counts of Jones and Martins for the revised method are 479 and 193 with ties
    /// and without; a different stop makes it more here, not another order.
    #[test]
    fn a_plane_and_a_function_with_several_valleys() {
        let opts = DirectOptions {
            max_evaluations: 400,
            refine_every: 0,
            ..DirectOptions::default()
        };
        let plane = |x: &[f64]| (1.0 + x.iter().sum::<f64>(), 0.0);
        let (value, _, _) = search((&[0.0; 5], &[1.0; 5]), &[false; 5], &opts, plane);
        assert!(value < 1.03, "{value}");
        let branin = |x: &[f64]| {
            let pi = std::f64::consts::PI;
            let a = x[1] - 5.1 / (4.0 * pi * pi) * x[0] * x[0] + 5.0 / pi * x[0] - 6.0;
            (
                a * a + 10.0 * (1.0 - 1.0 / (8.0 * pi)) * x[0].cos() + 10.0,
                0.0,
            )
        };
        for near_best in [false, true] {
            let opts = DirectOptions {
                near_best,
                refine_every: 100,
                ..opts.clone()
            };
            let (value, _, used) =
                search((&[-5.0, 0.0], &[10.0, 15.0]), &[false; 2], &opts, branin);
            assert!(value < 0.397888 && used <= 400, "{value} {used}");
        }
    }

    /// Integers, a constraint, and places where there is no value.
    #[test]
    fn integers_and_a_constraint() {
        let opts = DirectOptions::default();
        let f = |x: &[f64]| {
            let value = if x[0] == 3.0 {
                f64::NAN
            } else {
                (x[0] - 3.2).powi(2) + x[1]
            };
            (value, (2.0 - x[0] * x[1]).max(0.0))
        };
        let (value, x, used) = search((&[0.0, 0.0], &[9.0, 4.0]), &[true, false], &opts, f);
        // `x0 = 4`: 0.64 + 0.5. `x0 = 2`: 1.44 + 1.
        assert_eq!(x[0], 4.0);
        assert!((value - 1.14).abs() < 1e-4 && used <= 5000, "{value}");
        let all = |x: &[f64]| (x[0] * x[0] - 5.0 * x[0], 0.0);
        let (value, _, used) = search((&[0.0], &[9.0]), &[true], &opts, all);
        assert!(value == -6.0 && used <= 10, "{value} {used}");
    }
}
