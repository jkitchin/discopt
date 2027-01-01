//! Ends of variables from the ratios of neighbours.
//!
//! In a row such as `c x1 x3 <= x1 x2 + x2 x3`, which says that the outline of a cam is convex, every term is
//! a product of two of three variables. Bound tightening sees products of intervals there and
//! finds little. Divided by `x1 x3` the same row is
//!
//! ```text
//! c <= x2 / x3 + x2 / x1
//! ```
//!
//! and has each ratio of two neighbours once. If these have ends of their own, a bound of one
//! ratio gives one of the next, along the whole chain, and `x2 = (x2 / x1) x1` turns them into ends of the
//! variables. So every positive variable next to another one in such a row gets a ratio with it,
//! with 1 as a variable too, and the ends of both are tightened together with the linear rows. In
//! a model that asks for the largest outline that alone can be the proof, where a tree splits
//! every variable (`docs/dev/performance-plan.md`, section 319).

use crate::timestep::{power_of, read, Read};
use discopt_core::bnb::spatial_solve::SolveOptions;
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ModelRepr, VarType};
use std::collections::{BTreeMap, VecDeque};

/// Highest degree of a row.
const DEGREE: usize = 4;
/// Most terms of a row that gets ratios.
const TERMS: usize = 12;
/// Least change of an end that is passed on, of its size.
const LEAST: f64 = 1e-10;
/// Most changes of an end for each item.
const CHANGES: usize = 5_000;
/// By which part an interval has to get narrower to count.
const COUNTS: f64 = 0.01;
/// What is left beside an end for points that miss a row by rounding, of its size.
const ROOM: f64 = 1e-9;

type Iv = (f64, f64);

const OPEN: Iv = (f64::NEG_INFINITY, f64::INFINITY);

/// Without what rounding may have taken.
fn out((lo, hi): Iv) -> Iv {
    if lo.is_nan() || hi.is_nan() {
        return OPEN;
    }
    (lo.next_down(), hi.next_up())
}

fn plus(a: Iv, b: Iv) -> Iv {
    out((a.0 + b.0, a.1 + b.1))
}

fn minus(a: Iv) -> Iv {
    (-a.1, -a.0)
}

fn times(a: Iv, b: Iv) -> Iv {
    let all = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
    // `0 * inf` is 0 for intervals.
    let all = all.map(|v| if v.is_nan() { 0.0 } else { v });
    out((
        all.iter().copied().fold(f64::INFINITY, f64::min),
        all.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    ))
}

/// `1 / a`; everything if 0 is in it or an end.
fn inverse(a: Iv) -> Iv {
    if a.0 > 0.0 || a.1 < 0.0 {
        out((1.0 / a.1, 1.0 / a.0))
    } else {
        OPEN
    }
}

/// `a / b`; everything if 0 is in `b`, also for an `a` of 0.
fn over(a: Iv, b: Iv) -> Iv {
    match inverse(b) {
        OPEN => OPEN,
        by => times(a, by),
    }
}

fn meet(a: Iv, b: Iv) -> Iv {
    (a.0.max(b.0), a.1.min(b.1))
}

/// `own + sum_k c_k v_k` with `v_k` the values of `of`, in `to`.
struct Sum {
    own: Iv,
    of: Vec<(Iv, usize)>,
    to: Iv,
}

/// What ties values to each other.
enum Tie {
    Sum(Sum),
    /// Value `r` is `a / b`, both positive.
    Ratio {
        r: usize,
        a: usize,
        b: usize,
    },
}

struct Ties {
    /// The variables, the number 1, and the ratios.
    values: Vec<Iv>,
    ties: Vec<Tie>,
}

/// A product of variables, in order; the 1 is the last of them.
type Product = Vec<usize>;

/// A row as products with their factors; `None` if a term is something else.
fn products(model: &ModelRepr, row: &[Read], rhs: f64) -> Option<BTreeMap<Product, Iv>> {
    let mut all: BTreeMap<Product, Iv> = BTreeMap::new();
    let mut add = |on: Product, c: Iv| {
        let own = all.entry(on).or_insert((0.0, 0.0));
        *own = if *own == (0.0, 0.0) { c } else { plus(*own, c) };
    };
    for (t, _) in row {
        let point = |v: &f64| (*v, *v);
        let num = t.num.iter().map(point).reduce(times).unwrap_or((1.0, 1.0));
        let den = t.den.iter().map(|v| inverse(point(v))).reduce(times);
        let mut on = Product::new();
        for &f in &t.of {
            let (j, p) = power_of(&model.arena, f).filter(|&(_, p)| p > 0.0)?;
            on.extend(std::iter::repeat_n(j, p as usize));
        }
        if on.len() > DEGREE {
            return None;
        }
        on.sort_unstable();
        add(on, den.map_or(num, |den| times(num, den)));
    }
    if rhs != 0.0 {
        add(Product::new(), (-rhs, -rhs));
    }
    Some(all)
}

/// `a / b` if these products have all but one factor in common.
fn ratio(a: &[usize], b: &[usize]) -> Option<(usize, usize)> {
    let (mut i, mut j) = (0, 0);
    let (mut more, mut less) = (None, None);
    while i < a.len() || j < b.len() {
        match (a.get(i), b.get(j)) {
            (Some(x), Some(y)) if x == y => (i, j) = (i + 1, j + 1),
            (Some(x), y) if y.is_none_or(|y| x < y) => {
                if more.replace(*x).is_some() {
                    return None;
                }
                i += 1;
            }
            (_, Some(y)) => {
                if less.replace(*y).is_some() {
                    return None;
                }
                j += 1;
            }
            _ => return None,
        }
    }
    more.zip(less)
}

impl Ties {
    /// `None` if no row gets a ratio of two variables.
    fn of(model: &ModelRepr) -> Option<Ties> {
        if !model.variables.iter().all(|v| v.size == 1) {
            return None;
        }
        let one = model.n_vars;
        let mut values: Vec<Iv> = (model.variables.iter())
            .map(|v| (v.lb[0], v.ub[0]))
            .collect();
        values.push((1.0, 1.0));
        let mut ties = Vec::new();
        let mut ratios: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let (_, rows) = read(model)?;
        for (row, c) in rows.iter().zip(&model.constraints) {
            let Some(all) = products(model, row, c.rhs) else {
                continue;
            };
            let to = match c.sense {
                ConstraintSense::Le => (f64::NEG_INFINITY, 0.0),
                ConstraintSense::Ge => (0.0, f64::INFINITY),
                ConstraintSense::Eq => (0.0, 0.0),
            };
            let degree = all.keys().map(Vec::len).max()?;
            if degree < 2 {
                let own = all.get(&Product::new()).copied().unwrap_or((0.0, 0.0));
                let of = all.iter().filter(|(on, _)| !on.is_empty());
                let of = of.map(|(on, &c)| (c, on[0])).collect();
                ties.push(Tie::Sum(Sum { own, of, to }));
                continue;
            }
            if all.len() > TERMS || all.len() < 3 {
                continue;
            }
            // With the 1 as a factor all products have the same length.
            let all: Vec<(Product, Iv)> = (all.into_iter())
                .map(|(mut on, c)| {
                    on.resize(degree, one);
                    (on, c)
                })
                .collect();
            for (by, own) in &all {
                if !by.iter().all(|&j| values[j].0 > 0.0) {
                    continue;
                }
                let others = all.iter().filter(|(on, _)| on != by);
                let of: Option<Vec<(Iv, (usize, usize))>> = others
                    .map(|(on, c)| {
                        let (a, b) = ratio(on, by)?;
                        (values[a].0 > 0.0).then_some((*c, (a, b)))
                    })
                    .collect();
                let Some(of) = of.filter(|of| of.iter().any(|(_, (a, b))| *a != one && *b != one))
                else {
                    continue;
                };
                let of = of.into_iter().map(|(c, (a, b))| {
                    let at = *ratios.entry((a, b)).or_insert_with(|| {
                        if b == one {
                            return a;
                        }
                        let r = values.len();
                        values.push((0.0, f64::INFINITY));
                        ties.push(Tie::Ratio { r, a, b });
                        r
                    });
                    (c, at)
                });
                let of = of.collect();
                ties.push(Tie::Sum(Sum { own: *own, of, to }));
            }
        }
        // A ratio and its inverse.
        for (&(a, b), &r) in &ratios {
            if a < b && b != one {
                if let Some(&back) = ratios.get(&(b, a)) {
                    ties.push(Tie::Ratio {
                        r: back,
                        a: one,
                        b: r,
                    });
                }
            }
        }
        (!ratios.is_empty()).then_some(Ties { values, ties })
    }

    /// Tighten until nothing changes, or for as long as it may take. `None` if a value has no room left.
    fn tighten(&mut self, deadline: Option<Instant>) -> Option<()> {
        let mut on: Vec<Vec<usize>> = vec![Vec::new(); self.values.len()];
        for (k, tie) in self.ties.iter().enumerate() {
            match tie {
                Tie::Sum(s) => s.of.iter().for_each(|&(_, j)| on[j].push(k)),
                Tie::Ratio { r, a, b } => [r, a, b].into_iter().for_each(|&j| on[j].push(k)),
            }
        }
        let mut queue: VecDeque<usize> = (0..self.ties.len()).collect();
        let mut waits = vec![true; self.ties.len()];
        let mut left = CHANGES.saturating_mul(self.ties.len());
        let mut new: Vec<(usize, Iv)> = Vec::new();
        while let Some(k) = queue.pop_front() {
            waits[k] = false;
            left -= 1;
            if left == 0
                || left.is_multiple_of(1024) && deadline.is_some_and(|d| Instant::now() >= d)
            {
                break;
            }
            let at = |j: usize| self.values[j];
            new.clear();
            match &self.ties[k] {
                &Tie::Ratio { r, a, b } => {
                    new.push((r, over(at(a), at(b))));
                    new.push((a, times(at(r), at(b))));
                    new.push((b, over(at(a), at(r))));
                }
                Tie::Sum(s) => {
                    let parts: Vec<Iv> = s.of.iter().map(|&(c, j)| times(c, at(j))).collect();
                    // The sums of what is before and after each one.
                    let mut after = vec![(0.0, 0.0); parts.len() + 1];
                    for i in (0..parts.len()).rev() {
                        after[i] = plus(after[i + 1], parts[i]);
                    }
                    let mut before = s.own;
                    for (i, &(c, j)) in s.of.iter().enumerate() {
                        let rest = plus(before, after[i + 1]);
                        new.push((j, over(plus(s.to, minus(rest)), c)));
                        before = plus(before, parts[i]);
                    }
                }
            }
            for &(j, v) in &new {
                let old = self.values[j];
                let v = meet(old, v);
                if v.0 > v.1 {
                    return None;
                }
                let more = |new: f64, old: f64| {
                    new != old
                        && (old.is_infinite() || (new - old).abs() > LEAST * old.abs().max(1e-3))
                };
                if more(v.0, old.0) || more(v.1, old.1) {
                    self.values[j] = v;
                    for &k in &on[j] {
                        if !std::mem::replace(&mut waits[k], true) {
                            queue.push_back(k);
                        }
                    }
                }
            }
        }
        Some(())
    }
}

/// `model` with narrower ends of its variables, if ratios give some. Every point of the model is one of it.
pub(crate) fn narrowed(
    model: &ModelRepr,
    opts: &SolveOptions,
    deadline: Option<Instant>,
) -> Option<ModelRepr> {
    if !opts.extra.ratios {
        return None;
    }
    let mut ties = Ties::of(model)?;
    ties.tighten(deadline)?;
    let mut narrow = model.clone();
    let mut counts = 0;
    for (v, &(lo, hi)) in narrow.variables.iter_mut().zip(&ties.values) {
        // What takes whole numbers is left to the search.
        if v.var_type != VarType::Continuous {
            continue;
        }
        let width = v.ub[0] - v.lb[0];
        counts += usize::from(hi - lo < (1.0 - COUNTS) * width);
        let (lo, hi) = (lo - ROOM * lo.abs(), hi + ROOM * hi.abs());
        (v.lb[0], v.ub[0]) = (lo.max(v.lb[0]), hi.min(v.ub[0]));
    }
    if let Some(log) = opts.log.as_ref().filter(|_| counts > 0) {
        log.line(&format!(
            "{counts} variables have narrower ends by their ratios with others"
        ));
    }
    (counts > 0).then_some(narrow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{solve, Expr, Model, Var};
    use discopt_core::bnb::spatial_solve::SolveStatus;
    use discopt_core::expr::ObjectiveSense::{Maximize, Minimize};

    const FREE: f64 = f64::NEG_INFINITY;

    struct Random(u64);

    impl Random {
        fn within(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 = (self.0)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * (self.0 >> 12) as f64 / (1u64 << 52) as f64
        }

        fn below(&mut self, n: usize) -> usize {
            (self.within(0.0, n as f64) as usize).min(n - 1)
        }
    }

    /// The largest outline of a cam with `n` radii from 1 to 2, convex and no steeper than `a` per radian.
    fn cam(n: usize, a: f64) -> ModelRepr {
        let t = 2.0 * std::f64::consts::PI / (5.0 * (n + 1) as f64);
        let c = 2.0 * t.cos();
        let mut m = Model::new();
        let add = |m: &mut Model| m.add_var(VarType::Continuous, 1.0, 2.0).unwrap();
        let x: Vec<Var> = (0..n).map(|_| add(&mut m)).collect();
        let mut row = |e: Expr, to: f64| m.add_constraint(FREE, e, to).unwrap();
        // The radii before the first are 1.
        row((c - 1.0) * x[0], 1.0);
        row(c * x[1] - x[0] * x[1] - x[0], 0.0);
        for w in x.windows(3) {
            row(c * w[0] * w[2] - w[0] * w[1] - w[1] * w[2], 0.0);
        }
        row(
            2.0 * c * x[n - 2] - x[n - 2] * x[n - 1] - 2.0 * x[n - 1],
            0.0,
        );
        for w in x.windows(2) {
            row(w[1] - w[0], a * t);
            row(w[0] - w[1], a * t);
        }
        let all = x[1..].iter().fold(1.0 * x[0], |s, &v| s + v);
        m.set_objective(Maximize, all).unwrap();
        whole(&m)
    }

    #[test]
    fn a_cam_is_proven_best_without_a_search() {
        for (n, a) in [(60, 1.5), (60, 1.3), (120, 1.5)] {
            let m = cam(n, a);
            let mut opts = SolveOptions {
                max_nodes: 20,
                ..SolveOptions::default()
            };
            let found = solve(&m, &opts).unwrap();
            assert_eq!(found.status, SolveStatus::Optimal, "{n} {a}");
            opts.extra.ratios = false;
            let open = solve(&m, &opts).unwrap();
            assert!(found.nodes < 2, "{} nodes", found.nodes);
            assert_ne!(open.status, SolveStatus::Optimal, "{n} {a} without ratios");
            // Every radius has its largest value at once.
            opts.extra.ratios = true;
            let narrow = narrowed(&m, &opts, None).unwrap();
            for (v, x) in narrow.variables.iter().zip(found.x.unwrap()) {
                assert!((v.ub[0] - x).abs() < 1e-5, "{x} {v:?}");
            }
        }
    }

    /// With less slope the last radius cannot be next to 2.
    #[test]
    fn a_cam_that_is_too_flat_has_no_point() {
        let found = solve(&cam(60, 0.9), &SolveOptions::default()).unwrap();
        assert_eq!(found.status, SolveStatus::Infeasible);
    }

    /// Rows with products of a few positive variables, each as tight as these points let it be.
    #[test]
    fn no_point_is_outside_of_the_narrower_ends() {
        let (mut r, mut narrower, mut checks) = (Random(5), 0, 0);
        for case in 0..2_000 {
            let n = 3 + r.below(4);
            let near = r.within(0.01, 0.2);
            let middle: Vec<f64> = (0..n).map(|_| r.within(0.5, 3.0)).collect();
            let points: Vec<Vec<f64>> = (0..20)
                .map(|_| (middle.iter().map(|v| v * r.within(1.0 - near, 1.0 + near))).collect())
                .collect();
            let mut m = Model::new();
            let x: Vec<Var> = (middle.iter())
                .map(|v| m.add_var(VarType::Continuous, 0.2 * v, 4.0 * v).unwrap())
                .collect();
            for _ in 0..3 * n {
                // Neighbours, and now and then a power, a variable alone or a number.
                let k = r.below(n);
                let on = [k, (k + 1) % n, (k + 2) % n];
                let pairs = [(0, 1), (1, 2), (0, 2), (1, 1)];
                let mut all: Vec<(f64, Vec<usize>)> = Vec::new();
                for &(i, j) in &pairs[..3 + r.below(2)] {
                    let whole = [on[i], on[j]][..1 + usize::from(r.below(6) > 0)].to_vec();
                    all.push((r.within(-2.0, 2.0), whole));
                }
                let mut expr = 0.0 * x[0];
                for (c, on) in &all {
                    let one = *c * x[on[0]];
                    expr = expr + if on.len() > 1 { one * x[on[1]] } else { one };
                }
                let value = |p: &Vec<f64>| -> f64 {
                    (all.iter())
                        .map(|(c, on)| on.iter().fold(*c, |v, &j| v * p[j]))
                        .sum()
                };
                let most = points.iter().map(value).fold(FREE, f64::max);
                let least = points.iter().map(value).fold(f64::INFINITY, f64::min);
                let room = 1e-9 * (most.abs() + least.abs() + 1.0);
                if r.below(2) == 0 {
                    m.add_constraint(FREE, expr, most + room).unwrap();
                } else {
                    m.add_constraint(least - room, expr, f64::INFINITY).unwrap();
                }
            }
            m.set_objective(Minimize, 1.0 * x[0]).unwrap();
            let m = whole(&m);
            let Some(narrow) = narrowed(&m, &SolveOptions::default(), None) else {
                continue;
            };
            narrower += 1;
            for p in &points {
                for (v, x) in narrow.variables.iter().zip(p) {
                    assert!(v.lb[0] <= *x && *x <= v.ub[0], "case {case}: {x} {v:?}");
                    checks += 1;
                }
            }
        }
        assert!(
            narrower > 200 && checks > 20_000,
            "{narrower} models, {checks} checks"
        );
    }

    #[test]
    fn what_has_no_ratio_stays() {
        let of = |lo: f64, row: &dyn Fn(&[Var]) -> Expr| {
            let mut m = Model::new();
            let add = |m: &mut Model| m.add_var(VarType::Continuous, lo, 2.0).unwrap();
            let x: Vec<Var> = (0..3).map(|_| add(&mut m)).collect();
            m.add_constraint(FREE, row(&x), 0.0).unwrap();
            m.set_objective(Minimize, 1.0 * x[0]).unwrap();
            narrowed(&whole(&m), &SolveOptions::default(), None)
        };
        let chain = |x: &[Var]| 3.9 * x[0] * x[2] - x[0] * x[1] - x[1] * x[2];
        assert!(of(1.0, &chain).is_some());
        // A variable that can be 0 or less has no ratio.
        assert!(of(0.0, &chain).is_none());
        assert!(of(-1.0, &chain).is_none());
        assert!(of(1.0, &|x| 3.9 * x[0] - x[1] - x[2]).is_none());
        assert!(of(1.0, &|x| 3.9 * x[0] * x[2] - x[1].exp() - x[1] * x[2]).is_none());
        // No point: this is left to the search.
        assert!(of(1.0, &|x| 9.0 * x[0] * x[2] - x[0] * x[1] - x[1] * x[2]).is_none());
    }

    #[test]
    fn nothing_follows_from_a_factor_that_can_be_0() {
        assert_eq!(over((0.0, 0.0), (0.0, 0.0)), OPEN);
        assert_eq!(over((1.0, 2.0), (-1.0, 1.0)), OPEN);
        let (lo, hi) = over((1.0, 2.0), (4.0, 8.0));
        assert!(lo < 0.125 && hi > 0.5 && hi - lo < 0.375 + 1e-12);
        // A ratio without an upper end times a variable that can be 0.
        let (lo, hi) = times((0.0, f64::INFINITY), (0.0, 3.0));
        assert!(lo <= 0.0 && hi == f64::INFINITY);
    }

    #[test]
    fn a_ratio_has_all_but_one_factor_in_common() {
        assert_eq!(ratio(&[1, 2], &[1, 3]), Some((2, 3)));
        assert_eq!(ratio(&[2, 2], &[2, 3]), Some((2, 3)));
        assert_eq!(ratio(&[1, 2, 9], &[2, 3, 9]), Some((1, 3)));
        assert_eq!(ratio(&[1, 2], &[3, 4]), None);
        assert_eq!(ratio(&[2, 2], &[3, 3]), None);
        assert_eq!(ratio(&[1, 2], &[1, 2]), None);
    }
}
