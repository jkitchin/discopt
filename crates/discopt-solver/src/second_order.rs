//! The proof of a whole model by one local solve and one matrix.
//!
//! Where the variables of a continuous model follow from a few of them by its equations, it can
//! be convex in those few and still look bad to every relaxation, which takes the equations one by
//! one. [`discopt_core::bnb::second_order`] asks of the model as a whole whether any point of the
//! box can be better than the one that a local solve ends at, with the equations as they act
//! between two feasible points.
//!
//! The box is what interval propagation leaves of the points that are not worse than that one. The
//! test is made once, on all of it, and a model for which it says nothing goes to the search.
//!
//! `pindyck`, a model of a cartel with an exhaustible resource over 16 periods, is convex in its
//! 16 prices. It falls at the first box (`docs/dev/performance/3049-second-order.md`).

use crate::linear::gap_closed;
use crate::{PounceLocal, Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::convex_solve::is_open;
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::second_order::{Stationary, MOST};
use discopt_core::bnb::spatial_solve::{LocalSolver, SolveMethod};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{ModelRepr, ObjectiveSense, VarInfo, VarType};
use discopt_core::presolve::fbbt::fbbt_with_cutoff_until;
use std::time::Duration;

/// Of the time, the part that this may take.
const SHARE: u32 = 8;
/// Sweeps of interval propagation, and the change that one more has to make.
const SWEEPS: usize = 100;
const MOVED: f64 = 1e-7;

pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    let plain = |v: &VarInfo| v.size == 1 && v.var_type == VarType::Continuous;
    let fits = (1..=MOST).contains(&model.n_vars) && model.variables.iter().all(plain);
    if !opts.extra.second_order || hooked || !fits {
        return None;
    }
    let started = Instant::now();
    let time = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let deadline = time.and_then(|t| started.checked_add(t));
    if !is_open(model, opts.extra, deadline) {
        return None; // one for the convex solver, or one that no search reads
    }
    let _part = within("the second-order test of a local solution");
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let ends = |end: fn(&VarInfo) -> f64| -> Vec<f64> { model.variables.iter().map(end).collect() };
    let (lo, hi) = (ends(|v| v.lb[0]), ends(|v| v.ub[0]));
    let middle = |(&l, &u): (&f64, &f64)| match (l > -1e20, u < 1e20) {
        (true, true) => 0.5 * l + 0.5 * u,
        (true, false) => l.max(0.0),
        (false, true) => u.min(0.0),
        (false, false) => 0.0,
    };
    let middle: Vec<f64> = lo.iter().zip(&hi).map(middle).collect();
    let mut local = PounceLocal::new(model).ok()?;
    local = local.with_options(&crate::briefly(opts)).ok()?;
    let mut check = (PointCheck::new(model).ok()?).on_the_way(opts.on_the_way);
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    let left = || time.map_or(Duration::MAX, |t| t.saturating_sub(started.elapsed()));
    let mut best: Option<(Vec<f64>, Vec<f64>, f64)> = None;
    for from in opts.start.clone().into_iter().chain([middle]) {
        if clock::over(deadline) {
            break;
        }
        out.local_calls += 1;
        let Some((x, Some(k))) = local.solve_dual(&from, &lo, &hi, left()) else {
            continue;
        };
        let Ok(mut point) = check.check(&x) else {
            continue;
        };
        if opts.on_the_way {
            // The value of the last answer was one that no point on the rows has.
            point = check.cleaned(&point).unwrap_or(point);
        }
        let value = sign * point.objective;
        if best.as_ref().is_none_or(|b| value < b.2) {
            (out.x, out.objective) = (Some(point.x.clone()), Some(point.objective));
            out.solutions += 1;
            best = Some((point.x, k, value));
        }
    }
    out.local_iterations = local.iterations();
    let (x, k, value) = best?;
    let cutoff = Some(sign * value);
    let tight = fbbt_with_cutoff_until(model, SWEEPS, MOVED, cutoff, deadline);
    let box_lo: Vec<f64> = tight.iter().zip(&x).map(|(t, &x)| t.lo.min(x)).collect();
    let box_hi: Vec<f64> = tight.iter().zip(&x).map(|(t, &x)| t.hi.max(x)).collect();
    let found = Stationary::new(model, &x, &k)?.bound(&box_lo, &box_hi, deadline);
    if let Some(log) = &opts.log {
        log.line(&format!(
            "second-order test of the point {:.9e} on its box: {}",
            sign * value,
            found.map_or("open".into(), |b| format!("bound {:.9e}", sign * b))
        ));
    }
    // Points that are worse than this one are not in the box.
    let bound = found?.min(value);
    out.bound = Some(sign * bound);
    if gap_closed(value, bound, opts) {
        out.status = SolveStatus::Optimal;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, Var};
    use discopt_core::bnb::spatial_solve::Log;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct Random(u64);

    impl Random {
        fn within(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
        }
    }

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    fn opts(on: bool) -> SolveOptions {
        let mut o = SolveOptions {
            threads: 1,
            ..SolveOptions::default()
        };
        o.extra.second_order = on;
        o
    }

    /// A seller of a stock over `n` periods: demand follows the price with a delay, others supply
    /// more at a high price and less as they run out, and the cost of a unit rises as the stock
    /// falls. All but the prices follow from the rows.
    struct Market {
        n: usize,
        stock: f64,
        lag: f64,
        slope: f64,
        decay: f64,
        cost: f64,
        most: f64,
    }

    impl Market {
        fn new(r: &mut Random) -> Market {
            Market {
                n: 2 + r.within(0.0, 4.0) as usize,
                stock: r.within(60.0, 100.0),
                lag: r.within(0.7, 0.9),
                slope: r.within(0.1, 0.2),
                decay: r.within(0.001, 0.02),
                cost: r.within(20.0, 120.0),
                most: r.within(20.0, 40.0),
            }
        }

        /// The model; with `maximise` the profit, without it the loss.
        fn model(&self, maximise: bool) -> Model {
            let c = VarType::Continuous;
            let mut m = Model::new();
            let price: Vec<Var> = (0..self.n)
                .map(|_| m.add_var(c, 0.0, self.most).unwrap())
                .collect();
            let (mut total, mut rival, mut sum, mut left): (Expr, Expr, Expr, Expr) =
                (12.0.into(), 2.0.into(), 0.0.into(), self.stock.into());
            let mut profit = Expr::from(0.0);
            for &p in &price {
                let [t, s, z, l] = [(0.0, 40.0), (0.0, 20.0), (0.0, 200.0), (5.0, 200.0)]
                    .map(|(lo, hi)| m.add_var(c, lo, hi).unwrap());
                let demand = self.lag * total + 2.0 - self.slope * p;
                m.add_constraint(0.0, t - demand, 0.0).unwrap();
                let more = (1.0 + 0.05 * p) * (-self.decay * z).exp();
                m.add_constraint(0.0, s - 0.6 * rival - more, 0.0).unwrap();
                m.add_constraint(0.0, z - sum - s, 0.0).unwrap();
                m.add_constraint(0.0, l - left + (t - s), 0.0).unwrap();
                profit = profit + (p - self.cost / l) * (t - s);
                (total, rival, sum, left) = (t.into(), s.into(), z.into(), l.into());
            }
            let (sense, goal) = match maximise {
                true => (ObjectiveSense::Maximize, profit),
                false => (ObjectiveSense::Minimize, -profit),
            };
            m.set_objective(sense, goal).unwrap();
            m
        }

        /// The profit at `prices`; `None` if a variable leaves its ends.
        fn profit(&self, prices: &[f64]) -> Option<f64> {
            let (mut total, mut rival, mut sum, mut left) = (12.0, 2.0, 0.0, self.stock);
            let mut profit = 0.0;
            for p in prices {
                total = self.lag * total + 2.0 - self.slope * p;
                let of = |s: f64| 0.6 * rival + (1.0 + 0.05 * p) * (-self.decay * (sum + s)).exp();
                // The right side falls in `s`, by less than 1 for 1.
                rival = (0..200).fold(1.0, |s, _| of(s));
                sum += rival;
                left -= total - rival;
                let inside = (0.0..=40.0).contains(&total)
                    && (0.0..=20.0).contains(&rival)
                    && (0.0..=200.0).contains(&sum)
                    && (5.0..=200.0).contains(&left);
                if !inside {
                    return None;
                }
                profit += (p - self.cost / left) * (total - rival);
            }
            Some(profit)
        }
    }

    /// No way to set the prices is better than what the test proves, whichever way the model is
    /// written, and the tree agrees with it.
    #[test]
    fn a_market_by_one_matrix() {
        let mut r = Random(88172645463325252);
        let (mut proved, mut points) = (0, 0);
        for case in 0..30 {
            let market = Market::new(&mut r);
            for maximise in [false, true] {
                let m = repr(&market.model(maximise));
                let Some(s) = solve(&m, &opts(true)) else {
                    continue;
                };
                assert_eq!(s.status, SolveStatus::Optimal, "{case}");
                proved += 1;
                let sign = if maximise { 1.0 } else { -1.0 };
                let (best, bound) = (sign * s.objective.unwrap(), sign * s.bound.unwrap());
                assert!(
                    bound >= best && bound <= best + 1e-3,
                    "{case} {best} {bound}"
                );
                let x = s.x.unwrap();
                for k in 0..400 {
                    // Anywhere, and near the point.
                    let way = |j: usize, r: &mut Random| match k % 2 {
                        0 => r.within(0.0, market.most),
                        _ => (x[j] + r.within(-0.1, 0.1)).clamp(0.0, market.most),
                    };
                    let prices: Vec<f64> = (0..market.n).map(|j| way(j, &mut r)).collect();
                    if let Some(v) = market.profit(&prices) {
                        assert!(v <= bound + 1e-9 * bound.abs(), "{case} {v} {bound}");
                        points += 1;
                    }
                }
            }
        }
        assert!(proved >= 30 && points > 5000, "{proved} {points}");
    }

    /// `y = x^4 - 2 x^2 + a x` has two valleys. At the higher one the test must say no for the whole
    /// box; for the half with that valley alone it says yes.
    #[test]
    fn two_valleys() {
        let c = VarType::Continuous;
        let (mut refused, mut shown) = (0, 0);
        for a in [0.05, 0.1, 0.2, 0.4, 0.8] {
            let mut m = Model::new();
            let (x, q, y) = (
                m.add_var(c, -2.0, 2.0).unwrap(),
                m.add_var(c, 0.0, 4.0).unwrap(),
                m.add_var(c, -10.0, 20.0).unwrap(),
            );
            m.add_constraint(0.0, q - x.pow(2.0), 0.0).unwrap();
            m.add_constraint(0.0, y - q.pow(2.0) + 2.0 * q - a * x, 0.0)
                .unwrap();
            m.set_objective(ObjectiveSense::Minimize, y + 0.0).unwrap();
            let m = repr(&m);
            // The stationary point near 1, by Newton's method.
            let x = (0..50).fold(1.0f64, |x, _| {
                x - (4.0 * x.powi(3) - 4.0 * x + a) / (12.0 * x * x - 4.0)
            });
            let (q, y) = (x * x, x.powi(4) - 2.0 * x * x + a * x);
            // y's row has the price -1; q's makes the slope in q vanish.
            let price = 2.0 * q - 2.0;
            let at = Stationary::new(&m, &[x, q, y], &[-price, -1.0]).unwrap();
            let least = |lo: f64, hi: f64| {
                (0..=4000)
                    .map(|k| lo + (hi - lo) * f64::from(k) / 4000.0)
                    .map(|x| x.powi(4) - 2.0 * x * x + a * x)
                    .fold(f64::INFINITY, f64::min)
            };
            for lo in [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 0.7, 0.8, 0.9] {
                for hi in [1.0, 1.1, 1.5, 2.0] {
                    let (q_lo, q_hi) = (if lo > 0.0 { lo * lo } else { 0.0 }, 4.0);
                    let found = at.bound(&[lo, q_lo, -10.0], &[hi, q_hi, 20.0], None);
                    match found {
                        Some(b) => {
                            assert!(b <= least(lo, hi) + 1e-12, "{a} {lo} {hi} {b}");
                            shown += 1;
                        }
                        None => refused += 1,
                    }
                    assert!(lo > -0.9 || found.is_none(), "{a} {lo} {hi}");
                }
            }
        }
        assert!(refused > 60 && shown > 10, "{refused} {shown}");
    }

    /// Two free variables, and two that follow from them by random rows, with a cost whose linear
    /// part makes a random point stationary. Most such points are not the best of a wide box. Where
    /// the test says that one is, no point of a grid is better.
    #[test]
    fn random_systems_on_boxes_of_any_size() {
        let c = VarType::Continuous;
        let mut r = Random(88172645463325252);
        let (mut shown, mut refused, mut better) = (0, 0, 0);
        for case in 0..400 {
            let k: Vec<f64> = (0..16).map(|_| r.within(-1.0, 1.0)).collect();
            // y = 2 a + .. , z = y b + .. ; each with the slopes in its arguments.
            let follow = |a: f64, b: f64| {
                let y = 2.0 * a + k[0] * b + k[1] * a * b + 0.5 * k[2] * b * b;
                (y, k[3] * y * b + k[4] * (k[5] * a).exp() + b)
            };
            let bent = |a: f64, b: f64, y: f64, z: f64| {
                let own = (1.0 + k[6]) * a * a + (1.0 + k[7]) * b * b + k[8] * a * b;
                own + 0.5 * k[9] * y * z + 0.3 * k[10] * y * y + 0.3 * k[11] * z * z + k[12] * z * a
            };
            let (a0, b0) = (r.within(-0.5, 0.5), r.within(-0.5, 0.5));
            let (y0, z0) = follow(a0, b0);
            // The prices of the rows `y - .. = 0` and `z - .. = 0`, and the linear part.
            let price_z = -(0.5 * k[9] * y0 + 0.6 * k[11] * z0 + k[12] * a0);
            let price_y = price_z * k[3] * b0 - (0.5 * k[9] * z0 + 0.6 * k[10] * y0);
            let in_a = 2.0 * (1.0 + k[6]) * a0 + k[8] * b0 + k[12] * z0
                - price_y * (2.0 + k[1] * b0)
                - price_z * k[4] * k[5] * (k[5] * a0).exp();
            let in_b = 2.0 * (1.0 + k[7]) * b0 + k[8] * a0
                - price_y * (k[0] + k[1] * a0 + k[2] * b0)
                - price_z * (k[3] * y0 + 1.0);
            let mut m = Model::new();
            let [a, b, y, z] = [3.0, 3.0, 50.0, 300.0].map(|w| m.add_var(c, -w, w).unwrap());
            let row = y - 2.0 * a - k[0] * b - k[1] * a * b - 0.5 * k[2] * b.pow(2.0);
            m.add_constraint(0.0, row, 0.0).unwrap();
            let row = z - k[3] * y * b - k[4] * (k[5] * a).exp() - b;
            m.add_constraint(0.0, row, 0.0).unwrap();
            let own = (1.0 + k[6]) * a.pow(2.0) + (1.0 + k[7]) * b.pow(2.0) + k[8] * a * b;
            let more = 0.5 * k[9] * y * z + 0.3 * k[10] * y.pow(2.0) + 0.3 * k[11] * z.pow(2.0);
            m.set_objective(
                ObjectiveSense::Minimize,
                own + more + k[12] * z * a - in_a * a - in_b * b,
            )
            .unwrap();
            let m = repr(&m);
            let cost = |a: f64, b: f64| {
                let (y, z) = follow(a, b);
                bent(a, b, y, z) - in_a * a - in_b * b
            };
            let at = Stationary::new(&m, &[a0, b0, y0, z0], &[price_y, price_z]).unwrap();
            for width in [0.05, 0.2, 0.5, 1.0, 2.0] {
                // The box may have the point inside, at an end or beside it.
                let from = [a0, b0].map(|v| v - r.within(-0.2, 1.0) * width);
                let (mut lo, mut hi) = (
                    vec![from[0], from[1]],
                    vec![from[0] + width, from[1] + width],
                );
                let grid = (0..=40).flat_map(|i| (0..=40).map(move |j| (i, j)));
                let points: Vec<(f64, f64)> = grid
                    .map(|(i, j)| {
                        [(0, i), (1, j)].map(|(d, i)| from[d] + width * f64::from(i) / 40.0)
                    })
                    .map(|p| (p[0], p[1]))
                    .collect();
                // Ends of the followers by the grid, with room for what is between its points.
                let all: Vec<(f64, f64)> = points.iter().map(|p| follow(p.0, p.1)).collect();
                for of in [|p: &(f64, f64)| p.0, |p: &(f64, f64)| p.1] {
                    let least = all.iter().map(of).fold(f64::INFINITY, f64::min);
                    let most = all.iter().map(of).fold(f64::NEG_INFINITY, f64::max);
                    let room = 0.05 * (most - least);
                    lo.push(least - room);
                    hi.push(most + room);
                }
                let least = (points.iter())
                    .map(|p| cost(p.0, p.1))
                    .fold(f64::INFINITY, f64::min);
                let value = cost(a0, b0);
                better += usize::from(least < value - 1e-9);
                match at.bound(&lo, &hi, None) {
                    Some(bound) => {
                        assert!(bound <= least + 1e-10, "{case} {width} {bound} {least}");
                        assert!((bound - value).abs() < 1e-9, "{case} {bound} {value}");
                        shown += 1;
                    }
                    None => refused += 1,
                }
            }
        }
        assert!(
            shown > 500 && refused > 500 && better > 300,
            "{shown} {refused} {better}"
        );
    }

    /// The same without rows, for functions whose mixed derivative is not the same over the box:
    /// what holds near the point says little of the rest.
    #[test]
    fn random_functions_whose_mixed_derivatives_move() {
        let c = VarType::Continuous;
        let mut r = Random(362436069362436069);
        let (mut shown, mut refused, mut better) = (0, 0, 0);
        for case in 0..600 {
            let k: Vec<f64> = (0..6).map(|_| r.within(-1.0, 1.0)).collect();
            let (a0, b0) = (r.within(-0.3, 0.3), r.within(-0.3, 0.3));
            let bent = |a: f64, b: f64| {
                let own = (0.6 + 0.4 * k[0]) * a * a + (0.6 + 0.4 * k[1]) * b * b + k[2] * a * b;
                own + k[3] * a.powi(3) * b + k[4] * a * b.powi(3) + (k[5] * a * b).exp()
            };
            let e = k[5] * (k[5] * a0 * b0).exp();
            let in_a = 2.0 * (0.6 + 0.4 * k[0]) * a0
                + k[2] * b0
                + 3.0 * k[3] * a0 * a0 * b0
                + k[4] * b0.powi(3)
                + e * b0;
            let in_b = 2.0 * (0.6 + 0.4 * k[1]) * b0
                + k[2] * a0
                + k[3] * a0.powi(3)
                + 3.0 * k[4] * a0 * b0 * b0
                + e * a0;
            let mut m = Model::new();
            let [a, b] = [0, 1].map(|_| m.add_var(c, -3.0, 3.0).unwrap());
            let own = (0.6 + 0.4 * k[0]) * a.pow(2.0) + (0.6 + 0.4 * k[1]) * b.pow(2.0);
            let more = k[3] * a.pow(3.0) * b + k[4] * a * b.pow(3.0) + (k[5] * a * b).exp();
            let goal = own + k[2] * a * b + more - in_a * a - in_b * b;
            m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
            let m = repr(&m);
            let at = Stationary::new(&m, &[a0, b0], &[]).unwrap();
            let cost = |a: f64, b: f64| bent(a, b) - in_a * a - in_b * b;
            for width in [0.3, 0.6, 1.0, 1.5, 2.5] {
                let from = [a0, b0].map(|v| v - r.within(-0.2, 1.0) * width);
                let to = from.map(|v| v + width);
                let mut least = f64::INFINITY;
                for i in 0..=40 {
                    for j in 0..=40 {
                        let at = |d: usize, i: i32| from[d] + width * f64::from(i) / 40.0;
                        least = least.min(cost(at(0, i), at(1, j)));
                    }
                }
                let value = cost(a0, b0);
                better += usize::from(least < value - 1e-9);
                match at.bound(&from, &to, None) {
                    Some(bound) => {
                        assert!(bound <= least + 1e-10, "{case} {width} {bound} {least}");
                        shown += 1;
                    }
                    None => refused += 1,
                }
            }
        }
        assert!(
            shown > 500 && refused > 500 && better > 300,
            "{shown} {refused} {better}"
        );
    }

    /// A row that is not an equation holds the point, and lets go of it where its multiplier has
    /// the other sign.
    #[test]
    fn a_side_that_holds() {
        let c = VarType::Continuous;
        let mut shown = 0;
        for (turn, sense) in [
            (1.0, ObjectiveSense::Minimize),
            (-1.0, ObjectiveSense::Maximize),
        ] {
            let mut m = Model::new();
            let (x, y) = (
                m.add_var(c, 0.5, 2.0).unwrap(),
                m.add_var(c, 0.5, 2.0).unwrap(),
            );
            // Least x + y with x y >= 1: at (1, 1), where the row bends the right way.
            m.add_constraint(1.0, x * y, f64::INFINITY).unwrap();
            m.set_objective(sense, turn * (x + y)).unwrap();
            let m = repr(&m);
            let at = |k: f64| Stationary::new(&m, &[1.0, 1.0], &[k]);
            for (lo, hi) in [(0.9, 1.1), (0.8, 1.25), (0.5, 2.0)] {
                if let Some(b) = at(-1.0).and_then(|s| s.bound(&[lo; 2], &[hi; 2], None)) {
                    assert!((b - 2.0).abs() < 1e-9 && b <= 2.0, "{lo} {b}");
                    shown += 1;
                }
                // With no price on the row, nothing holds the point.
                if let Some(b) = at(0.0).and_then(|s| s.bound(&[lo; 2], &[hi; 2], None)) {
                    assert!(b <= 2.0 * lo + 1e-9, "{lo} {b}");
                }
            }
        }
        assert!(shown >= 2, "{shown}");
    }

    /// What is not for this step: integers, more variables than it takes, and a switch.
    #[test]
    fn other_models() {
        // `x^4 - x^2` bends down below 0.41, and `x^4 + x^2` nowhere.
        let build = |kind: VarType, n: usize, sign: f64| {
            let mut m = Model::new();
            let x: Vec<Var> = (0..n).map(|_| m.add_var(kind, 0.1, 2.0).unwrap()).collect();
            let sum = (x.iter()).fold(Expr::from(0.0), |s, &x| s + x.pow(4.0) - sign * x.pow(2.0));
            m.set_objective(ObjectiveSense::Minimize, sum).unwrap();
            repr(&m)
        };
        let small = build(VarType::Continuous, 3, 1.0);
        let found = solve(&small, &opts(true)).unwrap();
        assert_eq!(found.status, SolveStatus::Optimal);
        assert!((found.objective.unwrap() + 0.75).abs() < 1e-6);
        assert!(solve(&small, &opts(false)).is_none());
        assert!(solve(&build(VarType::Integer, 3, 1.0), &opts(true)).is_none());
        assert!(solve(&build(VarType::Continuous, MOST + 1, 1.0), &opts(true)).is_none());
        let convex = solve(&build(VarType::Continuous, 3, -1.0), &opts(true));
        assert!(convex.is_none(), "one for the convex solver");
    }

    /// What the test takes is taken from the search once. Its time was taken off twice where it says
    /// nothing, and the search ended that much before the limit. The log waits here, in the test.
    #[test]
    fn a_search_after_an_open_test_has_all_the_time_that_is_left() {
        let (mut r, mut m) = (Random(3049), Model::new());
        let x: Vec<Var> = (0..60)
            .map(|_| m.add_var(VarType::Continuous, 0.0, 1.0).unwrap())
            .collect();
        let mut goal = Expr::from(0.0);
        for (i, &a) in x.iter().enumerate() {
            for &b in &x[..=i] {
                goal = goal + r.within(-50.0, 50.0) * (a * b);
            }
        }
        m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
        let (limit, wait) = (Duration::from_secs(4), Duration::from_millis(1500));
        let waits = Arc::new(AtomicUsize::new(0));
        let count = waits.clone();
        let mut o = opts(true);
        o.time_limit = Some(limit);
        o.log = Some(Log::new(move |line| {
            if line.contains("second-order test") {
                count.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(wait);
            }
        }));
        let started = std::time::Instant::now();
        let found = crate::solve(&repr(&m), &o).unwrap();
        let took = started.elapsed();
        assert_eq!(waits.load(Ordering::Relaxed), 1);
        assert_eq!(found.status, SolveStatus::TimeLimit);
        assert!(took > limit - wait / 2, "it ended after {took:?}");
    }
}
