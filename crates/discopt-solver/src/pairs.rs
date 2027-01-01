//! A quadratic model of any size in which no product joins more than two variables.
//!
//! With a price on every row, the Lagrangian `L` of such a model is a sum of parts with one or two
//! variables each. Its least value over the box is the sum of theirs, which
//! [`crate::certificate`] has exactly, however the parts are bent and however many there are. So where
//! the multipliers of a local solution are the right ones, one local solve and that sum are the
//! whole proof, and no tree is needed.
//!
//! This is the shape of an optimal control problem with a differential equation in which the state
//! stands beside its own square or beside a control at the same place, and nothing else is a
//! product: `cont6-qq` has 79,998 variables and 39,601 such pairs, and falls in 15 s, of which the
//! sum takes 1 s. A tree has to split pairs, and two children of a box of 39,601 pairs are
//! as open as it was (`docs/dev/performance/3045-pairs.md`).
//!
//! [`crate::linked`] has the same idea for blocks of any kind in a model of at most 200 variables,
//! where each block is a search of its own.

use crate::certificate::{Convexified, Sum};
use crate::linear::gap_closed;
use crate::poly::{exact, Poly};
use crate::{PounceLocal, Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{LocalSolver, SolveMethod};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarInfo, VarType};
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::time::Duration;

/// Of the time, the part that this may take.
const SHARE: u32 = 2;

/// Bodies of `model` as polynomials, the objective first and negated if it is to be maximised;
/// `None` if one is not quadratic, if none is, or if a product joins a third variable to two.
fn read(model: &ModelRepr) -> Option<Vec<Poly>> {
    let plain = |j: usize| Poly::line(j, BigRational::one(), BigRational::zero());
    let mut partner: Vec<Option<usize>> = vec![None; model.n_vars];
    let (mut all, mut curved) = (Vec::with_capacity(model.constraints.len() + 1), false);
    let roots = std::iter::once(model.objective).chain(model.constraints.iter().map(|c| c.body));
    for root in roots {
        let body = Poly::of(model, root, &plain)?;
        for m in body.0.keys() {
            match m[..] {
                [] | [(_, 1)] => {}
                [(_, 2)] => curved = true,
                [(i, 1), (j, 1)] => {
                    for (a, b) in [(i, j), (j, i)] {
                        if *partner[a].get_or_insert(b) != b {
                            return None;
                        }
                    }
                    curved = true;
                }
                _ => return None,
            }
        }
        all.push(body);
    }
    if model.objective_sense == ObjectiveSense::Maximize {
        let own = std::mem::take(&mut all[0]);
        all[0] = Poly::default().plus(own, &-BigRational::one());
    }
    curved.then_some(all)
}

/// `model` by the multipliers of a local solution; `None` where it is of another kind or no solution
/// was found. The status is `Unresolved` where a gap is left, and the bound holds.
pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    let plain = |v: &VarInfo| v.size == 1 && v.var_type == VarType::Continuous;
    if !opts.extra.pairs || hooked || !model.variables.iter().all(plain) {
        return None;
    }
    let started = Instant::now();
    let time = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let deadline = time.and_then(|t| started.checked_add(t));
    let bodies = {
        let _until = crate::poly::until(deadline);
        read(model)?
    };
    let _part = within("pairs at the multipliers of a local solution");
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
    local = local.with_options(&opts.local_options).ok()?;
    let mut check = PointCheck::new(model).ok()?;
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    // The middle first: from a start that is nearly a point of the model the way was longer.
    for from in std::iter::once(middle).chain(opts.start.clone()) {
        if clock::over(deadline) {
            break;
        }
        let left = time.map_or(Duration::MAX, |t| t.saturating_sub(started.elapsed()));
        out.local_calls += 1;
        let Some((x, k)) = local.solve_dual(&from, &lo, &hi, left) else {
            continue;
        };
        let Ok(point) = check.check(&x) else { continue };
        let value = sign * point.objective;
        if out.objective.is_none_or(|v| value < sign * v) {
            (out.x, out.objective) = (Some(point.x.clone()), Some(point.objective));
            out.solutions += 1;
        }
        let Some(k) = k else { continue };
        let gap = (opts.rel_gap * value.abs()).max(opts.abs_gap);
        let Some((bound, missed)) = priced(model, &bodies, &k, &point.x, (&lo, &hi)) else {
            continue;
        };
        // A point that misses a row by the tolerance can be better than all that do not. By more than
        // the gap, it says nothing of them.
        if missed > gap || bound > value + missed + gap {
            continue;
        }
        let bound = bound.min(value);
        if out.bound.is_none_or(|b| bound > sign * b) {
            out.bound = Some(sign * bound);
        }
        if gap_closed(value, bound, opts) {
            out.status = SolveStatus::Optimal;
            break;
        }
    }
    out.local_iterations = local.iterations();
    if let (Some(log), Some(v)) = (&opts.log, out.objective) {
        log.line(&format!(
            "pairs of variables at the multipliers of a local solution: bound {:.9e}, point {v:.9e}",
            out.bound.unwrap_or(f64::NAN)
        ));
    }
    out.x.is_some().then_some(out)
}

/// The least value over the box of the Lagrangian with the multipliers `k`, for a minimum, and what
/// the violations of `x` are worth at them.
fn priced(
    model: &ModelRepr,
    bodies: &[Poly],
    k: &[f64],
    x: &[f64],
    (lo, hi): (&[f64], &[f64]),
) -> Option<(f64, f64)> {
    let (mut sum, mut missed) = (Sum::default(), 0.0);
    sum.add(&bodies[0], &BigRational::zero(), 1.0)?;
    for ((c, body), &k) in model.constraints.iter().zip(&bodies[1..]).zip(k) {
        let held = match c.sense {
            ConstraintSense::Le => k > 0.0,
            ConstraintSense::Ge => k < 0.0,
            ConstraintSense::Eq => k != 0.0,
        };
        if held {
            sum.add(body, &exact(c.rhs)?, k)?;
            missed += (k * (model.evaluate_expr(c.body, x) - c.rhs)).max(0.0);
        }
    }
    let bound = Convexified::of_sum(sum, None, lo, hi)?.least(x);
    (bound > f64::NEG_INFINITY).then_some((bound, missed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, Var};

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

    fn opts(pairs: bool) -> SolveOptions {
        let mut o = SolveOptions {
            threads: 1,
            ..SolveOptions::default()
        };
        o.extra.pairs = pairs;
        o
    }

    /// `n` states `y` with controls `v`, `y_(k+1) - y_k = h (v_k - r y_k v_k)`, and a cost of the
    /// way from `1` and of the controls, with their squares or without; for a maximum all of it negated.
    fn control(n: usize, r: &mut Random, maximise: bool, square: bool) -> Model {
        let c = VarType::Continuous;
        let mut m = Model::new();
        let y: Vec<Var> = (0..=n)
            .map(|k| match k {
                0 => m.add_var(c, 0.2, 0.2).unwrap(),
                _ => m.add_var(c, -4.0, 4.0).unwrap(),
            })
            .collect();
        let v: Vec<Var> = (0..n).map(|_| m.add_var(c, -1.0, 2.0).unwrap()).collect();
        let (h, rate) = (1.0 / n as f64, r.within(0.1, 0.5));
        let mut cost = Expr::from(0.0);
        for k in 0..n {
            let row = y[k + 1] - y[k] - h * v[k] + h * rate * y[k] * v[k];
            m.add_constraint(0.0, row, 0.0).unwrap();
            let to = y[k] - 1.0;
            cost = cost + h * to.pow(2.0) + h * r.within(0.05, 0.1) * v[k];
            if square {
                cost = cost + h * r.within(0.1, 0.2) * v[k].pow(2.0);
            }
        }
        let (sense, cost) = match maximise {
            true => (ObjectiveSense::Maximize, -cost),
            false => (ObjectiveSense::Minimize, cost),
        };
        m.set_objective(sense, cost).unwrap();
        m
    }

    /// The same answer as the tree's, with the proof in the multipliers where the controls have
    /// squares. Without these a gap is left, as no multipliers give more. No point of the model is
    /// beyond the bound in either case.
    #[test]
    fn a_control_problem_by_one_local_solve() {
        let (mut r, mut open, mut points) = (Random(88172645463325252), 0, 0);
        for case in 0..12 {
            let n = 2 + case % 5;
            let square = case % 3 > 0;
            let model = repr(&control(n, &mut r, case % 2 == 1, square));
            let found = solve(&model, &opts(true)).expect("of this kind");
            let sign = if case % 2 == 1 { -1.0 } else { 1.0 };
            let (value, bound) = (found.objective.unwrap(), found.bound.unwrap());
            let closed = found.status == SolveStatus::Optimal;
            assert!(closed || !square, "{value} {bound}");
            open += usize::from(!closed);
            let tree = crate::solve(&model, &opts(false)).unwrap();
            let best = tree.objective.unwrap();
            assert!(sign * bound <= sign * best + 1e-7, "{bound} {best}");
            if closed {
                assert!(
                    (value - best).abs() < 1e-6 * (1.0 + best.abs()),
                    "{value} {best}"
                );
            }
            // Controls anywhere, and the states that follow from them.
            for _ in 0..200 {
                let mut x = vec![0.2];
                let v: Vec<f64> = (0..n).map(|_| r.within(-1.0, 2.0)).collect();
                x.resize(n + 1, 0.0);
                x.extend(&v);
                for k in 0..n {
                    let at = [1.0, 0.0].map(|t| {
                        x[k + 1] = t;
                        model.evaluate_expr(model.constraints[k].body, &x)
                    });
                    x[k + 1] = at[1] / (at[1] - at[0]);
                }
                let fits = PointCheck::new(&model).unwrap().check(&x);
                if let Ok(p) = fits {
                    assert!(sign * p.objective >= sign * bound - 1e-7);
                    points += 1;
                }
            }
        }
        assert!(open > 0 && points > 1000, "{open} {points}");
    }

    /// A pair that is bent downwards, and one with an open side: each least value is exact.
    #[test]
    fn bent_pairs() {
        let c = VarType::Continuous;
        let mut m = Model::new();
        let x = m.add_var(c, -1.0, 2.0).unwrap();
        let y = m.add_var(c, -1.0, 3.0).unwrap();
        let z = m.add_var(c, f64::NEG_INFINITY, f64::INFINITY).unwrap();
        let w = m.add_var(c, 0.0, 1.0).unwrap();
        let e = x * y - 0.5 * y.pow(2.0) + z.pow(2.0) - 3.0 * z * w;
        m.set_objective(ObjectiveSense::Minimize, e).unwrap();
        // `x = -1, y = 3`: -7.5; `w = 1, z = 1.5`: -2.25.
        let model = repr(&m);
        let (lo, hi) = (
            [-1.0, -1.0, f64::NEG_INFINITY, 0.0],
            [2.0, 3.0, f64::INFINITY, 1.0],
        );
        let bodies = read(&model).unwrap();
        for at in [[-1.0, 3.0, 1.5, 1.0], [0.3, 0.1, -5.0, 0.2]] {
            let (bound, missed) = priced(&model, &bodies, &[], &at, (&lo, &hi)).unwrap();
            assert!((bound + 9.75).abs() < 1e-12 && missed == 0.0, "{bound}");
        }
    }

    /// A variable in products with two others, an integer, a product of three, a model without a
    /// product and an open pair that is bent are not for this.
    #[test]
    fn other_models() {
        let c = VarType::Continuous;
        let of = |kind: VarType, e: fn(&[Var]) -> Expr, top: f64| {
            let mut m = Model::new();
            let x: Vec<Var> = (0..3).map(|_| m.add_var(kind, 0.0, top).unwrap()).collect();
            m.set_objective(ObjectiveSense::Minimize, e(&x)).unwrap();
            solve(&repr(&m), &opts(true))
        };
        assert!(of(c, |x| x[0] * x[1] + x[1] * x[2], 2.0).is_none());
        assert!(of(c, |x| x[0] * x[1] * x[2], 2.0).is_none());
        assert!(of(c, |x| x[0] + x[1], 2.0).is_none());
        assert!(of(VarType::Integer, |x| x[0] * x[1] - x[2], 2.0).is_none());
        assert!(of(c, |x| x[2] - x[0] * x[1], 2.0).is_some());
        let open = of(c, |x| x[2] - x[0] * x[1], f64::INFINITY);
        assert!(open.is_none_or(|s| s.bound.is_none()));
    }
}
