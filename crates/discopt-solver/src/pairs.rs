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
//! as open as it was (`docs/dev/performance/3049-pairs.md`).
//!
//! A square with a negative price costs that price times up to the width of its variable squared, so
//! a gap is left where the ends of a state are far or open. Then the rows give the states ends
//! ([`crate::reach`]), and a relaxation is solved in which each such square is its chord between
//! them. That is one more local solve, of a model as large as the first. Its multipliers balance the
//! two ends, where those of the model itself see only the point. They are priced on the model as it
//! was given, so nothing of the proof rests on the chords. `optcdeg2`, with 150,002 variables, is
//! proved like that (`docs/dev/performance/3049-reach.md`).
//!
//! [`crate::linked`] has the same idea for blocks of any kind in a model of at most 200 variables,
//! where each block is a search of its own.

use crate::certificate::{near, Convexified, Sum};
use crate::linear::gap_closed;
use crate::model::{scaled, sum_of};
use crate::poly::{exact, Poly};
use crate::{PounceLocal, Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{LocalSolver, SolveMethod};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr, ObjectiveSense,
    VarInfo, VarType,
};
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::BTreeMap;
use std::time::Duration;

/// Of the time, the part that this may take.
const SHARE: u32 = 2;
/// Most relaxations that are solved.
const ROUNDS: usize = 4;
/// Part of the gap that one has to close for the next to be tried.
const WORTH: f64 = 0.1;
/// What the ends of a relaxation are moved out by, for each 1 of their size.
const ROOM: f64 = 1e-7;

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
    local = local.with_options(&crate::briefly(opts)).ok()?;
    let mut check = (PointCheck::new(model).ok()?).on_the_way(opts.on_the_way);
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    let left = || time.map_or(Duration::MAX, |t| t.saturating_sub(started.elapsed()));
    let mut best: Option<Priced> = None;
    // The middle first: from a start that is nearly a point of the model the way was longer.
    for from in std::iter::once(middle).chain(opts.start.clone()) {
        if clock::over(deadline) {
            break;
        }
        out.local_calls += 1;
        let Some((x, k)) = local.solve_dual(&from, &lo, &hi, left()) else {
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
        if out.objective.is_none_or(|v| value < sign * v) {
            (out.x, out.objective) = (Some(point.x.clone()), Some(point.objective));
            out.solutions += 1;
        }
        let Some(k) = k else { continue };
        let now = Priced {
            x: point.x,
            value,
            k,
        };
        let bound = now.bound(model, &bodies, (&lo, &hi), opts);
        if let Some(bound) = bound {
            if out.bound.is_none_or(|b| bound > sign * b) {
                out.bound = Some(sign * bound);
            }
            if gap_closed(value, bound, opts) {
                out.status = SolveStatus::Optimal;
                break;
            }
        }
        if best.as_ref().is_none_or(|b| value < b.value) {
            best = Some(now);
        }
    }
    if let (Some(at), true) = (best, out.status != SolveStatus::Optimal) {
        let value = at.value;
        let found = at.by_chords(model, &bodies, (&lo, &hi), opts, &mut |_| {
            out.local_calls += 1;
            left()
        });
        if let Some(bound) = found.filter(|b| out.bound.is_none_or(|o| *b > sign * o)) {
            out.bound = Some(sign * bound);
            if gap_closed(value, bound, opts) {
                out.status = SolveStatus::Optimal;
            }
        }
    }
    out.local_iterations = local.iterations();
    if let (Some(log), Some(v)) = (&opts.log, out.objective) {
        log.line(&format!(
            "pairs of variables at the multipliers of a local solution: bound {}, point {v:.9e}",
            crate::shown(out.bound)
        ));
    }
    out.x.is_some().then_some(out)
}

/// A point of a model, and multipliers of its rows.
struct Priced {
    x: Vec<f64>,
    /// Of the objective as it is minimised.
    value: f64,
    k: Vec<f64>,
}

impl Priced {
    /// A bound of the model within `ends`, `None` if the multipliers give none.
    fn bound(
        &self,
        model: &ModelRepr,
        bodies: &[Poly],
        ends: (&[f64], &[f64]),
        opts: &SolveOptions,
    ) -> Option<f64> {
        let (bound, missed) = priced(model, bodies, &self.k, &self.x, ends)?;
        let gap = (opts.rel_gap * self.value.abs()).max(opts.abs_gap);
        // A point that misses a row by the tolerance can be better than all that do not. By more than
        // the gap, it says nothing of them.
        (missed <= gap && bound <= self.value + missed + gap).then(|| bound.min(self.value))
    }

    /// The best bound of the multipliers of relaxations, in which the squares that the last
    /// multipliers bend downwards are chords between the ends that the rows give. `time` is what is
    /// left for the next of them.
    fn by_chords(
        mut self,
        model: &ModelRepr,
        bodies: &[Poly],
        (lo, hi): (&[f64], &[f64]),
        opts: &SolveOptions,
        time: &mut dyn FnMut(usize) -> Duration,
    ) -> Option<f64> {
        let rows: Vec<_> = (model.constraints.iter().zip(&bodies[1..]))
            .map(|(c, p)| (p, c.sense, c.rhs))
            .collect();
        let (lo, hi) = crate::reach::tightened(&rows, (lo, hi), None)?;
        let mut best = self.bound(model, bodies, (&lo, &hi), opts);
        let mut from = self.x.clone();
        for round in 0..ROUNDS {
            if best.is_some_and(|b| gap_closed(self.value, b, opts)) {
                break;
            }
            let bent = bent_down(model, bodies, &self.k, (&lo, &hi));
            let chords = with_chords(model, bodies, &bent, (&lo, &hi))?;
            let next = PounceLocal::new(&chords).ok();
            let Some(mut local) = next.and_then(|l| l.with_options(&opts.local_options).ok())
            else {
                break;
            };
            let ends = |end: fn(&VarInfo) -> f64| -> Vec<f64> {
                chords.variables.iter().map(end).collect()
            };
            let (l, u) = (ends(|v| v.lb[0]), ends(|v| v.ub[0]));
            for ((x, l), u) in from.iter_mut().zip(&l).zip(&u) {
                *x = x.max(*l).min(*u);
            }
            let Some((x, Some(k))) = local.solve_dual(&from, &l, &u, time(round)) else {
                break;
            };
            (from, self.k) = (x, k);
            let Some(now) = self.bound(model, bodies, (&lo, &hi), opts) else {
                break;
            };
            let worth = best.is_none_or(|b| now - b > WORTH * (self.value - b));
            best = Some(best.map_or(now, |b| b.max(now)));
            if !worth {
                break;
            }
        }
        best
    }
}

/// The variables whose squares add up to less than nothing at the multipliers `k`, and that have ends.
fn bent_down(
    model: &ModelRepr,
    bodies: &[Poly],
    k: &[f64],
    (lo, hi): (&[f64], &[f64]),
) -> Vec<bool> {
    let mut by = vec![0.0; model.n_vars];
    for (p, k) in bodies.iter().zip(std::iter::once(&1.0).chain(k)) {
        for (m, c) in &p.0 {
            if let [(j, 2)] = m[..] {
                by[j] += k * near(c);
            }
        }
    }
    let ends = lo.iter().zip(hi).map(|(l, u)| (u - l).is_finite());
    by.iter().zip(ends).map(|(b, e)| *b < 0.0 && e).collect()
}

/// `model` within the box, as a minimum, with `(l + u) x - l u` for `x^2` where `x` is `bent`. Its
/// numbers are rounded: it is for a local solver.
fn with_chords(
    model: &ModelRepr,
    bodies: &[Poly],
    bent: &[bool],
    (lo, hi): (&[f64], &[f64]),
) -> Option<ModelRepr> {
    let mut arena = ExprArena::new();
    let mut variables = model.variables.clone();
    let mut nodes = Vec::with_capacity(variables.len());
    for (j, v) in variables.iter_mut().enumerate() {
        // An interior-point method has no room between two ends that are almost one.
        let room = |v: f64| ROOM * v.abs().max(1.0);
        v.lb = vec![lo[j] - room(lo[j])];
        v.ub = vec![hi[j] + room(hi[j])];
        nodes.push(arena.add(ExprNode::Variable {
            name: v.name.clone(),
            index: j,
            size: 1,
            shape: vec![],
        }));
    }
    let mut written = |p: &Poly| -> Option<ExprId> {
        let (mut constant, mut terms) = (0.0, Vec::with_capacity(p.0.len()));
        let mut slopes: BTreeMap<usize, f64> = BTreeMap::new();
        for (m, c) in &p.0 {
            let c = near(c);
            let (i, j) = match m[..] {
                [] => {
                    constant += c;
                    continue;
                }
                [(j, 1)] => {
                    *slopes.entry(j).or_default() += c;
                    continue;
                }
                [(j, 2)] if bent[j] => {
                    *slopes.entry(j).or_default() += c * (lo[j] + hi[j]);
                    constant -= c * lo[j] * hi[j];
                    continue;
                }
                [(j, 2)] => (j, j),
                [(i, 1), (j, 1)] => (i, j),
                _ => return None,
            };
            let product = arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: nodes[i],
                right: nodes[j],
            });
            terms.push(scaled(&mut arena, c, product));
        }
        for (j, c) in slopes {
            terms.push(scaled(&mut arena, c, nodes[j]));
        }
        terms.push(arena.add(ExprNode::Constant(constant)));
        Some(sum_of(&mut arena, terms))
    };
    let objective = written(&bodies[0])?;
    let mut constraints = Vec::with_capacity(model.constraints.len());
    for (c, p) in model.constraints.iter().zip(&bodies[1..]) {
        constraints.push(ConstraintRepr {
            body: written(p)?,
            ..c.clone()
        });
    }
    Some(ModelRepr {
        arena,
        objective,
        objective_sense: ObjectiveSense::Minimize,
        constraints,
        variables,
        n_vars: model.n_vars,
    })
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

    /// `n` steps of a spring with friction, `v_(k+1) = v_k + h (u_k - s y_k - c v_k^2)` and
    /// `y_(k+1) = y_k + h v_k`, from rest at `y_0`, with the squares of the way as its cost. Only the
    /// controls have two ends. First all `y`, then all `v`, then all `u`.
    fn spring(n: usize, r: &mut Random) -> (Model, f64, [f64; 3]) {
        let c = VarType::Continuous;
        let mut m = Model::new();
        let start = r.within(3.0, 8.0);
        let (h, s, f) = (4.0 / n as f64, r.within(0.02, 0.06), r.within(0.1, 0.3));
        let mut state = |first: f64, least: f64| -> Vec<Var> {
            (0..=n)
                .map(|k| match k {
                    0 => m.add_var(c, first, first).unwrap(),
                    _ => m.add_var(c, least, f64::INFINITY).unwrap(),
                })
                .collect()
        };
        let (y, v) = (state(start, f64::NEG_INFINITY), state(0.0, -2.0));
        let u: Vec<Var> = (0..n).map(|_| m.add_var(c, -0.5, 0.5).unwrap()).collect();
        let mut cost = Expr::from(0.0);
        for k in 0..n {
            m.add_constraint(0.0, y[k + 1] - y[k] - h * v[k], 0.0)
                .unwrap();
            let force = u[k] - s * y[k] - f * v[k].pow(2.0);
            m.add_constraint(0.0, v[k + 1] - v[k] - h * force, 0.0)
                .unwrap();
            cost = cost + h * y[k + 1].pow(2.0);
        }
        m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
        (m, start, [h, s, f])
    }

    /// The multipliers of the model leave a gap where a square has a negative one. With ends from
    /// the rows and chords between them it is closed in most cases, and no way of the spring costs
    /// less than the bound in any.
    #[test]
    fn chords_between_the_ends_of_states() {
        let (mut r, mut closed, mut late) = (Random(2_463_534_242), 0, 0);
        for case in 0..24 {
            let n = 4 + case % 9;
            let (m, start, [h, s, f]) = spring(n, &mut r);
            let model = repr(&m);
            let found = solve(&model, &opts(true)).expect("of this kind");
            let value = found.objective.unwrap();
            let Some(bound) = found.bound else { continue };
            closed += usize::from(found.status == SolveStatus::Optimal);
            late += usize::from(found.status == SolveStatus::Optimal && found.local_calls > 1);
            assert!(bound <= value);
            for way in 0..300 {
                let (mut y, mut v, mut cost, mut fits) = (start, 0.0, 0.0, true);
                for k in 0..n {
                    let u = match way % 3 {
                        0 => r.within(-0.5, 0.5),
                        1 => [-0.5, 0.5][usize::from(k > way % n)],
                        _ => [-0.5, 0.5][usize::from(r.within(0.0, 1.0) < 0.5)],
                    };
                    (y, v) = (y + h * v, v + h * (u - s * y - f * v * v));
                    cost += h * y * y;
                    fits &= v >= -2.0;
                }
                assert!(!fits || cost >= bound - 1e-7, "{cost} {bound}");
            }
        }
        assert!(closed >= 12 && late >= 6, "{closed} {late}");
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
