//! A model that is convex where the objective presses on it, by the multipliers of its best
//! point.
//!
//! An equation that is not linear is never convex, and with one the convex method gives a model
//! up. But in
//!
//! ```text
//! max sum_t w_t log(c_t)   with   y_t = F(k_t, l_t, e_t),   c_t + i_t = y_t,   ...
//! ```
//!
//! the objective only ever wants more of `y_t`, and for a concave `F` the side `y_t <= F(..)` is
//! convex: the other one may be left out. That is the case where the equation's multiplier has
//! the sign of its convex side. A local solver gives the multipliers with a point, the signs are
//! looked up, and the multipliers and the tangents at the point then make the bound
//! ([`ConvexPart`]). There is no search, so a model of a thousand variables takes little
//! longer than one of ten. Nothing here is taken on trust from the local solver: the bound holds
//! for any multipliers, and only closes the gap with the right ones.
//!
//! The spatial search on such a model splits its variables one by one, and the gap it starts with
//! is a part of each term (`docs/dev/performance-plan.md`, section 314).

use crate::pounce_local::PounceLocal;
use discopt_core::bnb::convex_solve::ConvexPart;
use discopt_core::bnb::spatial_solve::{
    box_centre, first_point, Solution, SolveOptions, SolveStatus,
};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use std::time::Duration;

/// Of the time, the part that one local solve may take. All of them have twice that.
const SHARE: u32 = 4;
/// Of the gap, what the multipliers may give up for the variables without a side, in turn.
const TILTS: [f64; 2] = [0.05, 0.5];

/// Where the local solver begins: at the caller's point, with a 0 for what that does not say, as a
/// `.nl` file means it, and in the middle of the box.
fn starts(given: Option<&[f64]>, lo: &[f64], hi: &[f64]) -> Vec<Vec<f64>> {
    let inside = |j: usize, v: f64| if v.is_finite() { v } else { 0.0 }.clamp(lo[j], hi[j]);
    let given = given.filter(|x| x.len() == lo.len());
    let near = |j: usize| inside(j, given.map_or(0.0, |x| x[j]));
    vec![(0..lo.len()).map(near).collect(), box_centre(lo, hi)]
}

/// `model` by the multipliers of its best point; `None` where its objective is not convex or an
/// equation has no convex side. The status is `Unresolved` where a gap is left, and the bound
/// holds, if there is one.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    let plain = (model.variables.iter()).all(|v| v.size == 1 && v.var_type == VarType::Continuous);
    if !opts.extra.one_sided || hooked || !plain || opts.max_nodes == 0 {
        return None;
    }
    let started = Instant::now();
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    let part = ConvexPart::of(model, deadline).ok()??;
    // An inequality may be left out as a whole: with fewer rows the bound is only lower, and the
    // point is checked on the model. Without a whole equation there is too little left.
    let whole = |c: &discopt_core::expr::ConstraintRepr| c.sense != ConstraintSense::Eq;
    if !(model.constraints.iter().zip(part.kept())).all(|(c, k)| whole(c) || k[0] || k[1]) {
        return None;
    }
    let _part = within("the convex sides of the rows");
    let share = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let (lo, hi): (Vec<f64>, Vec<f64>) = model.variables.iter().map(|v| (v.lb[0], v.ub[0])).unzip();
    let left = || {
        share.map_or(Duration::MAX, |t| {
            (2 * t).saturating_sub(started.elapsed()).min(t)
        })
    };
    let solved = |form: &ModelRepr, start: &[f64]| {
        let own = PounceLocal::new(form).ok()?;
        let mut own = own.with_options(&opts.local_options).ok()?;
        let (x, weight) = own.solve_dual(start, &lo, &hi, left())?;
        x.iter().all(|v| v.is_finite()).then_some((x, weight?))
    };
    let (start, x, weight) = starts(opts.start.as_deref(), &lo, &hi)
        .into_iter()
        .find_map(|start| {
            let (x, weight) = solved(part.model(), &start)?;
            Some((start, x, weight))
        })?;
    // The sides that were left out may hold there by themselves. If not, this is a good start.
    let inner = SolveOptions {
        time_limit: share,
        start: Some(x.clone()),
        ..opts.clone()
    };
    let mut found = crate::unstarted(model, &inner);
    if found.objective.is_none() {
        found = first_point(model, &inner, local).ok()?;
    }
    found.status = SolveStatus::Unresolved;
    let Some(value) = found.objective else {
        return Some(found);
    };
    let closed = |b: Option<f64>| b.is_some_and(|b| crate::linear::gap_closed(value, b, opts));
    if let Some(near) = part.near(&x, value, deadline) {
        found.bound = near.bound_from(&weight, &x);
        let open = near.open(&weight, &x);
        let gap = (opts.rel_gap * value.abs()).max(opts.abs_gap);
        for share in if open.is_empty() { &[][..] } else { &TILTS } {
            if closed(found.bound) {
                break;
            }
            // A variable without a side takes no slope towards it, not even a rounded one. A
            // small reward for going there leaves one away from it, and this much of the gap.
            let each = share * gap / open.len() as f64;
            let tilt = |&(j, up): &(usize, bool)| {
                let t = each / x[j].abs().max(1.0);
                (j, if up { -t } else { t })
            };
            let form = part.tilted(&open.iter().map(tilt).collect::<Vec<_>>());
            let Some((x, weight)) = solved(&form, &x).or_else(|| solved(&form, &start)) else {
                break;
            };
            let other = near.bound_from(&weight, &x);
            found.bound = match (found.bound, other) {
                (Some(a), Some(b)) if model.objective_sense == ObjectiveSense::Minimize => {
                    Some(a.max(b))
                }
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
        }
    }
    if let Some(log) = &opts.log {
        log.line(&format!(
            "the convex sides of the rows alone: bound {:.9e}, best point {value:.9e}",
            found.bound.unwrap_or(f64::NAN)
        ));
    }
    if closed(found.bound) {
        found.status = SolveStatus::Optimal;
    }
    Some(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{Expr, Model, Var};
    use discopt_core::expr::ObjectiveSense::{self, Maximize, Minimize};
    use discopt_core::expr::VarType::Continuous;

    fn opts(one_sided: bool, nodes: usize) -> SolveOptions {
        let mut o = SolveOptions {
            max_nodes: nodes,
            ..SolveOptions::default()
        };
        o.extra.one_sided = one_sided;
        o
    }

    /// Output from capital and labour, `(a k^-r + b l^-s ..)^(-1 / ..)`, the exponents rounded to 15
    /// digits.
    fn output(k: Var, l: Var, a: f64) -> Expr {
        let both = 0.3 * k.pow(-0.427777777777778) * l.pow(-0.794444444444445);
        (a * k.pow(-0.342222222222222) + both).pow(-0.818181818181818)
    }

    /// Growth over `periods` (Ramsey 1928): capital is what investment adds to, and the logarithms
    /// of consumption count, with a little for a balance `z` that has no bounds at all. Without
    /// `sides`, nothing else has an upper one.
    fn growth(periods: usize, a: f64, sense: ObjectiveSense, sides: bool) -> Model {
        let mut m = Model::new();
        let (most, mut goal) = (if sides { 50.0 } else { f64::INFINITY }, Expr::from(0.0));
        let (mut before, mut z_before) = (None, None);
        for t in 0..periods {
            let (low, high) = if t == 0 { (2.0, 2.0) } else { (0.1, most) };
            let k = m.add_var(Continuous, low, high).unwrap();
            let l = m.add_var(Continuous, 0.1, most).unwrap();
            let y = m.add_var(Continuous, 0.0, most).unwrap();
            let c = m.add_var(Continuous, 0.01, most).unwrap();
            let i = m.add_var(Continuous, 0.0, most).unwrap();
            m.add_constraint(0.0, y - output(k, l, a), 0.0).unwrap();
            m.add_constraint(0.0, y - c - i, 0.0).unwrap();
            m.add_constraint(f64::NEG_INFINITY, 1.0 * l, 1.0 + 0.1 * t as f64)
                .unwrap();
            if let Some((k0, i0)) = before {
                m.add_constraint(0.0, k - 0.8 * k0 - i0, 0.0).unwrap();
            }
            let z = m
                .add_var(Continuous, f64::NEG_INFINITY, f64::INFINITY)
                .unwrap();
            let last = z_before.map_or(Expr::from(0.0), |z: Var| 0.3 * z);
            m.add_constraint(0.0, 0.7 * z - last - 0.9 * y + 1.1 * i, 0.0)
                .unwrap();
            (before, z_before) = (Some((k, i)), Some(z));
            goal += 0.9f64.powi(t as i32) * c.log() + 0.01 * z;
        }
        let sign = if sense == Maximize { 1.0 } else { -1.0 };
        m.set_objective(sense, sign * goal).unwrap();
        m
    }

    /// At once, and to the value that the search finds.
    #[test]
    fn growth_is_solved_by_its_prices() {
        for (sense, a) in [(Maximize, 0.8), (Minimize, 0.8), (Maximize, 0.3)] {
            let m = whole(&growth(2, a, sense, true));
            let (own, search) = (
                crate::solve(&m, &opts(true, 1_000)).unwrap(),
                crate::solve(&m, &opts(false, 100_000)).unwrap(),
            );
            assert_eq!(own.status, SolveStatus::Optimal);
            assert_eq!(own.nodes, 0, "a search");
            assert_eq!(search.status, SolveStatus::Optimal);
            assert!(search.nodes > 0, "no search");
            let (v, w) = (own.objective.unwrap(), search.objective.unwrap());
            assert!((v - w).abs() <= 1e-4 * w.abs().max(1.0), "{v} {w}");
        }
    }

    /// The box comes from the rows and the best point.
    #[test]
    fn many_periods_without_bounds_take_no_search() {
        let m = whole(&growth(40, 0.8, Maximize, false));
        let s = crate::solve(&m, &opts(true, 1_000)).unwrap();
        assert_eq!((s.status, s.nodes), (SolveStatus::Optimal, 0));
    }

    /// Random costs, of which some press on the side that is not convex: whatever the multipliers
    /// say, no point of the model is below the bound, and the value is that of the search.
    #[test]
    fn a_bound_holds_whichever_side_is_pressed_on() {
        let mut state = 0x313u64;
        let mut unit = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut closed, mut open, mut checks) = (0, 0, 0);
        for case in 0..40 {
            let (a, b) = (0.5 + unit(), 0.5 + unit());
            let cost = [0; 4].map(|_| 2.0 * unit() - 1.0);
            let mut m = Model::new();
            let [x, y] = [0; 2].map(|_| m.add_var(Continuous, 0.5, 3.0).unwrap());
            let [u, v] = [0; 2].map(|_| m.add_var(Continuous, -50.0, 50.0).unwrap());
            m.add_constraint(0.0, u - a * x.pow(2.0) - y.exp(), 0.0)
                .unwrap();
            m.add_constraint(0.0, v - b * (x * y).pow(0.5), 0.0)
                .unwrap();
            m.add_constraint(f64::NEG_INFINITY, x + y, 4.0).unwrap();
            let goal = cost[0] * x + cost[1] * y + cost[2] * u + cost[3] * v;
            m.set_objective(Minimize, goal).unwrap();
            let m = whole(&m);
            let mut local = PounceLocal::new(&m).unwrap();
            let own = solve(&m, &opts(true, 1_000), &mut local).expect("a side each and a point");
            let value = |x: f64, y: f64| {
                let (u, v) = (a * x * x + y.exp(), b * (x * y).sqrt());
                cost[0] * x + cost[1] * y + cost[2] * u + cost[3] * v
            };
            let bound = own.bound.expect("no side is open");
            for _ in 0..500 {
                let (x, y) = (0.5 + 2.5 * unit(), 0.5 + 2.5 * unit());
                if x + y <= 4.0 {
                    assert!(value(x, y) >= bound - 1e-9, "case {case}: {bound}");
                    checks += 1;
                }
            }
            match own.status {
                SolveStatus::Optimal => closed += 1,
                _ => open += 1,
            }
            let [with, without] =
                [true, false].map(|on| crate::solve(&m, &opts(on, 100_000)).unwrap());
            assert_eq!(with.status, SolveStatus::Optimal);
            let (v, w) = (with.objective.unwrap(), without.objective.unwrap());
            assert!((v - w).abs() <= 1e-3, "case {case}: {v} {w}");
        }
        assert!(
            closed >= 20 && open >= 5 && checks > 10_000,
            "{closed} {open} {checks}"
        );
    }
}
