//! A model in blocks without a scale that linear rows hold together, by the multipliers of its
//! best point.
//!
//! For `min sum_k f_k(x_k)` over linear rows `sum_k A_k x_k = b` and a box, and any `u`,
//!
//! ```text
//! L(u) = sum_k min { f_k(x_k) + u A_k x_k } - u b
//! ```
//!
//! is a bound ([`crate::columns`]). Finding the best `u` by column generation takes many rounds:
//! three models of two or three blocks were open after 60 s of it. But where `L` reaches the optimum
//! at all, it does so at the multipliers of the optimal point, as `f_k + u A_k` then has its least
//! value there. A local solver gives them with the point, and a single round decides.
//!
//! It is tried on blocks that [`crate::scale`] solves, which are those of a mixture in phases: the
//! rows are the balances of the components, `u` their chemical potentials with the sign changed,
//! and `f_k + u A_k` is how far the energy of phase `k` lies above the tangent plane (Michelsen
//! 1982). On 72 models with blocks of any other kind, pricing the rows gave a better bound than the
//! search on one (`docs/dev/performance-plan.md`, section 311).
//!
//! And it is tried where every variable is a block of its own with all rows priced, and some of
//! them are not linear: a budget spread over things that give `x e^(-a x^2)` each. The rows
//! are then sums of functions of one variable, and so is `L`. What a search makes of such a row is a
//! relaxation of each term, which adds up over the terms; here every variable goes to its global
//! minimum instead, and with many terms the gap of `L` is small (Aubin and Ekeland 1976; section 316).

use crate::blocks::split;
use crate::pounce_local::PounceLocal;
use crate::pricing::{At, How};
use crate::{columns, scale, DantzigWolfeOptions};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{ExprId, ModelRepr, ObjectiveSense, VarInfo, VarType};
use std::collections::BTreeSet;

/// Of the time, the part that this may take.
const SHARE: u32 = 3;
/// Most variables.
const VARIABLES: usize = 200;
/// Most nodes, so that a block that stalls ends without a time limit as well.
const NODES: usize = 100_000;
/// Points of a range at which a function of one variable is looked at, and how far that goes from
/// the best point.
const SAMPLES: usize = 400;
const FAR: f64 = 1e3;
/// Of the gap that the whole may have, the part for the blocks.
const GAP: f64 = 0.8;

/// The rows to price: every linear one that reads more than one block, or has a scale.
fn coupling(model: &ModelRepr) -> Option<BTreeSet<usize>> {
    let linear = model.constraints.iter().enumerate();
    let linear: BTreeSet<usize> = (linear.filter(|(_, c)| model.arena.is_linear(c.body)))
        .map(|(i, _)| i)
        .collect();
    let blocks = split(model, &BTreeSet::new(), &linear)?;
    let priced: BTreeSet<usize> = (blocks.coupling.iter())
        .filter(|(i, terms)| {
            let own = terms.first().and_then(|t| t.1);
            let one = own.is_some() && terms.iter().all(|t| t.1 == own);
            !one || model.constraints[*i].rhs != 0.0
        })
        .map(|(i, _)| *i)
        .collect();
    (!priced.is_empty()).then_some(priced)
}

/// Every row, if each variable is then a block of its own, but for those that are linear everywhere,
/// and a row that is not linear reads more than one block. With the number of blocks.
pub(crate) fn alone(model: &ModelRepr) -> Option<(BTreeSet<usize>, usize)> {
    let continuous = |v: &VarInfo| v.var_type == VarType::Continuous;
    if !model.variables.iter().all(continuous) {
        return None;
    }
    let all: BTreeSet<usize> = (0..model.constraints.len()).collect();
    let blocks = split(model, &BTreeSet::new(), &all)?;
    let curved = |i: usize| !model.arena.is_linear(model.constraints[i].body);
    let shared = (blocks.coupling.iter()).any(|(i, terms)| {
        let mut on: Vec<usize> = terms.iter().filter_map(|t| t.1).collect();
        on.sort_unstable();
        on.dedup();
        on.len() > 1 && curved(*i)
    });
    let linear = |t: &ExprId| model.arena.is_linear(*t);
    let flat = |k: usize| {
        let own = (blocks.coupling.iter()).flat_map(|(_, terms)| terms);
        let own = own.filter(|t| t.1 == Some(k)).map(|t| &t.0 .1);
        own.chain(blocks.blocks[k].goal.iter().map(|t| &t.1))
            .all(linear)
    };
    let one = |k: usize| blocks.blocks[k].own.len() == 1 || flat(k);
    let count = blocks.blocks.len();
    (shared && (0..count).all(one)).then_some((all, count))
}

/// At least what the blocks of [`alone`] can give at the multipliers `u` of the rows, as the model is
/// minimised: each function of one variable at some points of its range and at `x`.
pub(crate) fn at_most(model: &ModelRepr, u: &[f64], x: &[f64]) -> Option<f64> {
    let all: BTreeSet<usize> = (0..model.constraints.len()).collect();
    let blocks = split(model, &BTreeSet::new(), &all)?;
    let mut least = vec![f64::INFINITY; blocks.blocks.len()];
    let mut fixed = 0.0;
    let mut y = x.to_vec();
    for k in 0..=SAMPLES + 1 {
        if k > 0 {
            for (y, (v, &x)) in y.iter_mut().zip(model.variables.iter().zip(x)) {
                let (lo, hi) = (v.lb[0].max(x - FAR), v.ub[0].min(x + FAR));
                *y = lo + (hi - lo) * (k - 1) as f64 / SAMPLES as f64;
            }
        }
        let value = |t: &(f64, ExprId)| t.0 * model.arena.evaluate(t.1, &y);
        let mut own: Vec<f64> = (blocks.blocks.iter())
            .map(|b| b.goal.iter().map(value).sum())
            .collect();
        fixed = blocks.goal.iter().map(value).sum();
        for ((i, terms), &u) in blocks.coupling.iter().zip(u) {
            let row = &model.constraints[*i];
            let u = columns::signed(u, row.sense);
            fixed -= u * row.rhs;
            for (t, block) in terms {
                match block {
                    Some(b) => own[*b] += u * value(t),
                    None => fixed += u * value(t),
                }
            }
        }
        for (least, v) in least.iter_mut().zip(own) {
            *least = v.min(*least);
        }
    }
    let sum = fixed + least.iter().sum::<f64>();
    sum.is_finite().then_some(sum)
}

/// `model` by the multipliers of its best point, which `look` finds in at most the nodes it is
/// given; `None` where its blocks are of another kind. The status is `Unresolved` where a gap is
/// left, and the bound holds.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
    look: impl Fn(&ModelRepr, &SolveOptions, &mut PounceLocal) -> Option<Solution>,
) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    let small = model.n_vars <= VARIABLES && model.variables.iter().all(|v| v.size == 1);
    if !opts.extra.faces || hooked || !small {
        return None;
    }
    let started = Instant::now();
    let phases = || {
        let priced = coupling(model)?;
        // Which rows are priced decides, and the multipliers do not.
        let blocks = columns::blocks(model, &priced, &vec![0.0; priced.len()])?;
        let own = |b: &ModelRepr| crate::linear::is_linear(b) || scale::has_none(b, opts);
        let flat = |b: &(ModelRepr, usize)| crate::linear::is_linear(&b.0);
        let of_kind = blocks.iter().all(|b| own(&b.0)) && !blocks.iter().all(flat);
        of_kind.then(|| (priced, blocks.iter().map(|b| b.1).sum::<usize>()))
    };
    let (priced, count, single) = match phases() {
        Some((priced, count)) => (priced, count, false),
        None => alone(model).map(|(priced, count)| (priced, count, true))?,
    };
    let share = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let inner = SolveOptions {
        time_limit: share,
        max_nodes: 1,
        log: None,
        first_point: None,
        memory: None,
        ..opts.clone()
    };
    let first = look(model, &inner, local)?;
    if matches!(first.status, SolveStatus::Optimal | SolveStatus::Infeasible) {
        return Some(first);
    }
    let x = first.x.as_ref()?;
    let rates = local.multipliers_by_distance(x, model)?;
    // A share of the usual kind would not do for a block, as it has the least value 0 there.
    let gap = (opts.rel_gap * first.objective?.abs()).max(opts.abs_gap);
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let value = sign * first.objective?;
    if single && at_most(model, &rates, x).is_none_or(|b| b < value - gap) {
        return Some(Solution {
            status: SolveStatus::Unresolved,
            ..first
        });
    }
    let options = DantzigWolfeOptions::default();
    let how = How {
        branch: false,
        at: Some(At {
            u: priced.iter().map(|&i| rates[i]).collect(),
            gap: GAP * gap / count as f64,
        }),
        ..How::plain(&options, model.n_vars)
    };
    let inner = SolveOptions {
        time_limit: share.map(|t| t.saturating_sub(started.elapsed())),
        max_nodes: opts.max_nodes.saturating_sub(first.nodes).min(NODES),
        start: Some(x.clone()),
        ..inner
    };
    let part = discopt_core::debug::within("the blocks at the multipliers of the best point");
    let mut found = columns::solve(model, &inner, &priced, &how).ok()?;
    drop(part);
    // A point that misses a row by the tolerance can be a little better than all that do not.
    if let (Some(bound), Some(value)) = (found.bound.as_mut(), found.objective) {
        *bound = match model.objective_sense {
            ObjectiveSense::Minimize => bound.min(value),
            ObjectiveSense::Maximize => bound.max(value),
        };
    }
    if let Some(log) = &opts.log {
        log.line(&format!(
            "{} blocks at the multipliers of the best point: bound {:.9e}",
            count,
            found.bound.unwrap_or(f64::NAN)
        ));
    }
    found.nodes += first.nodes;
    found.local_calls += first.local_calls;
    if found.status != SolveStatus::Optimal {
        found.status = SolveStatus::Unresolved;
    }
    Some(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{Expr, Model, Var};
    use discopt_core::expr::ObjectiveSense::{Maximize, Minimize};
    use discopt_core::expr::VarType::Continuous;

    /// The energy of a phase with `x` and `y` of two components (Redlich and Kister 1948).
    fn phase(x: Var, y: Var, a: f64, b: f64) -> Expr {
        let all = || x + y;
        let ideal = x * (x / all()).log() + y * (y / all()).log();
        ideal + a * x * y / all() + b * x * y * (x - y) / all().pow(2.0)
    }

    /// Phases of a mixture of `feed`, each with its `a` and `b`.
    fn mixture(feed: [f64; 2], phases: &[(f64, f64)], sense: ObjectiveSense) -> Model {
        let mut m = Model::new();
        let (mut goal, mut sums) = (Expr::from(0.0), [Expr::from(0.0), Expr::from(0.0)]);
        for &(a, b) in phases {
            let [x, y] = feed.map(|f| m.add_var(Continuous, 1e-7, f).unwrap());
            goal += phase(x, y, a, b);
            sums[0] += x;
            sums[1] += y;
        }
        let sign = if sense == Minimize { 1.0 } else { -1.0 };
        m.set_objective(sense, sign * goal).unwrap();
        for (sum, f) in sums.into_iter().zip(feed) {
            m.add_constraint(f, sum, f).unwrap();
        }
        m
    }

    fn opts(faces: bool, nodes: usize) -> SolveOptions {
        let mut o = SolveOptions {
            max_nodes: nodes,
            ..SolveOptions::default()
        };
        o.extra.faces = faces;
        o
    }

    #[test]
    fn a_mixture_is_solved_by_the_potentials_of_its_best_point() {
        for sense in [Minimize, Maximize] {
            let m = whole(&mixture([0.45, 0.55], &[(2.6, 0.3); 2], sense));
            let s = crate::solve(&m, &opts(true, 1_000)).unwrap();
            assert_eq!(
                s.status,
                SolveStatus::Optimal,
                "{:?} {:?}",
                s.objective,
                s.bound
            );
            assert_eq!(
                s.method,
                discopt_core::bnb::spatial_solve::SolveMethod::Decomposition
            );
            let without = crate::solve(&m, &opts(false, 1_000)).unwrap();
            assert_ne!(
                without.status,
                SolveStatus::Optimal,
                "no test: the tree does it"
            );
            // Both have the point.
            assert!((s.objective.unwrap() - without.objective.unwrap()).abs() < 1e-6);
        }
    }

    #[test]
    fn it_agrees_with_the_tree() {
        let (mut state, mut closed, mut checks) = (11u64, 0, 0);
        let mut within = |lo: f64, hi: f64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * (state >> 12) as f64 / (1u64 << 52) as f64
        };
        for _ in 0..12 {
            let x = within(0.1, 0.9);
            let phases = [(); 2].map(|()| (within(0.5, 3.0), within(-0.8, 0.8)));
            let m = whole(&mixture([x, 1.0 - x], &phases, Minimize));
            let a = crate::solve(&m, &opts(true, 5_000)).unwrap();
            let b = crate::solve(&m, &opts(false, 200)).unwrap();
            assert!(a.bound.unwrap() <= b.objective.unwrap() + 1e-9);
            assert!(b.bound.unwrap() <= a.objective.unwrap() + 1e-9);
            closed += usize::from(a.status == SolveStatus::Optimal);
            checks += 1;
        }
        assert!(checks == 12 && closed >= 10, "{closed} of {checks}");
    }

    /// `x^2 + y^2 - 3 z^2` with `x + y + z` in some range: any multiplier of the right sign gives
    /// a bound, and one of the wrong sign is not used.
    #[test]
    fn a_multiplier_of_the_wrong_sign_makes_no_bound() {
        let mut checks = 0;
        for (lower, upper) in [(f64::NEG_INFINITY, 1.0), (0.5, f64::INFINITY), (0.5, 0.5)] {
            let mut m = Model::new();
            let v = [(); 3].map(|()| m.add_var(Continuous, 0.0, 1.0).unwrap());
            let square = |v: Var| v.pow(2.0);
            m.set_objective(Minimize, square(v[0]) + square(v[1]) - 3.0 * square(v[2]))
                .unwrap();
            m.add_constraint(lower, v[0] + v[1] + v[2], upper).unwrap();
            let r = whole(&m);
            let least = crate::solve(&r, &opts(false, 10_000)).unwrap();
            assert_eq!(least.status, SolveStatus::Optimal);
            for u in [-3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0] {
                let options = DantzigWolfeOptions::default();
                let how = How {
                    branch: false,
                    at: Some(At {
                        u: vec![u],
                        gap: 1e-7,
                    }),
                    ..How::plain(&options, r.n_vars)
                };
                let s = columns::solve(&r, &opts(true, 10_000), &BTreeSet::from([0]), &how);
                let bound = s.unwrap().bound.unwrap();
                assert!(
                    bound <= least.objective.unwrap() + 1e-9,
                    "{u} in {lower}..{upper}"
                );
                checks += 1;
            }
        }
        assert_eq!(checks, 21);
    }

    /// Only what holds with equality has a force.
    #[test]
    fn multipliers_come_from_the_point() {
        for (sense, sign) in [(Minimize, 1.0), (Maximize, -1.0)] {
            let mut m = Model::new();
            let v = [(); 3].map(|()| m.add_var(Continuous, 0.0, 1.0).unwrap());
            let goal = (v[0] - 1.0).pow(2.0) + 2.0 * v[1].pow(2.0) + 7.0 * v[2];
            m.set_objective(sense, sign * goal).unwrap();
            m.add_constraint(0.4, v[0] + v[1] + v[2], 0.4).unwrap();
            m.add_constraint(f64::NEG_INFINITY, v[0] - v[1], 5.0)
                .unwrap();
            let r = whole(&m);
            // 2 (x - 1) + u = 0 and 4 y + u = 0 where x + y = 0.4: y < 0, so y = 0.
            let mut local = PounceLocal::new(&r).unwrap();
            let u = local.multipliers_by_distance(&[0.4, 0.0, 0.0], &r).unwrap();
            assert!((u[0] - 1.2).abs() < 1e-12 && u[1].abs() < 1e-12, "{u:?}");
        }
    }

    /// `sum c_j x_j` as little as possible for returns `sum a_ij x_j exp(-b_j x_j^2) >= r_i`.
    fn returns(n: usize, rows: usize, sense: ObjectiveSense) -> Model {
        let mut state = 5u64;
        let mut within = |lo: f64, hi: f64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * (state >> 12) as f64 / (1u64 << 52) as f64
        };
        let mut m = Model::new();
        let x: Vec<Var> = (0..n)
            .map(|_| m.add_var(Continuous, 0.0, 10.0).unwrap())
            .collect();
        let sign = if sense == Minimize { 1.0 } else { -1.0 };
        let cost = x
            .iter()
            .fold(Expr::from(0.0), |e, &x| e + within(1.0, 5.0) * x);
        m.set_objective(sense, sign * cost).unwrap();
        for _ in 0..rows {
            let of = |x: Var| within(0.5, 3.0) * (x * (-within(0.02, 0.2) * x.pow(2.0)).exp());
            let sum = x
                .iter()
                .copied()
                .map(of)
                .fold(Expr::from(0.0), |e, t| e + t);
            m.add_constraint(0.9 * n as f64, sum, f64::INFINITY)
                .unwrap();
        }
        m
    }

    /// Every variable goes to its global minimum by itself.
    #[test]
    fn a_budget_over_many_things_is_solved_by_its_prices() {
        for sense in [Minimize, Maximize] {
            let m = whole(&returns(30, 3, sense));
            let [with, without] = [true, false].map(|faces| {
                let s = crate::solve(&m, &opts(faces, 300)).unwrap();
                (s.status, s.objective.unwrap(), s.bound.unwrap())
            });
            assert_eq!(with.0, SolveStatus::Optimal, "{with:?}");
            assert_ne!(without.0, SolveStatus::Optimal, "no test: the tree does it");
            let sign = if sense == Minimize { 1.0 } else { -1.0 };
            assert!(sign * (with.1 - with.2) >= 0.0, "{with:?}");
            assert!(sign * (without.1 - with.1) >= -1e-3, "{with:?} {without:?}");
        }
    }

    /// Against the tree on small ones, which it closes.
    #[test]
    fn the_prices_of_a_budget_give_a_bound() {
        let mut checks = 0;
        for (n, rows) in [(2, 1), (3, 1), (3, 2), (4, 1)] {
            let m = whole(&returns(n, rows, Minimize));
            let mut local = PounceLocal::new(&m).unwrap();
            let least = crate::solve(&m, &opts(false, 50_000)).unwrap();
            assert_eq!(least.status, SolveStatus::Optimal);
            let look = |m: &ModelRepr, o: &SolveOptions, _: &mut PounceLocal| {
                let o = SolveOptions {
                    start: least.x.clone(),
                    ..o.clone()
                };
                Some(Solution {
                    status: SolveStatus::Unresolved,
                    ..crate::solve(m, &o).ok()?
                })
            };
            let s = solve(&m, &opts(true, 50_000), &mut local, look).expect("of this kind");
            let (bound, value) = (s.bound.unwrap(), least.objective.unwrap());
            assert!(bound <= value + 1e-9, "{n} {rows}: {bound} {value}");
            checks += 1;
        }
        assert_eq!(checks, 4);
    }

    #[test]
    fn other_models_are_left_alone() {
        let mut m = Model::new();
        let v = [(); 4].map(|()| m.add_var(Continuous, 0.1, 1.0).unwrap());
        // The block of `v[2]` and `v[3]` has a scale.
        let goal = v[0] * v[1] + v[2] * v[3] + v[2].exp();
        m.set_objective(Minimize, goal).unwrap();
        m.add_constraint(1.0, v[0] + v[2], 1.0).unwrap();
        let r = whole(&m);
        let mut local = PounceLocal::new(&r).unwrap();
        let look = |_: &ModelRepr, _: &SolveOptions, _: &mut PounceLocal| -> Option<Solution> {
            panic!("no search for a model of another kind")
        };
        assert!(solve(&r, &opts(true, 100), &mut local, look).is_none());
    }
}
