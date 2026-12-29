//! [`solve_judged`](crate::solve_judged) against the enumeration of small models.

use crate::nodes_tests::whole;
use crate::{
    solve, solve_judged, Caller, Expr, JudgedAnswer, Model, NodeDone, Row, SoFar, SolveOptions,
    SolveStatus, Var, Verdict,
};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::expr::{ModelRepr, ObjectiveSense, VarType};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const INF: f64 = f64::INFINITY;

pub(crate) struct Random(pub(crate) u64);

impl Random {
    pub(crate) fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }

    pub(crate) fn within(&mut self, low: i64, high: i64) -> f64 {
        (low + self.below((high - low + 1) as u64) as i64) as f64
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Linear,
    /// Products of any two variables.
    Quadratic,
    /// Products of 0/1 variables, a MILP with more columns.
    Products,
    /// A sum of squares.
    Convex,
}

/// Its continuous variable, which is the last one.
#[derive(Clone, Copy, PartialEq)]
enum Last {
    None,
    /// With a linear term.
    Line,
    /// With `(y - 1)^2` and a product with the first integer.
    Curve,
}

/// A model with a few integers, and equal columns and rows that give it symmetries.
fn random(r: &mut Random, kind: Kind, last: Last) -> ModelRepr {
    let mut m = Model::new();
    let n = 4 + r.below(3) as usize;
    let wide = kind != Kind::Products;
    let ends: Vec<(f64, f64)> = (0..n)
        .map(|_| match wide && r.below(3) == 0 {
            true => (r.within(-2, 0), r.within(1, 3)),
            false => (0.0, 1.0),
        })
        .collect();
    let x: Vec<Var> = (ends.iter())
        .map(|&(l, u)| m.add_var(VarType::Integer, l, u).unwrap())
        .collect();
    let same = r.below(2) == 0;
    let mut c: Vec<f64> = (0..n).map(|_| r.within(-6, 6)).collect();
    if same {
        c[1] = c[0];
        c[2] = c[0];
    }
    let mut goal: Expr = x.iter().zip(&c).map(|(&x, &c)| c * x).sum();
    for _ in 0..1 + r.below(2) {
        let mut a: Vec<f64> = (0..n).map(|_| r.within(-3, 5)).collect();
        if same {
            a[1] = a[0];
            a[2] = a[0];
        }
        let row: Expr = x.iter().zip(&a).map(|(&x, &a)| a * x).sum();
        m.add_constraint(-INF, row, r.within(1, 7)).unwrap();
    }
    match kind {
        Kind::Linear => {}
        Kind::Quadratic | Kind::Products => {
            for _ in 0..3 {
                let (i, j) = (r.below(n as u64) as usize, r.below(n as u64) as usize);
                if i != j {
                    goal += r.within(-4, 4) * x[i] * x[j];
                }
            }
        }
        Kind::Convex => {
            for &x in &x {
                goal += (x - r.within(-1, 2) - 0.5).pow(2.0);
            }
        }
    }
    if last != Last::None {
        let y = m.add_var(VarType::Continuous, 0.0, 2.5).unwrap();
        m.add_constraint(-INF, y + x[0] + x[1], 3.0).unwrap();
        goal += match last {
            Last::Curve => (y - 1.0).pow(2.0) + 0.5 * y * x[0],
            _ => r.within(-3, 3) * y,
        };
    }
    let sense = match kind == Kind::Convex || r.below(2) == 0 {
        true => ObjectiveSense::Minimize,
        false => ObjectiveSense::Maximize,
    };
    m.set_objective(sense, goal).unwrap();
    whole(&m)
}

/// Every point of the first `n` columns of `m`, integers.
fn points(m: &ModelRepr, n: usize) -> Vec<Vec<f64>> {
    let mut all = vec![vec![]];
    for v in &m.variables[..n] {
        let values: Vec<f64> = (v.lb[0] as i64..=v.ub[0] as i64)
            .map(|k| k as f64)
            .collect();
        all = (all.iter())
            .flat_map(|x| values.iter().map(|&k| [&x[..], &[k]].concat()))
            .collect();
    }
    all
}

/// A rule that no row says and that has nothing to do with the objective.
pub(crate) fn rule(seed: u64, x: &[f64]) -> bool {
    let mix = |h: u64, v: &f64| (h ^ (*v as i64 + 7) as u64).wrapping_mul(0x100_0000_01b3);
    let h = x
        .iter()
        .fold(seed.wrapping_mul(0x9E37_79B9) ^ 0xcbf2_9ce4, mix);
    (h >> 23) % 5 < 2
}

pub(crate) fn opts() -> SolveOptions {
    SolveOptions {
        rel_gap: 1e-9,
        time_limit: Some(Duration::from_secs(60)),
        threads: 1,
        ..SolveOptions::default()
    }
}

type Seen = Arc<Mutex<Vec<(SoFar, Vec<f64>, bool)>>>;

fn judged(
    m: &ModelRepr,
    opts: &SolveOptions,
    rows: bool,
    judge: impl Fn(&[f64]) -> Verdict + Send + 'static,
) -> (JudgedAnswer, Vec<(SoFar, Vec<f64>, bool)>) {
    let seen: Seen = Arc::default();
    let to = Arc::clone(&seen);
    let caller = Caller {
        judge: Box::new(move |now, x| {
            let said = judge(x);
            to.lock()
                .unwrap()
                .push((*now, x.to_vec(), said == Verdict::Keep));
            said
        }),
        writes_rows: rows,
        on_node: None,
    };
    let found = solve_judged(m, opts, caller, |m, o| solve(m, o).map(Some));
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    (found.unwrap().unwrap(), seen)
}

/// The best value among those of `all` that `m` accepts and `keeps` holds for.
pub(crate) fn best(m: &ModelRepr, all: &[Vec<f64>], keeps: impl Fn(&[f64]) -> bool) -> Option<f64> {
    let mut check = PointCheck::new(m).unwrap();
    let sign = sign(m);
    (all.iter())
        .filter(|x| keeps(x))
        .filter_map(|x| Some(sign * check.check(x).ok()?.objective))
        .reduce(f64::min)
        .map(|v| sign * v)
}

pub(crate) fn sign(m: &ModelRepr) -> f64 {
    match m.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    }
}

fn agrees(what: &str, found: &JudgedAnswer, truth: Option<f64>) {
    let s = &found.solution;
    match truth {
        None => assert_eq!(s.status, SolveStatus::Infeasible, "{what}: {found:?}"),
        Some(v) => {
            assert_eq!(s.status, SolveStatus::Optimal, "{what}: {v} {found:?}");
            let own = s.objective.unwrap();
            assert!(
                (own - v).abs() <= 1e-6 * v.abs().max(1.0),
                "{what}: {own} {v}"
            );
        }
    }
}

#[test]
fn the_best_point_that_is_not_refused_is_found_and_proven() {
    let (mut refused, mut empty) = (0, 0);
    for kind in [Kind::Linear, Kind::Quadratic, Kind::Products, Kind::Convex] {
        for seed in 1..=60 {
            let m = random(&mut Random(seed * 7919 + kind as u64), kind, Last::None);
            let truth = best(&m, &points(&m, m.n_vars), |x| rule(seed, x));
            let keeps = move |x: &[f64]| match rule(seed, x) {
                true => Verdict::Keep,
                false => Verdict::Refuse,
            };
            // The word of the caller has to reach the threads of a search as well.
            let own = SolveOptions {
                threads: if seed % 3 == 0 { 4 } else { 1 },
                ..opts()
            };
            let (found, seen) = judged(&m, &own, false, keeps);
            agrees(&format!("{kind:?} {seed}"), &found, truth);
            assert_eq!(found.refused, seen.iter().filter(|s| !s.2).count());
            // Nobody is asked twice about a point.
            let mut all: Vec<_> = seen.iter().map(|s| format!("{:?}", s.1)).collect();
            all.sort();
            all.dedup();
            assert_eq!(all.len(), seen.len(), "{kind:?} {seed}");
            // What is told is true.
            let sign = sign(&m);
            for (now, x, _) in &seen {
                assert_eq!(x.len(), m.n_vars);
                if let (Some(b), Some(v)) = (now.bound, truth) {
                    assert!(
                        sign * b <= sign * v + 1e-6 * v.abs().max(1.0),
                        "{now:?} {v}"
                    );
                }
                if let (Some(b), Some(v)) = (now.best, truth) {
                    assert!(
                        sign * b >= sign * v - 1e-6 * v.abs().max(1.0),
                        "{now:?} {v}"
                    );
                }
            }
            refused += found.refused;
            empty += usize::from(truth.is_none());
        }
    }
    assert!(refused > 300, "{refused}");
    println!("{refused} refused, {empty} without a point");
}

/// Columns that a rewriting adds, the shares of a sum and the two sides of a pair, are none of
/// the caller's business, and what the caller refuses is no more of a point with them.
#[test]
fn a_model_with_shares_and_a_pair_is_judged_by_its_own_variables() {
    let mut r = Random(288);
    let (mut refused, mut proven) = (0, 0);
    for seed in 0..10 {
        let mut m = Model::new();
        let x: Vec<Var> = (0..3)
            .map(|_| m.add_var(VarType::Integer, 0.0, 3.0).unwrap())
            .collect();
        let t = || x[0] + x[1] + x[2];
        let q = [0.5, 1.0, 1.5][r.below(3) as usize];
        let term = |c: f64, d: f64, x: Var| c * x * t().pow(-q) + d * x;
        let goal: Expr = (x.iter())
            .map(|&x| term(r.within(-4, 4), r.within(-1, 3) / 4.0, x))
            .sum();
        m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
        m.add_constraint(0.2, x[2] / t(), INF).unwrap();
        m.add_complementarity(0.0, x[0], INF, x[1]).unwrap();
        let m = whole(&m);
        let keeps = move |x: &[f64]| !rule(seed, x);
        let truth = best(&m, &points(&m, 3), keeps);
        // Next to `t = 0` a local solve runs to its limit.
        let few = vec![("max_iter".to_string(), "50".to_string())];
        let opts = SolveOptions {
            local_options: few,
            ..opts()
        };
        let (found, seen) = judged(&m, &opts, false, move |x| match keeps(x) {
            true => Verdict::Keep,
            false => Verdict::Refuse,
        });
        assert!(seen.iter().all(|(_, x, _)| x.len() == 3));
        agrees(&format!("model {seed}"), &found, truth);
        refused += found.refused;
        proven += 1;
    }
    assert!(refused >= 5 && proven == 10, "{refused} {proven}");
}

#[test]
fn a_caller_who_keeps_every_point_changes_nothing() {
    let mut compared = 0;
    for kind in [Kind::Linear, Kind::Quadratic, Kind::Convex] {
        for seed in 1..=20 {
            let last = [Last::Line, Last::None][seed as usize % 2];
            let m = random(&mut Random(seed * 104_729 + kind as u64), kind, last);
            let plain = solve(&m, &opts()).unwrap();
            let (found, _) = judged(&m, &opts(), false, |_| Verdict::Keep);
            let own = &found.solution;
            assert_eq!(own.status, plain.status, "{kind:?} {seed}");
            assert_eq!(own.objective, plain.objective, "{kind:?} {seed}");
            assert_eq!(own.bound, plain.bound, "{kind:?} {seed}");
            assert_eq!(own.nodes, plain.nodes, "{kind:?} {seed}");
            compared += usize::from(plain.x.is_some());
        }
    }
    assert!(compared > 40, "{compared}");
}

#[test]
fn with_continuous_variables_the_bound_stays_true() {
    let (mut open, mut proven) = (0, 0);
    for kind in [Kind::Linear, Kind::Convex, Kind::Quadratic] {
        for seed in 1..=25 {
            let m = random(
                &mut Random(seed * 15_485_863 + kind as u64),
                kind,
                Last::Line,
            );
            let n = m.n_vars - 1;
            // At a choice of the integers the objective is linear in the last variable.
            let ends: Vec<Vec<f64>> = (points(&m, n).iter())
                .flat_map(|x| {
                    let most = (3.0 - x[0] - x[1]).clamp(0.0, 2.5);
                    [0.0, most].map(|y| [&x[..], &[y]].concat())
                })
                .collect();
            let truth = best(&m, &ends, |x| rule(seed, &x[..n]));
            let keeps = move |x: &[f64]| match rule(seed, &x[..n]) {
                true => Verdict::Keep,
                false => Verdict::Refuse,
            };
            let own = SolveOptions {
                max_nodes: 2000,
                ..opts()
            };
            let (found, _) = judged(&m, &own, false, keeps);
            let s = &found.solution;
            let what = format!("{kind:?} {seed} {truth:?} {found:?}");
            let sign = sign(&m);
            if let (Some(b), Some(v)) = (s.bound, truth) {
                assert!(sign * b <= sign * v + 1e-5 * v.abs().max(1.0), "{what}");
            }
            if let Some(x) = &s.x {
                assert!(rule(
                    seed,
                    &x[..n].iter().map(|v| v.round()).collect::<Vec<_>>()
                ));
                let (own, v) = (s.objective.unwrap(), truth.expect("there is a point"));
                assert!(sign * own >= sign * v - 1e-5 * v.abs().max(1.0), "{what}");
                if s.status == SolveStatus::Optimal {
                    assert!((own - v).abs() <= 1e-5 * v.abs().max(1.0), "{what}");
                }
            }
            assert!(
                s.status != SolveStatus::Infeasible || truth.is_none(),
                "{what}"
            );
            if kind == Kind::Linear && truth.is_some() {
                // Each choice of the integers is asked about at its best point.
                let own = s.objective.expect(&what);
                assert!(
                    (own - truth.unwrap()).abs() <= 1e-5 * own.abs().max(1.0),
                    "{what}"
                );
            }
            proven += usize::from(s.status == SolveStatus::Optimal);
            open += usize::from(found.left_out);
        }
    }
    println!("{proven} proven, {open} left out");
    assert!(proven > 10 && open > 0, "{proven} {open}");
}

/// No split of the last variable changes what the caller has against the integers. The search
/// ends without a limit and has tried the other integers.
#[test]
fn refused_integers_do_not_keep_the_search_from_its_end() {
    let (mut open, mut nodes, mut found_best, mut all) = (0, 0, 0, 0);
    for kind in [Kind::Convex, Kind::Quadratic] {
        for seed in 1..=30 {
            let m = random(
                &mut Random(seed * 32_452_843 + kind as u64),
                kind,
                Last::Curve,
            );
            let n = m.n_vars - 1;
            let ends: Vec<Vec<f64>> = (points(&m, n).iter())
                .flat_map(|x| {
                    let most = (3.0 - x[0] - x[1]).clamp(0.0, 2.5);
                    let flat = (1.0 - 0.25 * x[0]).clamp(0.0, most);
                    [0.0, flat, most].map(|y| [&x[..], &[y]].concat())
                })
                .collect();
            let keeps = move |x: &[f64]| {
                let x: Vec<f64> = x[..n].iter().map(|v| v.round()).collect();
                rule(seed, &x)
            };
            let truth = best(&m, &ends, keeps);
            let (found, _) = judged(&m, &opts(), false, move |x| match keeps(x) {
                true => Verdict::Keep,
                false => Verdict::Refuse,
            });
            let s = &found.solution;
            let what = format!("{kind:?} {seed} {truth:?} {found:?}");
            assert!(s.nodes < 3000, "{what}");
            let sign = sign(&m);
            let Some(v) = truth else {
                assert!(s.x.is_none(), "{what}");
                continue;
            };
            let room = 1e-5 * v.abs().max(1.0);
            assert!(sign * s.bound.expect(&what) <= sign * v + room, "{what}");
            assert!(
                s.objective.is_none_or(|o| sign * o >= sign * v - room),
                "{what}"
            );
            assert_eq!(found.left_out, s.status == SolveStatus::Unresolved);
            assert!(found.left_out || s.status == SolveStatus::Optimal, "{what}");
            all += 1;
            found_best += usize::from(s.objective.is_some_and(|o| (o - v).abs() <= room));
            open += usize::from(found.left_out);
            nodes += s.nodes;
        }
    }
    println!("{open} left out, {found_best} of {all} with the best point, {nodes} nodes");
    assert!(
        open > 20 && found_best * 10 > all * 9,
        "{open} {found_best} {all}"
    );
}

/// The caller looks at the continuous variable, so what is refused at the best point of a choice
/// of the integers says nothing of the others with it.
#[test]
fn points_that_nobody_was_asked_about_stay_in_the_bound() {
    let (mut refused, mut past) = (0, 0);
    for kind in [Kind::Linear, Kind::Convex, Kind::Quadratic] {
        for seed in 1..=40 {
            let m = random(
                &mut Random(seed * 49_979_687 + kind as u64),
                kind,
                Last::Line,
            );
            let n = m.n_vars - 1;
            let ends = |last: f64| -> Vec<Vec<f64>> {
                (points(&m, n).iter())
                    .flat_map(|x| {
                        let most = (3.0 - x[0] - x[1]).clamp(0.0, last);
                        [0.0, most].map(|y| [&x[..], &[y]].concat())
                    })
                    .collect()
            };
            let truth = best(&m, &ends(1.0), |_| true);
            let free = best(&m, &ends(2.5), |_| true);
            let own = SolveOptions {
                max_nodes: 500,
                ..opts()
            };
            let (found, seen) = judged(&m, &own, false, move |x| match x[n] <= 1.0 + 1e-9 {
                true => Verdict::Keep,
                false => Verdict::Refuse,
            });
            let s = &found.solution;
            let what = format!("{kind:?} {seed} {truth:?} {found:?}");
            let sign = sign(&m);
            let Some(v) = truth else {
                assert!(s.x.is_none(), "{what}");
                continue;
            };
            let room = 1e-5 * v.abs().max(1.0);
            assert_ne!(s.status, SolveStatus::Infeasible, "{what}");
            assert!(
                s.bound.is_none_or(|b| sign * b <= sign * v + room),
                "{what}"
            );
            assert!(
                s.objective.is_none_or(|o| sign * o >= sign * v - room),
                "{what}"
            );
            if s.status == SolveStatus::Optimal {
                assert!((s.objective.unwrap() - v).abs() <= room, "{what}");
            }
            refused += seen.iter().filter(|s| !s.2).count();
            past += usize::from((free.unwrap() - v).abs() > room);
        }
    }
    println!("{refused} refused, {past} models with another best point");
    assert!(refused > 40 && past > 20, "{refused} {past}");
}

/// Nothing is proven past a point that was refused in doubt.
#[test]
fn a_refusal_in_doubt_leaves_the_proof_open() {
    let (mut open, mut proven) = (0, 0);
    for kind in [Kind::Linear, Kind::Quadratic, Kind::Products, Kind::Convex] {
        for seed in 1..=30 {
            let mut r = Random(seed * 86_028_121 + kind as u64);
            let m = random(&mut r, kind, Last::None);
            let all = points(&m, m.n_vars);
            let truth = best(&m, &all, |x| rule(seed, x));
            let free = best(&m, &all, |_| true);
            let keeps = move |x: &[f64]| match rule(seed, x) {
                true => Verdict::Keep,
                false => Verdict::Doubt,
            };
            let (found, seen) = judged(&m, &opts(), false, keeps);
            let s = &found.solution;
            let what = format!("{kind:?} {seed} {truth:?} {free:?} {found:?}");
            let sign = sign(&m);
            let same = |a: f64, b: f64| (a - b).abs() <= 1e-6 * b.abs().max(1.0);
            // The best one of those that are kept is still found.
            assert_eq!(s.objective.is_some(), truth.is_some(), "{what}");
            assert!(
                s.objective.is_none_or(|v| same(v, truth.unwrap())),
                "{what}"
            );
            match free {
                None => assert_eq!(s.status, SolveStatus::Infeasible, "{what}"),
                Some(v) if s.status == SolveStatus::Optimal => {
                    assert!(same(s.objective.unwrap(), v), "{what}");
                    proven += 1;
                }
                Some(v) => {
                    assert_eq!(s.status, SolveStatus::Unresolved, "{what}");
                    assert!(found.left_out && same(s.bound.unwrap(), v), "{what}");
                    open += 1;
                }
            }
            for (now, _, _) in &seen {
                let past = |b: f64| sign * b > sign * free.unwrap() + 1e-6 * b.abs().max(1.0);
                assert!(!now.bound.is_some_and(past), "{now:?} {what}");
            }
        }
    }
    println!("{open} left open, {proven} proven");
    assert!(open > 20 && proven > 10, "{open} {proven}");
}

#[test]
fn rows_that_are_written_later_count_like_those_of_the_model() {
    let (mut written, mut later) = (0, 0);
    for kind in [Kind::Linear, Kind::Quadratic, Kind::Products, Kind::Convex] {
        for seed in 1..=40 {
            let mut r = Random(seed * 32_452_843 + kind as u64);
            let last = [Last::Line, Last::None, Last::None][seed as usize % 3];
            let m = random(&mut r, kind, last);
            let n = m.n_vars;
            let rows: Vec<Row> = (0..4)
                .map(|_| {
                    let terms = (0..n).map(|j| (j, r.within(-3, 3))).collect();
                    let side = r.within(-2, 4);
                    let (lower, upper) = match r.below(4) {
                        0 => (side - 1.0, side),
                        1 => (-side, INF),
                        _ => (-INF, side),
                    };
                    Row {
                        terms,
                        lower,
                        upper,
                    }
                })
                .collect();
            let mut full = m.clone();
            rows.iter()
                .for_each(|row| crate::verdict::write(&mut full, row));
            let plain = solve(&full, &opts()).unwrap();
            // With a rule on top in every other one.
            let ruled = seed % 2 == 0 && seed % 3 != 0;
            let truth = match ruled {
                true => best(&full, &points(&m, n), |x| rule(seed, x)),
                false => plain.objective,
            };
            let own = rows.clone();
            let says = move |x: &[f64]| {
                let at = |r: &Row| r.terms.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
                let broken = own
                    .iter()
                    .filter(|r| at(r) < r.lower - 1e-6 || at(r) > r.upper + 1e-6);
                let broken: Vec<Row> = broken.take(1).cloned().collect();
                match broken.is_empty() {
                    true if ruled && !rule(seed, x) => Verdict::Refuse,
                    true => Verdict::Keep,
                    false => Verdict::Rows(broken),
                }
            };
            let (found, seen) = judged(&m, &opts(), true, says);
            agrees(&format!("{kind:?} {seed} {ruled}"), &found, truth);
            written += seen.iter().filter(|s| !s.2).count();
            later += usize::from(seen.len() > 1);
        }
    }
    println!("{written} points were none, {later} models asked again");
    assert!(written > 100 && later > 50, "{written} {later}");
}

/// The start is the best point of the model, which every search finds again.
#[test]
fn a_refused_start_is_asked_about_once_and_never_told_of() {
    let mut told_of = 0;
    for kind in [Kind::Linear, Kind::Quadratic, Kind::Products, Kind::Convex] {
        for seed in 1..=15 {
            let m = random(&mut Random(seed * 7919 + kind as u64), kind, Last::None);
            let all = points(&m, m.n_vars);
            let mut check = PointCheck::new(&m).unwrap();
            let sign = sign(&m);
            let start = (all.iter())
                .filter_map(|x| Some((sign * check.check(x).ok()?.objective, x)))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, x)| x.clone());
            let Some(start) = start else { continue };
            let bad = start.clone();
            let truth = best(&m, &all, |x| *x != *start);
            let told: Arc<Mutex<Vec<NodeDone>>> = Arc::default();
            let asked: Arc<Mutex<usize>> = Arc::default();
            let (to, count) = (Arc::clone(&told), Arc::clone(&asked));
            let opts = SolveOptions {
                start: Some(start),
                ..opts()
            };
            let caller = Caller {
                judge: Box::new(move |_, x| match *x == *bad {
                    true => {
                        *count.lock().unwrap() += 1;
                        Verdict::Refuse
                    }
                    false => Verdict::Keep,
                }),
                writes_rows: false,
                on_node: Some(Box::new(move |n| to.lock().unwrap().push(n.clone()))),
            };
            let found = solve_judged(&m, &opts, caller, |m, o| solve(m, o).map(Some));
            let found = found.unwrap().unwrap();
            assert_eq!((found.refused, *asked.lock().unwrap()), (1, 1));
            agrees(&format!("{kind:?} {seed}"), &found, truth);
            for n in told.lock().unwrap().iter() {
                let true_of = |b: f64| truth.is_some_and(|v| sign * b >= sign * v - 1e-6);
                assert!(n.best.is_none_or(true_of), "{n:?} {truth:?}");
                told_of += 1;
            }
        }
    }
    assert!(told_of > 20, "{told_of}");
}
