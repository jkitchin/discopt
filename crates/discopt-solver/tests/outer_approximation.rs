//! Outer approximation over several trees against whole solves, for every variant.

use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::{Binary, Continuous, Integer};
use discopt_solver::{
    Expr, Model, ModelError, OaAnswer, OaCuts, OaOptions, OaStart, OaStep, Outcome, RefusalKind,
    SolveStatus, Var,
};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const INF: f64 = f64::INFINITY;

/// A linear congruential generator, numbers in `0..1`.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = (self.0)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }

    fn int(&mut self, lo: i32, hi: i32) -> f64 {
        (lo as f64 + self.next() * (hi - lo + 1) as f64).floor()
    }
}

fn variants() -> Vec<OaOptions> {
    let base = OaOptions::default;
    let step = |step| OaOptions {
        step: Some(step),
        ..base()
    };
    vec![
        base(),
        OaOptions {
            cuts: OaCuts::MasterPoint,
            ..base()
        },
        OaOptions {
            cuts: OaCuts::Boundary,
            points: 3,
            ..base()
        },
        OaOptions {
            master_gap: 0.1,
            pump: true,
            level: 0.3,
            ..step(OaStep::L1)
        },
        step(OaStep::L2),
        step(OaStep::Infinity),
        step(OaStep::Lagrangian),
        step(OaStep::Proximal),
        OaOptions {
            exclude: true,
            start: OaStart::Rounded,
            ..step(OaStep::Newton)
        },
        OaOptions {
            start: OaStart::Largest,
            ..step(OaStep::Curvature)
        },
        OaOptions::shot(),
        OaOptions {
            exclude: true,
            reduction: 0.5,
            max_cuts: 2,
            cut_share: 0.5,
            relax: true,
            ..base()
        },
    ]
}

/// A convex model of 2 continuous, 2 binary and 2 integer variables: a ball or a sum of
/// exponentials, switched terms, linear rows, sometimes an equation, sometimes no solution.
fn random(seed: u64) -> Model {
    let mut r = Random(seed);
    let mut m = Model::new();
    let kinds = [
        (Continuous, 0.0, 4.0),
        (Binary, 0.0, 1.0),
        (Integer, -2.0, 4.0),
    ];
    let v: Vec<Var> = [0, 0, 1, 1, 2, 2]
        .iter()
        .map(|&k: &usize| m.add_var(kinds[k].0, kinds[k].1, kinds[k].2).unwrap())
        .collect();
    let (x, y, n) = (&v[..2], &v[2..4], &v[4..]);
    let mut cost: Expr = v.iter().map(|&v| r.int(-9, 9) * v).sum();
    for &x in x {
        cost += 0.5 * (x - r.int(0, 4)).pow(2.0);
    }
    if seed % 3 == 0 {
        cost += (0.5 * x[0] - 0.5 * n[0]).exp();
    }
    let round: Vec<Var> = vec![x[0], n[0], n[1]];
    let centre: Vec<f64> = round.iter().map(|_| r.int(0, 2)).collect();
    let square = r.int(3, 9);
    let ball: Expr = (round.iter().zip(&centre))
        .map(|(&v, &c)| (v - c).pow(2.0))
        .sum();
    m.add_constraint(-INF, ball + 2.0 * y[0], square).unwrap();
    m.add_constraint(-INF, (x[1] + 0.3 * n[1]).exp() - 9.0 * y[1], 4.5)
        .unwrap();
    m.add_constraint(0.4, (1.0 + x[1]).log() + 0.5 * y[0], INF)
        .unwrap();
    for _ in 0..2 {
        let row: Expr = v.iter().map(|&v| r.int(-3, 5) * v).sum();
        m.add_constraint(r.int(1, 8) + 0.25, row, INF).unwrap();
    }
    if seed % 4 == 0 {
        m.add_constraint(2.0, x[0] + n[0] + y[0], 2.0).unwrap();
    }
    if seed % 5 == 0 {
        // Just beyond the ball, which no bound shows.
        let edge = centre.iter().sum::<f64>() + (3.0 * square).sqrt() + 0.05;
        let sum: Expr = round.iter().map(|&v| 1.0 * v).sum();
        m.add_constraint(edge, sum, INF).unwrap();
    }
    if seed % 2 == 0 {
        m.set_objective(Minimize, cost).unwrap();
    } else {
        m.set_objective(Maximize, -cost).unwrap();
    }
    m
}

fn agree(part: &Outcome, whole: &Outcome, what: &str) {
    assert_eq!(part.status, whole.status, "{what}: {part:?} {whole:?}");
    if let (Some(a), Some(b)) = (part.objective, whole.objective) {
        let tol = 2.5e-4 * b.abs().max(1.0);
        assert!((a - b).abs() <= tol, "{what}: {a} is not {b}");
        assert!((part.bound.unwrap() - b).abs() <= tol, "{what}: {part:?}");
    }
}

/// Every fourth of 20 models: a test each, as tests run side by side.
fn compare(first: u64) {
    let (mut infeasible, mut searched) = (0, 0);
    for seed in (first..=20).step_by(4) {
        let m = random(seed);
        let whole = m.solve().unwrap();
        infeasible += usize::from(whole.status == SolveStatus::Infeasible);
        // The last ones take a master with more rows, or several of them, a round.
        let few = if seed > 12 {
            variants().len() - 4
        } else {
            usize::MAX
        };
        for how in variants().into_iter().take(few) {
            let found = m.solve_outer_approximation(&how).unwrap();
            agree(&found, &whole, &format!("{seed} {how:?}"));
            searched += usize::from(found.status == SolveStatus::Optimal && found.nodes > 0);
        }
    }
    assert!(
        infeasible >= 1 && searched >= 2 * variants().len(),
        "{infeasible} {searched}"
    );
}

#[test]
fn every_variant_finds_what_a_whole_solve_does_1() {
    compare(1);
}

#[test]
fn every_variant_finds_what_a_whole_solve_does_2() {
    compare(2);
}

#[test]
fn every_variant_finds_what_a_whole_solve_does_3() {
    compare(3);
}

#[test]
fn every_variant_finds_what_a_whole_solve_does_4() {
    compare(4);
}

#[test]
fn a_solve_that_is_cut_short_has_a_valid_bound() {
    let mut open = 0;
    for seed in 1..=8 {
        let m = random(seed);
        let whole = m.solve().unwrap();
        let how = OaOptions {
            max_rounds: 1,
            cuts: OaCuts::MasterPoint,
            ..OaOptions::default()
        };
        let found = m.solve_outer_approximation(&how).unwrap();
        let Some(best) = whole.objective else {
            continue;
        };
        open += usize::from(found.status == SolveStatus::NodeLimit);
        let sign = if seed % 2 == 0 { 1.0 } else { -1.0 };
        let slack = 1e-6 * best.abs().max(1.0) + 1e-4 * best.abs();
        assert!(sign * found.bound.unwrap() <= sign * best + slack);
        if let Some(v) = found.objective {
            assert!(sign * v >= sign * best - slack);
        }
    }
    assert!(open > 0);
    let mut m = random(1);
    m.set_interrupt(Some(Arc::new(AtomicBool::new(true))));
    let found = m.solve_outer_approximation(&OaOptions::default()).unwrap();
    assert_eq!(found.status, SolveStatus::Interrupted, "{found:?}");
    m.set_interrupt(None);
    m.set_option("time_limit", 0.0).unwrap();
    let found = m.solve_outer_approximation(&OaOptions::default()).unwrap();
    assert_eq!(found.status, SolveStatus::TimeLimit, "{found:?}");
}

#[test]
fn what_is_not_convex_is_refused_by_name() {
    let how = OaOptions::default();
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 3.0).unwrap();
    let n = m.add_var(Integer, 0.0, 3.0).unwrap();
    m.set_objective(Maximize, x + n).unwrap();
    let row = m.add_constraint(-INF, x + 2.0 * n, 5.5).unwrap();
    // A linear model is one MILP.
    let s = m.solve_outer_approximation(&how).unwrap();
    assert!((s.objective.unwrap() - 4.0).abs() < 1e-6, "{s:?}");
    m.delete_constraint(row).unwrap();
    m.add_constraint(1.0, (3.0 * x).sin() + n, 2.0).unwrap();
    match m.solve_outer_approximation(&how) {
        Err(ModelError::Refused(why)) => assert_eq!(why.kind, RefusalKind::NotConvex),
        other => panic!("{other:?}"),
    }
    // No point at all, by the bounds alone, and one that breaks no bound but has none.
    for least in [9.0, 2.0] {
        let mut m = Model::new();
        let x = m.add_var(Continuous, 0.0, 3.0).unwrap();
        m.set_objective(Minimize, 1.0 * x).unwrap();
        m.add_constraint(-INF, x.exp(), 6.0).unwrap();
        m.add_constraint(least, 1.0 * x, INF).unwrap();
        let s = m.solve_outer_approximation(&how).unwrap();
        assert_eq!(s.status, SolveStatus::Infeasible, "{least} {s:?}");
    }
    let bad = OaOptions { level: 1.0, ..how };
    assert!(matches!(
        m.solve_outer_approximation(&bad),
        Err(ModelError::BadOption { .. })
    ));
}

/// 1 for a minimum, and room for the tolerances around its optimum.
fn sense(seed: u64, best: f64) -> (f64, f64) {
    let sign = if seed % 2 == 0 { 1.0 } else { -1.0 };
    (sign, 1.1e-4 * best.abs().max(1.0))
}

#[test]
fn a_bound_with_a_condition_is_never_the_bound_of_the_model() {
    let (mut rounds, mut beyond, mut none) = (0, 0, 0);
    for seed in [1, 2, 3, 4, 6, 7] {
        let m = random(seed);
        let whole = m.solve().unwrap();
        for (reduction, exclude) in [(0.9, false), (0.0, true)] {
            let how = OaOptions {
                reduction,
                exclude,
                start: OaStart::Rounded,
                ..OaOptions::default()
            };
            let found = m.solve_outer_approximation_with(&how, &mut |round| {
                let Some(best) = whole.objective else {
                    return Ok(OaAnswer::default());
                };
                let (sign, room) = sense(seed, best);
                if let Some(b) = round.bound {
                    assert!(sign * b <= sign * best + room, "{seed} {how:?} {b} {best}");
                    rounds += 1;
                }
                beyond += usize::from(sign * round.master_bound > sign * best + room);
                none += usize::from(round.points.is_empty());
                Ok(OaAnswer::default())
            });
            agree(&found.unwrap(), &whole, &format!("{seed} {how:?}"));
        }
    }
    assert!(
        rounds > 20 && beyond > 5 && none > 0,
        "{rounds} {beyond} {none}"
    );
}

#[test]
fn a_solve_that_stalls_or_repeats_ends_with_a_valid_bound() {
    let mut open = 0;
    for seed in [1, 2, 3, 4, 6, 7] {
        let m = random(seed);
        let whole = m.solve().unwrap();
        let slow = OaOptions {
            cuts: OaCuts::MasterPoint,
            max_cuts: 1,
            ..OaOptions::default()
        };
        for how in [
            OaOptions {
                stall_rounds: 1,
                ..slow.clone()
            },
            OaOptions {
                stop_on_repeat: true,
                ..slow
            },
        ] {
            let found = m.solve_outer_approximation(&how).unwrap();
            if found.status != SolveStatus::NodeLimit {
                agree(&found, &whole, &format!("{seed} {how:?}"));
                continue;
            }
            open += 1;
            let best = whole.objective.unwrap();
            let (sign, room) = sense(seed, best);
            assert!(sign * found.bound.unwrap() <= sign * best + room);
        }
    }
    assert!(open > 1, "{open}");
}

/// `min (x - 1.3)^2 + (n - 2.6)^2 + n` over `x + n >= 3`, integer `n`: 2.45 at `(1.3, 2)`.
fn small() -> (Model, Var, Var) {
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 4.0).unwrap();
    let n = m.add_var(Integer, 0.0, 9.0).unwrap();
    m.add_constraint(3.0, x + n, INF).unwrap();
    let cost = (x - 1.3).pow(2.0) + (n - 2.6).pow(2.0) + n;
    m.set_objective(Minimize, cost).unwrap();
    (m, x, n)
}

#[test]
fn a_hook_adds_points_rows_and_bounds() {
    let (m, x, n) = small();
    let how = OaOptions {
        cuts: OaCuts::MasterPoint,
        ..OaOptions::default()
    };
    let best = 0.6f64.powi(2) + 2.0;
    let mut calls = 0;
    let s = m
        .solve_outer_approximation_with(&how, &mut |round| {
            calls += 1;
            assert_eq!(round.round, calls);
            Ok(OaAnswer {
                points: vec![vec![(n, 2.0), (x, 1.3)]],
                rows: vec![(1.0, 1.0 * n, 3.0)],
                bound: Some(best),
                ..OaAnswer::default()
            })
        })
        .unwrap();
    assert_eq!((s.status, calls), (SolveStatus::Optimal, 1), "{s:?}");
    assert!((s.objective.unwrap() - best).abs() < 1e-6, "{s:?}");
    // The caller's rows alone, until nothing else is left.
    let s = m
        .solve_outer_approximation_with(&how, &mut |_| {
            Ok(OaAnswer {
                rows: vec![(-INF, x + n, 3.4)],
                ..OaAnswer::default()
            })
        })
        .unwrap();
    assert!((s.objective.unwrap() - best).abs() < 1e-4, "{s:?}");
    // What a point contradicts is refused, not reported.
    let wrong = m.solve_outer_approximation_with(&how, &mut |_| {
        Ok(OaAnswer {
            bound: Some(best + 1.0),
            points: vec![vec![(n, 2.0), (x, 1.3)]],
            ..OaAnswer::default()
        })
    });
    match wrong {
        Err(ModelError::Refused(why)) => assert_eq!(why.kind, RefusalKind::Option),
        other => panic!("{other:?}"),
    }
    let mut stopped = 0;
    for seed in [2, 4, 6, 8] {
        let m = random(seed);
        let s = m.solve_outer_approximation_with(&how, &mut |_| {
            Ok(OaAnswer {
                stop: true,
                ..OaAnswer::default()
            })
        });
        let (s, whole) = (s.unwrap(), m.solve().unwrap());
        if s.status == SolveStatus::Interrupted {
            stopped += 1;
            let best = whole.objective.unwrap();
            assert!(s.bound.unwrap() <= best + sense(seed, best).1, "{s:?}");
        }
    }
    assert!(stopped > 0);
    let curved = m.solve_outer_approximation_with(&how, &mut |_| {
        Ok(OaAnswer {
            rows: vec![(-INF, x.pow(2.0), 9.0)],
            ..OaAnswer::default()
        })
    });
    assert!(matches!(curved, Err(ModelError::BadOption { .. })));
    let failed = m.solve_outer_approximation_with(&how, &mut |_| Err(ModelError::NoPoint));
    assert!(matches!(failed, Err(ModelError::NoPoint)));
}

#[test]
fn a_hook_reads_the_model_as_given_when_another_form_is_solved() {
    // Convex only once the equation loses a side.
    let mut m = Model::new();
    let t = m.add_var(Continuous, -INF, INF).unwrap();
    let x = m.add_var(Continuous, 0.0, 4.0).unwrap();
    let n = m.add_var(Integer, 0.0, 9.0).unwrap();
    m.add_constraint(3.0, x + n, INF).unwrap();
    let cost = (x - 1.3).pow(2.0) + (n - 2.6).pow(2.0) + n;
    m.add_constraint(0.0, cost - t, 0.0).unwrap();
    m.set_objective(Minimize, 1.0 * t).unwrap();
    let how = OaOptions {
        cuts: OaCuts::MasterPoint,
        ..OaOptions::default()
    };
    let mut asked = 0;
    let s = m
        .solve_outer_approximation_with(&how, &mut |round| {
            for p in &round.points {
                asked += 1;
                assert!(p.evaluate(&(x + n))? >= 3.0 - 1e-6);
            }
            assert!(round.bound.is_none_or(|b| b <= 2.36 + 1e-3));
            Ok(OaAnswer {
                points: vec![vec![(n, 2.0)]],
                ..OaAnswer::default()
            })
        })
        .unwrap();
    assert!(asked > 0);
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!((s.objective.unwrap() - 2.36).abs() < 1e-3, "{s:?}");
}

#[test]
fn choices_without_close_bounds_cannot_be_left_out() {
    let how = OaOptions {
        exclude: true,
        ..OaOptions::default()
    };
    let mut m = Model::new();
    let n = m.add_var(Integer, -1e7, 1e7).unwrap();
    m.set_objective(Minimize, (0.001 * n - 0.4).pow(2.0) + 0.0001 * n)
        .unwrap();
    match m.solve_outer_approximation(&how) {
        Err(ModelError::Refused(why)) => assert_eq!(why.kind, RefusalKind::BadBox),
        other => panic!("{other:?}"),
    }
    for how in [
        OaOptions {
            reduction: 1.0,
            ..OaOptions::default()
        },
        OaOptions {
            cut_share: 0.0,
            ..OaOptions::default()
        },
    ] {
        let found = m.solve_outer_approximation(&how);
        assert!(matches!(found, Err(ModelError::BadOption { .. })));
    }
}
