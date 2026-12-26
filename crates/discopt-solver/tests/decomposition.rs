//! Benders and Dantzig-Wolfe decomposition and the Lagrangian bound against whole solves.

use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::{Binary, Continuous, Integer};
use discopt_solver::{Constr, Expr, Model, Outcome, SolveStatus, Var};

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

fn agree(part: &Outcome, whole: &Outcome) {
    assert_eq!(part.status, whole.status, "{part:?} {whole:?}");
    if let (Some(a), Some(b)) = (part.objective, whole.objective) {
        let tol = 3e-4 * b.abs().max(1.0);
        assert!((a - b).abs() <= tol, "{a} is not {b}");
        assert!((part.bound.unwrap() - b).abs() <= tol, "{part:?} {b}");
    }
}

/// Sites to open, and customers served from them.
fn sites(seed: u64, whole: bool, curved: bool) -> (Model, Vec<Var>) {
    let mut r = Random(seed);
    let mut m = Model::new();
    let open: Vec<Var> = (0..4)
        .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
        .collect();
    let mut cost: Expr = open.iter().map(|&y| r.int(5, 20) * y).sum();
    for _ in 0..3 {
        let kind = if whole { Integer } else { Continuous };
        let served: Vec<Var> = (0..4).map(|_| m.add_var(kind, 0.0, 6.0).unwrap()).collect();
        for (&x, &y) in served.iter().zip(&open) {
            cost += r.int(1, 9) * x;
            if curved {
                cost += 0.2 * x * x;
            }
            m.add_constraint(-INF, x - r.int(2, 6) * y, 0.0).unwrap();
        }
        let all: Expr = served.iter().map(|&x| 1.0 * x).sum();
        m.add_constraint(r.int(3, 9) + 0.5 * r.int(0, 1), all, INF)
            .unwrap();
    }
    m.set_objective(Minimize, cost).unwrap();
    (m, open)
}

#[test]
fn benders_finds_what_a_whole_solve_does() {
    let mut infeasible = 0;
    for seed in 1..=12 {
        let (m, open) = sites(seed, seed % 3 == 0, seed % 3 == 1);
        let whole = m.solve().unwrap();
        infeasible += usize::from(whole.status == SolveStatus::Infeasible);
        agree(&m.solve_benders(&open).unwrap(), &whole);
    }
    assert!(infeasible < 12);
}

/// No second stage is feasible unless two sites are open; one never is; and a first stage
/// that is not 0/1 with a convex second one.
#[test]
fn benders_cuts_off_choices_without_an_answer() {
    let mut m = Model::new();
    let y: Vec<Var> = (0..3)
        .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
        .collect();
    let x = m.add_var(Continuous, 0.0, 10.0).unwrap();
    m.add_constraint(4.5, 1.0 * x, INF).unwrap();
    m.add_constraint(-INF, x.pow(2.0) - 12.0 * (y[0] + y[1] + y[2]), 0.0)
        .unwrap();
    m.set_objective(Maximize, x - y[0] - 2.0 * y[1] - 9.0 * y[2])
        .unwrap();
    let found = m.solve_benders(&y).unwrap();
    agree(&found, &m.solve().unwrap());
    assert_eq!(found.value(y[2]).unwrap(), 0.0);
    m.add_constraint(7.0, 1.0 * x, INF).unwrap();
    assert_eq!(m.solve_benders(&y).unwrap().status, SolveStatus::Infeasible);

    let mut m = Model::new();
    let z = m.add_var(Continuous, 0.0, 5.0).unwrap();
    let n = m.add_var(Integer, 0.0, 5.0).unwrap();
    let mut cost: Expr = 1.0 * z + 0.7 * n;
    for k in 1..4 {
        let w = m.add_var(Continuous, 0.0, 20.0).unwrap();
        cost += w.pow(2.0) + 0.1 * w;
        m.add_constraint(3.0 * k as f64, w + k as f64 * z + 0.5 * n, INF)
            .unwrap();
    }
    m.set_objective(Minimize, cost).unwrap();
    agree(&m.solve_benders(&[z, n]).unwrap(), &m.solve().unwrap());
}

/// Jobs to machines that hold only so much.
fn jobs(seed: u64, curved: bool) -> (Model, Vec<Constr>) {
    let mut r = Random(seed);
    let mut m = Model::new();
    let mut taken = vec![Expr::from(0.0); 7];
    let mut gain = Expr::from(0.0);
    for _ in 0..3 {
        let mut load = Expr::from(0.0);
        for taken in taken.iter_mut() {
            let x = m.add_var(Binary, 0.0, 1.0).unwrap();
            gain += r.int(10, 30) * x;
            load += r.int(5, 15) * x;
            *taken += 1.0 * x;
        }
        if curved {
            // Working longer pays less and less, in steps.
            let t = m.add_var(Continuous, 0.0, 40.0).unwrap();
            gain += 3.0 * (0.3 * t).sin();
            load += 1.0 * t;
        }
        m.add_constraint(-INF, load, r.int(20, 32)).unwrap();
    }
    let rows = (taken.into_iter())
        .map(|t| m.add_constraint(-INF, t, 1.0).unwrap())
        .collect();
    m.set_objective(Maximize, gain).unwrap();
    (m, rows)
}

#[test]
fn branch_and_price_finds_what_a_whole_solve_does() {
    for seed in [1, 3, 4] {
        let (m, rows) = jobs(seed, seed % 2 == 0);
        let whole = m.solve().unwrap();
        assert_eq!(whole.status, SolveStatus::Optimal);
        agree(&m.solve_dantzig_wolfe(&rows).unwrap(), &whole);
        // The first bound of it is one, and its point is no better than the best.
        let first = m.solve_lagrangian(&rows).unwrap();
        let best = whole.objective.unwrap();
        assert!(first.bound.unwrap() >= best - 1e-6 * best, "{first:?}");
        assert!(first.objective.unwrap() <= best + 3e-4 * best);
    }
}

/// Two blocks that are not convex in continuous variables, tied by an equation: the first
/// bound leaves a gap that only splitting closes. And no answer where there is none.
#[test]
fn a_gap_between_continuous_blocks_is_closed() {
    let mut m = Model::new();
    let v: Vec<Var> = (0..4)
        .map(|_| m.add_var(Continuous, 0.0, 4.0).unwrap())
        .collect();
    let cost = (3.0 * v[0]).cos() + v[0] * v[1] - (v[2] - 1.3).pow(2.0) + 0.5 * v[2] * v[3];
    m.set_objective(Minimize, cost).unwrap();
    m.add_constraint(1.0, v[0] + v[1], INF).unwrap();
    let tie = m
        .add_constraint(3.0, v[0] + v[1] + v[2].pow(2.0) + v[3], 3.0)
        .unwrap();
    let whole = m.solve().unwrap();
    let first = m.solve_lagrangian(&[tie]).unwrap();
    assert!(first.bound.unwrap() < whole.objective.unwrap() - 1e-3);
    agree(&m.solve_dantzig_wolfe(&[tie]).unwrap(), &whole);
    let never = m.add_constraint(29.0, v[0] + v[1] + v[2].pow(2.0) + v[3], INF);
    let found = m.solve_dantzig_wolfe(&[tie, never.unwrap()]).unwrap();
    assert_eq!(found.status, SolveStatus::Infeasible);
}

/// The Lagrangian bound against the value it has by definition: the best mean of the
/// points of each block, all of them listed, that meets the coupling constraints.
#[test]
fn the_lagrangian_bound_is_the_best_there_is() {
    let (mut infeasible, mut gaps) = (0, 0);
    for seed in 1..=15 {
        let mut r = Random(seed);
        let (mut m, mut listed) = (Model::new(), Model::new());
        let mut sums = vec![Expr::from(0.0); 2];
        let mut means = sums.clone();
        let (mut cost, mut mean_cost) = (Expr::from(0.0), Expr::from(0.0));
        for _ in 0..3 {
            let x: Vec<Var> = (0..3)
                .map(|_| m.add_var(Integer, 0.0, 2.0).unwrap())
                .collect();
            let c: Vec<f64> = x.iter().map(|_| r.int(-9, 9)).collect();
            let a: Vec<f64> = x.iter().map(|_| r.int(2, 7)).collect();
            let rows: Vec<Vec<f64>> = (0..2)
                .map(|_| x.iter().map(|_| r.int(0, 4)).collect())
                .collect();
            let of = |c: &[f64]| -> Expr { x.iter().zip(c).map(|(&x, &c)| c * x).sum() };
            cost += of(&c);
            m.add_constraint(-INF, of(&a), 11.0).unwrap();
            let mut all = Expr::from(0.0);
            for k in 0..27 {
                let point = [k % 3, k / 3 % 3, k / 9].map(f64::from);
                let at = |c: &[f64]| -> f64 { point.iter().zip(c).map(|(x, c)| x * c).sum() };
                if at(&a) <= 11.0 {
                    let w = listed.add_var(Continuous, 0.0, 1.0).unwrap();
                    all += 1.0 * w;
                    mean_cost += at(&c) * w;
                    (means.iter_mut().zip(&rows)).for_each(|(m, c)| *m += at(c) * w);
                }
            }
            listed.add_constraint(1.0, all, 1.0).unwrap();
            (sums.iter_mut().zip(&rows)).for_each(|(s, c)| *s += of(c));
        }
        let sides = [(-INF, r.int(5, 12)), (r.int(6, 26), INF)];
        let mut coupling = Vec::new();
        for ((sum, mean), (lo, hi)) in sums.into_iter().zip(means).zip(sides) {
            coupling.push(m.add_constraint(lo, sum, hi).unwrap());
            listed.add_constraint(lo, mean, hi).unwrap();
        }
        m.set_objective(Minimize, cost).unwrap();
        listed.set_objective(Minimize, mean_cost).unwrap();
        let (found, whole) = (m.solve_lagrangian(&coupling).unwrap(), m.solve().unwrap());
        let best = listed.solve().unwrap();
        if best.status == SolveStatus::Infeasible {
            assert_eq!(found.status, SolveStatus::Infeasible);
            assert_eq!(whole.status, SolveStatus::Infeasible);
            infeasible += 1;
            continue;
        }
        let (bound, best) = (found.bound.unwrap(), best.objective.unwrap());
        assert!(
            (bound - best).abs() <= 3e-4 * best.abs().max(1.0),
            "{bound} {best}"
        );
        if let Some(whole) = whole.objective {
            assert!(bound <= whole + 1e-6 && found.objective.is_none_or(|v| v >= whole - 1e-6));
            gaps += usize::from(best < whole - 1e-3);
        }
        agree(&m.solve_dantzig_wolfe(&coupling).unwrap(), &whole);
    }
    assert!(infeasible > 0 && gaps > 3, "{infeasible} {gaps}");
}

/// Items to bins of one size, some bins dearer than others, written block by block. With
/// `curved` a bin also has a level that is not convex.
fn bins(seed: u64, kinds: &[(f64, usize)], items: usize, curved: bool) -> (Model, Vec<Constr>) {
    let mut r = Random(seed);
    let sizes: Vec<f64> = (0..items).map(|_| r.int(2, 7)).collect();
    let mut m = Model::new();
    let mut packed = vec![Expr::from(0.0); items];
    let mut cost = Expr::from(0.0);
    for &(price, count) in kinds {
        for _ in 0..count {
            let open = m.add_var(Binary, 0.0, 1.0).unwrap();
            cost += price * open;
            let mut load = -10.0 * open;
            for (packed, &size) in packed.iter_mut().zip(&sizes) {
                let x = m.add_var(Binary, 0.0, 1.0).unwrap();
                *packed += 1.0 * x;
                load += size * x;
            }
            if curved {
                let t = m.add_var(Continuous, 0.0, 3.0).unwrap();
                cost += (2.0 * t).sin();
                load += 1.0 * t;
            }
            m.add_constraint(-INF, load, 0.0).unwrap();
        }
    }
    let rows = (packed.into_iter())
        .map(|p| m.add_constraint(1.0, p, 1.0).unwrap())
        .collect();
    m.set_objective(Minimize, cost).unwrap();
    (m, rows)
}

#[test]
fn blocks_that_are_the_same_find_what_a_whole_solve_does() {
    let mut infeasible = 0;
    for seed in 1..=7 {
        let kinds = [(3.0, 2), (4.0, seed as usize % 3)];
        let (m, rows) = bins(seed, &kinds, if seed == 7 { 3 } else { 6 }, seed == 7);
        let whole = m.solve().unwrap();
        infeasible += usize::from(whole.status == SolveStatus::Infeasible);
        agree(&m.solve_dantzig_wolfe(&rows).unwrap(), &whole);
    }
    assert!(infeasible > 0 && infeasible < 5, "{infeasible}");
}

/// Rolls cut to lengths, more of each than one: whole numbers in the blocks, and coupling
/// rows that hold more than 1.
#[test]
fn patterns_that_repeat_find_what_a_whole_solve_does() {
    for seed in 1..=4 {
        let mut r = Random(seed);
        let lengths = [r.int(5, 7), r.int(3, 5), r.int(2, 3)];
        let mut m = Model::new();
        let mut cut = vec![Expr::from(0.0); 3];
        let mut cost = Expr::from(0.0);
        for _ in 0..4 {
            let used = m.add_var(Binary, 0.0, 1.0).unwrap();
            cost += 1.0 * used;
            let mut waste = -16.0 * used;
            for (cut, &length) in cut.iter_mut().zip(&lengths) {
                let x = m.add_var(Integer, 0.0, 5.0).unwrap();
                *cut += 1.0 * x;
                waste += length * x;
                cost += 0.01 * length * x;
            }
            m.add_constraint(-INF, waste, 0.0).unwrap();
        }
        let rows: Vec<Constr> = (cut.into_iter())
            .map(|c| m.add_constraint(r.int(1, 4), c, INF).unwrap())
            .collect();
        m.set_objective(Minimize, cost).unwrap();
        agree(&m.solve_dantzig_wolfe(&rows).unwrap(), &m.solve().unwrap());
    }
}

/// Items that share what a period can make: each is priced by dynamic programming.
#[test]
fn lot_sizing_finds_what_a_whole_solve_does() {
    let mut infeasible = 0;
    for seed in 1..=8 {
        let mut r = Random(seed);
        let mut m = Model::new();
        let mut taken = vec![Expr::from(0.0); 4];
        let mut cost = Expr::from(0.0);
        for item in 0..3 {
            // The first two items are the same.
            let mut r = Random(if item < 2 { 50 + seed } else { seed });
            let (setup, hold) = (r.int(10, 30), r.int(1, 3));
            let mut before: Option<Var> = None;
            for taken in taken.iter_mut() {
                let made = m.add_var(Continuous, 0.0, 40.0).unwrap();
                let left = m.add_var(Continuous, 0.0, 40.0).unwrap();
                let on = m.add_var(Binary, 0.0, 1.0).unwrap();
                m.add_constraint(-INF, made - 35.0 * on, 0.0).unwrap();
                let mut flow = made - left;
                if let Some(before) = before {
                    flow += 1.0 * before;
                }
                let demand = r.int(2, 9);
                m.add_constraint(demand, flow, demand).unwrap();
                cost += setup * on + hold * left;
                *taken += made + 2.0 * on;
                before = Some(left);
            }
        }
        let most = r.int(18, 34);
        let rows: Vec<Constr> = (taken.into_iter())
            .map(|t| m.add_constraint(-INF, t, most).unwrap())
            .collect();
        m.set_objective(Minimize, cost).unwrap();
        let whole = m.solve().unwrap();
        infeasible += usize::from(whole.status == SolveStatus::Infeasible);
        agree(&m.solve_dantzig_wolfe(&rows).unwrap(), &whole);
    }
    assert!(infeasible > 0 && infeasible < 6, "{infeasible}");
}
