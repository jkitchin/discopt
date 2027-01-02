//! Made-up assignments against a list of all of them, and the parts of the bound against what they say.

use super::*;
use crate::nodes_tests::whole as plain;
use crate::{Expr, Model, ObjectiveSense as Sense, Var};
use discopt_core::expr::VarType::{Binary, Continuous};

const INF: f64 = f64::INFINITY;

fn options(threads: usize) -> SolveOptions {
    SolveOptions {
        time_limit: Some(std::time::Duration::from_secs(120)),
        rel_gap: 0.0,
        abs_gap: 1e-6,
        threads,
        ..Default::default()
    }
}

/// Where a model has its cost.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    Plain,
    /// A column for what each choice costs by the others, with an equation for it.
    Written,
    /// One column that is at least the cost.
    Above,
}

#[derive(Clone, Copy, Debug)]
struct Form {
    things: usize,
    places: usize,
    /// Costs are multiples of this, or any numbers where it is 0.
    step: f64,
    large: bool,
    /// One choice in so many is not there; 0 for none.
    gone: usize,
    way: Way,
}

fn sum(of: impl Iterator<Item = Expr>) -> Expr {
    of.fold(Expr::from(0.0), |s, t| s + t)
}

/// The model with its choices, and the value of the best assignment of all.
fn made(form: Form, dice: &mut Dice) -> (Model, Vec<Option<Var>>, f64) {
    let (r, n, all) = (form.things, form.places, form.things * form.places);
    let mut m = Model::new();
    let there: Vec<bool> = (0..all)
        .map(|a| form.gone == 0 || a / n == a % n || dice.below(form.gone) > 0)
        .collect();
    let x: Vec<Option<Var>> = (there.iter())
        .map(|&t| t.then(|| m.add_var(Binary, 0.0, 1.0).unwrap()))
        .collect();
    let mut number = || match form.step == 0.0 {
        true => dice.below(1 << 30) as f64 / f64::from(1 << 26) - 5.0,
        false => (dice.below(14) as f64 - 4.0) * form.step,
    };
    let line: Vec<f64> = (0..all).map(|_| number()).collect();
    let mut pair = vec![0.0; all * all];
    for a in 0..all {
        for b in (0..a).filter(|b| b / n != a / n && b % n != a % n) {
            pair[a * all + b] = number().max(0.0);
        }
    }
    let mut goal = Expr::from(1.5);
    for a in 0..all {
        let Some(at) = x[a] else { continue };
        let mut others = sum((0..a).filter_map(|b| Some(pair[a * all + b] * x[b]?)));
        if form.way == Way::Written {
            let w = m.add_var(Continuous, -INF, INF).unwrap();
            m.add_constraint(0.0, 2.0 * w - 2.0 * others, 0.0).unwrap();
            others = 1.0 * w;
        }
        goal = goal + at * others + line[a] * at;
    }
    if form.way == Way::Above {
        let t = m.add_var(Continuous, -INF, INF).unwrap();
        let (low, high) = if form.large { (-INF, 0.0) } else { (0.0, INF) };
        m.add_constraint(low, t - goal, high).unwrap();
        goal = 1.0 * t;
    }
    for i in 0..r {
        let row = sum((0..n).filter_map(|k| Some(1.0 * x[i * n + k]?)));
        m.add_constraint(1.0, row, 1.0).unwrap();
    }
    for k in 0..n {
        let row = sum((0..r).filter_map(|i| Some(1.0 * x[i * n + k]?)));
        let low = if r == n { 1.0 } else { -INF };
        m.add_constraint(low, row, 1.0).unwrap();
    }
    let sense = if form.large {
        Sense::Maximize
    } else {
        Sense::Minimize
    };
    m.set_objective(sense, goal).unwrap();
    // All assignments, one by one.
    let sign = if form.large { -1.0 } else { 1.0 };
    let mut best = INF;
    let mut open: Vec<Vec<usize>> = vec![Vec::new()];
    while let Some(given) = open.pop() {
        if given.len() == r {
            let cost: f64 = (given.iter().enumerate())
                .map(|(k, &a)| line[a] + given[..k].iter().map(|b| pair[a * all + b]).sum::<f64>())
                .sum();
            best = best.min(sign * (cost + 1.5));
            continue;
        }
        let row = given.len() * n..given.len() * n + n;
        for a in row.filter(|&a| there[a] && given.iter().all(|b| b % n != a % n)) {
            open.push([&given[..], &[a]].concat());
        }
    }
    (m, x, sign * best)
}

#[test]
fn the_best_of_a_list_of_all_assignments_is_found_and_proved() {
    let mut dice = Dice(71);
    let (mut solved, mut ways) = (0, BTreeSet::new());
    for case in 0..60 {
        let things = 4 + dice.below(3);
        let form = Form {
            things,
            places: things + dice.below(3) % 2,
            step: [1.0, 0.1, 0.0, 250_000.0][dice.below(4)],
            large: dice.below(2) == 0,
            gone: [0, 5][dice.below(2)],
            way: [Way::Plain, Way::Written, Way::Above][dice.below(3)],
        };
        let (m, _, best) = made(form, &mut dice);
        let found = solve(&plain(&m), &options(1)).unwrap_or_else(|| panic!("{case} {form:?}"));
        let size = 1e-9 * (1.0 + best.abs());
        let (v, b) = (found.objective.unwrap(), found.bound.unwrap());
        assert_eq!(
            found.status,
            SolveStatus::Optimal,
            "{case} {form:?} {v} {b}"
        );
        assert!((v - best).abs() <= size, "{case} {form:?}: {v} for {best}");
        let over = if form.large { best - b } else { b - best };
        assert!(over <= size, "{case} {form:?}: bound {b} for {best}");
        solved += 1;
        ways.insert((format!("{:?}", form.way), form.large, form.places > things));
    }
    assert_eq!((solved, ways.len()), (60, 12));
}

/// Things that exchange something, at the places of a grid.
fn on_a_grid(rows: usize, columns: usize, dice: &mut Dice) -> Model {
    let n = rows * columns;
    let mut m = Model::new();
    let x: Vec<Var> = (0..n * n)
        .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
        .collect();
    let mut goal = Expr::from(0.0);
    for i in 0..n {
        for j in 0..i {
            let flow = (dice.below(9) as f64 - 3.0).max(0.0);
            for (k, l) in (0..n * n).map(|t| (t / n, t % n)).filter(|(k, l)| k != l) {
                let way = (k / columns).abs_diff(l / columns) + (k % columns).abs_diff(l % columns);
                goal = goal + flow * way as f64 * x[i * n + k] * x[j * n + l];
            }
        }
    }
    for i in 0..n {
        m.add_constraint(1.0, sum((0..n).map(|k| 1.0 * x[i * n + k])), 1.0)
            .unwrap();
        m.add_constraint(1.0, sum((0..n).map(|k| 1.0 * x[k * n + i])), 1.0)
            .unwrap();
    }
    m.set_objective(Sense::Minimize, goal).unwrap();
    m
}

#[test]
fn the_search_is_the_same_for_any_number_of_threads() {
    let m = plain(&on_a_grid(2, 5, &mut Dice(5)));
    let all = [1, 2, 3].map(|threads| {
        let found = solve(&m, &options(threads)).unwrap();
        assert_eq!(found.status, SolveStatus::Optimal);
        (found.objective, found.bound, found.nodes, found.x)
    });
    assert!(all[0].2 > 1, "a tree, not the root alone");
    assert!(all[0] == all[1] && all[0] == all[2]);
}

/// A bound of a search that was stopped holds for all that was left.
#[test]
fn a_bound_from_part_of_the_search_holds() {
    let (mut left, mut dice) = (0, Dice(9));
    for _ in 0..3 {
        let m = plain(&on_a_grid(2, 5, &mut dice));
        let all = solve(&m, &options(1)).unwrap();
        let best = all.objective.unwrap();
        let mut bound = f64::NEG_INFINITY;
        for nodes in (1..all.nodes).step_by(all.nodes / 3 + 1) {
            let mut short = options(1);
            short.max_nodes = nodes;
            let found = solve(&m, &short).unwrap();
            assert!(found.status != SolveStatus::Optimal && found.nodes <= nodes);
            assert!(found.bound.unwrap() <= best && found.objective.unwrap() >= best);
            bound = bound.max(found.bound.unwrap());
            left += 1;
        }
        assert!(bound > 0.0 || all.nodes == 1);
    }
    assert!(left > 3, "{left}");
}

#[test]
fn a_small_problem_leaves_costs_that_add_up() {
    let (mut dice, mut small) = (Dice(3), Small::default());
    let (mut solved, mut none) = (0, 0);
    for _ in 0..400 {
        let n = 1 + dice.below(6);
        let cost: Vec<W> = (0..n * n)
            .map(|_| match dice.below(4) {
                0 => NEVER,
                _ => dice.below(40) as W - 12,
            })
            .collect();
        let mut rest = cost.clone();
        let value = small.solve(&mut rest, n);
        let mut open = vec![Vec::new()];
        let (mut best, mut all) = (None::<i64>, 0);
        while let Some(given) = open.pop() {
            if given.len() < n {
                let free =
                    (0..n).filter(|k| !given.contains(k) && cost[given.len() * n + k] < HALF);
                open.extend(free.map(|k| [&given[..], &[k]].concat()));
                continue;
            }
            let of = |c: &[W]| -> i64 {
                let each = given.iter().enumerate();
                each.map(|(i, k)| i64::from(c[i * n + k])).sum()
            };
            assert_eq!(of(&cost), value.unwrap() + of(&rest));
            best = Some(best.map_or(of(&cost), |b| b.min(of(&cost))));
            all += 1;
        }
        assert_eq!(value, best);
        if all == 0 {
            none += 1;
            continue;
        }
        solved += 1;
        assert!(rest.iter().all(|&w| w >= 0));
    }
    assert!(solved > 200 && none > 40, "{solved} {none}");
}

#[test]
fn the_functions_are_close() {
    let mut most = 0f64;
    for k in -8000..8000 {
        let x = k as f32 * 0.01;
        let (e, l) = (f64::from(exp(x)), f64::from(ln(exp(x))));
        most = most.max((e / f64::from(x).exp() - 1.0).abs());
        most = most.max((l - f64::from(exp(x)).ln()).abs() / f64::from(x).abs().max(1.0));
    }
    assert!(most < 1e-5, "{most}");
}

#[test]
fn other_models_are_left_alone() {
    let form = Form {
        things: 4,
        places: 4,
        step: 1.0,
        large: false,
        gone: 0,
        way: Way::Plain,
    };
    let read = |change: &dyn Fn(&mut Model, &[Var])| {
        let (mut m, x, _) = made(form, &mut Dice(8));
        let x: Vec<Var> = x.into_iter().flatten().collect();
        change(&mut m, &x);
        solve(&plain(&m), &options(1)).is_some()
    };
    assert!(read(&|_, _| ()));
    // A third row for a column, a row that is no choice, a column of no row, a product of three.
    assert!(!read(&|m, x| drop(m.add_constraint(0.0, x[0] + x[5], 1.0))));
    assert!(!read(&|m, x| drop(m.add_constraint(
        -INF,
        x[0] + 2.0 * x[5],
        2.0
    ))));
    assert!(!read(&|m, _| drop(m.add_var(Binary, 0.0, 1.0))));
    assert!(!read(&|m, x| {
        let goal = x[0] * x[5] * x[10] + x[1];
        m.set_objective(Sense::Minimize, goal).unwrap();
    }));
}
