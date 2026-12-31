//! A flag raised while the root of a large model is at work.
#![cfg(not(target_family = "wasm"))]

use discopt_core::clock::Instant;
use discopt_solver::{Expr, Model, ObjectiveSense, SolveStatus, VarType};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Set covering with random costs, linear, convex or concave by the sign of `squares`.
/// The root alone takes seconds.
fn covering(kind: VarType, squares: f64) -> Model {
    let mut state = 7u64;
    let mut dice = move |n: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % n
    };
    let mut m = Model::new();
    let x: Vec<_> = (0..4000)
        .map(|_| m.add_var(kind, 0.0, 1.0).unwrap())
        .collect();
    for _ in 0..1500 {
        let row: Expr = (0..60).map(|_| 1.0 * x[dice(4000) as usize]).sum();
        m.add_constraint(1.0, row, f64::INFINITY).unwrap();
    }
    let mut cost: Expr = x
        .iter()
        .map(|&v| (1.0 + dice(1000) as f64 / 100.0) * v)
        .sum();
    if squares != 0.0 {
        cost += x.iter().map(|&v| squares * v.pow(2.0)).sum::<Expr>();
    }
    m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
    m
}

#[test]
fn a_flag_stops_the_root() {
    let cases = [
        (VarType::Continuous, 0.0, 100),
        (VarType::Binary, 0.0, 100),
        (VarType::Continuous, 1.0, 100),
        // Inside the one NLP that solves it, which used to go on to its end.
        (VarType::Continuous, 1.0, 400),
        (VarType::Continuous, -0.5, 100),
    ];
    for (kind, squares, after) in cases {
        let mut m = covering(kind, squares);
        let flag = Arc::new(AtomicBool::new(false));
        m.set_interrupt(Some(Arc::clone(&flag)));
        let raised = std::thread::spawn({
            let flag = Arc::clone(&flag);
            move || {
                std::thread::sleep(Duration::from_millis(after));
                flag.store(true, Ordering::Relaxed);
                Instant::now()
            }
        });
        let s = m.solve().unwrap();
        let late = Instant::now() - raised.join().unwrap();
        eprintln!(
            "{kind:?} {late:?} {s:?}",
            s = (s.status, s.nodes, s.bound, s.objective)
        );
        assert_eq!(s.status, SolveStatus::Interrupted);
        assert!(late < Duration::from_secs(5), "{late:?}");
    }
}

/// A random knapsack family of `n` columns and `rows` rows, enough to branch on; a convex
/// gain sends it to the spatial search.
fn branching(n: usize, rows: usize, squares: f64) -> Model {
    let mut state = 11u64;
    let mut dice = move |n: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % n
    };
    let mut m = Model::new();
    let x: Vec<_> = (0..n)
        .map(|_| m.add_var(VarType::Integer, 0.0, 3.0).unwrap())
        .collect();
    for _ in 0..rows {
        let row: Expr = x.iter().map(|&v| (5.0 + dice(50) as f64) * v).sum();
        m.add_constraint(f64::NEG_INFINITY, row, 11.0 * n as f64)
            .unwrap();
    }
    let mut gain: Expr = x.iter().map(|&v| (5.0 + dice(50) as f64) * v).sum();
    if squares != 0.0 {
        gain += x.iter().map(|&v| squares * v.pow(2.0)).sum::<Expr>();
    }
    m.set_objective(ObjectiveSense::Maximize, gain).unwrap();
    m
}

/// Products of `n` bounded variables. Its nodes are cheap, so the search ends within the
/// first second, before the parts of it that go by the clock.
fn products(n: usize) -> Model {
    let mut m = Model::new();
    let x: Vec<_> = (0..n)
        .map(|_| m.add_var(VarType::Continuous, -1.0, 1.0).unwrap())
        .collect();
    let pairs = (0..n).flat_map(|i| (0..i).map(move |j| (i, j)));
    let gain: Expr = pairs
        .map(|(i, j)| ((i * 7 + j * 5) % 11) as f64 * x[i] * x[j] - 5.0 * x[i] * x[j])
        .sum();
    // Without the squares some best point has every variable at an end.
    let squares: Expr = x.iter().map(|&v| 6.0 * v.pow(2.0)).sum();
    m.set_objective(ObjectiveSense::Maximize, gain - squares + x[0])
        .unwrap();
    m
}

#[test]
fn a_flag_that_stays_down_changes_nothing() {
    for (curved, nodes) in [(false, 150), (true, 60)] {
        let answer = |flag| {
            let mut m = match curved {
                true => products(8),
                false => branching(60, 20, 0.0),
            };
            m.set_option("threads", 1).unwrap();
            m.set_option("max_nodes", nodes).unwrap();
            m.set_interrupt(flag);
            let s = m.solve().unwrap();
            (s.status, s.nodes, s.objective, s.bound)
        };
        let plain = answer(None);
        eprintln!("{curved}: {plain:?}");
        assert!(plain.1 > 20, "too few nodes: {plain:?}");
        assert_eq!(plain, answer(Some(Arc::new(AtomicBool::new(false)))));
    }
}

/// The threads of the tree search watch the flag too.
#[test]
fn a_flag_stops_a_search_on_threads() {
    // Far from done when the flag goes up, however fast the machine.
    let mut m = branching(200, 40, 0.0);
    m.set_option("threads", 3).unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    m.set_interrupt(Some(Arc::clone(&flag)));
    let raised = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(1500));
        flag.store(true, Ordering::Relaxed);
        Instant::now()
    });
    let s = m.solve().unwrap();
    let late = Instant::now() - raised.join().unwrap();
    eprintln!("threads: {late:?} {:?}", (s.status, s.nodes));
    assert_eq!(s.status, SolveStatus::Interrupted);
    assert!(s.nodes > 1 && late < Duration::from_secs(5), "{late:?}");
}
