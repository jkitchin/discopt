//! The option `deterministic`: the path of a solve does not depend on how fast the clock runs.

use discopt_solver::{ModelFile, SolveStatus};

/// What a solve of the corpus model `name` ends with: its status, nodes, and the bits of its
/// value and bound, on a machine `slower` times as slow as this one.
fn solve(
    name: &str,
    deterministic: bool,
    slower: f64,
    time_limit: Option<f64>,
) -> (SolveStatus, usize, u64, u64) {
    let file = format!(
        "{}/../../python/tests/data/minlplib_nl/{name}.nl",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut m = ModelFile::read(&file).unwrap().model;
    m.set_option("threads", 1).unwrap();
    m.set_option("deterministic", f64::from(u8::from(deterministic)))
        .unwrap();
    if let Some(t) = time_limit {
        m.set_option("time_limit", t).unwrap();
    }
    let _slow = discopt_core::clock::hasten(slower);
    let out = m.solve().unwrap();
    let bits = |v: Option<f64>| v.map_or(u64::MAX, f64::to_bits);
    (out.status, out.nodes, bits(out.objective), bits(out.bound))
}

/// The models of the tests below: three spatial ones, and a convex one with integer variables.
/// Without `deterministic` a clock 40 times as slow changes the path of each (#2610,
/// measured: clay0303hfsg 307 vs 335 nodes, nvs13 23 vs 15 with the hour's limit, tspn08's
/// objective in its last bits); `fac2`, which no clock changed, was left out. tspn10 is the
/// one whose path the MILP of the relaxation (#2894) changed under `deterministic` while it
/// was still in: its objective in the last bits at 40 times as slow.
const MODELS: [&str; 4] = ["nvs13", "tspn08", "clay0303hfsg", "tspn10"];

/// nvs13 has a search near its best point that takes a share of the time spent, and on a
/// loaded machine three solves explored 17, 23 and 17 nodes. With `deterministic` a machine 40
/// times as slow takes the same path.
#[test]
fn a_slow_clock_leaves_a_deterministic_search_as_it_was() {
    let mut compared = 0;
    for name in MODELS {
        let fast = solve(name, true, 1.0, None);
        assert_eq!(fast.0, SolveStatus::Optimal, "{name}");
        assert_eq!(solve(name, true, 40.0, None), fast, "{name}");
        assert_eq!(solve(name, true, 1.0, None), fast, "{name}");
        compared += 2;
    }
    assert_eq!(compared, 2 * MODELS.len());
}

/// With a time limit the shares of a stage are shares of it: under `deterministic` they
/// become the time to the caller's deadline, and the stage ends on its counts. An hour is
/// far more than any of these needs at 40 times as slow.
#[test]
fn a_slow_clock_leaves_a_deterministic_search_with_a_time_limit_as_it_was() {
    let mut compared = 0;
    for name in MODELS {
        let fast = solve(name, true, 1.0, Some(3600.0));
        assert_eq!(fast.0, SolveStatus::Optimal, "{name}");
        let slow = solve(name, true, 40.0, Some(3600.0));
        assert_eq!(slow.0, SolveStatus::Optimal, "{name}");
        assert_eq!(slow, fast, "{name}");
        compared += 1;
    }
    assert_eq!(compared, MODELS.len());
}

/// A choice made by how the time spent compares with the time left shows only when the slow
/// solve spends a good part of its limit, and how slow a clock does that depends on the
/// machine. So the clock is slowed until the solve takes about half the hour, by the wall
/// time of the fast solve on this machine. Strong branching in the short trees near the best
/// point was such a choice (#2610: tspn08's objective in its last bits, seen first at 40x on
/// the slower CI runner; here at 1000x, i.e. 70% of the hour, and not at 200x).
#[test]
fn a_clock_that_spends_half_the_limit_leaves_a_deterministic_search_as_it_was() {
    const LIMIT: f64 = 3600.0;
    let mut compared = 0;
    for name in MODELS {
        let begun = std::time::Instant::now();
        let fast = solve(name, true, 1.0, Some(LIMIT));
        let wall = begun.elapsed().as_secs_f64().max(1e-3);
        assert_eq!(fast.0, SolveStatus::Optimal, "{name}");
        let slower = 0.5 * LIMIT / wall;
        let slow = solve(name, true, slower, Some(LIMIT));
        assert_eq!(slow.0, SolveStatus::Optimal, "{name} at {slower:.0}x");
        assert_eq!(slow, fast, "{name} at {slower:.0}x");
        compared += 1;
    }
    assert_eq!(compared, MODELS.len());
}
