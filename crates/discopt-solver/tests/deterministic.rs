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

/// The time of a solve, in seconds of the wall clock, with what it ends with.
fn timed(
    name: &str,
    slower: f64,
    time_limit: Option<f64>,
) -> (f64, (SolveStatus, usize, u64, u64)) {
    let begun = std::time::Instant::now();
    let out = solve(name, true, slower, time_limit);
    (begun.elapsed().as_secs_f64().max(1e-3), out)
}

/// Each model is solved four times with `deterministic`, and the slow solves must end exactly
/// as the fast ones do (status, nodes, and the bits of value and bound).
///
/// Without a limit: 1x and 40x. nvs13 has a search near its best point that takes a share of
/// the time spent, and on a loaded machine three solves explored 17, 23 and 17 nodes. Without a
/// limit no stage ends on the clock, so the slow solve cannot meet one.
///
/// With a limit the shares of a stage are shares of it: under `deterministic` they become the
/// time to the caller's deadline, and the stage ends on its counts. A choice made by how the
/// time spent compares with the time left shows only when the slow solve spends a good part of
/// its limit, so the clock is slowed until it takes about half of it. Strong branching in the
/// short trees near the best point was such a choice (#2610: tspn08's objective in its last
/// bits, seen first at 40x against an hour on CI; on a dev machine at 1000x, i.e. 70% of the
/// hour, and not at 200x). The limit is an hour, or 80 times the solve without a limit where
/// that is longer: a fixed hour made the slow factor depend on the runner (CI took 198 s for
/// tspn10, which leaves under 10x), while this keeps it near 40x on any machine. Both solves of
/// a pair have the same limit, so the comparison is exact whatever it is.
#[test]
fn a_slow_clock_leaves_a_deterministic_search_as_it_was() {
    let mut compared = 0;
    for name in MODELS {
        let (wall, fast) = timed(name, 1.0, None);
        assert_eq!(fast.0, SolveStatus::Optimal, "{name}");
        assert_eq!(solve(name, true, 40.0, None), fast, "{name} at 40x");

        let limit = 3600f64.max(80.0 * wall);
        let (wall, fast) = timed(name, 1.0, Some(limit));
        assert_eq!(fast.0, SolveStatus::Optimal, "{name} with {limit:.0} s");
        let slower = 0.5 * limit / wall;
        // A clock this slow is the test; one hardly slower than this one would not be. Only a
        // solve four times as slow as the same solve without a limit, a moment before, fails it.
        assert!(
            slower >= 10.0,
            "{name}: the fast solve took {wall:.0} s of {limit:.0} s"
        );
        let slow = solve(name, true, slower, Some(limit));
        assert_eq!(slow.0, SolveStatus::Optimal, "{name} at {slower:.0}x");
        assert_eq!(slow, fast, "{name} at {slower:.0}x with {limit:.0} s");
        compared += 1;
    }
    assert_eq!(compared, MODELS.len());
}
