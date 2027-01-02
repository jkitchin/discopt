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

/// A limit that no solve here meets, in seconds.
const FAR: f64 = 1e9;

/// The models of the test below, and whether each is solved with the limit that no solve meets
/// and with an hour's. Each pair is there for a leak that it shows: with the leak put back, the
/// others do not change, or take longer to (measured for all the pairs of these and of tspn10).
/// - clay0303hfsg, far: the dives of the MILP engine that end after seconds of the clock.
/// - tspn08, an hour: strong branching chosen by the time spent against the time left.
/// - nvs13, both: a search near its best point that takes a share of the time spent. It takes a
///   few hundredths of a second.
///
/// tspn10 was here for the MILP of the relaxation, which is left out under `deterministic`. It
/// took three quarters of the time; `the_milp_of_the_relaxation_finds_points` in discopt-core
/// now checks that the MILP does not run.
const MODELS: [(&str, bool, bool); 3] = [
    ("nvs13", true, true),
    ("tspn08", false, true),
    ("clay0303hfsg", true, false),
];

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

/// Each pair is a fast and a slow solve with `deterministic`, and the slow one must end exactly
/// as the fast one does (status, nodes, and the bits of value and bound).
///
/// With a limit no solve here meets (1e9 s), 1x and a clock slowed until the solve reads about
/// two hours. Nothing can end on the deadline, so noise cannot fail this pair, and a stage
/// that still ends after a fixed number of seconds is cut short part of the way in. The RENS/RINS
/// dive and the root dive of the MILP engine ended after at most 1 s and 2 s of the clock: on
/// clay0303hfsg that changed the value and bound in the last bits at 10000x and 30000x, a
/// slow solve of 1.2 to 3.5 hours (and not at 3000x or 100000x, where the dives ran whole or
/// not at all; #2610). A slower machine moves that window by its own speed, which is why the
/// factor is set by the solve's wall time. Its limit is not `None` because those dives take a
/// share only when there is a deadline: without one this pair passed with the leak in. nvs13
/// has a search near its best point that takes a share of the time spent (on a loaded machine
/// three solves explored 17, 23 and 17 nodes).
///
/// With a limit the shares of a stage are shares of it: under `deterministic` they become the
/// time to the caller's deadline, and the stage ends on its counts. A choice made by how the
/// time spent compares with the time left shows only when the slow solve spends a good part of
/// its limit. Strong branching in the short trees near the best point was such a choice
/// (#2610: tspn08's objective in its last bits, seen first at 40x against an hour on CI; on a
/// dev machine at 1000x, i.e. 70% of the hour, and not at 200x). So the clock is slowed until
/// the slow solve has as much time again as the fast one took, and at least 2 s more, before
/// its deadline: half the limit for a solve of seconds, and for one of a few hundredths a
/// margin that the noise of such a measurement cannot cross (on macOS CI nvs13 at 24658x had
/// 0.07 s, and met the deadline). Both solves of a pair have the same limit.
#[test]
fn a_slow_clock_leaves_a_deterministic_search_as_it_was() {
    let mut compared = 0;
    for (name, far, hour) in MODELS {
        if far {
            let (wall, fast) = timed(name, 1.0, Some(FAR));
            assert_eq!(fast.0, SolveStatus::Optimal, "{name}");
            let slower = 7200.0 / wall;
            assert!(slower >= 10.0, "{name}: the fast solve took {wall:.0} s");
            let slow = solve(name, true, slower, Some(FAR));
            assert_eq!(slow, fast, "{name} at {slower:.0}x with {FAR:e} s");
            compared += 1;
        }
        if hour {
            let limit = 3600.0;
            let (wall, fast) = timed(name, 1.0, Some(limit));
            assert_eq!(fast.0, SolveStatus::Optimal, "{name} with {limit:.0} s");
            let slower = limit / (wall + wall.max(2.0));
            // A clock this slow is the test; one hardly slower than this one would not be.
            assert!(
                slower >= 10.0,
                "{name}: the fast solve took {wall:.0} s of {limit:.0} s"
            );
            let slow = solve(name, true, slower, Some(limit));
            assert_eq!(slow.0, SolveStatus::Optimal, "{name} at {slower:.0}x");
            assert_eq!(slow, fast, "{name} at {slower:.0}x with {limit:.0} s");
            compared += 1;
        }
    }
    assert_eq!(compared, 4);
}
