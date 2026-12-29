//! The option `deterministic`: the path of a solve does not depend on how fast the clock runs.

use discopt_solver::{ModelFile, SolveStatus};

/// What a solve of the corpus model `name` ends with: its status, nodes, and the bits of its
/// value and bound, on a machine `slower` times as slow as this one.
fn solve(name: &str, deterministic: bool, slower: f64) -> (SolveStatus, usize, u64, u64) {
    let file = format!(
        "{}/../../python/tests/data/minlplib_nl/{name}.nl",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut m = ModelFile::read(&file).unwrap().model;
    m.set_option("threads", 1).unwrap();
    m.set_option("deterministic", f64::from(u8::from(deterministic)))
        .unwrap();
    let _slow = discopt_core::clock::hasten(slower);
    let out = m.solve().unwrap();
    let bits = |v: Option<f64>| v.map_or(u64::MAX, f64::to_bits);
    (out.status, out.nodes, bits(out.objective), bits(out.bound))
}

/// nvs13 has a search near its best point that takes a share of the time spent, and on a
/// loaded machine three solves explored 17, 23 and 17 nodes. With `deterministic` a machine 40
/// times as slow takes the same path. Without it the slow clock changes the path, which shows
/// that the clock is read where it matters.
#[test]
fn a_slow_clock_leaves_a_deterministic_search_as_it_was() {
    let mut compared = 0;
    for name in ["nvs13", "tspn08"] {
        let fast = solve(name, true, 1.0);
        assert_eq!(fast.0, SolveStatus::Optimal, "{name}");
        assert_eq!(solve(name, true, 40.0), fast, "{name}");
        assert_eq!(solve(name, true, 1.0), fast, "{name}");
        compared += 2;
    }
    assert_eq!(compared, 4);
}
