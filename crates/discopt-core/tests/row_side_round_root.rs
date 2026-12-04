//! `DISCOPT_MILP_ROW_SIDE_ROUND`: the root LP sees an integral row's sides rounded
//! (HiGHS `runSetup`, `HighsMipSolverData.cpp:964-971`).
//!
//! `min 2x + 3y + 0.1w` s.t. `2x + 3y >= 7.5` over integer `x, y` in [0, 10] and a
//! continuous `w` in [0, 1] (it keeps the objective off the integer lattice, so the
//! objective-lattice rounding cannot close the gap instead). The row's activity is an
//! integer, so its lower side is 8: with the flag the root LP is 8 at an integer
//! vertex and one node certifies it; without it the root LP is 7.5 and one node does
//! not. Root cuts, heuristics, MILP presolve and the HiGHS-design search are off, so
//! nothing else can move the bound.
//!
//! One binary, one test, three solves (OFF, ON, unset = the default, ON): the flag is
//! read per solve (CLAUDE.md §6).

mod objlat_common;

use discopt_core::bnb::milp_driver::{solve_milp, MilpStatus};
use discopt_core::lp::crossover::LpView;
use discopt_core::profile::{counter, Ctr};

#[test]
fn rounding_an_integral_row_side_closes_the_root_gap() {
    objlat_common::pin_engine();
    std::env::set_var("DISCOPT_PROFILE", "1");
    // Columns x, y, w, s (surplus): 2x + 3y - s = 0, s in [7.5, inf).
    let (m, n) = (1usize, 4usize);
    let a = vec![2.0, 3.0, 0.0, -1.0];
    let b = vec![0.0];
    let c = vec![2.0, 3.0, 0.1, 0.0];
    let l = vec![0.0, 0.0, 0.0, 7.5];
    let u = vec![10.0, 10.0, 1.0, 1e20];
    let lp = LpView {
        a: &a,
        m,
        n,
        c: &c,
        l: &l,
        u: &u,
    };
    let mut o = objlat_common::options();
    o.n_struct = 3;
    o.integer_cols = vec![0, 1];
    o.max_nodes = 1000;
    o.heuristics = false;
    o.presolve = false;
    o.node_propagation = false;

    std::env::set_var("DISCOPT_MILP_ROW_SIDE_ROUND", "0");
    let off = solve_milp(&lp, &b, 0.0, &o);
    let fired_off = counter(Ctr::MilpRowSidesRounded);
    std::env::set_var("DISCOPT_MILP_ROW_SIDE_ROUND", "1");
    let on = solve_milp(&lp, &b, 0.0, &o);
    let fired_on = counter(Ctr::MilpRowSidesRounded);

    assert_eq!(
        (fired_off, fired_on),
        (0, 1),
        "the rounding did not fire as flagged"
    );
    assert_eq!(off.status, MilpStatus::Optimal, "OFF: {:?}", off.status);
    assert_eq!(on.status, MilpStatus::Optimal, "ON: {:?}", on.status);
    for r in [&off, &on] {
        assert!(
            (r.obj - 8.0).abs() < 1e-6 && (r.bound - 8.0).abs() < 1e-6,
            "{r:?}"
        );
    }
    // Measured: OFF branches (13 nodes), ON closes at the root (1 node).
    assert_eq!(on.nodes, 1, "ON did not close at the root");
    assert!(
        off.nodes > 1,
        "OFF closed at the root: the fixture no longer needs the rounding"
    );
}
