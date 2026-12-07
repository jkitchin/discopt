//! `DISCOPT_MILP_ROOT_GAP_EXIT`: the root separation loop ends once the certified root
//! bound closes the gap to the incumbent (HiGHS `checkLimits` at the head of every root
//! round, `HighsMipSolverData.cpp:2172`).
//!
//! Odd-cycle vertex cover, `min sum x` with `x_i + x_{i+1} >= 1` over a 15-cycle of
//! binaries: the LP is 7.5 at all-halves, the objective is integral, the optimum is 8.
//! The pre-root heuristics find 8 and the first round's certified bound closes the gap.
//! This model is too small to show the saved work (without the flag its loop also ends
//! a round later, 16 LP iterations either way); it pins that the exit fires and that the
//! solve still certifies the optimum. The saved work is measured on real models in
//! highs-mip-replacement-plan 8.35 (neos-913984 11.0 -> 2.7 s, decomp2 7.1 -> 2.3 s).
//!
//! One binary, one test, three solves (off / on / unset = default ON): the flag is read per solve (CLAUDE.md §6).

mod objlat_common;

use discopt_core::bnb::milp_driver::{solve_milp, MilpStatus};
use discopt_core::lp::crossover::LpView;
use discopt_core::profile::{counter, Ctr};

#[test]
fn a_closed_gap_ends_the_root_cut_loop() {
    objlat_common::pin_engine();
    std::env::set_var("DISCOPT_PROFILE", "1");
    const K: usize = 15;
    let (m, n) = (K, 2 * K);
    let mut a = vec![0.0; m * n];
    for i in 0..K {
        a[i * n + i] = 1.0;
        a[i * n + (i + 1) % K] = 1.0;
        a[i * n + K + i] = -1.0; // surplus, s_i >= 1
    }
    let b = vec![0.0; m];
    let mut c = vec![0.0; n];
    c[..K].fill(1.0);
    let mut l = vec![0.0; n];
    let mut u = vec![1.0; n];
    for i in 0..K {
        l[K + i] = 1.0;
        u[K + i] = 1e20;
    }
    let lp = LpView {
        a: &a,
        m,
        n,
        c: &c,
        l: &l,
        u: &u,
    };
    let mut o = objlat_common::options();
    o.n_struct = K;
    o.integer_cols = (0..K).collect();
    o.root_cuts = 1500;
    o.cut_rounds = 150;
    o.gmi_cuts = true;
    o.cut_select = true;

    std::env::set_var("DISCOPT_MILP_ROOT_GAP_EXIT", "0");
    let off = solve_milp(&lp, &b, 0.0, &o);
    let fired_off = counter(Ctr::RootGapExit);
    std::env::set_var("DISCOPT_MILP_ROOT_GAP_EXIT", "1");
    let on = solve_milp(&lp, &b, 0.0, &o);
    let fired_on = counter(Ctr::RootGapExit);
    std::env::remove_var("DISCOPT_MILP_ROOT_GAP_EXIT");
    let dflt = solve_milp(&lp, &b, 0.0, &o);
    let fired_dflt = counter(Ctr::RootGapExit);
    // The counters reset per solve: off 0, on 1, the default (ON) 1.
    assert_eq!((fired_off, fired_on, fired_dflt), (0, 1, 1));
    for r in [&off, &on, &dflt] {
        assert_eq!(r.status, MilpStatus::Optimal);
        assert!(
            (r.obj - 8.0).abs() < 1e-9 && (r.bound - 8.0).abs() < 1e-9,
            "{r:?}"
        );
    }
}
