//! `MilpOptions::root_cut_noinc_time_s`: while the solve holds no incumbent, the root
//! separation loop stops at this shorter budget and leaves the rest of the slice to the
//! primal search; with an incumbent it runs to `root_cut_time_s` (highs-mip-replacement-
//! plan 8.36, the pure-MILP route's `DISCOPT_MILP_ROOT_FULL_SLICE`).
//!
//! Odd-cycle vertex cover, `min sum x` with `x_i + x_{i+1} >= 1` over a 15-cycle of
//! binaries (LP 7.5, optimum 8). Heuristics off, so the root starts with no incumbent
//! unless one is seeded. A zero budget makes the stop deterministic: it fires at the
//! first round exactly when there is no incumbent, and never with a seeded one or with
//! the option unset. Every arm still certifies the optimum.
//!
//! One binary, one test (the profile counters are per solve).

mod objlat_common;

use discopt_core::bnb::milp_driver::{solve_milp, MilpStatus};
use discopt_core::lp::crossover::LpView;
use discopt_core::profile::{counter, Ctr};

#[test]
fn the_root_stops_early_only_without_an_incumbent() {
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
    o.heuristics = false;
    o.root_cut_time_s = Some(60.0);

    let unset = solve_milp(&lp, &b, 0.0, &o);
    let fired_unset = counter(Ctr::RootNoIncumbentStop);

    o.root_cut_noinc_time_s = Some(0.0);
    let no_inc = solve_milp(&lp, &b, 0.0, &o);
    let fired_no_inc = counter(Ctr::RootNoIncumbentStop);

    // All ones is feasible (every edge covered) with objective 15.
    o.initial_incumbent = Some(vec![1.0; K]);
    let seeded = solve_milp(&lp, &b, 0.0, &o);
    let fired_seeded = counter(Ctr::RootNoIncumbentStop);

    assert_eq!((fired_unset, fired_no_inc, fired_seeded), (0, 1, 0));
    for r in [&unset, &no_inc, &seeded] {
        assert_eq!(r.status, MilpStatus::Optimal);
        assert!(
            (r.obj - 8.0).abs() < 1e-9 && (r.bound - 8.0).abs() < 1e-9,
            "{r:?}"
        );
    }
}
