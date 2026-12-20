//! #2695: `solve_lp_warm_csc` reported `Optimal` 0 on an LP whose minimum is −1
//! when a CSC column listed a row twice. Repeated entries are now summed.

use discopt_core::lp::basis::Basis;
use discopt_core::lp::simplex::linsolve::{FeralLU, LinearSolver};
use discopt_core::lp::simplex::{solve_lp_warm_csc, LpStatus, SimplexOptions, SparseCols};

fn repeated() -> SparseCols {
    SparseCols::from_csc(
        vec![0, 1, 4, 7, 8],
        vec![0, 0, 0, 1, 0, 0, 2, 1],
        vec![1., -1., -1., 1., 1., 1., 1., -1.],
    )
}

fn summed() -> SparseCols {
    SparseCols::from_csc(
        vec![0, 1, 3, 5, 6],
        vec![0, 0, 1, 0, 2, 1],
        vec![1., -2., 1., 2., 1., -1.],
    )
}

#[test]
fn warm_and_cold_solves_find_the_minimum() {
    let basis = Basis {
        col_status: vec![1, 1, 1, 0],
        basic_vars: vec![0, 1, 2],
        dse: None,
    };
    let mut checked = 0;
    for a in [repeated(), summed()] {
        for start in [Some(&basis), None] {
            let r = solve_lp_warm_csc(
                a.clone(),
                3,
                4,
                &[0., -1., 0., 0.],
                &[0.; 4],
                &[2., 1., 1., 1.],
                &[0.; 3],
                start,
                &SimplexOptions::default(),
            );
            assert_eq!(r.status, LpStatus::Optimal);
            assert!(
                (r.obj + 1.0).abs() < 1e-9,
                "obj {} warm={}",
                r.obj,
                start.is_some()
            );
            let want = [2.0, 1.0, 0.0, 1.0];
            for (g, w) in r.x.iter().zip(want) {
                assert!((g - w).abs() < 1e-9, "x {:?}", r.x);
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 4);
}

#[test]
fn list_path_sums_repeats_like_the_pre_summed_reference() {
    // Nonadjacent repeats and an exact cancellation, against a pre-summed basis.
    let rep = vec![
        vec![(1usize, 2.0), (0, 1.0), (1, -2.0), (0, 1.0)], // -> (0, 2)
        vec![(1usize, 1.0), (2, 4.0), (1, 2.0)],            // -> (1, 3), (2, 4)
        vec![(2usize, 1.0), (0, 1.0)],
    ];
    let canon = vec![
        vec![(0usize, 2.0)],
        vec![(1usize, 3.0), (2, 4.0)],
        vec![(2usize, 1.0), (0, 1.0)],
    ];
    let solve = |cols: &Vec<Vec<(usize, f64)>>| {
        let mut lu = FeralLU::new();
        lu.factorize_sparse(3, cols).expect("nonsingular");
        let mut x = vec![1.0, 2.0, 3.0];
        lu.ftran(&mut x).unwrap();
        x
    };
    let (a, b) = (solve(&rep), solve(&canon));
    for (p, q) in a.iter().zip(b.iter()) {
        assert!((p - q).abs() < 1e-12, "{a:?} vs {b:?}");
    }
}
