//! An LP that is solved for itself and not as a node of a search: the options and the order
//! of the attempts, one for the Python bindings and the solver crate.

use super::dual::{milp_lp_members, solve_lp_warm_csc};
use super::lp_presolve::{lp_presolve_enabled, solve_equality_presolved};
use super::scaled_problem::cold_dual_csc;
use super::{LpSolve, SimplexOptions, SparseCols};
use crate::clock::Instant;
use crate::profile::{incr, Ctr};

/// The options of an LP that is solved for itself, not as a node of a search.
pub fn lp_options(
    tol: f64,
    max_iter: usize,
    deadline: Option<Instant>,
    warm_flip_boxed: bool,
) -> SimplexOptions {
    SimplexOptions {
        tol,
        max_iter,
        deadline,
        // F2: warm dual-simplex stall guard on by default (size-derived cap →
        // cold fallback on trip; bound-neutral). Cold-only entry points ignore it.
        warm_stall_guard: true,
        warm_stall_cap_override: None,
        node_fallback_factor: None,
        expel_zero_artificials: false,
        subtol_repair: true,
        // #928: this is the one entry point whose deadline-cut solves bank the
        // dual loop's anytime floor (see `SimplexOptions::bank_deadline_duals`).
        // Engaged exactly when the caller bounded this LP in time; the MILP
        // driver's own deadline route keeps the default `false`, so the default
        // B&B pivot path is untouched.
        bank_deadline_duals: deadline.is_some(),
        // #1008 R1: the near-zero-pivot recovery used to ride on the line above,
        // so a caller who passed no `time_limit` lost it — measured on
        // QPLIB_2170, that is the difference between `optimal 0` and no bound at
        // all. It now has its own gate. `deadline.is_some()` keeps the deadline
        // path bit-identical to what its own graduation panel judged. The env
        // opt-in that extended it to deadline-free callers
        // (`DISCOPT_LP_UNSTABLE_PIVOT_RECOVERY`) was retired by #2211 on its §5
        // panel: cert-clean, 0 bounds recovered (performance-plan §18e).
        recover_unstable_pivot: deadline.is_some(),
        skip_uncertified_retry: false,
        dual_sparse_solves: SimplexOptions::default().dual_sparse_solves,
        perturb_primal_cleanup: SimplexOptions::default().perturb_primal_cleanup,
        dual_dse: SimplexOptions::default().dual_dse,
        dual_dse_devex_switch: SimplexOptions::default().dual_dse_devex_switch,
        dual_dse_exact_start: SimplexOptions::default().dual_dse_exact_start,
        dual_dse_carry: SimplexOptions::default().dual_dse_carry,
        dual_lu_carry: false,
        dual_refresh_at_refactor: SimplexOptions::default().dual_refresh_at_refactor,
        // #1013: hand a STALLED warm dual re-solve to the cold solve (default from
        // `DISCOPT_LP_DUAL_STALL_BAIL`). Inert on the cold-only entry points.
        dual_stall_patience: SimplexOptions::default().dual_stall_patience,
        dual_cost_perturb: SimplexOptions::default().dual_cost_perturb,
        dual_noise_rows: SimplexOptions::default().dual_noise_rows,
        dual_perturb_first: SimplexOptions::default().dual_perturb_first,
        subtol_ladder: SimplexOptions::default().subtol_ladder,
        cold_dual_start: false,
        // #1935: see `SimplexOptions::warm_flip_boxed` (default off).
        warm_flip_boxed,
        dual_phase1: false,
        dual_iter_limit_exit: false,
        objective_bound: None,
    }
}

/// Solve `min cx, A x = b, l <= x <= u` without a basis to start from.
///
/// `DISCOPT_LP_PRESOLVE` (default on since 2026-12-03, `=0` opts out): presolve, solve the
/// reduced LP like the cold dual below, postsolve its basis, and finish with a solve of this
/// exact LP from it. Where that declines, the dual simplex from HiGHS's slack start, and
/// where that is not certified, the two-phase primal.
#[allow(clippy::too_many_arguments)]
pub fn solve_cold(
    a: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> LpSolve {
    let mut first = opts.clone();
    milp_lp_members(&mut first);
    if lp_presolve_enabled() {
        let r = solve_equality_presolved(&a, m, n, c, l, u, b, &first, &first);
        incr(match r {
            Some(_) => Ctr::LpPresolveTaken,
            None => Ctr::LpPresolveDeclined,
        });
        if let Some((sol, _)) = r {
            return sol;
        }
    }
    cold_dual_csc(&a, m, n, c, l, u, b, &first)
        .unwrap_or_else(|| solve_lp_warm_csc(a, m, n, c, l, u, b, None, opts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::milp_driver::{lp_proven_infeasible, lp_safe_bound};
    use crate::lp::simplex::LpStatus;

    const INF: f64 = 1e20;

    /// `min x + y, x - y = 1, x + 2 y >= 3` without bounds: the duals 2/3 and 1/3 are not
    /// numbers of the machine, so no reduced cost is 0 and only the last way proves 7/3.
    #[test]
    fn free_columns_have_a_proven_bound() {
        let a = SparseCols::from_csc(
            vec![0, 2, 4, 5],
            vec![0, 1, 0, 1, 1],
            vec![1.0, 1.0, -1.0, 2.0, -1.0],
        );
        let (c, b) = ([1.0, 1.0, 0.0], [1.0, 3.0]);
        let (l, u) = ([-INF, -INF, 0.0], [INF; 3]);
        let options = lp_options(1e-9, 1000, None, false);
        let r = solve_cold(a.clone(), 2, 3, &c, &l, &u, &b, &options);
        assert_eq!(r.status, LpStatus::Optimal);
        let v = lp_safe_bound(&r, &a, 2, 3, &c, &l, &u, &b).expect("a bound");
        assert!(v <= 7.0 / 3.0 && v > 7.0 / 3.0 - 1e-6, "{v}");
    }

    /// `x + y <= 1, x + y >= 2`: the ray of the solve proves it, any other vector does not.
    #[test]
    fn the_ray_of_an_infeasible_lp_is_checked() {
        let a = SparseCols::from_csc(
            vec![0, 2, 4, 5, 6],
            vec![0, 1, 0, 1, 0, 1],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, -1.0],
        );
        let (l, u, b) = ([0.0; 4], [INF; 4], [1.0, 2.0]);
        let options = lp_options(1e-9, 1000, None, false);
        let r = solve_cold(a.clone(), 2, 4, &[0.0; 4], &l, &u, &b, &options);
        assert_eq!(r.status, LpStatus::Infeasible);
        let proven = |y: &[f64]| lp_proven_infeasible(y, &a, 2, 4, &l, &u, &b);
        assert!(proven(&r.dual), "{:?}", r.dual);
        for y in [
            &[][..],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 0.0],
            &[f64::NAN, 1.0],
        ] {
            assert!(!proven(y), "{y:?}");
        }
    }
}
