//! An LP kept between solves that differ only in the objective (#2676).
//!
//! The LP dive's OBBT (`discopt._lp_dive.obbt_round`) minimizes and maximizes hundreds
//! of columns over one feasible set. Through the stateless entry
//! ([`super::solve_lp_warm_csc`]) each of those solves copied and equilibrated the
//! matrix and factorized the start basis twice: once for the dual, which refuses a basis
//! that the new cost made dual infeasible, and once for the primal that then solves it.
//! [`PersistentLp`] equilibrates once and keeps the primal simplex with its basis, its
//! factorization and its row copy. A cost change leaves the basis primal feasible, so the
//! next solve is phase 2 from where the last one stopped.
//!
//! The first solve, and any the kept state cannot decide, takes the general route:
//! a warm solve from the start basis, then the cold dual (the MILP engine's cold route).
//! It never falls to the two-phase cold primal while a cold dual can decide the LP. On
//! the gastrans582 dive, a parent basis that the child's envelope coefficients made
//! singular went to that primal, which ran past the dive's 2 s node cap on LPs the cold
//! dual decides in 0.03-0.2 s.
//!
//! **Contract: an `Infeasible` verdict here is not for certificates.** Solves skip the
//! exact-arithmetic Farkas rung ([`ExactFarkasNotNeeded`]), whose basis solve does not
//! poll the deadline (5.8 s measured under a 1 s limit). A verdict still needs a ray that
//! passes the float check, so what is lost is only an infeasibility that rung alone could
//! prove, which comes back `Numerical`. Use it where the LP steers a heuristic. An
//! `Optimal` passes the audit on the original data, as from every other entry.
//!
//! **A near point** ([`PersistentLp::ended_near`]). Bound propagation leaves boxes that are
//! consistent only to rounding: on the gastrans582 dive, node LPs with 3,000 fixed columns
//! were infeasible by 1e-10 and feasible with every bound moved by 1e-9. The cold dual ends
//! such an LP on one equality row 5e-7 (scaled) off that no column can repair, which is
//! above the noise level the engine tolerates, and the cold primal then ran to the node cap
//! without a verdict. Here that row is tolerated up to [`NEAR_ROW_TOL`]. The point it leads
//! to can miss the audit (by 3e-13 in the case above), so it is not `Optimal`: the status
//! stays `Numerical`, with the point and its basis, for a caller that only steers by it.

use super::dual::milp_lp_members;
use super::farkas_exact::ExactFarkasNotNeeded;
use super::primal::{point_passes_original_audit, Simplex, AUDIT_FEAS};
use super::scaled_problem::cold_dual_csc_unchecked;
use super::{
    dual, lp_presolve, solve_lp_warm_csc, LpSolve, LpStatus, ScaledProblem, SimplexOptions,
    SparseCols,
};
use crate::lp::basis::Basis;

/// The leaving-row violation the cold dual tolerates here
/// ([`SimplexOptions::dual_noise_row_tol`]): the audit's tolerance.
const NEAR_ROW_TOL: f64 = AUDIT_FEAS;
/// How far a near point may miss the audit: this many times its tolerance.
const NEAR_AUDIT_FACTOR: f64 = 10.0;

/// `min cᵀx, A x = b, l <= x <= u`, re-solved for a sequence of `c`. See the module
/// documentation.
pub struct PersistentLp {
    m: usize,
    n: usize,
    prob: ScaledProblem,
    b: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    /// The primal simplex at the last optimum (solve coordinates).
    live: Option<Simplex<'static>>,
    /// The last optimal basis, when it is a full basis of real columns.
    basis: Option<Basis>,
    /// The last solve ended on a near point; see [`PersistentLp::ended_near`].
    near: bool,
    live_solves: usize,
    general_solves: usize,
}

/// Where the general route starts; see [`PersistentLp::solve_live`].
enum Start {
    Kept,
    Ended(Basis),
}

fn past(opts: &SimplexOptions) -> bool {
    opts.deadline
        .is_some_and(|d| std::time::Instant::now() >= d)
}

fn decided(s: LpStatus) -> bool {
    matches!(
        s,
        LpStatus::Optimal | LpStatus::Infeasible | LpStatus::Unbounded
    )
}

impl PersistentLp {
    /// Take the LP and equilibrate it. Panics when a length does not match `m`/`n`.
    pub fn new(a: SparseCols, m: usize, n: usize, b: &[f64], l: &[f64], u: &[f64]) -> Self {
        assert!(b.len() == m && l.len() == n && u.len() == n && a.ncols() == n);
        PersistentLp {
            m,
            n,
            prob: ScaledProblem::new(a, m, n, &vec![0.0; n], b),
            b: b.to_vec(),
            l: l.to_vec(),
            u: u.to_vec(),
            live: None,
            basis: None,
            near: false,
            live_solves: 0,
            general_solves: 0,
        }
    }

    /// Start the next solve from `start` instead of the last optimal basis.
    pub fn set_basis(&mut self, start: Basis) {
        self.live = None;
        self.basis = Some(start);
    }

    /// The basis the next solve starts from.
    pub fn basis(&self) -> Option<&Basis> {
        self.basis.as_ref()
    }

    /// Whether the last solve, whose status is `Numerical`, returned a point that misses
    /// the original LP's rows and bounds by at most [`NEAR_AUDIT_FACTOR`] times the audit's
    /// tolerance. Such a point proves nothing: not feasibility, not a bound.
    pub fn ended_near(&self) -> bool {
        self.near
    }

    /// `(solves decided from the kept factorization, solves by the general route)`.
    pub fn counts(&self) -> (usize, usize) {
        (self.live_solves, self.general_solves)
    }

    /// Solve for the costs `c` (length `n`). The result is in original coordinates.
    pub fn solve(&mut self, c: &[f64], opts: &SimplexOptions) -> LpSolve {
        self.prob.set_c(c);
        self.near = false;
        let mut start = Start::Kept;
        if let Some(sol) = self.solve_live(c, opts, &mut start) {
            return sol;
        }
        self.general_solves += 1;
        let sol = self.solve_general(c, opts, start);
        self.near = sol.status == LpStatus::Numerical && self.is_near(&sol.x);
        if (self.near || sol.status == LpStatus::Optimal) && sol.basis.basic_vars.len() == self.m {
            self.basis = Some(sol.basis.clone());
        }
        sol
    }

    /// The solve from the kept factorization; `None` hands the LP to the general route.
    /// `start` is then where that route begins: the kept basis when no solver could be
    /// built on it, and the basis phase 2 ended on when it broke down.
    ///
    /// Nearly every breakdown measured (gastrans582 OBBT: 6 of 8 in 80 solves) is an
    /// optimum whose basic values had drifted past a bound, so the audit refused it. Its
    /// prices are optimal, so the dual simplex repairs it in a few pivots, as HiGHS's
    /// primal cleanup does. The basis this solve started from is the wrong place: the
    /// dual broke down there too, 3.9 s against 0.13 s for the cold dual.
    fn solve_live(
        &mut self,
        c: &[f64],
        opts: &SimplexOptions,
        start: &mut Start,
    ) -> Option<LpSolve> {
        let mut live = match self.live.take() {
            Some(s) => s,
            None => {
                let (ls, us) = self.prob.solve_bounds(&self.l, &self.u);
                Simplex::new_live(
                    self.prob.solve_matrix().clone(),
                    self.m,
                    self.n,
                    &ls,
                    &us,
                    self.prob.solve_b(),
                    self.basis.as_ref()?,
                    opts,
                )?
            }
        };
        let sol = self.to_original(live.resolve(self.prob.solve_c(), opts), c);
        match sol.status {
            LpStatus::Optimal if self.passes_audit(&sol) => {
                if sol.basis.basic_vars.len() == self.m {
                    self.basis = Some(sol.basis.clone());
                }
                self.live = Some(live);
                self.live_solves += 1;
                Some(sol)
            }
            // Out of time: the general route would only start over.
            LpStatus::IterLimit if past(opts) => Some(sol),
            _ => {
                *start = Start::Ended(sol.basis);
                None
            }
        }
    }

    fn solve_general(&self, c: &[f64], opts: &SimplexOptions, start: Start) -> LpSolve {
        let _steering_only = ExactFarkasNotNeeded::enter();
        let mut o = opts.clone();
        milp_lp_members(&mut o);
        let start = match start {
            Start::Kept => self.basis.clone(),
            Start::Ended(b) => (b.basic_vars.len() == self.m).then_some(b),
        };
        if let Some(start) = start {
            if let Some(sol) = self.solve_warm(c, &start, &o) {
                return sol;
            }
            if past(opts) {
                return self.out_of_time();
            }
        }
        let a = self.prob.original_matrix();
        let (m, n) = (self.m, self.n);
        if lp_presolve::lp_presolve_enabled() {
            if let Some((sol, _)) =
                lp_presolve::solve_equality_presolved(a, m, n, c, &self.l, &self.u, &self.b, &o, &o)
            {
                return sol;
            }
        }
        o.dual_noise_row_tol = NEAR_ROW_TOL;
        let (mut sol, accepted) =
            cold_dual_csc_unchecked(a, m, n, c, &self.l, &self.u, &self.b, &o);
        if accepted {
            return sol;
        }
        if sol.status == LpStatus::Optimal && self.is_near(&sol.x) {
            sol.status = LpStatus::Numerical;
            return sol;
        }
        if past(opts) {
            return self.out_of_time();
        }
        solve_lp_warm_csc(a.clone(), m, n, c, &self.l, &self.u, &self.b, None, opts)
    }

    /// The warm solve from `start`, `None` when it decides nothing.
    fn solve_warm(&self, c: &[f64], start: &Basis, o: &SimplexOptions) -> Option<LpSolve> {
        // A breakdown is re-solved by the cold dual, not by the cold primal in here.
        let _own_cold_route = dual::NoColdFallback::enter();
        let (ls, us) = self.prob.solve_bounds(&self.l, &self.u);
        let sol = dual::solve_lp_warm_or_none(
            self.prob.solve_matrix(),
            self.m,
            self.n,
            self.prob.solve_c(),
            &ls,
            &us,
            self.prob.solve_b(),
            start,
            o,
        )?;
        let sol = self.to_original(sol, c);
        let ok =
            decided(sol.status) && (sol.status != LpStatus::Optimal || self.passes_audit(&sol));
        ok.then_some(sol)
    }

    fn passes_audit(&self, sol: &LpSolve) -> bool {
        point_passes_original_audit(
            &sol.x,
            self.prob.original_matrix(),
            self.m,
            self.n,
            &self.b,
            &self.l,
            &self.u,
        )
    }

    /// Every bound and row of the original LP within `NEAR_AUDIT_FACTOR` audit
    /// tolerances at `x` (absolute, relative above 1).
    fn is_near(&self, x: &[f64]) -> bool {
        const INF: f64 = 1e20;
        let tol = NEAR_AUDIT_FACTOR * AUDIT_FEAS;
        if x.len() != self.n || !x.iter().all(|v| v.is_finite()) {
            return false;
        }
        let in_box = x
            .iter()
            .zip(self.l.iter().zip(&self.u))
            .all(|(&x, (&l, &u))| {
                (l <= -INF || x >= l - tol * (1.0 + l.abs()))
                    && (u >= INF || x <= u + tol * (1.0 + u.abs()))
            });
        if !in_box {
            return false;
        }
        let mut res: Vec<f64> = self.b.iter().map(|b| -b).collect();
        for (j, &xj) in x.iter().enumerate() {
            let (rows, vals) = self.prob.original_matrix().col(j);
            for (&i, &v) in rows.iter().zip(vals) {
                res[i] += v * xj;
            }
        }
        res.iter()
            .zip(&self.b)
            .all(|(r, b)| r.abs() <= tol * (1.0 + b.abs()))
    }

    fn to_original(&self, mut sol: LpSolve, c: &[f64]) -> LpSolve {
        if let Some(s) = self.prob.scaling() {
            s.unscale_x(&mut sol.x);
            s.unscale_dual(&mut sol.dual);
            s.unscale_ray(&mut sol.ray);
        }
        if sol.status == LpStatus::Optimal {
            sol.obj = sol.x.iter().zip(c).map(|(x, c)| x * c).sum();
        }
        sol
    }

    fn out_of_time(&self) -> LpSolve {
        LpSolve {
            status: LpStatus::IterLimit,
            x: vec![0.0; self.n],
            obj: 0.0,
            basis: Basis {
                col_status: Vec::new(),
                basic_vars: Vec::new(),
                dse: None,
            },
            iters: 0,
            dual: Vec::new(),
            ray: Vec::new(),
            obj_bound_exit: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// `lo <= A x <= hi` as `A x - s = 0`, `lo <= s <= hi`, with
    /// deterministic data around a known feasible point; row `i` is scaled by `rs(i)`.
    struct Lp {
        a: SparseCols,
        m: usize,
        n: usize,
        b: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
    }

    fn build(m: usize, ns: usize, rs: impl Fn(usize) -> f64) -> Lp {
        let mut seed = 0x2676_u64;
        let mut rnd = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        let (mut cp, mut ri, mut v) = (vec![0usize], Vec::new(), Vec::new());
        let mut act = vec![0.0; m];
        for _ in 0..ns {
            let x0 = 2.0 * rnd();
            for (i, act) in act.iter_mut().enumerate() {
                if rnd() < 0.2 {
                    let e = (6.0 * rnd() - 3.0) * rs(i);
                    ri.push(i);
                    v.push(e);
                    *act += e * x0;
                }
            }
            cp.push(ri.len());
        }
        let (mut l, mut u) = (vec![0.0; ns], vec![4.0; ns]);
        for (i, act) in act.iter().enumerate() {
            ri.push(i);
            v.push(-1.0);
            cp.push(ri.len());
            l.push(act - rs(i) * rnd());
            u.push(act + rs(i) * rnd());
        }
        Lp {
            a: SparseCols::from_csc(cp, ri, v),
            m,
            n: ns + m,
            b: vec![0.0; m],
            l,
            u,
        }
    }

    fn handle(p: &Lp) -> PersistentLp {
        PersistentLp::new(p.a.clone(), p.m, p.n, &p.b, &p.l, &p.u)
    }

    fn sweep(p: &Lp, ns: usize) {
        let opts = SimplexOptions::default();
        let mut h = handle(p);
        for k in 0..2 * ns {
            let mut c = vec![0.0; p.n];
            c[k % ns] = if k % 2 == 0 { 1.0 } else { -1.0 };
            c[(3 * k + 1) % ns] += 0.5;
            let got = h.solve(&c, &opts);
            let want = solve_lp_warm_csc(p.a.clone(), p.m, p.n, &c, &p.l, &p.u, &p.b, None, &opts);
            assert_eq!(want.status, LpStatus::Optimal);
            assert_eq!(got.status, LpStatus::Optimal, "cost {k}");
            assert!((got.obj - want.obj).abs() <= 1e-7 * (1.0 + want.obj.abs()));
            assert!(point_passes_original_audit(
                &got.x, &p.a, p.m, p.n, &p.b, &p.l, &p.u
            ));
        }
        let (live, general) = h.counts();
        assert_eq!(live + general, 2 * ns);
        assert!(general <= 2, "{general} solves left the kept factorization");
    }

    #[test]
    fn cost_sweep_equals_fresh_solves_2676() {
        sweep(&build(25, 40, |_| 1.0), 40);
    }

    #[test]
    fn cost_sweep_on_a_scaled_matrix_2676() {
        let p = build(25, 40, |i| if i % 3 == 0 { 1e5 } else { 1e-2 });
        assert!(handle(&p).prob.scaling().is_some(), "the case must scale");
        sweep(&p, 40);
    }

    #[test]
    fn a_singular_start_basis_still_reaches_the_optimum_2676() {
        // Columns 0 and 1 are parallel, so the basis {0, 1} is singular.
        let a = SparseCols::from_csc(
            vec![0, 2, 4, 5, 6],
            vec![0, 1, 0, 1, 0, 1],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        );
        let (l, u) = (vec![0.0; 4], vec![5.0, 5.0, 1e20, 1e20]);
        let mut h = PersistentLp::new(a, 2, 4, &[3.0, 5.0], &l, &u);
        h.set_basis(Basis {
            col_status: vec![1, 1, 0, 0],
            basic_vars: vec![0, 1],
            dse: None,
        });
        let s = h.solve(&[-1.0, -1.0, 0.0, 0.0], &SimplexOptions::default());
        assert_eq!(s.status, LpStatus::Optimal);
        assert!((s.obj + 3.0).abs() <= 1e-9);
    }

    #[test]
    fn a_basis_past_its_bounds_is_repaired_by_the_dual_2676() {
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let _guard = crate::profile::test_guard();
        // min x0 + 2 x1, x0 + x1 = 3, x0 <= 2: the basis {x0} has optimal prices
        // (x1's reduced cost is 1) and x0 = 3, past its bound, which is the state
        // drift leaves phase 2 in.
        let a = SparseCols::from_csc(vec![0, 1, 2], vec![0, 0], vec![1.0, 1.0]);
        let mut h = PersistentLp::new(a, 1, 2, &[3.0], &[0.0, 0.0], &[2.0, 5.0]);
        let c = [1.0, 2.0];
        h.prob.set_c(&c);
        let ended = Start::Ended(Basis {
            col_status: vec![1, 0],
            basic_vars: vec![0],
            dse: None,
        });
        reset();
        set_enabled(true);
        let s = h.solve_general(&c, &SimplexOptions::default(), ended);
        let (pivots, cold) = (counter(Ctr::DualPivots), counter(Ctr::ColdDualAttempts));
        set_enabled(false);
        assert_eq!(s.status, LpStatus::Optimal);
        assert!((s.obj - 4.0).abs() <= 1e-9);
        assert!(
            pivots >= 1 && cold == 0,
            "{pivots} dual pivots, {cold} cold solves"
        );
    }

    #[test]
    fn infeasible_and_past_deadline_2676() {
        let mut p = build(25, 40, |_| 1.0);
        let c = vec![1.0; p.n];
        let late = SimplexOptions {
            deadline: Some(Instant::now() - Duration::from_millis(1)),
            ..SimplexOptions::default()
        };
        let mut h = handle(&p);
        assert_eq!(h.solve(&c, &late).status, LpStatus::IterLimit);
        assert_eq!(
            h.solve(&c, &SimplexOptions::default()).status,
            LpStatus::Optimal,
            "usable after a timeout"
        );
        p.l[40] = 1e6; // row 0's activity cannot reach this
        p.u[40] = 2e6;
        let s = handle(&p).solve(&c, &SimplexOptions::default());
        assert_eq!(s.status, LpStatus::Infeasible);
    }

    /// Three rows `a_i x_i - b_i x_{i+1} = 0` with both ends fixed `d` apart from what the
    /// rows allow. Inexact coefficients over columns as wide as 1e10 drown the Farkas
    /// margin in rounding, so no verdict is provable.
    fn inconsistent_chain(d: f64) -> PersistentLp {
        let (a, b) = (
            [4.0 / 3.0, 8.0 / 7.0, 9.0 / 7.0],
            [8.0 / 7.0, 14.0 / 11.0, 5.0 / 3.0],
        );
        let ratio: f64 = a.iter().zip(&b).map(|(a, b)| a / b).product();
        let (mut cp, mut ri, mut v) = (vec![0usize], Vec::new(), Vec::new());
        for j in 0..4 {
            if j > 0 {
                ri.push(j - 1);
                v.push(-b[j - 1]);
            }
            if j < 3 {
                ri.push(j);
                v.push(a[j]);
            }
            cp.push(ri.len());
        }
        for i in 0..3 {
            ri.push(i);
            v.push(1.0);
            cp.push(ri.len());
        }
        let w = 1e10;
        let end = ratio + d;
        let l = [1.0, -w, -w, end, 0.0, 0.0, 0.0];
        let u = [1.0, w, w, end, 0.0, 0.0, 0.0];
        PersistentLp::new(SparseCols::from_csc(cp, ri, v), 3, 7, &[0.0; 3], &l, &u)
    }

    #[test]
    fn a_point_that_misses_the_audit_by_rounding_is_near_not_optimal_2676() {
        let opts = SimplexOptions::default();
        let mut h = inconsistent_chain(3e-6);
        let s = h.solve(&[0.0; 7], &opts);
        assert_eq!(s.status, LpStatus::Numerical, "never a verdict");
        assert!(h.ended_near() && !h.passes_audit(&s));

        for (d, status) in [
            (3e-7, LpStatus::Optimal),
            (8e-6, LpStatus::Numerical),
            (1e-4, LpStatus::Infeasible),
        ] {
            let mut h = inconsistent_chain(d);
            let s = h.solve(&[0.0; 7], &opts);
            assert_eq!(s.status, status, "d = {d}");
            assert!(!h.ended_near(), "d = {d}");
        }
    }

    #[test]
    fn near_covers_bounds_rows_and_non_finite_points_2676() {
        // x0 + x1 = 0, x0 in [0, 1], x1 unbounded.
        let a = SparseCols::from_csc(vec![0, 1, 2], vec![0, 0], vec![1.0, 1.0]);
        let h = PersistentLp::new(a, 1, 2, &[0.0], &[0.0, -1e20], &[1.0, 1e20]);
        assert!(h.is_near(&[0.5, -0.5]));
        assert!(
            h.is_near(&[-9e-6, 9e-6]) && !h.is_near(&[-2e-5, 2e-5]),
            "bound"
        );
        assert!(
            h.is_near(&[0.5, -0.500009]) && !h.is_near(&[0.5, -0.50002]),
            "row"
        );
        assert!(!h.is_near(&[f64::NAN, 0.0]) && !h.is_near(&[0.0]));
    }
}
