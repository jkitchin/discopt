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

use super::dual::milp_lp_members;
use super::farkas_exact::ExactFarkasNotNeeded;
use super::primal::{point_passes_original_audit, Simplex};
use super::scaled_problem::cold_dual_csc;
use super::{
    dual, lp_presolve, solve_lp_warm_csc, LpSolve, LpStatus, ScaledProblem, SimplexOptions,
    SparseCols,
};
use crate::lp::basis::Basis;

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
    live_solves: usize,
    general_solves: usize,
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

    /// `(solves decided from the kept factorization, solves by the general route)`.
    pub fn counts(&self) -> (usize, usize) {
        (self.live_solves, self.general_solves)
    }

    /// Solve for the costs `c` (length `n`). The result is in original coordinates.
    pub fn solve(&mut self, c: &[f64], opts: &SimplexOptions) -> LpSolve {
        self.prob.set_c(c);
        if let Some(sol) = self.solve_live(c, opts) {
            return sol;
        }
        self.general_solves += 1;
        let sol = self.solve_general(c, opts);
        if sol.status == LpStatus::Optimal && sol.basis.basic_vars.len() == self.m {
            self.basis = Some(sol.basis.clone());
        }
        sol
    }

    /// The solve from the kept factorization; `None` hands the LP to the general route.
    fn solve_live(&mut self, c: &[f64], opts: &SimplexOptions) -> Option<LpSolve> {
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
            _ => None,
        }
    }

    fn solve_general(&self, c: &[f64], opts: &SimplexOptions) -> LpSolve {
        let _steering_only = ExactFarkasNotNeeded::enter();
        let mut o = opts.clone();
        milp_lp_members(&mut o);
        if let Some(start) = &self.basis {
            if let Some(sol) = self.solve_warm(c, start, &o) {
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
        if let Some(sol) = cold_dual_csc(a, m, n, c, &self.l, &self.u, &self.b, &o) {
            return sol;
        }
        if past(opts) {
            return self.out_of_time();
        }
        solve_lp_warm_csc(a.clone(), m, n, c, &self.l, &self.u, &self.b, None, opts)
    }

    /// The warm solve from `start`, `None` when it decides nothing.
    fn solve_warm(&self, c: &[f64], start: &Basis, o: &SimplexOptions) -> Option<LpSolve> {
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
