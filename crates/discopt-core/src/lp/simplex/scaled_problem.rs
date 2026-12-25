//! One LP matrix equilibrated once and solved many times, with every `Optimal`
//! verified against the ORIGINAL data before it leaves this module (#1945).
//!
//! The auto-scaling entry points ([`super::solve_lp`], [`super::solve_lp_cols_scaled`],
//! [`super::solve_lp_warm`], [`super::solve_lp_warm_csc`], [`super::solve_lp_batch`])
//! equilibrate internally and, since #1942, re-audit a scaled `Optimal` against the
//! original LP: the simplex's own final audit runs on the equilibrated system with a
//! floor of `1e-6` in SCALED units, so a column scaled by `~1e6` admits `~0.1` of
//! violation in original units. A caller that scales the matrix itself and calls the
//! solve core on scaled data bypassed that check, because the core never sees the
//! original units. The MILP driver did exactly that (it equilibrates once per batch
//! and shares the factors across the batch's node LPs), and on real instances it
//! returned `Optimal` node LPs whose unscaled point missed a bound or row by up to
//! `1e-3` relative, some of them integral vertices it adopted as incumbents (#1945:
//! 314 of 18,930 driver `Optimal`s over the in-repo corpus on the AMP route).
//!
//! [`ScaledProblem`] is the way to scale once and solve many times without losing
//! that guarantee. It owns the original matrix, the [`Scaling`] and the scaled
//! matrix; its solves take ORIGINAL bounds and return results in SOLVE coordinates
//! (scaled when the matrix is scaled -- exactly what the caller's existing
//! unscale-after-solve code expects), and they all pass through [`ScaledProblem::verify`]:
//!
//! * an `Optimal` whose unscaled point fails the original-space audit is re-solved on
//!   the original data (#649's recovery, warm from the same start when there is one);
//! * a retry that decides the LP is mapped back into solve coordinates -- exactly,
//!   since every factor is a power of two -- so a Farkas ray or row duals verify and
//!   unscale exactly as a scaled solve's would;
//! * a retry that decides nothing turns the verdict into `Numerical` with no
//!   certificate, which callers treat as an undecided LP (branch, never fathom).
//!
//! The check can only refuse or re-derive an `Optimal`, never create one. Outside
//! `lp/simplex` no code builds a [`Scaling`] or scales a matrix; the structural test
//! below fails if one does, so a new caller cannot reopen the bypass silently.

use super::primal::{
    downgrade_false_optimal, farkas_ray_certifies_cols, point_fails_original_audit,
    point_passes_original_audit, primal_ray_certifies_cols, retry_decided,
};
use super::scaling::Scaling;
use super::sparse::SparseCols;
use super::{solve_lp_cols, solve_lp_warm_scaled_csc, LpSolve, LpStatus, SimplexOptions};
use crate::lp::basis::{Basis, AT_LOWER, AT_UPPER, BASIC};
use crate::lp::crossover::LpView;

/// An LP matrix with its objective and rhs, equilibrated once when ill-conditioned.
/// See the module documentation.
#[derive(Clone)]
pub struct ScaledProblem {
    m: usize,
    n: usize,
    scaling: Option<Scaling>,
    original: SparseCols,
    /// The equilibrated matrix; `None` when the matrix is well-conditioned (solves
    /// then run on `original`, and the simplex's own audit is in original units).
    scaled: Option<SparseCols>,
    c: Vec<f64>,
    b: Vec<f64>,
    c_s: Vec<f64>,
    b_s: Vec<f64>,
}

impl ScaledProblem {
    /// Equilibrate `original` (an `m × n` CSC) when its dynamic range warrants it
    /// ([`Scaling::from_sparse`]); otherwise keep it as is.
    pub fn new(original: SparseCols, m: usize, n: usize, c: &[f64], b: &[f64]) -> Self {
        let scaling = Scaling::from_sparse(&original, m, n);
        let (scaled, c_s, b_s) = match &scaling {
            Some(s) => {
                let mut a = original.clone();
                s.scale_cols(&mut a);
                (Some(a), s.scale_c(c), s.scale_b(b))
            }
            None => (None, Vec::new(), Vec::new()),
        };
        ScaledProblem {
            m,
            n,
            scaling,
            original,
            scaled,
            c: c.to_vec(),
            b: b.to_vec(),
            c_s,
            b_s,
        }
    }

    /// Replace the objective (length `n`). The equilibration depends on the matrix
    /// alone, so it is kept.
    pub fn set_c(&mut self, c: &[f64]) {
        assert_eq!(c.len(), self.n, "ScaledProblem::set_c: wrong length");
        self.c.copy_from_slice(c);
        if let Some(s) = &self.scaling {
            self.c_s = s.scale_c(c);
        }
    }

    /// Append the columns of `more` with zero cost (#2793). Returns `true` when the
    /// solve-space data of the existing columns is unchanged, so a basis factorized from
    /// them is still factorized. `false`: the grown matrix now warrants an equilibration
    /// this problem did not have, and everything was rescaled.
    pub fn append_cols(&mut self, more: &SparseCols) -> bool {
        let k = more.ncols();
        self.original.append(more);
        self.n += k;
        self.c.resize(self.n, 0.0);
        if let (Some(s), Some(a)) = (&mut self.scaling, &mut self.scaled) {
            let mut fresh = more.clone();
            s.append_cols(&mut fresh);
            a.append(&fresh);
            self.c_s.resize(self.n, 0.0);
            return true;
        }
        if !Scaling::wanted(self.original.value_range()) {
            return true;
        }
        let empty = SparseCols::from_csc(vec![0], Vec::new(), Vec::new());
        let original = std::mem::replace(&mut self.original, empty);
        *self = ScaledProblem::new(original, self.m, self.n, &self.c, &self.b);
        false
    }

    /// The equilibration, or `None` when solves run on the original data.
    pub fn scaling(&self) -> Option<&Scaling> {
        self.scaling.as_ref()
    }

    /// The matrix solves run on (scaled when [`Self::scaling`] is `Some`).
    pub fn solve_matrix(&self) -> &SparseCols {
        self.scaled.as_ref().unwrap_or(&self.original)
    }

    /// The original, unscaled matrix.
    pub fn original_matrix(&self) -> &SparseCols {
        &self.original
    }

    /// Solve-space objective (scaled when [`Self::scaling`] is `Some`).
    pub fn solve_c(&self) -> &[f64] {
        if self.scaling.is_some() {
            &self.c_s
        } else {
            &self.c
        }
    }

    /// Solve-space rhs (scaled when [`Self::scaling`] is `Some`).
    pub fn solve_b(&self) -> &[f64] {
        if self.scaling.is_some() {
            &self.b_s
        } else {
            &self.b
        }
    }

    /// Solve-space copies of ORIGINAL bounds `l`, `u` (infinite sides preserved).
    pub fn solve_bounds(&self, l: &[f64], u: &[f64]) -> (Vec<f64>, Vec<f64>) {
        match &self.scaling {
            Some(s) => (s.scale_lower(l), s.scale_upper(u)),
            None => (l.to_vec(), u.to_vec()),
        }
    }

    /// Warm re-solve from `start` over ORIGINAL bounds `l`, `u` (dual simplex, cold
    /// fallback on any difficulty). The result is in solve coordinates and verified
    /// ([`Self::verify`]).
    pub fn solve_warm(
        &self,
        l: &[f64],
        u: &[f64],
        start: &Basis,
        opts: &SimplexOptions,
    ) -> LpSolve {
        let (sl, su) = self.solve_bounds(l, u);
        let view = self.view(self.solve_c(), &sl, &su);
        let sol = solve_lp_warm_scaled_csc(&view, self.solve_b(), start, opts, self.solve_matrix());
        let sol = self.recover_numerical(sol, l, u, Some(start), opts);
        self.verify(sol, l, u, Some(start), opts)
    }

    /// Cold solve over ORIGINAL bounds `l`, `u`. The result is in solve coordinates
    /// and verified ([`Self::verify`]).
    pub fn solve_cold(&self, l: &[f64], u: &[f64], opts: &SimplexOptions) -> LpSolve {
        let (sl, su) = self.solve_bounds(l, u);
        let sol = solve_lp_cols(
            self.solve_matrix().clone(),
            self.m,
            self.n,
            self.solve_c(),
            &sl,
            &su,
            self.solve_b(),
            opts,
        );
        let sol = self.recover_numerical(sol, l, u, None, opts);
        self.verify(sol, l, u, None, opts)
    }

    /// #2163: the #649 recovery the other auto-scaling entry points already apply
    /// ([`super::solve_lp_warm_csc`] and friends), which this type did not. Pow2
    /// geometric-mean equilibration is a heuristic, and on some LPs it is
    /// counterproductive: on trained ReLU big-M MILPs (hidden weights from ~1e-8 to
    /// ~10) it sets column factors up to 2^16. That squeezes the scaled box widths to a
    /// median of ~4e-3 and a minimum of ~8e-6, and the scaled solve ends `Numerical`:
    /// a phase-1 residual whose Farkas ray does not verify, or a basic column outside
    /// its box at the audit. The UNSCALED solve of the same LP decides it, matching
    /// HiGHS. On network A of #2163 that held for 203 of the 207 node LPs the driver
    /// handed back undecided (197 optimal, 6 infeasible, as HiGHS says), and those
    /// undecided nodes are what drained the tree into `unresolved_floor`.
    ///
    /// So when a scaled solve returns `Numerical`, re-solve on the original data
    /// (warm from the same start when there is one, else cold) and, if that decides
    /// the LP, return it mapped into solve coordinates exactly as
    /// [`Self::verify`]'s retry is. Sound: the unscaled solve carries its own
    /// feasibility audit in original units, so a returned `Optimal` / `Infeasible` /
    /// `Unbounded` is genuine (and a returned `Optimal` still goes through
    /// [`Self::verify`], a no-op on an unscaled-space point that passed it); a retry
    /// that decides nothing leaves the original `Numerical` untouched. It can only
    /// recover a verdict scaling lost, never change one scaling reached.
    ///
    /// `IterLimit` is deliberately NOT retried: it is a budget verdict (strong
    /// branching and the driver's pivot-bounded warm root solve impose it on
    /// purpose), so re-running the same budget on the other matrix would double a
    /// cost the caller chose to cap.
    fn retry_numerical_unscaled(
        &self,
        sol: LpSolve,
        l: &[f64],
        u: &[f64],
        start: Option<&Basis>,
        opts: &SimplexOptions,
    ) -> LpSolve {
        let Some(s) = &self.scaling else {
            return sol;
        };
        if sol.status != LpStatus::Numerical {
            return sol;
        }
        crate::profile::incr(crate::profile::Ctr::ScaledNumericalUnscaledRetry);
        let view = self.view(&self.c, l, u);
        let mut alt = match start {
            Some(basis) => solve_lp_warm_scaled_csc(&view, &self.b, basis, opts, &self.original),
            None => solve_lp_cols(
                self.original.clone(),
                self.m,
                self.n,
                &self.c,
                l,
                u,
                &self.b,
                opts,
            ),
        };
        if !self.decided_on_original(&alt, l, u) {
            return sol;
        }
        crate::profile::incr(crate::profile::Ctr::ScaledNumericalUnscaledRetryDecided);
        // Into solve coordinates, as every other result of this problem is. Exact:
        // power-of-two factors.
        s.scale_x(&mut alt.x);
        s.scale_dual(&mut alt.dual);
        s.scale_ray(&mut alt.ray);
        alt
    }

    /// Whether a re-solve `alt` on the ORIGINAL data (original coordinates) decided
    /// the LP: `Infeasible` / `Unbounded` (their certificates are checked by the
    /// caller, as for any solve), or an `Optimal` whose point passes the original-LP
    /// audit. The audit is needed because a warm re-solve runs the dual
    /// re-optimize, which audits nothing (the #1287 retraction in `dual.rs`); a
    /// cold re-solve's own audit already passed, so for it this is a re-check.
    fn decided_on_original(&self, alt: &LpSolve, l: &[f64], u: &[f64]) -> bool {
        match alt.status {
            LpStatus::Optimal => {
                point_passes_original_audit(&alt.x, &self.original, self.m, self.n, &self.b, l, u)
            }
            LpStatus::Infeasible | LpStatus::Unbounded => true,
            LpStatus::Numerical | LpStatus::IterLimit => false,
        }
    }

    /// #2163: everything this problem does with a `Numerical` solve, in order. The
    /// #649 unscaled retry first ([`Self::retry_numerical_unscaled`]); if the LP is
    /// still undecided, the logical-basis dual solve ([`Self::logical_basis_dual`]).
    /// Each stage runs only when every stage before it failed to decide, so an LP
    /// the solver already decides takes exactly the path it took before.
    fn recover_numerical(
        &self,
        sol: LpSolve,
        l: &[f64],
        u: &[f64],
        start: Option<&Basis>,
        opts: &SimplexOptions,
    ) -> LpSolve {
        let sol = self.retry_numerical_unscaled(sol, l, u, start, opts);
        if sol.status != LpStatus::Numerical {
            return sol;
        }
        match self.logical_basis_dual(l, u, opts) {
            Some(mut alt) => {
                if let Some(s) = &self.scaling {
                    s.scale_x(&mut alt.x);
                    s.scale_dual(&mut alt.dual);
                    s.scale_ray(&mut alt.ray);
                }
                alt
            }
            None => sol,
        }
    }

    /// #2163: solve the ORIGINAL LP with the dual simplex from an all-logical basis,
    /// the way HiGHS starts: every row gets a logical column, `A x - s = 0` with
    /// `s` fixed at `[b, b]`, so a basis of logicals always exists, and it is dual
    /// feasible once each structural column sits at the bound its cost sign wants.
    ///
    /// Why a third stage: on trained ReLU big-M MILPs with Anderson cut rows
    /// (entries ~6e-8..1.4e3, equality rows with no logical of their own), the
    /// primal cold solve -- scaled or not -- stops at a basis the final audit
    /// refuses (28 of 43 captured node LPs with a basic column off its box, 16 with
    /// a row residual), with phase-1 artificials still basic, so no full basis is
    /// left to warm-start from. From the logical basis the dual simplex decided all
    /// 43, each audit-clean in original units (worst 5e-10) and matching HiGHS;
    /// on the 207 plain big-M node LPs of #2163's network A it decided all 207
    /// (201 optimal matching HiGHS, 6 infeasible as HiGHS says), including the 4
    /// the unscaled retry could not.
    ///
    /// Accepted only with a certificate checked HERE, because the warm dual path
    /// runs no feasibility audit of its own (the #1287 retraction in `dual.rs`):
    /// an `Optimal` whose point passes the original-LP audit, or an `Infeasible`
    /// whose ray verifies as a Farkas certificate of the original LP. The rows of
    /// the augmented LP are the original rows, and the logical columns contribute
    /// exactly `bᵀy` to the Farkas bound, so the ray is a ray of the original LP
    /// unchanged. Anything else is `None` and the caller keeps its `Numerical`.
    ///
    /// Returns ORIGINAL coordinates: `x` and the basis restricted to the
    /// structural columns (a basic logical has no structural counterpart, so the
    /// basis can come back short; warm starts already refuse a short basis and
    /// solve cold), row duals and ray over the original rows.
    fn logical_basis_dual(&self, l: &[f64], u: &[f64], opts: &SimplexOptions) -> Option<LpSolve> {
        logical_basis_dual_csc(&self.original, self.m, self.n, &self.c, l, u, &self.b, opts)
    }

    /// The choke point: check a solve-space result `sol` of this problem over
    /// ORIGINAL bounds `l`, `u` against the original data. Returns `sol` unchanged
    /// unless it is an `Optimal` of a scaled solve whose unscaled point fails the
    /// original-space audit; then the LP is re-solved on the original data (warm
    /// from `start` when given, else cold) and a decided retry is returned in solve
    /// coordinates, or the verdict becomes `Numerical` with no certificate.
    ///
    /// For a caller that runs its own solve on [`Self::solve_matrix`] (e.g. a
    /// prepared dual re-optimization); [`Self::solve_warm`] / [`Self::solve_cold`]
    /// call it already.
    pub fn verify(
        &self,
        sol: LpSolve,
        l: &[f64],
        u: &[f64],
        start: Option<&Basis>,
        opts: &SimplexOptions,
    ) -> LpSolve {
        // Unscaled: the simplex's own final audit already ran in original units.
        let Some(s) = &self.scaling else {
            return sol;
        };
        if sol.status != LpStatus::Optimal {
            return sol;
        }
        let mut x = sol.x.clone();
        s.unscale_x(&mut x);
        if !point_fails_original_audit(&x, &self.original, self.m, self.n, &self.b, l, u) {
            return sol;
        }
        let view = self.view(&self.c, l, u);
        let mut alt = match start {
            Some(basis) => solve_lp_warm_scaled_csc(&view, &self.b, basis, opts, &self.original),
            None => solve_lp_cols(
                self.original.clone(),
                self.m,
                self.n,
                &self.c,
                l,
                u,
                &self.b,
                opts,
            ),
        };
        if !(self.decided_on_original(&alt, l, u) && retry_decided(&alt)) {
            // #2163: before refusing, the logical-basis dual solve. Measured: on 4 of
            // the 43 cut-augmented node LPs of #2163 the scaled solve returned a false
            // `Optimal`, this re-solve decided nothing, and the LP came back
            // `Numerical`; the logical-basis dual decides all 4 (matching HiGHS).
            return match self.logical_basis_dual(l, u, opts) {
                Some(mut alt) => {
                    s.scale_x(&mut alt.x);
                    s.scale_dual(&mut alt.dual);
                    s.scale_ray(&mut alt.ray);
                    alt
                }
                None => downgrade_false_optimal(sol),
            };
        }
        // The retry ran on the original data; express it in solve coordinates, as
        // every other result of this problem is. Exact: power-of-two factors.
        s.scale_x(&mut alt.x);
        s.scale_dual(&mut alt.dual);
        s.scale_ray(&mut alt.ray);
        alt
    }

    fn view<'a>(&'a self, c: &'a [f64], l: &'a [f64], u: &'a [f64]) -> LpView<'a> {
        LpView {
            a: &[], // the CSC solvers read the matrix from their CSC argument
            m: self.m,
            n: self.n,
            c,
            l,
            u,
        }
    }
}

/// [`ScaledProblem::logical_basis_dual`] on any CSC LP `A x = b, l <= x <= u` (#2163;
/// the engine's last-resort stage since #2212). Same contract: ORIGINAL coordinates,
/// accepted only with a certificate checked here, `None` otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn logical_basis_dual_csc(
    original: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    const INF: f64 = 1e20;
    let mut col_status = Vec::with_capacity(n + m);
    for j in 0..n {
        let lo = l[j] > -INF;
        let hi = u[j] < INF;
        let c = c[j];
        col_status.push(if c >= 0.0 && lo {
            AT_LOWER
        } else if c <= 0.0 && hi {
            AT_UPPER
        } else {
            // No bound on the side the cost needs: the logical basis is not dual
            // feasible and this stage does not apply.
            return None;
        });
    }
    col_status.extend(std::iter::repeat_n(BASIC, m));
    crate::profile::incr(crate::profile::Ctr::LogicalBasisDualAttempts);
    let (cp, ri, vals) = original.raw();
    let mut col_ptr = cp.to_vec();
    let mut row_idx = ri.to_vec();
    let mut vv = vals.to_vec();
    for i in 0..m {
        row_idx.push(i);
        vv.push(-1.0);
        col_ptr.push(row_idx.len());
    }
    let aug = SparseCols::from_csc(col_ptr, row_idx, vv);
    let mut c_a = c.to_vec();
    c_a.resize(n + m, 0.0);
    let mut l_a = l.to_vec();
    l_a.extend_from_slice(b);
    let mut u_a = u.to_vec();
    u_a.extend_from_slice(b);
    let b_a = vec![0.0; m];
    let start = Basis {
        dse: None,
        col_status,
        basic_vars: (n..n + m).collect(),
    };
    let view = LpView {
        a: &[],
        m,
        n: n + m,
        c: &c_a,
        l: &l_a,
        u: &u_a,
    };
    let w = solve_lp_warm_scaled_csc(&view, &b_a, &start, opts, &aug);
    let x: Vec<f64> = w.x.iter().take(n).copied().collect();
    let accepted = match w.status {
        LpStatus::Optimal => {
            // Primal point AND value, both on the original data: the rescue turns a
            // `Numerical` into `Optimal` for every caller of the generic LP entry
            // points, some of which read `obj` as a bound without NS verification,
            // so the inner solve's own dual claim is not taken on faith (PR #2196
            // review, item 2).
            let obj_x: f64 = x.iter().zip(c).map(|(xj, cj)| xj * cj).sum();
            w.dual.len() == m
                && point_passes_original_audit(&x, original, m, n, b, l, u)
                && super::primal::dual_value_certifies_cols(
                    &w.dual, original, n, m, c, b, l, u, obj_x, 1e-6,
                )
        }
        LpStatus::Infeasible => {
            farkas_ray_certifies_cols(opts.deadline, &w.dual, original, n, m, b, l, u)
        }
        _ => false,
    };
    if !accepted {
        return None;
    }
    crate::profile::incr(crate::profile::Ctr::LogicalBasisDualDecided);
    let basis = Basis {
        dse: None,
        col_status: w.basis.col_status.iter().take(n).copied().collect(),
        basic_vars: w
            .basis
            .basic_vars
            .iter()
            .copied()
            .filter(|&j| j < n)
            .collect(),
    };
    let obj = if w.status == LpStatus::Optimal {
        x.iter().zip(c).map(|(xj, cj)| xj * cj).sum()
    } else {
        w.obj
    };
    Some(LpSolve {
        status: w.status,
        x,
        obj,
        basis,
        iters: w.iters,
        dual: w.dual,
        ray: w.ray,
        obj_bound_exit: w.obj_bound_exit,
    })
}

// `cold_dual_csc` solves that equilibrated the LP, on this thread (tests run one per
// thread, so the count is the test's own).
#[cfg(test)]
thread_local! {
    static COLD_DUAL_SCALED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A cold LP solve by the dual simplex from HiGHS's start, the slack/logical basis
/// (`HEkk` builds every cold solve on the logical basis; `HEkkDual::solve`). Each row's
/// basic column is a zero-cost singleton of it (a slack) when one exists; a row with
/// none (an equality) gets a logical column `e_i` fixed at `[0, 0]`, which the dual
/// simplex expels. Every other column is nonbasic at the bound its cost prefers, or at
/// its finite bound (free: at 0) when that side is infinite, a dual infeasibility that
/// `opts.dual_phase1` removes as HiGHS's dual phase 1 does.
///
/// Why: the cold primal from the slack basis runs phase 1 and then degenerate phase-2
/// pivots on LPs where the dual walks straight to the optimum (the pure-LP route on
/// the Rust engine, `DISCOPT_LP_STD_COLD_DUAL`).
///
/// Accepted with the standing of any warm dual solve of the engine: an `Optimal`
/// verdict whose point passes the original rows and bounds, a Farkas ray verified
/// on the original data, or an `Unbounded` verdict whose primal ray certifies on the
/// original data ([`primal_ray_certifies_cols`], #2747); `None` otherwise (a stall,
/// an iteration limit, an unverified ray), and the caller runs its old route. Not the value certificate
/// [`logical_basis_dual_csc`] adds (`dual_value_certifies_cols`): that one makes any
/// reduced-cost infeasibility above rounding on an open side `-inf`, and a simplex
/// optimum is dual feasible to its tolerance, not exactly; measured on mkc1's LP
/// relaxation, the dual reached the primal route's optimum (-611.85) and failed it.
/// The returned basis is the solve's own when no logical ended basic, else empty (no
/// usable warm start).
#[allow(clippy::too_many_arguments)]
pub fn cold_dual_csc(
    original: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    let (sol, accepted) = cold_dual_csc_unchecked(original, m, n, c, l, u, b, opts);
    accepted.then_some(sol)
}

/// [`cold_dual_csc`] that returns its solve whether or not it passed the audit, with
/// the verdict (`true`: an `Optimal` point that passes the original-data audit, or an
/// `Infeasible` whose ray certifies on the original data). For a caller that decides
/// an unaccepted result itself: #2722's LP presolve route maps a reduced LP's Farkas
/// candidate back to the LP it came from and certifies it there, so the candidate is
/// wanted even when it does not certify on the reduced LP. Anything returned with
/// `false` is a candidate, never an answer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cold_dual_csc_unchecked(
    original: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> (LpSolve, bool) {
    const INF: f64 = 1e20;
    crate::profile::incr(crate::profile::Ctr::ColdDualAttempts);
    // A zero-cost singleton per row, first come.
    let mut row_basic: Vec<usize> = vec![usize::MAX; m];
    for (j, &cj) in c.iter().enumerate().take(n) {
        if cj != 0.0 {
            continue;
        }
        let (rows, vals) = original.col(j);
        if rows.len() == 1 && vals[0] != 0.0 && row_basic[rows[0]] == usize::MAX {
            row_basic[rows[0]] = j;
        }
    }
    let (cp, ri, vals) = original.raw();
    let mut col_ptr = cp.to_vec();
    let mut row_idx = ri.to_vec();
    let mut vv = vals.to_vec();
    let mut n_a = n;
    for (i, rb) in row_basic.iter_mut().enumerate() {
        if *rb == usize::MAX {
            row_idx.push(i);
            vv.push(1.0);
            col_ptr.push(row_idx.len());
            *rb = n_a;
            n_a += 1;
        }
    }
    let mut col_status = Vec::with_capacity(n_a);
    for j in 0..n {
        let lo = l[j] > -INF;
        let hi = u[j] < INF;
        // The side the cost prefers when it is finite (dual feasible); otherwise any
        // finite side, upper first. A free column is `AT_LOWER`, the engine's "free,
        // sits at 0".
        col_status.push(if c[j] >= 0.0 && lo {
            AT_LOWER
        } else if hi {
            AT_UPPER
        } else {
            AT_LOWER
        });
    }
    col_status.resize(n_a, AT_LOWER);
    for &j in &row_basic {
        col_status[j] = BASIC;
    }
    let mut aug = SparseCols::from_csc(col_ptr, row_idx, vv);
    let mut c_a = c.to_vec();
    c_a.resize(n_a, 0.0);
    let mut l_a = l.to_vec();
    l_a.resize(n_a, 0.0);
    let mut u_a = u.to_vec();
    u_a.resize(n_a, 0.0);
    let start = Basis {
        dse: None,
        col_status,
        basic_vars: row_basic,
    };
    // `solve_lp_warm_scaled_csc` expects an equilibrated LP (its caller owns the
    // scaling), so equilibrate here as every other cold entry point does. Without
    // it neos-799711 (entries 5.8e-4..1e8) ran the dual on raw data: 50,000 pivots,
    // a lost factorization, nothing decided. Power-of-two factors, so the mapping
    // back below is exact and the audits run in original units.
    let scaling = Scaling::from_sparse(&aug, m, n_a);
    let mut b_s = b.to_vec();
    if let Some(s) = &scaling {
        #[cfg(test)]
        COLD_DUAL_SCALED.with(|k| k.set(k.get() + 1));
        s.scale_cols(&mut aug);
        c_a = s.scale_c(&c_a);
        b_s = s.scale_b(b);
        l_a = s.scale_lower(&l_a);
        u_a = s.scale_upper(&u_a);
    }
    let view = LpView {
        a: &[],
        m,
        n: n_a,
        c: &c_a,
        l: &l_a,
        u: &u_a,
    };
    let mut w = solve_lp_warm_scaled_csc(&view, &b_s, &start, opts, &aug);
    if let Some(s) = &scaling {
        s.unscale_x(&mut w.x);
        s.unscale_dual(&mut w.dual);
        s.unscale_ray(&mut w.ray);
    }
    let x: Vec<f64> = w.x.iter().take(n).copied().collect();
    let accepted = match w.status {
        LpStatus::Optimal => {
            w.dual.len() == m && point_passes_original_audit(&x, original, m, n, b, l, u)
        }
        LpStatus::Infeasible => {
            farkas_ray_certifies_cols(opts.deadline, &w.dual, original, n, m, b, l, u)
        }
        // #2747: the dual's fallback (the primal from this start) can end with a ray
        // it certified on the equilibrated LP. Re-certified here on the original
        // columns, bounds and cost; a logical column (fixed at [0, 0]) may not move.
        // Refusing it made the binding re-solve the whole LP by the cold primal only
        // to reach the same verdict (gas11: 9.5 ms of a 25 ms solve).
        LpStatus::Unbounded => {
            let ok = w.ray.len() == n_a
                && w.ray[n..].iter().all(|&v| v == 0.0)
                && primal_ray_certifies_cols(&mut w.ray[..n], original, m, n, c, l, u, opts.tol);
            if ok {
                crate::profile::incr(crate::profile::Ctr::ColdDualUnboundedKept);
                w.ray.truncate(n);
            }
            ok
        }
        _ => false,
    };
    if accepted {
        crate::profile::incr(crate::profile::Ctr::ColdDualDecided);
    }
    let complete = w.basis.basic_vars.iter().all(|&j| j < n);
    let basis = if complete {
        Basis {
            dse: None,
            col_status: w.basis.col_status.iter().take(n).copied().collect(),
            basic_vars: w.basis.basic_vars.clone(),
        }
    } else {
        Basis {
            dse: None,
            col_status: Vec::new(),
            basic_vars: Vec::new(),
        }
    };
    let obj = if w.status == LpStatus::Optimal {
        x.iter().zip(c).map(|(xj, cj)| xj * cj).sum()
    } else {
        w.obj
    };
    (
        LpSolve {
            status: w.status,
            x,
            obj,
            basis,
            iters: w.iters,
            dual: w.dual,
            ray: w.ray,
            obj_bound_exit: w.obj_bound_exit,
        },
        accepted,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::simplex::{
        solve_lp, solve_lp_batch, solve_lp_cols_scaled, solve_lp_warm, solve_lp_warm_csc,
        LpInstance,
    };

    const INF: f64 = 1e20;
    /// `cold_dual_csc` against the cold primal on LPs that exercise its start: an
    /// equality row with no slack (a logical is added and must be expelled), a free
    /// column with a cost (dual infeasible at the start: dual phase 1), a column whose
    /// preferred side is infinite, and an infeasible LP (a Farkas ray, verified).
    /// `cold_dual_csc` equilibrates before the dual runs (neos-799711, entries
    /// 5.8e-4..1e8, ran the dual unscaled until it lost its factorization; the cold
    /// primal fallback then took 338 s). On this toy the unscaled route still lands
    /// on the optimum by another path, so the counter is what tells them apart. One row,
    /// `1e-10 x + s = 1e-10`, `0 <= x <= 1e6`, `s >= 0`, minimize `-x`: from the slack
    /// basis `x` starts at 1e6 (row violation 1e-4), the row leaves, and its only
    /// other entry (1e-10) is below the ratio test's pivot threshold unless the LP is
    /// scaled. The optimum is
    /// `x = 1`, objective -1, and the row dual maps back to original units.
    #[test]
    fn cold_dual_equilibrates_a_badly_scaled_lp() {
        let opts = SimplexOptions {
            dual_phase1: true,
            ..SimplexOptions::default()
        };
        let sp = SparseCols::from_dense(&[1e-10, 1.0], 1, 2);
        let (c, l, u, b) = ([-1.0, 0.0], [0.0, 0.0], [1e6, 1e20], [1e-10]);
        let before = COLD_DUAL_SCALED.with(|k| k.get());
        let d = cold_dual_csc(&sp, 1, 2, &c, &l, &u, &b, &opts).expect("the cold dual decides it");
        assert_eq!(
            COLD_DUAL_SCALED.with(|k| k.get()),
            before + 1,
            "the LP was not equilibrated"
        );
        assert_eq!(d.status, LpStatus::Optimal);
        assert!((d.x[0] - 1.0).abs() <= 1e-9, "x = {:?}", d.x);
        assert!((d.obj + 1.0).abs() <= 1e-9, "obj = {}", d.obj);
        // Reduced cost of x: c_x - a_x y = -1 - 1e-10 y = 0 at x = 1 (interior of its
        // box), so y = -1e10 in original units.
        assert!(
            (d.dual[0] / -1e10 - 1.0).abs() <= 1e-9,
            "dual = {:?}",
            d.dual
        );
    }

    #[test]
    fn cold_dual_matches_the_cold_primal_and_handles_logicals_and_free_columns() {
        let opts = SimplexOptions {
            dual_phase1: true,
            ..SimplexOptions::default()
        };
        // Columns: x0 >= 0, x1 free, x2 in [0, inf) with c < 0 (preferred side +inf),
        // s3 slack of row 1. Row 0 (equality, no slack): x0 + 2 x1 + x2 = 4.
        // Row 1: x0 - x1 + x2 + s3 = 3, s3 >= 0. Row 2 (equality): x1 - x2 = -1.
        let (m, n) = (3, 4);
        let dense = vec![
            1.0, 2.0, 1.0, 0.0, //
            1.0, -1.0, 1.0, 1.0, //
            0.0, 1.0, -1.0, 0.0,
        ];
        let sp = SparseCols::from_dense(&dense, m, n);
        let c = vec![1.0, 1.0, -1.0, 0.0];
        let l = vec![0.0, -INF, 0.0, 0.0];
        let u = vec![INF, INF, INF, INF];
        let b = vec![4.0, 3.0, -1.0];
        let p = solve_lp_cols_scaled(sp.clone(), m, n, &c, &l, &u, &b, &opts);
        assert_eq!(p.status, LpStatus::Optimal);
        let d = cold_dual_csc(&sp, m, n, &c, &l, &u, &b, &opts).expect("dual decided");
        assert_eq!(d.status, LpStatus::Optimal);
        assert!(
            (d.obj - p.obj).abs() <= 1e-9 * (1.0 + p.obj.abs()),
            "dual {} vs primal {}",
            d.obj,
            p.obj
        );
        assert_eq!(d.x.len(), n);
        assert!(point_passes_original_audit(&d.x, &sp, m, n, &b, &l, &u));
        // Infeasible: x0 + x1 = -1 with both >= 0.
        let sp2 = SparseCols::from_dense(&[1.0, 1.0], 1, 2);
        let z = vec![0.0, 0.0];
        let inf2 = vec![INF, INF];
        let d2 = cold_dual_csc(&sp2, 1, 2, &[1.0, 1.0], &z, &inf2, &[-1.0], &opts);
        assert_eq!(d2.expect("dual decided").status, LpStatus::Infeasible);
        let p2 = solve_lp_cols_scaled(sp2, 1, 2, &[1.0, 1.0], &z, &inf2, &[-1.0], &opts);
        assert_eq!(p2.status, LpStatus::Infeasible);
    }

    /// #2747: an unbounded LP the dual cannot decide (a free column keeps a dual
    /// infeasibility through dual phase 1) is decided by the primal fallback from
    /// the start, and `cold_dual_csc` keeps that verdict once its ray certifies on
    /// the original data. It used to return `None`, and the pure-LP binding re-solved
    /// the whole LP by the cold primal to reach the same `Unbounded` (gas11).
    /// Columns: x0 >= 0, x1 free, s2 >= 0 (row slack); x1 - x0 + s2 = 1; min -x1.
    /// Unbounded along (1, 1, 0).
    #[test]
    fn cold_dual_keeps_a_certified_unbounded_verdict() {
        let opts = SimplexOptions {
            dual_phase1: true,
            ..SimplexOptions::default()
        };
        let sp = SparseCols::from_dense(&[-1.0, 1.0, 1.0], 1, 3);
        let c = [0.0, -1.0, 0.0];
        let l = [0.0, -INF, 0.0];
        let u = [INF, INF, INF];
        let b = [1.0];
        let d = cold_dual_csc(&sp, 1, 3, &c, &l, &u, &b, &opts).expect("the verdict is kept");
        assert_eq!(d.status, LpStatus::Unbounded);
        assert_eq!(d.ray.len(), 3, "the ray is over the original columns");
        let ad = -d.ray[0] + d.ray[1] + d.ray[2];
        let cd = -d.ray[1];
        assert!(ad.abs() <= 1e-12, "A d = {ad}, ray {:?}", d.ray);
        assert!(cd < 0.0, "c d = {cd}");
        assert!(
            d.ray[0] >= 0.0 && d.ray[2] >= 0.0,
            "ray leaves the box: {:?}",
            d.ray
        );
        let mut ray = d.ray.clone();
        assert!(super::super::primal::primal_ray_certifies_cols(
            &mut ray, &sp, 1, 3, &c, &l, &u, opts.tol
        ));
    }

    const FIXTURE: &str = include_str!("testdata/adhya1stp_tiny_coef_false_optimal_lp.json");

    struct Lp {
        m: usize,
        n: usize,
        sp: SparseCols,
        c: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
        b: Vec<f64>,
    }

    /// The fixture's LP and its captured basis (the flat-JSON format of
    /// `dual.rs`'s `parse_stall_fixture`).
    fn fixture() -> (Lp, Basis) {
        fixture_from(FIXTURE)
    }

    /// [`fixture`] for any captured LP in the same flat-JSON format.
    fn fixture_from(json: &str) -> (Lp, Basis) {
        fn field<'a>(json: &'a str, key: &str) -> &'a str {
            let k = format!("\"{key}\":");
            &json[json.find(&k).expect("key present") + k.len()..]
        }
        fn scalar(json: &str, key: &str) -> usize {
            let s = field(json, key);
            s[..s.find([',', '}']).unwrap()].trim().parse().unwrap()
        }
        fn arr(json: &str, key: &str) -> Vec<f64> {
            let s = field(json, key);
            let open = s.find('[').unwrap() + 1;
            let close = s[open..].find(']').unwrap() + open;
            s[open..close]
                .split(',')
                .filter(|t| !t.trim().is_empty())
                .map(|t| t.trim().parse().unwrap())
                .collect()
        }
        let us = |k: &str| {
            arr(json, k)
                .into_iter()
                .map(|v| v as usize)
                .collect::<Vec<_>>()
        };
        let lp = Lp {
            m: scalar(json, "m"),
            n: scalar(json, "n"),
            sp: SparseCols::from_csc(us("col_ptr"), us("row_idx"), arr(json, "vals")),
            c: arr(json, "c"),
            l: arr(json, "l"),
            u: arr(json, "u"),
            b: arr(json, "b"),
        };
        let basis = Basis {
            dse: None,
            col_status: arr(json, "col_status")
                .into_iter()
                .map(|v| v as i8)
                .collect(),
            basic_vars: us("basic_vars"),
        };
        (lp, basis)
    }

    /// Max relative violation of `l <= x <= u` and `A x = b` in ORIGINAL units.
    fn original_violation(lp: &Lp, x: &[f64]) -> f64 {
        let mut worst = 0.0f64;
        for j in 0..lp.n {
            if lp.l[j] > -INF {
                worst = worst.max((lp.l[j] - x[j]) / (1.0 + lp.l[j].abs()));
            }
            if lp.u[j] < INF {
                worst = worst.max((x[j] - lp.u[j]) / (1.0 + lp.u[j].abs()));
            }
        }
        let mut ax = vec![0.0; lp.m];
        for j in 0..lp.n {
            let (rows, vals) = lp.sp.col(j);
            for (&i, &a) in rows.iter().zip(vals) {
                ax[i] += a * x[j];
            }
        }
        (0..lp.m).fold(worst, |w, i| {
            w.max((ax[i] - lp.b[i]).abs() / (1.0 + lp.b[i].abs()))
        })
    }

    /// #2163 regression: two node LPs the Rust MILP engine handed back undecided on
    /// a trained 2-32-32-1 ReLU big-M MILP (network A of the issue), captured with
    /// the node's warm-start basis. Equilibration sets column factors up to 2^16 on
    /// this matrix (entries ~1.5e-8 .. ~12), and the solve on the scaled data ends
    /// `Numerical`, warm and cold (asserted first, so the fixtures provably still
    /// exercise the failure). HiGHS decides both: one optimal at
    /// -6.806923340932464, one infeasible. `ScaledProblem` must decide them too,
    /// through the unscaled retry, and with certificates that hold where the
    /// driver checks them (the point in original units; the Farkas ray in solve
    /// coordinates, where the driver verifies it).
    #[test]
    fn scaled_numerical_is_recovered_by_the_unscaled_retry_2163() {
        // #2894: with the primal's pivot refusal on the scaled solve no longer fails
        // (next test), so the retry is exercised under the old rule.
        super::super::primal::with_pivot_refusal(false, || {
            let opts = SimplexOptions::default();
            for (json, want_optimal) in [
                (
                    include_str!("testdata/relu_bigm_scaled_numerical_optimal_lp.json"),
                    true,
                ),
                (
                    include_str!("testdata/relu_bigm_scaled_numerical_infeasible_lp.json"),
                    false,
                ),
            ] {
                let (lp, basis) = fixture_from(json);
                let p = ScaledProblem::new(lp.sp.clone(), lp.m, lp.n, &lp.c, &lp.b);
                assert!(p.scaling().is_some(), "fixture must be equilibrated");
                let (sl, su) = p.solve_bounds(&lp.l, &lp.u);

                // Precondition: the scaled solves fail, warm and cold.
                let view = p.view(p.solve_c(), &sl, &su);
                let warm_scaled =
                    solve_lp_warm_scaled_csc(&view, p.solve_b(), &basis, &opts, p.solve_matrix());
                let cold_scaled = solve_lp_cols(
                    p.solve_matrix().clone(),
                    lp.m,
                    lp.n,
                    p.solve_c(),
                    &sl,
                    &su,
                    p.solve_b(),
                    &opts,
                );
                // Precondition on the optimal fixture: the scaled solves fail, warm and
                // cold. On the infeasible one they did too until primal pricing stopped
                // pricing fixed columns (`DISCOPT_LP_PRIMAL_SKIP_FIXED`); now they may
                // decide it, and a decision must be `Infeasible` with a verified ray.
                for (label, s) in [("warm", &warm_scaled), ("cold", &cold_scaled)] {
                    if want_optimal || s.status == LpStatus::Numerical {
                        assert_eq!(s.status, LpStatus::Numerical, "precondition ({label})");
                    } else {
                        assert_eq!(s.status, LpStatus::Infeasible, "scaled {label}");
                        assert!(
                            super::super::primal::farkas_ray_certifies_cols(
                                None,
                                &s.dual,
                                p.solve_matrix(),
                                lp.n,
                                lp.m,
                                p.solve_b(),
                                &sl,
                                &su,
                            ),
                            "scaled {label}: the ray must verify"
                        );
                    }
                }

                let warm = p.solve_warm(&lp.l, &lp.u, &basis, &opts);
                let cold = p.solve_cold(&lp.l, &lp.u, &opts);
                for (label, sol) in [("warm", warm), ("cold", cold)] {
                    if want_optimal {
                        assert_eq!(sol.status, LpStatus::Optimal, "{label}");
                        let hi = -6.806923340932464f64;
                        assert!(
                            (sol.obj - hi).abs() <= 1e-7 * (1.0 + hi.abs()),
                            "{label}: obj {} vs HiGHS {hi}",
                            sol.obj
                        );
                        let mut x = sol.x.clone();
                        p.scaling().unwrap().unscale_x(&mut x);
                        let viol = original_violation(&lp, &x);
                        assert!(viol <= 1e-6, "{label}: original violation {viol:e}");
                    } else {
                        assert_eq!(sol.status, LpStatus::Infeasible, "{label}");
                        assert!(
                            super::super::primal::farkas_ray_certifies_cols(
                                None,
                                &sol.dual,
                                p.solve_matrix(),
                                lp.n,
                                lp.m,
                                p.solve_b(),
                                &sl,
                                &su,
                            ),
                            "{label}: the ray must verify in solve coordinates"
                        );
                    }
                }
            }
        });
    }

    /// #2894: the optimal #2163 fixture ends `Numerical` on the scaled data under the
    /// old ratio-test rule. Refusing a pivot negligible against its own column solves
    /// it there, warm, at the HiGHS optimum.
    #[test]
    fn refusing_negligible_pivots_solves_the_scaled_2163_lp() {
        let (lp, basis) = fixture_from(include_str!(
            "testdata/relu_bigm_scaled_numerical_optimal_lp.json"
        ));
        let p = ScaledProblem::new(lp.sp.clone(), lp.m, lp.n, &lp.c, &lp.b);
        let (sl, su) = p.solve_bounds(&lp.l, &lp.u);
        let solve = |on| {
            super::super::primal::with_pivot_refusal(on, || {
                solve_lp_warm_scaled_csc(
                    &p.view(p.solve_c(), &sl, &su),
                    p.solve_b(),
                    &basis,
                    &SimplexOptions::default(),
                    p.solve_matrix(),
                )
            })
        };
        assert_eq!(solve(false).status, LpStatus::Numerical);
        let s = solve(true);
        assert_eq!(s.status, LpStatus::Optimal);
        assert!((s.obj + 6.806923340932464).abs() <= 1e-6, "obj {}", s.obj);
    }

    /// #2163 regression, cut-augmented class: two node LPs captured from the Rust
    /// MILP engine on #2163's network B with native Anderson cuts (#2164). Both end
    /// undecided on every pre-existing stage: the cold primal on the ORIGINAL data
    /// is `Numerical` (asserted first, so the fixtures still exercise the failure),
    /// and through `ScaledProblem` one reaches the logical stage from a scaled
    /// `Numerical`, the other from a scaled false `Optimal` that `verify` refuses.
    /// HiGHS solves both. The logical-basis dual stage must decide them, with a point
    /// that is feasible in original units and HiGHS's objective, and the counter
    /// proves that stage (not some other path) is what decided them.
    #[test]
    fn cut_augmented_numerical_is_decided_by_the_logical_basis_dual_2163() {
        let _guard = crate::profile::test_guard();
        crate::profile::set_enabled(true);
        crate::profile::reset();
        let opts = SimplexOptions::default();
        let mut checks = 0usize;
        for (json, highs) in [
            (
                include_str!("testdata/relu_anderson_cuts_numerical_lp.json"),
                -254.27360315225872f64,
            ),
            (
                include_str!("testdata/relu_anderson_cuts_false_optimal_lp.json"),
                22.36816528521379f64,
            ),
        ] {
            let (lp, basis) = fixture_from(json);
            let raw = solve_lp_cols(lp.sp.clone(), lp.m, lp.n, &lp.c, &lp.l, &lp.u, &lp.b, &opts);
            // The cold primal on the original data used to end `Numerical` on both.
            // Since primal pricing skips fixed columns (`DISCOPT_LP_PRIMAL_SKIP_FIXED`)
            // it decides both. A decision must be certified by the NS bound from its
            // own dual and feasible in original units. It agrees with HiGHS only to
            // HiGHS's precision: on the false-optimal fixture it returned 22.3681628005
            // with NS bound 22.3681627973 (gap 3.2e-9, violation 5e-10), while HiGHS
            // reported 22.3681652852, 2.5e-6 above that rigorous bound.
            if raw.status != LpStatus::Numerical {
                assert_eq!(raw.status, LpStatus::Optimal, "cold primal");
                let (cp, ri, va) = lp.sp.raw();
                let ns = super::super::refine::ns_safe_bound_csc(
                    &raw.dual, &lp.c, cp, ri, va, lp.m, lp.n, &lp.b, &lp.l, &lp.u,
                )
                .expect("cold primal: an NS bound from its dual");
                assert!(
                    raw.obj - ns <= 1e-7 * (1.0 + raw.obj.abs()),
                    "cold primal: obj {} not certified by NS {ns}",
                    raw.obj
                );
                assert!(
                    (raw.obj - highs).abs() <= 1e-6 * (1.0 + highs.abs()),
                    "cold primal: obj {} vs HiGHS {highs}",
                    raw.obj
                );
                assert!(original_violation(&lp, &raw.x) <= 1e-6, "cold primal point");
            }

            let p = ScaledProblem::new(lp.sp.clone(), lp.m, lp.n, &lp.c, &lp.b);
            let warm = p.solve_warm(&lp.l, &lp.u, &basis, &opts);
            let cold = p.solve_cold(&lp.l, &lp.u, &opts);
            for (label, sol) in [("warm", warm), ("cold", cold)] {
                assert_eq!(sol.status, LpStatus::Optimal, "{label}");
                // HiGHS agrees only to its own precision (see the cold primal note
                // above); the rigorous check is the NS bound from this solve's dual.
                assert!(
                    (sol.obj - highs).abs() <= 1e-6 * (1.0 + highs.abs()),
                    "{label}: obj {} vs HiGHS {highs}",
                    sol.obj
                );
                let mut x = sol.x.clone();
                let mut y = sol.dual.clone();
                if let Some(s) = p.scaling() {
                    s.unscale_x(&mut x);
                    s.unscale_dual(&mut y);
                }
                let (cp, ri, va) = lp.sp.raw();
                let ns = super::super::refine::ns_safe_bound_csc(
                    &y, &lp.c, cp, ri, va, lp.m, lp.n, &lp.b, &lp.l, &lp.u,
                )
                .expect("an NS bound from the solve's dual");
                assert!(
                    sol.obj - ns <= 1e-7 * (1.0 + sol.obj.abs()),
                    "{label}: obj {} not certified by NS {ns}",
                    sol.obj
                );
                let viol = original_violation(&lp, &x);
                assert!(viol <= 1e-6, "{label}: original violation {viol:e}");
                checks += 1;
            }
        }
        crate::profile::set_enabled(false);
        assert_eq!(checks, 4);
        // This used to also require `LogicalBasisDualDecided >= 4`. Since primal
        // pricing skips fixed columns the scaled and unscaled retries decide these
        // fixtures before the logical-basis dual is reached (counter 0), so the
        // test now pins the routed outcome only. The logical-basis dual itself is
        // pinned directly by
        // `logical_basis_dual_certificates_hold_on_the_original_lp_2163`.
    }

    /// #2163: the logical-basis dual on an infeasible LP returns `Infeasible` only
    /// with a ray that certifies the ORIGINAL LP empty (the augmented rows are the
    /// original rows), and on a feasible one an audited optimum matching HiGHS.
    #[test]
    fn logical_basis_dual_certificates_hold_on_the_original_lp_2163() {
        let opts = SimplexOptions::default();
        let (lp, _) = fixture_from(include_str!(
            "testdata/relu_bigm_scaled_numerical_infeasible_lp.json"
        ));
        let p = ScaledProblem::new(lp.sp.clone(), lp.m, lp.n, &lp.c, &lp.b);
        let inf = p
            .logical_basis_dual(&lp.l, &lp.u, &opts)
            .expect("decides the infeasible fixture");
        assert_eq!(inf.status, LpStatus::Infeasible);
        assert!(super::super::primal::farkas_ray_certifies_cols(
            None, &inf.dual, &lp.sp, lp.n, lp.m, &lp.b, &lp.l, &lp.u
        ));

        let (lp, _) = fixture_from(include_str!(
            "testdata/relu_bigm_scaled_numerical_optimal_lp.json"
        ));
        let p = ScaledProblem::new(lp.sp.clone(), lp.m, lp.n, &lp.c, &lp.b);
        let opt = p
            .logical_basis_dual(&lp.l, &lp.u, &opts)
            .expect("decides the optimal fixture");
        assert_eq!(opt.status, LpStatus::Optimal);
        let hi = -6.806923340932464f64;
        assert!(
            (opt.obj - hi).abs() <= 1e-7 * (1.0 + hi.abs()),
            "obj {}",
            opt.obj
        );
        assert!(original_violation(&lp, &opt.x) <= 1e-6);
        assert_eq!(opt.dual.len(), lp.m);
    }

    /// #1945 regression. The MILP driver's old recipe -- equilibrate once, solve the
    /// SCALED matrix with the core solvers, unscale `x` -- returns `Optimal` on this
    /// infeasible LP with column 0 off its bound by 0.0179 (asserted first, so the
    /// fixture provably still exercises the mechanism). Through `ScaledProblem` the
    /// same solves never report an `Optimal` that fails the original LP.
    #[test]
    fn scaled_problem_refuses_the_false_optimal_the_old_driver_recipe_returned() {
        let (lp, basis) = fixture();
        // Warm cost perturbation off: with it on, the perturbed warm solve proves
        // this LP infeasible by a certified Farkas ray before the false `Optimal`
        // forms (asserted at the end), so neither the old recipe's defect nor the
        // choke point's audit would be reached on the warm arm.
        // The 32-pivot refresh too: with refresh-at-refactor (graduated 2026-12-03) the
        // old recipe returns `Infeasible` (correct) instead of #1945's false `Optimal`,
        // so the fixture is pinned to the path it was captured on.
        let opts = SimplexOptions {
            dual_cost_perturb: 0.0,
            dual_refresh_at_refactor: false,
            ..SimplexOptions::default()
        };
        let mut checked = 0usize;

        // The old recipe, cold and warm, on the driver's scaled data.
        let scaling = Scaling::from_sparse(&lp.sp, lp.m, lp.n).expect("fixture is ill-scaled");
        let mut a_s = lp.sp.clone();
        scaling.scale_cols(&mut a_s);
        let (c_s, b_s) = (scaling.scale_c(&lp.c), scaling.scale_b(&lp.b));
        let (l_s, u_s) = (scaling.scale_lower(&lp.l), scaling.scale_upper(&lp.u));
        let view = LpView {
            a: &[],
            m: lp.m,
            n: lp.n,
            c: &c_s,
            l: &l_s,
            u: &u_s,
        };
        let old = [
            solve_lp_cols(a_s.clone(), lp.m, lp.n, &c_s, &l_s, &u_s, &b_s, &opts),
            solve_lp_warm_scaled_csc(&view, &b_s, &basis, &opts, &a_s),
        ];
        for mut sol in old {
            assert_eq!(
                sol.status,
                LpStatus::Optimal,
                "the fixture no longer reproduces #1945"
            );
            scaling.unscale_x(&mut sol.x);
            let v = original_violation(&lp, &sol.x);
            assert!(
                v > 1e-3,
                "old recipe's Optimal was feasible after all ({v:e})"
            );
            checked += 2;
        }

        // The same solves through the choke point.
        let problem = ScaledProblem::new(lp.sp.clone(), lp.m, lp.n, &lp.c, &lp.b);
        assert!(problem.scaling().is_some());
        let _guard = crate::profile::test_guard();
        for warm in [false, true] {
            crate::profile::reset_totals();
            crate::profile::set_enabled(true);
            let mut sol = if warm {
                problem.solve_warm(&lp.l, &lp.u, &basis, &opts)
            } else {
                problem.solve_cold(&lp.l, &lp.u, &opts)
            };
            let refused = crate::profile::counter_snapshot()
                .into_iter()
                .find(|(k, _)| *k == "ScaledOptimalOriginalAuditFail")
                .map_or(0, |(_, v)| v);
            crate::profile::set_enabled(false);
            assert!(
                refused >= 1,
                "warm={warm}: the original-space audit never fired"
            );
            checked += 1;
            if sol.status == LpStatus::Optimal {
                problem.scaling().unwrap().unscale_x(&mut sol.x);
                let v = original_violation(&lp, &sol.x);
                assert!(
                    v <= 1e-6,
                    "warm={warm}: Optimal still violates the original LP ({v:e})"
                );
            }
            checked += 1;
        }
        // The default options: the warm solve through the choke point is settled
        // `Infeasible` by the perturbed solve's certified ray.
        let sol = problem.solve_warm(&lp.l, &lp.u, &basis, &SimplexOptions::default());
        assert_eq!(sol.status, LpStatus::Infeasible);
        checked += 1;
        assert_eq!(checked, 9, "probe did not run every assertion");
    }

    /// Deterministic generator (no `rand` dependency): xorshift64*.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// A random standard-form LP `[A | I] x = b` whose columns mix entries of
    /// ~1e-14..1e-9 with O(1) ones (the #1942/#1945 class), feasible by construction
    /// (`b = A x0` for a point `x0` inside the box) unless `perturb_infeasible`.
    fn random_ill_scaled_lp(rng: &mut Rng, m: usize, k: usize, perturb_infeasible: bool) -> Lp {
        let n = k + m;
        let mut dense = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..k {
                let r = rng.next();
                if r < 0.15 {
                    dense[i * n + j] = 10f64.powf(-14.0 + 5.0 * rng.next()); // tiny
                } else if r < 0.6 {
                    dense[i * n + j] = 4.0 * rng.next() - 2.0;
                }
            }
            dense[i * n + k + i] = 1.0; // slack
        }
        let mut l = vec![0.0; n];
        let mut u = vec![0.0; n];
        let mut x0 = vec![0.0; n];
        for j in 0..k {
            l[j] = 10.0 * rng.next() - 5.0;
            u[j] = l[j] + 0.5 + 10.0 * rng.next();
            x0[j] = l[j] + (u[j] - l[j]) * rng.next();
        }
        for j in k..n {
            l[j] = 0.0;
            u[j] = INF;
            x0[j] = 3.0 * rng.next();
        }
        let mut b: Vec<f64> = (0..m)
            .map(|i| (0..n).map(|j| dense[i * n + j] * x0[j]).sum())
            .collect();
        if perturb_infeasible {
            b[0] -= 1e3; // slack 0 would have to go negative
        }
        let c = (0..n)
            .map(|j| if j < k { 2.0 * rng.next() - 1.0 } else { 0.0 })
            .collect();
        Lp {
            m,
            n,
            sp: SparseCols::from_dense(&dense, m, n),
            c,
            l,
            u,
            b,
        }
    }

    fn dense(lp: &Lp) -> Vec<f64> {
        let mut a = vec![0.0; lp.m * lp.n];
        for j in 0..lp.n {
            let (rows, vals) = lp.sp.col(j);
            for (&i, &v) in rows.iter().zip(vals) {
                a[i * lp.n + j] = v;
            }
        }
        a
    }

    /// #1945 invariant: whichever public entry point solves an LP, an `Optimal` holds
    /// on the ORIGINAL data (relative 1e-6 plus roundoff slack). Covers the
    /// auto-scaling entry points #1942 patched and both `ScaledProblem` solves, over
    /// the fixture and a family of random ill-scaled LPs.
    #[test]
    fn every_public_solve_returns_only_original_feasible_optima() {
        let opts = SimplexOptions::default();
        let mut rng = Rng(0x1945_1942_dead_beef);
        let mut lps: Vec<Lp> = vec![fixture().0];
        for t in 0..60 {
            let (m, k) = (3 + t % 7, 4 + (t * 5) % 9);
            lps.push(random_ill_scaled_lp(&mut rng, m, k, t % 10 == 9));
        }
        let (mut optima, mut solves) = (0usize, 0usize);
        for lp in &lps {
            let a = dense(lp);
            let view = LpView {
                a: &a,
                m: lp.m,
                n: lp.n,
                c: &lp.c,
                l: &lp.l,
                u: &lp.u,
            };
            // Slack basis start for the warm entry points (the last m columns of the
            // generated LPs; for the fixture any shape-valid start exercises the path).
            let start = {
                let mut col_status = vec![crate::lp::basis::AT_LOWER; lp.n];
                let basic_vars: Vec<usize> = (lp.n - lp.m..lp.n).collect();
                for &j in &basic_vars {
                    col_status[j] = crate::lp::basis::BASIC;
                }
                Basis {
                    dse: None,
                    col_status,
                    basic_vars,
                }
            };
            let problem = ScaledProblem::new(lp.sp.clone(), lp.m, lp.n, &lp.c, &lp.b);
            let mut results: Vec<(&str, LpSolve)> = vec![
                ("solve_lp", solve_lp(&view, &lp.b, &opts)),
                (
                    "solve_lp_cols_scaled",
                    solve_lp_cols_scaled(
                        lp.sp.clone(),
                        lp.m,
                        lp.n,
                        &lp.c,
                        &lp.l,
                        &lp.u,
                        &lp.b,
                        &opts,
                    ),
                ),
                ("solve_lp_warm", solve_lp_warm(&view, &lp.b, &start, &opts)),
                (
                    "solve_lp_warm_csc",
                    solve_lp_warm_csc(
                        lp.sp.clone(),
                        lp.m,
                        lp.n,
                        &lp.c,
                        &lp.l,
                        &lp.u,
                        &lp.b,
                        None,
                        &opts,
                    ),
                ),
            ];
            let inst = [LpInstance {
                b: lp.b.clone(),
                l: lp.l.clone(),
                u: lp.u.clone(),
            }];
            results.push((
                "solve_lp_batch",
                solve_lp_batch(&a, lp.m, lp.n, &lp.c, &inst, &opts).remove(0),
            ));
            // `ScaledProblem` returns solve coordinates: unscale before checking.
            for (name, mut sol) in [
                (
                    "ScaledProblem::solve_cold",
                    problem.solve_cold(&lp.l, &lp.u, &opts),
                ),
                (
                    "ScaledProblem::solve_warm",
                    problem.solve_warm(&lp.l, &lp.u, &start, &opts),
                ),
            ] {
                if let Some(s) = problem.scaling() {
                    s.unscale_x(&mut sol.x);
                }
                results.push((name, sol));
            }
            for (name, sol) in results {
                solves += 1;
                if sol.status == LpStatus::Optimal {
                    optima += 1;
                    let v = original_violation(lp, &sol.x);
                    assert!(
                        v <= 1e-5,
                        "{name}: Optimal violates the original LP by {v:e}"
                    );
                }
            }
        }
        assert_eq!(solves, lps.len() * 7);
        assert!(
            optima >= 200,
            "too few Optimal verdicts checked ({optima}) -- generator degenerate?"
        );
    }

    /// #1945 structure: outside `lp/simplex` no code may build a `Scaling` or scale a
    /// matrix -- that is how a caller ends up solving scaled data with no
    /// original-space audit. Scale once through `ScaledProblem`, or call an
    /// auto-scaling entry point. Test modules (after `#[cfg(test)]`) are skipped.
    #[test]
    fn nothing_outside_lp_simplex_scales_a_matrix_itself() {
        // A measurement binary, not a solve path: it times the scaled warm solve.
        const ALLOW: &[&str] = &["bin/e0_warm_bench.rs"];
        const FORBIDDEN: &[&str] = &[
            "Scaling::from_sparse(",
            "Scaling::from_matrix(",
            ".scale_cols(",
            "ScaledLp::maybe_new(",
        ];
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut stack = vec![src.clone()];
        let (mut files, mut offenders) = (0usize, Vec::new());
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let p = entry.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                if p.extension().is_none_or(|e| e != "rs") {
                    continue;
                }
                let rel = p
                    .strip_prefix(&src)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                if rel.starts_with("lp/simplex/") || ALLOW.contains(&rel.as_str()) {
                    continue;
                }
                files += 1;
                let text = std::fs::read_to_string(&p).unwrap();
                let prod = text.split("#[cfg(test)]").next().unwrap_or("");
                for pat in FORBIDDEN {
                    if prod.contains(pat) {
                        offenders.push(format!("{rel}: {pat}"));
                    }
                }
            }
        }
        assert!(
            files > 20,
            "scanned only {files} files -- wrong source root?"
        );
        assert!(
            offenders.is_empty(),
            "scales outside lp/simplex (use ScaledProblem): {offenders:?}"
        );
    }
}
