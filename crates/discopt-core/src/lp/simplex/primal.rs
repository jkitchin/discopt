//! Provenance: discopt's own primal simplex. Two rules in it follow HiGHS 1.15.1
//! (<https://github.com/ERGO-Code/HiGHS>, Copyright (c) HiGHS, MIT License; see
//! `THIRD_PARTY_NOTICES.md`), each cited where it is implemented: finishing a solve left
//! with bound-shift infeasibilities on the dual simplex (`HEkkPrimal::cleanup`) and the
//! treatment of fixed nonbasic columns (`nonbasicMove = 0`).
//!
//! Bounded-variable two-phase **primal** revised simplex (cold start).
//!
//! Solves `min cᵀx s.t. A x = b, l ≤ x ≤ u` (the crate's standard form via
//! [`LpView`]). Phase 1 adds one artificial per row to form a trivial identity
//! basis and minimizes total artificial value to reach a feasible basis (or
//! certify infeasibility); Phase 2 optimizes the real objective. The basis is
//! factorized by [`FeralLU`] (`ftran`/`btran` + product-form updates).
//!
//! This is the correctness-first cold solver (roadmap P1). It recomputes the
//! basic solution by `ftran` each iteration (clear over fast) and uses Dantzig
//! pricing with a Bland's-rule fallback after a stall to prevent cycling. A loop that
//! cycles all the same is stopped ([`primal_cycle_stop`]).
//! Warm-start (dual simplex) and performance pricing/factorization come later.
//!
// Several simplex loops index `cost`/`stat`/columns by the same index `j`, so a
// range loop is clearer than zipping multiple slices.
#![allow(clippy::needless_range_loop)]

use std::borrow::Cow;

use super::linsolve::{node_feral_lu, FeralLU, LinError, LinearSolver};
use super::scaling::{ScaledLp, Scaling};
use super::sparse::SparseCols;
use super::{LpSolve, LpStatus, SimplexOptions};
use crate::lp::basis::{Basis, AT_LOWER, AT_UPPER, BASIC};
use crate::lp::crossover::LpView;

const INF: f64 = 1e20;

/// Solve the LP `min cᵀx s.t. A x = b, l ≤ x ≤ u` by two-phase primal simplex.
///
/// Ill-scaled matrices (lifted McCormick LPs whose coefficients span many orders
/// of magnitude) are equilibrated first ([`ScaledLp`]) so the basis
/// factorization stays well-conditioned; the scaled solution is mapped back to
/// the original space. Well-conditioned LPs are solved directly (no copy,
/// bit-identical to the unscaled path).
pub fn solve_lp(lp: &LpView<'_>, b: &[f64], opts: &SimplexOptions) -> LpSolve {
    match ScaledLp::maybe_new(lp, b) {
        Some(scaled) => {
            let view = scaled.view();
            let mut sol = solve_lp_scaled(&view, scaled.b(), opts);
            scaled.unscale_x(&mut sol.x);
            // The certificate vectors are produced in scaled space; map them back
            // so they are consistent with the *original* A/b/bounds the caller
            // verifies against (a scaled dual against an unscaled matrix would make
            // the safe bound / Farkas check spuriously fail — exactly on the
            // ill-scaled LPs where the certificate matters most).
            scaled.unscale_dual(&mut sol.dual);
            scaled.unscale_ray(&mut sol.ray);
            // #1935: the scaled audit can pass a point the original LP refuses.
            if sol.status == LpStatus::Optimal {
                let cols = SparseCols::from_dense(lp.a, lp.m, lp.n);
                if optimal_fails_original_audit(&sol, &cols, lp.m, lp.n, b, lp.l, lp.u) {
                    let alt = solve_lp_scaled(lp, b, opts);
                    return if retry_decided(&alt) {
                        alt
                    } else {
                        downgrade_false_optimal(sol)
                    };
                }
            }
            sol
        }
        None => solve_lp_scaled(lp, b, opts),
    }
}

/// Failure-triggered retry of an `HFactor`-route solve on feral
/// (the `DISCOPT_LU_ENGINE` default). When a primal entry's solve, after its own retries
/// and the #2236 clean-up, still ends `Numerical` or `IterLimit`, the same entry is run
/// again with every factorization on feral, and its answer replaces the failure only
/// when it is decided. The retry goes through the same audits and certificates as any
/// solve, so it can turn a refusal into a verified verdict and cannot change a verdict
/// the first solve reached. Costs nothing unless a solve fails.
///
/// Why: the two factorizations take different pivot paths, and a few ill-conditioned
/// LPs end in a sound refusal on one path and decide on the other. Measured: the
/// bchoco06 root LP (`bchoco06_illcond_scaled_path_recovers_bound_649`) is `Optimal`
/// on feral and refused on the `HFactor` route, where the #2236 clean-up reaches the
/// optimum but its duals cannot be certified (free columns plus a basic column in a
/// [-1e7, 1e7] box; the certificate that would prove it, a verified full-basis dual
/// after a free-column crash, is recorded as follow-up on the `DISCOPT_LU_ENGINE` row of
/// `docs/dev/flag-retirement-audit.md`).
///
/// Not once `opts.deadline` has passed: the re-run would start under the same expired
/// deadline and stop at its first poll (see [`past_deadline`]).
fn engine_retry(
    sol: LpSolve,
    opts: &SimplexOptions,
    re_solve: impl FnOnce() -> LpSolve,
) -> LpSolve {
    if !(super::linsolve::hfactor_active()
        && matches!(sol.status, LpStatus::Numerical | LpStatus::IterLimit))
        || past_deadline(opts)
        || uncertified_retry_skipped(&sol, opts)
    {
        return sol;
    }
    crate::profile::incr(crate::profile::Ctr::LuHFactorFeralRetries);
    let retry = super::linsolve::with_hfactor_suppressed(re_solve);
    if matches!(retry.status, LpStatus::Numerical | LpStatus::IterLimit) {
        return sol;
    }
    crate::profile::incr(crate::profile::Ctr::LuHFactorFeralRescues);
    retry
}

/// #85 failure-triggered dense retry (with the #557 density-aware LU route): is
/// this solve a *failure* that may be sparse-route-specific?
///
/// Entry experiment (docs/dev/performance-plan.md §6, 2026-07-10): with the
/// route ON, a small class of node LPs exits `Numerical`/`IterLimit` on the
/// sparse route where the historical dense-preferring route succeeds (nvs21: 39
/// vs 12 failing solves; the failing node keeps its inherited loose relaxation
/// bound, the final dual bound sticks at that value, and the `optimal`
/// certificate is lost — `feasible`, bound −1.59e7 vs true −5.685). A
/// factorization-time conditioning gate was falsified as the discriminator
/// (inverted populations), so the fix is failure-triggered: detect the failure
/// the solve already reports and re-solve once on the robust path.
fn dense_retry_wanted(sol: &LpSolve, opts: &SimplexOptions) -> bool {
    matches!(sol.status, LpStatus::Numerical | LpStatus::IterLimit)
        && super::linsolve::density_route_retry_available()
        && !uncertified_retry_skipped(sol, opts)
}

/// Whether `sol` is a failure the LU-policy re-solves ([`dense_retry`], [`engine_retry`])
/// must leave alone: a completed phase 1 whose infeasibility the ray could not prove, on
/// options that ask for it ([`SimplexOptions::skip_uncertified_retry`]).
fn uncertified_retry_skipped(sol: &LpSolve, opts: &SimplexOptions) -> bool {
    let skip = opts.skip_uncertified_retry
        && sol.status == LpStatus::Numerical
        && UNCERTIFIED_INFEAS.get();
    if skip {
        crate::profile::incr(crate::profile::Ctr::LpUncertifiedRetrySkipped);
    }
    skip
}

/// Whether `opts.deadline` has passed. The feral `engine_retry` and the #2236 clean-up
/// are skipped then: each starts a whole solve under the same expired deadline, which
/// stops it at its first poll with nothing decided, and each keeps the first solve's
/// result unless its own solve is decided, so skipping them returns exactly what
/// running them would. Measured on a 130k-row MILP node LP cut by the solve's
/// deadline: the `engine_retry` re-run (a whole `solve_lp_cols`, with its own dense
/// retry) cost ~0.08 s past the deadline to return the same `IterLimit`.
///
/// The #85 dense retry is NOT gated: it returns its own result even when that is a
/// failure too, so skipping it would change which `IterLimit` result (and dual)
/// reaches a caller, and root-cut and dive deadlines expire mid-search where such a
/// dual can be read (#928). That would be a bound-changing change (CLAUDE.md §5).
fn past_deadline(opts: &SimplexOptions) -> bool {
    crate::clock::over(opts.deadline)
}

/// Re-solve a failed LP once, cold, with the density-aware LU route suppressed
/// (every factorization takes the historical dense-preferring policy — the exact
/// robust path the default configuration uses).
///
/// **Soundness invariant:** this only ever *replaces a failure* — a
/// `Numerical`/`IterLimit` exit carries no certificate to preserve — with the
/// robust path's result; a suspect fast-path result is never accepted or
/// blended. A retry that also fails is returned as that failure and falls
/// through to the existing fallback chain exactly as before the retry existed.
/// The retry is **cold**, not warm from the failed run's state: that state
/// (basis, factor, iterate) is precisely what is in doubt after a numerical
/// breakdown (sound-or-refuse). Recursion is impossible: under suppression,
/// `density_route_retry_available()` is false.
fn dense_retry(failed: LpSolve, re_solve: impl FnOnce() -> LpSolve) -> LpSolve {
    debug_assert!(matches!(
        failed.status,
        LpStatus::Numerical | LpStatus::IterLimit
    ));
    drop(failed); // no certificate to keep — the retry result replaces it wholesale
    crate::profile::incr(crate::profile::Ctr::LpDenseRetries);
    let sol = super::linsolve::with_density_route_suppressed(re_solve);
    if !matches!(sol.status, LpStatus::Numerical | LpStatus::IterLimit) {
        crate::profile::incr(crate::profile::Ctr::LpDenseRetryRescues);
    }
    sol
}

/// Two-phase primal simplex on an already-equilibrated (or known well-scaled) LP.
/// The warm dual path's cold fallback and the B&B driver (which equilibrates the
/// working matrix once and shares it across all node solves) call this directly
/// so the matrix is not scaled twice; the caller owns the [`scaling::Scaling`]
/// and unscales the returned `x` itself.
pub fn solve_lp_scaled(lp: &LpView<'_>, b: &[f64], opts: &SimplexOptions) -> LpSolve {
    crate::profile::incr(crate::profile::Ctr::EntryDense);
    let armed = wide_cleanup_armed();
    BOUNDS_REFUSAL.set(false);
    let sol = with_entry(PrimalEntry::Dense, || {
        let sol = Simplex::new(lp, b, opts).run();
        if dense_retry_wanted(&sol, opts) {
            BOUNDS_REFUSAL.set(false);
            return dense_retry(sol, || Simplex::new(lp, b, opts).run());
        }
        sol
    });
    let refused = BOUNDS_REFUSAL.replace(false);
    let sol = if armed {
        cleanup_if_refused(
            sol,
            refused,
            || Some(SparseCols::from_dense(lp.a, lp.m, lp.n)),
            lp.m,
            lp.n,
            lp.c,
            lp.l,
            lp.u,
            b,
            opts,
        )
    } else {
        sol
    };
    engine_retry(sol, opts, || solve_lp_scaled(lp, b, opts))
}

/// Cold primal solve from an owned CSC matrix (already scaled by the caller, if at
/// all) instead of a dense [`LpView`] — the sparse-native cold path used by the
/// CSC warm entry and the dual fallback. Never materializes the dense `m×n` matrix.
#[allow(clippy::too_many_arguments)]
pub fn solve_lp_cols(
    cols: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> LpSolve {
    // #85: `cols` is consumed by the solve, so a possible dense retry needs its
    // own copy up front. O(nnz), paid only with the density route ON (the warm
    // dual path already clones the CSC per solve — see dual.rs — so this is
    // in-family), and nothing extra with the route OFF (default).
    let retry_cols = super::linsolve::density_route_retry_available().then(|| cols.clone());
    // #2236: the dual clean-up needs the matrix after `run` has consumed it. O(nnz),
    // paid unless the flag is `=0`, and never inside the clean-up's own solves.
    let cleanup_wanted = primal_dual_cleanup_enabled() && !IN_PRIMAL_DUAL_CLEANUP.get();
    // One copy serves the clean-up and the feral retry (`engine_retry`).
    let saved_cols = (cleanup_wanted || super::linsolve::hfactor_active()).then(|| cols.clone());
    crate::profile::incr(crate::profile::Ctr::EntryCols);
    let mut sx0 = Simplex::new_from_cols(cols, m, n, c, l, u, b, opts);
    sx0.no_expand = expand_suppressed_globally();
    BOUNDS_REFUSAL.set(false);
    let mut sol = with_entry(PrimalEntry::Cols, || sx0.run());
    let mut refused_on_bounds = BOUNDS_REFUSAL.replace(false);
    if let Some(cols2) = retry_cols {
        if dense_retry_wanted(&sol, opts) {
            sol = dense_retry(sol, || {
                Simplex::new_from_cols(cols2, m, n, c, l, u, b, opts).run()
            });
            // `dense_retry` returns the retry's own result even when it also fails, so
            // the #2236 trigger must describe the run that produced `sol` (PR #2256
            // review): the retry's refusal, not the first run's.
            refused_on_bounds = BOUNDS_REFUSAL.replace(false);
        }
    }
    if let Some(cc) = saved_cols.as_ref().filter(|_| cleanup_wanted) {
        if refused_on_bounds && sol.status == LpStatus::Numerical && !past_deadline(opts) {
            sol = super::dual::bounds_refusal_dual_cleanup(sol, cc, m, n, c, l, u, b, opts);
        }
    }
    if let Some(cc) = saved_cols {
        sol = engine_retry(sol, opts, || solve_lp_cols(cc, m, n, c, l, u, b, opts));
    }
    // #956 T2' had an EXPAND-free re-solve here (`DISCOPT_PRIMAL_EXPAND_RESET`),
    // retired by #2211 on its §5 panel: 230 rescues on 14 corpus instances, 0
    // certificates gained, 0 bounds tightened, one bound loosened (`4stufen`, where
    // 1357 retries spent the wall budget). `docs/dev/flag-retirement-audit.md`.
    sol
}

/// Which primal entry point a solve came through, for the per-entry split of the
/// bounds-audit refusals (`LpAuditBoundsFail{Dense,Cols,ColsWarm}`). Instrumentation
/// only: read by [`Simplex::assemble`] when it refuses on a bound.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PrimalEntry {
    Other,
    Dense,
    Cols,
    ColsWarm,
}

/// Run `f` with the primal entry tag set to `entry`, restoring the outer tag (a nested
/// solve, e.g. a clean-up's fallback, keeps its own).
fn with_entry<T>(entry: PrimalEntry, f: impl FnOnce() -> T) -> T {
    let outer = PRIMAL_ENTRY.replace(entry);
    let out = f();
    PRIMAL_ENTRY.set(outer);
    out
}

thread_local! {
    static PRIMAL_ENTRY: std::cell::Cell<PrimalEntry> =
        const { std::cell::Cell::new(PrimalEntry::Other) };
    /// Set by [`Simplex::assemble`] when its final audit downgrades an `Optimal` to
    /// `Numerical` because a column sits outside its box (#2236). Cleared and read
    /// by [`solve_lp_cols`] around its own `run`, so a nested solve cannot leak in.
    static BOUNDS_REFUSAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether this thread's last [`Simplex::run`] ended in a completed phase 1 whose
    /// ray does not certify (see [`uncertified_retry_skipped`]); cleared by each run.
    static UNCERTIFIED_INFEAS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Re-entry guard for the #2236 clean-up: the warm dual it runs can fall back
    /// to a cold [`solve_lp_cols`], which must not start a clean-up of its own.
    pub(super) static IN_PRIMAL_DUAL_CLEANUP: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// `DISCOPT_LP_PRIMAL_DUAL_CLEANUP` (#2236, **default ON** since its §5 panel, `=0` opts
/// out; read once): when a cold primal solve reaches `Optimal` and the final audit in
/// [`Simplex::assemble`] refuses it because a column sits outside its bound,
/// re-optimize with the **dual** simplex warm from the basis the primal stopped on.
/// The answer replaces the `Numerical` only if it is `Optimal`, its point passes the
/// same audit on the matrix this solve was given, AND its value is certified on that
/// data: by weak duality (`dual_value_certifies_cols`, the #2212 logical-dual rescue's
/// acceptance; PR #2256 review), or, when free columns' rounding-noise reduced costs put
/// that bound at −∞, by the enclosed Neumaier–Shcherbina bound of the dual projected onto
/// `{a_jᵀy = c_j}` for those columns (`dual::projected_value_certifies`, the
/// `DISCOPT_NS_PROJECT` construction in `project.rs`). Anything else returns the original
/// `Numerical`, so the flag can turn a refusal into a decided `Optimal` but cannot
/// change a verdict the primal already reached.
///
/// Why: the refused basis is dual feasible (phase 2 priced it optimal) and only
/// slightly primal infeasible, which is the situation the dual simplex starts from.
/// It is the mechanism #2125's `cold_with_dual_cleanup` already ships for
/// huge-bound LPs, extended to every cold primal solve. Unlike the retired
/// `DISCOPT_PRIMAL_EXPAND_RESET` (#2211), it does not re-solve from scratch.
///
/// Entry experiment (#2236 fixture `python/tests/data/lp_2226_ex8_5_3_node.npz`, the
/// ex8_5_3 node LP HiGHS solves to −0.06756047745693): the cold primal refuses it; the
/// clean-up decides it through the projected certificate, and `solve_lp_std` verifies
/// −0.06756047745692018. Prevalence on `main` (the issue thread): 3,393 bounds-audit
/// refusals on 20 of 74 in-repo instances, all on a basic column.
///
/// **Graduated 2026-11-19** (§5 panel, `issue2115_graduation_panel.py --deterministic
/// --max-nodes 2000 --time-limit 120 --assert-unfired-identical`, 74 in-repo instances,
/// on the code that ships, including `mccormick_lp`'s decided-but-loose #671 trigger):
/// 806 checks, 0 violations; certified 59 -> 59; bounds tighter on `beuster` (6411 ->
/// 10296) and `4stufen` (21599.04 -> 21600.73), 0 looser (`heatexch_gen2` was reported
/// looser with the clean-up never firing there, at the wall backstop; an isolated
/// replicate gives the identical bound 576971.49 in both arms); fired on 15 instances,
/// 1,164 rescues, 483 of them through the projected certificate, 26 value-refused;
/// nodes 5894 -> 5910, wall 2135 -> 2150 s. `bchoco06` loses its deterministic 120 s
/// incumbent: its single-start root pump moves with the root box, and a control that
/// perturbs the box without the flag flips the outcome. Row in
/// `docs/dev/flag-retirement-audit.md`.
pub(crate) fn primal_dual_cleanup_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_PRIMAL_DUAL_CLEANUP").unwrap_or_default();
        parse_primal_dual_cleanup(&raw)
    })
}

/// Run `f` with the #2236 clean-up suppressed on this thread (the re-entry guard,
/// restored afterwards). For tests that pin another mechanism on an LP the clean-up
/// would otherwise decide first; the env flag is a `OnceLock` they cannot toggle.
#[cfg(test)]
pub(crate) fn without_primal_dual_cleanup<T>(f: impl FnOnce() -> T) -> T {
    let outer = IN_PRIMAL_DUAL_CLEANUP.replace(true);
    let out = f();
    IN_PRIMAL_DUAL_CLEANUP.set(outer);
    out
}

/// The parse table behind [`primal_dual_cleanup_enabled`]; garbage is refused.
/// `DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE` (**default ON** since its §5 panel, 2026-12-01;
/// `=0` opts out; read once; garbage is refused): run the #2236 dual clean-up after a bounds-audit
/// refusal on the **dense** (`solve_lp_scaled`) and **warm** (`solve_lp_cols_warm`)
/// primal entries too, not only behind `solve_lp_cols`. Same clean-up, same
/// acceptance (an `Optimal` warm dual whose point passes the audit and whose value is
/// certified on the solve's own data); it needs `DISCOPT_LP_PRIMAL_DUAL_CLEANUP` on.
///
/// Why: HiGHS finishes every primal solve whose bound shifts leave primal
/// infeasibilities with the dual simplex (`HEkkPrimal::cleanup`, then the dual from the
/// same basis), whichever way the primal was entered. Measured on `e99d7bd` (census,
/// in-repo corpus and the MIPLIB population, 8 s, `DISCOPT_PROFILE`): 4stufen 34
/// bounds refusals against 1 clean-up attempt, bchoco06 36 against 6; the per-entry
/// split (`LpAuditBoundsFail{Dense,Cols,ColsWarm}`) says where the others come from:
/// the warm entry 180 of 580, the dense one 0, the rest `solve_lp_cols_warm_only`
/// (the primal clean-up behind the cost-perturbed dual, which falls back to its own
/// route on a refusal and is left alone). With the flag the clean-up rescued 117
/// solves instead of 51 (`Optimal` verdicts 8,267 -> 8,335).
///
/// **Graduated 2026-12-01** (§5, feral, 20 s): MIPLIB population 0 violations / 224
/// solves, certified 14 = 14, bounds 97 -> 98, wall 2121 -> 2119 s; MINLP corpus (74 x
/// 2) 0 problems / 296 solves, certified 114 = 114, uncertified bounds better/worse
/// 4/0, geomean wall 1.003x. Row in `docs/dev/flag-retirement-audit.md`.
pub(crate) fn primal_dual_cleanup_wide_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE").unwrap_or_default();
        parse_primal_dual_cleanup_wide(&raw)
    })
}

fn parse_primal_dual_cleanup_wide(raw: &str) -> bool {
    match raw.trim() {
        "0" | "false" | "off" => false,
        "" | "1" | "true" | "on" => true,
        other => panic!(
            "DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE={other:?} is not a recognized value; \
             use 1/on or 0/off"
        ),
    }
}

/// Whether primal pricing skips fixed nonbasic columns (`lb == ub`),
/// `DISCOPT_LP_PRIMAL_SKIP_FIXED`, read once. **Default ON**; `=0` restores the
/// old pricing, which treats such a column as improving whenever its reduced cost
/// has the wrong sign for its status label.
///
/// A fixed column cannot move, so no reduced cost of it is a dual infeasibility
/// (HiGHS gives such a column `nonbasicMove = 0` and never prices it). Pricing it
/// anyway is not only a wasted pivot: with degenerate basics the ratio test finds a
/// zero-step blocker and swaps the fixed column into the basis, which changes `y`,
/// and an optimal vertex then prices as non-optimal on columns that can move.
/// Measured on neos-799711's LP relaxation (the #1953 hand-off from an optimal,
/// dual-feasible dual vertex: worst dual infeasibility 7e-12 against `tol = 1e-9`):
/// phase 2 entered pinned artificials and `[0, 0]` equation slacks with
/// `|d_j|` up to 44 on its first pivots and took 22,053 pivots to return to the
/// same objective.
fn primal_skip_fixed() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_PRIMAL_SKIP_FIXED").unwrap_or_default();
        parse_primal_skip_fixed(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// Smallest ratio-test pivot, relative to the largest entry of the entering column
/// (floored at 1), that primal pricing takes while another column can enter instead
/// (`DISCOPT_LP_PRIMAL_PIVOT_REFUSAL`).
const PIVOT_REFUSAL_REL: f64 = 1e-6;

/// How many updates a factor may have had where a refused column enters without a new one. Each
/// takes a pivot below [`PIVOT_REFUSAL_REL`], which the next solves are divided by. Without a
/// limit an LP of `hda` took 139 s for 0.9 s, and 4 of 24 orders of its rows and columns were
/// solved in 6 s; with 3 or 10 it is 16, as with a factor for each. 3 changes fewer answers
/// (`docs/dev/performance-plan.md` §292).
const JUDGED_UPDATES: usize = 3;

/// Whether the primal refuses an entering column whose pivot is negligible against its
/// own column (`DISCOPT_LP_PRIMAL_PIVOT_REFUSAL`, read once; **default ON**, `=0`
/// restores the old rule; #2894).
///
/// The Harris test takes the largest pivot *among the rows that block*, so when one
/// row blocks with a tiny entry that entry becomes the pivot. The basis update divides
/// by it: on a node LP of `crudeoil_lee2_07` a pivot of 5e-7 in a column whose largest
/// entry is 1 was followed by a column with entries of 2e9, `x_B` left its box by 1.0,
/// no later ratio test could pull it back, and the bounds audit refused the result.
///
/// With the rule on, such a column is set aside until the next refactorization and
/// pricing enters another one, as HiGHS does with a bad basis change (`HEkk`'s taboo
/// columns). When only refused columns are left, the basis is refactorized (the entry may
/// be update drift), but not again within [`JUDGED_UPDATES`] updates of it: with one for each
/// such pivot, 6,849 LPs of `ex1252` took 170,616 of them, now 68,741
/// (`docs/dev/performance-plan.md` §292). If the box says that all of them together cannot
/// move the objective by more than [`subtol_impact_floor`], the vertex is optimal by the
/// #1595 standard; otherwise the best of them enters, as it did before the rule.
///
/// Measured on 35 node LPs of `crudeoil_lee2_07` that the engine was slow on: 20 ended
/// without an answer after 1 to 7 s each, now none, and all agree with HiGHS to
/// 5e-7 (`docs/dev/performance-plan.md` §231).
fn primal_pivot_refusal() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_PRIMAL_PIVOT_REFUSAL").unwrap_or_default();
        parse_primal_pivot_refusal(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

fn parse_primal_pivot_refusal(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "0" => Ok(false),
        "" | "1" => Ok(true),
        t => Err(format!(
            "DISCOPT_LP_PRIMAL_PIVOT_REFUSAL={t:?} is not recognized; use 1 or 0"
        )),
    }
}

/// Times a primal loop may stand on one vertex, counted at its refactorizations, before
/// it is cycling (`DISCOPT_LP_PRIMAL_CYCLE_STOP`).
const CYCLE_VISITS: u32 = 3;

/// Whether a primal loop that keeps coming back to one vertex stops there
/// (`DISCOPT_LP_PRIMAL_CYCLE_STOP`, read once; **default ON**, `=0` lets it run to its
/// iteration limit as before).
///
/// The switch to Bland's rule counts pivots whose step is at most `tol`. EXPAND's
/// smallest step is longer than that, and the next exact `x_B` takes the step back, so a
/// cycle through such pivots never counts as a stall. On an OBBT probe of MINLPLib
/// `maxmineig2` (reduced costs that are rounding noise, 1e-9 against an objective of
/// 4.5e6) one loop took 50,564 pivots over 14 vertices.
///
/// No tolerance is needed to tell a cycle: the objective of a primal loop does not
/// increase, so a vertex that returns means that nothing was gained since. The loop ends
/// as [`LpStatus::IterLimit`], which is how it ended before, and the same retries follow.
/// Measured on two such probes: the same optimum to the last bit, in 0.8 s for 7.9 s and
/// 1.3 s for 38.0 s. In the solves of the in-repo corpus 3 of 62,028 primal loops came
/// back to a vertex, and each of the 3 went on to the iteration limit
/// (`docs/dev/performance-plan.md` §289).
fn primal_cycle_stop() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_PRIMAL_CYCLE_STOP").unwrap_or_default();
        parse_primal_cycle_stop(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

fn parse_primal_cycle_stop(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "0" => Ok(false),
        "" | "1" => Ok(true),
        t => Err(format!(
            "DISCOPT_LP_PRIMAL_CYCLE_STOP={t:?} is not recognized; use 1 or 0"
        )),
    }
}

/// The vertices that one primal loop refactorized on, and how often ([`primal_cycle_stop`]).
struct VertexVisits {
    on: bool,
    /// Visits by the hash of the column statuses, which determine the vertex.
    seen: std::collections::HashMap<u64, u32>,
    /// Pivots of the solve at the last visit: a second refactorization before the next
    /// pivot is the same visit.
    at: Option<usize>,
}

impl VertexVisits {
    fn new(on: bool) -> Self {
        VertexVisits {
            on,
            seen: std::collections::HashMap::new(),
            at: None,
        }
    }

    /// Record a refactorization after `pivots` pivots; true once the loop is cycling.
    fn cycling(&mut self, stat: &[i8], pivots: usize) -> bool {
        use std::hash::{Hash, Hasher};
        if !self.on || self.at.replace(pivots) == Some(pivots) {
            return false;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        stat.hash(&mut h);
        let n = self.seen.entry(h.finish()).or_insert(0);
        *n += 1;
        let cycling = *n >= CYCLE_VISITS;
        if cycling {
            crate::profile::incr(crate::profile::Ctr::PrimalCycleStops);
        }
        cycling
    }
}

fn parse_primal_skip_fixed(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "0" => Ok(false),
        "" | "1" => Ok(true),
        t => Err(format!(
            "DISCOPT_LP_PRIMAL_SKIP_FIXED={t:?} is not recognized; use 1 or 0"
        )),
    }
}

/// Whether a primal entry other than `solve_lp_cols` should run the #2236 clean-up.
fn wide_cleanup_armed() -> bool {
    primal_dual_cleanup_wide_enabled()
        && primal_dual_cleanup_enabled()
        && !IN_PRIMAL_DUAL_CLEANUP.get()
}

/// The #2236 clean-up for a solve that `refused` on a bound and ended `Numerical`,
/// given the matrix it solved (built on demand: the dense entry has only a row-major
/// view). Anything else is returned unchanged.
#[allow(clippy::too_many_arguments)]
fn cleanup_if_refused(
    sol: LpSolve,
    refused: bool,
    cols: impl FnOnce() -> Option<SparseCols>,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> LpSolve {
    if !(refused && sol.status == LpStatus::Numerical) || past_deadline(opts) {
        return sol;
    }
    match cols() {
        Some(cc) => super::dual::bounds_refusal_dual_cleanup(sol, &cc, m, n, c, l, u, b, opts),
        None => sol,
    }
}

fn parse_primal_dual_cleanup(raw: &str) -> bool {
    match raw.trim() {
        "0" | "false" | "off" => false,
        "" | "1" | "true" | "on" => true,
        other => panic!(
            "DISCOPT_LP_PRIMAL_DUAL_CLEANUP={other:?} is not a recognized value; use 1/on or \
             0/off"
        ),
    }
}

/// Whether EXPAND is suppressed on the **primary** solve, not just the retry
/// (`DISCOPT_SIMPLEX_NO_EXPAND=1`, default OFF, read once).
///
/// This is the seam the #956 T2′ entry experiment needs. The retired retry
/// (`DISCOPT_PRIMAL_EXPAND_RESET`, #2211) measured "how many already-failed solves
/// does an EXPAND-free re-solve rescue" (4 %),
/// which cannot settle whether EXPAND *causes* the bound excursions — a failed
/// solve is already deep in trouble for other reasons. The question that decides
/// the mechanism is what `Phase1EndBoxViolated` does when no pivot anywhere is
/// ever allowed to cross a bound. Default OFF; it graduates only on the §5 panel.
fn expand_suppressed_globally() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_SIMPLEX_NO_EXPAND")
            .ok()
            .map(|v| !matches!(v.trim(), "" | "0" | "false" | "False"))
            .unwrap_or(false)
    })
}

/// How many pivots may pass before `x_B` is re-derived exactly from the basis
/// (`DISCOPT_PRIMAL_XB_REFRESH`, default `0` = only on refactorization). Read once.
///
/// The #956 T2′ attribution measured, per violating solve, whether the ratio
/// test's own `x_B` was already outside the box or was clean and had merely
/// drifted from what the basis holds: on `nvs20` the split is ~50/50 with **zero**
/// unattributed, and EXPAND is excluded (suppressing it moves the violation rate
/// 49.7 % → 48.2 %, and 97 % of violations exceed its per-pivot ceiling by 100×).
/// Both halves are the same failure at different stages — drift authorises a step
/// that is infeasible in the true values, and once a basic is outside its box no
/// later ratio test can pull it back. A smaller refresh cadence is the direct test
/// of that.
fn xb_refresh_cadence() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DISCOPT_PRIMAL_XB_REFRESH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
    })
}

/// Sparse-native equivalent of [`solve_lp`]: a cold CSC solve with the SAME
/// geometric-mean equilibration [`solve_lp`] applies via [`ScaledLp`]. It is
/// bit-identical to `solve_lp` on the same matrix — [`Scaling::from_sparse`] yields
/// the identical factors as `Scaling::from_matrix` (equilibration is sparse-native;
/// zeros never affect a line's min/max), [`Scaling::scale_cols`] produces the same
/// `R A C` entries as `scale_matrix`, [`solve_lp_cols`] runs the same `Simplex` the
/// node solves already trust, and the certificate vectors are unscaled back to the
/// original space exactly as `solve_lp` does. The point: it NEVER materializes the
/// dense `m×n` matrix, so a large sparse relaxation (docs/dev/sparse-milp-plan.md,
/// T2) is solved from CSC without the dense blow-up while staying pivot-for-pivot
/// identical to the dense root solve.
#[allow(clippy::too_many_arguments)]
pub fn solve_lp_cols_scaled(
    cols: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> LpSolve {
    // #2212: the engine's last-resort logical-basis dual (default ON since its corpus
    // panel; its Optimal is accepted only with a primal AND dual-value audit on the
    // original data, see `logical_basis_dual_csc`).
    let rescue = super::dual::logical_dual_rescue_enabled().then(|| cols.clone());
    let sol = solve_lp_cols_scaled_inner(cols, m, n, c, l, u, b, opts);
    match rescue {
        Some(orig) => super::dual::logical_dual_rescue(sol, &orig, m, n, c, l, u, b, opts),
        None => sol,
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_lp_cols_scaled_inner(
    mut cols: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> LpSolve {
    match Scaling::from_sparse(&cols, m, n) {
        Some(scaling) => {
            // #1935: the original matrix, kept for the post-solve audit below.
            let original = cols.clone();
            scaling.scale_cols(&mut cols);
            let cs = scaling.scale_c(c);
            let ls = scaling.scale_lower(l);
            let us = scaling.scale_upper(u);
            let bs = scaling.scale_b(b);
            let mut sol = solve_lp_cols(cols, m, n, &cs, &ls, &us, &bs, opts);
            // Map the certificate vectors back to the original space (mirrors
            // `solve_lp`), so a caller's safe-bound / Farkas check sees them against
            // the ORIGINAL A/b/bounds rather than the scaled system.
            scaling.unscale_x(&mut sol.x);
            scaling.unscale_dual(&mut sol.dual);
            scaling.unscale_ray(&mut sol.ray);
            // #1935: the scaled audit can pass a point the original LP refuses.
            if optimal_fails_original_audit(&sol, &original, m, n, b, l, u) {
                let alt = solve_lp_cols(original, m, n, c, l, u, b, opts);
                return if retry_decided(&alt) {
                    alt
                } else {
                    downgrade_false_optimal(sol)
                };
            }
            sol
        }
        // Well-conditioned: solve unscaled — bit-identical to `solve_lp`'s `None`
        // branch (`solve_lp_scaled` on the raw view).
        None => solve_lp_cols(cols, m, n, c, l, u, b, opts),
    }
}

/// Warm-started primal solve from an inherited `start` basis (cert:T1.4).
///
/// The incremental McCormick B&B changes only the node's box, so a child LP
/// differs from its parent by a few McCormick row *coefficients* over a *subset*
/// box — the parent's basis is usually still **primal-feasible** but no longer
/// dual-optimal. The dual simplex cannot repair that (it requires dual
/// feasibility on entry — see `dual.rs`), so its warm path rejects the basis and
/// cold-refactorizes. This entry instead runs a **primal** re-solve: it ingests
/// `start`, factorizes it, and — iff the basis is nonsingular AND primal-feasible
/// — skips phase 1 and runs primal phase 2 directly (a handful of pivots). On any
/// doubt (malformed/singular basis, artificial basic, primal-infeasible) it falls
/// back to the full cold two-phase solve. **Sound by construction:** phase 2 from
/// a primal-feasible basis converges to the true LP optimum, and every other case
/// takes the trusted cold path — the warm shortcut can only change speed.
#[allow(clippy::too_many_arguments)]
pub fn solve_lp_cols_warm(
    cols: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: &Basis,
    opts: &SimplexOptions,
) -> LpSolve {
    crate::profile::incr(crate::profile::Ctr::EntryColsWarm);
    // #85: cloned up front for a possible dense retry (see solve_lp_cols).
    let retry_cols = super::linsolve::density_route_retry_available().then(|| cols.clone());
    // `DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE`: the clean-up needs the matrix after the
    // solve consumed it (O(nnz), only with the flag on).
    let wide = wide_cleanup_armed();
    // One copy serves the clean-up and the feral retry (`engine_retry`).
    let saved_cols = (wide || super::linsolve::hfactor_active()).then(|| cols.clone());
    BOUNDS_REFUSAL.set(false);
    let s = Simplex::new_from_cols(cols, m, n, c, l, u, b, opts);
    let sol = with_entry(PrimalEntry::ColsWarm, || match s.run_warm(start) {
        Ok(sol) => sol,
        // Unusable warm basis → the genuine cold two-phase solve on the same
        // matrix (handed back so no clone / no stale state is reused).
        Err(cols_back) => Simplex::new_from_cols(cols_back, m, n, c, l, u, b, opts).run(),
    });
    let mut sol = sol;
    let mut refused = BOUNDS_REFUSAL.replace(false);
    if let Some(cols2) = retry_cols {
        if dense_retry_wanted(&sol, opts) {
            // Cold, never warm from `start`-derived state: after a numerical
            // failure the warm trajectory is exactly what is in doubt.
            sol = dense_retry(sol, || {
                Simplex::new_from_cols(cols2, m, n, c, l, u, b, opts).run()
            });
            refused = BOUNDS_REFUSAL.replace(false);
        }
    }
    let sol = match saved_cols.as_ref().filter(|_| wide) {
        Some(cc) => cleanup_if_refused(sol, refused, || Some(cc.clone()), m, n, c, l, u, b, opts),
        None => sol,
    };
    match saved_cols {
        Some(cc) => engine_retry(sol, opts, || {
            solve_lp_cols_warm(cc, m, n, c, l, u, b, start, opts)
        }),
        None => sol,
    }
}

/// [`solve_lp_cols_warm`] without its cold fallback: `None` when `start` is not a
/// usable primal-feasible warm basis (the caller then keeps its own route). For the
/// clean-up after a cost-perturbed dual solve, whose optimum is primal feasible and
/// only needs its remaining dual infeasibilities priced out (HiGHS removes its cost
/// perturbation and cleans up with the primal simplex the same way).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_lp_cols_warm_only(
    cols: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: &Basis,
    opts: &SimplexOptions,
) -> Option<LpSolve> {
    Simplex::new_from_cols(cols, m, n, c, l, u, b, opts)
        .run_warm(start)
        .ok()
}

/// Whether `x` satisfies the box `l ≤ x ≤ u` and the equalities `A x = b` to a
/// small absolute/relative tolerance. Used as the final feasibility audit before
/// certifying an `Optimal` solve so incremental `x_B` drift (Harris bound
/// excursions, deferred refactorization) cannot return a wrong optimum.
/// Why the final feasibility audit rejected a point — the distinction that
/// decides whether iterative refinement can help (discopt#364).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Feasibility {
    /// Within tolerance on both bounds and `Ax=b`.
    Ok,
    /// A variable sits outside `[l, u]` beyond tolerance. On the degenerate lifted
    /// relaxations this is typically a Harris ratio-test bound *excursion* (the
    /// `delta_tol` δ-expansion letting a basic var settle just past a bound), not a
    /// solve-accuracy problem — so recomputing `x_B` more accurately does **not**
    /// fix it. Refinement is skipped for this kind.
    Bounds,
    /// The `Ax=b` row residual exceeds tolerance — a genuine linear-solve
    /// inaccuracy (accumulated Forrest–Tomlin update error / ill-conditioning),
    /// which a fresh refinement-polished factorization *can* recover.
    Rows,
}

/// Classify a candidate point against its bounds and `Ax=b`. Bounds are checked
/// first, so a point violating *both* reports [`Feasibility::Bounds`] — correct
/// for the recovery decision, since refinement cannot repair a bound excursion
/// even when it repairs the residual.
/// Bucket how far outside its box the audit found a column, as a multiple of the
/// audit's own tolerance (#956 follow-through instrumentation).
#[inline]
fn record_excursion(ratio: f64) {
    crate::profile::incr(if ratio < 10.0 {
        crate::profile::Ctr::AuditExcursionLt10x
    } else if ratio < 1e3 {
        crate::profile::Ctr::AuditExcursionLt1e3x
    } else if ratio < 1e6 {
        crate::profile::Ctr::AuditExcursionLt1e6x
    } else {
        crate::profile::Ctr::AuditExcursionGe1e6x
    });
}

/// #1935: re-check an `Optimal` solve of the EQUILIBRATED LP against the ORIGINAL
/// one, after its point has been unscaled.
///
/// The final audit in `assemble` runs on the scaled system, with a tolerance of
/// `1e-6 * (1 + |bound|)` in scaled units. Equilibration divides column `j`'s value
/// and bounds by its factor `s_j`, so on a column scaled by `s_j` the audit admits
/// about `s_j * 1e-6` in original units. A column that mixes ~1e-14 entries with
/// O(1) ones is scaled by ~1e6: on a captured MINLPLib `pooling_adhya1stp` node LP
/// the engine returned `Optimal` with a basic column 0.0179 below its lower bound,
/// on an LP that is infeasible (`scaled_optimal_is_audited_against_the_original_lp`).
/// `cols`, `b`, `l`, `u` are the ORIGINAL data. Returns `true` when the point fails.
pub(super) fn optimal_fails_original_audit(
    sol: &LpSolve,
    cols: &SparseCols,
    m: usize,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    sol.status == LpStatus::Optimal && point_fails_original_audit(&sol.x, cols, m, n, b, l, u)
}

/// #2125: whether `x` (length `n`, original space) passes [`audit_feasibility`]
/// against the ORIGINAL LP. Unlike [`point_fails_original_audit`] it does not count
/// toward the #1935 `ScaledOptimalOriginalAuditFail` counter, which measures the
/// scaled path alone.
pub(super) fn point_passes_original_audit(
    x: &[f64],
    cols: &SparseCols,
    m: usize,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    x.len() == n && audit_feasibility(cols, m, n, b, l, u, x) == Feasibility::Ok
}

/// PR #2196 review (`DISCOPT_LP_LOGICAL_DUAL_RESCUE`): whether row duals `y` certify
/// the value `obj` of `min cᵀx, A x = b, l ≤ x ≤ u` on the ORIGINAL data, by weak
/// duality: `L(y) = bᵀy + Σ_j min_{x_j ∈ [l_j, u_j]} (c_j − a_jᵀy)·x_j ≤ OPT` for every
/// `y`, so `obj − L(y) ≤ rel_tol·(1 + |obj|)` with `obj` attained by a verified
/// point proves `obj` optimal to that tolerance. Both signs of `y` are tried (any `y`
/// gives a valid `L`, so no sign convention is assumed). The rounding of each
/// `a_jᵀy` is carried as an interval `[d − e, d + e]` (`γ_{nnz+2}`, as the Farkas
/// check does); an open side the interval can select makes `L = −∞` (no
/// certificate) unless the interval is within rounding of zero there.
#[allow(clippy::too_many_arguments)]
pub(super) fn dual_value_certifies_cols(
    y: &[f64],
    cols: &SparseCols,
    n: usize,
    m: usize,
    c: &[f64],
    b: &[f64],
    l: &[f64],
    u: &[f64],
    obj: f64,
    rel_tol: f64,
) -> bool {
    use crate::numeric::gamma;
    if y.len() != m || !obj.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return false;
    }
    let tol = rel_tol * (1.0 + obj.abs());
    for sgn in [1.0f64, -1.0] {
        let ys: Vec<f64> = y.iter().map(|v| sgn * v).collect();
        let mut lval = 0.0f64;
        let mut lerr = 0.0f64;
        for (bi, yi) in b.iter().zip(&ys) {
            lval += bi * yi;
            lerr += (bi * yi).abs();
        }
        lerr *= gamma(m + 1);
        let mut finite = true;
        for j in 0..n {
            let (aty, aty_abs, nnz) = cols.dot_with_magnitude(j, &ys);
            let d = c[j] - aty;
            let e = gamma(nnz + 2) * (aty_abs + c[j].abs());
            // min over t in [d - e, d + e] of min over x_j in [l_j, u_j] of t*x_j
            // (concave in t, so attained at an interval endpoint).
            let mut worst = f64::INFINITY;
            for t in [d - e, d + e] {
                let v = if t > 0.0 {
                    if l[j] <= -INF {
                        f64::NEG_INFINITY
                    } else {
                        t * l[j]
                    }
                } else if t < 0.0 {
                    if u[j] >= INF {
                        f64::NEG_INFINITY
                    } else {
                        t * u[j]
                    }
                } else {
                    0.0
                };
                worst = worst.min(v);
            }
            if worst == f64::NEG_INFINITY {
                finite = false;
                break;
            }
            lval += worst;
        }
        if finite && obj - (lval - lerr) <= tol {
            return true;
        }
    }
    false
}

/// #1945: [`optimal_fails_original_audit`] on a bare point `x` already mapped to the
/// ORIGINAL space, for a caller that keeps its solution in solve coordinates
/// ([`super::scaled_problem::ScaledProblem::verify`]) and unscales only a copy.
pub(super) fn point_fails_original_audit(
    x: &[f64],
    cols: &SparseCols,
    m: usize,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    if x.len() != n {
        return false;
    }
    let fails = audit_feasibility(cols, m, n, b, l, u, x) != Feasibility::Ok;
    if fails {
        crate::profile::incr(crate::profile::Ctr::ScaledOptimalOriginalAuditFail);
    }
    fails
}

/// Whether the #2125 huge-bound routes are on, read once from
/// `DISCOPT_LP_HUGE_BOUND_RELAX`. Default **on**; `0`/`false`/`off` is the opt-out.
///
/// It gates all of #2125 together: the row audit's singleton absorption
/// ([`singleton_absorbs`]), and, on cold CSC solves, the relax-and-verify rounds,
/// the dual cleanup and the active-bound fix
/// (`dual::solve_huge_box_relaxed`). With it off, the engine is the pre-#2125 one
/// byte for byte.
///
/// **Why it is the default, and what would change that.** It turns `ERROR` into
/// a certified answer on LPs with a finite bound in `[1e10, 1e20)`. On the GDPlib
/// `batch_processing` mbigm LPs at `u >= 3e16`, it agreed with HiGHS on 40/40
/// where main agreed on 7-8/40. On the in-repo corpus it reaches 6 instances,
/// only through relaxation-lifted columns, and changes no certified result. It is
/// not graduated by a §5 panel. A panel showing a node-count or wall regression
/// on that class (e.g. `4stufen`, whose 3-node bound loosens 20712 -> 19947)
/// would be the reason to make it default-off.
///
/// An unrecognized value is refused loudly, as for `DISCOPT_LP_DUAL_STALL_BAIL`:
/// a typo in an A/B arm must not quietly measure one arm twice.
pub(crate) fn huge_bound_relax_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_HUGE_BOUND_RELAX").unwrap_or_default();
        parse_huge_bound_relax(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The parse table behind [`huge_bound_relax_enabled`] (unset = on).
pub(crate) fn parse_huge_bound_relax(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "" | "1" | "true" | "True" | "on" | "ON" => Ok(true),
        "0" | "false" | "False" | "off" | "OFF" => Ok(false),
        other => Err(format!(
            "DISCOPT_LP_HUGE_BOUND_RELAX={other:?} is not a recognized value. \
             Use 1/true/on (the default), or 0/false/off for the pre-#2125 path."
        )),
    }
}

/// The final audit's feasibility tolerance: relative to `1 + |bound|` on a finite
/// bound, and to `1 + |b_i|` on a row (see [`audit_feasibility`]).
pub(crate) const AUDIT_FEAS: f64 = 1e-6;

/// #1945: whether every `x[j]` lies in `[l[j], u[j]]` under exactly the bound test
/// of [`audit_feasibility`] (relative [`AUDIT_FEAS`] tolerance, a side at or past
/// the ±INF sentinel skipped), with no counter side effects. Shared so the MILP
/// driver's incumbent acceptance and the LP audit cannot disagree on what "within
/// bounds" means. Compares the first `min(x, l, u)` entries.
pub(crate) fn bounds_hold(l: &[f64], u: &[f64], x: &[f64]) -> bool {
    x.iter().zip(l).zip(u).all(|((&xj, &lj), &uj)| {
        (lj <= -INF || xj >= lj - AUDIT_FEAS * (1.0 + lj.abs().min(INF)))
            && (uj >= INF || xj <= uj + AUDIT_FEAS * (1.0 + uj.abs().min(INF)))
    })
}

/// #1935: the verdict for a scaled `Optimal` the original LP refuses, after the
/// unscaled retry also failed to decide: `Numerical`, with no certificate (the
/// [`LpSolve::dual`] contract is "empty for every other status"). The caller then
/// falls back or branches; it never certifies the point.
pub(super) fn downgrade_false_optimal(mut sol: LpSolve) -> LpSolve {
    sol.status = LpStatus::Numerical;
    sol.dual.clear();
    sol.ray.clear();
    sol
}

/// #1935: whether an unscaled retry of a refused scaled `Optimal` decided the LP.
/// Its own audit ran in original units, so its `Optimal` holds on the original LP.
pub(super) fn retry_decided(alt: &LpSolve) -> bool {
    let decided = matches!(
        alt.status,
        LpStatus::Optimal | LpStatus::Infeasible | LpStatus::Unbounded
    );
    if decided {
        crate::profile::incr(crate::profile::Ctr::ScaledOptimalUnscaledRetryDecided);
    }
    decided
}

fn audit_feasibility(
    cols: &SparseCols,
    m: usize,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    x: &[f64],
) -> Feasibility {
    const FEAS: f64 = AUDIT_FEAS;
    for j in 0..n {
        // A bound at or past the ±INF sentinel is NO bound: the whole engine reads
        // `u[j] >= INF` / `l[j] <= -INF` as "unbounded on that side" (ratio tests,
        // phase-1 setup, the nonbasic-status assignment), so the LP it actually
        // solves leaves that side free and a basic variable may legitimately settle
        // past `1e20`. Comparing against the literal sentinel here audited a
        // *different* LP than the one solved and rejected sound optima: a slack of
        // the standard form `[A | I]` carries `u = 1e20`, and on a declared box just
        // under the sentinel (the default continuous box ±9.999e19) its optimal
        // value `~2e20` tripped this test — the whole solve came back `Numerical`
        // (issue #937). Skip the side that is sentinel-infinite; the finite side is
        // still audited exactly as before.
        //
        // Relative bound tolerance on a finite side: a variable whose bound (and
        // hence value) is large carries proportionally larger floating-point drift,
        // so an absolute 1e-6 would spuriously reject a sound optimum on ill-scaled
        // lifted LPs (variable magnitudes ~1e9). Scale the slack by the bound
        // magnitude, mirroring the relative test already used on the row residual.
        if l[j] > -INF {
            let lo_tol = FEAS * (1.0 + l[j].abs().min(INF));
            if x[j] < l[j] - lo_tol {
                record_excursion((l[j] - x[j]) / lo_tol);
                return Feasibility::Bounds;
            }
        }
        if u[j] < INF {
            let hi_tol = FEAS * (1.0 + u[j].abs().min(INF));
            if x[j] > u[j] + hi_tol {
                record_excursion((x[j] - u[j]) / hi_tol);
                return Feasibility::Bounds;
            }
        }
    }
    // Row activity `A x` accumulated over the sparse columns (O(nnz)), not a dense
    // `m·n` matvec — the lifted relaxations are ~0.3% dense, so this is the
    // difference between milliseconds and seconds on the per-solve audit.
    //
    // Summed with Neumaier compensation, so the accumulated value carries ~`ε|Ax|`
    // of error rather than the naive running sum's `k·ε·Σ|A_ij x_j|`. That is what
    // lets [`row_residual_floor`] forgive only what is UNREPRESENTABLE instead of
    // also having to forgive the summation — see #1335 there.
    //
    // `grain[i]` is the finest step available to row `i`: the smallest
    // `|A_ij| · ulp(x_j)` over its columns, accumulated in the same pass. A column
    // sitting at `0` is NOT skipped here (it was, for the old floor) — its ulp is
    // what says the row can be nudged arbitrarily finely, and skipping it is what
    // let a row full of 1e15 columns forgive a violation of 4.5.
    let mut ax = vec![0.0f64; m];
    let mut comp = vec![0.0f64; m];
    let mut grain = vec![f64::INFINITY; m];
    // #2125: per row, the coarsest-grained SINGLETON column (one nonzero, so it is
    // in this row only) — `(j, A_ij, |A_ij|·ulp(x_j))`. See `singleton_absorbs`.
    let mut single: Vec<Option<(usize, f64, f64)>> = vec![None; m];
    // `DISCOPT_LP_HUGE_BOUND_RELAX=0` keeps the pre-#2125 audit: no absorber.
    let absorb = huge_bound_relax_enabled();
    for j in 0..n {
        let xj = x[j];
        let gj = 2.0 * f64::EPSILON * xj.abs();
        let (rows, vals) = cols.col(j);
        if absorb && rows.len() == 1 && vals[0] != 0.0 {
            let sg = vals[0].abs() * gj;
            let i = rows[0];
            if single[i].is_none_or(|(_, _, g)| sg > g) {
                single[i] = Some((j, vals[0], sg));
            }
        }
        for (k, &i) in rows.iter().enumerate() {
            let aij = vals[k];
            let g = aij.abs() * gj;
            if g < grain[i] {
                grain[i] = g;
            }
            if xj == 0.0 {
                continue;
            }
            // Neumaier: the lost low-order bits of each addition are kept in
            // `comp[i]` and folded back once, after the loop.
            let t = aij * xj;
            let sum = ax[i] + t;
            comp[i] += if ax[i].abs() >= t.abs() {
                (ax[i] - sum) + t
            } else {
                (t - sum) + ax[i]
            };
            ax[i] = sum;
        }
    }
    for i in 0..m {
        let activity = ax[i] + comp[i];
        let resid = activity - b[i];
        if resid.abs() > FEAS * (1.0 + b[i].abs()) + row_residual_floor(grain[i]) {
            if single[i].is_some_and(|(j, a, sg)| singleton_absorbs(resid, a, sg, x[j], l[j], u[j]))
            {
                crate::profile::incr(crate::profile::Ctr::AuditRowsSingletonAbsorbed);
                continue;
            }
            return Feasibility::Rows;
        }
    }
    Feasibility::Ok
}

/// Whether a row's residual `resid` is absorbed by one of its **singleton**
/// columns `j` (`A_ij = a`, at `x_j`, box `[l_j, u_j]`, grain `sg = |a|·ulp(x_j)`):
/// the residual is within that column's own representability, and moving the
/// column by `−resid / a` to zero it keeps it inside its box (#2125).
///
/// **Why the row's minimum grain is not enough.** [`row_residual_floor`] asks
/// whether *some* column in the row can resolve the residual on the `f64` grid,
/// and takes the finest. That is right for a column that lives in this row alone,
/// and wrong for one that does not: moving a column shared with other rows breaks
/// those rows. The case it misses is the commonest one in the standard form. A
/// `≤` row `a·x_k + Σ (moderate) + s = b` whose structural `x_k` sits at a large
/// bound (`1e11` and up, measured) puts its slack `s` basic at `~|a·x_k|`, and the
/// exact vertex value of `s` is not an `f64`: its nearest neighbour leaves a
/// residual of up to `ulp(s)/2`, which passes `1e-6·(1 + |b|)` once
/// `|s| > ~1e10`. The moderate columns set the row's minimum grain to `~1e-15`, so
/// the floor forgave nothing and a sound optimum came back `Numerical` (#2125:
/// ERROR from `~1e11` on a multi-row LP, where the 2-column #937 fixture had every
/// column huge and so a large minimum grain).
///
/// **Why this is sound.** The slack absorbs the residual exactly in real
/// arithmetic, touches no other row (it has no other nonzero), and stays in its
/// box (checked, under the audit's own bound tolerance). So the reported point is
/// within `|resid / a| ≤ 4ε·|x_j|` — a few ulps, in ONE coordinate — of a point
/// satisfying every row the audit checks. That is the representability argument
/// #937's floor already makes, applied to the column that can actually move.
///
/// **What it still refuses.** It never forgives more than two ulps of the
/// absorbing column, so drift (a relative error far above `ε`) is rejected as
/// before. And #1335's infeasible witness is untouched: its slacks sit at `0`,
/// whose grain is `0`, so nothing is forgiven there.
#[inline]
fn singleton_absorbs(resid: f64, a: f64, sg: f64, xj: f64, lj: f64, uj: f64) -> bool {
    if resid.abs() > row_residual_floor(sg) {
        return false;
    }
    let moved = xj - resid / a;
    (lj <= -INF || moved >= lj - AUDIT_FEAS * (1.0 + lj.abs().min(INF)))
        && (uj >= INF || moved <= uj + AUDIT_FEAS * (1.0 + uj.abs().min(INF)))
}

/// Floor on a row residual that no representable `x` can beat: the finest step
/// the row's own columns can take, `grain = min_j |A_ij| · ulp(x_j)`.
///
/// **What it forgives.** `Ax = b` is asked of `f64` columns, so the row activity
/// does not live on the reals — it lives on a grid. Moving column `j` by its last
/// bit changes the activity by `|A_ij| · ulp(x_j)`, so the finest adjustment the
/// row admits at all is the smallest of those. A residual below it is not evidence
/// of anything: no representable `x` can do better. #937 is exactly that case —
/// the vertex of `−z₀ − z₁ + s = −1` at `z = (u, u)` needs `s = 2u − 1`, which for
/// `2u > 2⁵³` is simply not an `f64` and rounds to `2u`, leaving residual `1`
/// against a grain of `ulp(2u) ≥ 4`. A sound optimum came back `Numerical` on every
/// box in `[1e16, 1e20)` until this floor existed.
///
/// **What it must NOT forgive, and why the shape changed (#1335).** The floor used
/// to be `8·k·ε·Σ_j|A_ij x_j|` — a bound on the round-off of *summing* the row,
/// scaled by the row's total magnitude. Two columns at `1e15` bought it `≈ 7.1`
/// of slack, so `x − y ≤ 1` ∧ `x − y ≥ 10` over `x, y ∈ [1e15, 3e15]` — infeasible
/// by inspection, minimum total violation `9` — passed the audit at `x − y = 5.5`,
/// violating BOTH rows by `4.5`, and the LP certified `optimal` with
/// `gap_certified = true`. Summing `Σ|A_ij x_j|` is wrong twice over: a row can be
/// large-activity and still perfectly able to resolve a small residual (here the
/// slack sits at `0`, whose ulp is nothing), and the summation error it was
/// bounding is now removed at the source by compensated accumulation rather than
/// forgiven. Taking the MINIMUM asks the question that actually decides the case —
/// *can any column absorb this?* — instead of the question that does not.
///
/// The `2.0` is one ulp of headroom over `grain` itself, so a residual exactly at
/// the grid spacing is forgiven rather than sitting on the boundary.
///
/// It is a floor, never a widening of the ordinary regime: a well-scaled row has
/// `grain ~ 1e-16`, far below the `1e-6` absolute term, and any row holding a
/// column at `0` has `grain = 0` and keeps the plain absolute test. It stays
/// orders of magnitude tighter than the drift the audit exists to catch (a
/// Forrest–Tomlin update error or an ill-conditioned basis moves `x` by *relative*
/// amounts far above `ε`).
#[inline]
fn row_residual_floor(grain: f64) -> f64 {
    if grain.is_finite() {
        2.0 * grain
    } else {
        0.0
    }
}

/// True when `d` is a certified primal unbounded ray of `{A d = 0, l <= x <= u}`
/// under `cost`: `A d = 0` relative to each row's accumulation, `cᵀd < 0`, and the
/// box recedes on every coordinate `d` moves. Entries at or below the ray's roundoff
/// floor and sub-`tol` entries against a finite bound are zeroed in place, so `d` is
/// the vector checked. Increments a rejection counter naming the condition that
/// failed. Used by the primal loop on the LP it solves
/// ([`Simplex::ray_certifies_unbounded`]) and on original data by callers that take
/// an `Unbounded` verdict from an equilibrated solve (`cold_dual_csc`, #2747).
#[allow(clippy::too_many_arguments)]
pub(crate) fn primal_ray_certifies_cols(
    d: &mut [f64],
    cols: &SparseCols,
    m: usize,
    n: usize,
    cost: &[f64],
    l: &[f64],
    u: &[f64],
    tol: f64,
) -> bool {
    if d.len() != n || !d.iter().all(|v| v.is_finite()) {
        crate::profile::incr(crate::profile::Ctr::UnboundedRejectRowResidual);
        return false;
    }
    // #2747: an entry at or below the ray's roundoff floor, `ε·max|d|`, is FTRAN
    // noise, not a coordinate of the direction (the #1597 rescue below draws the
    // same line for `α`). Left in, it fails the *relative* row test whenever it is
    // the only term in its row: measured on `gas11` (HiGHS `check/instances`,
    // unbounded), max|d| = 82.7, so the floor is 1.8e-14, and a free column
    // carried d_j = -1.07e-14 alone in its row, a relative residual of 1. The ray
    // was refused, the LP ended `Numerical`, and the dense and feral retries
    // re-ran the whole solve four times per entry (3,456 phase-1 pivots instead
    // of 846). Zeroing them is not a relaxation of the certificate: the vector
    // checked below, and exported as the ray, is the cleaned one, and every
    // remaining condition (`A d = 0` relative to each row's accumulation,
    // `cᵀd < 0`, recession) is checked on it unchanged. The floor scales with
    // the ray, so a ray's acceptance still does not depend on its length.
    let dmax = d.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let roundoff = f64::EPSILON * dmax;
    for v in d.iter_mut() {
        if *v != 0.0 && v.abs() <= roundoff {
            *v = 0.0;
            crate::profile::incr(crate::profile::Ctr::UnboundedRayRoundoffZeroed);
        }
    }
    // Recession first, and exactly (#1597 review): a coordinate that moves
    // against a finite bound — by any amount — is not a recession direction.
    // The ratio test ignores `|α_i| <= tol`, so a basic column with a finite
    // bound can carry a sub-`tol` ray entry; the old check let it through with
    // the same `tol`, and on the #1597 random-LP panel that certified 11
    // bounded LPs as unbounded (exact-rational oracle), 5 of them reached
    // through #1595's sub-tol pivots. Such an entry is set to zero; if the
    // ray was only a ray *because of* it, the row residual below no longer
    // closes and the ray is refused. An entry above `tol` is refused outright.
    for j in 0..n {
        let against = (d[j] > 0.0 && u[j] < INF) || (d[j] < 0.0 && l[j] > -INF);
        if against {
            if d[j].abs() > tol {
                crate::profile::incr(crate::profile::Ctr::UnboundedRejectBox);
                return false;
            }
            d[j] = 0.0;
        }
    }
    // `A d` alongside the magnitude bounding its rounding. Per #1017 the
    // *result* of a cancelling sum says nothing about that sum's error, so the
    // margin is built from the accumulation, not from `r[i]`.
    let mut r = vec![0.0f64; m];
    let mut r_abs = vec![0.0f64; m];
    for j in 0..n {
        let dj = d[j];
        if dj == 0.0 {
            continue;
        }
        let (rows, vals) = cols.col(j);
        for (&i, &a) in rows.iter().zip(vals) {
            let t = a * dj;
            r[i] += t;
            r_abs[i] += t.abs();
        }
    }
    for i in 0..m {
        // Relative to the row's own accumulation only. The former `1 + r_abs`
        // floor made the test absolute for a short ray: a residual of 1.6e-11
        // against an accumulation of 3.2e-11 (relative 0.5) passed. A ray's
        // scale is arbitrary, so its acceptance must not depend on it.
        if r[i].abs() > RAY_CERT_REL * r_abs[i] {
            crate::profile::incr(crate::profile::Ctr::UnboundedRejectRowResidual);
            return false;
        }
    }
    // In exact arithmetic `cᵀd = dir·d_q`, the entering reduced cost, which
    // pricing already required to be `< −tol`. Recomputing it from `c` is
    // therefore a cross-check of the btran that produced that reduced cost
    // against the ftran that produced `α`. An all-zero `d` (no nonzero at all)
    // lands here with `cd = 0` and is refused.
    let mut cd = 0.0f64;
    let mut cd_abs = 0.0f64;
    for j in 0..n {
        let t = cost[j] * d[j];
        cd += t;
        cd_abs += t.abs();
    }
    if !(cd < 0.0 && cd.abs() > RAY_CERT_REL * cd_abs) {
        crate::profile::incr(crate::profile::Ctr::UnboundedRejectObjective);
        return false;
    }
    // Recession was enforced exactly at the top (`INF` is the sentinel `1e20`,
    // so the comparison there is against the *bound*, never a product).
    true
}

/// Relative slack allowed when certifying a primal unbounded ray (`ray_certifies_unbounded`).
///
/// Deliberately *not* `gamma(nnz)`: the residual `A d` carries the error of the LU
/// solve that produced `α = B⁻¹A_q`, which is orders of magnitude above the
/// summation rounding `γ` bounds. `1e-7` relative is loose enough that a ray from a
/// healthy factorization certifies, and tight enough that the breakdown this guard
/// exists for — `|A d| = 1.0` against an accumulation of `1.0`, a relative residual
/// of 1 — is refused by a factor of 10⁷. A genuine unbounded ray rejected here means
/// the factorization is that badly wrong, in which case `Numerical` is the right
/// verdict on its own merits.
const RAY_CERT_REL: f64 = 1e-7;

/// A reduced cost is *real* — not rounding noise — when it is larger than this
/// fraction of the magnitudes it was computed from, `|c_j| + Σ_i |a_ij·y_i|`
/// (#1595). Noise in `d_j = c_j − A_jᵀy` is the dot product's own rounding plus
/// the error in `y = B⁻ᵀc_B`, both relative to that sum; `1e-6` covers a basis
/// condition number up to ~1e10 before noise can pass for signal. The #1595
/// reduced costs are not cancellations at all (`c_j = 0`, one term), so they sit
/// at relative size 1 and clear this by six orders of magnitude.
pub(super) const SUBTOL_NOISE_REL: f64 = 1e-6;

/// Objective decrease, relative to `1 + |obj|`, that a single pivot on a
/// sub-`tol` reduced cost must be able to make before the vertex is refused as
/// optimal (#1595). Ten times tighter than the `1e-6·(1+|opt|)` a bound is held
/// to downstream, and far above any rounding in `obj` itself.
pub(super) const SUBTOL_IMPACT_REL: f64 = 1e-7;

/// The objective decrease below which a sub-`tol` reduced cost is accepted as
/// optimal at objective value `obj` (see [`SUBTOL_IMPACT_REL`]).
#[inline]
pub(super) fn subtol_impact_floor(obj: f64) -> f64 {
    SUBTOL_IMPACT_REL * (1.0 + obj.abs())
}

/// The columns a pricing pass at the absolute `tol` may have wrongly called
/// optimal (#1595): nonbasic real columns (the first `n_real`) whose reduced cost
/// is wrong-signed, clears [`SUBTOL_NOISE_REL`], and could move the objective by
/// more than `floor` if the column were free to travel its whole box — i.e.
/// `|d_j|·room_j > floor`, `room_j` the distance to the column's far bound in the
/// improving direction (`∞` on an open side). Returned as `(j, d_j, room_j)`.
///
/// Why an objective-impact test and not a smaller `tol`: pricing compares `d_j`
/// with an absolute `1e-9`, which is a statement about `d_j` alone, while the
/// quantity optimality is about is the objective change `|d_j|·t` a pivot makes.
/// On the #1595 witness `min −x s.t. 7.5e9·x − y ≤ 0`, `x ∈ [0,1]`, `y ≥ 0`, the
/// open column `y` has `d_y = −1/7.5e9` — below `tol` in the original space AND
/// after equilibration — and its step to `x = 1` is `7.5e9`: the pivot is worth
/// the whole objective, `1`. No per-column rescaling of `tol` sees that without
/// the step: a cost-scale-relative `tol` is defeated by one unrelated column with
/// an O(1) cost (the mixed-cost witness of the #1597 review), and the unscaled
/// `d_y` is itself sub-`tol`. `room_j` here is only an upper bound on the step —
/// the cheap prefilter; the caller measures the true ratio-test step.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn subtol_candidates(
    cols: &SparseCols,
    n_real: usize,
    cost: &[f64],
    lb: &[f64],
    ub: &[f64],
    stat: &[i8],
    y: &[f64],
    floor: f64,
) -> Vec<(usize, f64, f64)> {
    subtol_scan(cols, n_real, cost, lb, ub, stat, y, floor).0
}

/// [`subtol_candidates`], plus the **suspects**: wrong-signed columns that clear
/// the impact floor but were set aside by the [`SUBTOL_NOISE_REL`] test alone
/// (#1953). The noise test is a guess about `y`'s error, not a measurement of
/// it, and an exact `d_j` can sit below it: on `min -x + (1 - 2^-32) y`,
/// `x - y = 0`, `x, y in [2^30, 2^31]`, `d = -2^-32` is computed without any
/// rounding, the column can move `2^30`, and the pivot is worth 0.25 -- yet
/// `|d| = 2.3e-10 <= 1e-6 * 2`. A suspect is never pivoted on as is; see
/// [`Simplex::subtol_entering`] and [`subtol_suspects_matter`].
/// A [`subtol_scan`] entry: `(column, reduced cost, room)`.
pub(super) type SubtolCand = (usize, f64, f64);

#[allow(clippy::too_many_arguments)]
pub(super) fn subtol_scan(
    cols: &SparseCols,
    n_real: usize,
    cost: &[f64],
    lb: &[f64],
    ub: &[f64],
    stat: &[i8],
    y: &[f64],
    floor: f64,
) -> (Vec<SubtolCand>, Vec<SubtolCand>) {
    subtol_scan_with(
        cols,
        n_real,
        cost,
        lb,
        ub,
        stat,
        y,
        floor,
        subtol_noise_global_enabled(),
    )
}

/// [`subtol_scan`] with the #2115 noise scale passed explicitly (`global`), so a
/// test can exercise both arms in one process.
#[allow(clippy::too_many_arguments)]
fn subtol_scan_with(
    cols: &SparseCols,
    n_real: usize,
    cost: &[f64],
    lb: &[f64],
    ub: &[f64],
    stat: &[i8],
    y: &[f64],
    floor: f64,
    global: bool,
) -> (Vec<SubtolCand>, Vec<SubtolCand>) {
    let (mut out, mut suspects) = (Vec::new(), Vec::new());
    if !(floor.is_finite() && floor > 0.0) {
        return (out, suspects);
    }
    // #2115: the scale `y` is known to. Its error comes from solving `Bᵀy = c_B`
    // and is relative to `‖y‖∞` (times the basis conditioning), not to whichever
    // entries a column happens to touch.
    let ymax = if global {
        y.iter().fold(0.0f64, |a, v| a.max(v.abs()))
    } else {
        0.0
    };
    for j in 0..n_real {
        if stat[j] == BASIC {
            continue;
        }
        let (lo_inf, hi_inf) = (lb[j] <= -INF, ub[j] >= INF);
        if !lo_inf && !hi_inf && ub[j] - lb[j] <= 0.0 {
            continue; // fixed: no room to move
        }
        let (ay, mag, _) = cols.dot_with_magnitude(j, y);
        let dj = cost[j] - ay;
        let improving = if lo_inf && hi_inf {
            dj != 0.0 // a free column improves either way
        } else {
            (stat[j] == AT_LOWER && dj < 0.0) || (stat[j] == AT_UPPER && dj > 0.0)
        };
        if !improving {
            continue; // optimal-signed
        }
        let room = if lo_inf || hi_inf {
            f64::INFINITY
        } else {
            ub[j] - lb[j]
        };
        if dj.abs() * room <= floor {
            continue;
        }
        // The local terms `mag = Σ|a_ij·y_i|` alone under-state the noise when the
        // rows a column touches carry `y_i` that are themselves rounding residue
        // of a much larger `y`: a single-entry slack has `d_j = −a·y_i`, always
        // "relative size 1" locally, however small `y_i` is. Measured on the
        // MINLPLib `m6` final OA master (#2115): `d_j` of −4e-16..−8e-15 on open
        // slacks (‖y‖∞ = 12..192) were taken as real; their room is infinite, so
        // the primal entered one, the unblocked ray had `cᵀd = 0` exactly and was
        // rightly refused, and the dual's correct `Optimal` came back `Numerical`
        // (`WarmSubtolRepairFailed`) on 8 node LPs. `‖a_j‖₁·‖y‖∞` is the scale of
        // `y`'s error as it reaches `d_j`. Such a column is not dropped: it becomes
        // a suspect, settled by the NS bound and dual refinement (#1953) like any
        // other, so a genuine sub-`tol` reduced cost still enters.
        let mut scale = mag;
        if ymax > 0.0 {
            let a1: f64 = cols.col(j).1.iter().map(|a| a.abs()).sum();
            scale = scale.max(a1 * ymax);
        }
        if dj.abs() <= SUBTOL_NOISE_REL * (cost[j].abs() + scale) {
            suspects.push((j, dj, room)); // possibly rounding; verify before use
        } else {
            out.push((j, dj, room));
        }
    }
    (out, suspects)
}

/// Whether [`subtol_scan`]'s noise test measures a reduced cost against the
/// scale of `y`'s error, `‖a_j‖₁·‖y‖∞`, as well as against its own terms
/// (`DISCOPT_SUBTOL_NOISE_GLOBAL`, read once; #2115). **Default ON**; `=0`
/// restores the local-terms-only test exactly. See the comment at its use.
///
/// Graduated 2026-11-03 **by owner decision as a verdict fix**, not on §5's
/// net-positive bar, which its panel did not meet. Panel
/// (`discopt_benchmarks/scripts/issue2115_graduation_panel.py --flag
/// DISCOPT_SUBTOL_NOISE_GLOBAL`, 91 instances, 60 s, default route, `pyscipopt`
/// blocked; data `docs/dev/data/2115-ns-project/`): *cert-clean* -- 951 checks,
/// 0 violations, no bound looser where it ran; noise-driven sub-`tol` pivots
/// suppressed 22 times on 4 instances, false `Numerical` verdicts on the `m6` /
/// `m7` masters 13 -> 0 and 6 -> 0. *Outcome-neutral* -- certified 64 -> 64, wall
/// flat. The case for shipping it anyway: OFF throws away a dual simplex's
/// correct `Optimal` for a `Numerical` built on a pivot whose reduced cost is
/// rounding residue (on `ex14_1_7` that pivot made the objective worse and its
/// LP then failed the audit); ON settles such a column through the #1953
/// verification instead, and a genuine sub-`tol` reduced cost still enters.
fn subtol_noise_global_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_SUBTOL_NOISE_GLOBAL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| !matches!(v.trim(), "0" | "false" | "False"))
            .unwrap_or(true)
    })
}

/// Whether the suspects of [`subtol_scan`] can matter at objective `obj`: true
/// when the Neumaier-Shcherbina bound from `y` (rigorous since #1956) does not
/// certify `obj` to within `floor`. When it does, no column -- noise or not --
/// can improve the objective by more than `floor`, and the vertex is optimal at
/// that tolerance whatever the suspects' true signs. Only a failed certificate
/// pays for the dual refinement that settles them (#1953).
///
/// With `ladder` (`SimplexOptions::subtol_ladder`), two more rigorous bounds are
/// tried before declaring the vertex uncertified, the cheap rungs of the B&B
/// driver's own node-bound ladder (`node_ns_bound`): the NS bound over the box with
/// each open single-entry slack's upper side closed by the bound its own row
/// implies ([`slack_upper_bounds`]; every feasible point lies in that box, so the
/// bound over it is still a lower bound on the LP), and the NS bound from the
/// open-column dual repair (`scaled_dual_for_open_columns_csc`, valid for any dual).
/// Measured on neos-911970 (2,000 nodes): 2,730 repairs from this check alone,
/// 374k primal pivots, the repaired objective equal to the dual's to 1e-12 in
/// 2,380 of them -- the vertex was optimal, only the plain bound could not say so
/// (open slacks with reduced costs of -1e-15 times infinite room).
#[allow(clippy::too_many_arguments)]
pub(super) fn subtol_suspects_matter(
    cols: &SparseCols,
    m: usize,
    n_real: usize,
    cost: &[f64],
    lb: &[f64],
    ub: &[f64],
    b: &[f64],
    y: &[f64],
    obj: f64,
    floor: f64,
    ladder: bool,
) -> bool {
    let (col_ptr, row_idx, vals) = cols.raw();
    if col_ptr.len() < n_real + 1 || y.len() != m || b.len() < m {
        return true;
    }
    // NaN gap counts as "can matter": only a proven `obj - g <= floor` clears it.
    let certifies = |g: Option<f64>| {
        g.is_some_and(|g| {
            matches!(
                (obj - g).partial_cmp(&floor),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            )
        })
    };
    let ns = |y: &[f64], lb: &[f64], ub: &[f64]| {
        super::refine::ns_safe_bound_csc(
            y,
            &cost[..n_real],
            &col_ptr[..n_real + 1],
            row_idx,
            vals,
            m,
            n_real,
            &b[..m],
            &lb[..n_real],
            &ub[..n_real],
        )
    };
    if certifies(ns(y, lb, ub)) {
        return false;
    }
    if !ladder || lb.len() < n_real || ub.len() < n_real || cols.ncols() < n_real {
        return true;
    }
    crate::profile::incr(crate::profile::Ctr::SubtolLadderTried);
    // Rung 1: open single-entry slacks closed by the bound their row implies.
    let sub = slack_upper_bounds(cols, m, n_real, b, lb, ub);
    let mut ub2 = ub[..n_real].to_vec();
    let mut closed = false;
    for j in 0..n_real {
        if ub2[j] >= INF && sub[j] < INF {
            ub2[j] = sub[j];
            closed = true;
        }
    }
    if closed && certifies(ns(y, &lb[..n_real], &ub2)) {
        crate::profile::incr(crate::profile::Ctr::SubtolLadderCertified);
        return false;
    }
    // Rung 2: the open-column dual repair, over the original and the closed box.
    if let Some(y2) = super::refine::scaled_dual_for_open_columns_csc(
        y,
        &cost[..n_real],
        &col_ptr[..n_real + 1],
        row_idx,
        vals,
        n_real,
        &lb[..n_real],
        &ub[..n_real],
    ) {
        if certifies(ns(&y2, lb, ub)) || (closed && certifies(ns(&y2, &lb[..n_real], &ub2))) {
            crate::profile::incr(crate::profile::Ctr::SubtolLadderCertified);
            return false;
        }
    }
    true
}

// The dot-product error factor lives in `crate::numeric` so the reduced-cost fixing
// paths share this definition instead of re-deriving a factor each (#1409).
use crate::numeric::gamma;

/// `v` nudged upward by a few ulps, covering the rounding of the handful of
/// operations that produced it. Used where only an *upper* bound on `v` is sound
/// (the recovered slack bounds); `+∞`/NaN pass through as `+∞`, which the caller
/// treats as "not recoverable".
#[inline]
fn round_up(v: f64) -> f64 {
    if !v.is_finite() {
        return INF;
    }
    v + 4.0 * f64::EPSILON * v.abs()
}

/// Recover finite, *valid* upper bounds for the **slack** columns of the standard
/// form (discopt C-39, generalized). A Farkas ray has row multipliers whose reduced
/// cost on a slack `s ∈ [0, ∞)` selects its open upper side, collapsing the
/// Neumaier–Shcherbina `g₀` to `−∞` — so a genuine infeasibility whose ray touches a
/// slack would fail to certify. A slack is a **single-entry** column: one nonzero
/// `a` in some row `i` (`Σ_{k≠j} A_ik x_k + a·s_j = b_i`), so
/// `s_j = (b_i − Σ_{k≠j} A_ik x_k) / a`, and its maximum over the box is
/// `(b_i − min_x Σ_{k≠j} A_ik x_k)/a` for `a > 0` or
/// `(b_i − max_x Σ_{k≠j} A_ik x_k)/a` for `a < 0` (dividing by the negative `a`
/// flips the extreme).
///
/// The coefficient `a` is **general** (not just `±1`): geometric-mean equilibration
/// scales each `≤`/`≥` slack column by its row/col factor (the AMP trig-square rows
/// yield `−0.5` surplus slacks). The "other columns" sum is over **all** columns
/// except `j` — structural *and* the many-entry slack-region columns — because the
/// crate's standard form is not a clean `[A | ±I]`; the sum uses each column's own
/// box (`min_x a·x = a·l` if `a>0` else `a·u`). We track, per row and per side, how
/// many columns are **open** (unbounded on the extreme); a slack's bound is
/// recoverable iff the only open column on the needed side is the slack itself
/// (`open_count == 1` and this `j` is that open column) or there are none
/// (`open_count == 0`). Otherwise `+∞` (the check bails that sign, conservative).
///
/// One pass (no iterative-FBBT division roundoff) and superset-preserving (removes
/// only already-infeasible points), so it can never make a *feasible* LP certify:
/// sound by construction. Returns the slack upper bounds (`+∞` where not
/// recoverable).
///
/// **The returned bound is rounded up, not "exact"** (#1017). `min_other`/`max_other`
/// are floating-point row sums over every column of the row, so the recovered
/// `(b_i − min_other)/a` carries their rounding; the bound is only *valid* — and the
/// certificate built on it only *rigorous* — if that rounding is added back. Each
/// bound is therefore inflated by `γ_{k+1}·Σ|a_ik·bnd_k| / |a|` (the row-sum error
/// bound) plus a few ulps for the subtraction and division. A **larger** upper bound
/// is free soundness here: it can only enlarge the box, hence only enlarge `g₀`'s
/// box-maximum term, hence only *weaken* a certificate.
fn slack_upper_bounds(
    cols: &SparseCols,
    m: usize,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> Vec<f64> {
    // Per-row min/max of `Σ_k A_ik x_k` over the box, accumulated over EVERY column
    // (structural and slack-region) from that column's own bounds. `open_min/max`
    // counts how many columns are unbounded on that extreme; `min/max_ax` sums the
    // finite ones. To bound a single-entry slack `j` we need the sum over the OTHER
    // columns, obtained by removing `j`'s own contribution below.
    let mut min_ax = vec![0.0f64; m];
    let mut max_ax = vec![0.0f64; m];
    let mut open_min = vec![0u32; m];
    let mut open_max = vec![0u32; m];
    // Magnitudes and term counts of those two accumulations, per row — what the
    // `γ_k·Σ|terms|` bound on their rounding needs (#1017). Without them the
    // recovered bound is a bare float with unrepresented error.
    let mut min_abs = vec![0.0f64; m];
    let mut max_abs = vec![0.0f64; m];
    let mut min_cnt = vec![0usize; m];
    let mut max_cnt = vec![0usize; m];
    for j in 0..n {
        let (rows, vals) = cols.col(j);
        for (k, &i) in rows.iter().enumerate() {
            let a = vals[k];
            if a == 0.0 {
                continue;
            }
            // min side: a>0 → a·l_j (open if l_j = −∞); a<0 → a·u_j (open if u_j=+∞)
            if a > 0.0 {
                if l[j] <= -INF {
                    open_min[i] += 1;
                } else {
                    min_ax[i] += a * l[j];
                    min_abs[i] += (a * l[j]).abs();
                    min_cnt[i] += 1;
                }
                if u[j] >= INF {
                    open_max[i] += 1;
                } else {
                    max_ax[i] += a * u[j];
                    max_abs[i] += (a * u[j]).abs();
                    max_cnt[i] += 1;
                }
            } else {
                if u[j] >= INF {
                    open_min[i] += 1;
                } else {
                    min_ax[i] += a * u[j];
                    min_abs[i] += (a * u[j]).abs();
                    min_cnt[i] += 1;
                }
                if l[j] <= -INF {
                    open_max[i] += 1;
                } else {
                    max_ax[i] += a * l[j];
                    max_abs[i] += (a * l[j]).abs();
                    max_cnt[i] += 1;
                }
            }
        }
    }
    let mut sub = vec![INF; n];
    for j in 0..n {
        // A slack is a single-entry column. Anything else keeps `+∞` (the check then
        // conservatively bails that sign), so a caller whose matrix is not this
        // standard form can never get an unsound bound.
        let (rows, vals) = cols.col(j);
        if rows.len() != 1 {
            continue;
        }
        let i = rows[0];
        let a = vals[0];
        if a.abs() < 1e-30 {
            continue;
        }
        // `s_j = (b_i − Σ_{k≠j} A_ik x_k)/a`. Maximizing s_j needs min (a>0) / max
        // (a<0) of the OTHER columns' row sum. Remove j's own contribution to the
        // row min/max (`j` is finite on the min side iff a>0? — compute exactly),
        // and require every remaining column on that side be finite.
        if a > 0.0 {
            // min side: j contributes a·l_j (finite, since a>0 and l_j finite makes
            // it counted in min_ax; if l_j = −∞ it was counted in open_min). Other
            // columns finite iff removing j clears the min side: open_min[i] must be
            // 0 (j finite here) or exactly 1 with that one being j (j open here).
            let (j_open, j_term) = if l[j] <= -INF {
                (true, 0.0)
            } else {
                (false, a * l[j])
            };
            let others_finite = if j_open {
                open_min[i] == 1
            } else {
                open_min[i] == 0
            };
            if others_finite {
                let min_other = min_ax[i] - j_term;
                // `min_other_true ≥ min_other − err` (the `+1` term covers removing
                // `j`'s own contribution), so the *largest* the slack can be is
                // `(b_i − (min_other − err))/a`. Rounding up is the conservative side.
                let err = gamma(min_cnt[i] + 1) * min_abs[i];
                sub[j] = round_up((b[i] - (min_other - err)) / a);
            }
        } else {
            // a<0. max side: j contributes a·l_j (a<0 → j finite iff l_j finite).
            let (j_open, j_term) = if l[j] <= -INF {
                (true, 0.0)
            } else {
                (false, a * l[j])
            };
            let others_finite = if j_open {
                open_max[i] == 1
            } else {
                open_max[i] == 0
            };
            if others_finite {
                let max_other = max_ax[i] - j_term;
                // `max_other_true ≤ max_other + err`, and dividing by `a < 0` flips:
                // the largest the slack can be is `(b_i − (max_other + err))/a`.
                let err = gamma(max_cnt[i] + 1) * max_abs[i];
                sub[j] = round_up((b[i] - (max_other + err)) / a);
            }
        }
    }
    sub
}

/// Whether the candidate ray `y` is a *verified* Farkas certificate that
/// `A x = b, l ≤ x ≤ u` (standard form over the first `n` columns) is empty
/// (discopt C-39). The system is infeasible iff some free-sign `y` has `bᵀy`
/// strictly above the box-maximum of `(Aᵀy)ᵀx` — the `c = 0` Neumaier–Shcherbina
/// safe bound `g₀(y) > 0`. Both `±y` are tried (the ray is known up to sign) with a
/// margin that bounds the rounding of every accumulation actually performed, keeping
/// the strict inequality rigorous.
/// A **slack** column `[0, ∞)` whose open upper side is selected would collapse `g₀`
/// to `−∞`; an upper bound recovered from its defining row
/// ([`slack_upper_bounds`], covering both `+1` and `−1` surplus slacks) makes the
/// term finite, so a genuine infeasibility whose ray touches either a `≤`-slack or a
/// `≥`-surplus-slack still certifies (mirrors the Python boundary's
/// `_farkas_certified_std`; keeps the engine from returning `Numerical` where the
/// cold/Python path rigorously fathoms). Sound: the slack bound is
/// superset-preserving, so it can never make a *feasible* LP certify. A genuinely
/// open *structural* side (none on these lifted relaxations) bails the sign.
///
/// #1355: when the ray as computed does not certify, and
/// `DISCOPT_FARKAS_RAY_CLEANUP` is on, the verifier is re-run once on a copy of
/// `y` with its rounding-noise entries zeroed ([`farkas_ray_certifies_cleaned`]).
/// [`farkas_ray_certifies_cols`] without its exact-rational rung: the raw and the
/// cleaned floating-point checks only. For a leaving row whose violation is already
/// at the noise level (`dual_noise_rows`), where a failure to certify is answered by
/// tolerating the row (the bound taken is still the NS bound on the duals), so the
/// exact decision -- measured at ~4 ms per call on p0201's 134x323 node LP, 2,518
/// calls per 100 nodes -- cannot change what is returned soundly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn farkas_ray_certifies_cols_float(
    y: &[f64],
    cols: &SparseCols,
    n: usize,
    m: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    farkas_ray_certifies_support(y, None, &mut None, cols, n, m, b, l, u)
}

/// [`farkas_ray_certifies_cols_float`] for many rays of one LP.
///
/// One LP can have thousands of such rows, so the caller passes what does not change
/// between them (#2795): `support`, the ascending nonzero rows of `y` and the ascending
/// columns with an entry in one of them (any other row or column adds exactly 0 to every
/// sum below; `None` = all of them), and `slack_ub`,
/// the cache of [`slack_upper_bounds`] of this LP. Neither changes the answer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn farkas_ray_certifies_support(
    y: &[f64],
    support: Option<(&[usize], &[usize])>,
    slack_ub: &mut Option<Vec<f64>>,
    cols: &SparseCols,
    n: usize,
    m: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    if farkas_ray_certifies_on(y, support, slack_ub, cols, n, m, b, l, u) {
        return true;
    }
    let ok = farkas_ray_cleanup_enabled()
        && farkas_ray_cleaned(y, FARKAS_RAY_NOISE_REL)
            .is_some_and(|yc| farkas_ray_certifies_on(&yc, support, slack_ub, cols, n, m, b, l, u));
    if ok {
        crate::profile::incr(crate::profile::Ctr::FarkasCleanupRescue);
    }
    ok
}

/// `deadline` is the calling solve's: the exact rung refuses once it passes (#2676). The
/// float checks, one pass over the matrix each, always run.
#[allow(clippy::too_many_arguments)]
pub(super) fn farkas_ray_certifies_cols(
    deadline: Option<crate::clock::Instant>,
    y: &[f64],
    cols: &SparseCols,
    n: usize,
    m: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    // #2225: a certified ray is adopted only by the call that produced it.
    super::farkas_exact::clear_certified_ray();
    if farkas_ray_certifies_raw(y, cols, n, m, b, l, u) {
        return true;
    }
    if farkas_ray_cleanup_enabled()
        && farkas_ray_certifies_cleaned(y, cols, n, m, b, l, u, FARKAS_RAY_NOISE_REL)
    {
        return true;
    }
    // highs-parity P3.2 (`DISCOPT_FARKAS_EXACT_OPEN`, default ON): a ray that must
    // have an exactly-zero reduced cost on an open column cannot certify in floating
    // point at all; decide it over the rationals (`farkas_exact`). Sound either way:
    // the exact check is a proof or a refusal.
    // A caller that cannot use the proof (a heuristic's completion LP) skips it.
    if !super::farkas_exact::farkas_exact_open_enabled() {
        return false;
    }
    if super::farkas_exact::exact_farkas_not_needed() {
        crate::profile::incr(crate::profile::Ctr::FarkasExactSkipped);
        return false;
    }
    // #2720: a heuristic sub-MIP takes the float verdict (`TrustFloatInfeasible`).
    if super::farkas_exact::trust_float_infeasible() {
        crate::profile::incr(crate::profile::Ctr::FarkasSubMipTrusted);
        return true;
    }
    super::farkas_exact::farkas_exact_open_by(deadline, y, cols, n, m, b, l, u)
}

/// #2225: after a `true` from [`farkas_ray_certifies_cols`] on `dual`, replace it by
/// the ray the exact rung proved, when that rung is what certified
/// (`DISCOPT_FARKAS_EXPORT_CERTIFIED`; see `farkas_exact::take_certified_ray`). A
/// float-certified ray is left as it is.
pub(super) fn adopt_certified_ray(dual: &mut Vec<f64>) {
    if let Some(ray) = super::farkas_exact::take_certified_ray() {
        if ray.len() == dual.len() {
            crate::profile::incr(crate::profile::Ctr::FarkasExactRayExported);
            *dual = ray;
        }
    }
}

/// Whether the phase-1 artificial drive-out is monotone in the artificial sum
/// (`DISCOPT_DRIVE_OUT_MONOTONE`, read once; #1941). Default ON; `=0` restores the
/// legacy pass, which can cycle between two targets (see
/// `Simplex::drive_out_basic_artificials`). It changes only how a pass searches;
/// every verdict after it is still Farkas- or audit-verified.
fn drive_out_monotone_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_DRIVE_OUT_MONOTONE")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| !matches!(v.trim(), "0" | "false" | "False"))
            .unwrap_or(true)
    })
}

/// `DISCOPT_HEUR_SKIP_DRIVE_OUT` (read once; default ON, `=0` opts out, garbage
/// refused): inside `ExactFarkasNotNeeded`, an uncertified infeasible verdict returns
/// `Numerical` as is: in phase 1 without the C-39 drive-out (see its call), in the dual
/// simplex without the cold primal re-solve. Only heuristic LPs and the LP presolve's
/// reduced LP (#2722) enter that scope, and both read every non-`Optimal` status as "no
/// answer", so it changes which points a heuristic finds and when presolve declines,
/// never a bound.
pub(super) fn heur_skip_drive_out_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DISCOPT_HEUR_SKIP_DRIVE_OUT") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" | "on" | "true" => true,
            "0" | "off" | "false" => false,
            other => panic!("DISCOPT_HEUR_SKIP_DRIVE_OUT={other:?} is not 1 or 0"),
        },
    })
}

/// Relative threshold below which a Farkas-ray entry counts as rounding noise
/// (#1355): `|y_i| ≤ τ·‖y‖∞`. The captured OA master certified all 10 of its
/// cleanups at every τ in `{1e-12, 1e-10, 1e-8}` (5–9 entries zeroed each time),
/// so the smallest is used.
pub(super) const FARKAS_RAY_NOISE_REL: f64 = 1e-12;

/// Whether the #1355 Farkas-ray noise cleanup is enabled
/// (`DISCOPT_FARKAS_RAY_CLEANUP`, read once). **Default ON** since the #1360
/// graduation panel; opt out with `=0`. It changes which nodes are fathomed.
///
/// Graduated on the CLAUDE.md §5 panel (990 rows, 7346 checks, 198 instances ×
/// 30 s, the two arms differing only in this flag): *cert-clean* — no bound
/// above its reference optimum, no certification regression — and
/// *net-positive*, 97 → 100 certified instances with total wall 3362.6 s →
/// 3293.8 s. The one instance whose certificate disappears with the cleanup on
/// is `gams01`, which certifies *falsely* without it (bound 28274.71 against a
/// reference optimum of 21380.20), so losing that one is the fix, not a
/// regression.
fn farkas_ray_cleanup_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_FARKAS_RAY_CLEANUP")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| !matches!(v.trim(), "0" | "false" | "False"))
            .unwrap_or(true)
    })
}

/// #1355: re-verify a Farkas ray after zeroing its rounding-noise entries.
///
/// A ray computed as `B⁻ᵀe` carries entries of size ~1e-17 on rows the true
/// certificate does not use. Such an entry is enough to break certification. It
/// gives an unbounded column (an OA epigraph `η`, or a slack whose defining row
/// contains `η`) an `aᵀy` whose rigorous interval `[aᵀy − e, aᵀy + e]` straddles
/// zero. That interval selects the column's open side, and the ray is rejected
/// (`FarkasRejectOpen`). The simplex then returns `Numerical` on an LP HiGHS
/// proves infeasible, so the node is never fathomed. Measured on a captured
/// 518×25 OA master: `ITERATION_LIMIT` at 278 nodes before, `OPTIMAL` at 149
/// nodes after, matching HiGHS.
///
/// Sound for any `tau`: zeroing entries just proposes a different candidate `y`,
/// and [`farkas_ray_certifies_raw`] rigorously verifies whatever it is given.
/// Worst case, a rejected candidate costs one extra verification.
#[allow(clippy::too_many_arguments)]
pub(super) fn farkas_ray_certifies_cleaned(
    y: &[f64],
    cols: &SparseCols,
    n: usize,
    m: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    tau: f64,
) -> bool {
    let ok = farkas_ray_cleaned(y, tau)
        .is_some_and(|yc| farkas_ray_certifies_raw(&yc, cols, n, m, b, l, u));
    if ok {
        crate::profile::incr(crate::profile::Ctr::FarkasCleanupRescue);
    }
    ok
}

/// `y` with its entries at or below `tau * max|y|` zeroed; `None` when that changes
/// nothing (an identical candidate, already rejected) or `y` has no finite scale.
fn farkas_ray_cleaned(y: &[f64], tau: f64) -> Option<Vec<f64>> {
    let ymax = y.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if !(ymax > 0.0 && ymax.is_finite()) {
        return None;
    }
    let cut = tau * ymax;
    let mut zeroed = 0usize;
    let yc: Vec<f64> = y
        .iter()
        .map(|&v| {
            if v != 0.0 && v.abs() <= cut {
                zeroed += 1;
                0.0
            } else {
                v
            }
        })
        .collect();
    (zeroed > 0).then_some(yc)
}

/// The rigorous verifier behind [`farkas_ray_certifies_cols`] (no cleanup retry).
pub(super) fn farkas_ray_certifies_raw(
    y: &[f64],
    cols: &SparseCols,
    n: usize,
    m: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    farkas_ray_certifies_on(y, None, &mut None, cols, n, m, b, l, u)
}

/// [`farkas_ray_certifies_raw`] over the rows and columns `support` (`None` = all), with the
/// slack bounds cached in `slack_ub`; see [`farkas_ray_certifies_support`].
#[allow(clippy::too_many_arguments)]
fn farkas_ray_certifies_on(
    y: &[f64],
    support: Option<(&[usize], &[usize])>,
    slack_ub: &mut Option<Vec<f64>>,
    cols: &SparseCols,
    n: usize,
    m: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> bool {
    if y.len() != m || !y.iter().all(|v| v.is_finite()) {
        return false;
    }
    // Superset-preserving upper bounds for the slack columns (the only open columns a
    // `≤`-Farkas ray selects on these LPs), so a genuine infeasibility whose ray
    // touches a slack still certifies. Built lazily on first need.
    for sgn in [1.0f64, -1.0] {
        // `bᵀy` and the magnitude its rounding is bounded by. `by.abs()` says nothing
        // about the error of this sum: on the #1017 LP `Σ|b_i·y_i| = 6e2` produced
        // `by = 3e-8`, a relative cancellation of 5e-11 — the *result* looked
        // comfortably resolved while it was pure rounding.
        let mut by = 0.0f64;
        let mut by_abs = 0.0f64;
        for k in 0..support.map_or(m, |s| s.0.len()) {
            let i = support.map_or(k, |s| s.0[k]);
            let t = b[i] * (sgn * y[i]);
            by += t;
            by_abs += t.abs();
        }
        let mut contrib = 0.0f64;
        let mut abs_sum = 0.0f64;
        let mut open = false;
        for k in 0..support.map_or(n, |s| s.1.len()) {
            let j = support.map_or(k, |s| s.1[k]);
            // Rounding is symmetric: `sgn` times the sum is the sum over `sgn * y`.
            let (aty, aty_abs, nnz) = cols.dot_with_magnitude(j, y);
            let aty = sgn * aty;
            // `aty` is itself a cancelling sum, so the true value is only known to lie
            // in `[aty − e, aty + e]`. `γ_{nnz+2}` (rather than `γ_nnz`) also covers
            // the rounding of the two endpoint additions below.
            let e = gamma(nnz + 2) * aty_abs;
            // Upper bound on `sup_x (aty_true · x_j)` over `x_j ∈ [l_j, u_j]`. For a
            // fixed `t` that sup is `t·u_j` (t>0) / `t·l_j` (t<0) / `0` (t=0), and it
            // is convex in `t`, so its max over the interval is attained at an
            // endpoint. An open side the interval can select collapses `g₀` to `−∞` —
            // recover a finite upper bound for a slack column from its defining row; a
            // genuinely open structural side bails this sign (conservative).
            let mut boxmax = f64::NEG_INFINITY;
            for t in [aty - e, aty + e] {
                let sup = if t > 0.0 {
                    let uj = if u[j] >= INF {
                        let sub =
                            slack_ub.get_or_insert_with(|| slack_upper_bounds(cols, m, n, b, l, u));
                        sub[j]
                    } else {
                        u[j]
                    };
                    if uj >= INF {
                        f64::INFINITY
                    } else {
                        t * uj
                    }
                } else if t < 0.0 {
                    if l[j] <= -INF {
                        f64::INFINITY
                    } else {
                        t * l[j]
                    }
                } else {
                    0.0
                };
                if sup > boxmax {
                    boxmax = sup;
                }
            }
            // `+∞` (an open selected side) and NaN alike: no usable bound on this
            // column, so no bound on `g₀`.
            if !boxmax.is_finite() {
                open = true;
                break;
            }
            contrib += boxmax;
            abs_sum += boxmax.abs();
        }
        if open {
            // #956 follow-through: the ray needed a finite bound on a column it
            // selected and had none. Counted because it is a defect in the
            // CERTIFICATE, not evidence the LP is feasible.
            crate::profile::incr(crate::profile::Ctr::FarkasRejectOpen);
            continue;
        }
        // The Neumaier–Shcherbina margin, over the *accumulations that were actually
        // performed* (#1017): `γ_{m+1}·Σ|b_i·y_i|` for the row side, `γ_{n+1}·Σ|boxmax_j|`
        // for the column side (the `+1` covering one product rounding per term), and the
        // final subtraction's own rounding. Scaling by the *results* — the pre-#1017
        // `1e-9·(1 + |by| + Σ|boxmax|)` — bounds none of them: it certified a feasible
        // LP infeasible off a `by` that was 5e-11 of the magnitudes summed to reach it.
        let ns_margin = gamma(m + 1) * by_abs
            + gamma(n + 1) * abs_sum
            + f64::EPSILON * (by.abs() + contrib.abs());
        // Never *looser* than the pre-#1017 heuristic floor: this change may only
        // remove certificates, never add one, so its risk is bounded to lost fathoming
        // (measured) and can never be a new false `Infeasible`. The `1.0 + …` also
        // keeps a nonzero margin when every magnitude is zero.
        let legacy_margin = 1e-9 * (1.0 + by.abs() + abs_sum);
        // `1 + 64ε` covers the margin's own evaluation (a handful of rounded ops).
        let margin = legacy_margin.max(ns_margin) * (1.0 + 64.0 * f64::EPSILON);
        let g0 = by - contrib;
        if g0 > margin {
            return true;
        }
        crate::profile::incr(crate::profile::Ctr::FarkasRejectMargin);
        if g0 > legacy_margin {
            // Rejected only because of the accumulation bound: a certificate the
            // pre-#1017 margin would have issued. Counted so the cost of that change
            // is visible in any run, not assumed.
            crate::profile::incr(crate::profile::Ctr::FarkasRejectCancellation);
        }
    }
    false
}

/// Bool convenience over [`audit_feasibility`] used by the unit tests (production
/// code switches on the [`Feasibility`] reason to decide whether to refine).
#[cfg(test)]
fn solution_within_tolerance(
    cols: &SparseCols,
    m: usize,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    x: &[f64],
) -> bool {
    audit_feasibility(cols, m, n, b, l, u, x) == Feasibility::Ok
}

// Test-only FORCE for the P1.0 finalization pass (independent of
// `SimplexOptions::expel_zero_artificials`), so one regression test can solve
// the SAME LP with the pass on and off and assert fails-before / passes-after
// without threading options through the test helper. Compiled out entirely in
// release (returns a `const false`).
#[cfg(test)]
thread_local! {
    static P1_EXPEL_FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(test)]
fn p1_expel_forced_for_test() -> bool {
    P1_EXPEL_FORCED.with(|c| c.get())
}
#[cfg(not(test))]
#[inline(always)]
fn p1_expel_forced_for_test() -> bool {
    false
}

// Test-only override of `primal_skip_fixed` for one thread, so a test can pin
// legacy fixed-column pricing without touching the process-wide flag.
#[cfg(test)]
thread_local! {
    static SKIP_FIXED_FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
#[cfg(test)]
fn skip_fixed_forced_for_test() -> Option<bool> {
    SKIP_FIXED_FORCED.with(|c| c.get())
}
#[cfg(not(test))]
#[inline(always)]
fn skip_fixed_forced_for_test() -> Option<bool> {
    None
}

// Test-only override of `primal_cycle_stop` for one thread.
#[cfg(test)]
thread_local! {
    static CYCLE_STOP_FORCED: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}
#[cfg(test)]
fn cycle_stop_forced_for_test() -> Option<bool> {
    CYCLE_STOP_FORCED.with(|c| c.get())
}
#[cfg(not(test))]
#[inline(always)]
fn cycle_stop_forced_for_test() -> Option<bool> {
    None
}
/// Run `f` with [`primal_cycle_stop`] pinned to `on` on this thread.
#[cfg(test)]
fn with_cycle_stop<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let outer = CYCLE_STOP_FORCED.replace(Some(on));
    let out = f();
    CYCLE_STOP_FORCED.set(outer);
    out
}

// Test-only override of `primal_pivot_refusal` for one thread.
#[cfg(test)]
thread_local! {
    static PIVOT_REFUSAL_FORCED: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}
#[cfg(test)]
fn pivot_refusal_forced_for_test() -> Option<bool> {
    PIVOT_REFUSAL_FORCED.with(|c| c.get())
}
/// Run `f` with [`primal_pivot_refusal`] pinned to `on` on this thread. For tests that
/// pin another mechanism on an LP whose path the rule changes.
#[cfg(test)]
pub(crate) fn with_pivot_refusal<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let outer = PIVOT_REFUSAL_FORCED.replace(Some(on));
    let out = f();
    PIVOT_REFUSAL_FORCED.set(outer);
    out
}
#[cfg(not(test))]
#[inline(always)]
fn pivot_refusal_forced_for_test() -> Option<bool> {
    None
}

/// `DISCOPT_LP_PRIMAL_INCR_PRICING` (engine work): maintain the primal
/// simplex's reduced costs incrementally from the pivot row instead of re-pricing
/// every column every pivot. Read once.
///
/// **Default ON since 2026-11-14** (`=0` opts out). Retired 2026-11-08 (`e5eac131`)
/// on MILP panels whose only certificate losses were the coin-flip row `p0548`;
/// restored from `deb1b1f1` and re-panelled under CLAUDE.md §5's revised bar 2 (a
/// HiGHS default component graduates when cert-clean and not harmful). The panel had
/// to be the MINLP corpus: on the current MILP engine its LPs all take the dual
/// simplex and the mechanism never fires (every counter 0 on the 120-row MIPLIB
/// population). `issue2115_graduation_panel.py`, 74 in-repo instances, 30 s, arms
/// interleaved: 744 checks, 0 violations; fired on 61 instances (3.03 M row-price
/// updates); certified 54 = 54; bounds 3 tighter, 1 looser; nodes 4977 -> 5119,
/// wall 805.2 -> 795.5 s.
pub(crate) fn incr_pricing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_PRIMAL_INCR_PRICING").unwrap_or_default();
        parse_incr_pricing(&raw)
    })
}

/// The parse table behind [`incr_pricing_enabled`]; garbage is refused.
fn parse_incr_pricing(raw: &str) -> bool {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" => false,
        "" | "1" | "true" | "yes" => true,
        other => panic!(
            "DISCOPT_LP_PRIMAL_INCR_PRICING={other:?} is not recognized (expected 1/true/yes \
                 or 0/false/no). Refusing rather than silently picking an arm."
        ),
    }
}

/// CSR copy of the real columns of a [`Simplex`] (see `Simplex::row_copy`).
struct RowCopy {
    ptr: Vec<usize>,
    col: Vec<usize>,
    val: Vec<f64>,
    nnz: usize,
}

impl RowCopy {
    fn build(cols: &SparseCols, m: usize, n: usize) -> Self {
        let (cp, ri, vv) = cols.raw();
        let nnz = cp[n];
        let mut ptr = vec![0usize; m + 1];
        for &i in &ri[..nnz] {
            ptr[i + 1] += 1;
        }
        for i in 0..m {
            ptr[i + 1] += ptr[i];
        }
        let mut pos = ptr.clone();
        let mut col = vec![0usize; nnz];
        let mut val = vec![0.0f64; nnz];
        for j in 0..n {
            for k in cp[j]..cp[j + 1] {
                let i = ri[k];
                col[pos[i]] = j;
                val[pos[i]] = vv[k];
                pos[i] += 1;
            }
        }
        Self { ptr, col, val, nnz }
    }
}

pub(super) struct Simplex<'a> {
    cols: SparseCols, // CSC of the constraint matrix; the sole matrix view (pricing,
    // residual, audit all go through it — no dense `m×n` copy is kept)
    b: Cow<'a, [f64]>, // length m
    c: Cow<'a, [f64]>, // length n
    m: usize,
    n: usize,  // real columns
    na: usize, // n + m (with artificials appended)
    tol: f64,
    max_iter: usize,
    /// Absolute wall-clock deadline (polled inside the iteration loop); `None`
    /// disables the check. See [`SimplexOptions::deadline`].
    deadline: Option<crate::clock::Instant>,
    lu: FeralLU,
    basis: Vec<usize>, // slot -> column (len m)
    slot_of: Vec<i64>, // column -> slot, or -1
    stat: Vec<i8>,     // column -> BASIC/AT_LOWER/AT_UPPER (len na)
    lb: Vec<f64>,      // len na
    ub: Vec<f64>,      // len na
    /// Primal unbounded ray (length `n`), captured when [`Self::simplex_loop`]
    /// detects unboundedness so [`Self::assemble`] can export it; empty until then.
    unbounded_ray: Vec<f64>,
    /// Row-wise (CSR) copy of the real columns for the hyper-sparse pivot row of the
    /// incremental pricing (HiGHS's persistent `ar_matrix_`, `HEkk.cpp` 2276). `cols`
    /// never changes inside one `Simplex`, so it is built lazily on the first
    /// incremental update and reused by every later loop (phase 1, phase 2, warm):
    /// a solve that takes no incremental pivot never pays the O(nnz) build.
    row_copy: Option<RowCopy>,
    /// Copied from [`SimplexOptions::expel_zero_artificials`] (P1.0): run the
    /// zero-valued-basic-artificial finalization pass so warm-start gets a full
    /// basis. Default `false` (bound-changing; kernel path opts in).
    expel_zero_artificials: bool,
    /// Copied from [`SimplexOptions::subtol_ladder`].
    subtol_ladder: bool,
    /// Suppress the EXPAND bound relaxation entirely (#956 T2'). EXPAND lets each
    /// pivot violate a bound by up to `EXPAND_MAX` (1e-7, ABSOLUTE), which made it
    /// the obvious suspect behind the bound excursions that downgrade solves to
    /// `Numerical`.
    ///
    /// **It is not the mechanism, measured.** With it suppressed on *every* solve
    /// of `nvs20` (not just a retry), the phase-1 handoff violation rate is
    /// essentially unchanged — 49.7 % -> 48.2 % — and 97 % of the violations are
    /// `> 1e-5`, i.e. 100x EXPAND's own per-pivot ceiling, with **zero** at or below
    /// it. Kept as a seam (`DISCOPT_SIMPLEX_NO_EXPAND`, and the retry below) because
    /// it is the control arm any future ratio-test hypothesis must be measured
    /// against; the cost of setting it is exposure to the degeneracy stalling
    /// EXPAND exists to avoid, which Bland's rule and `max_iter` still bound.
    no_expand: bool,
    /// The incrementally-maintained `x_B` as of the last `simplex_loop` exit, kept
    /// only while profiling so [`Self::audit_phase1_handoff`] can compare what the
    /// ratio test *believed* against what the basis actually holds (#956 T2').
    last_xb: Vec<f64>,
    /// Pivots between exact re-derivations of `x_B`; `0` = only on refactorization.
    /// Seeded from [`xb_refresh_cadence`]; a test sets it directly.
    xb_refresh: usize,
    /// Simplex pivots executed by this solve, reported as [`LpSolve::iters`].
    ///
    /// `assemble` used to hardcode `iters: 0`, so EVERY cold primal solve told the
    /// caller it had done no work. The MILP driver sums that field into its
    /// `lp_iters` return, which is how a run that executed 327k pivots reported
    /// 212 iterations — an instrument that measured nothing and was believed
    /// (CLAUDE.md §6). Purely observational: nothing reads it back.
    total_pivots: usize,
    /// Set for a solver kept between solves ([`Self::resolve`], #2676): `Some(k)` is the
    /// number of updates the factorization already holds when a loop starts, so the
    /// refactorization triggers count across solves. `None` (every one-shot solve):
    /// each loop starts its count at 0, as before.
    live_updates: Option<usize>,
}

/// A pivot's solve result: dense values with the ascending list of their nonzeros, so
/// the per-pivot loops visit only those. The buffers live as long as the loop.
struct PivotVec {
    v: Vec<f64>,
    nz: Vec<usize>,
    /// Right-hand side and result of a sparse solve.
    rhs: Vec<(usize, f64)>,
    entries: Vec<(usize, f64)>,
}

impl PivotVec {
    fn new(m: usize) -> Self {
        PivotVec {
            v: vec![0.0; m],
            nz: Vec::new(),
            rhs: Vec::new(),
            entries: Vec::new(),
        }
    }

    /// List the nonzeros of `v` after a dense solve.
    fn index(&mut self) {
        self.nz.clear();
        let nonzero = |(i, x): (usize, &f64)| (*x != 0.0).then_some(i);
        self.nz
            .extend(self.v.iter().enumerate().filter_map(nonzero));
    }

    fn clear(&mut self) {
        for &i in &self.nz {
            self.v[i] = 0.0;
        }
        self.nz.clear();
    }

    /// `entries` (ascending) into the cleared `v`.
    fn scatter(&mut self) {
        for &(i, x) in &self.entries {
            self.v[i] = x;
            self.nz.push(i);
        }
    }
}

impl<'a> Simplex<'a> {
    fn new(lp: &'a LpView<'a>, b: &'a [f64], opts: &SimplexOptions) -> Self {
        Self::new_from_cols(
            SparseCols::from_dense(lp.a, lp.m, lp.n),
            lp.m,
            lp.n,
            lp.c,
            lp.l,
            lp.u,
            b,
            opts,
        )
    }

    /// Build the cold primal solver from an owned CSC matrix instead of a dense
    /// [`LpView`] — the sparse-native ingestion path (the CSC warm entry and its
    /// cold fallback), which never materializes the dense `m×n` matrix.
    #[allow(clippy::too_many_arguments)]
    fn new_from_cols(
        cols: SparseCols,
        m: usize,
        n: usize,
        c: &'a [f64],
        l: &[f64],
        u: &[f64],
        b: &'a [f64],
        opts: &SimplexOptions,
    ) -> Self {
        let na = n + m;
        let mut lb = vec![0.0; na];
        let mut ub = vec![0.0; na];
        lb[..n].copy_from_slice(l);
        ub[..n].copy_from_slice(u);
        // Artificials: bounds set per phase (Phase 1 [0,inf], Phase 2 [0,0]).
        Self {
            cols,
            b: Cow::Borrowed(b),
            c: Cow::Borrowed(c),
            m,
            n,
            na,
            tol: opts.tol,
            max_iter: opts.max_iter,
            deadline: opts.deadline,
            lu: node_feral_lu(),
            basis: Vec::new(),
            slot_of: vec![-1; na],
            stat: vec![AT_LOWER; na],
            lb,
            ub,
            unbounded_ray: Vec::new(),
            row_copy: None,
            expel_zero_artificials: opts.expel_zero_artificials,
            subtol_ladder: opts.subtol_ladder,
            no_expand: false,
            last_xb: Vec::new(),
            xb_refresh: xb_refresh_cadence(),
            total_pivots: 0,
            live_updates: None,
        }
    }

    /// Dense column `A_j` (length m). Real columns from `a`; artificial `n+i` is
    /// `sign_i · e_i`, sign chosen at init so the starting residual is ≥ 0.
    fn column(&self, j: usize, art_sign: &[f64]) -> Vec<f64> {
        let mut col = vec![0.0; self.m];
        self.scatter_column(j, art_sign, &mut col);
        col
    }

    /// [`Self::column`] into a zeroed `col`.
    fn scatter_column(&self, j: usize, art_sign: &[f64], col: &mut [f64]) {
        if j < self.n {
            self.cols.scatter(j, col);
        } else {
            let i = j - self.n;
            col[i] = art_sign[i];
        }
    }

    /// `out = B⁻¹ A_q`, solved sparse when `kept`.
    fn entering_column(
        &mut self,
        q: usize,
        art_sign: &[f64],
        kept: bool,
        out: &mut PivotVec,
    ) -> Result<(), LinError> {
        if !kept {
            out.v.fill(0.0);
            self.scatter_column(q, art_sign, &mut out.v);
            self.lu.ftran(&mut out.v)?;
            out.index();
            return Ok(());
        }
        out.clear();
        out.rhs.clear();
        if q < self.n {
            let (rows, vals) = self.cols.col(q);
            out.rhs
                .extend(rows.iter().copied().zip(vals.iter().copied()));
        } else {
            out.rhs.push((q - self.n, art_sign[q - self.n]));
        }
        self.lu.ftran_sparse(self.m, &out.rhs, &mut out.entries)?;
        out.scatter();
        Ok(())
    }

    /// `out = e_slotᵀ B⁻¹`, solved sparse when `kept`.
    fn pivot_row(&mut self, slot: usize, kept: bool, out: &mut PivotVec) -> Result<(), LinError> {
        if !kept {
            out.v.fill(0.0);
            out.v[slot] = 1.0;
            self.lu.btran(&mut out.v)?;
            out.index();
            return Ok(());
        }
        out.clear();
        self.lu
            .btran_sparse(self.m, &[(slot, 1.0)], &mut out.entries)?;
        out.scatter();
        Ok(())
    }

    /// Sparse `yᵀ A_j` for column `j` (real column via CSC, artificial via its
    /// single signed entry). The pricing/Devex hot path uses this instead of
    /// materializing a dense column.
    #[inline]
    fn col_dot(&self, j: usize, y: &[f64], art_sign: &[f64]) -> f64 {
        if j < self.n {
            self.cols.dot(j, y)
        } else {
            let i = j - self.n;
            y[i] * art_sign[i]
        }
    }

    /// Bound value a nonbasic column sits at (lower or upper).
    /// Is column `j` **free** — open on both sides?
    ///
    /// The engine has no `FREE` nonbasic status: `run`'s initializer parks a
    /// free column under `AT_LOWER` and [`Self::nb_value`] special-cases it to
    /// sit at 0. That encoding is only half the contract, because `AT_LOWER`
    /// also *means* "can only increase" everywhere a direction is derived from
    /// the status. A free column can move BOTH ways, so every such site has to
    /// ask this question instead of reading `stat` alone (#1061).
    #[inline]
    fn is_free(&self, j: usize) -> bool {
        self.lb[j] <= -INF && self.ub[j] >= INF
    }

    fn nb_value(&self, j: usize) -> f64 {
        match self.stat[j] {
            AT_UPPER => self.ub[j],
            _ => {
                // at lower; if lower is -inf (free), sit at 0
                if self.lb[j] <= -INF {
                    0.0
                } else {
                    self.lb[j]
                }
            }
        }
    }

    /// The right-hand side the basic-variable solve runs against:
    /// `b − Σ_{nonbasic} A_j x_j` (so that `B x_B = rhs`).
    fn reduced_rhs(&self, art_sign: &[f64]) -> Vec<f64> {
        let mut rhs = self.b.to_vec();
        for j in 0..self.na {
            if self.stat[j] != BASIC {
                let v = self.nb_value(j);
                if v != 0.0 {
                    if j < self.n {
                        let (rows, vals) = self.cols.col(j);
                        for (k, &r) in rows.iter().enumerate() {
                            rhs[r] -= vals[k] * v;
                        }
                    } else {
                        rhs[j - self.n] -= art_sign[j - self.n] * v;
                    }
                }
            }
        }
        rhs
    }

    /// Recompute basic-variable values: x_B = B⁻¹ (b − Σ_{nonbasic} A_j x_j).
    fn basic_values(&mut self, art_sign: &[f64]) -> Result<Vec<f64>, ()> {
        let mut rhs = self.reduced_rhs(art_sign);
        self.lu.ftran(&mut rhs).map_err(|_| ())?;
        Ok(rhs)
    }

    /// Recover `x_B` for the final basis via a **fresh** numeric-focus
    /// factorization with iterative refinement (discopt#364). Used only when the
    /// incremental factor's `x_B` fails the feasibility audit: a fresh factor
    /// carries none of the accumulated Forrest–Tomlin update error, and
    /// refinement then polishes the residual `b − B·x`, so an ill-conditioned or
    /// update-drifted basis is recovered *inside the engine* rather than by
    /// falling back to another solver. Returns `None` if the fresh factorization
    /// or refined solve fails (the caller keeps the Numerical verdict).
    /// Record whether the basis is primal-feasible at the phase-1 -> phase-2 handoff
    /// (#956 T2' diagnostic; profiling-gated so production pays nothing).
    fn audit_phase1_handoff(&mut self, art_sign: &[f64]) {
        if !crate::profile::enabled() {
            return;
        }
        let worst = match self.basic_values(art_sign) {
            Ok(xb) => {
                let x = self.assemble_x(&xb);
                self.worst_bound_violation(&x)
            }
            Err(()) => f64::INFINITY,
        };
        crate::profile::incr(if worst <= 0.0 {
            crate::profile::Ctr::Phase1EndBoxOk
        } else {
            crate::profile::Ctr::Phase1EndBoxViolated
        });
        // Size the violation against EXPAND's own per-pivot ceiling (1e-7). A
        // violation at that scale is one pivot's sanctioned Harris excursion; one
        // 100x larger can only be an accumulation across pivots (or drift), and the
        // two call for different repairs (#956 T2').
        if worst > 0.0 && worst.is_finite() {
            crate::profile::incr(if worst <= 1e-7 {
                crate::profile::Ctr::Phase1ViolLe1Expand
            } else if worst <= 1e-5 {
                crate::profile::Ctr::Phase1ViolLe100Expand
            } else {
                crate::profile::Ctr::Phase1ViolGt100Expand
            });
            // EXPAND is excluded as the mechanism (suppressing it moves the rate
            // 49.7 % -> 48.2 %), so the remaining candidate is that the ratio test
            // decided on an x_B that had drifted away from what the basis actually
            // holds. Split the violating solves three ways: the ratio test's own
            // x_B was clean (drift), it already violated by a comparable amount
            // (the test is admitting violations for some other reason), or there is
            // no incremental x_B to compare (a non-optimal phase-1 exit).
            if self.last_xb.len() == self.basis.len() {
                let fresh = self.basic_values(art_sign).ok();
                let drift = fresh
                    .as_ref()
                    .map(|f| {
                        f.iter()
                            .zip(self.last_xb.iter())
                            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
                    })
                    .unwrap_or(f64::INFINITY);
                let believed = self.assemble_x(&self.last_xb.clone());
                let believed_viol = self.worst_bound_violation(&believed);
                crate::profile::incr(if believed_viol > 0.5 * worst {
                    crate::profile::Ctr::Phase1IncrAlsoViolates
                } else if drift >= 0.5 * worst {
                    crate::profile::Ctr::Phase1DriftDominates
                } else {
                    crate::profile::Ctr::Phase1ViolUnexplained
                });
            } else {
                crate::profile::incr(crate::profile::Ctr::Phase1NoIncrXb);
            }
        }
    }

    /// Largest absolute bound violation over the structural columns, measured
    /// against the same relative tolerance [`Self::first_bound_violator`] uses;
    /// `0.0` when every column is inside its box. Diagnostic only (#956 T2').
    fn worst_bound_violation(&self, x: &[f64]) -> f64 {
        const FEAS: f64 = 1e-6;
        let mut worst = 0.0f64;
        for j in 0..self.n {
            if self.lb[j] > -INF {
                let slack = self.lb[j] - FEAS * (1.0 + self.lb[j].abs().min(INF)) - x[j];
                worst = worst.max(slack);
            }
            if self.ub[j] < INF {
                let slack = x[j] - self.ub[j] - FEAS * (1.0 + self.ub[j].abs().min(INF));
                worst = worst.max(slack);
            }
        }
        worst
    }

    /// Index of the first column outside its box by more than the audit's own
    /// relative tolerance, mirroring [`audit_feasibility`]'s bound test exactly.
    /// Diagnostic only (#956 T2').
    fn first_bound_violator(&self, x: &[f64]) -> Option<usize> {
        const FEAS: f64 = 1e-6;
        (0..self.n).find(|&j| {
            (self.lb[j] > -INF && x[j] < self.lb[j] - FEAS * (1.0 + self.lb[j].abs().min(INF)))
                || (self.ub[j] < INF
                    && x[j] > self.ub[j] + FEAS * (1.0 + self.ub[j].abs().min(INF)))
        })
    }

    fn refined_basic_values(&self, art_sign: &[f64]) -> Option<Vec<f64>> {
        // Sparse columns as `refactorize` builds them, canonicalized (sorted rows,
        // exact zeros dropped) so they are the pattern `factorize` read off the
        // dense `column()` build this used to make: same route, same factor, at
        // O(nnz) instead of O(m²) (#2153).
        let raw: Vec<Vec<(usize, f64)>> = self
            .basis
            .iter()
            .map(|&j| {
                if j < self.n {
                    let (rows, vals) = self.cols.col(j);
                    rows.iter().zip(vals).map(|(&r, &v)| (r, v)).collect()
                } else {
                    vec![(j - self.n, art_sign[j - self.n])]
                }
            })
            .collect();
        let cols = super::linsolve::canonical_sparse_columns(self.m, &raw);
        let mut lu = node_feral_lu().with_numeric_focus();
        lu.factorize_sparse(self.m, &cols).ok()?;
        let mut rhs = self.reduced_rhs(art_sign);
        lu.ftran_refined(&mut rhs).ok()?;
        Some(rhs)
    }

    /// Scatter a basic-values vector `x_B` into the full primal point `x`
    /// (basic vars take their `x_B` slot, nonbasic vars sit at their bound).
    fn assemble_x(&self, xb: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; self.n];
        for j in 0..self.n {
            x[j] = if self.stat[j] == BASIC {
                xb[self.slot_of[j] as usize]
            } else {
                self.nb_value(j)
            };
        }
        x
    }

    fn refactorize(&mut self, art_sign: &[f64]) -> Result<(), ()> {
        // Build the basis as *sparse* columns (slot -> (row, value) nonzeros) so
        // the factorization never materializes the dense m×m basis: structural
        // columns come straight from the CSC `cols`, artificials are a single
        // signed unit entry. Bit-identical to the dense `column()` build, O(nnz)
        // instead of O(m²) (discopt#268 / feral#87).
        let cols: Vec<Vec<(usize, f64)>> = self
            .basis
            .iter()
            .map(|&j| {
                if j < self.n {
                    let (rows, vals) = self.cols.col(j);
                    rows.iter().zip(vals).map(|(&r, &v)| (r, v)).collect()
                } else {
                    vec![(j - self.n, art_sign[j - self.n])]
                }
            })
            .collect();
        self.lu.factorize_sparse(self.m, &cols).map_err(|_| ())
    }

    fn run(mut self) -> LpSolve {
        UNCERTIFIED_INFEAS.set(false);
        let m = self.m;
        // --- initialize: all real vars nonbasic at a finite bound (or 0 if free)
        for j in 0..self.n {
            self.stat[j] = if self.lb[j] > -INF {
                AT_LOWER
            } else if self.ub[j] < INF {
                AT_UPPER
            } else {
                AT_LOWER // free → treated as at 0
            };
        }
        // residual r = b − Σ A_j x_j over real nonbasic vars, accumulated through
        // the sparse columns (O(nnz of the nonbasic-at-nonzero columns)) instead
        // of a dense O(m·n) sweep — on the ~0.3%-dense lifted relaxations almost
        // every nonbasic var sits at 0 (lower bound), so this touches almost
        // nothing rather than scanning the whole matrix.
        let mut r = self.b.to_vec();
        for j in 0..self.n {
            let v = self.nb_value(j);
            if v != 0.0 {
                let (rows, vals) = self.cols.col(j);
                for (k, &i) in rows.iter().enumerate() {
                    r[i] -= vals[k] * v;
                }
            }
        }
        let art_sign: Vec<f64> = (0..m)
            .map(|i| if r[i] >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        // Crash basis: in each row prefer a basic-feasible structural *singleton*
        // (a slack column is one nonzero) over the artificial, so rows already
        // satisfied at the bound point start feasible and skip phase-1 pivots.
        // Each crashed column is the unique nonzero in its row, so the basis stays
        // a permuted (sign-scaled) identity — nonsingular — and any row left with
        // an artificial is still driven feasible by phase-1; the crash only
        // warm-starts and can never change the result. It is what keeps the
        // heavily degenerate lifted relaxations of issue #175 (RLT, affine-power)
        // from stalling phase-1 with thousands of zero-step pivots.
        self.basis = (0..m).map(|i| self.n + i).collect();
        let mut crashed = vec![false; m];
        for j in 0..self.n {
            let (rows, vals) = self.cols.col(j);
            if rows.len() != 1 {
                continue;
            }
            let i = rows[0];
            let a = vals[0];
            if crashed[i] || a == 0.0 {
                continue;
            }
            let xj = self.nb_value(j) + r[i] / a;
            if xj >= self.lb[j] - 1e-9 && xj <= self.ub[j] + 1e-9 {
                crashed[i] = true;
                self.basis[i] = j;
            }
        }
        for i in 0..m {
            let art = self.n + i;
            self.lb[art] = 0.0;
            self.ub[art] = INF; // phase 1 allows artificials to be positive
            let bcol = self.basis[i];
            self.stat[bcol] = BASIC;
            self.slot_of[bcol] = i as i64;
            if bcol != art {
                // a structural singleton was crashed in; its artificial stays
                // nonbasic at zero.
                self.stat[art] = AT_LOWER;
                self.slot_of[art] = -1;
            }
        }
        if self.refactorize(&art_sign).is_err() {
            return self.failed();
        }

        // --- Phase 1: minimize sum of artificials ---
        let mut cost1 = vec![0.0; self.na];
        for i in 0..m {
            cost1[self.n + i] = 1.0;
        }
        match self.simplex_loop(&cost1, &art_sign, true) {
            Ok(_) => {}
            Err(st) => return self.assemble(st, &art_sign),
        }
        // Phase-1 reduced-cost cleanup (discopt C-39). The reduced-cost optimality
        // test above can terminate with an *artificial still basic at a positive
        // value* on a **feasible** LP: on the heavily-redundant lifted McCormick
        // relaxations, every structural column that would expel such an artificial
        // has reduced cost ≈ 0 (it is already spanned), so the strict `dⱼ < −tol`
        // entering rule never selects it and phase-1 stalls above zero — a
        // *numerical false infeasible* (the kall_circles_c8a / nvs06-cut class:
        // HiGHS solves the identical LP feasible). The pricing loop optimizes
        // `Σ artificials` but has no incentive to break a *degenerate* (zero-cost)
        // tie that removes a basic artificial. This pass performs exactly those
        // degenerate pivots: drive every basic artificial out of the basis via a
        // nonbasic **structural** column with a nonzero pivot in its row. An
        // artificial whose row has no such column is genuinely non-removable — that
        // row's residual is a real infeasibility. Sound: expelling an artificial by
        // a structural pivot preserves `A x = b` (it only re-expresses the same
        // point over a different basis) and can never *raise* the artificial sum, so
        // it never turns a feasible LP infeasible or vice-versa; it only completes
        // the phase-1 the reduced-cost test left unfinished.
        //
        // Measure the phase-1 residual. A positive artificial sum is *either* a
        // genuine infeasibility *or* a numerical false-infeasible stall. Distinguish
        // them by the sole rigorous test — a **verified Farkas ray** — computed on
        // the phase-1-optimal basis (which carries the genuine ray) BEFORE any
        // cleanup perturbs it.
        let xb0 = match self.basic_values(&art_sign) {
            Ok(v) => v,
            Err(()) => return self.failed(),
        };
        let infeas0: f64 = self
            .basis
            .iter()
            .enumerate()
            .filter(|(_, &j)| j >= self.n)
            .map(|(slot, _)| xb0[slot].abs())
            .sum();
        if infeas0 > 1e-6 {
            // (1) Genuine infeasibility: the phase-1 duals form a Farkas ray that
            // *verifies* the feasible set is empty. This is the rigorous fathoming
            // proof — return `Infeasible` directly (matching the previous behaviour
            // on truly-infeasible LPs, so no fathom is lost).
            let ray = self.phase1_farkas_ray(&art_sign);
            if ray.as_ref().is_some_and(|y| self.farkas_ray_certifies(y)) {
                return Self::with_certified_ray(self.assemble(LpStatus::Infeasible, &art_sign));
            }
            // (2) The ray does NOT certify: the `infeasible` verdict is unproven and
            // may be a numerical false-infeasible (discopt C-39 — the kall_circles /
            // nvs06-cut class: HiGHS solves the identical LP feasible). Complete
            // phase-1 by expelling every removable artificial with
            // feasibility-preserving ratio-test pivots; only after that is a residual
            // a genuine (redundant-row) infeasibility.
            //
            // #2225: a caller inside `ExactFarkasNotNeeded` (a primal heuristic's
            // completion LP) reads every non-`Optimal` status as "no point" and proves
            // nothing with it, so a numerical false-infeasible costs it at most a missed
            // point. The drive-out was 417,685 of 422,066 phase-1 pivots on a MIPcc27
            // vertex-cover IIS probe (5 s of linesearch rounding). HiGHS, whose
            // heuristics take its simplex's infeasible verdict as is, has no such pass.
            if super::farkas_exact::exact_farkas_not_needed() && heur_skip_drive_out_enabled() {
                crate::profile::incr(crate::profile::Ctr::HeurDriveOutSkipped);
                return self.assemble(LpStatus::Numerical, &art_sign);
            }
            // The drive-out polls no deadline, and the ray may have been refused by it.
            if crate::clock::over(self.deadline) {
                return self.assemble(LpStatus::IterLimit, &art_sign);
            }
            if self.drive_out_basic_artificials(&art_sign).is_err() {
                return self.failed();
            }
            let xb = match self.basic_values(&art_sign) {
                Ok(v) => v,
                Err(()) => return self.failed(),
            };
            let infeas: f64 = self
                .basis
                .iter()
                .enumerate()
                .filter(|(_, &j)| j >= self.n)
                .map(|(slot, _)| xb[slot].abs())
                .sum();
            if infeas > 1e-6 {
                // A residual survives the full cleanup. Re-check the ray on the cleaned
                // basis: if it now certifies, the LP is genuinely infeasible; otherwise
                // the verdict remains unproven — return the honest `Numerical`
                // (non-fathoming), NEVER a false `Infeasible`.
                let ray = self.phase1_farkas_ray(&art_sign);
                if ray.as_ref().is_some_and(|y| self.farkas_ray_certifies(y)) {
                    return Self::with_certified_ray(
                        self.assemble(LpStatus::Infeasible, &art_sign),
                    );
                }
                // #956 follow-through: infeasible-looking but UNCERTIFIED. This is
                // the bucket the spatial trees cannot act on.
                crate::profile::incr(crate::profile::Ctr::LpInfeasUncertified);
                UNCERTIFIED_INFEAS.set(true);
                return self.assemble(LpStatus::Numerical, &art_sign);
            }
            // Artificials cleared — the LP is FEASIBLE and, because the cleanup used
            // only phase-1-feasible ratio-test pivots, the basis is primal-feasible.
            // Phase 2 (below) optimizes the real objective from it and yields a bound.
        }

        // #956 T2': the comments above assert the basis handed to phase 2 is
        // primal-feasible. That is a claim about the STRUCTURAL basics' boxes, while
        // phase 1 only ever measured `sum|artificials|`, so measure it here — on
        // every solve, not just the ones that had a phase-1 residual.
        self.audit_phase1_handoff(&art_sign);

        // --- Phase 2: pin artificials to 0, optimize real objective ---
        for i in 0..m {
            self.ub[self.n + i] = 0.0; // fix artificials at 0
        }
        let mut cost2 = vec![0.0; self.na];
        cost2[..self.n].copy_from_slice(&self.c);
        let st = match self.simplex_loop(&cost2, &art_sign, false) {
            Ok(()) => LpStatus::Optimal,
            Err(s) => s,
        };
        self.assemble(st, &art_sign)
    }

    /// Complete phase-1 by driving every basic **artificial** out of the basis with
    /// feasibility-preserving ratio-test pivots (discopt C-39). Phase-1's
    /// reduced-cost optimality test can terminate with an artificial still basic at a
    /// positive value on a *feasible* LP: on the heavily-redundant lifted McCormick
    /// relaxations every structural column that would expel such an artificial is
    /// priced at reduced cost ≈ 0 (already spanned by the redundant rows), so the
    /// strict `dⱼ < −tol` entering rule never selects it and the sum-of-artificials
    /// stalls above zero — the numerical false infeasible (kall_circles_c8a /
    /// nvs06-cut: HiGHS solves the identical LP feasible). This pass performs exactly
    /// the degenerate (zero-reduced-cost) pivots the reduced-cost test skips.
    ///
    /// Every pivot is a **standard bounded-variable ratio-test step in the phase-1
    /// feasible region** (all variables — artificials in `[0, ∞)`, structurals at a
    /// bound — stay feasible throughout), so no separate feasibility-restore is
    /// needed: the basis handed to phase 2 is primal-feasible. For a chosen basic
    /// artificial, an entering structural column with a nonzero pivot in its row is
    /// moved in the direction that *reduces* the artificial; the ratio test lets the
    /// true blocker leave. If the artificial is the blocker it is expelled; otherwise
    /// its value drops and we retry. An artificial that admits no reducing pivot, or
    /// that cannot be reduced within a per-row degenerate-pivot budget, is marked as
    /// a genuinely non-removable (redundant-row) infeasibility and left basic — its
    /// residual then flows to the caller's Farkas-verified infeasibility test.
    /// Returns `Err(())` only on a factorization breakdown.
    ///
    /// Soundness: ratio-test pivots preserve `A x = b` and phase-1 feasibility, so a
    /// feasible LP is never turned infeasible nor the reverse — the pass only
    /// completes the phase-1 the reduced-cost loop left short, and every verdict
    /// after it is still Farkas- or audit-verified.
    ///
    /// **Monotonicity (#1941, `DISCOPT_DRIVE_OUT_MONOTONE`, default ON).** This
    /// docstring used to add that the pivots "never *raise* the artificial sum".
    /// That is false: a step that lowers the *target* artificial can raise another
    /// basic one, since the ratio test only stops artificials at 0, never above.
    /// Measured on a captured ex1252a node LP (198×270): a 4-pivot cycle between two
    /// targets, sum `0.3447 → 0.3485 → 0.4054 → 0.3485 → 0.3447`, every step
    /// non-degenerate so the per-target degenerate cap never fired. It ran the whole
    /// `8(m+n)+200` budget (3944 pivots, 278 ms on the dense retry) and returned
    /// `Numerical` anyway. With the flag on, an entering column is admitted only if
    /// its phase-1 reduced cost `d_j = −πᵀA_j` (`π = B⁻ᵀ c₁_B`) does not raise the
    /// sum in its move direction (`dir·d_j ≤ tol`). That is the property the pass
    /// needs: on the C-39 false-infeasible class the true phase-1 minimum is 0, and
    /// a non-increasing path to it exists from any basis. A pass that goes
    /// `2m+20` pivots without lowering the best sum or the basic-artificial count
    /// stops (a constant-sum cycle). `=0` restores the legacy pass byte-for-byte.
    fn drive_out_basic_artificials(&mut self, art_sign: &[f64]) -> Result<(), ()> {
        let mut xb = self.basic_values(art_sign)?;
        // Cheap early-out: the common healthy phase-1 leaves no basic artificial, so
        // that path is untouched (zero extra work).
        let any_basic_art = self
            .basis
            .iter()
            .enumerate()
            .any(|(slot, &j)| j >= self.n && xb[slot].abs() > 1e-9);
        if !any_basic_art {
            return Ok(());
        }
        crate::profile::incr(crate::profile::Ctr::DriveOutCalls);
        let monotone = drive_out_monotone_enabled();
        // No-progress cap for the monotone pass: pivots since the artificial sum or
        // the basic-artificial count last improved.
        let art_state = |basis: &[usize], xb: &[f64], n: usize| -> (f64, usize) {
            basis
                .iter()
                .enumerate()
                .filter(|(_, &j)| j >= n)
                .fold((0.0, 0), |(s, k), (slot, _)| (s + xb[slot].abs(), k + 1))
        };
        let (mut best_sum, mut best_count) = art_state(&self.basis, &xb, self.n);
        let mut since_progress = 0usize;

        // A usable pivot must be non-tiny (basis conditioning).
        const PIVOT_MIN: f64 = 1e-7;
        const ART_TOL: f64 = 1e-9;
        let mut updates_since_refac = 0usize;
        let refac_interval = super::dual::refac_interval_default();
        // Rows whose basic artificial cannot be reduced (no reducing pivot, or only
        // degenerate zero-step pivots that never lower its value): a genuine
        // redundant-row infeasibility. Skipped so the pass always makes progress.
        let mut stuck = vec![false; self.m];
        // Per-target degenerate-pivot budget: a run of zero-step pivots that fails to
        // reduce the current artificial marks its row stuck (anti-cycling — the
        // degenerate ties are broken by leaving-row index, so no basis repeats).
        let degenerate_cap = 2 * self.m + 20;
        let max_pivots = (8 * (self.m + self.n) + 200).min(self.max_iter);
        let mut pivots = 0usize;
        let mut cur_target: Option<usize> = None;
        let mut degenerate_run = 0usize;
        while pivots < max_pivots {
            if monotone {
                let (sum, count) = art_state(&self.basis, &xb, self.n);
                if count < best_count || sum < best_sum - ART_TOL * (1.0 + best_sum) {
                    best_sum = best_sum.min(sum);
                    best_count = best_count.min(count);
                    since_progress = 0;
                } else if since_progress > degenerate_cap {
                    crate::profile::incr(crate::profile::Ctr::DriveOutStallStops);
                    return Ok(());
                }
            }
            // (Re)select a basic artificial still positive on a not-yet-stuck row.
            let slot = match cur_target {
                Some(s) if self.basis[s] >= self.n && !stuck[s] && xb[s].abs() > ART_TOL => s,
                _ => {
                    degenerate_run = 0;
                    match self
                        .basis
                        .iter()
                        .enumerate()
                        .find(|(s, &j)| j >= self.n && !stuck[*s] && xb[*s].abs() > ART_TOL)
                        .map(|(s, _)| s)
                    {
                        Some(s) => {
                            cur_target = Some(s);
                            s
                        }
                        None => return Ok(()), // every artificial expelled, ~0, or stuck
                    }
                }
            };

            // Pivot row ρ = e_slotᵀ B⁻¹; pick the largest-|pivot| nonbasic structural
            // column in this row whose entry lets `q` move to *reduce* the artificial.
            let mut rho = vec![0.0; self.m];
            rho[slot] = 1.0;
            if self.lu.btran(&mut rho).is_err() {
                return Err(());
            }
            // Phase-1 dual `π = B⁻ᵀ c₁_B` (1 on every basic artificial), for the
            // monotonicity filter below.
            let pi = if monotone {
                match self.phase1_farkas_ray(art_sign) {
                    Some(y) => Some(y),
                    None => return Err(()),
                }
            } else {
                None
            };
            let mut q: Option<usize> = None;
            let mut q_dir = 1.0f64;
            let mut best = PIVOT_MIN;
            for j in 0..self.n {
                if self.stat[j] == BASIC {
                    continue;
                }
                let arj = self.col_dot(j, &rho, art_sign);
                if arj.abs() <= best {
                    continue;
                }
                // Entering `q` by `+dir·t` changes the artificial by `−dir·arj·t`. The
                // artificial is ≥ 0, so to reduce it we need that change < 0, i.e.
                // `dir·arj > 0`. Choose `dir` off `q`'s current bound accordingly and
                // require the move to be available in that direction.
                let dir_by_sign = if arj > 0.0 { 1.0 } else { -1.0 };
                let at_lower = self.stat[j] == AT_LOWER;
                // A column at its lower bound can only increase (dir +1); at upper only
                // decrease (dir −1). Skip if the reducing direction is not available.
                // A FREE column is parked under `AT_LOWER` but is open on both sides, so
                // both directions are available to it — the same status-vs-freedom
                // conflation the pricing loop had (#1061); without this it is skipped
                // whenever the artificial needs it to move DOWN.
                let available = self.is_free(j)
                    || (dir_by_sign > 0.0 && at_lower)
                    || (dir_by_sign < 0.0 && !at_lower);
                // Moving `j` by `dir·t` changes Σ artificials by `dir·d_j·t`, with
                // `d_j = −πᵀA_j` (a structural's phase-1 cost is 0).
                if available {
                    if let Some(pi) = pi.as_ref() {
                        if -dir_by_sign * self.cols.dot(j, pi) > self.tol {
                            crate::profile::incr(crate::profile::Ctr::DriveOutRateRejects);
                            continue;
                        }
                    }
                    best = arj.abs();
                    q = Some(j);
                    q_dir = dir_by_sign;
                }
            }
            let q = match q {
                Some(q) => q,
                None => {
                    stuck[slot] = true;
                    cur_target = None;
                    continue;
                }
            };

            // Entering column α = B⁻¹A_q; bounded ratio test on the phase-1 feasible
            // region. `q` steps by `dir·t ≥ 0`; basic `i` moves by `−dir·α[i]·t`.
            let mut alpha = self.column(q, art_sign);
            if self.lu.ftran(&mut alpha).is_err() {
                return Err(());
            }
            let dir = q_dir;
            let q_gap = if self.ub[q] < INF && self.lb[q] > -INF {
                self.ub[q] - self.lb[q]
            } else {
                INF
            };
            // Pass 1: the smallest ratio `t` (the tightest bound the step can reach).
            let mut t = q_gap;
            for i in 0..self.m {
                let change = -dir * alpha[i];
                let bi = self.basis[i];
                if change < -self.tol {
                    let lo = self.lb[bi];
                    if lo > -INF {
                        let ti = ((xb[i] - lo) / (-change)).max(0.0);
                        if ti < t {
                            t = ti;
                        }
                    }
                } else if change > self.tol {
                    let hi = self.ub[bi];
                    if hi < INF {
                        let ti = ((hi - xb[i]) / change).max(0.0);
                        if ti < t {
                            t = ti;
                        }
                    }
                }
            }
            // Pass 2: among rows that block within `t` (Harris), take the LARGEST pivot
            // magnitude — a near-singular (tiny-pivot) leaving choice corrupts the LU
            // update, so the stable choice keeps the basis well-conditioned.
            let mut leave: Option<usize> = None;
            let mut leave_to_upper = false;
            let mut best_pivot = PIVOT_MIN;
            for i in 0..self.m {
                let change = -dir * alpha[i];
                let bi = self.basis[i];
                let (ti, to_upper) = if change < -self.tol {
                    let lo = self.lb[bi];
                    if lo <= -INF {
                        continue;
                    }
                    (((xb[i] - lo) / (-change)).max(0.0), false)
                } else if change > self.tol {
                    let hi = self.ub[bi];
                    if hi >= INF {
                        continue;
                    }
                    (((hi - xb[i]) / change).max(0.0), true)
                } else {
                    continue;
                };
                if ti <= t + self.tol && alpha[i].abs() > best_pivot {
                    best_pivot = alpha[i].abs();
                    leave = Some(i);
                    leave_to_upper = to_upper;
                }
            }

            // Track degenerate (zero-step) progress on the current target.
            if t <= self.tol {
                degenerate_run += 1;
                if degenerate_run > degenerate_cap {
                    stuck[slot] = true;
                    cur_target = None;
                    continue;
                }
            } else {
                degenerate_run = 0;
            }

            // Advance basic values.
            for (i, xbi) in xb.iter_mut().enumerate() {
                *xbi -= dir * t * alpha[i];
            }
            pivots += 1;
            since_progress += 1;
            crate::profile::incr(crate::profile::Ctr::DriveOutPivots);
            match leave {
                None => {
                    if t >= q_gap && q_gap < INF {
                        // No basic blocks before `q` reaches its opposite bound: bound
                        // flip (no basis change), reducing the artificial by the full
                        // gap step. Advance and retry.
                        self.stat[q] = if self.stat[q] == AT_LOWER {
                            AT_UPPER
                        } else {
                            AT_LOWER
                        };
                    } else {
                        // A blocker exists at ratio `t` but every candidate row has a
                        // tiny (unstable) pivot — pivoting would corrupt the basis.
                        // Leave this artificial for the caller's Farkas test.
                        stuck[slot] = true;
                        cur_target = None;
                    }
                }
                Some(li) => {
                    let leaving = self.basis[li];
                    self.stat[leaving] = if leave_to_upper { AT_UPPER } else { AT_LOWER };
                    self.slot_of[leaving] = -1;
                    self.basis[li] = q;
                    self.slot_of[q] = li as i64;
                    self.stat[q] = BASIC;
                    xb[li] = self.nb_value(q) + dir * t;
                    if leaving >= self.n {
                        // The target artificial (or another) left the basis — pick a
                        // fresh target next iteration.
                        cur_target = None;
                    }
                    let col = self.column(q, art_sign);
                    let need_refac = self.lu.update(li, &col).is_err();
                    updates_since_refac += 1;
                    if need_refac || updates_since_refac >= refac_interval {
                        self.refactorize(art_sign)?;
                        updates_since_refac = 0;
                        xb = self.basic_values(art_sign)?;
                    }
                }
            }
        }
        crate::profile::incr(crate::profile::Ctr::DriveOutBudgetExhausted);
        Ok(())
    }

    /// Drive every ZERO-valued basic artificial out of the final (phase-2
    /// optimal) basis via degenerate pivots, so the emitted basis is full-rank
    /// in real columns whenever the constraint rows are (P1.0). See the call
    /// site for the full rationale.
    ///
    /// For each basic slot holding an artificial at value 0: compute the pivot
    /// row `ρ = e_slotᵀ B⁻¹`, pick the largest-|entry| nonbasic REAL column `q`
    /// with `|ρᵀA_q| > PIVOT_MIN`, and pivot it in. The step length is 0 (the
    /// artificial is already 0 and every basic value is preserved), so this is a
    /// pure representation change: `A x = b`, the bounds, the optimum, and the
    /// row duals are all invariant. A row with no such column is genuinely
    /// redundant; its artificial is left basic (the caller's warm path declines
    /// a short basis, unchanged). `Err` only on a factorization breakdown, which
    /// the caller ignores (basis emitted as-is, exactly as before this pass).
    /// For each constraint row, pick a nonbasic real column that may replace a
    /// basic artificial in that row's basis slot, or `-1` if none qualifies.
    ///
    /// A candidate must be a **row singleton** (its only nonzero is in that row),
    /// so swapping it in turns B's slot column `±e_r` into `a·e_r` — a scalar
    /// multiple, hence still nonsingular — and leaves `x` bit-identical, because a
    /// basic variable may hold any value and the candidate simply keeps the one it
    /// already has.
    ///
    /// Two admissible tests, applied in that order:
    ///
    /// 1. **Value zero** (original). The candidate sits nonbasic at 0, so it was
    ///    contributing 0 to the RHS and its new basic value is 0.
    /// 2. **Reduced cost zero** (#A0'.1). The primal argument above never needed
    ///    the candidate's *value* — what the swap can break is the exported
    ///    `dual`, since a basic column requires `c_j − yᵀA_j = 0`. Testing that
    ///    directly admits the dual-degenerate case the value test misses: a slack
    ///    nonbasic at a NONZERO bound whose reduced cost still vanishes.
    ///
    ///    This matters. On `neos-2624317-amur` the cold root LP exported 338 basic
    ///    variables for m = 342 — 50 rows had their slack nonbasic at a nonzero
    ///    value with no zero-valued alternative. A short basis makes
    ///    `separate_gomory_cols` decline outright (`lp/gomory.rs:233`) and
    ///    `PreparedDual::prepare` refuse every warm start, so the instance got no
    ///    cuts *and* cold-solved every node, with no counter recording either.
    ///
    /// Pass 2 only fills rows pass 1 left empty, so the rule is strictly monotone:
    /// no basis that completes today can be shortened by it.
    fn select_row_substitutes(&self, dual: &[f64]) -> Vec<i64> {
        let mut slack_for_row: Vec<i64> = vec![-1; self.m];
        for j in 0..self.n {
            if self.stat[j] == BASIC || self.nb_value(j) != 0.0 {
                continue;
            }
            let (rows, _) = self.cols.col(j);
            if rows.len() == 1 && slack_for_row[rows[0]] < 0 {
                slack_for_row[rows[0]] = j as i64;
            }
        }
        if dual.len() != self.m {
            return slack_for_row; // no usable `y`; pass 2 would be unfounded
        }
        for j in 0..self.n {
            if self.stat[j] == BASIC {
                continue;
            }
            let (rows, vals) = self.cols.col(j);
            if rows.len() != 1 || slack_for_row[rows[0]] >= 0 {
                continue;
            }
            // d_j = c_j − yᵀA_j, with A_j a singleton in row rows[0].
            if (self.c[j] - dual[rows[0]] * vals[0]).abs() <= self.tol {
                slack_for_row[rows[0]] = j as i64;
            }
        }
        slack_for_row
    }

    fn expel_zero_basic_artificials(&mut self, art_sign: &[f64]) -> Result<(), ()> {
        const PIVOT_MIN: f64 = 1e-7;
        // Zero to within the residual this solver leaves on a row, not to 1e-9: the rows
        // `Σ_k ln(v_k) b_k = y`, `Σ_k b_k = 1` of the batch models end with artificials at
        // -3.4e-9 by rounding, and with 1e-9 here the basis went out short, so that three in
        // four node LPs of batchs121208m started again from nothing (#2914). Such a pivot is
        // not always degenerate: on an entry near `PIVOT_MIN` it can move a basic value by
        // about 1. That changes no answer, as the point and its duals are read before; a warm
        // start computes its own point from the basis and checks it.
        const ART_TOL: f64 = 1e-7;
        // Cheap early-out: healthy solves leave no basic artificial at all.
        if !self.basis.iter().any(|&j| j >= self.n) {
            return Ok(());
        }
        let mut xb = self.basic_values(art_sign)?;
        let mut updates_since_refac = 0usize;
        let refac_interval = super::dual::refac_interval_default();
        // NEUTRALITY: the legacy emission substitutes, for a basic artificial in
        // constraint row `r`, that row's own zero-valued structural SINGLETON
        // (its slack in the `[A_ub|I]` standard form every production node LP
        // uses) — a pure relabel. To keep that path byte-identical, this pass is
        // a no-op on any artificial row that HAS such a singleton (the legacy
        // relabel then emits the identical basis). It only acts on the new case:
        // a slackless row (an equality row of the convex big-M relaxations),
        // where no singleton exists and the legacy path emitted a short basis.
        // Precompute the row → zero-valued-singleton map exactly as emission does.
        let mut singleton_row: Vec<bool> = vec![false; self.m];
        for j in 0..self.n {
            if self.stat[j] == BASIC || self.nb_value(j) != 0.0 {
                continue;
            }
            let (rows, _) = self.cols.col(j);
            if rows.len() == 1 {
                singleton_row[rows[0]] = true;
            }
        }
        // One attempt per row; a slot that admits no entering column is redundant
        // and permanently skipped (the loop always makes progress / terminates).
        for slot in 0..self.m {
            if self.basis[slot] < self.n || xb[slot].abs() > ART_TOL {
                continue; // real column, or a nonzero artificial (a real residual)
            }
            // The artificial's constraint row (column n+r is ±eᵣ).
            let r = self.basis[slot] - self.n;
            if r < self.m && singleton_row[r] {
                continue; // legacy emission handles this row identically — stay neutral
            }
            // Pivot row ρ = e_slotᵀ B⁻¹.
            let mut rho = vec![0.0; self.m];
            rho[slot] = 1.0;
            if self.lu.btran(&mut rho).is_err() {
                return Err(());
            }
            // Largest-|pivot| nonbasic real column in this row.
            let mut q: Option<usize> = None;
            let mut best = PIVOT_MIN;
            for j in 0..self.n {
                if self.stat[j] == BASIC {
                    continue;
                }
                let arj = self.col_dot(j, &rho, art_sign);
                if arj.abs() > best {
                    best = arj.abs();
                    q = Some(j);
                }
            }
            let q = match q {
                Some(q) => q,
                None => continue, // genuinely redundant row: leave the artificial
            };
            // Degenerate pivot: q enters basic (value 0, since it sits at a bound
            // and the step is 0), the artificial leaves nonbasic at its [0,0] bound.
            let leaving = self.basis[slot];
            self.stat[leaving] = AT_LOWER; // artificial fixed at [0,0]
            self.slot_of[leaving] = -1;
            self.basis[slot] = q;
            self.slot_of[q] = slot as i64;
            self.stat[q] = BASIC;
            xb[slot] = self.nb_value(q); // = the bound value; basic-at-its-bound (0-step)
            let col = self.column(q, art_sign);
            let need_refac = self.lu.update(slot, &col).is_err();
            updates_since_refac += 1;
            if need_refac || updates_since_refac >= refac_interval {
                self.refactorize(art_sign)?;
                updates_since_refac = 0;
                xb = self.basic_values(art_sign)?;
            }
        }
        Ok(())
    }

    /// The candidate Farkas dual ray `y = B⁻ᵀ c₁` from the current phase-1 basis
    /// (`c₁` = 1 on basic artificials, 0 elsewhere), the multipliers that make the
    /// artificial sum the dual objective (discopt C-39). At a genuine phase-1
    /// infeasible optimum this `y` proves `A x = b, l ≤ x ≤ u` empty; at a numerical
    /// stall it does not, which is exactly what [`Self::farkas_ray_certifies`]
    /// checks. `None` if the btran fails.
    fn phase1_farkas_ray(&mut self, _art_sign: &[f64]) -> Option<Vec<f64>> {
        let mut y: Vec<f64> = self
            .basis
            .iter()
            .map(|&j| if j >= self.n { 1.0 } else { 0.0 })
            .collect();
        self.lu.btran(&mut y).ok()?;
        Some(y)
    }

    /// Whether the candidate ray `y` is a *verified* Farkas certificate that
    /// `A x = b, l ≤ x ≤ u` is empty (discopt C-39). Delegates to the shared
    /// [`farkas_ray_certifies_cols`], considering only the `n` real columns (the
    /// artificials are not part of the LP whose emptiness is claimed).
    fn farkas_ray_certifies(&self, y: &[f64]) -> bool {
        farkas_ray_certifies_cols(
            self.deadline,
            y,
            &self.cols,
            self.n,
            self.m,
            &self.b,
            &self.lb,
            &self.ub,
        )
    }

    /// #2225: an `Infeasible` solve whose ray the exact rung certified exports that
    /// ray ([`adopt_certified_ray`]).
    fn with_certified_ray(mut sol: LpSolve) -> LpSolve {
        if sol.status == LpStatus::Infeasible {
            adopt_certified_ray(&mut sol.dual);
        }
        sol
    }

    /// Warm-started phase-2-only run from an inherited `start` basis (cert:T1.4).
    ///
    /// Returns `Ok(solution)` iff the warm basis is nonsingular AND primal-feasible
    /// (then a primal phase-2 optimizes the real objective from it). Otherwise
    /// returns `Err(self.cols)` — handing the owned matrix back so the caller can
    /// run the trusted cold two-phase solve on a fresh solver (no clone, no stale
    /// state). This never establishes feasibility from an infeasible warm basis;
    /// phase 1 is left entirely to the cold fallback, so the result is always the
    /// true LP optimum (or the cold path's verdict).
    fn run_warm(mut self, start: &Basis) -> Result<LpSolve, SparseCols> {
        UNCERTIFIED_INFEAS.set(false);
        if !self.install_warm(start) {
            return Err(self.cols);
        }
        // Warm basis is nonsingular + primal-feasible → primal phase 2 only.
        Ok(self.phase_two())
    }

    /// A solver that outlives one solve (#2676): it owns its data, holds `start`
    /// factorized, and each [`Self::resolve`] continues from the basis and the factor the
    /// previous one ended on. `None` when `start` is not a nonsingular primal-feasible
    /// basis of this LP ([`Self::install_warm`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_live(
        cols: SparseCols,
        m: usize,
        n: usize,
        l: &[f64],
        u: &[f64],
        b: &[f64],
        start: &Basis,
        opts: &SimplexOptions,
    ) -> Option<Simplex<'static>> {
        let mut s = Simplex::<'static>::new_from_cols(cols, m, n, &[], l, u, &[], opts);
        s.b = Cow::Owned(b.to_vec());
        s.c = Cow::Owned(vec![0.0; n]);
        s.live_updates = Some(0);
        s.install_warm(start).then_some(s)
    }

    /// Append real columns (#2793), nonbasic at the bound `at` names (`AT_LOWER` /
    /// `AT_UPPER`), which must be zero so the basic values do not move. The basis and
    /// its factorization are indexed by slot, so both are kept; only the artificials,
    /// numbered after the real columns, are renumbered.
    pub(super) fn append_cols(&mut self, more: &SparseCols, l: &[f64], u: &[f64], at: &[i8]) {
        let (n, k) = (self.n, more.ncols());
        debug_assert!(l.len() == k && u.len() == k && at.len() == k);
        self.cols.append(more);
        self.c.to_mut().resize(n + k, 0.0);
        self.lb.splice(n..n, l.iter().copied());
        self.ub.splice(n..n, u.iter().copied());
        self.stat.splice(n..n, at.iter().copied());
        self.slot_of.splice(n..n, std::iter::repeat_n(-1, k));
        for j in self.basis.iter_mut().filter(|j| **j >= n) {
            *j += k;
        }
        self.n += k;
        self.na += k;
        self.row_copy = None;
    }

    /// Primal phase 2 on costs `c` from the basis this live solver holds. A cost change
    /// leaves the basis primal feasible, so nothing is re-marshalled, rescaled or
    /// refactorized. The answer passes the same audits as any other solve's
    /// ([`Self::assemble`]); after anything but `Optimal` the caller drops the solver.
    pub(super) fn resolve(&mut self, c: &[f64], opts: &SimplexOptions) -> LpSolve {
        debug_assert_eq!(c.len(), self.n);
        self.c.to_mut().copy_from_slice(c);
        self.deadline = opts.deadline;
        self.max_iter = opts.max_iter;
        self.total_pivots = 0;
        self.phase_two()
    }

    /// Phase 2 on the true costs from the installed basis (artificials pinned at 0).
    fn phase_two(&mut self) -> LpSolve {
        let art_sign = vec![1.0; self.m];
        let mut cost2 = vec![0.0; self.na];
        cost2[..self.n].copy_from_slice(&self.c);
        let st = match self.simplex_loop(&cost2, &art_sign, false) {
            Ok(()) => LpStatus::Optimal,
            Err(s) => s,
        };
        self.assemble(st, &art_sign)
    }

    /// Install `start` as this solver's basis: factorized, artificials pinned at 0.
    /// `false` when it is malformed, singular or not primal feasible.
    fn install_warm(&mut self, start: &Basis) -> bool {
        let (m, n) = (self.m, self.n);
        // Reject a malformed or non-structural warm basis → cold. A warm basic
        // column must be a real column (an artificial can never be inherited).
        if start.basic_vars.len() != m
            || start.col_status.len() != n
            || start.basic_vars.iter().any(|&j| j >= n)
        {
            return false;
        }
        // #1510: a nonbasic column on an infinite side of its box is not a vertex
        // of this LP (see `dual::nonbasic_at_infinite_bound`); the primal prices
        // it one-sided too, so phase 2 from it can stop at a non-optimal point.
        if super::dual::nonbasic_at_infinite_bound(
            &start.col_status,
            &self.lb[..n],
            &self.ub[..n],
            self.tol,
        )
        .is_some()
        {
            crate::profile::incr(crate::profile::Ctr::PrimalWarmRejectInfBound);
            return false;
        }
        // Ingest nonbasic status for the real columns; pin every artificial to 0
        // (phase-2 config) and nonbasic.
        self.stat[..n].copy_from_slice(&start.col_status);
        for i in 0..m {
            let art = n + i;
            self.stat[art] = AT_LOWER;
            self.slot_of[art] = -1;
            self.lb[art] = 0.0;
            self.ub[art] = 0.0;
        }
        // Basis slots: reset column→slot map, then install the inherited basis.
        for s in self.slot_of.iter_mut() {
            *s = -1;
        }
        for (slot, &j) in start.basic_vars.iter().enumerate() {
            self.slot_of[j] = slot as i64;
            self.stat[j] = BASIC; // keep stat consistent with basic_vars
        }
        self.basis = start.basic_vars.clone();
        // Artificials pinned to 0, so their sign never enters a basic column.
        let art_sign = vec![1.0; m];
        // Nonsingular? A singular inherited basis → cold.
        if self.refactorize(&art_sign).is_err() {
            return false;
        }
        // Primal-feasible? Compute x_B and check every basic value lies within its
        // column's bounds. If not, phase 1 is required — hand back to the cold path.
        let xb = match self.basic_values(&art_sign) {
            Ok(v) => v,
            Err(()) => return false,
        };
        let ftol = 1e-7;
        let feasible = self.basis.iter().enumerate().all(|(slot, &j)| {
            let v = xb[slot];
            v >= self.lb[j] - ftol && v <= self.ub[j] + ftol
        });
        if !feasible {
            if std::env::var("DISCOPT_T14_DBG").is_ok() {
                eprintln!("T14 REJECT primal-infeasible");
            }
            return false;
        }
        if std::env::var("DISCOPT_T14_DBG").is_ok() {
            eprintln!("T14 ACCEPT");
        }
        true
    }

    /// True when `d` is a certified primal unbounded ray for the LP as currently
    /// loaded: `A d = 0`, `cᵀd < 0` under the cost actually in use, and the box
    /// recedes on every coordinate `d` moves. Increments a rejection counter naming
    /// the condition that failed.
    ///
    /// This is the primal mirror of `farkas_ray_certifies_cols`. The ratio test
    /// concluding "no basic variable blocks" is a *statement about `α = B⁻¹A_q`*,
    /// and an ftran that silently returns garbage produces exactly that statement,
    /// so the conclusion has to be re-derived from `A` and `c` directly rather than
    /// inherited from the object under suspicion.
    ///
    /// `cost` is the phase's own cost vector, not `self.c`: in phase 1 the loop is
    /// minimizing infeasibility and `self.c` is not the objective being improved.
    fn ray_certifies_unbounded(&self, d: &mut [f64], cost: &[f64], alpha: &[f64]) -> bool {
        let (m, n) = (self.m, self.n);
        // A basic *artificial* moving along the ray puts the direction in the
        // extended space `[A | art]`; truncating it to the real columns silently
        // drops those entries, so `A d = 0` would be checked against an incomplete
        // vector. Phase 2 pins artificials to [0,0], so the ratio test blocks on
        // them and this is unreachable; phase 1 minimizes a quantity bounded below
        // by zero and therefore has no unbounded direction to find. Refuse either
        // way rather than certify a truncation.
        for i in 0..m {
            if self.basis[i] >= n && alpha[i].abs() > self.tol {
                crate::profile::incr(crate::profile::Ctr::UnboundedRejectRowResidual);
                return false;
            }
        }
        primal_ray_certifies_cols(d, &self.cols, m, n, cost, &self.lb, &self.ub, self.tol)
    }

    /// Whether the `refused` entering columns (`primal_pivot_refusal`) together can move
    /// the objective by at most [`subtol_impact_floor`]: `Σ |d_j|·(u_j − l_j)`, which
    /// weak duality makes a bound on what every pivot on them could still gain.
    ///
    /// The factor may have a few updates in it (`JUDGED_UPDATES`). That is enough here: weak
    /// duality holds for any `y`, `d_j` is computed from the costs and the matrix at that `y` and
    /// not updated, and pricing found no other column to enter at the same `y`. An error in `y`
    /// moves the answer from "optimal" to one more pivot or back, within the floor.
    fn refused_cannot_matter(
        &self,
        refused: &[usize],
        cost: &[f64],
        y: &[f64],
        xb: &[f64],
        art_sign: &[f64],
    ) -> bool {
        let mut left = 0.0f64;
        for &j in refused {
            if self.lb[j] <= -INF || self.ub[j] >= INF {
                return false;
            }
            left += (cost[j] - self.col_dot(j, y, art_sign)).abs() * (self.ub[j] - self.lb[j]);
        }
        let obj: f64 = (0..self.n)
            .map(|j| {
                cost[j]
                    * match self.stat[j] {
                        BASIC => xb[self.slot_of[j] as usize],
                        _ => self.nb_value(j),
                    }
            })
            .sum();
        left <= subtol_impact_floor(obj)
    }

    /// The sub-`tol` column whose pivot would decrease the objective by the most,
    /// when that decrease exceeds [`subtol_impact_floor`] — `None` when the vertex
    /// is optimal at that objective tolerance (#1595).
    ///
    /// Called only where pricing at the absolute `tol` found no entering column.
    /// [`subtol_candidates`] keeps the columns whose `|d_j|·room_j` could clear the
    /// floor; for each, the step `t_j` a pivot would actually take is measured
    /// with a plain (Harris-free, exact-bound) ratio test on `α = B⁻¹A_j`, and the
    /// pivot is worth `|d_j|·t_j`. Scale-free: equilibration rescales `d_j` and
    /// `t_j` inversely, so the product is the same in either space, and an
    /// unrelated column's cost does not enter it. An unblocked direction is worth
    /// `∞`; the ordinary pivot that follows certifies (or refuses) the ray.
    ///
    /// A degenerate candidate (`t_j = 0`) is worth nothing here and does not
    /// enter; this is the same verdict the absolute pricing gives a degenerate
    /// vertex, and it keeps an LP whose sub-`tol` reduced costs cannot move the
    /// objective pivoting exactly as before — the check then costs one FTRAN per
    /// surviving candidate and changes nothing.
    fn subtol_entering(
        &mut self,
        cost: &[f64],
        y: &[f64],
        xb: &[f64],
        art_sign: &[f64],
    ) -> Result<Option<(usize, f64)>, LpStatus> {
        let mut obj = 0.0f64;
        for j in 0..self.n {
            let v = if self.stat[j] == BASIC {
                xb[self.slot_of[j] as usize]
            } else {
                self.nb_value(j)
            };
            obj += cost[j] * v;
        }
        let floor = subtol_impact_floor(obj);
        let (mut cands, suspects) = subtol_scan(
            &self.cols, self.n, cost, &self.lb, &self.ub, &self.stat, y, floor,
        );
        // #1953: a suspect is admitted only when refined duals confirm its sign
        // with a reduced cost above their own measured error, and only when the
        // NS bound from `y` fails to certify the vertex in the first place.
        if !suspects.is_empty()
            && subtol_suspects_matter(
                &self.cols,
                self.m,
                self.n,
                cost,
                &self.lb,
                &self.ub,
                &self.b,
                y,
                obj,
                floor,
                self.subtol_ladder,
            )
        {
            cands.extend(self.confirm_suspects(cost, y, art_sign, &suspects)?);
        }
        let mut best: Option<(usize, f64)> = None;
        let mut best_gain = floor;
        for (j, dj, room) in cands {
            crate::profile::incr(crate::profile::Ctr::SubtolStepTests);
            let dir = if self.is_free(j) {
                if dj < 0.0 {
                    1.0
                } else {
                    -1.0
                }
            } else if self.stat[j] == AT_LOWER {
                1.0
            } else {
                -1.0
            };
            let mut alpha = self.column(j, art_sign);
            if self.lu.ftran(&mut alpha).is_err() {
                crate::profile::incr(crate::profile::Ctr::PrimalExitSubtolFtranFail);
                return Err(LpStatus::Numerical);
            }
            let mut t = room;
            for (i, &a) in alpha.iter().enumerate() {
                let delta = -dir * a;
                let bi = self.basis[i];
                if delta < -self.tol && self.lb[bi] > -INF {
                    t = t.min(((xb[i] - self.lb[bi]) / (-delta)).max(0.0));
                } else if delta > self.tol && self.ub[bi] < INF {
                    t = t.min(((self.ub[bi] - xb[i]) / delta).max(0.0));
                }
            }
            let gain = dj.abs() * t; // `∞` on an unblocked direction
            if gain > best_gain {
                best_gain = gain;
                best = Some((j, dj));
            }
        }
        Ok(best)
    }

    /// The suspects of [`subtol_scan`] whose reduced cost survives one step of
    /// dual refinement (#1953), as `(j, d_j, room_j)` with the refined `d_j`.
    ///
    /// `y` solves `B^T y = c_B` only up to rounding and conditioning. The residual
    /// `r = c_B - B^T y` is formed in double-double and `dy = B^{-T} r` is one
    /// refinement step; `|dy|` is then a measured estimate of `y`'s error, where
    /// [`SUBTOL_NOISE_REL`] is a fixed guess at it. A suspect is confirmed when its
    /// refined `d_j = c_j - A_j^T (y + dy)` (double-double) keeps the improving
    /// sign and exceeds `2 * (|A_j|^T |dy| + gamma * (|c_j| + |A_j|^T |y + dy|))`
    /// -- larger than the error `y` was measured to carry, plus the dot product's
    /// own rounding. An exact `y` has `dy = 0` and confirms an exact `d_j` of any
    /// size; a noisy one is rejected, which is the pre-#1953 verdict.
    fn confirm_suspects(
        &mut self,
        cost: &[f64],
        y: &[f64],
        art_sign: &[f64],
        suspects: &[(usize, f64, f64)],
    ) -> Result<Vec<(usize, f64, f64)>, LpStatus> {
        use super::refine::Dd;
        let m = self.m;
        let mut dy = vec![0.0f64; m];
        for (i, slot) in dy.iter_mut().enumerate() {
            let jb = self.basis[i];
            let mut r = Dd::zero().add_f64(cost[jb]);
            if jb < self.n {
                let (ri, va) = self.cols.col(jb);
                for (&row, &a) in ri.iter().zip(va) {
                    r = r.add_prod(-a, y[row]);
                }
            } else {
                let k = jb - self.n;
                r = r.add_prod(-art_sign[k], y[k]);
            }
            *slot = r.to_f64();
        }
        if dy.iter().any(|v| *v != 0.0) && self.lu.btran(&mut dy).is_err() {
            crate::profile::incr(crate::profile::Ctr::PrimalExitConfirmBtranFail);
            return Err(LpStatus::Numerical);
        }
        if !dy.iter().all(|v| v.is_finite()) {
            return Ok(Vec::new());
        }
        let yr: Vec<f64> = y.iter().zip(&dy).map(|(a, d)| a + d).collect();
        let mut out = Vec::new();
        for &(j, _, room) in suspects {
            let (ri, va) = self.cols.col(j);
            let mut d = Dd::zero().add_f64(cost[j]);
            let (mut mag_dy, mut mag_y) = (0.0f64, 0.0f64);
            for (&row, &a) in ri.iter().zip(va) {
                d = d.add_prod(-a, yr[row]);
                mag_dy += (a * dy[row]).abs();
                mag_y += (a * yr[row]).abs();
            }
            let dj = d.to_f64();
            let err = mag_dy + gamma(ri.len() + 2) * (cost[j].abs() + mag_y);
            let improving = if self.is_free(j) {
                dj != 0.0
            } else {
                (self.stat[j] == AT_LOWER && dj < 0.0) || (self.stat[j] == AT_UPPER && dj > 0.0)
            };
            if improving && dj.abs() > 2.0 * err {
                crate::profile::incr(crate::profile::Ctr::SubtolSuspectConfirmed);
                out.push((j, dj, room));
            }
        }
        Ok(out)
    }

    /// Primal simplex iterations for the given `cost`. Returns Ok(()) at
    /// optimality, Err(Unbounded/IterLimit/Numerical) otherwise.
    fn simplex_loop(
        &mut self,
        cost: &[f64],
        art_sign: &[f64],
        is_phase1: bool,
    ) -> Result<(), LpStatus> {
        let m = self.m;
        let mut updates = self.live_updates.unwrap_or(0);
        let refac_interval = super::dual::refac_interval_default();
        let refac_clock = super::dual::refac_synthetic_clock();
        let mut stall = 0usize;
        // Adaptive refactorization budget (discopt#268 / feral#87): the FT basis
        // update is O(bump²) on non-localized spikes — on a wide lifted-McCormick
        // basis (dense structural columns) a single `update` can cost as much as a
        // full refactorization, and the eta-replay in every subsequent solve grows
        // with the chain. Refactorize once the accumulated update work
        // (`ft_update_work`) exceeds the factor's own nnz, so wide-bump bases
        // refactor often (now O(nnz), not O(m²)) instead of compounding the FT
        // blowup, while narrow-bump bases — whose eta work stays tiny — keep all 48
        // cheap updates between refactorizations. Sound: a refactorization yields
        // the same basis inverse (only fresher), so pivots and the optimum are
        // unchanged. `0` (dense backend, or feral not reporting) disables the gate.
        let mut refac_work_budget = self.lu.factor_nnz();
        let skip_fixed = skip_fixed_forced_for_test().unwrap_or_else(primal_skip_fixed);
        // Devex reference weights γⱼ ≥ 1 for nonbasic pricing, reset per loop
        // (the basis composition differs between Phase 1 and Phase 2). Devex
        // selects the entering column maximizing dⱼ²/γⱼ — a cheap steepest-edge
        // approximation that only changes *which* improving column enters, so it
        // never affects correctness (Bland's rule still guards against cycling).
        let mut gamma = vec![1.0f64; self.na];
        // Maintain x_B incrementally across pivots (rank-1 update per step)
        // instead of recomputing it by a full ftran each iteration; refreshed
        // exactly on every refactorization to bound floating-point drift.
        let mut xb = self.basic_values(art_sign).map_err(|_| {
            crate::profile::incr(crate::profile::Ctr::PrimalExitXbInitFail);
            LpStatus::Numerical
        })?;
        // EXPAND anti-degeneracy (Gill et al.): the Harris ratio-test feasibility
        // tolerance grows slowly from δ_min to δ_max, and a guaranteed minimum step
        // keeps every pivot strictly progressing — breaking the degenerate zero-step
        // stalls that dominate the lifted relaxations, more cheaply than falling into
        // Bland. δ resets to δ_min every EXPAND_RESET iterations (the incremental x_B
        // is refreshed exactly on the ≤48-update refactorizations, so the sub-δ
        // excursions never accumulate). δ_max stays at the pre-existing 1e-7 ceiling
        // — 10× under the 1e-6 feasibility audit — so soundness is unchanged.
        const EXPAND_MIN: f64 = 1e-8;
        const EXPAND_MAX: f64 = 1e-7;
        const EXPAND_RESET: usize = 10_000;
        // #956 T2': with EXPAND suppressed the relaxation is identically zero, so no
        // pivot may push a basic variable outside its true bound.
        let expand_incr = if self.no_expand {
            0.0
        } else {
            (EXPAND_MAX - EXPAND_MIN) / EXPAND_RESET as f64
        };
        let mut expand_tol = if self.no_expand { 0.0 } else { EXPAND_MIN };
        // #956 T2': how many pivots may pass before `x_B` is re-derived exactly.
        // 0 (default) keeps the pre-existing behaviour — refresh only on the
        // ≤48-update refactorizations. See `xb_refresh_cadence`.
        let xb_refresh_every = self.xb_refresh;
        let mut since_xb_refresh = 0usize;
        // #1595: pivots taken by the cost-relative re-pricing, and their budget.
        // The cap only keeps a noise-driven run from churning to `max_iter`.
        let mut subtol_pivots = 0usize;
        let subtol_cap = m + 64;
        // Exact-ratio-test rescues taken when a ray fails certification (#1597),
        // capped like the sub-tol pivots so a pathological LP cannot loop on them.
        let mut ray_rescues = 0usize;
        // Engine work (`DISCOPT_LP_PRIMAL_INCR_PRICING`): reduced costs kept
        // incrementally from the pivot row the Devex update already computes, instead
        // of a fresh BTRAN for `y` plus an O(nnz) re-price every pivot. Re-derived
        // exactly at loop start, after every refactorization, and before any
        // optimality claim (so termination is always decided on exact prices).
        let incr = incr_pricing_enabled();
        let mut dvec: Option<Vec<f64>> = None;
        let mut force_exact = false;
        let mut arow = if incr {
            vec![0.0f64; self.na]
        } else {
            Vec::new()
        };
        let mut amark = if incr {
            vec![false; self.na]
        } else {
            Vec::new()
        };
        let mut atouched: Vec<usize> = Vec::new();
        // Columns pricing can enter, ascending. A fixed column never enters (see
        // `primal_skip_fixed`), its box does not change inside a loop, and phase 2 pins
        // every artificial, so on a lifted relaxation this drops a third of the sweep.
        let priced: Vec<usize> = (0..self.na)
            .filter(|&j| !(skip_fixed && self.lb[j] >= self.ub[j]))
            .collect();
        crate::profile::incr_by(
            crate::profile::Ctr::PrimalFixedNotPriced,
            (self.na - priced.len()) as u64,
        );
        // A kept solver ([`Self::resolve`], #2676) takes its pivot solves sparse in and
        // out and solves the pivot row once per pivot. Not for one-shot solves: the
        // sparse solves sum in another order, and the second row solve is charged to the
        // deterministic work budget, so both would move existing results.
        let kept = self.live_updates.is_some();
        let mut alpha = PivotVec::new(m);
        let mut rho = PivotVec::new(m);
        let mut col = vec![0.0f64; m];
        // Columns set aside for a negligible pivot (`primal_pivot_refusal`), until the
        // next refactorization. `take_any` lets one enter once nothing else is left.
        let refuse_pivots = pivot_refusal_forced_for_test().unwrap_or_else(primal_pivot_refusal);
        let mut refused: Vec<usize> = Vec::new();
        let mut is_refused = vec![false; if refuse_pivots { self.na } else { 0 }];
        let mut take_any = false;
        // Whether the refused ones were refused on the fresh factor too. Another one tells
        // little for the next `JUDGED_UPDATES` updates.
        let mut judged = false;
        let mut visits =
            VertexVisits::new(cycle_stop_forced_for_test().unwrap_or_else(primal_cycle_stop));
        for _iter in 0..self.max_iter {
            // #2705: the ticks of this pivot's solves HiGHS's primal charges to its
            // refactorization clock (`HEkkPrimal::update`): the entering column's
            // FTRAN and the pivot row's BTRAN (the last one taken), not the pricing
            // BTRAN (HiGHS maintains the duals instead).
            let mut rho_tick = 0.0f64;
            // Poll the wall-clock deadline every 256 pivots (cheap relative to a
            // pricing+ftran iteration). A dense, degenerate lifted-McCormick LP
            // can otherwise grind toward `max_iter` and run uninterruptibly for
            // minutes; bailing as IterLimit keeps the enclosing B&B inside its
            // time budget, and the caller treats the loose bound soundly (no
            // prune, gap left uncertified). Checks at _iter == 0 too, so a cold
            // fallback entered already past the deadline returns immediately.
            // Likewise a heuristic sub-MIP's work budget (`crate::work::Limit`).
            // Wall deadline on the finer `DEADLINE_POLL_PIVOTS` cadence, the work
            // budget on the deterministic 256 one (see the dual loop's poll).
            if ((_iter & (super::DEADLINE_POLL_PIVOTS - 1)) == 0
                && crate::clock::over(self.deadline))
                || ((_iter & 255) == 0 && crate::work::over_limit())
            {
                return Err(LpStatus::IterLimit);
            }
            // price: y = B⁻ᵀ c_B ; reduced cost d_j = c_j − yᵀA_j (exact), or the
            // incrementally maintained `dvec` (see `incr` above).
            let use_incr = incr && !force_exact && dvec.is_some();
            force_exact = false;
            let mut y: Vec<f64> = Vec::new();
            if !use_incr {
                y = self.basis.iter().map(|&j| cost[j]).collect();
                let _t = crate::profile::Timer::new(crate::profile::Phase::PriceBtran);
                if self.lu.btran(&mut y).is_err() {
                    crate::profile::incr(crate::profile::Ctr::PrimalExitPriceBtranFail);
                    return Err(LpStatus::Numerical);
                }
            }
            if incr && !use_incr {
                let mut d = vec![0.0f64; self.na];
                for (j, dj) in d.iter_mut().enumerate() {
                    if self.stat[j] != BASIC {
                        *dj = cost[j] - self.col_dot(j, &y, art_sign);
                    }
                }
                dvec = Some(d);
            }
            let bland = stall > 2 * (self.na + 1);
            // choose entering: Devex (max dⱼ²/γⱼ over improving cols), with a
            // Bland's-rule fallback (first improving) once a stall is detected.
            let mut enter: Option<usize> = None;
            let mut enter_dj = 0.0f64;
            let mut best_score = 0.0f64;
            let _t_sweep = crate::profile::Timer::new(crate::profile::Phase::PriceSweep);
            for &j in &priced {
                if self.stat[j] == BASIC || (!refused.is_empty() && is_refused[j]) {
                    continue;
                }
                let dj = match &dvec {
                    Some(d) if incr => d[j],
                    _ => cost[j] - self.col_dot(j, &y, art_sign),
                };
                // A free column sits at 0 under an `AT_LOWER` label and may move
                // in EITHER direction, so it improves on any nonzero reduced
                // cost. Reading the label alone (`AT_LOWER` ⇒ only `dj < 0`
                // improves) made a free column with `dj > 0` invisible to
                // pricing, and the loop below then exited "optimal" with that
                // improving direction untaken (#1061). Two ways that surfaced:
                // in phase 1 the artificials stopped short of zero, so a
                // FEASIBLE LP looked infeasible, the Farkas ray rightly refused
                // to certify it, and the solve returned `Numerical` — which is
                // what silently disabled `bootstrap_finite_bounds` on every
                // model carrying free columns; in phase 2 the same premature
                // exit would certify a non-optimal point as `Optimal`, i.e. a
                // relaxation "lower bound" ABOVE the true LP optimum, which the
                // feasibility-only audit in `assemble` cannot catch.
                let improving = if self.is_free(j) {
                    dj.abs() > self.tol
                } else {
                    (self.stat[j] == AT_LOWER && dj < -self.tol)
                        || (self.stat[j] == AT_UPPER && dj > self.tol)
                };
                if improving {
                    if bland {
                        enter = Some(j);
                        enter_dj = dj;
                        break;
                    }
                    let score = dj * dj / gamma[j];
                    if score > best_score {
                        best_score = score;
                        enter = Some(j);
                        enter_dj = dj;
                    }
                }
            }
            drop(_t_sweep);
            if enter.is_none() && use_incr {
                // Never claim optimality on incrementally updated prices: re-price
                // exactly and look again (this does not count as a pivot).
                crate::profile::incr(crate::profile::Ctr::PrimalIncrExactRecheck);
                force_exact = true;
                continue;
            }
            // Only refused columns are left (exact prices: `use_incr` is false here).
            if enter.is_none() && !refused.is_empty() {
                if updates > 0 && !(judged && updates < JUDGED_UPDATES) {
                    // The small entries may be update drift: look again on a fresh
                    // factor, where the same columns are refused again if they are not.
                    crate::profile::incr(crate::profile::Ctr::Refactorizations);
                    if self.refactorize(art_sign).is_err() {
                        crate::profile::incr(crate::profile::Ctr::PrimalExitRefacFail);
                        return Err(LpStatus::Numerical);
                    }
                    xb = self.basic_values(art_sign).map_err(|_| {
                        crate::profile::incr(crate::profile::Ctr::PrimalExitXbAfterRefacFail);
                        LpStatus::Numerical
                    })?;
                    dvec = None;
                    updates = 0;
                    since_xb_refresh = 0;
                    refac_work_budget = self.lu.factor_nnz();
                    if visits.cycling(&self.stat, self.total_pivots) {
                        return Err(LpStatus::IterLimit);
                    }
                } else {
                    if !is_phase1 && self.refused_cannot_matter(&refused, cost, &y, &xb, art_sign) {
                        crate::profile::incr(crate::profile::Ctr::PrimalRefusedOptimal);
                        return Ok(());
                    }
                    judged = true;
                    take_any = true;
                    force_exact = true;
                }
                for j in refused.drain(..) {
                    is_refused[j] = false;
                }
                continue;
            }
            // #1595: before calling the vertex optimal, ask whether a sub-`tol`
            // reduced cost can still move the objective (see `subtol_candidates`
            // and `Self::subtol_entering`). Phase 2 only: phase 1's costs are the
            // unit artificial weights and its optimum is checked by the handoff.
            if enter.is_none() && !is_phase1 {
                if let Some((j, dj)) = self.subtol_entering(cost, &y, &xb, art_sign)? {
                    if subtol_pivots >= subtol_cap {
                        // Out of budget: an honest refusal, never a claimed optimum.
                        crate::profile::incr(crate::profile::Ctr::SubtolCapNumerical);
                        return Err(LpStatus::Numerical);
                    }
                    subtol_pivots += 1;
                    crate::profile::incr(crate::profile::Ctr::SubtolPivots);
                    enter = Some(j);
                    enter_dj = dj;
                }
            }
            let q = match enter {
                Some(q) => q,
                None => {
                    // Hand the ratio test's own view of x_B to the handoff audit
                    // (#956 T2'); profiling-gated, so production never clones.
                    if crate::profile::enabled() {
                        self.last_xb = xb.clone();
                    }
                    if let Some(k) = self.live_updates.as_mut() {
                        *k = updates;
                    }
                    return Ok(()); // optimal
                }
            };
            // Direction of travel. For a bounded column the status fixes it
            // (at lower ⇒ up, at upper ⇒ down); for a free column the status
            // carries no such information, so take the descent direction from
            // the sign of its reduced cost — `dj < 0` improves by increasing,
            // `dj > 0` by decreasing.
            let dir = if self.is_free(q) {
                if enter_dj < 0.0 {
                    1.0
                } else {
                    -1.0
                }
            } else if self.stat[q] == AT_LOWER {
                1.0
            } else {
                -1.0
            };

            // direction α = B⁻¹ A_q
            {
                let _t = crate::profile::Timer::new(crate::profile::Phase::AlphaFtran);
                if self.entering_column(q, art_sign, kept, &mut alpha).is_err() {
                    crate::profile::incr(crate::profile::Ctr::PrimalExitAlphaFtranFail);
                    return Err(LpStatus::Numerical);
                }
            }
            let alpha_tick = self.lu.last_solve_tick();
            if use_incr {
                // Check the entering price exactly from the column just FTRANed:
                // d_q = c_q - c_Bᵀ(B⁻¹A_q). On a sign flip or a material disagreement
                // the incremental prices have drifted: re-price exactly and choose
                // again (no pivot taken). Otherwise the exact d_q drives the update.
                let mut cb_alpha = 0.0;
                let mut mag = cost[q].abs();
                for &i in &alpha.nz {
                    let t = cost[self.basis[i]] * alpha.v[i];
                    cb_alpha += t;
                    mag += t.abs();
                }
                let dq = cost[q] - cb_alpha;
                let agree = dq * enter_dj > 0.0
                    && (dq - enter_dj).abs() <= 1e-9 * mag.max(1.0) + 1e-6 * dq.abs();
                if !agree {
                    crate::profile::incr(crate::profile::Ctr::PrimalIncrDriftReprice);
                    dvec = None;
                    force_exact = true;
                    continue;
                }
                if let Some(d) = dvec.as_mut() {
                    d[q] = dq;
                }
            }

            // Harris two-pass bounded ratio test. Entering moves by t≥0; basic
            // i has value v_i(t) = xb[i] − dir·t·α[i]. Pass 1 finds the largest
            // step keeping every basic within a small feasibility expansion δ of
            // its bound; pass 2 picks, among columns that truly block within that
            // step, the one with the largest pivot |α_i| (numerical stability),
            // which may push others up to δ past a bound — the accepted Harris
            // trade, with δ ≪ the 1e-6 feasibility tolerance used elsewhere. δ is
            // the EXPAND tolerance for this iteration (grows toward EXPAND_MAX).
            let delta_tol = expand_tol;
            // entering's own bound-flip cap (the step at which q hits its far bound)
            let cap = if self.ub[q] < INF && self.lb[q] > -INF {
                self.ub[q] - self.lb[q]
            } else {
                INF
            };
            // pass 1: largest step under δ-expanded bounds
            let mut t_pass1 = cap;
            for &i in &alpha.nz {
                let delta = -dir * alpha.v[i];
                let bi = self.basis[i];
                if delta < -self.tol {
                    let lb = self.lb[bi];
                    if lb > -INF {
                        let t = (xb[i] - lb + delta_tol) / (-delta);
                        if t < t_pass1 {
                            t_pass1 = t;
                        }
                    }
                } else if delta > self.tol {
                    let ub = self.ub[bi];
                    if ub < INF {
                        let t = (ub - xb[i] + delta_tol) / delta;
                        if t < t_pass1 {
                            t_pass1 = t;
                        }
                    }
                }
            }
            let t_pass1 = t_pass1.max(0.0);
            // pass 2: among true blockers with ratio ≤ t_pass1, take the max pivot
            let mut t_max = cap;
            let mut leave_slot: Option<usize> = None;
            let mut leave_to_upper = false;
            let mut best_pivot = 0.0f64;
            for &i in &alpha.nz {
                let delta = -dir * alpha.v[i];
                let bi = self.basis[i];
                let (t_true, to_upper) = if delta < -self.tol {
                    let lb = self.lb[bi];
                    if lb <= -INF {
                        continue;
                    }
                    (((xb[i] - lb) / (-delta)).max(0.0), false)
                } else if delta > self.tol {
                    let ub = self.ub[bi];
                    if ub >= INF {
                        continue;
                    }
                    (((ub - xb[i]) / delta).max(0.0), true)
                } else {
                    continue;
                };
                if t_true <= t_pass1 + self.tol && alpha.v[i].abs() > best_pivot {
                    best_pivot = alpha.v[i].abs();
                    leave_slot = Some(i);
                    leave_to_upper = to_upper;
                    t_max = t_true;
                }
            }
            // Not under Bland's rule, whose anti-cycling argument needs its own column.
            if refuse_pivots && !take_any && !bland && leave_slot.is_some() {
                let amax = alpha
                    .nz
                    .iter()
                    .fold(1.0f64, |a, &i| a.max(alpha.v[i].abs()));
                if best_pivot < PIVOT_REFUSAL_REL * amax {
                    crate::profile::incr(crate::profile::Ctr::PrimalPivotRefusals);
                    is_refused[q] = true;
                    refused.push(q);
                    continue;
                }
            }
            if leave_slot.is_none() {
                t_max = cap; // no basic blocks → pure bound flip (or unbounded)
            }

            // EXPAND minimum step: on a degenerate (≈zero) blocking step, advance by
            // a guaranteed positive amount so the pivot strictly improves the
            // objective and the search cannot stall. The excursion introduced is
            // ≤ expand_tol (≤ 1e-7); the leaving variable is pinned exactly at its
            // bound as it exits, so nothing persists past the next exact refresh.
            // Bounded by the entering variable's own bound-flip distance `cap`.
            if leave_slot.is_some() {
                let t_min = (expand_tol / best_pivot.max(self.tol)).min(cap);
                if t_max < t_min {
                    t_max = t_min;
                    crate::profile::incr(crate::profile::Ctr::ExpandMinSteps);
                }
            }

            if t_max >= INF {
                // Capture the primal unbounded ray over the real columns (length
                // `n`): entering `q` moves by `dir`, each basic variable follows
                // `x_B -= dir·α`, and `A d = 0` by construction (α = B⁻¹A_q ⇒
                // A_q − B·α = 0). A caller verifies `A d = 0`, box-recession, and
                // `cᵀd < 0` before trusting it, so an artificial leaking in (it is
                // pinned to [0,0] in phase 2, so its ray entry is 0 anyway) cannot
                // make the check pass spuriously.
                let mut ray = vec![0.0; self.n];
                if q < self.n {
                    ray[q] = dir;
                }
                for i in 0..m {
                    let bi = self.basis[i];
                    if bi < self.n {
                        ray[bi] = -dir * alpha.v[i];
                    }
                }
                // #1008: certify the ray before CLAIMING unboundedness.
                //
                // The comment above says a caller verifies this. No caller did —
                // the ray is exported to Python and read by nobody in Rust, while
                // the *status* was returned on faith. `Infeasible` has never been
                // taken on faith (`farkas_ray_certifies_cols`), and the asymmetry
                // is not justified: "the ratio test found no blocking row" is also
                // exactly what a silently broken ftran produces. On the captured
                // QPLIB_2170 relaxation it did — every basic α came back zero for a
                // column that is not zero, giving a ray with one nonzero, |A d| =
                // 1.0 and cᵀd = 0, against an LP HiGHS certifies as optimal at 0.
                //
                // A ray that fails is a numerical breakdown, not an unbounded LP,
                // so the verdict becomes `Numerical` — an honest refusal, and the
                // status that routes into `dense_retry`'s robust LU path (§3:
                // refuse loudly rather than claim). A genuine unbounded ray passes
                // untouched, so no true `Unbounded` is downgraded.
                if self.ray_certifies_unbounded(&mut ray, cost, &alpha.v) {
                    crate::profile::incr(crate::profile::Ctr::UnboundedRayCertified);
                    self.unbounded_ray = ray;
                    return Err(LpStatus::Unbounded);
                }
                // #1597: the Harris test skips `|α_i| <= tol`, so a basic column
                // with a finite bound that moves at a sub-`tol` rate along the ray
                // never blocks — and the direction is NOT a recession direction
                // (the strict certificate above just refused it). Measured on
                // `cvxnonsep_psig40r`'s OA master: row `-1e9·x20 - x81 = b`,
                // `x20 >= 1e-9` basic with α = 1e-9, entering x81 free. On main the
                // ray was certified and the LP reported `Unbounded`; it is bounded.
                // Refusing with `Numerical` is sound but leaves the LP unsolved,
                // and the convex tree then re-solves it until its deadline.
                //
                // The textbook (exact) ratio test is the right answer: such a row
                // DOES block, at `t = slack/|α_i|`. Take the nearest of those
                // blockers as the leaving row and pivot. Entries at or below the
                // FTRAN's roundoff floor (`ε·max|α|`) are not treated as real — a
                // garbage FTRAN that zeroes every α (QPLIB_2170) still finds no
                // blocker and is refused as before. Capped at `m + 64` rescues.
                let amax = alpha.v.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                let floor = f64::EPSILON * amax.max(1.0);
                let mut rescue: Option<(usize, f64, bool)> = None;
                for i in 0..m {
                    let bi = self.basis[i];
                    let delta = -dir * alpha.v[i];
                    if delta.abs() <= floor || delta.abs() > self.tol {
                        continue;
                    }
                    let (t_true, to_upper) = if delta < 0.0 {
                        if self.lb[bi] <= -INF {
                            continue;
                        }
                        (((xb[i] - self.lb[bi]) / (-delta)).max(0.0), false)
                    } else {
                        if self.ub[bi] >= INF {
                            continue;
                        }
                        (((self.ub[bi] - xb[i]) / delta).max(0.0), true)
                    };
                    if rescue.is_none_or(|(_, t, _)| t_true < t) {
                        rescue = Some((i, t_true, to_upper));
                    }
                }
                match rescue {
                    Some((slot, t_true, to_upper)) if ray_rescues < subtol_cap => {
                        ray_rescues += 1;
                        crate::profile::incr(crate::profile::Ctr::RayRescuePivots);
                        leave_slot = Some(slot);
                        leave_to_upper = to_upper;
                        // `t_true` is finite here: the entering column is not
                        // bounded (`cap` is INF, else `t_max` would be finite), and
                        // the blocker's slack and |α_i| > 0 are both finite.
                        t_max = t_true.min(cap);
                    }
                    _ => {
                        crate::profile::incr(crate::profile::Ctr::PrimalExitRayNoRescue);
                        return Err(LpStatus::Numerical);
                    }
                }
            }
            // HiGHS `HEkkPrimal` numerical-trouble check, before the pivot is taken, on
            // the `HFactor` route (`FeralLU::pivot_in_trouble`): the pivot from the
            // column (`alpha[slot]`) against the pivot row of `B⁻¹` times the entering
            // column. On disagreement the current basis is refactorized and the
            // iteration repeated, so a pivot that only drift made nonzero is never
            // taken (it would leave a singular basis to refactorize).
            // `rho` holds this pivot's row of `B⁻¹` already (a kept solver only).
            let mut have_rho = false;
            if let Some(slot) = leave_slot {
                if updates > 0
                    && self.lu.wants_pivot_verify()
                    && self.pivot_row(slot, kept, &mut rho).is_ok()
                {
                    have_rho = kept;
                    rho_tick = self.lu.last_solve_tick();
                    let arq = self.col_dot(q, &rho.v, art_sign);
                    if self.lu.pivot_in_trouble(alpha.v[slot], arq, updates) {
                        crate::profile::incr(crate::profile::Ctr::PrimalPivotTroubleRefactors);
                        crate::profile::incr(crate::profile::Ctr::Refactorizations);
                        if self.refactorize(art_sign).is_err() {
                            crate::profile::incr(crate::profile::Ctr::PrimalExitRefacFail);
                            return Err(LpStatus::Numerical);
                        }
                        xb = self.basic_values(art_sign).map_err(|_| {
                            crate::profile::incr(crate::profile::Ctr::PrimalExitXbAfterRefacFail);
                            LpStatus::Numerical
                        })?;
                        dvec = None;
                        updates = 0;
                        since_xb_refresh = 0;
                        refac_work_budget = self.lu.factor_nnz();
                        if visits.cycling(&self.stat, self.total_pivots) {
                            return Err(LpStatus::IterLimit);
                        }
                        continue;
                    }
                }
            }
            if t_max <= self.tol {
                stall += 1;
                crate::profile::incr(crate::profile::Ctr::DegeneratePivots);
            } else {
                stall = 0;
            }
            // Grow the EXPAND tolerance for the next iteration; reset periodically so
            // it never exceeds EXPAND_MAX (the excursions are cleared by the exact
            // x_B refresh on each refactorization, so the reset never loses ground).
            expand_tol += expand_incr;
            if expand_tol >= EXPAND_MAX {
                expand_tol = EXPAND_MIN;
            }
            crate::profile::incr(if is_phase1 {
                crate::profile::Ctr::Phase1Pivots
            } else {
                crate::profile::Ctr::Phase2Pivots
            });
            self.total_pivots += 1;
            take_any = false;
            // Refused columns stay refused until the first pivot on a fresh factor:
            // looking again after every pivot cost 13 column solves per pivot on hda.
            if updates == 0 {
                for j in refused.drain(..) {
                    is_refused[j] = false;
                }
            }
            if bland {
                crate::profile::incr(crate::profile::Ctr::BlandActivations);
            }

            // Incremental x_B step: basic values move along −dir·α by t_max.
            let q_val = self.nb_value(q); // entering's value before the move
            for &i in &alpha.nz {
                xb[i] -= dir * t_max * alpha.v[i];
            }

            match leave_slot {
                None => {
                    crate::profile::incr(crate::profile::Ctr::BoundFlips);
                    // HiGHS charges a bound flip's FTRAN to the clock too.
                    self.lu.charge_solve_ticks(alpha_tick);
                    // bound flip: entering goes to its other bound, no basis change
                    self.stat[q] = if self.stat[q] == AT_LOWER {
                        AT_UPPER
                    } else {
                        AT_LOWER
                    };
                }
                Some(slot) => {
                    // Devex reference-weight update — uses the OLD basis (the LU
                    // still factorizes it until `update` below). Pivot element is
                    // α at the leaving row; it is nonzero by the ratio test.
                    let pivot = alpha.v[slot];
                    // Set when the pivot row disagrees with the pivot column
                    // (HiGHS `updateVerify`): refactorize after this pivot.
                    let mut verify_refac = false;
                    if incr && dvec.is_some() {
                        // Reduced-cost update from the pivot row α_r = ρᵀA, ρ = B⁻ᵀe_r
                        // (old basis): d_j -= (d_q/α_rq)·α_rj; the leaving column gets
                        // -d_q/α_rq, the entering one 0. Fused with Devex below.
                        // A sub-`tol` pivot (the #1597 ray rescue) would make
                        // d_q/α_rq ill-conditioned: re-price exactly instead.
                        if pivot.abs() > self.tol
                            && (have_rho || self.pivot_row(slot, kept, &mut rho).is_ok())
                        {
                            if !have_rho {
                                rho_tick = self.lu.last_solve_tick();
                            }
                            let d = dvec.as_mut().expect("checked");
                            let theta = d[q] / pivot;
                            let do_devex = !bland && pivot.abs() > self.tol;
                            let gamma_q = gamma[q];
                            // Row-wise when ρ is sparse enough that its rows hold under
                            // half the matrix; else the column-wise dot over all
                            // nonbasic columns (identical α_r either way, up to the
                            // order of the floating-point sums).
                            let _t_row =
                                crate::profile::Timer::new(crate::profile::Phase::PivotRowPrice);
                            if self.row_copy.is_none() {
                                self.row_copy = Some(RowCopy::build(&self.cols, m, self.n));
                            }
                            let rc = self.row_copy.take().expect("row copy built above");
                            let row_work: usize =
                                rho.nz.iter().map(|&i| rc.ptr[i + 1] - rc.ptr[i]).sum();
                            let mut verify_fail = false;
                            if 2 * row_work < rc.nnz {
                                crate::profile::incr(crate::profile::Ctr::PrimalRowPriceSparse);
                                for &i in &rho.nz {
                                    let r = rho.v[i];
                                    for k in rc.ptr[i]..rc.ptr[i + 1] {
                                        let j = rc.col[k];
                                        if !amark[j] {
                                            amark[j] = true;
                                            atouched.push(j);
                                        }
                                        arow[j] += r * rc.val[k];
                                    }
                                    let ja = self.n + i;
                                    if !amark[ja] {
                                        amark[ja] = true;
                                        atouched.push(ja);
                                    }
                                    arow[ja] += r * art_sign[i];
                                }
                                // HiGHS's `updateVerify` (HEkkPrimal.cpp 2539): the pivot
                                // read off the row must agree with the FTRANed column's.
                                let arq = arow[q];
                                if (arq - pivot).abs() > 1e-7 * pivot.abs().max(1.0) {
                                    verify_fail = true;
                                }
                                for &j in &atouched {
                                    let arj = arow[j];
                                    arow[j] = 0.0;
                                    amark[j] = false;
                                    if arj != 0.0 && self.stat[j] != BASIC && j != q {
                                        d[j] -= theta * arj;
                                        if do_devex {
                                            let cand = (arj / pivot) * (arj / pivot) * gamma_q;
                                            if cand > gamma[j] {
                                                gamma[j] = cand;
                                            }
                                        }
                                    }
                                }
                                atouched.clear();
                            } else {
                                crate::profile::incr(crate::profile::Ctr::PrimalRowPriceDense);
                                let arq = self.col_dot(q, &rho.v, art_sign);
                                if (arq - pivot).abs() > 1e-7 * pivot.abs().max(1.0) {
                                    verify_fail = true;
                                }
                                for j in 0..self.na {
                                    if self.stat[j] != BASIC && j != q {
                                        let arj = self.col_dot(j, &rho.v, art_sign);
                                        if arj != 0.0 {
                                            d[j] -= theta * arj;
                                            if do_devex {
                                                let cand = (arj / pivot) * (arj / pivot) * gamma_q;
                                                if cand > gamma[j] {
                                                    gamma[j] = cand;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            self.row_copy = Some(rc);
                            if verify_fail {
                                crate::profile::incr(crate::profile::Ctr::PrimalRowPriceVerifyFail);
                                verify_refac = true;
                            }
                            let leaving0 = self.basis[slot];
                            d[leaving0] = -theta;
                            d[q] = 0.0;
                            if do_devex {
                                gamma[leaving0] = (gamma_q / (pivot * pivot)).max(1.0);
                                if gamma[leaving0] > 1e10 {
                                    for g in gamma.iter_mut() {
                                        *g = 1.0;
                                    }
                                }
                            }
                        } else {
                            dvec = None; // re-derive exactly next iteration
                        }
                    } else if incr {
                        dvec = None;
                    } else if !bland && pivot.abs() > self.tol {
                        let gamma_q = gamma[q];
                        let mut rho = vec![0.0; m];
                        rho[slot] = 1.0;
                        if self.lu.btran(&mut rho).is_ok() {
                            rho_tick = self.lu.last_solve_tick();
                            for j in 0..self.na {
                                if self.stat[j] != BASIC && j != q {
                                    let arj = self.col_dot(j, &rho, art_sign);
                                    let cand = (arj / pivot) * (arj / pivot) * gamma_q;
                                    if cand > gamma[j] {
                                        gamma[j] = cand;
                                    }
                                }
                            }
                            // The leaving variable becomes nonbasic with a fresh weight.
                            let leaving0 = self.basis[slot];
                            gamma[leaving0] = (gamma_q / (pivot * pivot)).max(1.0);
                            // Reframe (reset weights) if drift makes them blow up.
                            if gamma[leaving0] > 1e10 {
                                for g in gamma.iter_mut() {
                                    *g = 1.0;
                                }
                            }
                        }
                    }
                    let leaving = self.basis[slot];
                    self.stat[leaving] = if leave_to_upper { AT_UPPER } else { AT_LOWER };
                    self.slot_of[leaving] = -1;
                    self.basis[slot] = q;
                    self.slot_of[q] = slot as i64;
                    self.stat[q] = BASIC;
                    // the entering variable now occupies this slot
                    xb[slot] = q_val + dir * t_max;
                    // factorization update with the entering column
                    self.scatter_column(q, art_sign, &mut col);
                    let need_refac = {
                        let _t = crate::profile::Timer::new(crate::profile::Phase::FtUpdate);
                        self.lu.update(slot, &col).is_err()
                    };
                    if q < self.n {
                        for &r in self.cols.col(q).0 {
                            col[r] = 0.0;
                        }
                    } else {
                        col[q - self.n] = 0.0;
                    }
                    updates += 1;
                    // Refactorize on: a failed FT update, the fixed refactorization interval, or
                    // the adaptive work gate (accumulated bump-update work exceeded
                    // the factor's nnz — the wide-McCormick-bump regime).
                    let work_gate =
                        refac_work_budget > 0 && self.lu.ft_update_work() > refac_work_budget;
                    // HiGHS checks the clock in `updateFactor`, before this pivot's
                    // solves are charged (they are charged below when the factor stays).
                    let due =
                        super::dual::refac_due(&self.lu, updates, refac_interval, refac_clock);
                    use super::dual::RefacDue;
                    let refactor = need_refac || verify_refac || due != RefacDue::No || work_gate;
                    if !refactor {
                        self.lu.charge_solve_ticks(alpha_tick + rho_tick);
                    }
                    if refactor {
                        // THRU-5: attribute the trigger (priority: FT-fail > cap > gate).
                        crate::profile::incr(if need_refac {
                            // ENGINE-1 (#557): split the FT-fail by feral's own
                            // RefactorCause so the "accuracy-necessary vs
                            // over-conservative" fork is measured. No-op without
                            // DISCOPT_PROFILE (last_refactor() is a cheap field read).
                            if crate::profile::enabled() {
                                use feral::RefactorCause::*;
                                match self.lu.last_refactor().map(|(c, _)| c) {
                                    Some(Growth) => {
                                        crate::profile::incr(crate::profile::Ctr::RefacFtGrowth)
                                    }
                                    Some(TinyPivot) => {
                                        crate::profile::incr(crate::profile::Ctr::RefacFtTinyPivot)
                                    }
                                    Some(Singular) => {
                                        crate::profile::incr(crate::profile::Ctr::RefacFtSingular)
                                    }
                                    // UpdateBudget can't reach here (discopt's fixed-interval cap
                                    // trips first) and None means the dense path;
                                    // leave the sub-split silent, the aggregate still
                                    // counts it.
                                    _ => {}
                                }
                            }
                            crate::profile::Ctr::RefacFtFail
                        } else if due == RefacDue::Interval {
                            crate::profile::Ctr::RefacCap
                        } else if due == RefacDue::Clock {
                            crate::profile::Ctr::RefacClock
                        } else if due == RefacDue::UpdateLimit {
                            crate::profile::Ctr::RefacUpdateLimit
                        } else {
                            crate::profile::Ctr::RefacWorkGate
                        });
                        crate::profile::incr(crate::profile::Ctr::Refactorizations);
                        let _t = crate::profile::Timer::new(crate::profile::Phase::Refactorize);
                        if self.refactorize(art_sign).is_err() {
                            crate::profile::incr(crate::profile::Ctr::PrimalExitRefacFail);
                            return Err(LpStatus::Numerical);
                        }
                        xb = self.basic_values(art_sign).map_err(|_| {
                            crate::profile::incr(crate::profile::Ctr::PrimalExitXbAfterRefacFail);
                            LpStatus::Numerical
                        })?;
                        dvec = None; // fresh factor: re-derive the prices exactly
                        updates = 0;
                        judged = false;
                        since_xb_refresh = 0;
                        refac_work_budget = self.lu.factor_nnz();
                        if visits.cycling(&self.stat, self.total_pivots) {
                            return Err(LpStatus::IterLimit);
                        }
                    } else if xb_refresh_every > 0 && since_xb_refresh >= xb_refresh_every {
                        // #956 T2': re-derive x_B from the basis mid-window. The
                        // ratio test decides which variable leaves and by how much
                        // from `xb`; if `xb` has drifted, it authorises a step that
                        // is infeasible in the values the basis actually holds, and
                        // no later refresh can undo the resulting basis. Refreshing
                        // between refactorizations costs one extra ftran per
                        // `xb_refresh_every` pivots and cannot change the answer —
                        // it only replaces an estimate with the exact value.
                        xb = self.basic_values(art_sign).map_err(|_| {
                            crate::profile::incr(crate::profile::Ctr::PrimalExitXbRefreshFail);
                            LpStatus::Numerical
                        })?;
                        since_xb_refresh = 0;
                        crate::profile::incr(crate::profile::Ctr::XbMidRefresh);
                    } else {
                        since_xb_refresh += 1;
                    }
                }
            }
        }
        Err(LpStatus::IterLimit)
    }

    fn assemble(&mut self, status: LpStatus, art_sign: &[f64]) -> LpSolve {
        let xb = self
            .basic_values(art_sign)
            .unwrap_or_else(|_| vec![0.0; self.m]);
        let mut x = self.assemble_x(&xb);
        let mut obj: f64 = (0..self.n).map(|j| self.c[j] * x[j]).sum();

        // Final feasibility audit before certifying Optimal. x_B is maintained
        // incrementally between the ~48-pivot refactorizations and the Harris
        // ratio test permits small bound excursions, so the returned point can
        // drift. Verify it actually satisfies its bounds and Ax=b.
        //
        // On a *row-residual* failure (Ax=b drift — accumulated update error /
        // ill-conditioning), attempt an in-engine refined recovery: recompute x_B
        // from a fresh, refinement-polished factorization of the same basis and
        // re-audit; only downgrade to Numerical if it still fails. The re-audit is
        // the same soundness gate, so recovery can only rescue a solve that would
        // otherwise be Numerical — never certify a wrong "Optimal".
        //
        // A *bounds* excursion is NOT retried: it is a Harris ratio-test artefact,
        // not a solve-accuracy problem, so a sharper x_B cannot pull the variable
        // back inside its bound (measured: on the lifted corpus every audit failure
        // was a bounds excursion, so refining them was pure wasted work — discopt#364).
        // Either way a genuine Numerical flows to the caller as before (the warm
        // path's cold fallback, or the MILP driver decertifying the gap and branching).
        let audit = |slf: &Simplex, x: &[f64]| {
            audit_feasibility(&slf.cols, slf.m, slf.n, &slf.b, &slf.lb, &slf.ub, x)
        };
        let ended = status == LpStatus::Optimal;
        let status = if status == LpStatus::Optimal {
            match audit(self, &x) {
                Feasibility::Ok => LpStatus::Optimal,
                // Bound excursion: refinement can't help — downgrade directly.
                Feasibility::Bounds => {
                    crate::profile::incr(crate::profile::Ctr::LpAuditBoundsFail);
                    crate::profile::incr(match PRIMAL_ENTRY.get() {
                        PrimalEntry::Dense => crate::profile::Ctr::LpAuditBoundsFailDense,
                        PrimalEntry::Cols => crate::profile::Ctr::LpAuditBoundsFailCols,
                        PrimalEntry::ColsWarm => crate::profile::Ctr::LpAuditBoundsFailColsWarm,
                        PrimalEntry::Other => crate::profile::Ctr::LpAuditBoundsFailOther,
                    });
                    BOUNDS_REFUSAL.set(true);
                    // #956 T2' diagnostic (profiling-gated, so production pays
                    // nothing): re-test `assemble`'s standing claim that a bounds
                    // excursion is a Harris artefact no sharper `x_B` can repair.
                    if crate::profile::enabled() {
                        if let Some(j) = self.first_bound_violator(&x) {
                            crate::profile::incr(if self.stat[j] == BASIC {
                                crate::profile::Ctr::AuditBoundsOnBasic
                            } else {
                                crate::profile::Ctr::AuditBoundsOnNonbasic
                            });
                        }
                        let fixed = match self.refined_basic_values(art_sign) {
                            Some(xb_r) => audit(self, &self.assemble_x(&xb_r)) == Feasibility::Ok,
                            None => false,
                        };
                        crate::profile::incr(if fixed {
                            crate::profile::Ctr::AuditBoundsRefineFixes
                        } else {
                            crate::profile::Ctr::AuditBoundsRefinePersists
                        });
                    }
                    LpStatus::Numerical
                }
                // Row residual: the failure mode iterative refinement can recover.
                Feasibility::Rows => {
                    crate::profile::incr(crate::profile::Ctr::RefinedRecoveryAttemptsPrimal);
                    match self.refined_basic_values(art_sign) {
                        Some(xb_r) => {
                            let x_r = self.assemble_x(&xb_r);
                            if audit(self, &x_r) == Feasibility::Ok {
                                crate::profile::incr(
                                    crate::profile::Ctr::RefinedRecoveryRescuesPrimal,
                                );
                                x = x_r;
                                obj = (0..self.n).map(|j| self.c[j] * x[j]).sum();
                                LpStatus::Optimal
                            } else {
                                crate::profile::incr(crate::profile::Ctr::LpAuditRowsFail);
                                LpStatus::Numerical
                            }
                        }
                        None => {
                            crate::profile::incr(crate::profile::Ctr::LpAuditRowsFail);
                            LpStatus::Numerical
                        }
                    }
                }
            }
        } else {
            status
        };
        // #956 T2' diagnostic: was this LP's box already empty on arrival?
        if crate::profile::enabled() {
            let crossed = (0..self.n).any(|j| self.lb[j] > self.ub[j]);
            if crossed {
                crate::profile::incr(crate::profile::Ctr::LpCrossedBox);
                if status != LpStatus::Optimal {
                    crate::profile::incr(crate::profile::Ctr::LpCrossedBoxAndFailed);
                }
            }
        }
        // #956 follow-through: the terminal verdict histogram, counted once per
        // solve at the simplex's single exit point (after the audit's say).
        crate::profile::incr(match status {
            LpStatus::Optimal => crate::profile::Ctr::LpVerdictOptimal,
            LpStatus::Infeasible => crate::profile::Ctr::LpVerdictInfeasible,
            LpStatus::Numerical => crate::profile::Ctr::LpVerdictNumerical,
            LpStatus::IterLimit => crate::profile::Ctr::LpVerdictIterLimit,
            LpStatus::Unbounded => crate::profile::Ctr::LpVerdictUnbounded,
        });

        // Certificate vector `y = B⁻ᵀ c_B` (length m). On `Optimal` use the real
        // objective costs — these are the row duals feeding a safe (never-too-high)
        // dual bound. On `Infeasible` use the phase-1 costs (1 on artificials, 0
        // elsewhere): the phase-1 multipliers form a Farkas infeasibility ray. The
        // btran is a read-only solve against the final factorization, so it neither
        // perturbs the basis nor the returned `x`/`obj`. Empty on any other status
        // (no meaningful certificate) — and empty too if the btran fails, so the
        // caller simply falls back rather than trusting an unsound vector.
        let dual: Vec<f64> = match status {
            LpStatus::Optimal | LpStatus::Infeasible => {
                let mut y: Vec<f64> = self
                    .basis
                    .iter()
                    .map(|&j| {
                        if status == LpStatus::Optimal {
                            if j < self.n {
                                self.c[j]
                            } else {
                                0.0
                            }
                        } else if j >= self.n {
                            1.0 // basic artificial: phase-1 cost
                        } else {
                            0.0
                        }
                    })
                    .collect();
                if self.lu.btran(&mut y).is_ok() {
                    y
                } else {
                    Vec::new()
                }
            }
            // #517: on a phase-2 `Numerical` breakdown also export the Optimal-style
            // row-dual candidate `y = B⁻ᵀc_B` from the final basis. It is a *candidate*
            // the caller verifies (a Neumaier–Shcherbina safe bound is valid for ANY
            // `y`, so a drifted-basis dual only loosens it, never lifts it above the
            // optimum) — it lets the hda-class no-bound nodes still contribute a sound
            // lower bound.
            //
            // `IterLimit` exports it for the same reason and by the same argument.
            // This arm used to be `Numerical`-only, on the stated grounds that there
            // is "no usable factorization to btran against" — true of the `failed()`
            // path, but NOT of an iteration/deadline exit, which stops a perfectly
            // healthy solve early and leaves its factorization intact (the `is_ok()`
            // guard below still covers the case where it does not). Keeping the dual
            // empty there was load-bearing in the wrong direction: with the #917
            // per-LP deadline it meant an LP cut short by its caller's budget returned
            // NOTHING — no optimum and no floor — so honouring the budget cost a bound
            // outright (bchoco08 1.0 -> None, contvar 171244.81 -> None). The `failed()`
            // path still keeps the empty dual.
            LpStatus::Numerical | LpStatus::IterLimit => {
                let mut y: Vec<f64> = self
                    .basis
                    .iter()
                    .map(|&j| if j < self.n { self.c[j] } else { 0.0 })
                    .collect();
                if self.lu.btran(&mut y).is_ok() {
                    y
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        };
        let ray = std::mem::take(&mut self.unbounded_ray);

        // P1.0 (scip-parity-kernel-plan): drive out any ZERO-valued basic
        // artificial that survived phase 2, so the emitted basis is a full,
        // correctly-labelled basis of real columns whenever the rows are
        // full-rank. `drive_out_basic_artificials` (phase 1) only expels
        // artificials with value > 1e-9 (a real infeasibility residual); a
        // *degenerate* basic artificial (value 0) on a slackless row — the
        // mass-balance equality rows of the convex big-M relaxations — is not
        // touched there, survives to here, and (below) has no zero-valued
        // structural singleton to substitute, so the basis was emitted SHORT
        // and mislabelled. Every warm-start consumer (`PreparedDual`,
        // `run_warm`) then rejects it and silently cold-solves (measured:
        // rsyn0805m 534/537 basics → 90 solves/s instead of ~26k). This pass
        // pivots a nonbasic real column with a nonzero entry in the artificial's
        // row into the basis via a t=0 degenerate pivot: x_B, the optimum, and
        // the duals are all unchanged (pure basis-representation change), and
        // the leaving artificial goes nonbasic at its fixed [0,0] bound
        // (trivially dual-feasible). Only a genuinely rank-deficient (redundant)
        // row admits no such column; there the artificial legitimately stays and
        // the basis is short exactly as before — the warm path still declines,
        // but now honestly rather than on a mislabelled basis. Runs only on the
        // certified-Optimal path; failure-safe (a factor breakdown leaves the
        // basis as-is). Byte-neutral: x/obj/dual are not read from the basis
        // beyond this point except as the representation the warm path consumes.
        // Where the audit refused the point too: `bounds_refusal_dual_cleanup` goes on from the
        // basis and needs all of it (#2914: every one of its starts on batchs121208m was
        // refused as short).
        if ended && (self.expel_zero_artificials || p1_expel_forced_for_test()) {
            crate::profile::incr(crate::profile::Ctr::P1ExpelPasses);
            let _ = self.expel_zero_basic_artificials(art_sign);
        }

        // Export a *complete*, row-ordered basis of real columns (length m).
        //
        // Phase 2 can leave an artificial (column ≥ self.n) basic at value 0 on a
        // degenerate/redundant row — common on the heavily-redundant lifted
        // McCormick relaxations. Naively dropping those slots (the old behaviour)
        // returned fewer than m basic vars, which the warm-start consumer and the
        // dual simplex both reject (they require exactly m), so every
        // cutting-plane re-solve silently cold-started. Substitute that row's own
        // zero-valued structural singleton — its slack column in the [A_ub|I]
        // standard form the warm path uses. Swapping the basic artificial (±eᵢ at
        // 0) for a nonbasic singleton that sits in the same row at value 0 leaves
        // B's support and x_B bit-identical (the entering column was contributing
        // 0 to the RHS and its new basic value is 0), so this is a pure
        // representation fix — the optimum and bound are unchanged.
        let slack_for_row = self.select_row_substitutes(&dual);

        let mut col_status: Vec<i8> = (0..self.n).map(|j| self.stat[j]).collect();
        let mut basic_vars: Vec<usize> = Vec::with_capacity(self.m);
        for i in 0..self.m {
            let bcol = self.basis[i];
            if bcol < self.n {
                basic_vars.push(bcol);
                continue;
            }
            // Basic artificial in this slot: it covers constraint row
            // `r = bcol - self.n` (column n+r is ±eᵣ), which need not equal the
            // slot index `i` once pivots have permuted the basis. Substitute that
            // row's zero-valued singleton (its slack).
            let r = bcol - self.n;
            if slack_for_row[r] >= 0 {
                let s = slack_for_row[r] as usize;
                col_status[s] = BASIC;
                basic_vars.push(s);
            }
            // else: no real substitute available (non-[A_ub|I] caller); the basis
            // stays short and the warm path declines it, exactly as before.
        }
        LpSolve {
            status,
            x,
            obj,
            basis: Basis {
                dse: None,
                col_status,
                basic_vars,
            },
            iters: self.total_pivots,
            dual,
            ray,
            obj_bound_exit: false,
        }
    }

    fn failed(self) -> LpSolve {
        let n = self.n;
        let iters = self.total_pivots;
        LpSolve {
            status: LpStatus::Numerical,
            x: vec![0.0; n],
            obj: 0.0,
            basis: Basis {
                dse: None,
                col_status: vec![AT_LOWER; n],
                basic_vars: Vec::new(),
            },
            iters,
            dual: Vec::new(),
            ray: Vec::new(),
            obj_bound_exit: false,
        }
    }
}

#[cfg(test)]
mod tests {
    fn failed_sol(status: super::LpStatus) -> super::LpSolve {
        super::LpSolve {
            status,
            x: Vec::new(),
            obj: 0.0,
            basis: super::Basis {
                dse: None,
                col_status: Vec::new(),
                basic_vars: Vec::new(),
            },
            iters: 0,
            dual: Vec::new(),
            ray: Vec::new(),
            obj_bound_exit: false,
        }
    }

    /// #2720: an LP that is empty by a hair more than the phase-1 residual test but inside
    /// the certificate's margin ends `Numerical`, and is not solved again under the other
    /// LU policies: they cannot change what the ray proves. Control: with the re-solves
    /// back on, the same LP is solved again and ends the same.
    #[test]
    fn an_uncertifiable_infeasibility_is_not_re_solved_2720() {
        use super::{solve_lp_cols, LpStatus, SimplexOptions};
        use crate::profile::{counter, Ctr};
        let _guard = crate::profile::test_guard();
        let mut checked = 0usize;
        for k in 6..30usize {
            // Free x1..x(k-1) with x(i+1) = 2 x(i), x0 = 1 and xk <= 2^k - 1: empty by 1
            // at the end of the chain, by 2^-k at its start.
            let (m, n) = (k, k + 1);
            let mut a = vec![0.0; m * n];
            for i in 0..m {
                a[i * n + i] = -2.0;
                a[i * n + i + 1] = 1.0;
            }
            let (mut l, mut u) = (vec![-super::INF; n], vec![super::INF; n]);
            (l[0], u[0]) = (1.0, 1.0);
            (l[k], u[k]) = (0.0, 2f64.powi(k as i32) - 1.0);
            let (c, b) = (vec![0.0; n], vec![0.0; m]);
            let run = |retry: bool| {
                let sp = super::SparseCols::from_dense(&a, m, n);
                let o = SimplexOptions {
                    skip_uncertified_retry: !retry,
                    ..SimplexOptions::default()
                };
                crate::profile::set_enabled(true);
                crate::profile::reset();
                let r = solve_lp_cols(sp, m, n, &c, &l, &u, &b, &o);
                let n = |c| counter(c);
                let out = (
                    r.status,
                    n(Ctr::LpInfeasUncertified),
                    n(Ctr::LpUncertifiedRetrySkipped),
                );
                crate::profile::set_enabled(false);
                out
            };
            let (st, uncertified, skipped) = run(false);
            if uncertified == 0 {
                continue;
            }
            assert_eq!((st, uncertified), (LpStatus::Numerical, 1), "k = {k}");
            assert!(skipped >= 1);
            let (st, uncertified, skipped) = run(true);
            assert_eq!((st, skipped), (LpStatus::Numerical, 0), "k = {k}");
            assert!(uncertified >= 2, "the control did not re-solve");
            checked += 1;
        }
        assert!(checked > 0, "no uncertifiable LP in the sweep");
    }

    /// A failure-triggered re-solve is not started once the LP's deadline has passed:
    /// it would run a whole solve that stops at its first poll (0.08 s past the
    /// deadline on a 130k-row MILP node LP) and is then discarded. Control: with no
    /// deadline the same failure is retried, so the gate is what stops it.
    #[test]
    fn no_retry_or_cleanup_starts_past_the_deadline() {
        use super::{cleanup_if_refused, engine_retry, LpStatus, SimplexOptions};
        if !super::super::linsolve::hfactor_active() {
            return; // `DISCOPT_LU_ENGINE=feral`: `engine_retry` never retries
        }
        let mut checked = 0usize;
        let past = SimplexOptions {
            deadline: Some(crate::clock::Instant::now() - std::time::Duration::from_secs(1)),
            ..SimplexOptions::default()
        };
        let open = SimplexOptions::default();
        for status in [LpStatus::IterLimit, LpStatus::Numerical] {
            let mut ran = false;
            let out = engine_retry(failed_sol(status), &past, || {
                ran = true;
                failed_sol(LpStatus::Optimal)
            });
            assert!(!ran, "{status:?}: engine_retry re-solved past the deadline");
            assert_eq!(out.status, status);
            let mut ran = false;
            let out = engine_retry(failed_sol(status), &open, || {
                ran = true;
                failed_sol(LpStatus::Optimal)
            });
            assert!(ran, "{status:?}: control did not retry");
            assert_eq!(out.status, LpStatus::Optimal);
            checked += 2;
        }
        let mut asked = false;
        let out = cleanup_if_refused(
            failed_sol(LpStatus::Numerical),
            true,
            || {
                asked = true;
                None
            },
            0,
            0,
            &[],
            &[],
            &[],
            &[],
            &past,
        );
        assert!(!asked, "the #2236 clean-up started past the deadline");
        assert_eq!(out.status, LpStatus::Numerical);
        let mut asked = false;
        let _ = cleanup_if_refused(
            failed_sol(LpStatus::Numerical),
            true,
            || {
                asked = true;
                None
            },
            0,
            0,
            &[],
            &[],
            &[],
            &[],
            &open,
        );
        assert!(asked, "control: the clean-up was not asked for its matrix");
        checked += 2;
        assert_eq!(checked, 6);
    }

    /// `DISCOPT_LP_PRIMAL_SKIP_FIXED`: default ON, `=0` opts out, anything else refused.
    #[test]
    fn primal_skip_fixed_parse_table() {
        assert_eq!(super::parse_primal_skip_fixed(""), Ok(true));
        assert_eq!(super::parse_primal_skip_fixed(" 1 "), Ok(true));
        assert_eq!(super::parse_primal_skip_fixed("0"), Ok(false));
        assert!(super::parse_primal_skip_fixed("on").is_err());
    }

    /// A fixed nonbasic column with a wrong-signed reduced cost is not a dual
    /// infeasibility: a warm primal from the optimal basis takes no pivot.
    /// `min x1 + x2 - 3 f` s.t. `x1 + 2 f - x2 = 0`, `x1, x2 in [0, 1]`, `f in [0, 0]`,
    /// basis `{x2}` at 0: `y = -1`, `d_x1 = 2`, `d_f = -1` on a column that cannot
    /// move. The old pricing entered `f` and spent a zero-step pivot on it.
    #[test]
    fn warm_primal_does_not_price_fixed_columns() {
        use crate::lp::basis::Basis;
        let cols =
            super::SparseCols::from_csc(vec![0, 1, 2, 3], vec![0, 0, 0], vec![1.0, -1.0, 2.0]);
        let (c, l, u, b) = ([1.0, 1.0, -3.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0]);
        let start = Basis {
            dse: None,
            col_status: vec![super::AT_LOWER, super::BASIC, super::AT_LOWER],
            basic_vars: vec![1],
        };
        let opts = super::SimplexOptions::default();
        let s = super::solve_lp_cols_warm(cols, 1, 3, &c, &l, &u, &b, &start, &opts);
        assert_eq!(s.status, super::LpStatus::Optimal);
        assert_eq!(s.obj, 0.0);
        assert_eq!(s.iters, 0, "a fixed column was priced as improving");
    }

    /// `DISCOPT_LP_PRIMAL_PIVOT_REFUSAL`: default ON, `=0` opts out, anything else refused.
    #[test]
    fn primal_pivot_refusal_parse_table() {
        assert_eq!(super::parse_primal_pivot_refusal(""), Ok(true));
        assert_eq!(super::parse_primal_pivot_refusal(" 1 "), Ok(true));
        assert_eq!(super::parse_primal_pivot_refusal("0"), Ok(false));
        assert!(super::parse_primal_pivot_refusal("on").is_err());
    }

    /// `min c1 x1 + c2 x2` s.t. `1e-7 x1 + s1 = 1e-8`, `a x1 + x2 + s2 = 1`,
    /// `x in [0, 1]`, `s >= 0`, warm from the slack basis. Row 1 blocks `x1` at 0.1 with
    /// the pivot 1e-7, which is negligible against the entry `a` of the same column.
    fn tiny_pivot_lp(on: bool, c1: f64, c2: f64, a: f64) -> super::LpSolve {
        use crate::lp::basis::Basis;
        let cols = super::SparseCols::from_csc(
            vec![0, 2, 3, 4, 5],
            vec![0, 1, 1, 0, 1],
            vec![1e-7, a, 1.0, 1.0, 1.0],
        );
        let start = Basis {
            dse: None,
            col_status: vec![super::AT_LOWER, super::AT_LOWER, super::BASIC, super::BASIC],
            basic_vars: vec![2, 3],
        };
        super::with_pivot_refusal(on, || {
            super::solve_lp_cols_warm(
                cols,
                2,
                4,
                &[c1, c2, 0.0, 0.0],
                &[0.0; 4],
                &[1.0, 1.0, INF, INF],
                &[1e-8, 1.0],
                &start,
                &super::SimplexOptions::default(),
            )
        })
    }

    /// #2894: a column whose pivot is negligible against its own entries waits while
    /// another can enter. Here `x2` enters instead and `x1` then prices out.
    #[test]
    fn primal_refuses_a_negligible_pivot_while_another_column_can_enter() {
        let on = tiny_pivot_lp(true, -1.5, -1.4, 2.0);
        assert_eq!(on.status, super::LpStatus::Optimal);
        assert!((on.obj + 1.4).abs() < 1e-9, "obj {}", on.obj);
        assert_eq!(on.iters, 1);
        let off = tiny_pivot_lp(false, -1.5, -1.4, 2.0);
        assert_eq!(off.status, super::LpStatus::Optimal);
        assert!((off.obj + 1.4).abs() < 1e-9, "obj {}", off.obj);
        assert!(off.iters > 1, "the old rule was expected to pivot on 1e-7");
    }

    /// #2894: when a refused column is the only one left and still matters, it enters:
    /// the rule never stops short of the optimum (`x1 = 0.1`, worth 0.15).
    #[test]
    fn primal_takes_a_refused_column_that_still_matters() {
        let s = tiny_pivot_lp(true, -1.5, 1.0, 1.0);
        assert_eq!(s.status, super::LpStatus::Optimal);
        assert!((s.obj + 0.15).abs() < 1e-6, "obj {}", s.obj);
        assert!(s.iters >= 1);
    }

    /// Where only refused columns are left and all of them matter, a factor is made to look at
    /// them again, but not one for each pivot, and not one for all of them either.
    #[test]
    fn primal_makes_few_factors_for_the_refused_columns() {
        use crate::lp::basis::Basis;
        use crate::profile::{counter, reset, set_enabled, test_guard, Ctr};
        // Column k as `x1` of `tiny_pivot_lp`, in two rows of its own.
        let n = 30usize;
        let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
        for k in 0..n {
            idx.extend([2 * k, 2 * k + 1]);
            val.extend([1e-7, 1.0]);
            ptr.push(idx.len());
        }
        for i in 0..2 * n {
            idx.push(i);
            val.push(1.0);
            ptr.push(idx.len());
        }
        let start = Basis {
            dse: None,
            col_status: [vec![super::AT_LOWER; n], vec![super::BASIC; 2 * n]].concat(),
            basic_vars: (n..3 * n).collect(),
        };
        let _guard = test_guard();
        reset();
        set_enabled(true);
        let s = super::with_pivot_refusal(true, || {
            super::solve_lp_cols_warm(
                super::SparseCols::from_csc(ptr, idx, val),
                2 * n,
                3 * n,
                &[vec![-1.5; n], vec![0.0; 2 * n]].concat(),
                &vec![0.0; 3 * n],
                &[vec![1.0; n], vec![INF; 2 * n]].concat(),
                &[1e-8, 1.0].repeat(n),
                &start,
                &super::SimplexOptions::default(),
            )
        });
        let refused = counter(Ctr::PrimalPivotRefusals);
        let factors = counter(Ctr::Refactorizations);
        set_enabled(false);
        assert_eq!(s.status, super::LpStatus::Optimal);
        assert!((s.obj + 0.15 * n as f64).abs() < 1e-6, "obj {}", s.obj);
        assert!(refused >= n as u64, "{refused} refusals");
        // One for each of the 30 pivots before, and one in all without the limit.
        let most = n.div_ceil(super::JUDGED_UPDATES) as u64;
        assert!(
            (most / 2..=most + 1).contains(&factors),
            "{factors} refactorizations"
        );
    }

    /// #2894: a refused column that cannot move the objective by `subtol_impact_floor`
    /// over its whole box ends the solve as optimal, without the pivot.
    #[test]
    fn primal_stops_when_refused_columns_cannot_matter() {
        let on = tiny_pivot_lp(true, -1e-8, 1.0, 1.0);
        assert_eq!((on.status, on.iters), (super::LpStatus::Optimal, 0));
        assert!((on.obj + 1e-9).abs() <= super::subtol_impact_floor(on.obj));
        let off = tiny_pivot_lp(false, -1e-8, 1.0, 1.0);
        assert_eq!(off.status, super::LpStatus::Optimal);
        assert!(off.iters > 0, "the old rule was expected to pivot");
    }

    /// `DISCOPT_LP_PRIMAL_CYCLE_STOP`: default ON, `=0` opts out, anything else refused.
    #[test]
    fn primal_cycle_stop_parse_table() {
        assert_eq!(super::parse_primal_cycle_stop(""), Ok(true));
        assert_eq!(super::parse_primal_cycle_stop(" 1 "), Ok(true));
        assert_eq!(super::parse_primal_cycle_stop("0"), Ok(false));
        assert!(super::parse_primal_cycle_stop("on").is_err());
    }

    /// Eight rows and columns of an OBBT probe of MINLPLib `maxmineig2`, `max x2`, with a
    /// slack per row. Row 2 blocks `x2` with the pivot 1e-8, so EXPAND's smallest step
    /// moves it by 0.1, and the next exact `x_B` takes that back.
    fn cycling_lp(stop: bool) -> super::LpSolve {
        let cols = super::SparseCols::from_csc(
            vec![
                0, 3, 4, 7, 10, 13, 15, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29,
            ],
            vec![
                2, 3, 4, 0, 2, 3, 4, 5, 6, 7, 1, 6, 7, 6, 7, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6,
                7,
            ],
            vec![
                0.01,
                -0.01,
                -1.0,
                -1.0,
                1e-08,
                -0.9999998797000036,
                -2.222222576098812e-16,
                -1.0,
                1.0,
                -1.0,
                1.0,
                -0.05,
                -0.5,
                -0.05,
                -0.5,
                2.222222576098815e-08,
                -1.0,
                -1.0,
                1.0,
                2.222222576098812e-08,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
            ],
        );
        let mut c = [0.0; 16];
        c[2] = -1.0;
        let lb = [
            1e-08,
            1e-08,
            0.01,
            1e-10,
            1.03e-08,
            1.0799999999999999e-08,
            9.999999999999999e-11,
            9.999999999999999e-11,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let ub = [
            0.5050663590749321,
            90.93063481409861,
            44999992.8340002,
            0.44999992834000196,
            0.9999998800000014,
            0.9999998805000002,
            4499998697.500115,
            44999987.42050123,
            INF,
            INF,
            INF,
            INF,
            INF,
            INF,
            INF,
            INF,
        ];
        let b = [
            -9.999289457356681e-09,
            0.0,
            1.599720724889132e-07,
            -0.009999679052858257,
            -9.999992894573427e-09,
            0.0,
            0.0,
            -0.5,
        ];
        super::with_cycle_stop(stop, || {
            super::super::dual::solve_lp_warm_csc(
                cols,
                8,
                16,
                &c,
                &lb,
                &ub,
                &b,
                None,
                &super::SimplexOptions {
                    tol: 1e-9,
                    max_iter: 100_000,
                    ..Default::default()
                },
            )
        })
    }

    /// A loop that keeps coming back to one vertex is ended there, and the retries that
    /// follow a loop at its iteration limit find the same optimum.
    #[test]
    fn primal_stops_a_loop_that_comes_back_to_one_vertex() {
        let work = |stop| {
            let before = crate::work::lu_tally();
            (cycling_lp(stop), crate::work::lu_tally() - before)
        };
        let ((on, w_on), (off, w_off)) = (work(true), work(false));
        assert_eq!(on.status, super::LpStatus::Optimal);
        // max x2 = 1e8 (x7 + b2 - x0 / 100) with x7 <= x3 <= 0.05 (x4 + x5), all at their bounds.
        assert!((on.obj + 10_000_014.79).abs() < 1e-2, "obj {}", on.obj);
        assert_eq!(
            (on.status, on.obj.to_bits()),
            (off.status, off.obj.to_bits())
        );
        // 71,246 units against 22,062,374: without the stop the loops run to `max_iter`.
        assert!(w_on > 0 && w_off > 100 * w_on, "work {w_on} vs {w_off}");
    }

    /// #2236: `DISCOPT_LP_PRIMAL_DUAL_CLEANUP` graduated default ON; `=0` opts out and a
    /// value outside the table is refused rather than read as either.
    #[test]
    fn primal_dual_cleanup_parse_table_2236() {
        for on in ["", " ", "1", "true", "on"] {
            assert!(super::parse_primal_dual_cleanup(on), "{on:?} must mean ON");
        }
        for off in ["0", "false", "off", " 0 "] {
            assert!(
                !super::parse_primal_dual_cleanup(off),
                "{off:?} must mean OFF"
            );
        }
        assert!(std::panic::catch_unwind(|| super::parse_primal_dual_cleanup("yes")).is_err());
    }

    /// `DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE` graduated default ON (2026-12-01); `=0` opts
    /// out and a value outside the table panics with the flag's name, so a typo is never
    /// read as either. This replaces the whole-solve probe of `test_cleanup_wide.py`,
    /// whose solve stopped reaching the read once the native spatial kernel was removed.
    #[test]
    fn primal_dual_cleanup_wide_parse_table() {
        for on in ["", " ", "1", "true", "on"] {
            assert!(
                super::parse_primal_dual_cleanup_wide(on),
                "{on:?} must mean ON"
            );
        }
        for off in ["0", "false", "off", " 0 "] {
            assert!(
                !super::parse_primal_dual_cleanup_wide(off),
                "{off:?} must mean OFF"
            );
        }
        let err = std::panic::catch_unwind(|| super::parse_primal_dual_cleanup_wide("maybe"))
            .expect_err("an unrecognized value must be refused");
        let msg = err
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
            .expect("a panic message");
        assert!(
            msg.contains("DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE=\"maybe\" is not a recognized value"),
            "{msg}"
        );
    }

    /// PR #2196 review item 2: the logical-dual rescue's value audit accepts a dual
    /// that certifies the verified objective, and refuses one that does not, an open
    /// side the dual needs, or a value below the dual bound's tolerance window.
    #[test]
    fn dual_value_audit_accepts_only_a_certifying_dual() {
        // min x0 + 2 x1  s.t.  x0 + x1 = 1,  0 <= x <= 1.  OPT = 1 at x = (1, 0).
        let a = [1.0, 1.0];
        let cols = SparseCols::from_dense(&a, 1, 2);
        let (c, b, l, u) = ([1.0, 2.0], [1.0], [0.0, 0.0], [1.0, 1.0]);
        let mut checked = 0;
        // y = 1: reduced costs (0, 1), L = 1 + 0 + 0 = 1 = OPT.
        assert!(dual_value_certifies_cols(
            &[1.0],
            &cols,
            2,
            1,
            &c,
            &b,
            &l,
            &u,
            1.0,
            1e-9
        ));
        checked += 1;
        // Either sign convention: y = -1 is read as +1 too.
        assert!(dual_value_certifies_cols(
            &[-1.0],
            &cols,
            2,
            1,
            &c,
            &b,
            &l,
            &u,
            1.0,
            1e-9
        ));
        checked += 1;
        // y = 0: L = 0, a gap of 1 -- not a certificate of 1.
        assert!(!dual_value_certifies_cols(
            &[0.0],
            &cols,
            2,
            1,
            &c,
            &b,
            &l,
            &u,
            1.0,
            1e-9
        ));
        checked += 1;
        // A claimed value above OPT (a suboptimal point) is not certified by y = 1.
        assert!(!dual_value_certifies_cols(
            &[1.0],
            &cols,
            2,
            1,
            &c,
            &b,
            &l,
            &u,
            1.5,
            1e-9
        ));
        checked += 1;
        // Open lower side on x1 with a positive reduced cost: L = -inf, no certificate.
        let l_open = [0.0, -INF];
        assert!(!dual_value_certifies_cols(
            &[1.0],
            &cols,
            2,
            1,
            &c,
            &b,
            &l_open,
            &u,
            1.0,
            1e-9
        ));
        checked += 1;
        // Wrong length / non-finite duals are refused.
        assert!(!dual_value_certifies_cols(
            &[],
            &cols,
            2,
            1,
            &c,
            &b,
            &l,
            &u,
            1.0,
            1e-9
        ));
        assert!(!dual_value_certifies_cols(
            &[f64::NAN],
            &cols,
            2,
            1,
            &c,
            &b,
            &l,
            &u,
            1.0,
            1e-9
        ));
        checked += 2;
        assert_eq!(checked, 7);
    }

    /// Engine step 2: the row-wise copy behind the hyper-sparse pivot row must
    /// reproduce α_r = ρᵀA column for column. Deterministic pseudo-random 7x9
    /// pattern with empty rows and columns; every (ρ, j) pair is compared against
    /// `SparseCols::dot` (the column-wise arm), and the comparisons are counted.
    #[test]
    fn row_copy_reproduces_column_dots() {
        let (m, n) = (7usize, 9usize);
        let mut dense = vec![0.0; m * n];
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        for i in 0..m {
            for j in 0..n {
                // row 3 and column 5 stay empty
                if i != 3 && j != 5 && next() < 0.35 {
                    dense[i * n + j] = next() * 4.0 - 2.0;
                }
            }
        }
        let sp = SparseCols::from_dense(&dense, m, n);
        let rc = RowCopy::build(&sp, m, n);
        assert_eq!(rc.nnz, dense.iter().filter(|v| **v != 0.0).count());
        let mut checked = 0usize;
        for trial in 0..20 {
            let rho: Vec<f64> = (0..m)
                .map(|i| {
                    if (i + trial) % 3 == 0 {
                        next() - 0.5
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut arow = vec![0.0; n];
            for i in 0..m {
                if rho[i] != 0.0 {
                    for k in rc.ptr[i]..rc.ptr[i + 1] {
                        arow[rc.col[k]] += rho[i] * rc.val[k];
                    }
                }
            }
            for j in 0..n {
                let want = sp.dot(j, &rho);
                assert!(
                    (arow[j] - want).abs() <= 1e-14,
                    "col {j}: {} vs {want}",
                    arow[j]
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 20 * n);
    }

    /// #2115: a reduced cost that is rounding residue of `y` must not pass the
    /// sub-`tol` noise test as real. Shape of the `m6` master's failure: an open
    /// `c = 0` slack (`[0, ∞)`, one entry) on a row whose `y_i` is 1e-15 of
    /// residue while `‖y‖∞ = 12`. Locally `d_j = −y_i` is "relative size 1", so
    /// the local-terms test calls it a candidate (premise; FAILS if that ever
    /// changes and the test stops exercising the defect); measured against
    /// `‖a_j‖₁·‖y‖∞` it is a suspect, routed to verification instead. A genuine
    /// sub-`tol` reduced cost of the #1595 shape (`d_y = −1/7.5e9` on the row that
    /// IS `‖y‖∞`) must stay a candidate under both arms.
    #[test]
    fn subtol_noise_is_measured_against_y_scale_2115() {
        // col0: row0 (+1), [0, 1], c = 1 (gives row0 a large dual);
        // col1: row1 (+1), [0, ∞), c = 0 (the open slack).
        let sp = SparseCols::from_csc(vec![0, 1, 2], vec![0, 1], vec![1.0, 1.0]);
        let cost = vec![1.0, 0.0];
        let lb = vec![0.0, 0.0];
        let ub = vec![1.0, INF];
        let stat = vec![AT_LOWER, AT_LOWER];
        let y = vec![12.0, 1e-15];
        let floor = subtol_impact_floor(0.0);
        let mut checks = 0usize;
        let (cand, susp) = subtol_scan_with(&sp, 2, &cost, &lb, &ub, &stat, &y, floor, false);
        assert!(
            cand.iter().any(|c| c.0 == 1),
            "premise: local test takes the residue"
        );
        checks += 1;
        assert!(susp.iter().all(|c| c.0 != 1));
        checks += 1;
        let (cand, susp) = subtol_scan_with(&sp, 2, &cost, &lb, &ub, &stat, &y, floor, true);
        assert!(
            cand.iter().all(|c| c.0 != 1),
            "residue must not be a candidate"
        );
        checks += 1;
        assert!(
            susp.iter().any(|c| c.0 == 1),
            "residue must be a suspect (verified)"
        );
        checks += 1;

        // #1595 shape: min −x  s.t.  7.5e9·x − y = 0 row, the open column's dual
        // is the largest one, so its d_y is real at both scales.
        let sp2 = SparseCols::from_csc(vec![0, 1], vec![0], vec![-1.0]);
        let yr = vec![1.0 / 7.5e9];
        for global in [false, true] {
            let (cand, _) = subtol_scan_with(
                &sp2,
                1,
                &[0.0],
                &[0.0],
                &[INF],
                &[AT_LOWER],
                &[-yr[0]],
                subtol_impact_floor(1.0),
                global,
            );
            assert!(
                cand.iter().any(|c| c.0 == 0),
                "genuine sub-tol d_j lost (global={global})"
            );
            checks += 1;
        }
        assert_eq!(checks, 6);
    }
    use super::*;

    /// #A0'.1: a nonbasic row singleton at a NONZERO bound is a valid basis
    /// substitute when its reduced cost vanishes.
    ///
    /// The export pass that completes a short basis used to require the candidate
    /// to sit at value 0. That tests the wrong quantity. Swapping a row singleton
    /// `s` into the slot replaces B's `±e_r` with `a·e_r` and leaves `x`
    /// bit-identical whatever `s`'s value — a basic variable may hold any value.
    /// What the swap can invalidate is the exported `dual`, which needs
    /// `c_s − yᵀA_s = 0`. So the admissible test is on the reduced cost, and the
    /// value test misses every dual-degenerate case.
    ///
    /// Concretely: `neos-2624317-amur` exported 338 basic variables for m = 342
    /// because 50 rows had their slack nonbasic at a nonzero value. A short basis
    /// makes `separate_gomory_cols` return empty (`lp/gomory.rs:233`) and
    /// `PreparedDual::prepare` refuse every warm start — no cuts, no warm starts,
    /// and no counter recording either.
    ///
    /// This pins the rule itself. Row 1's singleton `x2` is nonbasic at its
    /// nonzero upper bound with `c = 0`, so under any `y` with `y[1] = 0` its
    /// reduced cost is 0 and it must be accepted; `x3`, a singleton in row 2 with
    /// `c = 5`, has reduced cost 5 and must be refused.
    #[test]
    fn a_nonzero_valued_row_singleton_substitutes_when_its_reduced_cost_vanishes() {
        // 3 rows x 4 cols. x0 spans rows 0-2; x1,x2,x3 are singletons in rows
        // 0,1,2 respectively.
        //   col0 = (1,1,1)  col1 = (1,0,0)  col2 = (0,1,0)  col3 = (0,0,1)
        let a = [
            1.0, 1.0, 1.0, // col 0
            1.0, 0.0, 0.0, // col 1
            0.0, 1.0, 0.0, // col 2
            0.0, 0.0, 1.0, // col 3
        ];
        // column-major dense -> the LpView the constructor consumes is row-major,
        // so build the CSC-equivalent through LpView's own layout: a[i*n + j].
        let n = 4usize;
        let m = 3usize;
        let mut row_major = vec![0.0; m * n];
        for j in 0..n {
            for i in 0..m {
                row_major[i * n + j] = a[j * m + i];
            }
        }
        let c = [0.0, 0.0, 0.0, 5.0];
        let l = [0.0, 0.0, 0.0, 2.0];
        let u = [10.0, 10.0, 4.0, 10.0];
        let b = [1.0, 1.0, 1.0];
        let lp = LpView {
            a: &row_major,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let mut sx = Simplex::new(&lp, &b, &SimplexOptions::default());

        // Hand-set the nonbasic statuses the rule reads. x2 sits AT_UPPER (value
        // 4, nonzero); x1 and x3 sit at their zero lower bounds.
        sx.stat[0] = BASIC;
        sx.stat[1] = AT_LOWER;
        sx.stat[2] = AT_UPPER;
        sx.stat[3] = AT_LOWER;
        assert_eq!(
            sx.nb_value(2),
            4.0,
            "x2 must be nonbasic at a NONZERO value"
        );
        assert_eq!(
            sx.nb_value(3),
            2.0,
            "x3 must also be nonbasic at a NONZERO value"
        );

        // A dual with y = 0 everywhere: d_j = c_j. So x1 (c=0) and x2 (c=0)
        // qualify on reduced cost; x3 (c=5) does not.
        let dual = vec![0.0; m];
        let pick = sx.select_row_substitutes(&dual);

        assert_eq!(
            pick[0], 1,
            "row 0: x1 is a zero-valued singleton, accepted by the original pass"
        );
        assert_eq!(
            pick[1], 2,
            "row 1: x2 is nonbasic at 4.0 with zero reduced cost -- the case the \
             value test misses and this change adds"
        );
        assert_eq!(
            pick[2], -1,
            "row 2: x3 has reduced cost 5, so substituting it would contradict \
             the exported dual; it must be refused"
        );

        // Note on pass 1's own rule, unchanged here: it admits a zero-VALUED
        // candidate without consulting its reduced cost, so it can hand back a
        // basis whose dual solution differs from the exported `y`. That is
        // pre-existing and benign in effect -- `separate_gomory_cols` recomputes
        // the vertex from the basis, and `PreparedDual::prepare` re-checks dual
        // feasibility and declines -- so the cost is a refused warm start, never
        // a wrong bound. Tightening pass 1 to match pass 2 would be a strictly
        // narrower rule and is deliberately NOT done here: it could shorten a
        // basis that completes today.

        // Monotonicity: with no usable `y`, pass 2 is skipped and the result is
        // exactly the original value-test outcome.
        let none = sx.select_row_substitutes(&[]);
        assert_eq!(none[0], 1, "pass 1 still fires without a dual");
        assert_eq!(
            none[1], -1,
            "without a dual the nonzero-valued singleton must NOT be taken"
        );
    }

    fn solve(a: &[f64], m: usize, n: usize, b: &[f64], c: &[f64], l: &[f64], u: &[f64]) -> LpSolve {
        let lp = LpView { a, m, n, c, l, u };
        solve_lp(&lp, b, &SimplexOptions::default())
    }

    /// #1061: a **free** column must be priced in both directions.
    ///
    /// The engine parks a free column under `AT_LOWER` and lets `nb_value` sit it
    /// at 0, but `AT_LOWER` elsewhere *means* "may only increase". Pricing read the
    /// label, so a free column whose reduced cost was POSITIVE — improving by
    /// decreasing — was never selected and the loop exited "optimal" with an
    /// improving direction still on the table.
    ///
    /// Both columns here are free and neither is a row singleton, so the crash
    /// basis cannot pre-empt phase 1: both rows start with a basic artificial. At
    /// that basis the phase-1 duals give x0 a reduced cost of +2, the only
    /// improving move. Before the fix phase 1 stopped with the artificials at 5 and
    /// 3, the Farkas ray (rightly) refused to certify a FEASIBLE LP infeasible, and
    /// the solve came back `Numerical`. The system has one solution, so `Optimal`
    /// here is not a tolerance judgement: x0 = -4, x1 = -1.
    #[test]
    fn a_free_column_with_a_positive_reduced_cost_still_prices_in() {
        // row 0:  x0 + x1 = -5
        // row 1:  x0 - x1 = -3
        let a = [1.0, 1.0, 1.0, -1.0];
        let c = [1.0, 0.0];
        let l = [-INF, -INF];
        let u = [INF, INF];
        let b = [-5.0, -3.0];
        let sol = solve(&a, 2, 2, &b, &c, &l, &u);
        assert_eq!(
            sol.status,
            LpStatus::Optimal,
            "feasible LP with a free column must solve, got {:?}",
            sol.status
        );
        assert!(
            (sol.x[0] - (-4.0)).abs() < 1e-9,
            "x0 = {}, want -4",
            sol.x[0]
        );
        assert!(
            (sol.x[1] - (-1.0)).abs() < 1e-9,
            "x1 = {}, want -1",
            sol.x[1]
        );
        assert!(
            (sol.obj - (-4.0)).abs() < 1e-9,
            "obj = {}, want -4",
            sol.obj
        );
    }

    /// The same conflation seen from the objective side — and the reason this is a
    /// SOUNDNESS bug, not just a stalled solve.
    ///
    /// `x0` is free and appears in both rows, so the crash basis cannot pick it up;
    /// the two slacks are row singletons, crash in, and leave phase 1 with nothing
    /// to do. Phase 2 therefore starts with `x0` nonbasic at 0 carrying reduced cost
    /// +1 — improving only by DECREASING. Reading the `AT_LOWER` label, pricing saw
    /// no improving column and returned `Optimal` at 0, while the true optimum is
    /// -10. `assemble`'s audit checks feasibility alone and 0 IS feasible, so the
    /// wrong value was certified: a relaxation lower bound 10 above the LP optimum,
    /// which is exactly what lets a branch-and-bound prune the true optimum.
    #[test]
    fn phase_two_must_not_certify_optimal_with_a_free_column_still_improving() {
        // row 0:  x0 + s0 = 0        row 1:  x0 + s1 = 0
        // x0 free, s0, s1 in [0, 10]  =>  min x0 = -10.
        let a = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let c = [1.0, 0.0, 0.0];
        let l = [-INF, 0.0, 0.0];
        let u = [INF, 10.0, 10.0];
        let b = [0.0, 0.0];
        let sol = solve(&a, 2, 3, &b, &c, &l, &u);
        assert_eq!(sol.status, LpStatus::Optimal, "status {:?}", sol.status);
        assert!(
            (sol.obj - (-10.0)).abs() < 1e-9,
            "obj = {}, want -10 (the premature exit certifies 0)",
            sol.obj
        );
    }

    /// The #956 T2′ exact-`x_B` refresh must be a pure accuracy change: it replaces
    /// an estimate with the value the basis already holds, so no cadence may move
    /// the optimum. Also proves the seam is live — with `xb_refresh = 1` the
    /// mid-window branch runs on every pivot, and the answer is unchanged.
    #[test]
    fn xb_refresh_cadence_cannot_move_the_optimum() {
        // Same LP as `two_constraint_lp`; optimum -5 at x0=3, x1=1.
        let a = [1.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let c = [-1.0, -2.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [INF; 4];
        let b = [4.0, 6.0];
        let opts = SimplexOptions::default();
        let mut objs = Vec::new();
        for k in [0usize, 1, 4, 16] {
            let lp = LpView {
                a: &a,
                m: 2,
                n: 4,
                c: &c,
                l: &l,
                u: &u,
            };
            let mut sx = Simplex::new(&lp, &b, &opts);
            sx.xb_refresh = k;
            let r = sx.run();
            assert_eq!(r.status, LpStatus::Optimal, "cadence {k}");
            objs.push(r.obj);
        }
        assert_eq!(objs.len(), 4, "probe did not fire for every cadence");
        for (k, obj) in [0usize, 1, 4, 16].iter().zip(&objs) {
            assert!(
                (obj - objs[0]).abs() < 1e-9,
                "cadence {k} moved obj to {obj}"
            );
            assert!((obj - (-5.0)).abs() < 1e-6, "cadence {k} obj {obj}");
        }
    }

    #[test]
    fn knapsack_lp_relaxation() {
        // max 16(x0+x1+x2+x3) s.t. 5Σx + s = 9, x∈[0,1], s∈[0,inf]
        // min -16Σx. Optimum: Σx = 9/5 = 1.8 → obj -28.8.
        let a = [5.0, 5.0, 5.0, 5.0, 1.0];
        let c = [-16.0, -16.0, -16.0, -16.0, 0.0];
        let l = [0.0; 5];
        let u = [1.0, 1.0, 1.0, 1.0, INF];
        let r = solve(&a, 1, 5, &[9.0], &c, &l, &u);
        assert_eq!(r.status, LpStatus::Optimal);
        assert!((r.obj - (-28.8)).abs() < 1e-6, "obj {}", r.obj);
        assert!((5.0 * r.x[..4].iter().sum::<f64>() + r.x[4] - 9.0).abs() < 1e-6);
    }

    #[test]
    fn two_constraint_lp() {
        // min -x0 - 2 x1 s.t. x0+x1+s0=4, x0+3x1+s1=6, x∈[0,inf], s∈[0,inf]
        // Optimum at x0=3,x1=1 → -5? check: x0+x1=4, x0+3x1=6 → x1=1,x0=3, obj -5.
        let a = [1.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let c = [-1.0, -2.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [INF; 4];
        let r = solve(&a, 2, 4, &[4.0, 6.0], &c, &l, &u);
        assert_eq!(r.status, LpStatus::Optimal);
        assert!((r.obj - (-5.0)).abs() < 1e-6, "obj {}", r.obj);
        assert!((r.x[0] - 3.0).abs() < 1e-6 && (r.x[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn equality_constraint_feasible() {
        // min x0+x1 s.t. x0+x1=2 (equality, no slack), x∈[0,inf]. obj 2.
        let a = [1.0, 1.0];
        let c = [1.0, 1.0];
        let l = [0.0, 0.0];
        let u = [INF, INF];
        let r = solve(&a, 1, 2, &[2.0], &c, &l, &u);
        assert_eq!(r.status, LpStatus::Optimal);
        assert!((r.obj - 2.0).abs() < 1e-6, "obj {}", r.obj);
    }

    #[test]
    fn infeasible_detected() {
        // x0 + s = 1, s∈[0,inf], x0∈[2,inf]: x0≥2 but x0≤1 → infeasible.
        let a = [1.0, 1.0];
        let c = [1.0, 0.0];
        let l = [2.0, 0.0];
        let u = [INF, INF];
        let r = solve(&a, 1, 2, &[1.0], &c, &l, &u);
        assert_eq!(r.status, LpStatus::Infeasible);
    }

    /// A tiny redundant-row feasible LP that used to false-infeasible (discopt
    /// C-39). Two identical rows `x + s = 1` (a degenerate/redundant pair) with a
    /// third `x + s3 = 1`: phase-1 can leave an artificial basic on the redundant
    /// row. The LP is trivially feasible (`x = 0, s = s3 = 1`); the fix must return
    /// Optimal (or at worst a non-`Infeasible` Numerical), never `Infeasible`.
    #[test]
    fn c39_redundant_row_not_false_infeasible() {
        // Columns: x, s1, s2, s3 (all ≥ 0). Rows:
        //   x + s1      = 1
        //   x      + s2 = 1   (redundant with row 0 up to the slack identity)
        //   x           + s3 = 1
        let a = [
            1.0, 1.0, 0.0, 0.0, // row 0
            1.0, 0.0, 1.0, 0.0, // row 1
            1.0, 0.0, 0.0, 1.0, // row 2
        ];
        let c = [1.0, 0.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [INF; 4];
        let r = solve(&a, 3, 4, &[1.0, 1.0, 1.0], &c, &l, &u);
        assert_ne!(
            r.status,
            LpStatus::Infeasible,
            "feasible redundant-row LP must not be reported Infeasible"
        );
    }

    /// A genuinely-infeasible node LP whose Farkas ray touches `−1` **surplus** slacks
    /// (`≥`-constraints in `[A | −I]` standard form), the class that regressed the AMP
    /// piecewise/trig-square relaxation solves after C-39 (main #554). The LP is
    /// infeasible (HiGHS agrees, supplying a dual ray with `g₀ > 0`), but the C-39
    /// slack recovery only knew `+1` slacks, so the ray's open surplus-slack term
    /// collapsed `g₀` to `−∞`, the certification bailed, and the engine returned the
    /// honest-but-non-fathoming `Numerical` instead of `Infeasible`. The MILP B&B then
    /// could not prune the infeasible node, grinding to the node cap → the solve
    /// reported `iteration_limit` where `optimal` was expected.
    ///
    /// Fixture: a captured node LP (`m=159, n=186`, 12 `−1` surplus slacks on the
    /// `≥`-rows) from the trig-square piecewise relaxation of
    /// `test_continuous_trig_square_uses_direct_piecewise_relaxation`. The `−1`
    /// surplus-slack recovery (`s_i ≤ max_x (A x)_i − b_i`) makes the ray certify.
    /// FAILS pre-fix (returns `Numerical`); passes after (`Infeasible`).
    /// #649 regression: the bchoco06 root uniform relaxation (equilibrated +
    /// flushed, standard form 833×1182). The shipped `solve_lp_warm_csc` path
    /// applies its own pow2 `Scaling::from_sparse` on top; on this already-
    /// equilibrated LP that scaled solve unscales just past the feasibility audit
    /// and returned `Numerical` (no bound) — the bchoco06 "no finite dual bound"
    /// defect (issue #649). The unscaled cold solve of the identical LP is clean
    /// (`solve_lp_cols` → Optimal, obj ≈ −1.0, matching HiGHS's −0.99999). The
    /// unscaled fallback in `solve_lp_warm_csc` must recover that bound.
    ///
    /// Fails pre-fix (`solve_lp_warm_csc` → Numerical); passes after.
    #[test]
    fn bchoco06_illcond_scaled_path_recovers_bound_649() {
        let json = include_str!("testdata/bchoco06_illcond_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b) = parse_lp_fixture(json);

        // Ground truth: the UNSCALED cold solve (no Rust scaling) is clean.
        let sp_cold = SparseCols::from_csc(col_ptr.clone(), row_idx.clone(), vals.clone());
        let cold = solve_lp_cols(sp_cold, m, n, &c, &l, &u, &b, &SimplexOptions::default());
        assert_eq!(
            cold.status,
            LpStatus::Optimal,
            "unscaled cold solve of the bchoco06 root LP must be Optimal"
        );
        assert!(
            (cold.obj - (-0.9999893)).abs() < 1e-4,
            "unscaled obj {} must match the HiGHS bound ≈ -0.99999",
            cold.obj
        );

        // The shipped scaled path (Scaling::from_sparse ON) must ALSO reach the
        // bound now, via the #649 unscaled fallback — not Numerical/IterLimit.
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let scaled = crate::lp::simplex::dual::solve_lp_warm_csc(
            sp,
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            None,
            &SimplexOptions::default(),
        );
        assert_eq!(
            scaled.status,
            LpStatus::Optimal,
            "scaled solve_lp_warm_csc must recover Optimal via the #649 unscaled \
             fallback (was Numerical), got {:?}",
            scaled.status
        );
        assert!(
            (scaled.obj - cold.obj).abs() <= 1e-6 * (1.0 + cold.obj.abs()),
            "scaled-path obj {} must equal the unscaled cold obj {}",
            scaled.obj,
            cold.obj
        );
    }

    #[test]
    fn c39_surplus_slack_infeasible_certifies() {
        let json = include_str!("testdata/c39_surplus_slack_infeasible_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b) = parse_lp_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let r = solve_lp_cols(sp, m, n, &c, &l, &u, &b, &SimplexOptions::default());
        assert_eq!(
            r.status,
            LpStatus::Infeasible,
            "genuinely-infeasible node LP with −1 surplus slacks (HiGHS-infeasible) \
             must certify Infeasible via surplus-slack recovery, got {:?}",
            r.status
        );
    }

    /// A genuinely-infeasible node LP whose Farkas ray touches **scaled** surplus
    /// slacks with coefficient `−0.5` (not just `±1`) — the perf regression the
    /// `±1`-only recovery caused (main #558 follow-up). Geometric-mean equilibration
    /// scales each `≥`-row slack by its row/col factor, so the surplus slacks appear
    /// with coefficients like `−0.5`; the `±1`-only recovery left those columns open,
    /// so `g₀` collapsed, the first-ray certification failed, and every such node LP
    /// paid the full `drive_out_basic_artificials` loop (~34 ms) before returning
    /// `Numerical` anyway — ~1500 wasted drive-outs made
    /// `test_gas_square_difference_tightening_strengthens_root_relaxation` ~20×
    /// slower (69 s vs 3.4 s single-threaded). The **general-coefficient** slack
    /// recovery (`s_j ≤ (b_i − min/max_x Σ_{k≠j} A_ik x_k)/a`) certifies on the first
    /// ray, so drive_out is never reached.
    ///
    /// Fixture: a captured node LP (`m=531, n=685`, mixed `−1` and `−0.5` scaled
    /// surplus slacks) from the gas-square relaxation; HiGHS reports it infeasible
    /// with `g₀ > 0`. FAILS pre-generalization (returns `Numerical` after a wasted
    /// drive-out); passes after (`Infeasible`, first ray).
    #[test]
    fn c39_scaled_surplus_slack_infeasible_certifies() {
        let json = include_str!("testdata/c39_scaled_surplus_slack_infeasible_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b) = parse_lp_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let r = solve_lp_cols(sp, m, n, &c, &l, &u, &b, &SimplexOptions::default());
        assert_eq!(
            r.status,
            LpStatus::Infeasible,
            "genuinely-infeasible node LP with scaled (−0.5) surplus slacks \
             (HiGHS-infeasible) must certify Infeasible via general-coefficient \
             slack recovery, got {:?}",
            r.status
        );
    }

    /// The captured McCormick node LP from `kall_circles_c8a` on which the in-house
    /// two-phase simplex used to return a **numerical false `Infeasible`** (discopt
    /// C-39): HiGHS solves the identical LP feasible, but phase-1's reduced-cost
    /// optimality test terminated with basic artificials at a positive value and no
    /// improving (strictly-negative-reduced-cost) column, so a feasible node was
    /// falsely fathomed (the C-38 false-optimal, the C-42 cut-inherit truncation).
    /// After the fix the cold solve must NOT return `Infeasible` — either it solves
    /// (Optimal) or, on this heavily-degenerate LP, returns the honest, non-fathoming
    /// `Numerical`; the one thing it may never do is emit a false `Infeasible` (which
    /// would require a verified Farkas ray this feasible LP cannot supply).
    ///
    /// FAILS on the pre-fix engine (returns `Infeasible`); passes after.
    #[test]
    fn c39_kall_circles_captured_lp_not_false_infeasible() {
        let json = include_str!("testdata/c39_kall_false_infeasible_lp.json");
        let (m, n, col_ptr, row_idx, vals, c, l, u, b) = parse_lp_fixture(json);
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let r = solve_lp_cols(sp, m, n, &c, &l, &u, &b, &SimplexOptions::default());
        assert_ne!(
            r.status,
            LpStatus::Infeasible,
            "captured feasible McCormick LP must never be reported Infeasible \
             (HiGHS solves it feasible); got {:?}",
            r.status
        );
    }

    /// Compensated (Neumaier) summation — the *exact* sum of the input floats for any
    /// data whose per-step compensation is itself representable, which the `#1017`
    /// fixture below is by construction. Used only as a test instrument, to state the
    /// ground truth the naive accumulation is being compared against.
    fn exact_sum(v: &[f64]) -> f64 {
        let mut s = 0.0f64;
        let mut c = 0.0f64;
        for &x in v {
            let t = s + x;
            c += if s.abs() >= x.abs() {
                (s - t) + x
            } else {
                (x - t) + s
            };
            s = t;
        }
        s + c
    }

    /// #1017: the Farkas margin must bound the rounding of the **accumulations** that
    /// produce `g₀`, not the magnitude of their results.
    ///
    /// The LP is a path incidence matrix (`A_j = e_j − e_{j+1}`) on `m = 11` rows with
    /// finite boxes, and `y = 1`. Every column sums to zero, so `Aᵀy = 0` **exactly**
    /// and `range(A) = {v : Σv_i = 0}`: the system `Ax = b` is feasible for real `x`
    /// (`x_j = Σ_{i≤j} b_i`, all inside the box) precisely because `bᵀy = Σb_i` is
    /// exactly zero. It is exactly zero — and yet the naive left-to-right sum the check
    /// performs returns `+4`, because `b = [1e16, 1.5×8, −1e16, −12]` accumulates `1.5`
    /// onto `1e16`, where the ulp is `2`, eight times: each add rounds up by `0.5`.
    ///
    /// Pre-#1017 the margin was `1e-9·(1 + |by| + Σ|boxmax|) = 5e-9`, scaled off the
    /// *result* `by = 4` and a `Σ|boxmax| = 0`; `4 > 5e-9` certified this feasible LP
    /// infeasible. The rigorous margin scales off `Σ|b_i·y_i| = 2e16`, giving
    /// `γ_12 · 2e16 ≈ 53 > 4` — the sum is entirely rounding, and is rejected.
    ///
    /// This is the mechanism reported on the `QPLIB_3814` relaxation LP (`by = 3e-8`
    /// out of `Σ|b_i·y_i| = 600`, i.e. 5e-11 relative), reduced to arithmetic that
    /// needs no external corpus. FAILS pre-fix (`certifies` returns `true`).
    #[test]
    fn c39_farkas_margin_rejects_a_cancellation_only_certificate_1017() {
        let m = 11usize;
        let n = 10usize;
        let mut b = vec![1e16];
        b.extend(std::iter::repeat_n(1.5, 8));
        b.push(-1e16);
        b.push(-12.0);
        assert_eq!(b.len(), m);

        // Ground truth: `bᵀy` is exactly zero (⇒ `b ∈ range(A)` ⇒ the LP is FEASIBLE),
        // while the naive accumulation the certificate performs reports `+4`.
        let y = vec![1.0f64; m];
        let terms: Vec<f64> = b.iter().zip(&y).map(|(bi, yi)| bi * yi).collect();
        assert_eq!(exact_sum(&terms), 0.0, "premise: the exact bᵀy is zero");
        let naive: f64 = terms.iter().copied().sum();
        assert!(
            naive > 1e-9 * (1.0 + naive.abs()),
            "premise: the naive bᵀy ({naive}) clears the pre-#1017 margin"
        );

        // `A_j = e_j − e_{j+1}` in CSC, boxes wide enough to hold `x_j = Σ_{i≤j} b_i`
        // (max |x| = 1e16 + 1.5) and finite, so nothing bails as structurally open.
        let mut col_ptr = vec![0usize];
        let mut row_idx = Vec::new();
        let mut vals = Vec::new();
        for j in 0..n {
            row_idx.push(j);
            vals.push(1.0);
            row_idx.push(j + 1);
            vals.push(-1.0);
            col_ptr.push(row_idx.len());
        }
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        let l = vec![-2e16; n];
        let u = vec![2e16; n];

        assert!(
            !farkas_ray_certifies_cols(None, &y, &sp, n, m, &b, &l, &u),
            "a bᵀy that is exactly zero in exact arithmetic must never certify \
             infeasibility, whatever the naive sum reports"
        );
        let neg: Vec<f64> = y.iter().map(|v| -v).collect();
        assert!(
            !farkas_ray_certifies_cols(None, &neg, &sp, n, m, &b, &l, &u),
            "neither sign of the ray may certify"
        );

        // End to end: the engine must not fathom this feasible LP.
        let c = vec![0.0; n];
        let r = solve_lp_cols(sp, m, n, &c, &l, &u, &b, &SimplexOptions::default());
        assert_ne!(
            r.status,
            LpStatus::Infeasible,
            "feasible cancellation LP must never be reported Infeasible, got {:?}",
            r.status
        );
    }

    /// #1355: a genuine Farkas ray carrying rounding noise (`1e-17`) on a row whose
    /// columns are all open-above (an OA epigraph `η` minus an unbounded auxiliary,
    /// so no slack bound is recoverable). The noise gives `η` an `aᵀy` interval
    /// strictly above zero, which selects `u = ∞` and rejects the ray as OPEN.
    /// That is how the OA masters in #1355 ended `Numerical` instead of fathomed.
    /// The cleaned ray must certify, and cleanup must never certify a feasible
    /// LP of the same shape. The raw assertion FAILS if the noise stops mattering
    /// (then the test no longer exercises the defect); the cleaned assertion FAILS
    /// pre-fix (no cleanup existed).
    #[test]
    fn farkas_ray_noise_cleanup_rescues_open_column_rejection_1355() {
        let (m, n) = (2usize, 3usize);
        // col0: row0 (+1), x0 ∈ [0,1];  col1 = η: row1 (+1), [0,∞);  col2: row1 (−1), [0,∞).
        let sp = SparseCols::from_csc(vec![0, 1, 2, 3], vec![0, 1, 1], vec![1.0, 1.0, -1.0]);
        let l = vec![0.0; n];
        let u = vec![1.0, INF, INF];
        let noisy = vec![1.0, 1e-17];
        let mut checks = 0usize;

        // Infeasible: x0 = 2 with x0 ≤ 1.
        let b = vec![2.0, 0.0];
        assert!(
            farkas_ray_certifies_raw(&[1.0, 0.0], &sp, n, m, &b, &l, &u),
            "premise: the exact ray certifies"
        );
        assert!(
            !farkas_ray_certifies_raw(&noisy, &sp, n, m, &b, &l, &u),
            "premise: 1e-17 of noise on the η row must defeat the raw verifier"
        );
        assert!(
            farkas_ray_certifies_cleaned(&noisy, &sp, n, m, &b, &l, &u, FARKAS_RAY_NOISE_REL),
            "the noise-cleaned ray must certify the infeasible LP"
        );
        checks += 3;

        // Feasible twins (x0 = b0 ∈ [0,1]): no candidate may certify, cleaned or not,
        // at any threshold — soundness rests on the re-verification alone.
        for b0 in [0.0, 0.5, 1.0] {
            let b = vec![b0, 0.0];
            for tau in [1e-12, 1e-6, 0.5, 1.0] {
                for sgn in [1.0, -1.0] {
                    let ray: Vec<f64> = noisy.iter().map(|v| sgn * v).collect();
                    assert!(
                        !farkas_ray_certifies_cleaned(&ray, &sp, n, m, &b, &l, &u, tau),
                        "false certificate on feasible LP b0={b0} tau={tau} sgn={sgn}"
                    );
                    checks += 1;
                }
            }
        }
        assert_eq!(checks, 27, "expected 27 executed checks");
    }

    /// #1017, the class rather than the instance: over a family of LPs that are
    /// **feasible by construction** — `A_j = e_j − e_{j+1}` (so `range(A) = {v : Σv = 0}`
    /// and `Aᵀ1 = 0`) with `b` built to sum to exactly zero out of terms spanning up to
    /// 16 orders of magnitude — the ray `y = 1` may never certify, whatever the naive
    /// accumulation of `bᵀy` happens to report. Sweeps the big-term magnitude (1e12 to
    /// 1e18, so the ulp at the accumulator runs from below to well above the small
    /// terms) and the count and size of the small terms.
    #[test]
    fn c39_farkas_never_certifies_a_feasible_cancellation_family_1017() {
        let mut cases = 0usize;
        let mut naive_nonzero = 0usize;
        for big_exp in [12, 14, 15, 16, 17, 18] {
            for k in [2usize, 3, 8, 17, 40] {
                for step in [0.5f64, 1.5, 2.5, 3.5] {
                    let big = 10f64.powi(big_exp);
                    // Small terms are multiples of 0.5 and few enough that their sum is
                    // exact, so `Σb_i` is exactly zero as a real number: the LP has a
                    // real solution and no `y` can certify it empty.
                    let smalls: Vec<f64> = (0..k).map(|t| step + 0.5 * (t % 7) as f64).collect();
                    let ssum: f64 = exact_sum(&smalls);
                    let mut b = vec![big];
                    b.extend_from_slice(&smalls);
                    b.push(-big);
                    b.push(-ssum);
                    let m = b.len();
                    let n = m - 1;
                    assert_eq!(exact_sum(&b), 0.0, "generator: b must sum to exactly 0");

                    let mut col_ptr = vec![0usize];
                    let mut row_idx = Vec::new();
                    let mut vals = Vec::new();
                    for j in 0..n {
                        row_idx.push(j);
                        vals.push(1.0);
                        row_idx.push(j + 1);
                        vals.push(-1.0);
                        col_ptr.push(row_idx.len());
                    }
                    let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
                    // Wide enough for `x_j = Σ_{i≤j} b_i` (max ≈ big + Σsmalls).
                    let w = 4.0 * (big + ssum.abs() + 1.0);
                    let l = vec![-w; n];
                    let u = vec![w; n];

                    let y = vec![1.0f64; m];
                    let naive: f64 = b.iter().sum();
                    if naive != 0.0 {
                        naive_nonzero += 1;
                    }
                    for ray in [y.clone(), y.iter().map(|v| -v).collect()] {
                        assert!(
                            !farkas_ray_certifies_cols(None, &ray, &sp, n, m, &b, &l, &u),
                            "false certificate on a feasible LP: big=1e{big_exp} k={k} \
                             step={step} naive bᵀy={naive} (exact 0)"
                        );
                        cases += 1;
                    }
                }
            }
        }
        // #6: prove the probe fired, and that the family actually exercises the
        // defect (a family whose naive sums were all exactly 0 would be vacuous).
        assert_eq!(cases, 240, "expected 240 (LP, sign) checks");
        assert!(
            naive_nonzero >= 40,
            "family is vacuous: only {naive_nonzero} of 120 LPs have a nonzero naive bᵀy"
        );
        println!(
            "checks executed: {cases}; LPs with a rounding-only nonzero bᵀy: \
             {naive_nonzero}/120 (57 measured; 114 of the 240 checks \
             false-certify on the pre-#1017 margin)"
        );
    }

    /// The cost side of #1017, measured rather than assumed: a margin that is too
    /// loose is a false fathom, but one that is too tight turns rigorous fathoming
    /// into `Numerical`. On the two captured *genuinely-infeasible* node LPs the
    /// certificate clears the rigorous margin by 3.2e9× and 5.0e11×, and the
    /// accumulation term is itself **below** the pre-#1017 heuristic floor
    /// (7.6e-14 vs 2.5e-9; 3.1e-10 vs 1.1e-7), i.e. the check on these LPs is
    /// unchanged. The new term only binds under a cancellation ratio
    /// `Σ|terms| / |result|` above ~1e4 — the reported LP's was 2e10.
    ///
    /// This test fails if a future margin change eats that headroom.
    #[test]
    fn c39_genuine_infeasibility_keeps_wide_margin_headroom_1017() {
        let mut checked = 0usize;
        for (name, json) in [
            (
                "c39_surplus_slack",
                include_str!("testdata/c39_surplus_slack_infeasible_lp.json"),
            ),
            (
                "c39_scaled_surplus_slack",
                include_str!("testdata/c39_scaled_surplus_slack_infeasible_lp.json"),
            ),
        ] {
            let (m, n, col_ptr, row_idx, vals, c, l, u, b) = parse_lp_fixture(json);
            let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
            let mut certifying = 0usize;
            let r = solve_lp_cols(sp.clone(), m, n, &c, &l, &u, &b, &SimplexOptions::default());
            assert_eq!(r.status, LpStatus::Infeasible, "{name}");
            let y = r.dual.clone();
            assert_eq!(y.len(), m, "{name}: no ray");
            let mut lb = l.clone();
            let mut ub = u.clone();
            lb.resize(n, 0.0);
            ub.resize(n, 0.0);
            for sgn in [1.0f64, -1.0] {
                let ys: Vec<f64> = y.iter().map(|v| sgn * v).collect();
                let (mut by, mut by_abs) = (0.0f64, 0.0f64);
                for (bi, yi) in b.iter().zip(&ys) {
                    by += bi * yi;
                    by_abs += (bi * yi).abs();
                }
                let sub = slack_upper_bounds(&sp, m, n, &b, &lb, &ub);
                let (mut contrib, mut abs_sum, mut open) = (0.0f64, 0.0f64, false);
                for j in 0..n {
                    let (aty, aty_abs, nnz) = sp.dot_with_magnitude(j, &ys);
                    let e = gamma(nnz + 2) * aty_abs;
                    let mut bm = f64::NEG_INFINITY;
                    for t in [aty - e, aty + e] {
                        let s = if t > 0.0 {
                            let uj = if ub[j] >= INF { sub[j] } else { ub[j] };
                            if uj >= INF {
                                f64::INFINITY
                            } else {
                                t * uj
                            }
                        } else if t < 0.0 {
                            if lb[j] <= -INF {
                                f64::INFINITY
                            } else {
                                t * lb[j]
                            }
                        } else {
                            0.0
                        };
                        if s > bm {
                            bm = s;
                        }
                    }
                    if !bm.is_finite() {
                        open = true;
                        break;
                    }
                    contrib += bm;
                    abs_sum += bm.abs();
                }
                if open {
                    println!("{name} sgn={sgn:+}: OPEN (bails)");
                    continue;
                }
                let ns = gamma(m + 1) * by_abs
                    + gamma(n + 1) * abs_sum
                    + f64::EPSILON * (by.abs() + contrib.abs());
                let legacy = 1e-9 * (1.0 + by.abs() + abs_sum);
                let g0 = by - contrib;
                println!(
                    "{name} sgn={sgn:+} m={m} n={n} g0={g0:.6e} by={by:.6e} \
                     by_abs={by_abs:.6e} abs_sum={abs_sum:.6e} ns={ns:.6e} \
                     legacy={legacy:.6e} headroom_ns={:.3e} headroom_legacy={:.3e}",
                    g0 / ns,
                    g0 / legacy
                );
                if g0 > 0.0 {
                    assert!(
                        g0 > 1e6 * ns,
                        "{name}: the certifying sign clears the rigorous margin by \
                         only {:.3e}× — the accumulation term is eating real \
                         fathoming headroom",
                        g0 / ns
                    );
                    certifying += 1;
                }
                checked += 1;
            }
            assert!(certifying > 0, "{name}: no sign certified");
        }
        // #6: the probe must prove it fired.
        assert_eq!(checked, 4, "expected 4 (fixture, sign) pairs measured");
    }

    /// Minimal JSON parser for the standard-form LP fixture (flat numeric arrays;
    /// no serde dependency). Fields: `m`, `n`, `col_ptr`, `row_idx`, `vals`, `c`,
    /// `l`, `u`, `b`.
    #[allow(clippy::type_complexity)]
    fn parse_lp_fixture(
        json: &str,
    ) -> (
        usize,
        usize,
        Vec<usize>,
        Vec<usize>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        fn scalar(json: &str, key: &str) -> f64 {
            let pat = format!("\"{key}\":");
            let start = json.find(&pat).unwrap() + pat.len();
            let rest = &json[start..];
            let end = rest.find([',', '}']).unwrap();
            rest[..end].trim().parse().unwrap()
        }
        fn arr_f64(json: &str, key: &str) -> Vec<f64> {
            let pat = format!("\"{key}\":");
            let at = json.find(&pat).unwrap() + pat.len();
            let rest = &json[at..];
            let lb = rest.find('[').unwrap() + 1;
            let rest = &rest[lb..];
            let end = rest.find(']').unwrap();
            rest[..end]
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse().unwrap())
                .collect()
        }
        fn arr_usize(json: &str, key: &str) -> Vec<usize> {
            arr_f64(json, key).into_iter().map(|v| v as usize).collect()
        }
        (
            scalar(json, "m") as usize,
            scalar(json, "n") as usize,
            arr_usize(json, "col_ptr"),
            arr_usize(json, "row_idx"),
            arr_f64(json, "vals"),
            arr_f64(json, "c"),
            arr_f64(json, "l"),
            arr_f64(json, "u"),
            arr_f64(json, "b"),
        )
    }

    #[test]
    fn unbounded_detected() {
        // min -x0 s.t. x0 - s = 0, x0∈[0,inf], s∈[0,inf]  → x0 can grow → unbounded.
        let a = [1.0, -1.0];
        let c = [-1.0, 0.0];
        let l = [0.0, 0.0];
        let u = [INF, INF];
        let r = solve(&a, 1, 2, &[0.0], &c, &l, &u);
        assert_eq!(r.status, LpStatus::Unbounded);
    }

    #[test]
    fn upper_bound_active() {
        // min -x0 s.t. x0 + s = 10, x0∈[0,3], s∈[0,inf]. Optimum x0=3, obj -3.
        let a = [1.0, 1.0];
        let c = [-1.0, 0.0];
        let l = [0.0, 0.0];
        let u = [3.0, INF];
        let r = solve(&a, 1, 2, &[10.0], &c, &l, &u);
        assert_eq!(r.status, LpStatus::Optimal);
        assert!((r.obj - (-3.0)).abs() < 1e-6, "obj {}", r.obj);
        assert!((r.x[0] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn feasibility_audit_accepts_and_rejects() {
        // Row: x0 + x1 = 4, with x0,x1 ∈ [0, 5]. (n real cols = 2)
        let a = [1.0, 1.0];
        let cols = SparseCols::from_dense(&a, 1, 2);
        let b = [4.0];
        let l = [0.0, 0.0];
        let u = [5.0, 5.0];
        // Exact feasible point passes.
        assert!(solution_within_tolerance(
            &cols,
            1,
            2,
            &b,
            &l,
            &u,
            &[1.0, 3.0]
        ));
        // Ax=b drift beyond tolerance is rejected (would be a false "Optimal").
        assert!(!solution_within_tolerance(
            &cols,
            1,
            2,
            &b,
            &l,
            &u,
            &[1.0, 3.1]
        ));
        // A bound excursion beyond tolerance is rejected.
        assert!(!solution_within_tolerance(
            &cols,
            1,
            2,
            &b,
            &l,
            &u,
            &[-1.0, 5.0]
        ));
        // Tiny within-tolerance noise still passes.
        assert!(solution_within_tolerance(
            &cols,
            1,
            2,
            &b,
            &l,
            &u,
            &[1.0, 3.0 + 1e-9]
        ));
    }

    // --- certificate vectors (issue #356) ------------------------------------

    const CERT_INF: f64 = 1e20;

    /// Safe lower bound `g(y) = bᵀy + Σ_k min_{z_k∈[l,u]} (c−Aᵀy)_k z_k` from
    /// free-sign multipliers `y`. `<= true optimum` for any `y` (weak duality).
    ///
    /// This is a thin adapter over the **production** evaluation
    /// ([`super::super::refine::ns_safe_bound`]), not a re-derivation of the formula.
    /// It used to be a private `#[cfg(test)]` copy in plain `f64`, which meant these
    /// certificate tests validated code the crate does not ship — a defect #1230
    /// called out and the #1230 margin bug demonstrated, since the copy had neither
    /// the double-double accumulation nor the margin. The only translation left is
    /// the return convention: the tests below read `−∞` where the production function
    /// abstains with `None`.
    #[allow(clippy::too_many_arguments)]
    fn safe_bound(
        y: &[f64],
        c: &[f64],
        a: &[f64],
        m: usize,
        n: usize,
        b: &[f64],
        l: &[f64],
        u: &[f64],
    ) -> f64 {
        debug_assert_eq!(CERT_INF, crate::lp::simplex::refine::REFINE_INF);
        crate::lp::simplex::refine::ns_safe_bound(y, c, a, m, n, b, l, u)
            .unwrap_or(f64::NEG_INFINITY)
    }

    #[test]
    fn optimal_duals_reproduce_objective_via_safe_bound() {
        // min -x0 - 2x1 s.t. x0+x1+s=4, x∈[0,5], s∈[0,inf]. Optimum -8.
        let a = [1.0, 1.0, 1.0];
        let c = [-1.0, -2.0, 0.0];
        let l = [0.0, 0.0, 0.0];
        let u = [5.0, 5.0, CERT_INF];
        let r = solve(&a, 1, 3, &[4.0], &c, &l, &u);
        assert_eq!(r.status, LpStatus::Optimal);
        assert_eq!(r.dual.len(), 1);
        let g = safe_bound(&r.dual, &c, &a, 1, 3, &[4.0], &l, &u);
        // Safe bound from the simplex's own duals reproduces the optimum and is
        // never above it (the soundness property the spatial-B&B relies on).
        assert!((g - r.obj).abs() < 1e-9, "safe bound {g} vs obj {}", r.obj);
        assert!(g <= r.obj + 1e-9);
    }

    #[test]
    fn infeasible_emits_a_verifiable_farkas_ray() {
        // x0 + s = 1, s∈[0,inf], x0∈[2,inf): x0≥2 but x0≤1 → infeasible.
        let a = [1.0, 1.0];
        let c = [1.0, 0.0];
        let l = [2.0, 0.0];
        let u = [CERT_INF, CERT_INF];
        let r = solve(&a, 1, 2, &[1.0], &c, &l, &u);
        assert_eq!(r.status, LpStatus::Infeasible);
        assert_eq!(r.dual.len(), 1);
        // Farkas: for some sign, the c=0 safe bound g0(±y) > 0 proves emptiness.
        let zeros = [0.0, 0.0];
        let pos = safe_bound(&r.dual, &zeros, &a, 1, 2, &[1.0], &l, &u);
        let neg_y: Vec<f64> = r.dual.iter().map(|v| -v).collect();
        let neg = safe_bound(&neg_y, &zeros, &a, 1, 2, &[1.0], &l, &u);
        assert!(
            pos > 0.0 || neg > 0.0,
            "neither sign certifies: +{pos} -{neg}"
        );
    }

    #[test]
    fn unbounded_emits_a_valid_primal_ray() {
        // min -x0 s.t. x0 - s = 0, x0,s∈[0,inf) → unbounded along x0=s growing.
        let a = [1.0, -1.0];
        let c = [-1.0, 0.0];
        let l = [0.0, 0.0];
        let u = [CERT_INF, CERT_INF];
        let r = solve(&a, 1, 2, &[0.0], &c, &l, &u);
        assert_eq!(r.status, LpStatus::Unbounded);
        assert_eq!(r.ray.len(), 2);
        // A d = 0 (stays on the constraint), and cᵀd < 0 (objective decreases).
        let ad: f64 = (0..2).map(|j| a[j] * r.ray[j]).sum();
        let cd: f64 = (0..2).map(|j| c[j] * r.ray[j]).sum();
        assert!(ad.abs() < 1e-9, "A·d = {ad} (should be 0)");
        assert!(cd < -1e-9, "c·d = {cd} (should be < 0)");
    }

    /// Run `ray_certifies_unbounded` on a hand-built direction `d` for the 1-row
    /// LP `a·z = 0` (basis slot 0 = column 0, a real column, so the artificial
    /// check is inert). Returns the verdict and the cleaned direction.
    fn certify_ray(a: &[f64], c: &[f64], l: &[f64], u: &[f64], d: &[f64]) -> (bool, Vec<f64>) {
        let n = a.len();
        let cols = SparseCols::from_dense(a, 1, n);
        let opts = SimplexOptions::default();
        let b = [0.0];
        let mut sx = Simplex::new_from_cols(cols, 1, n, c, l, u, &b, &opts);
        sx.basis = vec![0];
        let mut dd = d.to_vec();
        let ok = sx.ray_certifies_unbounded(&mut dd, c, &[0.0]);
        (ok, dd)
    }

    #[test]
    fn ray_with_load_bearing_subtol_entry_against_a_bound_is_refused() {
        // #1597 review: min -x0 s.t. x0 + 2e9·x1 = 0, x0 free, x1 ∈ [-1, 1]. The LP is
        // BOUNDED (x0 = -2e9·x1 ≥ -2e9). d = (1, -5e-10) closes the row exactly, but
        // only through x1 moving below its finite lower bound by a sub-`tol` amount.
        // The former check let |d1| <= tol through and certified "unbounded".
        let (ok, _) = certify_ray(
            &[1.0, 2e9],
            &[-1.0, 0.0],
            &[-CERT_INF, -1.0],
            &[CERT_INF, 1.0],
            &[1.0, -5e-10],
        );
        assert!(!ok, "a bounded LP was certified unbounded");
    }

    #[test]
    fn short_ray_with_large_relative_residual_is_refused() {
        // x0 - x1 = 0, both in [0, inf), min -x0. d = (1e-11, 0.5e-11) is NOT in the
        // null space (relative residual 1/3) but its absolute residual 5e-12 sat
        // under the former `1e-7·(1 + r_abs)` floor and passed.
        let (ok, _) = certify_ray(
            &[1.0, -1.0],
            &[-1.0, 0.0],
            &[0.0, 0.0],
            &[CERT_INF, CERT_INF],
            &[1e-11, 0.5e-11],
        );
        assert!(!ok, "a non-null-space direction was certified");
    }

    #[test]
    fn genuine_ray_is_still_certified_and_cleaned() {
        // x0 - x1 + x2 = 0, x0,x1 ∈ [0,inf), x2 ∈ [0,1], min -x0: unbounded along
        // (1, 1, 0). A sub-tol entry against x2's finite upper bound that the ray does
        // NOT need is zeroed and the ray still certifies; the exported ray is the
        // cleaned one (exact recession direction).
        let (ok, d) = certify_ray(
            &[1.0, -1.0, 1.0],
            &[-1.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[CERT_INF, CERT_INF, 1.0],
            &[1.0, 1.0, 1e-13],
        );
        assert!(ok, "a genuine recession ray was refused");
        assert_eq!(
            d[2], 0.0,
            "sub-tol entry against a finite bound must be zeroed"
        );
        // An entry against a finite bound ABOVE tol is refused outright.
        let (ok2, _) = certify_ray(
            &[1.0, -1.0, 1.0],
            &[-1.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[CERT_INF, CERT_INF, 1.0],
            &[1.0, 1.0 + 1e-3, 1e-3],
        );
        assert!(!ok2, "a direction leaving a finite box was certified");
    }

    /// #2747, the shape of `gas11`'s refused ray: an FTRAN roundoff entry on a free
    /// column that is the only term in its row. Two rows, `x0 - x1 = 0` and
    /// `0.25·x2 + x3 = 0`, all columns free, min -x0: unbounded along (1, 1, 0, 0).
    /// The direction carries d2 = -1.07e-14 against max|d| = 82.7 (roundoff floor
    /// `ε·82.7` = 1.8e-14), alone in row 1, a relative residual of 1. Before #2747 the
    /// certificate refused it and the LP ended `Numerical`; the entry is noise, so
    /// it is zeroed, the ray certifies, and the exported ray is the cleaned one.
    #[test]
    fn roundoff_entry_alone_in_its_row_does_not_refuse_a_ray() {
        let a = [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.25, 1.0];
        let c = [-1.0, 0.0, 0.0, 0.0];
        let l = [-CERT_INF; 4];
        let u = [CERT_INF; 4];
        let check = |d: &[f64]| {
            let cols = SparseCols::from_dense(&a, 2, 4);
            let opts = SimplexOptions::default();
            let b = [0.0, 0.0];
            let mut sx = Simplex::new_from_cols(cols, 2, 4, &c, &l, &u, &b, &opts);
            sx.basis = vec![1, 3];
            let mut dd = d.to_vec();
            let ok = sx.ray_certifies_unbounded(&mut dd, &c, &[0.0, 0.0]);
            (ok, dd)
        };
        let (ok, d) = check(&[82.7, 82.7, -1.0658141036401503e-14, 0.0]);
        assert!(ok, "a genuine ray was refused over a roundoff entry");
        assert_eq!(
            d[2], 0.0,
            "the roundoff entry must be zeroed in the exported ray"
        );
        assert_eq!(d[0], 82.7);
        // The floor scales with the ray: the same entry on a ray of length ~1 is 50x
        // above ε·max|d|, is kept, and is load-bearing in its row, so it is refused.
        let (ok, _) = check(&[1.0, 1.0, -1.0658141036401503e-14, 0.0]);
        assert!(
            !ok,
            "an entry above the roundoff floor was treated as noise"
        );
    }

    #[test]
    fn subtol_blocker_is_pivoted_on_not_refused() {
        // #1597, the shape of `cvxnonsep_psig40r`'s OA master: columns
        // (x0 free, x1 free, x2 ∈ [1e-9, inf)), rows x0 + x1 = 0 and
        // -1e9·x2 - x1 = -2, min -x1. Bounded: x1 = 2 - 1e9·x2 <= 1, optimum -1.
        // Entering x1 drives the basic x2 down at the sub-`tol` rate 1e-9, which
        // the Harris test skips. Main certified the resulting direction as an
        // unbounded ray; the strict certificate refuses it, and the exact ratio
        // test must then take x2 as the blocker so the LP is SOLVED, not left as
        // `Numerical`.
        let a = [1.0, 1.0, 0.0, 0.0, -1.0, -1e9];
        let c = [0.0, -1.0, 0.0];
        let l = [-CERT_INF, -CERT_INF, 1e-9];
        let u = [CERT_INF, CERT_INF, CERT_INF];
        let b = [0.0, -2.0];
        let opts = SimplexOptions::default();
        let mut checked = 0;
        for scaled in [false, true] {
            let cols = SparseCols::from_dense(&a, 2, 3);
            let sol = if scaled {
                solve_lp_cols_scaled(cols, 2, 3, &c, &l, &u, &b, &opts)
            } else {
                solve_lp_cols(cols, 2, 3, &c, &l, &u, &b, &opts)
            };
            assert_eq!(
                sol.status,
                LpStatus::Optimal,
                "scaled={scaled}: {:?}",
                sol.status
            );
            assert!(
                (sol.obj + 1.0).abs() <= 1e-7,
                "scaled={scaled}: obj {}",
                sol.obj
            );
            checked += 1;
        }
        assert_eq!(checked, 2);
    }

    #[test]
    fn ill_scaled_optimum_safe_bound_not_above_truth() {
        // Wide-coefficient LP (range 1e9 → equilibration fires). The duals are
        // unscaled, so the safe bound stays <= the true optimum.
        let a = [1e9, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let c = [-1.0, -1.0, 0.0, 0.0];
        let l = [0.0, 0.0, 0.0, 0.0];
        let u = [1.0, 10.0, CERT_INF, CERT_INF];
        let b = [1e9, 5.0];
        let r = solve(&a, 2, 4, &b, &c, &l, &u);
        assert_eq!(r.status, LpStatus::Optimal);
        assert_eq!(r.dual.len(), 2);
        let g = safe_bound(&r.dual, &c, &a, 2, 4, &b, &l, &u);
        assert!(g <= r.obj + 1e-6, "safe bound {g} above obj {}", r.obj);
        assert!(
            (g - r.obj).abs() < 1e-3,
            "safe bound {g} too loose vs {}",
            r.obj
        );
    }

    fn solve_with_p1_expel(
        a: &[f64],
        m: usize,
        n: usize,
        b: &[f64],
        c: &[f64],
        l: &[f64],
        u: &[f64],
        enabled: bool,
    ) -> LpSolve {
        P1_EXPEL_FORCED.with(|cell| cell.set(enabled));
        let r = solve(a, m, n, b, c, l, u);
        P1_EXPEL_FORCED.with(|cell| cell.set(false));
        r
    }

    /// Build a slackless equality LP that reproduces the P1.0 phase-1 stall:
    /// a `k×k` grid of "lift" columns whose row-couplings (`row_i: Σ_j x_ij = 1`
    /// and `col_j: Σ_i x_ij = 1`, a doubly-stochastic / assignment polytope with
    /// one redundant row DROPPED so the system is full rank `2k−1`) is padded
    /// with `extra` duplicate columns that price at reduced-cost ≈ 0 — the exact
    /// redundant-column structure of the lifted McCormick relaxations on which
    /// phase-1 parks a zero-valued basic artificial the strict reduced-cost rule
    /// never expels. Returns `(a_rowmajor, m, n, b, c, l, u)`.
    fn build_stall_lp(
        k: usize,
        extra: usize,
    ) -> (
        Vec<f64>,
        usize,
        usize,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        let nvar = k * k;
        // rows: k row-sums + (k-1) col-sums (drop the last col-sum → full rank).
        let m = k + (k - 1);
        let ncol = nvar + extra;
        let mut a = vec![0.0f64; m * ncol];
        for i in 0..k {
            for j in 0..k {
                a[i * ncol + (i * k + j)] = 1.0; // row i sum
            }
        }
        for j in 0..(k - 1) {
            for i in 0..k {
                a[(k + j) * ncol + (i * k + j)] = 1.0; // col j sum
            }
        }
        // duplicate columns (copies of existing lift columns) — the rc≈0 bait.
        for d in 0..extra {
            let src = d % nvar;
            for r in 0..m {
                a[r * ncol + nvar + d] = a[r * ncol + src];
            }
        }
        let b = vec![1.0; m];
        let c: Vec<f64> = (0..ncol).map(|j| ((j * 13 + 5) % 7) as f64 * 0.1).collect();
        let l = vec![0.0; ncol];
        let u = vec![1.0; ncol];
        (a, m, ncol, b, c, l, u)
    }

    /// `full_basis_on_slackless_equality_rows_p1_0` with a right side that is off by
    /// rounding errors, which the artificials that stay basic then hold.
    #[test]
    fn artificials_at_rounding_errors_leave_the_basis_2914() {
        let (a, m, n, mut b, c, l, u) = build_stall_lp(4, 0);
        for (i, v) in b.iter_mut().enumerate() {
            *v += 3.4e-9 * (i as f64 - 2.5);
        }
        SKIP_FIXED_FORCED.with(|cell| cell.set(Some(false)));
        let off = solve_with_p1_expel(&a, m, n, &b, &c, &l, &u, false);
        let on = solve_with_p1_expel(&a, m, n, &b, &c, &l, &u, true);
        SKIP_FIXED_FORCED.with(|cell| cell.set(None));
        assert_eq!(
            (off.status, on.status),
            (LpStatus::Optimal, LpStatus::Optimal)
        );
        assert!((off.obj - on.obj).abs() < 1e-7);
        assert!(off.basis.basic_vars.len() < m, "the case is not met");
        assert_eq!(on.basis.basic_vars.len(), m);
        assert!(on.basis.basic_vars.iter().all(|&j| j < n));
    }

    #[test]
    fn full_basis_on_slackless_equality_rows_p1_0() {
        // P1.0 regression: a FULL-RANK slackless equality system with the
        // redundant-column structure of the lifted convex relaxations. It made
        // solve_lp emit a deficient, mislabelled basis (rsyn0805m: 534/537
        // basics → warm-start cold-fell-back at 90/s instead of ~26k). Phase-1
        // parks zero-valued basic artificials the strict reduced-cost rule never
        // expels; the finalization pass must drive them out via degenerate
        // pivots so the emitted basis is full-rank in real columns and
        // warm-start acceptable. The `4×4` assignment polytope (last col-sum
        // dropped → rank 7 over 16 vars) reproduces it minimally: cold basis 5/7.
        //
        // Since primal pricing skips fixed columns (`DISCOPT_LP_PRIMAL_SKIP_FIXED`)
        // the deficiency no longer arises on this LP or any `build_stall_lp(k, e)`
        // for k in 3..9, e in 0..12 (scanned): phase 2 used to price the fixed
        // (0-width) artificials back into the basis. The pass is pinned under
        // legacy pricing, and the default is pinned to emit a full basis without it.
        let (a, m, n, b, c, l, u) = build_stall_lp(4, 0);

        SKIP_FIXED_FORCED.with(|cell| cell.set(Some(true)));
        let default_off = solve_with_p1_expel(&a, m, n, &b, &c, &l, &u, false);
        SKIP_FIXED_FORCED.with(|cell| cell.set(Some(false)));
        let off = solve_with_p1_expel(&a, m, n, &b, &c, &l, &u, false);
        let on = solve_with_p1_expel(&a, m, n, &b, &c, &l, &u, true);
        SKIP_FIXED_FORCED.with(|cell| cell.set(None));

        assert_eq!(default_off.status, LpStatus::Optimal);
        assert!((default_off.obj - off.obj).abs() < 1e-9);
        assert!(
            default_off.basis.basic_vars.len() == m
                && default_off.basis.basic_vars.iter().all(|&j| j < n),
            "skipping fixed columns emits a full real basis: {:?}",
            default_off.basis.basic_vars
        );

        // Both find the same (correct) optimum — the pass is bound-neutral.
        assert_eq!(on.status, LpStatus::Optimal);
        assert_eq!(off.status, LpStatus::Optimal);
        assert!((off.obj - on.obj).abs() < 1e-9, "pass changed the optimum");
        assert!(
            on.x.iter().zip(&off.x).all(|(a, b)| (a - b).abs() < 1e-9),
            "pass changed the solution point"
        );

        // Fails-before: WITHOUT the pass the basis is deficient (< m real cols).
        let off_full =
            off.basis.basic_vars.len() == m && off.basis.basic_vars.iter().all(|&j| j < n);
        assert!(
            !off_full,
            "test no longer reproduces the P1.0 deficiency (off basis full: {:?}) — re-point it",
            off.basis.basic_vars
        );

        // Passes-after: WITH the pass, a full real basis (warm-start-acceptable).
        assert_eq!(
            on.basis.basic_vars.len(),
            m,
            "basis still deficient: {:?}",
            on.basis.basic_vars
        );
        assert!(
            on.basis.basic_vars.iter().all(|&j| j < n),
            "basis holds a non-real (artificial) column: {:?}",
            on.basis.basic_vars
        );
        // Dual-consistent: the row duals reproduce the objective via the safe
        // bound (a mislabelled basis would not).
        assert!(!on.dual.is_empty());
        let g = safe_bound(&on.dual, &c, &a, m, n, &b, &l, &u);
        assert!(
            (g - on.obj).abs() < 1e-6,
            "safe bound {g} != obj {}",
            on.obj
        );
    }

    #[test]
    fn audit_downgrades_drifted_optimal_to_numerical() {
        // A clean solve still certifies Optimal (audit must not false-trip).
        let a = [1.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let c = [-1.0, -2.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [INF; 4];
        let r = solve(&a, 2, 4, &[4.0, 6.0], &c, &l, &u);
        assert_eq!(r.status, LpStatus::Optimal);
        // The returned optimum genuinely satisfies the audit predicate.
        let cols = SparseCols::from_dense(&a, 2, 4);
        assert!(solution_within_tolerance(
            &cols,
            2,
            4,
            &[4.0, 6.0],
            &l,
            &u,
            &r.x
        ));
    }

    /// #937: a huge-but-finite declared box must still certify. The LP
    /// `min −z₀ − z₁ s.t. z₀ + z₁ ≥ 1, 0 ≤ z ≤ u` has its optimum at the corner
    /// `z = (u, u)`, objective `−2u`, for every finite `u`; at the `1e20` sentinel
    /// the box is infinite and the answer is `Unbounded`. The engine used to break
    /// on the whole band in between — `[1e15, 1e20)` — via two independent audit
    /// defects, both scale-blindness in `audit_feasibility`:
    ///
    ///   * `[1e16, 1e19]` → `Rows`: the vertex needs `s = 2u − 1` in the standard
    ///     form's slack, which for `2u > 2⁵³` is not representable and rounds to
    ///     `2u`, leaving residual `1` — 5e-17 *relative* to the terms summed, but
    ///     ~5e5× over the `FEAS·(1 + |b|)` threshold, which sees only `|b| = 1`.
    ///   * `9.999e19` (the DEFAULT `Model.continuous` box) → `Bounds`: the slack's
    ///     optimal value `1.9998e20` sits past its declared `u = 1e20`, which the
    ///     rest of the engine reads as the ±INF sentinel — "no upper bound" — while
    ///     the audit compared against it as a literal number.
    ///
    /// The band is pinned end to end, not at a point, because the two defects claim
    /// different parts of it. FAILS pre-fix (`Numerical` from `1e16` up); passes
    /// after (`Optimal` at `−2u`, and `Unbounded` only at the sentinel).
    #[test]
    fn huge_finite_box_certifies_across_the_whole_band_937() {
        // Standard form: −z₀ − z₁ + s = −1 (i.e. z₀ + z₁ ≥ 1), s the ≤-slack.
        let a = [-1.0, -1.0, 1.0];
        let c = [-1.0, -1.0, 0.0];
        let l = [0.0; 3];
        let b = [-1.0];
        let mut checked = 0usize;
        for u in [1e3, 1e9, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 5e19, 9.999e19] {
            let ub = [u, u, INF];
            let r = solve(&a, 1, 3, &b, &c, &l, &ub);
            assert_eq!(
                r.status,
                LpStatus::Optimal,
                "u={u:e}: a finite box below the 1e20 sentinel must certify"
            );
            // Exact vertex objective −2u (relative, since −2u itself is only
            // representable to an ulp once u exceeds 2⁵²).
            assert!(
                (r.obj - (-2.0 * u)).abs() <= 1e-12 * (2.0 * u),
                "u={u:e}: obj {} != −2u",
                r.obj
            );
            checked += 1;
        }
        // At (and past) the sentinel the box really is infinite.
        let r = solve(&a, 1, 3, &b, &c, &l, &[INF, INF, INF]);
        assert_eq!(
            r.status,
            LpStatus::Unbounded,
            "the 1e20 sentinel is infinity: the LP is genuinely unbounded there"
        );
        checked += 1;
        assert_eq!(checked, 11, "band probe must have run every point");
    }

    /// #1335: an INFEASIBLE LP whose rows carry ~1e15 activity must never certify
    /// `Optimal`, and the point it returns must never violate its own row.
    ///
    /// `x − y ≤ 1` ∧ `x − y ≥ 10` over `x, y ∈ [1e15, 3e15]` is infeasible by
    /// inspection — no `x − y` is both — and the minimum total violation is 9,
    /// which is not a tolerance judgement at any scale. The engine returned
    /// `Optimal` with `x − y = 5.5`, i.e. a point violating BOTH rows by 4.5,
    /// carrying `gap_certified = true` all the way out to the user.
    ///
    /// The audit is the guard that exists for exactly this ("so incremental `x_B`
    /// drift cannot return a wrong optimum") and it passed the point, because the
    /// #937 floor `8·k·ε·Σ|A_ij x_j|` is `8·2·ε·2e15 ≈ 7.1` — larger than the real
    /// violation of 4.5. The floor was derived as a bound on the round-off of
    /// *summing* the row, with a magic `8·k` on top; at 1e15 activity that swamps a
    /// genuine contradiction. FAILS pre-fix (`Optimal`); passes after.
    #[test]
    fn infeasible_rows_at_1e15_activity_never_certify_optimal_1335() {
        // Standard form, m=2, n=4:  x − y + s₁ = 1 ;  x − y − s₂ = 10.
        #[rustfmt::skip]
        let a = [
            1.0, -1.0, 1.0,  0.0,
            1.0, -1.0, 0.0, -1.0,
        ];
        let b = [1.0, 10.0];
        let c = [1.0, 1.0, 0.0, 0.0];
        let mut checked = 0usize;
        for big in [1.0e14, 1.0e15, 1.0e16, 1.0e17] {
            let l = [big, big, 0.0, 0.0];
            let u = [3.0 * big, 3.0 * big, INF, INF];
            let r = solve(&a, 2, 4, &b, &c, &l, &u);
            assert_ne!(
                r.status,
                LpStatus::Optimal,
                "big={big:e}: an infeasible LP must never certify Optimal"
            );
            // Whatever it returns, a reported point may not violate its own rows.
            if r.status == LpStatus::Optimal {
                let d = r.x[0] - r.x[1];
                assert!(d <= 1.0 + 1e-6 && d >= 10.0 - 1e-6, "big={big:e}: x−y={d}");
            }
            checked += 1;
        }
        assert_eq!(checked, 4, "band probe must have run every point");
    }

    /// The companion direction for #1335, and the honest statement of what the
    /// tighter floor costs. Same rows made satisfiable (`x − y ≤ 10` ∧
    /// `x − y ≥ 1`), same boxes.
    ///
    /// The §1 line, at every magnitude: an `Optimal` point must satisfy its own
    /// rows. That is the property the old floor broke in BOTH directions — at 1e16
    /// it returned `Optimal` at `x = y`, i.e. `x − y = 0` against a row demanding
    /// `≥ 1`, and called it certified.
    ///
    /// The cost, pinned deliberately rather than left to drift: certification is
    /// unchanged through 1e15 and degrades to `Numerical` from 1e16 up. The reason
    /// is representability, not the floor — the optimal vertex is `x − y = 1`, and
    /// `ulp(1e16) = 2`, so for `x, y ≥ 1e16` no pair of `f64`s differs by 1 at all.
    /// A feasible representable point does exist two ulps away (`x − y = 2`, the
    /// objective 5e-17 relatively worse) and the engine does not find it: the
    /// simplex sets the basic `x = fl(y + 1)`, which rounds back to `y`. Recovering
    /// that point is a separate piece of work; returning `Numerical` in the
    /// meantime is sound, and strictly better than the certified-infeasible point
    /// it replaces.
    #[test]
    fn feasible_rows_at_1e15_activity_never_certify_a_violating_point_1335() {
        #[rustfmt::skip]
        let a = [
            1.0, -1.0, 1.0,  0.0,
            1.0, -1.0, 0.0, -1.0,
        ];
        let b = [10.0, 1.0];
        let c = [1.0, 1.0, 0.0, 0.0];
        let mut checked = 0usize;
        for big in [1.0e14, 1.0e15, 1.0e16, 1.0e17] {
            let l = [big, big, 0.0, 0.0];
            let u = [3.0 * big, 3.0 * big, INF, INF];
            let r = solve(&a, 2, 4, &b, &c, &l, &u);
            // §1 at every magnitude: certified means the point holds.
            if r.status == LpStatus::Optimal {
                let d = r.x[0] - r.x[1];
                assert!(
                    d >= 1.0 - 1e-6 && d <= 10.0 + 1e-6,
                    "big={big:e}: certified Optimal at a point violating its own row, x−y={d}"
                );
            }
            // Below the representability wall nothing changed: it still certifies.
            if big <= 1.0e15 {
                assert_eq!(
                    r.status,
                    LpStatus::Optimal,
                    "big={big:e}: this band certified before the #1335 floor and must still"
                );
            }
            // And a feasible LP is never called infeasible, at any magnitude.
            assert_ne!(
                r.status,
                LpStatus::Infeasible,
                "big={big:e}: this LP is feasible (x−y ∈ [1, 10])"
            );
            checked += 1;
        }
        assert_eq!(checked, 4, "band probe must have run every point");
    }

    /// The `Rows` audit floor is a *floor*, not a widening: it may never let a
    /// genuinely wrong point certify. A row whose activity is ordinary-scaled keeps
    /// its `1e-6` absolute threshold, and a residual well above round-off is still
    /// rejected at any scale.
    ///
    /// Carries #937's three properties verbatim, restated on the grain the floor now
    /// takes, plus the #1335 property that broke when the floor was a SUM over the
    /// row instead of the minimum over it.
    #[test]
    fn row_residual_floor_stays_below_real_drift_937_1335() {
        /// The grain of a column at `v`: `|A_ij| = 1`, so `ulp(v)`.
        fn grain(v: f64) -> f64 {
            2.0 * f64::EPSILON * v.abs()
        }
        let mut checked = 0usize;

        // (#937 i) Ordinary scale: the floor is far under the absolute FEAS term,
        // so the effective threshold is unchanged.
        assert!(row_residual_floor(grain(1.0e6)) < 1e-6);
        checked += 1;

        // (#937 ii) Even at the 1e16 activity of the #937 band, the floor is ~1e-16
        // relative: a residual that is 1e-6 RELATIVE to the row (1e10 absolute)
        // still fails.
        let scale = 4.0e16;
        assert!(row_residual_floor(grain(1.0e16)) < 1e-6 * scale);
        checked += 1;

        // (#937 iii) ...while still forgiving the exact-vertex ulp: `s = 2u − 1` is
        // not an f64 for `2u > 2⁵³`, leaving residual 1 that no `x` can improve.
        assert!(
            row_residual_floor(grain(1.0e16)) > 1.0,
            "must forgive the exact-vertex ulp"
        );
        checked += 1;

        // (#1335) A row holding a column at 0 can be nudged arbitrarily finely, so
        // it gets NO floor -- however large its other columns are. This is the case
        // the old `Σ_j|A_ij x_j|` floor got wrong: two columns at 1e15 bought it 7.1
        // of slack and a violation of 4.5 went unnoticed.
        assert_eq!(row_residual_floor(grain(0.0)), 0.0);
        checked += 1;
        assert!(
            row_residual_floor(grain(0.0)) < 4.5,
            "a 4.5 violation must never be forgiven as arithmetic"
        );
        checked += 1;

        // (#1335) And the floor tracks the MINIMUM column, not the row total: the
        // 1e15 columns do not raise it once a fine column is present.
        assert_eq!(
            row_residual_floor(grain(0.0).min(grain(1.0e15))),
            row_residual_floor(grain(0.0))
        );
        checked += 1;

        assert_eq!(checked, 6, "floor probe must have run every property");
    }

    /// #2125: a row slack basic at `~2u` absorbs the residual its own rounding
    /// leaves, even when the row also holds moderate columns.
    ///
    /// Row 0 `−2·x₀ + x₁ + s = 0.5` with `x₀ = u` (a structural at its huge bound),
    /// `x₁ = 0.3` (moderate, shared with row 1 `x₁ + t = 1`, so it may not move)
    /// and the slack `s = fl(2u + 0.2)`. The vertex is exact in the reals; in
    /// `f64` row 0's residual is `s`'s rounding, up to `ulp(2u)/2`, which exceeds
    /// `1e-6·1.5` from `u ≈ 1e11` on. The #1335 minimum grain is set by `x₁`
    /// (`~1e-16`), so pre-fix the audit returned `Rows` — `Numerical` on a sound
    /// optimum. Pinned across `[1e10, 1e19]`: the rounded vertex certifies, and the
    /// same point with `s` a thousand ulps off (drift, not representability) is
    /// still refused.
    #[test]
    fn slack_absorbs_its_own_rounding_on_a_mixed_row_2125() {
        // Columns: x0, x1, s, t. Rows: 0 = {x0:-2, x1:1, s:1}, 1 = {x1:1, t:1}.
        let cols = SparseCols::from_csc(
            vec![0, 1, 3, 4, 5],
            vec![0, 0, 1, 0, 1],
            vec![-2.0, 1.0, 1.0, 1.0, 1.0],
        );
        let b = [0.5, 1.0];
        let l = [-5.0, -5.0, 0.0, 0.0];
        let mut unforgiven_pre_fix = 0usize;
        let mut checked = 0usize;
        for u in [1e10, 1e11, 1e13, 1e15, 1e16, 1e17, 1e19] {
            let s = 2.0 * u + 0.2; // rounded to the nearest f64
            let x = [u, 0.3, s, 0.7];
            let ub = [u, 5.0, INF, INF];
            // Exact (Sterbenz): the residual the fixture really leaves. Count the
            // magnitudes where it beats both the absolute term and the row's
            // minimum-grain floor, i.e. where the pre-fix audit refused the vertex.
            let resid = (s - 2.0 * u) - 0.2;
            if resid.abs() > 1e-6 * 1.5 + row_residual_floor(2.0 * f64::EPSILON * 0.3) {
                unforgiven_pre_fix += 1;
            }
            assert_eq!(
                audit_feasibility(&cols, 2, 4, &b, &l, &ub, &x),
                Feasibility::Ok,
                "u={u:e}: the rounded vertex must certify (residual {resid:e})"
            );
            checked += 1;
            let drifted = [u, 0.3, s + 1000.0 * 2.0 * f64::EPSILON * s, 0.7];
            assert_eq!(
                audit_feasibility(&cols, 2, 4, &b, &l, &ub, &drifted),
                Feasibility::Rows,
                "u={u:e}: a thousand ulps of drift must still be refused"
            );
            checked += 1;
        }
        assert_eq!(checked, 14, "probe must have run every point");
        // The fixture exercises the defect, not just the happy path.
        assert!(
            unforgiven_pre_fix >= 5,
            "only {unforgiven_pre_fix} points needed the fix"
        );
    }

    /// #1953: an exact sub-noise reduced cost on a wide box is a real descent.
    ///
    /// `min -x + (1 - 2^-32) y`, `x - y = 0`, `x, y in [2^30, 2^31]`: the optimum is
    /// `x = y = 2^31`, objective `-0.5`. At the start vertex `d = -2^-32` exactly,
    /// below `SUBTOL_NOISE_REL * (|c| + |A^T y|)`, and the column was dropped as
    /// rounding: both entry points certified `Optimal` at `-0.25`. The refined
    /// duals measure no error in `y`, so the suspect is confirmed and pivoted on.
    #[test]
    fn subtol_unit_wide_box() {
        let eps = 2f64.powi(-32);
        let lo = 2f64.powi(30);
        let c = [-1.0, 1.0 - eps];
        let (l, u, b) = ([lo, lo], [2.0 * lo, 2.0 * lo], [0.0]);
        let sp = SparseCols::from_csc(vec![0, 1, 2], vec![0, 0], vec![1.0, -1.0]);
        let opts = SimplexOptions::default();
        let raw = solve_lp_cols(sp.clone(), 1, 2, &c, &l, &u, &b, &opts);
        let scl = solve_lp_cols_scaled(sp, 1, 2, &c, &l, &u, &b, &opts);
        for r in [&raw, &scl] {
            assert!(
                r.status != LpStatus::Optimal || r.obj <= -0.5 + 1e-9,
                "{:?} {}",
                r.status,
                r.obj
            );
        }
        assert_eq!(raw.status, LpStatus::Optimal);
        assert!(raw.obj <= -0.5 + 1e-9);
    }

    /// `DISCOPT_LP_SUBTOL_LADDER`: `min -x` s.t. `x + s1 = 1`, `x + s2 = 1`, `x` in
    /// `[0, 2]`, slacks in `[0, inf)` -- optimum `-1` at a degenerate vertex. Duals
    /// `y = (-1, 1e-15)` are optimal up to noise, but `s2`'s reduced cost `-1e-15`
    /// times its infinite room makes the plain NS bound `-inf`, so the vertex reads
    /// "uncertified" and would be sent to a primal repair. The ladder closes `s2` at
    /// the `1` its row implies and certifies `-1`; it still refuses a vertex that is
    /// not optimal (`obj = -0.5`).
    #[test]
    fn subtol_ladder_certifies_noise_on_open_slacks_and_nothing_more() {
        // Columns: x, s1, s2.
        let cols = SparseCols::from_dense(&[1.0, 1.0, 0.0, 1.0, 0.0, 1.0], 2, 3);
        let cost = [-1.0, 0.0, 0.0];
        let lb = [0.0, 0.0, 0.0];
        let ub = [2.0, INF, INF];
        let b = [1.0, 1.0];
        let y = [-1.0, 1e-15];
        let obj = -1.0;
        let floor = subtol_impact_floor(obj);
        assert!(
            subtol_suspects_matter(&cols, 2, 3, &cost, &lb, &ub, &b, &y, obj, floor, false),
            "the plain bound must fail to certify (the fixture's premise)"
        );
        assert!(
            !subtol_suspects_matter(&cols, 2, 3, &cost, &lb, &ub, &b, &y, obj, floor, true),
            "the ladder certifies the optimal vertex"
        );
        let worse = -0.5;
        assert!(
            subtol_suspects_matter(
                &cols,
                2,
                3,
                &cost,
                &lb,
                &ub,
                &b,
                &y,
                worse,
                subtol_impact_floor(worse),
                true
            ),
            "the ladder must not certify a non-optimal vertex"
        );
    }
}
