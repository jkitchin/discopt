//! Warm-started revised simplex LP solver for the MILP branch-and-bound.
//!
//! This is the per-node LP engine for **pure MILP**: a bounded-variable revised
//! simplex whose basis factorization is provided by the [`feral`] crate's
//! unsymmetric LU engine (`ftran`/`btran` + product-form column updates). After
//! a B&B branch changes one variable bound, the child re-optimizes from its
//! parent's optimal basis with a few **dual-simplex** pivots — the warm start
//! that makes node throughput competitive, in contrast to the cold
//! interior-point solve POUNCE does per node.
//!
//! POUNCE/IPM remains the engine for MINLP/MIQP/NLP (nonlinear relaxations,
//! differentiability); this module is only reached for linear MILP nodes.
//!
//! Scaffolding (this commit / roadmap P0): the [`linsolve`] abstraction — a
//! [`LinearSolver`] trait with the production [`linsolve::FeralLU`] backend and
//! a dense oracle [`linsolve::DenseLU`]. The primal/dual simplex drivers build
//! on this in subsequent increments.

/// How often (in pivots) the primal and dual loops read the wall clock against
/// `SimplexOptions::deadline`. A power of two (the loops mask with it). At 256, a
/// node LP whose pivots cost milliseconds (a 125k-column MILP) could run that many
/// past its deadline; 16 bounds the lag to 16 pivots for one clock read per 16.
/// The deterministic work budget keeps its own 256 cadence.
pub(crate) const DEADLINE_POLL_PIVOTS: usize = 16;
const _: () = assert!(DEADLINE_POLL_PIVOTS.is_power_of_two());

pub mod batch;
pub(crate) mod dse_switch;
pub mod dual;
pub(crate) mod exact_ff;
pub(crate) mod farkas_exact;
pub(crate) mod hfactor_lu;
pub mod linsolve;
pub mod lp_presolve;
pub mod one_lp;
pub mod persistent;
pub mod presolve;
pub mod primal;
pub mod project;
pub mod recession;
pub mod refine;
pub mod regularized_lu;
pub mod scaled_problem;
pub mod scaling;
pub mod sparse;

pub use batch::{solve_lp_batch, solve_lp_multi_rhs, LpInstance};
pub use dual::{
    solve_lp_warm, solve_lp_warm_csc, solve_lp_warm_scaled, solve_lp_warm_scaled_csc, PreparedDual,
};
pub use farkas_exact::ExactFarkasNotNeeded;
pub use persistent::{start_from_statuses, AddColsError, PersistentLp};
pub use presolve::{
    tighten_bounds, tighten_bounds_csc, tighten_bounds_csc_relaxed, tighten_bounds_csc_with_row,
};
pub use primal::{solve_lp, solve_lp_cols, solve_lp_cols_scaled, solve_lp_scaled};
pub use scaled_problem::ScaledProblem;
pub use scaling::Scaling;
pub use sparse::SparseCols;

use crate::lp::basis::Basis;

/// Outcome of an LP solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpStatus {
    /// Optimal basis found.
    Optimal,
    /// Primal infeasible (certified by phase-1 / dual unboundedness).
    Infeasible,
    /// Primal unbounded.
    Unbounded,
    /// Hit the iteration limit without converging.
    IterLimit,
    /// Numerical breakdown (singular basis, stall) — caller should fall back.
    Numerical,
}

/// Tunable simplex parameters.
#[derive(Debug, Clone)]
pub struct SimplexOptions {
    /// Feasibility/optimality tolerance.
    pub tol: f64,
    /// Maximum pivots before declaring [`LpStatus::IterLimit`].
    pub max_iter: usize,
    /// Optional absolute wall-clock deadline. When set, the primal and dual
    /// iteration loops poll it every few hundred pivots and bail out with
    /// [`LpStatus::IterLimit`] once it passes. This bounds the cost of a *single*
    /// pathological LP solve — e.g. a dense, degenerate lifted-McCormick
    /// relaxation that would otherwise grind all the way to `max_iter` and blow
    /// past the enclosing MILP/B&B time budget. The bail is reported exactly like
    /// the iteration cap, which every caller already treats soundly: the node
    /// gets a non-pruning bound and the gap is left uncertified, so optimality is
    /// never falsely claimed. `None` (the default) disables the check, leaving
    /// short LP solves bit-identical to before.
    pub deadline: Option<crate::clock::Instant>,
    /// Warm dual-simplex **stall guard** (discopt F2). When `true` (the default),
    /// a warm dual re-optimization that fails to converge within a *size-derived*
    /// pivot budget — [`warm_stall_cap`](Self::warm_stall_cap) `= K·(m+n)+C`,
    /// clamped to `max_iter` — abandons the warm basis and cold-solves the same LP
    /// (the existing numerical-breakdown fallback), returning the identical
    /// optimum via a different path. This bounds the *tail*: a warm re-solve after
    /// a row-append can enter a floating-point degenerate stall near the
    /// feasibility tolerance and grind all the way to `max_iter` (100 000 pivots,
    /// ~8.7 s on a 118×143 LP for nvs01) when a cold solve of the same LP costs
    /// ~5 ms. Healthy warm solves finish in a handful of pivots (≤25 on the
    /// profiled class), orders of magnitude below the cap, so the guard is inert
    /// on them and the result is bit-identical. Bound-neutral: the cold fallback
    /// is the same trusted path a numerical breakdown already takes, so it returns
    /// the same LP optimum/vertex — only *who* computes it changes on a stall.
    /// Set `false` to restore the pure-`max_iter` legacy bound (e.g. the bare
    /// pure-LP binding, or to exercise the raw loop in a test).
    pub warm_stall_guard: bool,
    /// Explicit override for the warm-dual stall cap, in pivots. `None` (the
    /// default) uses the size-derived `K·(m+n)+C`; `Some(k)` forces exactly `k`
    /// (still clamped to `max_iter`). Only honored when `warm_stall_guard` is set.
    /// Exists so a test can drive a deterministic, small cap without depending on
    /// LP size; production always leaves it `None`.
    pub warm_stall_cap_override: Option<usize>,
    /// #2894: `Some(k)` lets a spatial-kernel node LP that the dual routes left undecided
    /// spend at most `k` times their LU work in the fallback (the cold primal among it)
    /// before it ends `IterLimit`. `None` (the default) is no limit. Set by the tree below
    /// the root, where an undecided node keeps its parent's bound; read only by the
    /// kernel's `solve_node_lp`.
    pub node_fallback_factor: Option<u64>,
    /// Expel **zero-valued basic artificials** from the final (phase-2 optimal)
    /// basis so the emitted basis is full-rank in real columns whenever the
    /// constraint rows are — the precondition every warm-start entry point
    /// (`solve_lp_warm`, `PreparedDual::prepare`) requires (P1.0,
    /// `docs/dev/scip-parity-kernel-plan.md`). On the slackless equality rows of
    /// the convex big-M relaxations, phase-1 parks a degenerate (value-0) basic
    /// artificial the strict reduced-cost rule never expels; the legacy emission
    /// finds no zero-valued singleton slack to substitute (equality rows have
    /// none) and emits a SHORT, mislabelled basis, so warm-start silently
    /// cold-falls-back (measured: rsyn0805m 90/s vs the ~1 400/s kernel rate the
    /// full basis unlocks). When `true`, a finalization pass drives them out via
    /// `t = 0` degenerate pivots (x/obj/duals invariant on the vertex).
    ///
    /// Default `false`. This is **bound-changing on the default path**, not
    /// neutral: it also fills rows an inequality LP left short (a nonzero slack →
    /// no zero-valued singleton), so warm-start engages where it previously
    /// cold-fell-back, changing the *sequence* of node solves within a time
    /// budget (node_count drifts on ~7/66 vendored instances — all sound: each
    /// node's LP optimum is bit-identical, only the degenerate dual vector, hence
    /// the safe bound value, may differ, always ≤ the true optimum). So it ships
    /// OFF and is opted into only by the branch-and-cut kernel path (which needs
    /// warm-start to succeed), pending the CLAUDE.md §5 graduation panel.
    pub expel_zero_artificials: bool,
    /// Run the #1595 sub-tolerance repair after a warm dual `Optimal` (default `true`).
    /// Gap plan P3 turns it off only for the MILP root cut loop's re-solves, whose LP
    /// value is never a bound (the root node is re-solved in the tree with it on) and
    /// whose point only feeds separation; there the repair ran up to ~11k primal pivots
    /// and failed, ending the loop (`docs/dev/highs-parity-d2-gap-plan.md` §12.11).
    pub subtol_repair: bool,
    /// Bank the warm dual loop's progress when [`deadline`](Self::deadline) cuts
    /// it short (#928). When `true`, a deadline exit from the dual pivot loop
    /// returns [`LpStatus::IterLimit`] carrying the current (dual-feasible)
    /// basis's row-dual candidate `y = B⁻ᵀc_B` — whose Neumaier–Shcherbina
    /// evaluation is the monotone best-so-far dual objective — instead of falling
    /// back to a cold primal whose spent budget yields a near-useless initial
    /// basis dual. It also enables handing the last exact-refresh duals to the
    /// cold fallback when the loop breaks down and the fallback is then itself
    /// cut — a recovery that exists only to keep that anytime floor alive.
    ///
    /// Default `false`: the MILP B&B driver also sets `deadline` on the default
    /// route, and this changes the pivot path (same audited optimum, possibly a
    /// different degenerate vertex), which is *bound-changing* under the §5
    /// regime. Only the pure-LP warm binding (`solve_lp_warm_csc_py`) sets it,
    /// and only when its caller passed a `time_limit` — i.e. exactly the
    /// `DISCOPT_LP_WARM_DEADLINE` path whose graduation panel judges it.
    pub bank_deadline_duals: bool,
    /// On a near-zero (unstable) dual pivot, refactorize + exact-recompute in
    /// place and re-select instead of abandoning the warm loop for the cold
    /// primal (#1008 R1).
    ///
    /// This used to be gated on [`bank_deadline_duals`](Self::bank_deadline_duals),
    /// which `lp_bindings` sets to `deadline.is_some()`. Nothing about the
    /// recovery is deadline-related: a tiny pivot is usually Forrest–Tomlin
    /// update drift, and refactorize + exact recompute is the loop's soundness
    /// anchor already. The coupling meant a caller who passed no `time_limit`
    /// silently got the cold hand-off on the same LP and the same starting basis.
    /// Measured on QPLIB_2170's root relaxation (`DISCOPT_PROFILE=1`, counters
    /// `DualUnstablePivotRecoveries` / `DualUnstablePivotBails`): at
    /// `time_limit=40` the recovery fires once and the LP solves to `optimal 0`
    /// (HiGHS agrees, 81 pivots); at `time_limit=None` the bail fires once and
    /// the caller gets nothing. One pivot, and the difference is whether a
    /// deadline was supplied.
    ///
    /// Default `false`; the deadline path (`solve_lp_std` with a `time_limit`)
    /// turns it on. Re-selecting after a refactorize can land on a different
    /// degenerate vertex, so extending it to deadline-free callers is
    /// bound-changing under §5. Its opt-in, `DISCOPT_LP_UNSTABLE_PIVOT_RECOVERY`,
    /// was **retired** by #2211 on its own panel (performance-plan §18e: 82 LPs,
    /// cert-clean, 0 bounds recovered, retention 72/82 in both arms). Tests and
    /// callers still set the field directly.
    pub recover_unstable_pivot: bool,
    /// Do not solve an LP again under the other LU policies when its phase 1 completed
    /// with a positive residual whose ray does not certify (#2720).
    ///
    /// Those re-solves (`dense_retry`, `engine_retry` in `primal.rs`) are for numerical
    /// breakdowns. Here nothing broke: the factorization reached a phase-1 optimum and it
    /// is the *certificate* that failed, so one uncertifiable LP cost up to four cold
    /// solves. Measured on a MIPcc27 `sumineqArity4houseP016` IIS probe: 1,508 such LPs,
    /// 5,989 refused cold solves, 17 of the 4,505 re-solves decided anything. The status
    /// stays `Numerical` either way (no fathom, no bound).
    ///
    /// Default `false`; the MILP engine turns it on (`dual::milp_lp_members`,
    /// `DISCOPT_LP_SKIP_UNCERTIFIED_RETRY=0` opts out). It is **not** for the spatial
    /// trees, which cannot branch an undecided LP away as cheaply: with it on their node
    /// LPs, `tspn12` lost the three solves per run the other engine decides and its 20 s
    /// bound fell from 229-230 to 221-224 (3 of 3 interleaved pairs).
    pub skip_uncertified_retry: bool,
    /// Sparse-in/sparse-out basis solves in the dual pivot loop (pivot row,
    /// entering column, bound-flip correction), with the Devex and `x_B` updates
    /// over the solves' support. Default from `DISCOPT_LP_DUAL_SPARSE_SOLVES`
    /// (on unless `=0`); see `dual::sparse_solves_enabled` for the measurement.
    pub dual_sparse_solves: bool,
    /// Clean up a cost-perturbed dual optimum with a warm primal phase 2 before the
    /// dual route (`DISCOPT_LP_PERTURB_PRIMAL_CLEANUP`, default ON, `=0` opts out; see
    /// `dual::perturb_primal_cleanup_enabled` for why).
    pub perturb_primal_cleanup: bool,
    /// Dual steepest-edge pricing in the dual loop when the start basis gives exact
    /// weights for free (`DISCOPT_LP_DUAL_DSE`, default `choose`; see `dual::run_dual`).
    pub dual_dse: bool,
    /// With `dual_dse`, switch to Devex for the rest of the solve when DSE stops paying
    /// for itself, as HiGHS's default `choose` strategy (`DISCOPT_LP_DUAL_DSE=choose`;
    /// see `dse_switch.rs`).
    pub dual_dse_devex_switch: bool,
    /// With `dual_dse`, a start that is not all-logical gets exact DSE weights (one
    /// BTRAN per row) unless it is near optimal, as HiGHS (`DISCOPT_LP_DUAL_DSE_EXACT_START`).
    pub dual_dse_exact_start: bool,
    /// With `dual_dse_exact_start`, reuse the final DSE weights of an earlier solve whose
    /// basis matrix is identical to this start's instead of recomputing them
    /// (`DISCOPT_LP_DUAL_DSE_CARRY`; see `dual::DseCarry`).
    pub dual_dse_carry: bool,
    /// Carry the factorization (with its product-form updates) an optimal solve ended
    /// on, on its returned basis, and reuse it when a start's basis matrix is exactly
    /// that one instead of factorizing (HiGHS keeps its factor across bound changes).
    /// Off here; the MILP search sets it (`DISCOPT_HIGHS_LP_LU_CARRY`, default ON there).
    pub dual_lu_carry: bool,
    /// Recompute `x_B` and the reduced costs exactly only at refactorizations (and the
    /// loop's other exact anchors), as HiGHS does at `reinvert`, instead of also every
    /// 32 pivots (`DISCOPT_LP_DUAL_REFRESH_AT_REFACTOR`, default ON; see
    /// `dual::dual_refresh_at_refactor`).
    pub dual_refresh_at_refactor: bool,
    /// Consecutive degenerate dual pivots after which a **stalled** warm re-solve
    /// is abandoned for the cold solve; `0` disables the bail (#1013).
    ///
    /// A degenerate dual pivot raises no dual objective, so a long run of them is
    /// a run with no progress — and the two escapes that were supposed to catch
    /// that cannot: Bland's rule engages at `2·(n+1)` consecutive degenerate
    /// pivots (tens of thousands on a lifted relaxation — measured
    /// `DualBlandActivations` = 0 on all 100 LPs of the in-repo relaxation panel)
    /// and the F2 stall guard only trips at the size-derived pivot cap
    /// (`DualStallTrips` = 0 on all 100, including cells that are 98% degenerate).
    ///
    /// The action on trip is the one every other difficulty in the dual loop
    /// already takes — return to the caller's cold two-phase primal, which
    /// self-verifies its own verdict.
    ///
    /// That was originally documented as "cannot make a solve wrong, only slower
    /// or faster". **That is withdrawn (#1008).** It assumes the cold solve
    /// finishes, which the #1013 panel's three bailing cells all happened to do.
    /// On an LP where it does not, the bail trades a certified optimum for no
    /// bound — and on the captured QPLIB_2170 relaxation the cold path does not
    /// merely refuse, it returns `Unbounded` against a true optimum of 0. The flag
    /// is therefore **default-OFF**; `DISCOPT_LP_DUAL_STALL_BAIL=1` opts in. See
    /// `dual::STALL_PATIENCE` for how the patience was derived and
    /// `dual_stall_bail_can_cost_a_bound_when_the_cold_solve_fails` for the case.
    pub dual_stall_patience: usize,
    /// Relative size of the **cost perturbation** applied to a warm dual start;
    /// `0.0` disables it (#1013).
    ///
    /// The stall this addresses is *dual* degeneracy: the per-pivot trace of the
    /// worst panel cell shows the chosen pivot magnitude at a median of exactly
    /// 1.0 and a primal step that is never zero, while `d_q ≈ 0` — a sparse
    /// objective on a lifted relaxation ties the reduced costs at zero, so the
    /// ratio test takes a zero-length *dual* step however it breaks the tie. That
    /// is why both tie-break arms (a dual Harris pass scoped to the stall, and
    /// Bland at a reachable threshold) were falsified: neither has anything to
    /// discriminate. Perturbing the costs removes the ties themselves, which is
    /// the classical remedy (Koberstein 2005; Huangfu & Hall 2015).
    ///
    /// Only **nonbasic** costs move, each in the sign that preserves the start's
    /// dual feasibility (`AT_LOWER` up, `AT_UPPER` down), so `y = B⁻ᵀc_B` and the
    /// basic reduced costs are untouched and the start stays dual feasible by
    /// construction. Nonbasic *free* columns are skipped — they must price to
    /// exactly zero, and perturbing one makes the start dual infeasible outright.
    ///
    /// The answer the caller receives is always computed on the **true** costs:
    /// the perturbed solve only supplies a starting basis, from which a clean-up
    /// re-solve on the unperturbed `c` produces the returned point, objective,
    /// basis and duals. Anything other than an `Optimal` clean-up is discarded and
    /// the ordinary unperturbed path runs, so the perturbation can change how many
    /// pivots a solve takes but never what it certifies.
    ///
    /// **Default-ON** (1e-5), graduated on the CLAUDE.md §5 panel:
    /// 100 in-repo relaxation LPs x 3 reps, arms interleaved — 0 status
    /// regressions, max relative objective drift 4.9e-11, no objective in the
    /// unsound direction, 77/100 cells bit-identical, total pivots 62 098 →
    /// 35 542 (−42.8 %) and total wall 85.16 s → 70.32 s (0.826x); plus two
    /// tree-level differential panels (16 MINLPLib instances with recorded
    /// optima, bit-identical objective/bound/node count; 9 QPLIB instances, no
    /// unsound bound and no status or certification regression). On the captured
    /// `QPLIB_2170` relaxation the pivot count falls ~25x and its spread over the
    /// refactorization cadence collapses from 6 075 pivots to 416.
    ///
    /// `DISCOPT_LP_DUAL_COST_PERTURB=0` opts out and restores the previous path
    /// exactly; a float sets a specific size.
    pub dual_cost_perturb: f64,
    /// Tolerate a leaving row whose violation is at most `1e-7` (HiGHS's primal
    /// feasibility tolerance) when the dual ratio test is empty and its Farkas ray
    /// does not certify, instead of sending the LP cold. Default from
    /// `DISCOPT_LP_DUAL_NOISE_ROWS` (OFF).
    pub dual_noise_rows: bool,
    /// Apply the #1013 cost perturbation from the first pivot of every warm dual
    /// solve, as HiGHS does, instead of after a degenerate run of `PERTURB_ARM_RUN`
    /// pivots. Default from `DISCOPT_LP_DUAL_PERTURB_FIRST` (OFF).
    pub dual_perturb_first: bool,
    /// Let the #1953 sub-tolerance check certify a vertex through the cheap rigorous
    /// rungs of the node-bound ladder (implied slack bounds, open-column dual
    /// repair) before handing it to a primal repair. Default from
    /// `DISCOPT_LP_SUBTOL_LADDER` (OFF).
    pub subtol_ladder: bool,
    /// Start a COLD spatial-kernel node LP from the sign-matched dual-feasible
    /// slack basis instead of the cold two-phase primal.
    ///
    /// The kernel's node LP (`bnb::spatial_kernel::solve_spatial_node`) has always
    /// gone straight to `solve_lp_cols_scaled`, i.e. the cold PRIMAL loop — the
    /// one whose own comment reads "a dense, degenerate lifted-McCormick LP can
    /// otherwise grind toward `max_iter` and run uninterruptibly for minutes". It
    /// does exactly that on relaxations rich in linear *equalities*: an equality
    /// reaches the LP layer as two opposing `<=` rows, both tight at every
    /// feasible point, so the LP is massively primal-degenerate. Measured on the
    /// constraint-factor-RLT root relaxation of a continuous nonconvex QP
    /// (QPLIB_1157, 3937 rows): the cold primal exhausted `max_iter` after >150 s
    /// and returned no bound; the dual start returns the same optimum (to 5e-13
    /// against HiGHS) in ~6 s.
    ///
    /// With slacks basic and each structural column nonbasic at the bound its
    /// objective sign selects, `y = B⁻ᵀc_B = 0` and every reduced cost is `c_j`,
    /// so the basis is dual-feasible whenever each selected side is finite.
    /// `PreparedDual::prepare` re-verifies that precondition independently and
    /// falls back to the cold path when it fails, so an accepted basis can never
    /// make the engine converge wrong — this only changes *which* algorithm
    /// reaches the same LP optimum.
    ///
    /// Default `false`: a different optimal basis on a degenerate LP means a
    /// different (still rigorous) safe bound and can move downstream branching,
    /// which is bound-changing under the §5 regime. Set from Python by
    /// `DISCOPT_LP_COLD_DUAL_START`, pending its graduation panel.
    pub cold_dual_start: bool,
    /// #1935: repair a dual-infeasible warm-start basis by bound flips instead of
    /// rejecting it.
    ///
    /// `PreparedDual::prepare` refuses a start on which some nonbasic reduced cost
    /// has the wrong sign. A B&B child inherits its parent's optimal basis, but the
    /// child's envelope rows carry new coefficients, so that test fails often —
    /// measured on the native spatial kernel (`nvs13`, 600 warm starts): 389
    /// refused dual-infeasible, 52 singular, 159 accepted. A nonbasic column with
    /// BOTH bounds finite whose `d_j` has the wrong sign at one bound has the right
    /// sign at the other, so moving it there makes the start dual-feasible at the
    /// cost of some primal infeasibility, which is what the dual simplex removes.
    /// The basis matrix and its factorization do not change. Columns with an
    /// infinite side cannot be repaired this way; a start that still has one is
    /// refused as before. Soundness is unchanged: the repaired start satisfies the
    /// precondition `prepare` verifies, and the verdict is checked as always.
    ///
    /// Default `false`. The native spatial kernel sets it when
    /// `DISCOPT_NATIVE_WARM_START=2`.
    pub warm_flip_boxed: bool,
    /// A warm start that is dual infeasible after the boxed flips is solved the way
    /// HiGHS's dual simplex solves it (`HEkkDual::solve`), instead of being handed
    /// to the primal warm solve: dual phase 1 on the artificial-bound LP, then
    /// phase 2 from the basis it reaches, with any residual (or small) infeasibility
    /// removed by shifting costs and cleaned up afterwards. See
    /// `dual::dual_infeasible_start`. A member of the HiGHS configuration
    /// (`DISCOPT_LP_DUAL_PHASE1`, else `DISCOPT_HIGHS_CONFIG`).
    pub dual_phase1: bool,
    /// A warm dual run that spends the solve's whole `max_iter` returns `IterLimit`,
    /// as HiGHS does, instead of re-solving cold under the same budget. A stall-cap
    /// trip below `max_iter` still falls back cold. A member of the HiGHS
    /// configuration (`DISCOPT_LP_DUAL_ITER_LIMIT_EXIT`, else `DISCOPT_HIGHS_CONFIG`).
    pub dual_iter_limit_exit: bool,
    /// HiGHS's `objective_bound` (`HEkkDual::bailoutOnDualObjective`): in a dual run
    /// from a dual-feasible start, once the dual objective on the true costs exceeds
    /// this value (the LP's objective, without any constant), stop with
    /// [`LpSolve::obj_bound_exit`] set. The LP's optimum is then above it, so a branch
    /// and bound node whose cutoff it is can be pruned without solving the LP to
    /// optimality. The caller proves that from the exported duals (a safe bound);
    /// the simplex's own test only decides when to stop. `None` (the default): off.
    pub objective_bound: Option<f64>,
}

impl SimplexOptions {
    /// Coefficient `K` and constant `C` of the size-derived warm-dual stall cap
    /// `K·(m+n)+C`. Chosen from the profiled healthy-call distribution (F2 entry
    /// experiment, `docs/dev/bottleneck-profile-2026-07-05.md` §5): warm dual
    /// re-solves on the nvs01/st_e36/nvs09 class converge in ≤25 pivots on LPs of
    /// ~120 rows (m+n≈260), while a stall reaches the full 100 000-pivot `max_iter`.
    /// `20·(m+n)+500` sits ~230× above the observed healthy maximum (so no healthy
    /// solve ever trips) yet ~18× below the stall (m+n≈260 → cap≈5 700 pivots ≈
    /// 0.5 s vs the 8.7 s full grind), recovering the ~5 ms cold cost promptly.
    const WARM_STALL_K: usize = 20;
    const WARM_STALL_C: usize = 500;

    /// The effective warm dual-simplex stall cap for an `m×n` (rows×cols) LP:
    /// the [`warm_stall_cap_override`](Self::warm_stall_cap_override) if set, else
    /// the size-derived `K·(m+n)+C`, both clamped to `max_iter`. Only meaningful
    /// when [`warm_stall_guard`](Self::warm_stall_guard) is set.
    #[inline]
    pub fn warm_stall_cap(&self, m: usize, n: usize) -> usize {
        self.warm_stall_cap_override
            .unwrap_or_else(|| {
                Self::WARM_STALL_K
                    .saturating_mul(m.saturating_add(n))
                    .saturating_add(Self::WARM_STALL_C)
            })
            .min(self.max_iter)
    }
}

impl Default for SimplexOptions {
    fn default() -> Self {
        Self {
            tol: 1e-9,
            max_iter: 100_000,
            deadline: None,
            warm_stall_guard: true,
            warm_stall_cap_override: None,
            node_fallback_factor: None,
            expel_zero_artificials: false,
            subtol_repair: true,
            bank_deadline_duals: false,
            recover_unstable_pivot: false,
            skip_uncertified_retry: false,
            dual_sparse_solves: dual::sparse_solves_enabled(),
            perturb_primal_cleanup: dual::perturb_primal_cleanup_enabled(),
            dual_dse: dual::dual_dse_enabled(),
            dual_dse_devex_switch: dual::dual_dse_switch_enabled(),
            dual_dse_exact_start: dual::dual_dse_exact_start_enabled(),
            dual_dse_carry: dual::dual_dse_carry_enabled(),
            dual_lu_carry: false,
            dual_refresh_at_refactor: dual::dual_refresh_at_refactor(),
            dual_stall_patience: dual::stall_patience_default(),
            dual_cost_perturb: dual::cost_perturb_default(),
            dual_noise_rows: dual::noise_rows_default(),
            dual_perturb_first: dual::perturb_first_default(),
            subtol_ladder: dual::subtol_ladder_default(),
            cold_dual_start: false,
            warm_flip_boxed: dual::warm_flip_boxed_default(),
            dual_phase1: dual::dual_phase1_default(),
            dual_iter_limit_exit: dual::dual_iter_limit_exit_default(),
            objective_bound: None,
        }
    }
}

/// Result of an LP solve: status plus the primal point, objective, and the
/// optimal [`Basis`] (the warm-start state a child node inherits).
#[derive(Debug, Clone)]
pub struct LpSolve {
    /// Solve status.
    pub status: LpStatus,
    /// Primal solution, length `n` (structural + slack columns).
    pub x: Vec<f64>,
    /// Objective value `cᵀx`.
    pub obj: f64,
    /// Optimal basis (basic columns + nonbasic at-bound status).
    pub basis: Basis,
    /// Simplex pivots performed.
    pub iters: usize,
    /// Certificate vector of length `m` (one per row), interpreted by `status`:
    ///
    /// * [`LpStatus::Optimal`] — the row duals `y = B⁻ᵀ c_B`. Feeding these to a
    ///   Neumaier–Shcherbina safe-bound evaluation yields a *rigorous* lower
    ///   bound that holds at any conditioning (it never over-estimates even when
    ///   the reported vertex objective drifts on an ill-conditioned basis), so a
    ///   caller can certify the bound without a second independent solve.
    /// * [`LpStatus::Infeasible`] — a **Farkas dual ray** candidate: a free-sign
    ///   `y` such that `bᵀy` exceeds the box-maximum of `(Aᵀy)ᵀz`, a verifiable
    ///   proof the feasible set is empty. The caller verifies it (trying ±y, with
    ///   a magnitude-scaled margin) before trusting the infeasible verdict — so
    ///   an imperfect candidate only forces a fallback, never an unsound fathom.
    ///
    /// Empty for every other status. Verification is the caller's job; this is a
    /// *candidate*, sound only once independently checked.
    pub dual: Vec<f64>,
    /// Primal unbounded ray candidate of length `n`, populated only for
    /// [`LpStatus::Unbounded`]: a direction `d` with `A d = 0`, box-feasible, and
    /// `cᵀd < 0` along which the objective decreases without bound. Empty
    /// otherwise. Like [`Self::dual`] it is a candidate for the caller to verify.
    pub ray: Vec<f64>,
    /// The dual loop stopped because the exact dual objective passed
    /// [`SimplexOptions::objective_bound`] (HiGHS's `kObjectiveBound`). The status is
    /// then [`LpStatus::IterLimit`] and `dual` holds the row duals on the true costs:
    /// a candidate for the caller's safe bound, `x` not a primal point.
    pub obj_bound_exit: bool,
}
