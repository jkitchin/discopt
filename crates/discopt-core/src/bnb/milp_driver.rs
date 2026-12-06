//! Rust-internal MILP branch-and-bound driven by the warm-started simplex.
//!
//! Provenance: the gap-plan-P3 primal heuristics (RENS/RINS, randomized rounding),
//! child selection and strong-branching rules marked as HiGHS's below are derived from
//! HiGHS (https://github.com/ERGO-Code/HiGHS, Copyright (c) HiGHS, MIT License); see
//! `THIRD_PARTY_NOTICES.md` at the repository root.
//!
//! This runs the *entire* pure-MILP solve in Rust (roadmap P4): it reuses the
//! existing [`TreeManager`] (selection, pruning, branching, pseudocosts,
//! incumbent, gap) but solves each node's LP relaxation in-process with the
//! simplex — the root cold ([`solve_lp`]) and every child warm
//! ([`solve_lp_warm`]) from the basis it inherited from its parent. The optimal
//! basis of each node is stored back on the node so its children inherit it.
//!
//! No per-node Python round-trip: the whole search is one call, exposed to
//! Python by a single PyO3 entry. MINLP/MIQP/NLP are untouched (they keep the
//! POUNCE/JAX path); only linear MILP reaches here.

use std::collections::{HashMap, HashSet};

mod highs_branch;
mod highs_env;
mod highs_eval;

use crate::bnb::branching::VarBranchInfo;
use crate::bnb::node::{NodeId, NodeLineage};
use crate::bnb::pool::SelectionStrategy;
use crate::bnb::tree_manager::{NodeResult, TreeManager};
use crate::lp::basis::{Basis, AT_LOWER, AT_UPPER, BASIC};
use crate::lp::cmir::separate_cmir_csc;
use crate::lp::cover::separate_cover_csc;
use crate::lp::crossover::LpView;
use crate::lp::cut_select::select_cuts;
use crate::lp::gomory::{separate_gomory_cols, GomoryCut};
use crate::lp::simplex::linsolve::{FeralLU, LinearSolver};
use crate::lp::simplex::refine::{ns_safe_bound_csc, scaled_dual_for_open_columns_csc};
use crate::lp::simplex::scaling::MAX_LINE_RANGE;
use crate::lp::simplex::sparse::SparseCols;
use crate::lp::simplex::{
    solve_lp, solve_lp_cols_scaled, solve_lp_warm, solve_lp_warm_scaled_csc,
    tighten_bounds_csc_relaxed, LpStatus, PreparedDual, ScaledProblem, Scaling, SimplexOptions,
};
use crate::presolve::directed::{
    add_down, add_up, div_down, div_up, mul_down, mul_up, sub_down, sub_up,
};

const INF: f64 = 1e20;
const INFEAS_SENTINEL: f64 = 1e30;
const INT_TOL: f64 = 1e-5;

/// Minimum efficacy (normalized violation) for a cut to be worth adding under
/// cut selection — below this it barely separates the point and only bloats the LP.
const CUT_MIN_EFFICACY: f64 = 1e-4;
/// #2107: aggregation steps per starting row in the c-MIR separator. Measured on the
/// syn20m03m / rsyn0820m OA masters (prototype, SCIP for reference): no aggregation
/// leaves the root at -5519 / -3195 (claim -2647 / -1150), one step reaches
/// -2657 / -1749 in SCIP; two steps were not better on syn and helped rsyn.
const CMIR_MAX_AGGR: usize = 2;
/// Gap plan P3 (`DISCOPT_MILP_ROOT_CMIR`): HiGHS's path length
/// (`HighsPathSeparator.cpp:170`, `maxPathLen = 6`).
const CMIR_MAX_AGGR_DESIGN: usize = 6;
/// Gap plan P3: under `DISCOPT_MILP_ROOT_CMIR` one dive may take this share of the
/// time left, at most [`ROOT_DIVE_MAX_S`]. Measured: on `neos-911970` the root dive
/// over the cut-augmented LP (215 dense rows) took 9.4 s of a 20 s solve, one LP
/// re-solve per fixed binary (gap plan §12.7); HiGHS budgets heuristics as a share of
/// the search (`mip_heuristic_effort`).
const ROOT_DIVE_SHARE: f64 = 0.1;
const ROOT_DIVE_MAX_S: f64 = 2.0;
/// Gap plan P3: consecutive stalled root cut rounds allowed under
/// `DISCOPT_MILP_ROOT_CMIR` (10 took `neos-911970`'s root from 57.5 % to 31.9 % with
/// c-MIR alone; gap plan §12.2).
const ROOT_CMIR_STALL_ROUNDS: usize = 10;
/// #2107: c-MIR candidates kept per round before selection (most efficacious first).
const CMIR_MAX_CUTS: usize = 200;
/// Drop a candidate cut whose direction is more than this parallel (|cos|) to an
/// already-selected cut — keeps the kept set spanning diverse faces.
const CUT_MAX_PARALLEL: f64 = 0.99;
/// Nonzero ceiling for a cut once its slack coefficients have been expanded into
/// structural ones, as `CUT_LEN_BASE + CUT_LEN_FRAC * n_struct`. Expanding a slack
/// pulls in that row's whole support, so the rewrite can inflate a short tableau
/// cut into a long row that then rides in every node LP. Same shape and constants
/// as HiGHS's post-`untransform` limit (`HighsCutGeneration.cpp:982`): a generous
/// fixed allowance so small models are not over-constrained, plus a fraction that
/// scales with the model.
const CUT_LEN_BASE: usize = 100;
const CUT_LEN_FRAC: f64 = 0.15;

/// Terminal status of a MILP solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MilpStatus {
    /// Proven optimal: the final frontier gap (which folds in every valid
    /// inherited bound, including the unresolved-fathom floor; #598) closed
    /// within tolerance, with no search truncation.
    Optimal,
    /// A feasible incumbent found but optimality not proven (limit / numerical).
    Feasible,
    /// No feasible integer solution exists.
    Infeasible,
    /// The relaxation is unbounded.
    Unbounded,
    /// A budget stopped the search without proving optimality. Despite the name it
    /// covers every budget (node cap, wall clock, the #291 stall guard, work and
    /// frontier caps, a debugger stop); [`MilpResult::stop`] says which (#2239).
    NodeLimit,
}

/// Which budget, if any, stopped a MILP search (#2239).
///
/// [`MilpStatus`] says what was proven; this says why the loop ended, so a caller
/// can tell a node-capped search from a clock-stopped one. `NodeLimit` carries no
/// such distinction: it is returned for every budget alike. Purely descriptive --
/// nothing in the driver reads it, so it can never affect a bound or a status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MilpStop {
    /// No budget stopped the search: the tree drained, the gap closed, or the solve
    /// ended before any search ran (a presolve verdict, an unbounded relaxation).
    None,
    /// `MilpOptions::max_nodes`.
    Nodes,
    /// `MilpOptions::max_open_nodes` (the frontier cap).
    OpenNodes,
    /// The wall clock (`time_limit_s`, or a node deferred at the deadline).
    Time,
    /// The #291 stall guard (`stall_time_s`): no incumbent by the stall slice.
    Stall,
    /// A deterministic work budget: `max_work`, or a HiGHS sub-MIP's leaf /
    /// stall-node limit.
    Work,
    /// The attached debugger or node callback asked the search to stop.
    Interrupted,
    /// A lazy separator or node hook failed; the search stopped uncertified.
    HookFailed,
}

impl MilpStop {
    /// Stable lower-case name, as the Python bindings report it.
    pub fn as_str(self) -> &'static str {
        match self {
            MilpStop::None => "none",
            MilpStop::Nodes => "nodes",
            MilpStop::OpenNodes => "open_nodes",
            MilpStop::Time => "time",
            MilpStop::Stall => "stall",
            MilpStop::Work => "work",
            MilpStop::Interrupted => "interrupted",
            MilpStop::HookFailed => "hook_failed",
        }
    }
}

/// Result of a Rust-internal MILP solve.
#[derive(Debug, Clone)]
pub struct MilpResult {
    /// Terminal status.
    pub status: MilpStatus,
    /// Which budget, if any, stopped the search (#2239).
    pub stop: MilpStop,
    /// Best incumbent over the structural variables (length `n_struct`).
    pub x: Vec<f64>,
    /// Incumbent objective `cᵀx + obj_const` (when an incumbent exists).
    pub obj: f64,
    /// Global lower bound at termination.
    pub bound: f64,
    /// Total B&B nodes created.
    pub nodes: usize,
    /// Total simplex pivots across all node solves.
    pub lp_iters: usize,
    /// Number of times a [`MilpLazyHook`] separator was actually invoked.
    ///
    /// Zero whenever no hook was attached. With a hook attached it is the
    /// anti-vacuity counter (CLAUDE.md §6): a caller that wires a separator in
    /// and gets `lazy_calls == 0` back learns that the separator never saw a
    /// point, which is a different failure from "the separator accepted
    /// everything" and must not be reported as one.
    pub lazy_calls: usize,
    /// Number of times a node was re-queued because the separator vetoed its
    /// integral relaxation solution. Zero without a hook. Together with
    /// `lazy_calls` this distinguishes "the separator accepted everything" from
    /// "the separator re-searched boxes", which is the signal the OA caller
    /// needs to tell a converged single-tree run from a vacuous one.
    pub lazy_requeues: usize,
    /// Number of times a [`MilpNodeHook`] separator was actually invoked at a
    /// **fractional** node relaxation. Zero whenever no node hook was attached.
    ///
    /// The anti-vacuity counter for fractional separation (CLAUDE.md §6): a
    /// caller that wires a node separator in and gets `node_calls == 0` back
    /// learns the separator never saw a fractional point — a different failure
    /// from "the separator found nothing to cut", and one that must never be
    /// reported as convergence.
    pub node_calls: usize,
    /// Rows a [`MilpNodeHook`] separator returned that were actually folded into
    /// the shared relaxation (post-dedup, post-cap). `node_calls > 0` with
    /// `node_cuts_added == 0` means the separator ran and cut nothing.
    pub node_cuts_added: usize,
    /// Root cut rows in the working LP when the search loop starts (after cleanup).
    /// Zero with `root_cuts = 0` (`Model.solve(milp_cuts=False)`): the anti-vacuity
    /// counter the Python tree's ``cuts/*`` stats were.
    pub root_cut_rows: usize,
    /// Strong-branching probe LPs solved over the whole search (two per probed
    /// candidate). Surfaced as ``branching/strong_probe_lps``.
    pub strong_probe_lps: usize,
    /// [`MilpBoundHook`] calls made (the anti-vacuity counter, CLAUDE.md §6).
    pub bound_hook_calls: usize,
    /// [`MilpBoundHook`] calls whose value raised the node's bound.
    pub bound_hook_raised: usize,
}

/// A node-lifecycle checkpoint fired to an attached [`MilpDebugHook`].
///
/// Mirrors the Python-side `discopt.debug.Checkpoint` so the pure-Rust MILP
/// fast-path is inspectable by the same debugger that drives the spatial /
/// MIQP / NLP-BB loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MilpCheckpoint {
    /// Top of a batch iteration.
    IterStart,
    /// The batch of open nodes was just exported — their boxes are available.
    AfterSelect,
    /// After the batch's results were imported and prune/branch/fathom ran.
    AfterProcess,
    /// A strictly-better incumbent was just adopted.
    IncumbentFound,
    /// Once, after the search loop exits (final / limit / infeasible).
    Terminated,
}

/// Aggregate solver state passed to a debug hook at a checkpoint. Read-only.
///
/// The `batch_*` fields are populated only at [`MilpCheckpoint::AfterSelect`],
/// where the current batch of open-node boxes is in scope; they are `None`
/// elsewhere. The lifetime `'a` borrows those boxes from the export batch.
#[derive(Debug, Clone, Copy)]
pub struct MilpDebugState<'a> {
    /// Which checkpoint fired.
    pub checkpoint: MilpCheckpoint,
    /// Batch-iteration counter (0-based), mirroring the Python loops.
    pub iteration: usize,
    /// Total B&B nodes created so far.
    pub total_nodes: usize,
    /// Open nodes remaining in the frontier.
    pub open_nodes: usize,
    /// Incumbent objective (internal min sense), or `None` if none yet.
    pub incumbent: Option<f64>,
    /// Global lower (dual) bound.
    pub bound: f64,
    /// Current relative optimality gap.
    pub gap: f64,
    /// Wall-clock seconds since the solve started.
    pub elapsed: f64,
    /// Number of structural variables (box length reference).
    pub n_vars: usize,
    /// Per-node lower-bound boxes of the exported batch (AfterSelect only).
    pub batch_lb: Option<&'a [Vec<f64>]>,
    /// Per-node upper-bound boxes of the exported batch (AfterSelect only).
    pub batch_ub: Option<&'a [Vec<f64>]>,
    /// Node ids of the exported batch (AfterSelect only).
    pub batch_ids: Option<&'a [NodeId]>,
    /// Parent, depth, creating branch and status of each batch node, aligned with
    /// `batch_ids` (#2043). AfterSelect and AfterProcess; at AfterProcess the
    /// status says how the node closed.
    pub batch_lineage: Option<&'a [NodeLineage]>,
    /// Every child the batch created, pruned-before-selection ones included
    /// (#2043). AfterProcess only.
    pub created: Option<&'a [NodeLineage]>,
    /// The batch's best node LP bound (internal min sense, `obj_const` included) and
    /// that node's structural LP point. AfterProcess only, and only when a node of the
    /// batch has a relaxation (Python-MILP-tree retirement: `node_callback`'s
    /// `node_bound` / `x_relaxation`).
    pub batch_best_bound: Option<f64>,
    /// See [`Self::batch_best_bound`].
    pub batch_best_x: Option<&'a [f64]>,
}

/// What a debug hook tells the search to do after a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MilpDebugControl {
    /// Keep searching.
    Continue,
    /// Stop the search now (graceful — a valid uncertified result is built).
    Stop,
}

/// A debugger attached to the Rust MILP search. Implemented on the Python side
/// by a GIL-reacquiring adapter over a Python callable. Must be `Sync` because
/// the solve runs under `Python::allow_threads`.
///
/// **Zero effect when absent:** every fire-site is gated on `Option::is_some`,
/// so a `None` hook leaves the search bit-for-bit identical (bound-neutral).
pub trait MilpDebugHook: Sync {
    /// Called at each fired checkpoint; return [`MilpDebugControl::Stop`] to
    /// end the search gracefully.
    fn checkpoint(&self, state: &MilpDebugState<'_>) -> MilpDebugControl;
}

/// What a [`MilpLazyHook`] says about an integer-feasible point.
#[derive(Debug, Clone)]
pub enum MilpLazyVerdict {
    /// No lazy constraint is violated: adopt the point exactly as an unhooked
    /// search would.
    Accept,
    /// The point violates a lazy constraint. Each returned row is a
    /// **globally valid** `coeffs · x ≥ rhs` (coefficients indexed by
    /// structural column; trailing columns are implicitly zero) that cuts this
    /// point off. Never empty — an empty separation is [`Self::Accept`].
    Reject(Vec<GomoryCut>),
    /// The separator itself failed (e.g. the Python callable raised). The
    /// search stops and the result is reported uncertified. A failed separator
    /// must never be treated as "no cut" — that silently drops a constraint
    /// the caller believes is being enforced (CLAUDE.md §7).
    Failed,
}

/// A lazy-constraint separator attached to the Rust MILP search: the native
/// equivalent of a Gurobi `MIPSOL` callback, and the mechanism single-tree
/// LP/NLP branch-and-bound (`mip_nlp_method="lp_nlp_bb"`) runs on (#1060).
///
/// `separate` is called with each integer-feasible **structural** point the
/// search finds — a node relaxation that came out integral, a primal
/// heuristic's candidate, or a caller-supplied seed — *before* that point can
/// become the incumbent. Must be `Sync`: the solve runs under
/// `Python::allow_threads`, and the Python adapter re-acquires the GIL.
///
/// **Zero effect when absent:** every fire-site is gated on `Option::is_some`,
/// so a `None` hook leaves the search bit-for-bit identical (bound-neutral).
pub trait MilpLazyHook: Sync {
    /// Separate `x` (length `n_struct`) against the caller's lazy constraints.
    fn separate(&self, x: &[f64]) -> MilpLazyVerdict;

    /// #2302: after a [`MilpLazyVerdict::Reject`], a point the separator itself has
    /// verified feasible for the problem it guards (an LP/NLP-BB master's fixed-NLP
    /// solution, lifted to the master's columns), offered as an incumbent. The
    /// driver checks it against the box, integrality and every current row, then
    /// hands it to [`Self::separate`], and adopts it only if that accepts and it
    /// improves; so a wrong offer costs a separation, never soundness. Without it a
    /// separator's own incumbents never reach the tree, which then explores every
    /// node the separator has already beaten (Quesada--Grossmann prune on the NLP
    /// upper bound). Default `None`: the search is unchanged.
    fn incumbent_candidate(&self) -> Option<Vec<f64>> {
        None
    }
}

/// What a [`MilpNodeHook`] says about a **fractional** node relaxation solution.
#[derive(Debug, Clone)]
pub enum MilpNodeVerdict {
    /// Nothing to separate at this point: the node's LP result is imported
    /// exactly as an unhooked search would import it.
    None,
    /// Globally valid `coeffs · x ≥ rhs` rows (coefficients indexed by
    /// structural column; trailing columns implicitly zero) that cut this
    /// fractional point off. Never empty — an empty separation is [`Self::None`].
    Cuts(Vec<GomoryCut>),
    /// The separator itself failed (e.g. the Python callable raised). The search
    /// stops and the result is reported uncertified — a failed separator must
    /// never be silently read as "found nothing" (CLAUDE.md §7).
    Failed,
}

/// A **fractional**-node cut separator attached to the Rust MILP search: the
/// native equivalent of a Gurobi `MIPNODE` user-cut callback, and the missing
/// half of single-tree LP/NLP branch-and-cut (#1141).
///
/// [`MilpLazyHook`] fires only at *integer-feasible* points, so a caller whose
/// relaxation ignores a nonlinear constraint pays a full NLP at every integer
/// proposal and gets no help at the fractional nodes in between. This hook fires
/// at the fractional ones: for a convex MINLP the caller returns the
/// first-order linearization `g(x̄) + ∇g(x̄)·(x − x̄) ≤ 0` of each violated
/// constraint, which is a supporting hyperplane and therefore globally valid.
/// That is exactly what SCIP does, and what makes an LP node cheap *and* tight
/// instead of cheap *or* tight.
///
/// **Soundness contract.** Every returned row must be valid for the WHOLE
/// problem, not just this node's box: the driver folds it into the shared
/// matrix. A row valid only under the node's local bounds would cut feasible
/// points out of sibling subtrees and produce a false certificate.
///
/// **Not a veto.** Unlike a lazy veto, a node separation never rejects a point
/// that could become the incumbent — a fractional LP solution is not a
/// candidate solution in the first place. So exhausting the per-node round
/// budget is benign: the node's own (valid) LP bound is imported and the search
/// continues, with certification untouched.
///
/// Must be `Sync`: the solve runs under `Python::allow_threads` and the Python
/// adapter re-acquires the GIL.
///
/// **Zero effect when absent:** every fire-site is gated on `Option::is_some`
/// AND on `MilpOptions::node_hook_rounds > 0`, so a `None` hook leaves the
/// search bit-for-bit identical (bound-neutral).
pub trait MilpNodeHook: Sync {
    /// Separate the fractional point `x` (length `n_struct`).
    fn separate_node(&self, x: &[f64]) -> MilpNodeVerdict;
}

/// An external per-node **lower-bound** source (Python-MILP-tree retirement: the
/// `Model.solve(lagrangian_bound=True)` Lagrangian node bound the Python tree applied).
///
/// Called in the sequential reduce, in batch order, for each node that produced a
/// real (finite, non-sentinel), fractional LP bound, every
/// [`MilpOptions::bound_hook_every`]-th batch. Its value must be a **valid** lower
/// bound on `min cᵀx + obj_const` over the node's structural box; the driver keeps
/// `max(LP bound, hook bound)`, so a valid hook can only tighten. `None` (or a
/// non-finite value) leaves the node exactly as an unhooked search would.
///
/// **Zero effect when absent.**
pub trait MilpBoundHook: Send + Sync {
    /// A valid lower bound over the node box `[lb, ub]` (structural columns).
    fn node_bound(&self, lb: &[f64], ub: &[f64]) -> Option<f64>;
}

/// How many times one node may be re-solved after a lazy veto before the search
/// gives up on refining it.
///
/// Each veto folds in a cut that provably separates the vetoed point, so a
/// node's re-solve cannot return the same point and the loop terminates on any
/// well-behaved separator (finite outer approximation). The cap only bounds a
/// pathological one — a separator that vetoes without separating. Exhausting it
/// sentinels the node, which is a *non-rigorous* fathom, so the driver also
/// drops certification (see the call site): the result may then be `Feasible`,
/// never a false `Optimal`.
const LAZY_REQUEUE_CAP: u32 = 1000;

/// Hard cap on how many *non-root* continuous-repair dives one MILP solve may
/// run (#1060). The dive only fires while the search has no incumbent at all, so
/// on a model where it succeeds it stops by itself after one or two firings; the
/// cap bounds the other case — a model where the dive can never repair anything —
/// so a hopeless dive cannot become a per-node tax on a million-node search.
const DIVE_NO_INCUMBENT_CAP: usize = 64;

/// Batch stride for the no-incumbent dive schedule (#1060), read once from
/// `DISCOPT_MILP_DIVE_STRIDE`.
///
/// `0` restores the legacy root-only dive exactly. Any `n > 0` lets the dive
/// re-fire on the first node of every `n`-th batch **while the tree holds no
/// incumbent** — the regime in which every node is doing bound-free work anyway,
/// because there is nothing to prune against.
///
/// Why this exists: `try_dive_repair`'s own comment predicts that on a
/// weak-relaxation (big-M) master "rounding ... finds no incumbent at all and the
/// search runs with no bound-based pruning (tree explosion)" — and then runs the
/// dive only at the root. Measured on the Quesada-Grossmann single-tree master
/// for `rsyn0840m` (issue #1060): 150,193 nodes, exactly **one** integer-feasible
/// candidate reaching the lazy callback in 60 s, final incumbent 103.5% short of
/// the reference optimum. `rsyn0805m`, which does solve, surfaces 24.
///
/// Read once per process: the schedule changes which nodes are explored, so
/// flipping it mid-solve would make an A/B measurement incomparable with itself.
fn dive_stride() -> usize {
    static STRIDE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *STRIDE.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_DIVE_STRIDE").unwrap_or_default();
        parse_dive_stride(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The parse table behind [`dive_stride`]. An unrecognized value is **refused**,
/// not defaulted: an A/B arm whose value silently reads as the default makes the
/// harness measure one arm twice (the `DISCOPT_LP_REFAC_INTERVAL` precedent).
fn parse_dive_stride(raw: &str) -> Result<usize, String> {
    let t = raw.trim();
    if t.is_empty() {
        return Ok(DIVE_STRIDE_DEFAULT);
    }
    t.parse::<usize>().map_err(|_| {
        format!("DISCOPT_MILP_DIVE_STRIDE: expected a non-negative integer, got {t:?}")
    })
}

/// Default batch stride. Default-off (`0` = legacy root-only) until the CLAUDE.md
/// §5 differential panel graduates it.
const DIVE_STRIDE_DEFAULT: usize = 0;

/// Batch stride for the **improving dive** (highs-parity D2, expert review R1), read
/// once from `DISCOPT_MILP_IMPROVE_DIVE`. `0` (the default) is off and leaves the
/// driver byte-identical.
///
/// `n > 0` grants the dive slot to the first (best-bound) node of every `n`-th batch
/// **once the tree holds an incumbent**, the regime `DISCOPT_MILP_DIVE_STRIDE` leaves
/// alone. The dive runs in improve mode ([`try_dive_repair`] with `improve = true`):
/// it propagates (FBBT) after every fix, so one fixing settles the columns it
/// implies, and abandons the dive as soon as its LP objective reaches the
/// dispatch-time incumbent, since nothing below that point can improve on it.
///
/// Why: on the D2 primal populations (A1/A2: `gt2`, `iskar`, `istra`, `kaihu`, ...)
/// the Rust driver's incumbent can change after the root only when a best-first node
/// is integral (`b4_60s.jsonl`: the same incumbent at 20 s and 60 s on 12/12 rows),
/// while HiGHS with every heuristic switched off still certifies all 25 failing rows
/// from incumbents found at tree nodes (`T`/`B` 17/25,
/// `docs/dev/highs-parity-d2-highs-ablation.md` §C.5). This is the cheapest test of
/// whether tree-node dives are the primal lever. It is primal-only: the dive never
/// changes a node's bound, but a new incumbent changes pruning, so it is
/// bound-changing under §5 and ships default-OFF.
fn improve_dive_stride() -> usize {
    static STRIDE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *STRIDE.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_IMPROVE_DIVE").unwrap_or_default();
        parse_improve_dive(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The parse table behind [`improve_dive_stride`]; garbage is refused, not defaulted.
fn parse_improve_dive(raw: &str) -> Result<usize, String> {
    let t = raw.trim();
    if t.is_empty() {
        return Ok(0);
    }
    t.parse::<usize>().map_err(|_| {
        format!("DISCOPT_MILP_IMPROVE_DIVE: expected a non-negative integer, got {t:?}")
    })
}

/// Whether in-tree Gomory separation with a global pool is on (highs-parity D2 Phase B,
/// step B1'), read once from `DISCOPT_MILP_NODE_GMI`. **Default ON** (graduated
/// 2026-11-06); `=0` restores the search without it. An unrecognized value is refused.
///
/// **Graduation (CLAUDE.md §5).** Two panels, both cert-clean:
///
/// * MIPLIB-38 + M (`d2_flag_panel.py`, 3 reps, 20 s, 372 solves,
///   `docs/dev/data/highs-parity/d2-analysis/node_gmi_panel.json.gz`):
///   * certified 96 -> 107;
///   * nodes on the always-certified set -33 %;
///   * 0 dual losses, no incumbent lost;
///   * median primal gap on the open rows 0.214 -> 0.125.
/// * The in-repo MINLP corpus (`flag_onoff_corpus_panel.py`, 2 reps, 20 s, 148 solves,
///   `.../node_gmi_corpus.jsonl`): 0 problem instances, 263 incumbent checks,
///   certified 112 = 112.
///
/// What ON does, per batch:
///
/// * **Pool use (every fractional node).** The node appends the pool cuts its LP point
///   violates (top [`NODE_GMI_POOL_PER_NODE`] by efficacy) to a node-local copy of the
///   working LP, warm re-solves it, and NS-verifies the bound over the augmented matrix.
/// * **Separation (the [`NODE_GMI_PER_BATCH`] best-bound nodes).** These also run up to
///   [`NODE_GMI_ROUNDS`] rounds of **globally valid** GMI
///   ([`crate::lp::gomory::separate_gomory_cols_global`]: the node's tableau,
///   complemented at the global bounds). The new cuts join a global, deduplicated,
///   aging pool (cap [`NODE_GMI_POOL_CAP`], age [`NODE_GMI_POOL_AGE`] batches). The pool
///   is updated between batches in batch order, so the search stays deterministic.
///
/// The node keeps the larger of its own bound and the verified one; its children
/// inherit it as a floor. The shared matrix is never touched.
///
/// Why. On `neos-3610040-iskar` / `neos-3610051-istra`, SCIP certifies only with in-tree
/// Gomory. Our own GMI formula run inside SCIP certifies once cuts are shared globally
/// (pool or conflict dual proofs) and stalls at 48.31 on `istra` (discopt: 48.32) when
/// they stay in the subtree that made them (`highs-parity-d2-analysis.md` follow-ups
/// 10-17, `highs-parity-d2-node-gmi-expert.md`).
/// D2 W1 (`DISCOPT_MILP_CUT_LP`, graduated default ON 2026-11-07; `=0` opts out to the
/// node-local pool re-solve): HiGHS's persistent-LP cut policy for the node-GMI pool
/// (`docs/dev/highs-parity-d2-w1-cut-lp-expert.md`). Graduated as a bundle with
/// `DISCOPT_MILP_SB_ARMED` (alone it lost `ex1266` in the corpus differential: its
/// folded rows made the unarmed strong-branch probes degenerate). Bundle §5 panel
/// (`d2-analysis/w1_cut_lp_sb_armed_panel_r3.json.gz`, MIPLIB-38 + M, 3 reps, 20 s):
/// cert-clean, certified 117 -> 125, nodes over the both-certified set -48 %, 2 dual
/// losses (cap 2; a weaker final gap at timeout on an uncertified instance, a
/// performance measure -- bound validity is the cert-clean bar), no incumbent lost, median primal gap 0.105 -> 0.041; corpus
/// differential cert-clean (`nvs24`, the one row it flagged, certifies 5/5 in both
/// arms at 17-19 s against the 20 s limit: a timing edge).
///
/// * Pool cuts the batch's node LP points violate are selected by HiGHS's pool score
///   with its adaptive threshold and 0.1 parallelism filter ([`cut_lp_select`],
///   `HighsCutPool.cpp:315-418`) and **folded into the shared working LP** at the
///   batch boundary, instead of every node re-solving a local copy with them.
/// * A folded row ages by one on each node LP solve (in batch order) and resets on one
///   where it is active (slack nonbasic with |dual| > [`CUT_LP_DUAL_TOL`]); every
///   [`CUT_LP_DELETE_EVERY`] batches rows older than [`CUT_LP_AGE_LIMIT`] are deleted
///   and returned to the pool (`HighsLpRelaxation.cpp:629-676`, `HighsCutPool.cpp:150-160`).
///   discopt keeps a basis on every open node, where HiGHS keeps one only along the
///   active dive, so a row is deleted only when its slack is basic in every stored
///   frontier basis (each basis then stays valid with the column removed); an aged row
///   some stored basis still blocks is deleted lazily: its slack is freed, so it stops
///   binding while every stored basis stays a basis. Falling back to the root basis or
///   to a recent basis instead was measured and rejected (thousands of foreign warm
///   starts; `highs-parity-d2-plan.md` W1 record).
/// * New pool cuts start [`CUT_LP_POOL_NEW_AGE_HEADROOM`] batches short of the pool age
///   limit (`HighsCutPool.cpp:609`) and cuts longer than `100 + 0.15·ns` nonzeros are
///   not admitted (`HighsCutGeneration.cpp:974`).
///
/// Every folded row is a pool cut, globally valid by construction; deleting a cut row
/// only relaxes the LP, so the node bound stays a valid (NS-verified) bound.
fn cut_lp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_CUT_LP").unwrap_or_default();
        parse_cut_lp(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// `DISCOPT_MILP_CUT_LP_READMIT` (D2 review R1 fix A, default OFF until its panel):
/// a folded cut row that was lazily relaxed (slack freed, see the deletion pass) is a
/// candidate again. Nodes score the relaxed rows' cuts at their LP point like pool cuts,
/// they compete in the same batch selection ([`cut_lp_select`]), and a selected row is
/// re-admitted in place (slack back to `[0, inf)`, age 0). HiGHS returns a cut that
/// leaves the LP to its pool at once (`HighsCutPool.cpp:150-160` `lpCutRemoved`), so the
/// next node that violates it gets it back; discopt's relaxed rows were in neither the
/// LP nor the pool. Entry (`docs/dev/highs-parity-d2-review.md` R1): with CUT_LP on,
/// ~9,800 node LPs per `enlight8` solve violated a relaxed cut (~193k violations), and
/// ~2,500 per `bppc8-02` solve. Every folded cut is globally valid, so re-admitting one
/// only tightens the LP; a stored basis keeps its primal point (the freed slack sat
/// nonbasic at 0, re-labelled at its restored lower bound 0).
fn cut_lp_readmit_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_CUT_LP_READMIT").unwrap_or_default();
        parse_cut_lp_readmit(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The parse table behind [`cut_lp_readmit_enabled`]; garbage is refused.
fn parse_cut_lp_readmit(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "no" => Ok(false),
        "1" | "true" | "yes" => Ok(true),
        other => Err(format!(
            "DISCOPT_MILP_CUT_LP_READMIT={other:?} is not recognized (expected 1/true/yes or \
             0/false/no)"
        )),
    }
}

/// The parse table behind [`cut_lp_enabled`]; garbage is refused, not defaulted.
fn parse_cut_lp(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" => Ok(false),
        "" | "1" | "true" | "yes" => Ok(true),
        other => Err(format!(
            "DISCOPT_MILP_CUT_LP={other:?} is not recognized (expected 1/true/yes or \
             0/false/no). Refusing rather than silently picking an arm."
        )),
    }
}

/// `DISCOPT_MILP_TOL_ROBUST` (highs-parity D3, **default ON** since 2026-11-08; `=0`
/// restores the exact-only proofs): every
/// emptiness proof the driver acts on holds for the set its incumbent check accepts,
/// rows within `ROW_VERIFY_TOL * (1 + |b_i|)`, not only for the exact rows.
///
/// Without it the proofs are exact while acceptance is tolerance-based, so a box that
/// holds an acceptable point can be proved empty. Measured on the OA master of
/// `portfol_roundlot` (fixture `portfol_roundlot_oa_master_tolerance_feasible.npz`):
/// no integer point of its box satisfies the rows exactly; the best misses by 3.35e-7.
/// - Node FBBT amplified that residual through `x15 = 55000 x6` and integer rounding
///   into an empty box.
/// - Node LP Farkas rays were accepted at a 1e-9 margin.
/// - The master came back `INFEASIBLE`, where HiGHS (and the driver on another
///   trajectory) returns the point.
///
/// With it:
/// - An FBBT emptiness verdict (root presolve, node, NS cutoff) is confirmed over
///   the relaxed rows (`tighten_bounds_csc_relaxed`); tightening stays exact.
/// - A Farkas ray fathoms only if its bound survives `sum_i |y_i| eps_i` (in original
///   units).
/// - A node LP that is infeasible but not robustly so is re-solved with each row's
///   slack widened by its tolerance; that LP is a relaxation of the node over the
///   accepted set, so its bound is valid and its point is an incumbent candidate,
///   verified as always.
fn tol_robust_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_TOL_ROBUST").unwrap_or_default();
        parse_tol_robust(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// `DISCOPT_MILP_TOL_ROBUST_SIDED` (#2225): the tolerance-robust node LP's bound box
/// widens each row slack by its OWN side's bound tolerance, `AUDIT_FEAS * (1 + |l_j|)`
/// below and `AUDIT_FEAS * (1 + |u_j|)` above, instead of the larger side's on both
/// (what [`row_tolerances`] charges the row, symmetric by construction). Both are
/// relaxations of the set `point_verified` accepts; the sided one is the tight one.
/// With it, an LP over that box that is infeasible is a proof that the node holds no
/// acceptable point (its ray is verified over that box, [`node_lp`]); an optimum in it
/// bounds the node, as before. Which points are ACCEPTED does not change: the
/// candidate box and `point_verified` are untouched. (A first version also accepted a
/// full-box optimum with its slacks clamped back into `bounds_hold`; such a point
/// spends the slack's bound tolerance AND the row's residual tolerance on one row, up
/// to 1.5e-6 relative on `test_milp_tolerance_feasible_box`'s fixture against the
/// 1e-6 its callers are promised, so it was dropped.)
///
/// Measured on MIPcc27 `bell3ainf` IIS probes (#2225): a node with every integer
/// column fixed whose rows are infeasible exactly, and infeasible at the half-
/// tolerance candidate box, but feasible in the symmetric box only at its edge
/// (slack `3e-6` above `u = 0`, where acceptance allows `1e-6 + 1e-6`): its point was
/// never acceptable and its emptiness never provable, so the HiGHS search kept the
/// node as an `unresolved_floor` and the whole probe came back `node_limit` with no
/// budget spent. 67 of 371 probes of one IIS run, each an element the filter could
/// not drop.
fn tol_robust_sided_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_TOL_ROBUST_SIDED").unwrap_or_default();
        parse_tol_robust_sided(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The parse table behind [`tol_robust_sided_enabled`]; garbage is refused.
fn parse_tol_robust_sided(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" => Ok(false),
        "" | "1" | "true" | "yes" => Ok(true),
        other => Err(format!(
            "DISCOPT_MILP_TOL_ROBUST_SIDED={other:?} is not recognized (expected 1/true/yes \
             or 0/false/no). Refusing rather than silently picking an arm."
        )),
    }
}

/// The parse table behind [`tol_robust_enabled`]; garbage is refused.
fn parse_tol_robust(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" => Ok(false),
        "" | "1" | "true" | "yes" => Ok(true),
        other => Err(format!(
            "DISCOPT_MILP_TOL_ROBUST={other:?} is not recognized (expected 1/true/yes or \
             0/false/no). Refusing rather than silently picking an arm."
        )),
    }
}

/// Per-row acceptance tolerance: how far row `i`'s structural residual may be off
/// for a point the incumbent check accepts. `rows_verified` allows
/// `ROW_VERIFY_TOL * (1 + |b_i|)` on the row itself, and `bounds_hold` lets each
/// column sit `AUDIT_FEAS * (1 + |bound|)` past its bound; a row's own slack (a
/// singleton column) turns that bound slack into row residual `|a_ij|` times it.
fn row_tolerances(
    csc: &SparseCols,
    m: usize,
    n: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> Vec<f64> {
    let mut eps: Vec<f64> = b[..m]
        .iter()
        .map(|bi| ROW_VERIFY_TOL * (1.0 + bi.abs()))
        .collect();
    for j in 0..n.min(l.len()).min(u.len()) {
        let (rows, vals) = csc.col(j);
        if rows.len() != 1 || rows[0] >= m {
            continue;
        }
        let mag = [l[j], u[j]]
            .iter()
            .filter(|v| v.abs() < INF)
            .fold(0.0f64, |a, v| a.max(v.abs()));
        eps[rows[0]] += vals[0].abs() * crate::lp::simplex::primal::AUDIT_FEAS * (1.0 + mag);
    }
    eps
}

/// Under `DISCOPT_MILP_ROOT_CMIR=highs`: whether each root round propagates its LP
/// rows (cuts included) and fixes by reduced cost into the root box, as HiGHS's
/// root does (`DISCOPT_HIGHS_SEPA_PROPAGATE=1`).
///
/// **Default OFF, kept as a documented opt-in (CLAUDE.md §5).** Measured on the
/// four-arm panel (gap plan §12.21, MIPLIB-38+M, 62 rows, 20 s): sound (0 violations
/// in 668 checks) but neutral, 45 = 45 certified with no instance gained or lost,
/// alone or with variable bounds. HiGHS's version also propagates through its
/// clique table and implications, and receives bounds from probing; what would
/// make this worth turning on is one of those (clique-table propagation or
/// probing) landing in the port. Read per solve, refusing garbage, so a
/// differential panel cannot silently run one arm twice.
fn highs_sepa_propagate() -> bool {
    match std::env::var("DISCOPT_HIGHS_SEPA_PROPAGATE") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => {
                panic!("DISCOPT_HIGHS_SEPA_PROPAGATE={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// Under `DISCOPT_MILP_ROOT_CMIR=highs`: whether the ported separators (root rounds
/// and, with `DISCOPT_HIGHS_SEPA_NODE`, node rounds) read the global box tightened by
/// the incumbent's objective cutoff (`DISCOPT_HIGHS_SEPA_CUTOFF_BOX=1`).
///
/// HiGHS's transformed LP reads the **global domain** (`HighsTransformedLp.cpp:45-67`),
/// and that domain propagates the objective row `c x <= upper_limit` once an incumbent
/// exists (`HighsMipSolverData.cpp:980`, `setupObjectivePropagation`). discopt handed
/// the separators the root box alone. On a model whose columns are bounded only through
/// the objective, every aggregation then holds a free column and `transform` refuses it:
/// measured on `gsvm2rl3` (61 free columns: `b` and the 60 `u_k`, bounded in HiGHS by
/// `s_k <= cutoff`, `-s_k <= u_k <= s_k`), 3,434-3,942 of 3,434-3,942 `transform` calls
/// per round refused for a free column and 0 cuts at the root and at every node, while
/// HiGHS's root separates 55 cuts (0.012 -> 0.031).
///
/// Soundness: the box is FBBT over the global rows plus `c x <= incumbent` (rounded
/// outward, never HiGHS's strict `incumbent - feastol`), so a cut derived over it is
/// valid for every feasible point at least as good as the incumbent -- the points a
/// search with that incumbent must keep. Incumbents only decrease, so a cut stays valid
/// as the cutoff tightens; this is the guarantee reduced-cost fixing already relies on.
///
/// **Default OFF** (bound-changing, CLAUDE.md §5) until a corpus panel: flag-retirement
/// audit row. Read per call, refusing garbage.
fn highs_sepa_cutoff_box() -> bool {
    match std::env::var("DISCOPT_HIGHS_SEPA_CUTOFF_BOX") {
        Err(_) => crate::highs_config::enabled(),
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!(
                    "DISCOPT_HIGHS_SEPA_CUTOFF_BOX={other:?} is not recognized (expected 1 or 0)"
                )
            }
        },
    }
}

/// The global box `[l, u]` (all `n` columns of `A x = b`) tightened by FBBT over the rows
/// and the objective cutoff `c x <= incumbent - obj_const` (rounded up), for the ported
/// separators under [`highs_sepa_cutoff_box`]. `None` when there is no finite incumbent
/// or the cutoff empties the box (no point beats the incumbent: nothing to separate for).
/// Only ever tightens: every returned bound is within `[l, u]`.
#[allow(clippy::too_many_arguments)]
fn sepa_cutoff_box(
    csc: &SparseCols,
    m: usize,
    n: usize,
    l: &[f64],
    u: &[f64],
    b: &[f64],
    is_int: &[bool],
    c: &[f64],
    incumbent: Option<f64>,
    obj_const: f64,
    tol: f64,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let inc = incumbent.filter(|v| v.is_finite() && *v < INFEAS_SENTINEL - 1.0)?;
    let mut w = c.to_vec();
    w.resize(n, 0.0);
    let pr = fbbt_rows_with_row(
        csc,
        m,
        n,
        l,
        u,
        b,
        is_int,
        tol,
        Some((&w, sub_up(inc, obj_const))),
    );
    if pr.infeasible {
        return None;
    }
    crate::profile::incr(crate::profile::Ctr::HighsSepaCutoffBox);
    let gl: Vec<f64> = (0..n).map(|j| pr.l[j].max(l[j])).collect();
    let gu: Vec<f64> = (0..n).map(|j| pr.u[j].min(u[j])).collect();
    Some((gl, gu))
}

/// Under `DISCOPT_MILP_ROOT_CMIR=highs`: whether the root loop runs the ported RENS on
/// the root LP point once its cut rounds stop and, when that improves the incumbent,
/// runs a second pass of rounds with root reduced-cost fixing and propagation against
/// it (gap plan §12.27; HiGHS `evaluateRootNode`: heuristics, then "if there are new
/// global bound changes we re-evaluate the LP and do one more separation round").
/// Default ON since the stage 1d-5 graduation panel (`docs/dev/flag-retirement-audit.md`);
/// `DISCOPT_HIGHS_ROOT_RENS=0` opts out. Read per solve, refusing garbage.
fn highs_root_rens() -> bool {
    if crate::lp::cmir::legacy_defaults() {
        return false;
    }
    match std::env::var("DISCOPT_HIGHS_ROOT_RENS") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => {
                panic!("DISCOPT_HIGHS_ROOT_RENS={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// Under `DISCOPT_MILP_ROOT_CMIR=highs`: whether the tree plunges (gap plan §12.28):
/// each batch first continues the plunges of the previous one (each branched node's
/// preferred child, HiGHS `kRootSol`), up to [`PLUNGE_LIMIT`] nodes per plunge, then
/// fills from the best-bound queue; node separation runs at plunge starts only (HiGHS
/// `processNodes`: `separateAndStoreBasis` on the node taken from the queue, then
/// `dive`). Default OFF; `DISCOPT_HIGHS_DIVE=1` opts in. Read per solve, refusing
/// garbage.
fn highs_dive() -> bool {
    match std::env::var("DISCOPT_HIGHS_DIVE") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!("DISCOPT_HIGHS_DIVE={other:?} is not recognized (expected 1 or 0)"),
        },
    }
}

/// Under `DISCOPT_MILP_ROOT_CMIR=highs`: whether root cuts dropped by the root cut
/// cleanup go to the node cut pool instead of being discarded (gap plan §12.28; HiGHS
/// keeps every root cut in its global pool and re-adds violated ones at nodes,
/// `HighsCutPool::separate`). Default ON since the stage 1d-5 graduation panel (`docs/dev/flag-retirement-audit.md`);
/// `DISCOPT_HIGHS_ROOT_POOL=0` opts out. Read per solve, refusing garbage.
fn highs_root_pool() -> bool {
    if crate::lp::cmir::legacy_defaults() {
        return false;
    }
    match std::env::var("DISCOPT_HIGHS_ROOT_POOL") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => {
                panic!("DISCOPT_HIGHS_ROOT_POOL={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// Under `DISCOPT_MILP_ROOT_CMIR=highs`: whether reliability branching keeps
/// strong-branching unreliable columns for the whole tree instead of only the first
/// `sb_node_budget` nodes (gap plan §12.28; HiGHS's reliability branching probes any
/// column with fewer than `mip_pscost_minreliable` observations at every node).
/// Default OFF; `DISCOPT_HIGHS_SB_TREE=1` opts in. Read per solve, refusing garbage.
fn highs_sb_tree() -> bool {
    match std::env::var("DISCOPT_HIGHS_SB_TREE") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!("DISCOPT_HIGHS_SB_TREE={other:?} is not recognized (expected 1 or 0)"),
        },
    }
}

/// Under `DISCOPT_MILP_ROOT_CMIR=highs`: the sequential HiGHS search (gap plan §12.31):
/// dives at batch size 1 (one plunge at a time, the LP and cut pool fixed along a dive).
/// Implies [`highs_dive`]. Default OFF; `DISCOPT_HIGHS_SEARCH=1` opts in. Read per solve,
/// refusing garbage.
fn highs_search() -> bool {
    match std::env::var("DISCOPT_HIGHS_SEARCH") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!("DISCOPT_HIGHS_SEARCH={other:?} is not recognized (expected 1 or 0)"),
        },
    }
}

#[cfg(test)]
thread_local! {
    /// Tests force the `DISCOPT_HIGHS_MIP_SEARCH` route without touching the process
    /// environment (tests run in parallel).
    static FORCE_HIGHS_MIP_SEARCH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Tests hand the HiGHS-design search a root whose own evaluation proved no bound
    /// (its LP stopped), as on neos-3703351-marne at 20 s (highs-mip-replacement-plan
    /// 8.29).
    static FORCE_ROOT_HANDOFF_UNTRUSTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn highs_mip_search() -> bool {
    if crate::lp::cmir::legacy_defaults() {
        return false;
    }
    #[cfg(test)]
    if let Some(v) = FORCE_HIGHS_MIP_SEARCH.with(|f| f.get()) {
        return v;
    }
    // `DISCOPT_HIGHS_MIP_SEARCH` (stage 1d-5 of `docs/dev/highs-mip-replacement-plan.md`):
    // run the HiGHS-design search (translated control, queue, local domain, node
    // evaluation through `node_lp`'s safety layer, reliability strong branching with
    // `HighsPseudocost`) from the root working LP instead of the batched search, for
    // models with no lazy or node hook (a debugger or a bound hook runs on it) and the default branching rule
    // and node selection. Default ON since the stage 1d-5 graduation panel; `0`
    // restores the batched search (flag-retirement audit row).
    match std::env::var("DISCOPT_HIGHS_MIP_SEARCH") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => {
                panic!("DISCOPT_HIGHS_MIP_SEARCH={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// Under the sequential search: node boxes from the persistent incremental `HighsDomain`
/// instead of per-node FBBT (gap plan §12.31). Default OFF, a documented opt-in: the
/// HiGHS-faithful domain (30 % acceptance rule for continuous columns, change-triggered
/// rows) gives looser boxes than discopt's FBBT, and discopt's warm dual simplex pays
/// for the looser structural and slack boxes (bell5: ~90 pivots per node LP vs ~2,
/// 2.6 ms vs 0.2 ms). Kept for the layers that need the domain (cut-pool and conflict
/// propagation); turn on when those land and a panel shows it pays.
fn highs_search_domain() -> bool {
    match std::env::var("DISCOPT_HIGHS_SEARCH_DOMAIN") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_HIGHS_SEARCH_DOMAIN={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// The working LP `A x = b` (structural columns `0..ns`, slacks after) as the rows of a
/// [`crate::lp::highs_cutgen::domain::DomainModel`] over the structural columns: a row
/// with one singleton slack takes its range from the slack's bounds, a row with no slack
/// is an equality, and a row whose slack structure is anything else is left free (it
/// never propagates). The `1e20` sentinel maps to infinity.
#[allow(clippy::too_many_arguments)]
fn domain_model_from_lp(
    csc: &SparseCols,
    m: usize,
    n: usize,
    ns: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    is_int: &[bool],
) -> (
    crate::lp::highs_cutgen::domain::DomainModel,
    Vec<Option<(usize, f64)>>,
) {
    let lo = |v: f64| if v <= -INF { f64::NEG_INFINITY } else { v };
    let hi = |v: f64| if v >= INF { f64::INFINITY } else { v };
    let mut rows: Vec<(Vec<usize>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); m];
    for j in 0..ns {
        let (ri, rv) = csc.col(j);
        for (&i, &v) in ri.iter().zip(rv) {
            if v != 0.0 && i < m {
                rows[i].0.push(j);
                rows[i].1.push(v);
            }
        }
    }
    let mut slack_count = vec![0usize; m];
    let mut slack_of: Vec<Option<(usize, f64)>> = vec![None; m];
    for j in ns..n {
        let (ri, rv) = csc.col(j);
        let nz: Vec<(usize, f64)> = ri
            .iter()
            .zip(rv)
            .filter(|(&i, &v)| v != 0.0 && i < m)
            .map(|(&i, &v)| (i, v))
            .collect();
        for &(i, _) in &nz {
            slack_count[i] += 1;
        }
        if nz.len() == 1 {
            slack_of[nz[0].0] = Some((j, nz[0].1));
        }
    }
    let mut rl = vec![f64::NEG_INFINITY; m];
    let mut ru = vec![f64::INFINITY; m];
    for i in 0..m {
        match (slack_count[i], slack_of[i]) {
            (0, _) => {
                rl[i] = b[i];
                ru[i] = b[i];
            }
            (1, Some((j, sigma))) => {
                // a x + sigma s = b, s in [sl, su]  =>  a x in b - sigma [sl, su].
                let (sl, su) = (lo(l[j]), hi(u[j]));
                let (e1, e2) = (b[i] - sigma * sl, b[i] - sigma * su);
                let (a, c) = if sigma > 0.0 { (e2, e1) } else { (e1, e2) };
                rl[i] = if a.is_nan() { f64::NEG_INFINITY } else { a };
                ru[i] = if c.is_nan() { f64::INFINITY } else { c };
            }
            _ => {}
        }
    }
    let slack_map: Vec<Option<(usize, f64)>> = (0..m)
        .map(|i| {
            if slack_count[i] == 1 {
                slack_of[i]
            } else {
                None
            }
        })
        .collect();
    (
        crate::lp::highs_cutgen::domain::DomainModel::from_rows(
            ns,
            &rows,
            rl,
            ru,
            is_int[..ns].to_vec(),
        ),
        slack_map,
    )
}

/// The working-LP box of a domain (gap plan §12.31): the structural columns take the
/// domain's bounds (infinity to the `1e20` sentinel), and a row's singleton slack
/// takes the range implied by the row's activity over the domain's box
/// (`a x + sigma s = b`), relaxed by 1e-9 relative and intersected with the slack's
/// own bounds. Boxed slacks let the warm dual simplex flip bounds instead of
/// pivoting (without them a node LP took ~90 pivots, with them ~2). `b`, `l`, `u`
/// are the working LP's (`l`/`u` over all `n_w` columns).
fn domain_lp_box(
    d: &crate::lp::highs_cutgen::domain::Domain,
    slacks: &[Option<(usize, f64)>],
    b: &[f64],
    l: &[f64],
    u: &[f64],
    ns: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (m_w, n_w) = (b.len(), l.len());
    let map = |v: f64, inf: f64| if v.is_infinite() { inf } else { v };
    let mut fl: Vec<f64> = d.col_lower.iter().map(|&v| map(v, -INF)).collect();
    let mut fu: Vec<f64> = d.col_upper.iter().map(|&v| map(v, INF)).collect();
    fl.extend_from_slice(&l[ns..n_w]);
    fu.extend_from_slice(&u[ns..n_w]);
    for (row, sm) in slacks.iter().enumerate() {
        let Some((sj, sigma)) = *sm else { continue };
        if sj >= n_w || row >= m_w {
            continue;
        }
        let (amin, nmin, amax, nmax) = d.row_activity(row);
        let amin = if nmin > 0 { f64::NEG_INFINITY } else { amin };
        let amax = if nmax > 0 { f64::INFINITY } else { amax };
        let (e_hi, e_lo) = ((b[row] - amin) / sigma, (b[row] - amax) / sigma);
        let (mut slo, mut shi) = if sigma > 0.0 {
            (e_lo, e_hi)
        } else {
            (e_hi, e_lo)
        };
        if slo.is_nan() {
            slo = f64::NEG_INFINITY;
        }
        if shi.is_nan() {
            shi = f64::INFINITY;
        }
        slo -= 1e-9 * (1.0 + slo.abs());
        shi += 1e-9 * (1.0 + shi.abs());
        let (nl, nu) = (fl[sj].max(map(slo, -INF)), fu[sj].min(map(shi, INF)));
        if nl <= nu {
            fl[sj] = nl;
            fu[sj] = nu;
        }
    }
    (fl, fu)
}

/// Row -> the working LP's singleton slack `(column, coefficient)` of that row.
type SlackMap = Vec<Option<(usize, f64)>>;

/// A domain over the working LP's rows (`domain_model_from_lp`) at the working LP's
/// structural bounds, propagated and committed as its global baseline, with the
/// row-to-slack map; `None` when the rows alone are infeasible over the global box.
#[allow(clippy::too_many_arguments)]
fn domain_from_lp(
    csc: &SparseCols,
    m: usize,
    n: usize,
    ns: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    is_int: &[bool],
    c: &[f64],
    orbitopes: Option<&std::sync::Arc<crate::lp::highs_cutgen::orbitope::Orbitopes>>,
) -> Option<(crate::lp::highs_cutgen::domain::Domain, SlackMap)> {
    let (model, slack_map) = domain_model_from_lp(csc, m, n, ns, b, l, u, is_int);
    let gl: Vec<f64> = l[..ns]
        .iter()
        .map(|&v| if v <= -INF { f64::NEG_INFINITY } else { v })
        .collect();
    let gu: Vec<f64> = u[..ns]
        .iter()
        .map(|&v| if v >= INF { f64::INFINITY } else { v })
        .collect();
    let mut d = crate::lp::highs_cutgen::domain::Domain::new(
        std::sync::Arc::new(model),
        &gl,
        &gu,
        1e-6,
        1e-9,
    );
    if let Some(o) = orbitopes {
        // Before the root propagation, so its fixings are global.
        d.set_orbitopes(std::sync::Arc::clone(o), c);
    }
    d.propagate();
    if d.infeasible() {
        return None;
    }
    d.clear_changed_cols();
    d.commit_as_global();
    Some((d, slack_map))
}

/// A node's box after the sequential search's domain propagation: `None` inside when
/// the domain proved it infeasible (gap plan §12.31).
type DomainPre = (NodeId, Option<(Vec<f64>, Vec<f64>)>);

/// Concurrent plunges under the sequential search (gap plan §12.32): each batch slot
/// continues its own dive and the slots are evaluated in parallel. Fixed (not the thread
/// count) so the search is the same on every machine; threads only change its speed, up
/// to this many. HiGHS gets parallelism the same way (workers each running dives).
const HIGHS_SEARCH_PLUNGE_SLOTS: usize = 8;

/// Nodes per plunge before it returns to the queue (HiGHS `processNodes`'s
/// `plungeLimit`).
const PLUNGE_LIMIT: usize = 100;

/// The driver's FBBT: exact rows, or rows relaxed by [`row_tolerances`] under
/// [`tol_robust_enabled`].
#[allow(clippy::too_many_arguments)]
fn fbbt_rows(
    csc: &SparseCols,
    m: usize,
    n: usize,
    l: &[f64],
    u: &[f64],
    b: &[f64],
    is_int: &[bool],
    tol: f64,
) -> crate::lp::simplex::presolve::PresolveResult {
    fbbt_rows_with_row(csc, m, n, l, u, b, is_int, tol, None)
}

/// Gap plan P3 (under `DISCOPT_MILP_ROOT_CMIR`): incremental bound propagation over `A x = b` for the
/// primal heuristics, in the role of HiGHS's `HighsDomain::propagate` after each fix
/// (`HighsPrimalHeuristics.cpp:1125-1150`). A bound change queues only that column's
/// rows; a queued row is re-propagated from a freshly computed activity range (no
/// incremental drift). Like [`fbbt_rows_exact`] it only steers which candidates the
/// heuristic tries: every resulting point is re-verified on the original rows.
#[derive(Clone)]
struct IncProp {
    rows: Vec<Vec<(usize, f64)>>,
    cols: Vec<Vec<usize>>,
    b: Vec<f64>,
    is_int: Vec<bool>,
    l: Vec<f64>,
    u: Vec<f64>,
    queue: Vec<usize>,
    queued: Vec<bool>,
    work: usize,
}

impl IncProp {
    const WORK_CAP: usize = 50_000_000;

    fn new(
        csc: &SparseCols,
        m: usize,
        n: usize,
        b: &[f64],
        is_int: &[bool],
        l: &[f64],
        u: &[f64],
    ) -> Self {
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        let mut cols: Vec<Vec<usize>> = vec![Vec::new(); n];
        let (cp, ri, va) = csc.raw();
        for j in 0..n {
            for k in cp[j]..cp[j + 1] {
                if va[k] != 0.0 {
                    rows[ri[k]].push((j, va[k]));
                    cols[j].push(ri[k]);
                }
            }
        }
        IncProp {
            rows,
            cols,
            b: b.to_vec(),
            is_int: is_int.to_vec(),
            l: l.to_vec(),
            u: u.to_vec(),
            queue: Vec::new(),
            queued: vec![false; m],
            work: 0,
        }
    }

    fn push_col(&mut self, j: usize) {
        for &r in &self.cols[j] {
            if !self.queued[r] {
                self.queued[r] = true;
                self.queue.push(r);
            }
        }
    }

    /// Set `j`'s bounds to `[lo, hi]` and propagate; `false` when the box is empty.
    fn set(&mut self, j: usize, lo: f64, hi: f64) -> bool {
        if lo > self.l[j] || hi < self.u[j] {
            self.l[j] = self.l[j].max(lo);
            self.u[j] = self.u[j].min(hi);
            if self.l[j] > self.u[j] + 1e-9 {
                return false;
            }
            self.push_col(j);
        }
        self.propagate()
    }

    fn propagate(&mut self) -> bool {
        while let Some(r) = self.queue.pop() {
            self.queued[r] = false;
            if self.work > Self::WORK_CAP {
                self.queue.clear();
                return true; // budget spent: stop tightening (never a wrong verdict)
            }
            let row = std::mem::take(&mut self.rows[r]);
            self.work += row.len();
            let (mut mn, mut mx) = (0.0f64, 0.0f64);
            let (mut mn_inf, mut mx_inf) = (0usize, 0usize);
            for &(j, a) in &row {
                let (lo, hi) = (self.l[j], self.u[j]);
                let (cmin, cmax) = if a > 0.0 {
                    (a * lo, a * hi)
                } else {
                    (a * hi, a * lo)
                };
                if !cmin.is_finite() || cmin.abs() >= INF {
                    mn_inf += 1
                } else {
                    mn += cmin
                }
                if !cmax.is_finite() || cmax.abs() >= INF {
                    mx_inf += 1
                } else {
                    mx += cmax
                }
            }
            let br = self.b[r];
            let scale = 1e-6 * (1.0 + br.abs());
            if (mn_inf == 0 && mn > br + scale) || (mx_inf == 0 && mx < br - scale) {
                self.rows[r] = row;
                return false;
            }
            let mut changed: Vec<usize> = Vec::new();
            for &(k, a) in &row {
                let (lo, hi) = (self.l[k], self.u[k]);
                let (cmin, cmax) = if a > 0.0 {
                    (a * lo, a * hi)
                } else {
                    (a * hi, a * lo)
                };
                let cmin_inf = !cmin.is_finite() || cmin.abs() >= INF;
                let cmax_inf = !cmax.is_finite() || cmax.abs() >= INF;
                // rest = sum over the others: [rest_min, rest_max].
                let rest_min = if mn_inf - usize::from(cmin_inf) > 0 {
                    f64::NEG_INFINITY
                } else {
                    mn - if cmin_inf { 0.0 } else { cmin }
                };
                let rest_max = if mx_inf - usize::from(cmax_inf) > 0 {
                    f64::INFINITY
                } else {
                    mx - if cmax_inf { 0.0 } else { cmax }
                };
                // a x_k = br - rest  ->  a x_k in [br - rest_max, br - rest_min].
                let (vlo, vhi) = (br - rest_max, br - rest_min);
                let (mut nlo, mut nhi) = if a > 0.0 {
                    (vlo / a, vhi / a)
                } else {
                    (vhi / a, vlo / a)
                };
                if self.is_int[k] {
                    if nlo.is_finite() {
                        nlo = (nlo - 1e-6).ceil();
                    }
                    if nhi.is_finite() {
                        nhi = (nhi + 1e-6).floor();
                    }
                }
                let mut hit = false;
                let eps = 1e-7 * (1.0 + lo.abs().min(1e9));
                let cont_gain = if self.is_int[k] {
                    0.0
                } else {
                    // min/max, not clamp: clamp would propagate a NaN width.
                    #[allow(clippy::manual_clamp)]
                    let w = (hi - lo).min(1e9).max(1e-9);
                    1e-3 * w
                };
                if nlo.is_finite() && nlo > lo + eps + cont_gain {
                    self.l[k] = nlo;
                    hit = true;
                }
                let eps = 1e-7 * (1.0 + hi.abs().min(1e9));
                if nhi.is_finite() && nhi < hi - eps - cont_gain {
                    self.u[k] = nhi;
                    hit = true;
                }
                if hit {
                    if self.l[k] > self.u[k] + 1e-6 * (1.0 + self.u[k].abs()) {
                        self.rows[r] = row;
                        return false;
                    }
                    if self.l[k] > self.u[k] {
                        let m = 0.5 * (self.l[k] + self.u[k]);
                        self.l[k] = m;
                        self.u[k] = m;
                    }
                    changed.push(k);
                }
            }
            self.rows[r] = row;
            for k in changed {
                self.push_col(k);
            }
        }
        true
    }
}

/// The exact-row FBBT, for the primal heuristics (sub-MIP, randomized rounding, the
/// dive repair). Their propagation only chooses which candidates to try, and every
/// candidate is verified, so it is not a proof and needs no confirmation under
/// `DISCOPT_MILP_TOL_ROBUST`.
#[allow(clippy::too_many_arguments)]
fn fbbt_rows_exact(
    csc: &SparseCols,
    m: usize,
    n: usize,
    l: &[f64],
    u: &[f64],
    b: &[f64],
    is_int: &[bool],
    tol: f64,
) -> crate::lp::simplex::presolve::PresolveResult {
    tighten_bounds_csc_relaxed(csc, m, n, l, u, b, is_int, tol, None, None)
}

/// [`fbbt_rows`] plus an extra (never relaxed) row, e.g. the objective cutoff.
#[allow(clippy::too_many_arguments)]
fn fbbt_rows_with_row(
    csc: &SparseCols,
    m: usize,
    n: usize,
    l: &[f64],
    u: &[f64],
    b: &[f64],
    is_int: &[bool],
    tol: f64,
    extra: Option<(&[f64], f64)>,
) -> crate::lp::simplex::presolve::PresolveResult {
    let exact = tighten_bounds_csc_relaxed(csc, m, n, l, u, b, is_int, tol, None, extra);
    if !exact.infeasible || !tol_robust_enabled() {
        return exact;
    }
    // An emptiness verdict is confirmed over the rows relaxed by their acceptance
    // tolerance; a box only the exact rows empty keeps the relaxed result (never a
    // fathom). Tightening of a non-empty box stays exact, so away from near-empty
    // boxes the flag changes nothing (measured: relaxing every propagation cost
    // `enlight8` and `nexp-50-20-1-1` every incumbent in the flag's first panel).
    crate::profile::incr(crate::profile::Ctr::TolRobustFbbtConfirm);
    let eps = row_tolerances(csc, m, n, b, l, u);
    let relaxed = tighten_bounds_csc_relaxed(csc, m, n, l, u, b, is_int, tol, Some(&eps), extra);
    if !relaxed.infeasible {
        crate::profile::incr(crate::profile::Ctr::TolRobustFbbtRefused);
    }
    relaxed
}

/// Robust Farkas test in ORIGINAL units (`y` the ray mapped to the original rows):
/// some orientation of `y` proves the box empty even with every row relaxed by `eps`,
/// i.e. `g(±y) - sum_i |y_i| eps_i` exceeds the same margin as
/// [`farkas_safe_bound_csc`].
#[allow(clippy::too_many_arguments)]
fn farkas_robust_csc(
    y: &[f64],
    csc: &SparseCols,
    b: &[f64],
    eps: &[f64],
    l: &[f64],
    u: &[f64],
    m: usize,
    n: usize,
) -> bool {
    if y.len() != m || m == 0 {
        return false;
    }
    let slack: f64 = y.iter().zip(eps).map(|(yi, e)| yi.abs() * e).sum();
    let one = |sgn: f64| -> bool {
        let ynorm = y.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let rc_tol = 1e-7 * ynorm.max(1.0);
        let mut g = 0.0f64;
        let mut scale = 0.0f64;
        for i in 0..m {
            let t = sgn * b[i] * y[i];
            g += t;
            scale = scale.max(t.abs());
        }
        for j in 0..n {
            let mut rc = -sgn * csc.dot(j, y);
            if rc.abs() <= rc_tol {
                rc = 0.0;
            }
            let term = if rc > 0.0 {
                if l[j] <= -INF {
                    return false;
                }
                rc * l[j]
            } else if rc < 0.0 {
                if u[j] >= INF {
                    return false;
                }
                rc * u[j]
            } else {
                0.0
            };
            g += term;
            scale = scale.max(term.abs());
        }
        g - slack > 1e-9 * scale.max(1.0)
    };
    one(1.0) || one(-1.0)
}

/// HiGHS `mip_lp_age_limit` (`HighsOptions.h:1176-1180`): a folded row whose slack has
/// been basic for more than this many batches is deleted.
const CUT_LP_AGE_LIMIT: u32 = 10;
/// Deletion runs every `max(agelimit/2, 2)` epochs (`HighsLpRelaxation.cpp:639-646`).
const CUT_LP_DELETE_EVERY: usize = 5;
/// A new pool cut starts at `agelim - 5` (`HighsCutPool.cpp:609`).
const CUT_LP_POOL_NEW_AGE_HEADROOM: u32 = 5;
/// HiGHS parallelism limit within one selection (`HighsCutPool.cpp:400`).
const CUT_LP_MAX_PARALLEL: f64 = 0.1;
/// HiGHS `dual_feasibility_tolerance` default (1e-7): a folded row is active at a node
/// optimum only when its dual exceeds it (`HighsLpRelaxation.cpp:660-673`).
const CUT_LP_DUAL_TOL: f64 = 1e-7;
/// HiGHS initial `minScoreFactor` (`HighsCutPool.h:97`).
const CUT_LP_MIN_SCORE_FACTOR0: f64 = 0.9;

/// HiGHS's pool score of a `coeffs·x ≥ rhs` cut at `x` over the box `[l, u]`
/// (`HighsCutPool.cpp:315-342`): `viol / (numActiveNzs · ‖a_active‖)`, where an entry
/// is active unless its column sits at the bound that maximizes the cut's activity
/// (HiGHS writes cuts as `a·x ≤ b`; ours is the negation). `None` when the cut is not
/// violated by more than `feastol`.
fn cut_pool_score(cut: &GomoryCut, x: &[f64], l: &[f64], u: &[f64], feastol: f64) -> Option<f64> {
    let mut act = 0.0;
    for (j, &a) in cut.coeffs.iter().enumerate() {
        if a != 0.0 {
            act += a * x[j];
        }
    }
    let viol = cut.rhs - act;
    if viol <= feastol {
        return None;
    }
    let mut norm2 = 0.0;
    let mut active = 0usize;
    for (j, &a) in cut.coeffs.iter().enumerate() {
        // `a > 0`: activity rises with x_j, the max is at u_j; active unless x_j = u_j.
        let at_max = if a > 0.0 {
            x[j] >= u[j] - feastol
        } else if a < 0.0 {
            x[j] <= l[j] + feastol
        } else {
            continue;
        };
        if !at_max {
            norm2 += a * a;
            active += 1;
        }
    }
    if active == 0 {
        // Every entry at its activity-maximizing bound and still violated: the box
        // cannot satisfy the cut. Rank it first.
        return Some(f64::MAX);
    }
    Some(viol / (active as f64 * norm2.sqrt()))
}

/// Cosine of the angle between two cuts' coefficient vectors.
fn cut_parallelism(a: &GomoryCut, b: &GomoryCut) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    let n = a.coeffs.len().max(b.coeffs.len());
    for j in 0..n {
        let x = a.coeffs.get(j).copied().unwrap_or(0.0);
        let y = b.coeffs.get(j).copied().unwrap_or(0.0);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// HiGHS's pool selection (`HighsCutPool.cpp:347-418`): sort `(score, index)` by score,
/// keep those at or above `min_factor · best_observed` with HiGHS's adaptation of
/// `min_factor`, then drop a cut whose parallelism with an already-selected one exceeds
/// [`CUT_LP_MAX_PARALLEL`]. Returns the selected pool indices. Pure, so the rule is
/// asserted directly.
fn cut_lp_select(
    mut cands: Vec<(f64, usize)>,
    pool: &[GomoryCut],
    extra: &[&GomoryCut],
    best_observed: &mut f64,
    min_factor: &mut f64,
) -> Vec<usize> {
    // Index `k < pool.len()` names a pool cut; `pool.len() + i` names `extra[i]` (a
    // relaxed folded row, `DISCOPT_MILP_CUT_LP_READMIT`).
    let get = |k: usize| {
        if k < pool.len() {
            &pool[k]
        } else {
            extra[k - pool.len()]
        }
    };
    if cands.is_empty() {
        return Vec::new();
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    *best_observed = best_observed.max(cands[0].0);
    let min_score = *min_factor * *best_observed;
    let mut num = cands.iter().take_while(|c| c.0 >= min_score).count();
    let lower = cands.len() / 20;
    let upper = cands.len() - 1;
    if num <= lower {
        num = (cands.len() / 2).max(1);
        *min_factor = cands[num - 1].0 / *best_observed;
    } else if num > upper {
        *min_factor = cands[upper].0 / *best_observed;
    }
    cands.truncate(num);
    let mut sel: Vec<usize> = Vec::new();
    for &(_, k) in &cands {
        if sel
            .iter()
            .any(|&s| cut_parallelism(get(s), get(k)) > CUT_LP_MAX_PARALLEL)
        {
            continue;
        }
        sel.push(k);
    }
    sel
}

/// Rewrite a cut over the working columns after cut rows are deleted: each deleted
/// row is `a_r·x - s_r = rhs_r` with slack column `s_r`, so a term `γ·s_r` is replaced
/// by `γ·(a_r·x - rhs_r)` (an identity on the row, so the cut stays valid), then the
/// deleted columns are compacted out by `col_map`. `rows` holds `(s_r, a_r)` sorted by
/// `s_r` ascending; substitution runs from the highest slack down, since `a_r` only
/// touches columns below `s_r`.
fn substitute_deleted_slacks(cut: &mut GomoryCut, rows: &[(usize, &GomoryCut)], col_map: &[usize]) {
    for &(s, row) in rows.iter().rev() {
        let g = cut.coeffs.get(s).copied().unwrap_or(0.0);
        if g == 0.0 {
            continue;
        }
        if cut.coeffs.len() < row.coeffs.len() {
            cut.coeffs.resize(row.coeffs.len(), 0.0);
        }
        for (j, &v) in row.coeffs.iter().enumerate() {
            if v != 0.0 {
                cut.coeffs[j] += g * v;
            }
        }
        cut.rhs += g * row.rhs;
        cut.coeffs[s] = 0.0;
    }
    let mut out = Vec::with_capacity(cut.coeffs.len());
    for (j, &v) in cut.coeffs.iter().enumerate() {
        let nj = col_map[j];
        if nj != usize::MAX {
            debug_assert_eq!(nj, out.len());
            out.push(v);
        } else {
            debug_assert!(v == 0.0, "deleted column {j} left in a cut");
        }
    }
    cut.coeffs = out;
}

/// Remap a stored basis after columns are deleted (`col_map[j] = usize::MAX` for a
/// deleted column). `None` when a deleted column is nonbasic in it (the basis would
/// not span the remaining rows). Columns past the basis length are implicitly basic
/// slacks (`extend_basis`), so they need no entry.
fn remap_basis_after_delete(b: &Basis, col_map: &[usize]) -> Option<Basis> {
    let mut col_status = Vec::with_capacity(b.col_status.len());
    for (j, &st) in b.col_status.iter().enumerate() {
        if col_map[j] == usize::MAX {
            if st != BASIC {
                return None;
            }
        } else {
            col_status.push(st);
        }
    }
    let basic_vars = b
        .basic_vars
        .iter()
        .filter_map(|&j| {
            let nj = col_map[j];
            (nj != usize::MAX).then_some(nj)
        })
        .collect();
    Some(Basis {
        basic_vars,
        col_status,
    })
}

/// The working LP after [`delete_cut_rows`].
struct CutRowDeletion {
    csc: SparseCols,
    b: Vec<f64>,
    /// Old column -> new column (`usize::MAX` = deleted).
    col_map: Vec<usize>,
    /// The deleted rows `(slack column, cut)` over the OLD columns, sorted by slack
    /// column, for [`substitute_deleted_slacks`] on cuts held outside the matrix.
    subs: Vec<(usize, GomoryCut)>,
}

/// Delete the folded cut rows `gone` from the working LP (`DISCOPT_MILP_CUT_LP`).
///
/// Each folded row is `a_r·x - s_r = rhs_r`. Deleting it drops row `r` and its slack
/// column `s_r`; a kept folded row whose cut uses `s_r` is rewritten by substituting
/// `s_r = a_r·x - rhs_r` (an exact identity on the deleted row) and rebuilt from its
/// cut. The caller guarantees every row with a nonzero in a deleted slack column is a
/// folded row (`gone` or `kept`); this is asserted. On return every cut in `gone` and
/// `kept` is over the new columns and every `kept` row/col index is remapped.
///
/// Bases: substituting a deleted row whose slack is basic is a pivot on that slack, so
/// a basis with every deleted slack basic stays a basis of the new LP once those
/// slacks are dropped ([`remap_basis_after_delete`]).
fn delete_cut_rows(
    sp: &SparseCols,
    m: usize,
    n: usize,
    b: &[f64],
    gone: &mut [CutLpRow],
    kept: &mut [CutLpRow],
) -> CutRowDeletion {
    gone.sort_by_key(|r| r.col);
    let del_cols: Vec<usize> = gone.iter().map(|r| r.col).collect();
    let mut del_rows: Vec<usize> = gone.iter().map(|r| r.row).collect();
    del_rows.sort_unstable();
    let mut col_map = vec![usize::MAX; n];
    let mut next = 0;
    for (j, slot) in col_map.iter_mut().enumerate() {
        if del_cols.binary_search(&j).is_err() {
            *slot = next;
            next += 1;
        }
    }
    let mut row_map = vec![usize::MAX; m];
    let mut next = 0;
    for (r, slot) in row_map.iter_mut().enumerate() {
        if del_rows.binary_search(&r).is_err() {
            *slot = next;
            next += 1;
        }
    }
    let (n_new, m_new) = (n - del_cols.len(), m - del_rows.len());
    let subs: Vec<(usize, GomoryCut)> = gone.iter().map(|r| (r.col, r.cut.clone())).collect();
    let subs_ref: Vec<(usize, &GomoryCut)> = subs.iter().map(|(c, k)| (*c, k)).collect();
    for r in gone.iter_mut() {
        substitute_deleted_slacks(&mut r.cut, &subs_ref, &col_map);
    }
    let kept_rows: HashSet<usize> = kept.iter().map(|r| r.row).collect();
    let (cp, ri, vals) = sp.raw();
    for &j in &del_cols {
        for &r in &ri[cp[j]..cp[j + 1]] {
            assert!(
                kept_rows.contains(&r) || del_rows.binary_search(&r).is_ok(),
                "deleted slack column {j} is used by row {r}, which is not a folded cut row"
            );
        }
    }
    // Triplets (col, row, val) of the new matrix: every untouched entry, then the
    // kept folded rows rebuilt from their substituted cuts.
    let mut trip: Vec<(usize, usize, f64)> = Vec::with_capacity(vals.len());
    for j in 0..n {
        let nj = col_map[j];
        if nj == usize::MAX {
            continue;
        }
        for idx in cp[j]..cp[j + 1] {
            let r = ri[idx];
            if row_map[r] == usize::MAX || kept_rows.contains(&r) {
                continue;
            }
            trip.push((nj, row_map[r], vals[idx]));
        }
    }
    let mut b_new: Vec<f64> = (0..m)
        .filter(|&r| row_map[r] != usize::MAX)
        .map(|r| b[r])
        .collect();
    for r in kept.iter_mut() {
        substitute_deleted_slacks(&mut r.cut, &subs_ref, &col_map);
        r.row = row_map[r.row];
        r.col = col_map[r.col];
        for (j, &v) in r.cut.coeffs.iter().enumerate() {
            if v != 0.0 {
                trip.push((j, r.row, v));
            }
        }
        trip.push((r.col, r.row, -1.0));
        b_new[r.row] = r.cut.rhs;
    }
    trip.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut ncp = vec![0usize; n_new + 1];
    let mut nri = Vec::with_capacity(trip.len());
    let mut nv = Vec::with_capacity(trip.len());
    for &(j, r, v) in &trip {
        ncp[j + 1] += 1;
        nri.push(r);
        nv.push(v);
    }
    for j in 0..n_new {
        ncp[j + 1] += ncp[j];
    }
    debug_assert_eq!(b_new.len(), m_new);
    CutRowDeletion {
        csc: SparseCols::from_csc(ncp, nri, nv),
        b: b_new,
        col_map,
        subs,
    }
}

/// D2 W1 (`DISCOPT_MILP_SB_ARMED`, graduated default ON 2026-11-07 bundled with
/// `DISCOPT_MILP_CUT_LP`; `=0` opts out): run strong-branch probes through
/// [`PreparedDual::reoptimize_armed`] (the degeneracy-armed warm path every other warm
/// LP takes) instead of the bare [`PreparedDual::reoptimize`]. Only the pivot path
/// changes; every probe is still verified on the original data. Evidence: on `ex1266`
/// with `DISCOPT_MILP_CUT_LP` the probes ran 21,856 Bland pivots against 21
/// perturbation attempts and the 2.45 s native-MILP slice reached 15 nodes (419 OFF);
/// HiGHS probes go through its ordinary `resolveLp` (`HighsSearch.cpp:575`).
fn sb_armed_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_SB_ARMED").unwrap_or_default();
        parse_sb_armed(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The parse table behind [`sb_armed_enabled`]; garbage is refused, not defaulted.
fn parse_sb_armed(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" => Ok(false),
        "" | "1" | "true" | "yes" => Ok(true),
        other => Err(format!(
            "DISCOPT_MILP_SB_ARMED={other:?} is not recognized (expected 1/true/yes or \
             0/false/no). Refusing rather than silently picking an arm."
        )),
    }
}

/// The parse table behind `DISCOPT_MILP_NODE_GMI_LAZY`; garbage is refused, not defaulted.
fn parse_node_gmi_lazy(raw: &str) -> bool {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" => false,
        "" | "1" | "true" | "yes" => true,
        other => panic!(
            "DISCOPT_MILP_NODE_GMI_LAZY={other:?} is not recognized (expected 1/true/yes \
                 or 0/false/no). Refusing rather than silently picking an arm."
        ),
    }
}

/// The parse table behind `DISCOPT_MILP_ROOT_FULL_BASIS`; garbage is refused, not defaulted.
fn parse_root_full_basis(raw: &str) -> bool {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "no" => false,
        "1" | "true" | "yes" => true,
        other => panic!(
            "DISCOPT_MILP_ROOT_FULL_BASIS={other:?} is not recognized (expected 1/true/yes \
                 or 0/false/no). Refusing rather than silently picking an arm."
        ),
    }
}

fn node_gmi_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_NODE_GMI").unwrap_or_default();
        parse_node_gmi(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The parse table behind [`node_gmi_enabled`]; garbage is refused, not defaulted.
fn parse_node_gmi(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" => Ok(false),
        "" | "1" | "true" | "yes" => Ok(true),
        other => Err(format!(
            "DISCOPT_MILP_NODE_GMI={other:?} is not recognized (expected 1/true/yes or \
             0/false/no). Refusing rather than silently picking an arm."
        )),
    }
}

/// `DISCOPT_MILP_NODE_GMI_LAZY` (highs-parity D3), read once. Default OFF; garbage is
/// refused. ON extends [`node_gmi_enabled`] to drivers with a lazy separator: the
/// convex-route OA / LP-NLP-BB master, which P5.1 measured losing 5/94 route and 10/47
/// syn/rsyn certifications against HiGHS. **Default ON** with the D3 master flip (owner,
/// 2026-11-07); `=0` opts out.
fn node_gmi_lazy_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_NODE_GMI_LAZY").unwrap_or_default();
        parse_node_gmi_lazy(&raw)
    })
}

/// Best-bound nodes per batch that run node-local Gomory rounds.
const NODE_GMI_PER_BATCH: usize = 8;
/// Separation rounds per node (SCIP's in-tree `gomory/maxrounds` is 5).
const NODE_GMI_ROUNDS: usize = 3;
/// Cuts kept per round after selection.
const NODE_GMI_MAX_CUTS: usize = 20;

/// Whether the root cut loop's LPs expel zero-valued basic artificials, read once from
/// `DISCOPT_MILP_ROOT_FULL_BASIS` (highs-parity D2). Default OFF; garbage is refused.
///
/// On the shipped pure-MILP route, equality rows reach the driver without slack columns.
/// The cold root solve then leaves a zero-valued artificial in the basis, so the basis
/// is SHORT, and GMI separation declines it (`SepGomoryShortBasis`). The root cut loop
/// separates nothing and stops after one round. Measured with `p44_root_gap.py --profile`:
/// `fiber` and `beavma` both do 1 round with 1 short-basis refusal and 0 cuts.
///
/// | row | route root gap | direct-driver root gap (equalities as inequality pairs, full basis) |
/// |---|---|---|
/// | `fiber` | 61.6 % | 8.7 % |
/// | `beavma` | 58.7 % | 19.7 % |
///
/// ON solves the root-loop LPs with [`SimplexOptions::expel_zero_artificials`], which
/// drives those artificials out by degenerate pivots. The vertex, objective and duals
/// are unchanged, and the basis is full in real columns. This is the clean form of the
/// reverted `DISCOPT_MILP_ROOT_GMI_REPAIR`, which completed the basis with unit columns
/// and produced dense cuts. Bound-changing (different root cuts), so default OFF pending
/// its panel.
fn root_full_basis_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_ROOT_FULL_BASIS").unwrap_or_default();
        parse_root_full_basis(&raw)
    })
}

/// Global GMI pool (`DISCOPT_MILP_NODE_GMI`): most cuts kept, batches a cut may go
/// unused before it ages out, and pool cuts appended per node.
const NODE_GMI_POOL_CAP: usize = 2000;
const NODE_GMI_POOL_AGE: u32 = 30;
const NODE_GMI_POOL_PER_NODE: usize = 20;

/// D2 W1 (`DISCOPT_MILP_CUT_LP`): a pool cut folded into the shared working LP.
struct CutLpRow {
    /// Its row in the working matrix, and its surplus slack column (`a·x - s = rhs`).
    row: usize,
    col: usize,
    /// Node LP solves (in batch order) since one last had the slack nonbasic.
    age: u32,
    /// The cut over the working columns below `col`.
    cut: GomoryCut,
    /// Lazily deleted: aged out while a stored frontier basis still had the slack
    /// nonbasic, so the slack was freed (`(-inf, inf)`, the row no longer binds) and
    /// the row waits for physical deletion.
    relaxed: bool,
}

/// What [`node_local_gmi_bound`] proved at one node.
struct LocalGmi {
    /// Best NS-verified bound over the node box with the appended rows (no `obj_const`).
    bound: Option<f64>,
    /// Pivots spent.
    pivots: usize,
    /// New globally valid cuts separated at this node, for the shared pool (over the
    /// working columns, length `ctx.n_w`).
    new_cuts: Vec<GomoryCut>,
}

/// One node-local step: append `add` to the local LP, warm re-solve from `basis`
/// extended, NS-verify over the augmented matrix. `None` = the solve or its
/// verification failed; `Some(improved)` otherwise.
struct LocalLp {
    csc: SparseCols,
    b: Vec<f64>,
    c: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    is_int: Vec<bool>,
    m: usize,
    n: usize,
    x: Vec<f64>,
    /// Row duals of the last optimal solve (the HiGHS path separator reads them).
    y: Vec<f64>,
    basis: Basis,
    best: Option<f64>,
    pivots: usize,
    /// When the NS verification abstains on an optimal LP, keep its point for
    /// separation instead of abandoning the node's rounds (the HiGHS node-separation
    /// arm under `DISCOPT_HIGHS_SEPA_CUTOFF_BOX`; see [`LocalLp::step`]). Measured on
    /// `gsvm2rl3` (2,000 nodes) with the root's cuts seeded into the search's pool: NS
    /// abstained on 22 of 22 local solves (free columns with a dual residual), 20 of
    /// them the inherited-pool solve that precedes separation, so 5 node rounds ran.
    keep_unverified: bool,
}

impl LocalLp {
    fn step(&mut self, add: &[GomoryCut], simplex: &SimplexOptions) -> Option<bool> {
        let t_aug = crate::profile::Timer::new(crate::profile::Phase::NodeGmiAugment);
        let (nc, nm, nn) = augment_csc_with_cuts(
            &self.csc,
            &mut self.b,
            &mut self.c,
            &mut self.l,
            &mut self.u,
            &mut self.is_int,
            self.m,
            self.n,
            add,
        );
        self.csc = nc;
        self.m = nm;
        self.n = nn;
        let start = extend_basis(self.basis.clone(), self.n);
        let lp = LpView {
            a: &[],
            m: self.m,
            n: self.n,
            c: &self.c,
            l: &self.l,
            u: &self.u,
        };
        drop(t_aug);
        let t_lp = crate::profile::Timer::new(crate::profile::Phase::NodeGmiLp);
        let sol = solve_lp_warm_scaled_csc(&lp, &self.b, &start, simplex, &self.csc);
        drop(t_lp);
        self.pivots += sol.iters;
        if sol.status != LpStatus::Optimal {
            crate::profile::incr(crate::profile::Ctr::NodeGmiLpFail);
            return None;
        }
        let (cp, ri, vals) = self.csc.raw();
        let t_ns = crate::profile::Timer::new(crate::profile::Phase::NodeGmiNs);
        let ns = ns_safe_bound_csc(
            &sol.dual, &self.c, cp, ri, vals, self.m, self.n, &self.b, &self.l, &self.u,
        );
        drop(t_ns);
        let Some(g) = ns else {
            crate::profile::incr(crate::profile::Ctr::NodeGmiNsAbstain);
            if self.keep_unverified {
                // The LP is optimal; only its bound is unproven (NS abstains on a free
                // column with a dual residual). Its point, duals and basis still serve
                // separation, whose cuts never read the bound: adopt them, record no
                // bound, and report no improvement (the caller stops after this round).
                crate::profile::incr(crate::profile::Ctr::NodeGmiNsAbstainKept);
                self.x = sol.x;
                self.y = sol.dual;
                self.basis = sol.basis;
                return Some(false);
            }
            return None;
        };
        let g = g.min(sol.obj);
        let prev = self.best.unwrap_or(f64::NEG_INFINITY);
        if g > prev {
            self.best = Some(g);
        }
        self.x = sol.x;
        self.y = sol.dual;
        self.basis = sol.basis;
        Some(g > prev + 1e-9 * prev.abs().max(1.0))
    }
}

/// Node-local LP with global-pool rows (`DISCOPT_MILP_NODE_GMI`).
///
/// 1. Re-solve the node LP with `pool_rows` appended: the pool cuts the node's point
///    violates. Each is globally valid.
/// 2. When `rounds > 0`, separate up to `rounds` rounds of **globally valid** GMI
///    ([`crate::lp::gomory::separate_gomory_cols_global`]: the node's tableau,
///    complemented at the global bounds), append and re-solve. The cuts go to the pool.
///
/// Every solve is warm from the node's plain optimal basis extended over the new rows,
/// and every bound is NS-verified over the augmented matrix. The shared LP is never
/// touched; the pool is updated by the caller between batches.
#[allow(clippy::too_many_arguments)]
fn node_local_gmi_bound(
    ctx: &NodeCtx<'_>,
    full_l: &[f64],
    full_u: &[f64],
    x0: &[f64],
    y0: &[f64],
    basis0: &Basis,
    pool_rows: &[GomoryCut],
    rounds: usize,
    seed: i64,
    incumbent: Option<f64>,
) -> LocalGmi {
    let tol = ctx.opts.simplex.tol;
    let mut lp = LocalLp {
        csc: ctx.csc_rc.clone(),
        b: ctx.b_w.to_vec(),
        c: ctx.c_w.to_vec(),
        l: full_l.to_vec(),
        u: full_u.to_vec(),
        is_int: ctx.is_int_full.to_vec(),
        m: ctx.m_w,
        n: ctx.n_w,
        x: x0.to_vec(),
        y: y0.to_vec(),
        basis: basis0.clone(),
        best: None,
        pivots: 0,
        keep_unverified: ctx.highs_node.is_some() && highs_sepa_cutoff_box(),
    };
    let mut new_cuts: Vec<GomoryCut> = Vec::new();
    if !pool_rows.is_empty() {
        crate::profile::incr(crate::profile::Ctr::NodeGmiInheritSolves);
        if lp.step(pool_rows, ctx.simplex).is_none() {
            return LocalGmi {
                bound: lp.best,
                pivots: lp.pivots,
                new_cuts,
            };
        }
    }
    for _ in 0..rounds {
        if ctx.deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            break;
        }
        // Global bounds over the augmented columns: the working columns' own, and the
        // appended rows' slacks at [0, inf) (a cut touching one is refused anyway).
        let mut gl = ctx.l_w.to_vec();
        let mut gu = ctx.u_w.to_vec();
        gl.resize(lp.n, 0.0);
        gu.resize(lp.n, INF);
        let t_sep = crate::profile::Timer::new(crate::profile::Phase::NodeGmiSep);
        let sel = if let Some(h) = ctx.highs_node.as_ref() {
            // Gap plan §12.23: HiGHS's tableau and path separators over the global
            // box (`gl`/`gu`, slacks included), selected by a fresh ported pool; with
            // `DISCOPT_HIGHS_SEPA_CUTOFF_BOX` that box carries the objective cutoff, as
            // HiGHS's global domain does.
            if highs_sepa_cutoff_box() {
                if let Some((cl, cu)) = sepa_cutoff_box(
                    &lp.csc,
                    lp.m,
                    lp.n,
                    &gl,
                    &gu,
                    &lp.b,
                    &lp.is_int,
                    &lp.c,
                    incumbent,
                    ctx.obj_const,
                    tol,
                ) {
                    gl = cl;
                    gu = cu;
                }
            }
            let cuts = crate::lp::highs_cutgen::bridge::separate_node(
                &crate::lp::highs_cutgen::bridge::StdFormRound {
                    csc: &lp.csc,
                    m: lp.m,
                    n: lp.n,
                    ns: ctx.ns,
                    b: &lp.b,
                    l: &gl,
                    u: &gu,
                    is_int: &lp.is_int,
                    x: &lp.x,
                    y: &lp.y,
                    basic_vars: &lp.basis.basic_vars,
                    deadline: ctx.deadline,
                    open_nodes: None,
                    col_dual: None,
                },
                &crate::lp::highs_cutgen::bridge::NodeSepa {
                    node_l: &lp.l[..ctx.ns],
                    node_u: &lp.u[..ctx.ns],
                    model_rows: h.model_rows,
                    model_nnz: h.model_nnz,
                    vbounds: h.vbounds,
                    seed: seed + lp.pivots as i64,
                    top_level: h.top_level,
                    max_cuts: NODE_GMI_MAX_CUTS,
                },
            );
            drop(t_sep);
            crate::profile::incr_by(crate::profile::Ctr::NodeGmiRaw, cuts.len() as u64);
            let mut out: Vec<GomoryCut> = cuts
                .into_iter()
                .map(|mut k| {
                    k.coeffs.resize(ctx.n_w, 0.0);
                    k
                })
                .collect();
            if h.add_gmi {
                let gmi = crate::lp::gomory::separate_gomory_cols_global(
                    &lp.csc, lp.m, lp.n, &lp.l, &lp.u, &gl, &gu, ctx.n_w, &lp.b, &lp.basis,
                    &lp.is_int, tol, 1e7,
                );
                crate::profile::incr_by(crate::profile::Ctr::NodeGmiRaw, gmi.len() as u64);
                out.extend(select_cuts(
                    gmi,
                    &lp.x[..ctx.n_w],
                    NODE_GMI_MAX_CUTS,
                    CUT_MIN_EFFICACY,
                    CUT_MAX_PARALLEL,
                ));
            }
            out
        } else {
            let cuts = crate::lp::gomory::separate_gomory_cols_global(
                &lp.csc, lp.m, lp.n, &lp.l, &lp.u, &gl, &gu, ctx.n_w, &lp.b, &lp.basis, &lp.is_int,
                tol, 1e7,
            );
            drop(t_sep);
            crate::profile::incr_by(crate::profile::Ctr::NodeGmiRaw, cuts.len() as u64);
            // The cuts are truncated to the working columns; select on the point there.
            select_cuts(
                cuts,
                &lp.x[..ctx.n_w],
                NODE_GMI_MAX_CUTS,
                CUT_MIN_EFFICACY,
                CUT_MAX_PARALLEL,
            )
        };
        if sel.is_empty() {
            break;
        }
        crate::profile::incr_by(crate::profile::Ctr::NodeGmiCuts, sel.len() as u64);
        let padded: Vec<GomoryCut> = sel
            .iter()
            .map(|k| {
                let mut coeffs = k.coeffs.clone();
                coeffs.resize(lp.n, 0.0);
                GomoryCut { coeffs, rhs: k.rhs }
            })
            .collect();
        let r = lp.step(&padded, ctx.simplex);
        new_cuts.extend(sel);
        if r != Some(true) {
            break;
        }
    }
    LocalGmi {
        bound: lp.best,
        pivots: lp.pivots,
        new_cuts,
    }
}

/// Share of the search's LP pivots (node LPs + strong branching) the improving dive may
/// spend: a batch is granted a dive only while the dives' pivots so far are at most this
/// fraction of the tree's. HiGHS budgets its heuristics the same way, as a share of LP
/// iterations (`mip_heuristic_effort`). Without a cap the entry run showed throughput
/// collapse where dives are long and rarely useful (`gesa2`: 10,975 -> 2,431 nodes at
/// 20 s, stride 1).
const IMPROVE_DIVE_EFFORT: f64 = 0.1;

/// Does this batch get an improving dive? Pure, so the schedule is asserted directly.
fn improve_dive_batch_eligible(
    stride: usize,
    batch_index: usize,
    has_incumbent: bool,
    dive_iters: usize,
    lp_iters: usize,
) -> bool {
    stride > 0
        && has_incumbent
        && batch_index % stride == 0
        && dive_iters as f64 <= IMPROVE_DIVE_EFFORT * lp_iters as f64
}

/// Does this batch get a continuous-repair dive away from the root?
///
/// Pure so the schedule can be asserted directly rather than inferred from a
/// solve's node count (CLAUDE.md §6). Four independent gates, all of which must
/// hold:
///
/// * `stride > 0` — the feature is on at all. `0` is the legacy root-only dive,
///   under which this function is `false` for every batch and the driver is
///   byte-identical to the version before the schedule existed.
/// * `!has_incumbent` — the tree holds nothing to prune against, so every node in
///   the batch is doing bound-free work. Once any incumbent lands, the ordinary
///   search (warm starts, cuts, reduced-cost fixing) is strictly the better use of
///   the budget and the schedule switches itself off.
/// * `nonroot_dives < DIVE_NO_INCUMBENT_CAP` — a model the dive can never repair
///   cannot turn it into a per-node tax.
/// * `batch_index % stride == 0` — spread the budget over batches instead of
///   spending it all in the first few.
fn dive_batch_eligible(
    stride: usize,
    batch_index: usize,
    has_incumbent: bool,
    nonroot_dives: usize,
) -> bool {
    stride > 0
        && !has_incumbent
        && nonroot_dives < DIVE_NO_INCUMBENT_CAP
        && batch_index % stride == 0
}

/// Whether the tree's gap meets EITHER configured tolerance (#1315).
///
/// One predicate, used both to stop the search and to decide the reported
/// status, so the two can never disagree about whether the gap closed -- the
/// same discipline `solver._gap_values_converged` enforces on the Python tree.
/// Lineage of `ids` for the debugger (#2043). Every id came from this tree, so a
/// missing one is a bookkeeping bug, not an input to tolerate.
fn batch_lineage(tm: &TreeManager, ids: &[NodeId]) -> Vec<NodeLineage> {
    ids.iter()
        .map(|&id| {
            tm.node_lineage(id)
                .unwrap_or_else(|| panic!("debugger lineage: unknown node {id:?}"))
        })
        .collect()
}

fn gap_closed(tm: &TreeManager, opts: &MilpOptions) -> bool {
    let rel = if opts.rel_gap_max_abs {
        tm.gap_max_abs()
    } else {
        tm.gap()
    };
    rel <= opts.gap_tol || opts.abs_gap_tol.is_some_and(|t| tm.absolute_gap() <= t)
}

/// Options for the MILP driver.
#[derive(Clone)]
pub struct MilpOptions {
    /// Number of structural (model) variables; columns `[n_struct, n)` are slacks.
    pub n_struct: usize,
    /// Structural column indices that are integer-constrained.
    pub integer_cols: Vec<usize>,
    /// The subset of `integer_cols` that is integer only because presolve proved it
    /// (`Presolved::implied_int_cols`): continuous in the caller's problem. HiGHS's
    /// `integer_cols` / `integral_cols` split (`HighsMipSolverData.cpp:1013-1050`):
    /// branching, node integer feasibility, cuts, propagation, reduced-cost fixing and
    /// the objective lattice use all of `integer_cols`; the primal heuristics (rounding,
    /// RENS/RINS fixings, diving, snapping) and the integrality check of a heuristic's
    /// point use `integer_cols` minus these (`HighsPrimalHeuristics.cpp:44`), since a
    /// point with one of them fractional is feasible for the caller's problem. Empty
    /// (every integer column is a true integer) at every entry point but the presolved
    /// solve.
    pub implied_int_cols: Vec<usize>,
    /// Stop after this many consecutive queue installs whose estimate is at or above
    /// the cutoff (HiGHS `mip_max_stall_nodes`; 0 = no limit). Honoured by the HiGHS
    /// search; set for heuristic sub-MIPs ([`sub_solve_options`]).
    pub max_stall_nodes: usize,
    /// Stop after this many leaves (HiGHS `mip_max_leaves`; 0 = no limit). Honoured by
    /// the HiGHS search; set for heuristic sub-MIPs.
    pub max_leaves: usize,
    /// Stop, uncertified, once the search has spent this much deterministic work
    /// ([`sub_mip_work`]: LP iterations, nodes and exact arithmetic). `None` = no
    /// limit. Set for heuristic sub-MIPs ([`submip_work_budget`]), where a wall-clock
    /// share would make what a certifying parent finds depend on machine load.
    pub max_work: Option<u64>,
    /// Node-creation cap.
    pub max_nodes: usize,
    /// Open-frontier cap (#1874). `Some(k)`: the search stops, uncertified, once
    /// more than `k` nodes are open -- the memory guard the caller sizes from a
    /// byte budget, now that a node's vectors are freed when it leaves the
    /// frontier (`NodePool::release_storage`). `None` = no frontier cap.
    pub max_open_nodes: Option<usize>,
    /// Optional wall-time cap in seconds. `None` = unlimited. Checked at each
    /// batch boundary of the B&B search; on expiry the search stops and returns
    /// the incumbent with a valid (uncertified) dual bound — never a false
    /// "optimal". Keeps a single atomic MILP solve from overrunning a caller's
    /// `time_limit` (the McCormick LP relaxer node solve was the worst offender).
    pub time_limit_s: Option<f64>,
    /// Stall guard (#291, moved into the driver by D2 review R0): when `Some(s)`, the
    /// search stops (uncertified) at the first batch boundary after `s` seconds *only
    /// if it still has no incumbent*; with one it runs on to `time_limit_s`. The
    /// caller gets the same "stalled, no incumbent" exit it used to get from a
    /// `time_limit_s = s` run, and a run holding an incumbent keeps its tree, pool and
    /// pseudocosts instead of being restarted. `None` = no stall guard.
    pub stall_time_s: Option<f64>,
    /// When `time_limit_s` is reached with NO incumbent, move the deadline once to this
    /// many seconds (from the start) and keep searching (`DISCOPT_MILP_NO_STALL_TREE`,
    /// Python-MILP-tree retirement). Everything up to `time_limit_s` -- every budget
    /// sized from the deadline -- is exactly what it is without it; a node skipped at
    /// the deadline is re-queued (open, parent-inherited bound) rather than dropped while
    /// the extension is still possible. `None` = no extension.
    pub extend_no_incumbent_s: Option<f64>,
    /// Node selection rule (`Model.solve(strategy=...)`; Python-MILP-tree retirement
    /// step 3). `BestFirst` is the historical driver's rule and the default.
    pub selection: SelectionStrategy,
    /// Branching-variable rule (`Model.solve(branching_rule=...)`; Python-MILP-tree
    /// retirement step 4). `Reliability` is the historical rule and the default.
    pub branch_rule: crate::bnb::branching::BranchRule,
    /// Relative-gap denominator for the stopping test. `false` (the default):
    /// `max(|incumbent|, 1)` ([`TreeManager::gap`]). `true`: the Python MILP tree's
    /// `max(|incumbent|, |bound|, 1e-10)` ([`TreeManager::gap_max_abs`]), which the
    /// caller selects when an absolute tolerance tighter than `gap_tol` is requested
    /// (R4, Python-MILP-tree retirement step 6). Only the stopping test changes; no
    /// node bound does.
    pub rel_gap_max_abs: bool,
    /// External per-node lower-bound source ([`MilpBoundHook`]); `None` = none
    /// (bound-neutral).
    pub bound_hook: Option<std::sync::Arc<dyn MilpBoundHook>>,
    /// Call [`Self::bound_hook`] on every `bound_hook_every`-th batch (`>= 1`).
    pub bound_hook_every: usize,
    /// `DISCOPT_MILP_ORBITOPE`: verified orbitopes of the model this search solves,
    /// propagated by its domain. Set only by the driver's symmetry step, on a copy of
    /// the options for that one model (the domain re-checks the model fingerprint);
    /// `None` everywhere else.
    pub orbitopes: Option<std::sync::Arc<crate::lp::highs_cutgen::orbitope::Orbitopes>>,
    /// `DISCOPT_MILP_SYM_DYNAMIC`: verified automorphisms of the model this search
    /// solves, for dynamic lex reduction in its branching order. Set only by the
    /// driver's symmetry step, on a copy of the options for that one model (the
    /// search re-checks the model fingerprint); `None` everywhere else.
    pub sym_dynamic: Option<std::sync::Arc<crate::lp::highs_cutgen::sym_dynamic::DynamicLex>>,
    /// `DISCOPT_MILP_SYM_ORBITAL`: verified automorphisms of the model this search
    /// solves, for orbital reduction in its branching order. Set and checked as
    /// `sym_dynamic`; `None` everywhere else.
    pub sym_orbital: Option<std::sync::Arc<crate::lp::highs_cutgen::sym_orbital::OrbitalReduction>>,
    /// `DISCOPT_MILP_ORBITOPAL`: verified orbitopes of the model this search solves,
    /// for dynamic orbitopal fixing in its branching order. Set and checked as
    /// `sym_dynamic`; `None` everywhere else.
    pub sym_orbitopal:
        Option<std::sync::Arc<crate::lp::highs_cutgen::sym_orbitopal::DynamicOrbitopes>>,
    /// Relative gap tolerance for proving optimality.
    pub gap_tol: f64,
    /// Absolute gap tolerance. When `Some(t)`, the search stops as soon as
    /// EITHER `gap_tol` or `UB - LB <= t` is met -- the disjunctive contract
    /// `Model.solve`'s `abs_gap_tolerance` documents, and the one the Python
    /// MILP tree has always applied (`solver._gap_values_converged`).
    ///
    /// #1315: this engine used to stop on `TreeManager::gap()` alone, so
    /// `abs_gap_tolerance` was silently inert for every MILP routed here -- a
    /// documented, publicly exposed control that did nothing.
    ///
    /// `None` means *no absolute criterion*, which is this engine's historical
    /// behaviour and what `Model.solve(abs_gap_tolerance=None)` promises ("keeps
    /// each route's established default, so an omitted argument changes
    /// nothing"). Encoding the absent case as `None` rather than as a tiny
    /// default keeps a default solve bound-neutral by construction, instead of
    /// by an argument about which arm fires first.
    pub abs_gap_tol: Option<f64>,
    /// Max Gomory mixed-integer cuts to add at the root (0 disables), summed
    /// over rounds. Derived from the root's *native* simplex basis — no
    /// crossover needed.
    pub root_cuts: usize,
    /// Max root cut rounds (separate → re-solve → separate). 1 = single pass.
    pub cut_rounds: usize,
    /// Separate Gomory mixed-integer cuts (off the tableau) in the root loop.
    /// GMI cuts are typically **dense** (a tableau row `B⁻¹A` mixes all columns),
    /// so on a sparse-row model they densify the cut-augmented matrix and make
    /// every node's LP re-solve expensive — erasing the cut benefit in wall time.
    /// Disable to keep cuts sparse (cover cuts are row-local), preserving the
    /// sparse-LP fast path. `true` keeps GMI (good on dense models where tableau
    /// cuts add bound the sparse cover cuts miss).
    pub gmi_cuts: bool,
    /// Separate aggregated c-MIR cuts with variable-bound substitution
    /// ([`crate::lp::cmir`], #2107) in the root cut loop, beside the cover and GMI
    /// cuts. Bound-changing; default off at every entry point.
    pub cmir_cuts: bool,
    /// Apply efficacy + orthogonality cut selection ([`crate::lp::cut_select`])
    /// to each round's candidate cuts: keep only the strongest, most diverse few
    /// (up to the remaining `root_cuts` budget) instead of every cut found. With
    /// a small `root_cuts` cap and many `cut_rounds`, this keeps the active cut
    /// set small while still iterating — the win on sparse-row MILPs, where cuts
    /// close the node gap but carrying all of them is too expensive per node.
    pub cut_select: bool,
    /// Separate globally-valid cover cuts at fractional nodes into a shared pool.
    pub node_cuts: bool,
    /// Cap on the total number of pooled cuts (root + node).
    pub max_pool_cuts: usize,
    /// Rounding primal heuristic at fractional nodes (early incumbents).
    pub heuristics: bool,
    /// Root feasibility-based bound tightening (sound, dimension-preserving).
    pub presolve: bool,
    /// Limited strong branching on unreliable candidates (reliability branching).
    /// Probe objective degradations are fed back into the shared pseudocosts (see
    /// [`TreeManager::record_sb_observations`]) so probed variables graduate and
    /// stop being re-probed — the reliability-branching feedback loop.
    pub strong_branch: bool,
    /// Run feasibility-based bound tightening (FBBT) at every node, not just the
    /// root. Deep in the tree, branching tightens constraint slacks, so FBBT
    /// fixes/contracts further integer variables that the LP relaxation leaves
    /// fractional — pruning infeasible subtrees and shrinking children (which
    /// inherit the tightened bounds). Sound: a pure contraction, no postsolve.
    pub node_propagation: bool,
    /// Reduced-cost (objective) fixing at every node: using the node's LP dual
    /// bound `z`, the incumbent `U`, and each nonbasic integer variable's reduced
    /// cost `d`, fix the variable's bound when moving it off its current bound
    /// would push the objective to/past `U` (no improving solution can). This is
    /// the dominant node lever in the proving phase (where `U − z` is small) and
    /// is what the LP relaxation alone leaves on the table. Sound: only removes
    /// solutions no better than the incumbent. Children inherit the fixings.
    pub reduced_cost_fixing: bool,
    /// Max candidates probed per node when strong branching.
    pub sb_max_cands: usize,
    /// Only strong-branch while the tree is smaller than this many nodes — the
    /// early region where branching choices shape the whole search. Beyond it,
    /// matured pseudocosts decide (avoids probing overhead deep in large trees).
    pub sb_node_budget: usize,
    /// Optional caller-supplied point over the structural columns (length
    /// `n_struct`) to seed the incumbent before the search starts — e.g. a
    /// warm start mapped through an exact reformulation, or a primal
    /// heuristic's solution. The driver VALIDATES it (integrality, bounds,
    /// original-row feasibility) and recomputes the objective from `c`; an
    /// invalid seed is silently ignored. The caller's point is never trusted:
    /// an infeasible incumbent would prune the true optimum — a false
    /// certificate.
    pub initial_incumbent: Option<Vec<f64>>,
    /// Max separation rounds one node may run against an attached
    /// [`MilpNodeHook`] before its LP result is imported as-is. `0` disables
    /// fractional separation entirely (the default, and what makes an attached
    /// hook a no-op unless the caller asks for it).
    ///
    /// Each round costs one hook call plus one warm re-solve of the node LP, and
    /// buys a tighter bound at that node (and, since the rows are global, at
    /// every later node). A small budget is the point: the cuts are global, so
    /// what one node does not separate the next one will.
    pub node_hook_rounds: usize,
    /// Cap on the total number of rows an attached [`MilpNodeHook`] may fold
    /// into the shared relaxation over the whole solve. Unlike a lazy cut — which
    /// is mandatory, because it is the only thing keeping a vetoed point out — a
    /// fractional cut is optional: it only tightens. So it is budgeted, and once
    /// the budget is spent the hook stops being called and the search runs on the
    /// relaxation it has.
    pub node_hook_cut_cap: usize,
    /// Wall-clock ceiling for the ROOT CUT LOOP alone, in seconds.
    ///
    /// `None` (the value at every existing call site) leaves the loop bounded
    /// only by `root_cuts` / `cut_rounds` / tailing-off, exactly as before.
    ///
    /// A value makes a many-round configuration safe to ask for. Raising
    /// `cut_rounds` is how a weak root relaxation gets closed — on a lot-sizing
    /// model the default single pass leaves the root bound at a fraction of the
    /// optimum — but the separation phase is worth several seconds only if it
    /// still leaves time to branch. This is the knob that says how much of the
    /// budget the root may spend, so the round cap can be set by what the model
    /// needs rather than by what a worst case can afford.
    ///
    /// Checked at the top of each round, so a round already in flight always
    /// completes and the loop never abandons a partially augmented matrix. It
    /// therefore bounds *entry* into rounds, not the duration of one round; a
    /// single very slow round can still overrun it, bounded in turn by
    /// `time_limit_s` through the LP's own deadline.
    ///
    /// This is not the ceiling on the whole solve -- that stays `time_limit_s`,
    /// which the loop also honors (see the guard at the top of the round).
    pub root_cut_time_s: Option<f64>,
    /// The root separation budget while the solve holds no incumbent, in seconds from
    /// the start of the solve; `None` keeps `root_cut_time_s` throughout. Set shorter
    /// than `root_cut_time_s`, it leaves a solve with no feasible point the time its
    /// primal search needs (heuristics, dives) and lets one with an incumbent spend
    /// the rest of the root budget on its bound (highs-mip-replacement-plan 8.36:
    /// neos6 kept its incumbent under the longer root only with this cap). Ignored in
    /// a sub-MIP, whose budget its caller sets.
    pub root_cut_noinc_time_s: Option<f64>,

    /// Drop root cuts that are slack at the final root LP before the tree starts.
    ///
    /// Every root cut rides in every node LP for the rest of the solve. A cut that
    /// is not tight at the root optimum has a zero dual multiplier there, so
    /// removing it leaves the root bound and its certificate untouched while
    /// taking a row out of every node — the measured cost of NOT doing this is
    /// severe (30-instance MILP panel, `root_cuts=500, cut_rounds=50`: node counts
    /// fell 2.4x but total wall rose from 103 s to 145 s, and `cflp_s101` went
    /// from 0.04 s to 5.85 s at an unchanged node count).
    ///
    /// Deeper nodes may get a weaker bound than they would with the full set —
    /// this is bound-CHANGING under CLAUDE.md §5, never bound-INVALIDATING, since
    /// what remains is a subset of globally valid cuts. Kept as a switch so the
    /// two can be measured against each other in one interleaved process.
    ///
    /// Inert unless `cut_rounds > 1`: with a single round every cut was separated
    /// off the one root solve and is violated there, so nothing is ever slack.
    pub root_cut_prune: bool,
    /// #2223: one flag per row of the caller's matrix marking rows whose noise-floor
    /// entries may be relaxed past [`NOISE_RELAX_ABS_TOL`] (the per-entry
    /// [`NOISE_RELAX_ROW_TOL`] test, the finite implied box, outward rounding and the
    /// slack substitution all still apply; the row's total relaxed effect is capped at
    /// `max(NOISE_RELAX_ABS_TOL, NOISE_RELAX_ROW_TOL * max(|b_i|, 1))` instead).
    ///
    /// Any relaxation is a superset of the feasible set, so dual bounds stay valid
    /// with or without the mask. What the absolute cap protects is the *incumbent*:
    /// the search accepts points on the relaxed rows, so a point may violate an
    /// original masked row by up to its relaxed effect. That is only acceptable when
    /// something downstream re-validates every accepted point against the constraint
    /// the row stands for -- the lazy separator of an outer-approximation master,
    /// whose cut rows are linearizations of constraints the separator checks
    /// directly. The driver therefore refuses a mask without a lazy hook, and drops
    /// it before the search so nested sub-MIPs never see it. `None` (every entry
    /// point but the OA lazy master, behind `DISCOPT_OA_MASTER_RELAX_CUT_NOISE`) is
    /// bit-for-bit the unmasked behaviour.
    pub relaxable_rows: Option<Vec<bool>>,
    /// #2235: run the batched tree search (rayon-parallel node evaluation) even where
    /// the HiGHS-design search (`DISCOPT_HIGHS_MIP_SEARCH`, default ON) would run.
    /// That search is a faithful port of HiGHS's default serial search: it evaluates
    /// one node LP at a time, so a caller whose solve is LP-bound on a multicore
    /// machine and needs only a valid bound (the #2069 independent confirmation of
    /// a HiGHS OA master) gives up roughly the core count in node throughput on it.
    /// Both searches are complete and certify only what they prove; this chooses
    /// the tree, never the soundness. `false` (every other call site) keeps the
    /// default route.
    pub batched_search: bool,
    /// LP solver options.
    pub simplex: SimplexOptions,
}

// ---------------------------------------------------------------------------
// highs-parity D2: budgeted sub-MIP neighbourhood heuristic (`DISCOPT_MILP_SUBMIP`).
//
// HiGHS's default final incumbent comes from a sub-MIP (source `L`) on 20 of the 25
// MIPLIB/M rows the Rust engine failed (`highs-parity-d2-highs-ablation.md` §C.5).
// With bounds now at or near the optimum on several of them (aligned slacks, node
// GMI), the incumbent is what is missing: on `neos-3610051-istra`, HiGHS with every
// heuristic off finds 49 only at node 6,194, and on `neos-3118745-obra` not within
// 30 s. This restores the A12 sub-MIP machinery (retired with `DISCOPT_RINS`) with
// what the ablation's design (§C.3) says made HiGHS's version work:
//
// * a RENS neighbourhood when there is no incumbent (LP-integral columns fixed,
//   fractional ones clamped to floor/ceil);
// * a RINS neighbourhood once there is one (LP/incumbent agreement set fixed);
// * FBBT propagation on the sub-box, so the neighbourhood is consistent and smaller.
//
// Soundness is the A12 argument, unchanged. Every sub-box is a contraction of the
// base box; the sub-solve runs on the BASE problem (snapshot before the root cut
// loop); a point is injected only after `validate_seed_incumbent` re-verifies every
// original row, bound and integrality. A heuristic that only proposes incumbents
// cannot move the dual bound.
// ---------------------------------------------------------------------------

/// Minimum share of integer columns a neighbourhood must fix (before propagation).
const SUB_MIP_MIN_FIXING_RATE: f64 = 0.30;
/// Gap plan P3: time share of a NESTED sub-MIP (`try_rens_highs` inside a sub-solve).
const NESTED_SUB_MIP_SHARE: f64 = 0.5;

/// `DISCOPT_MILP_SUBMIP_BUDGET_HIGHS`: the top-level ROOT RENS sub-MIP gets half the
/// remaining time with no fixed cap (in-tree RENS/RINS keep the cap: applying it to
/// them too was harmful on the dual side, `population_panel_s4.*`, dual better/worse
/// 5/19). HiGHS bounds its sub-MIPs by nodes,
/// leaves and stall nodes only (`HighsPrimalHeuristics.cpp:627-632`), which this
/// keeps via the node budget and `DISCOPT_HIGHS_SUBMIP_LIMITS`. Without it the
/// budget is `min(share x remaining, 2 s)`. Measured 2026-11-15:
/// - neos-960392's RENS sub-MIP never finished its root inside 2 s (HiGHS's
///   sub-MIP found its incumbent at 17.8 s);
/// - lifting the cap to min(50 %, 10 s) took neos-498623's incumbent 37.6 -> 22.7.
///
/// Nested sub-MIPs keep the capped budget. Default OFF: the root-only scope was
/// also harmful (`population_panel_rb.*`: incumbents 89 -> 87, dual better/worse
/// 10/15, certified-row wall 1.13x). Re-judge once root RENS is effort-gated as
/// HiGHS's is (`moreHeuristicsAllowed`). Garbage is refused.
fn submip_budget_highs_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_MILP_SUBMIP_BUDGET_HIGHS") {
        Err(_) => false,
        Ok(v) => parse_switch("DISCOPT_MILP_SUBMIP_BUDGET_HIGHS", &v),
    })
}

/// `DISCOPT_MILP_SUBMIP_WORK=<W>`: every heuristic sub-MIP runs under a budget of `W`
/// deterministic work units ([`sub_mip_work`]) and the parent's deadline, instead of a
/// share of the wall clock left ([`sub_mip_budget`]). The share is a #1116 role-2
/// clock: it decided what a certifying solve found, so `test_1236`'s nvs02 tree changed
/// with machine load (`[2, 4, 2]` nodes in #2220's CI).
///
/// Default [`SUBMIP_WORK_DEFAULT`] (about 2 s on the calibration machine, the share's
/// own cap). Measured on #2220's 112-row MIPLIB population at 30 s against the share
/// (both arms with nested budgets and [`sub_mip_found_point`]): 0 violations,
/// certified 13 -> 13, incumbents 90 -> 91, dual bound better/worse 13/9, primal
/// 14/6 (noise floor of an arm against itself: 8/2 and 3/4). Half of it (1.25e9) was
/// primal 8/11 with incumbents 90 -> 89. `0` is the opt-out to the wall share,
/// kept so the two can be A/B'd. Garbage is refused.
fn submip_work_budget() -> u64 {
    static F: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_MILP_SUBMIP_WORK") {
        Err(_) => SUBMIP_WORK_DEFAULT,
        Ok(v) => v
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|w| w.is_finite() && *w >= 0.0)
            .map(|w| w as u64)
            .unwrap_or_else(|| panic!("DISCOPT_MILP_SUBMIP_WORK={v:?} is not a work budget")),
    })
}

/// The default [`submip_work_budget`].
const SUBMIP_WORK_DEFAULT: u64 = 2_500_000_000;

/// Work units (about 0.8 ns each on the calibration machine) of one LP iteration
/// per row-plus-column (pricing and ratio test).
const WORK_ITER_PER_DIM: u64 = 3;
/// Work units of one LP iteration, flat.
const WORK_ITER: u64 = 7086;
/// Work units of one search node, per row-plus-column (propagation, bookkeeping).
const WORK_NODE_PER_DIM: u64 = 58;
/// Work units of one 64-bit limb operation of exact arithmetic ([`crate::work`]).
const WORK_EXACT_LIMB: u64 = 1125;
/// Work units of one LU entry touched ([`crate::work::Kind::Lu`]).
const WORK_LU: u64 = 8;
/// Work units of one mod-k splay step ([`crate::work::Kind::Sepa`]).
const WORK_SEPA: u64 = 2;

/// A sub-MIP's deterministic work so far, in units of roughly 0.8 ns on the machine
/// it was calibrated on: `iters * (3 (m + n) + 7086) + nodes * (m + n) * 58 +
/// limb_ops * 1125 + lu_entries * 8 + modk_splay_steps * 2`.
///
/// LP iterations are not the work. Measured on #2220's population (114 sub-MIPs
/// over 30 ms, 16 instances, `DISCOPT_RENS_TRACE` traces with the budget out of
/// reach): a `gen-ip054` RENS sub-MIP spent 3.44 s on 1,036 iterations, nearly all of
/// it in the exact rational Farkas check (`lp::simplex::farkas_exact`, 4.5e6 limb
/// operations), and a `reblock166` one spent 6.3 s at its root with no iterations
/// counted, in its basis factorizations (4.1e8 LU entries) and the mod-k
/// separator (1.8e9 splay steps). Without those terms the best fit of this form
/// predicted it at about 0 s; with them this fit (non-negative least squares on
/// relative error) predicts every one of the 114 within a factor of 0.22-2.2
/// (5th-95th percentile 0.56-1.39). The limb, LU and splay counts come from the solve's [`crate::work`] scope, which the
/// parallel node loop carries into its tasks, so the total does not depend on
/// scheduling.
pub(super) fn sub_mip_work(lp_iters: usize, nodes: usize, size: usize) -> u64 {
    use crate::work::{current_total, Kind};
    work_units(
        lp_iters,
        nodes,
        size,
        current_total(Kind::ExactLimb),
        current_total(Kind::Lu),
        current_total(Kind::Sepa),
    )
}

/// [`sub_mip_work`] from explicit totals.
fn work_units(lp_iters: usize, nodes: usize, size: usize, limbs: u64, lu: u64, sepa: u64) -> u64 {
    let size = size as u64;
    lp_iters as u64 * (size * WORK_ITER_PER_DIM + WORK_ITER)
        + nodes as u64 * size * WORK_NODE_PER_DIM
        + limbs * WORK_EXACT_LIMB
        + lu * WORK_LU
        + sepa * WORK_SEPA
}

/// Whether a heuristic sub-MIP's result carries a point to try as an incumbent.
///
/// `NodeLimit` with a finite objective is a sub-MIP that found a point and then
/// stopped on its node or work cap ([`decide_status`] reports the cap before
/// `Feasible`). Accepting only `Optimal | Feasible` threw those points away: under
/// the work budget a sub-MIP stops on its cap, not the clock, and `trento1` and
/// `neos-4393408-tinui` (#2220) lost their only incumbent that way. The point is
/// still checked against the original rows ([`validate_seed_incumbent`]) before
/// it is used.
fn sub_mip_found_point(res: &MilpResult) -> bool {
    found_point(res.status, res.obj)
}

fn found_point(status: MilpStatus, obj: f64) -> bool {
    match status {
        MilpStatus::Optimal | MilpStatus::Feasible => true,
        MilpStatus::NodeLimit => obj.is_finite(),
        _ => false,
    }
}

/// The work budget of a sub-MIP started now: `w`, or a quarter of what the
/// enclosing sub-MIP has left when there is one (see [`run_sub_mip_budgeted`]).
fn nested_work_budget(w: u64) -> u64 {
    crate::work::remaining().map_or(w, |left| w.min(left / 4))
}

/// Runs a heuristic sub-MIP of size `m + n` = `size` under [`submip_work_budget`].
/// `work` is the work-budget options (its time limit the parent's remaining time);
/// `share` the legacy wall-share options, `None` when the legacy rule would skip the
/// sub-MIP. With the budget off, runs `share` (the legacy behaviour).
fn run_sub_mip_budgeted(
    size: usize,
    mut work: MilpOptions,
    share: Option<MilpOptions>,
    solve: impl Fn(&MilpOptions) -> MilpResult,
) -> Option<MilpResult> {
    let w = submip_work_budget();
    if w == 0 {
        return share.map(|o| solve(&o));
    }
    // A sub-MIP nested inside another (the root RENS of a RENS sub-MIP) gets a
    // quarter of what its enclosing sub-MIP has left, as the wall-share rule gives
    // it a quarter of the time left. With the full `w` instead, the nested solve
    // spent 1.44 s of its parent's 1.95 s on `air04` (#2220) and left the parent
    // one node where the wall share explored 62 and found the incumbent; the
    // panel lost three incumbents that way.
    let w = nested_work_budget(w);
    if w == 0 {
        return None;
    }
    work.max_work = Some(w);
    // The limit covers the LU and exact-arithmetic part of [`work_units`], so the
    // simplex can stop inside a single long LP (`reblock166`: one root LP of a
    // 35,712-dimensional sub-MIP ran 11 s against a 2 s budget when the budget was
    // checked only between nodes). That part alone reaching `w` implies the total
    // has, so this never stops a sub-MIP the full count would let run.
    let (scope, sink) = crate::work::Scope::new_solve(Some(crate::work::Limit {
        units: w,
        weight: [WORK_EXACT_LIMB, WORK_LU, WORK_SEPA],
    }));
    let t0 = std::time::Instant::now();
    let a = solve(&work);
    let took = t0.elapsed().as_secs_f64();
    drop(scope);
    let limbs = sink.get(crate::work::Kind::ExactLimb);
    let lu = sink.get(crate::work::Kind::Lu);
    let sepa = sink.get(crate::work::Kind::Sepa);
    if std::env::var_os("DISCOPT_RENS_TRACE").is_some() {
        eprintln!(
            "SUBWORK lp_iters={} extra={} lu={} sepa={} size={} took={:.4} nodes={} status={:?}",
            a.lp_iters, limbs, lu, sepa, size, took, a.nodes, a.status
        );
    }
    Some(a)
}

/// A heuristic sub-MIP's wall budget from the time `left` (s); see
/// [`submip_budget_highs_enabled`].
fn sub_mip_budget(left: f64, share: f64, capped: bool) -> f64 {
    if submip_budget_highs_enabled() && !capped {
        left * 0.5
    } else {
        (left * share).min(2.0)
    }
}
/// Node budget for one sub-MIP.
const SUB_MIP_NODE_CAP: usize = 500;
/// Share of the parent search all sub-solves may spend, plus a flat allowance
/// (SCIP's `nodesquot` shape).
const SUB_MIP_NODE_QUOT: f64 = 0.05;
const SUB_MIP_NODE_OFFSET: usize = 500;
/// Batches between attempts, and the cap on failure-backoff doublings.
const SUB_MIP_BATCH_STRIDE: usize = 16;
const SUB_MIP_BACKOFF_MAX_DOUBLINGS: u32 = 2;

/// Total sub-solve nodes still allowed, given the parent's node count and what has
/// been spent.
fn sub_mip_node_budget(parent_nodes: usize, spent: usize) -> usize {
    let allowance = SUB_MIP_NODE_OFFSET + (parent_nodes as f64 * SUB_MIP_NODE_QUOT) as usize;
    allowance.saturating_sub(spent).min(SUB_MIP_NODE_CAP)
}

/// Batches to wait before the next attempt after `fail_streak` failures in a row.
fn sub_mip_backoff_stride(base_stride: usize, fail_streak: u32) -> usize {
    base_stride << fail_streak.min(SUB_MIP_BACKOFF_MAX_DOUBLINGS)
}

/// `DISCOPT_MILP_SUBMIP`, read once. **Default ON** (graduated 2026-11-07 with
/// `DISCOPT_MILP_ALIGNED_SLACKS`; panel: certified 107 -> 114, nodes -16 %, median
/// primal gap 0.187 -> 0.012, no incumbent lost); `=0` is the opt-out. Garbage is
/// refused.
fn sub_mip_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_SUBMIP").unwrap_or_default();
        parse_sub_mip(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

fn parse_sub_mip(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" => Ok(false),
        "" | "1" | "true" | "yes" => Ok(true),
        other => Err(format!(
            "DISCOPT_MILP_SUBMIP={other:?} is not recognized (expected 1/true/yes or \
             0/false/no). Refusing rather than silently picking an arm."
        )),
    }
}

/// The pristine base problem, captured once before the root cut loop.
struct SubMipBase {
    csc: SparseCols,
    m: usize,
    n: usize,
    c: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    b: Vec<f64>,
    is_int_full: Vec<bool>,
}

/// Which neighbourhood a sub-MIP serves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SubMipKind {
    Rens,
    Rins,
}

/// The options of a heuristic sub-solve (sub-MIP, P3 stall re-solve) derived from the
/// parent's: its own node budget and seed, and **none of the parent's deadline
/// policies**. `extend_no_incumbent_s` moves a run's deadline to the parent's whole
/// remaining budget when it holds no incumbent, which is exactly when RENS runs: a
/// sub-solve that inherited it ran 19.8 s against its 2 s sub-budget and took a 20 s
/// solve to 39.5 s (`neos-911970`, gap plan §12.7). `stall_time_s` is a parent-run
/// policy too. The caller then caps `time_limit_s` to the sub-budget.
fn sub_solve_options(opts: &MilpOptions, max_nodes: usize, seed: Option<Vec<f64>>) -> MilpOptions {
    let mut sub = opts.clone();
    sub.max_nodes = max_nodes;
    sub.initial_incumbent = seed;
    sub.extend_no_incumbent_s = None;
    sub.stall_time_s = None;
    if submip_limits_enabled() {
        // `HighsPrimalHeuristics::RENS/RINS` -> `solveSubMip(.., 500, 200 + nodes/20, 12)`.
        sub.max_leaves = 500;
        sub.max_stall_nodes = 12;
    }
    sub
}

/// `DISCOPT_HIGHS_SUBMIP_LIMITS`: heuristic sub-MIPs stop on HiGHS's work limits --
/// 500 leaves and 12 stall nodes (consecutive queue installs whose estimate is at or
/// above the cutoff), `HighsPrimalHeuristics.cpp:627-632` / `HighsMipSolver.cpp:641-650`
/// -- in addition to the node budget and the wall-clock share. Member of
/// `DISCOPT_HIGHS_CONFIG`; garbage refused.
fn submip_limits_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_SUBMIP_LIMITS") {
        Err(_) => crate::highs_config::enabled(),
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_HIGHS_SUBMIP_LIMITS={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// Build a neighbourhood sub-box (a contraction of `base.l`/`base.u`), propagate it,
/// and solve it. `node_x` is a node relaxation point over the structural columns;
/// `inc` is the incumbent `(x, objective incl. obj_const)` for RINS. Returns a
/// re-validated strictly improving point `(x over base columns, obj incl. obj_const)`.
#[allow(clippy::too_many_arguments)]
fn try_sub_mip(
    kind: SubMipKind,
    base: &SubMipBase,
    obj_const: f64,
    ns: usize,
    is_int: &[bool],
    node_x: &[f64],
    inc: Option<(&[f64], f64)>,
    opts: &MilpOptions,
    deadline: Option<std::time::Instant>,
    node_budget: usize,
    spent: &mut usize,
) -> Option<(Vec<f64>, f64)> {
    crate::profile::incr(crate::profile::Ctr::SubMipConsidered);
    if node_x.len() < ns {
        return None;
    }
    let mut sub_l = base.l.clone();
    let mut sub_u = base.u.clone();
    let mut n_int = 0usize;
    let mut fixed = 0usize;
    for j in 0..ns {
        if !is_int[j] {
            continue;
        }
        n_int += 1;
        let x = node_x[j];
        match kind {
            SubMipKind::Rens => {
                let r = x.round();
                if (x - r).abs() <= 1e-6 {
                    if r < base.l[j] - 1e-9 || r > base.u[j] + 1e-9 {
                        return None;
                    }
                    sub_l[j] = r;
                    sub_u[j] = r;
                    fixed += 1;
                } else {
                    // Clamp to the two roundings: a contraction of the base box.
                    sub_l[j] = sub_l[j].max(x.floor());
                    sub_u[j] = sub_u[j].min(x.ceil());
                }
            }
            SubMipKind::Rins => {
                let (ix, _) = inc?;
                if ix.len() < ns {
                    return None;
                }
                if (x - ix[j]).abs() <= 1e-6 {
                    let v = ix[j].round();
                    if v < base.l[j] - 1e-9 || v > base.u[j] + 1e-9 {
                        return None;
                    }
                    sub_l[j] = v;
                    sub_u[j] = v;
                    fixed += 1;
                }
            }
        }
    }
    if n_int == 0 {
        return None;
    }
    let rate = fixed as f64 / n_int as f64;
    if rate < SUB_MIP_MIN_FIXING_RATE || fixed == n_int && kind == SubMipKind::Rins {
        return None;
    }
    // Propagate the fixings over the base rows: a consistent, smaller sub-box, or a
    // proof that this neighbourhood is empty (skip the solve).
    let pr = fbbt_rows_exact(
        &base.csc,
        base.m,
        base.n,
        &sub_l,
        &sub_u,
        &base.b,
        &base.is_int_full,
        opts.simplex.tol,
    );
    if pr.infeasible {
        crate::profile::incr(crate::profile::Ctr::SubMipPropInfeas);
        return None;
    }
    let (sub_l, sub_u) = (pr.l, pr.u);
    let (seed, cutoff) = match (kind, inc) {
        (SubMipKind::Rins, Some((ix, v))) => (Some(ix[..ns].to_vec()), Some(v)),
        _ => (None, inc.map(|(_, v)| v)),
    };
    // The RINS seed lies in the sub-box by construction (every fixed column is fixed
    // to its own value). FBBT only removes points violating a row, so it keeps it.
    let mut sub = sub_solve_options(opts, node_budget, seed);
    let mut work = None;
    if let Some(d) = deadline {
        let left = d.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return None;
        }
        let mut w = sub.clone();
        w.time_limit_s = Some(
            sub.time_limit_s
                .map_or(left.as_secs_f64(), |t| t.min(left.as_secs_f64())),
        );
        work = Some(w);
        let budget = sub_mip_budget(left.as_secs_f64(), 0.25, true);
        sub.time_limit_s = Some(sub.time_limit_s.map_or(budget, |t| t.min(budget)));
    }
    let work = work.unwrap_or_else(|| sub.clone());
    crate::profile::incr(match kind {
        SubMipKind::Rens => crate::profile::Ctr::SubMipRensRun,
        SubMipKind::Rins => crate::profile::Ctr::SubMipRinsRun,
    });
    let res = {
        let _t = crate::profile::Timer::new(crate::profile::Phase::SubMip);
        let _nest = SubMipNest::enter();
        run_sub_mip_budgeted(base.m + base.n, work, Some(sub), |o| {
            solve_milp_node_hooked(
                base.csc.clone(),
                base.m,
                base.n,
                &base.c,
                &sub_l,
                &sub_u,
                &base.b,
                obj_const,
                o,
                None,
                None,
                None,
            )
        })
    };
    // `None`: a nested sub-MIP whose enclosing one has no work left to give it.
    let res = res?;
    charge_sub_mip(
        res.lp_iters,
        fixed as f64 / n_int.max(1) as f64,
        n_int,
        ns - n_int,
    );
    *spent += res.nodes;
    crate::profile::incr_by(crate::profile::Ctr::SubMipSubNodes, res.nodes as u64);
    if !sub_mip_found_point(&res) {
        return None;
    }
    let good = match cutoff {
        Some(inc_obj) => res.obj < inc_obj - 1e-9 * (1.0 + inc_obj.abs()),
        None => res.obj.is_finite(),
    };
    if !good {
        return None;
    }
    match validate_seed_incumbent(
        &res.x, ns, is_int, &base.csc, &base.b, &base.c, &base.l, &base.u, base.m, base.n,
    ) {
        Some((sx, sobj)) => {
            crate::profile::incr(crate::profile::Ctr::SubMipImproved);
            Some((sx, sobj + obj_const))
        }
        None => {
            // A point the sub-driver called feasible that this driver cannot verify:
            // never injected; a nonzero count is a correctness bug to chase.
            crate::profile::incr(crate::profile::Ctr::SubMipRejected);
            None
        }
    }
}

/// Root cut options of the stall-point re-solve: the binding's historical single pass
/// (`root_cuts=16, cut_rounds=1`), which is what run 2 of the Python route ran with.
const STALL_REDIVE_ROOT_CUTS: usize = 16;
/// Nodes the re-solve may create: the root and its two children, i.e. one batch.
const STALL_REDIVE_MAX_NODES: usize = 3;
/// Cap on the re-solve's wall time, and the share of the time left it may take.
const STALL_REDIVE_MAX_S: f64 = 2.0;
const STALL_REDIVE_SHARE: f64 = 0.25;

/// Gap plan P1: the primal job of the Python route's run 2, inside run 1.
///
/// Under `DISCOPT_MILP_RUN1_CONTINUE` run 1 keeps its tree for the whole budget and
/// run 2 (a root restart seeded with run 1's incumbent) no longer happens. Its bound
/// was measured as worth giving up (`p1_entry_run1_continue.json.gz`: bound better on
/// 7 of 11 open rows with one tree) but its incumbents were not: on `mik-250-20-75-1/2`,
/// `nexp-50-20-4-2`, `beavma` and `gesa2` run 2 found the better point, and in every
/// case in its *first batch* (the root), from a root LP that differs from run 1's
/// (the single 16-cut pass instead of run 1's large root cut budget) -- so the dive and
/// rounding at that root land elsewhere. This re-creates exactly that: one solve of the
/// base problem limited to the root batch, seeded with the incumbent (so the
/// sub-driver's root heuristics run against it), with run 2's root cut options.
///
/// Primal only. The sub-solve's bound is discarded; its point must be strictly better
/// than the incumbent and is re-validated on the base rows (`validate_seed_incumbent`)
/// before injection, and `inject_incumbent` re-checks it. A failure costs search time
/// only.
#[allow(clippy::too_many_arguments)]
fn try_stall_redive(
    base: &SubMipBase,
    obj_const: f64,
    ns: usize,
    is_int: &[bool],
    inc_x: &[f64],
    inc_obj: f64,
    opts: &MilpOptions,
    deadline: Option<std::time::Instant>,
    spent: &mut usize,
) -> Option<(Vec<f64>, f64)> {
    let mut sub = sub_solve_options(opts, STALL_REDIVE_MAX_NODES, Some(inc_x[..ns].to_vec()));
    sub.root_cuts = STALL_REDIVE_ROOT_CUTS;
    sub.cut_rounds = 1;
    sub.cut_select = false;
    // P3 (under `DISCOPT_MILP_ROOT_CMIR`): run 2's root had no c-MIR (the flag was off); a redive
    // that inherits the flag's c-MIR/tableau root lands its dive elsewhere.
    if crate::lp::cmir::root_cmir_mode().on() {
        sub.cmir_cuts = false;
    }
    sub.root_cut_time_s = None;
    sub.max_open_nodes = None;
    if let Some(d) = deadline {
        let left = d.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return None;
        }
        let budget = (left.as_secs_f64() * STALL_REDIVE_SHARE).min(STALL_REDIVE_MAX_S);
        sub.time_limit_s = Some(sub.time_limit_s.map_or(budget, |t| t.min(budget)));
    } else {
        sub.time_limit_s = Some(
            sub.time_limit_s
                .map_or(STALL_REDIVE_MAX_S, |t| t.min(STALL_REDIVE_MAX_S)),
        );
    }
    crate::profile::incr(crate::profile::Ctr::StallRediveRun);
    let res = {
        let _t = crate::profile::Timer::new(crate::profile::Phase::SubMip);
        let _nest = SubMipNest::enter();
        solve_milp_node_hooked(
            base.csc.clone(),
            base.m,
            base.n,
            &base.c,
            &base.l,
            &base.u,
            &base.b,
            obj_const,
            &sub,
            None,
            None,
            None,
        )
    };
    charge_sub_mip(res.lp_iters, 0.0, 1, 0);
    *spent += res.nodes;
    if !matches!(
        res.status,
        MilpStatus::Optimal | MilpStatus::Feasible | MilpStatus::NodeLimit
    ) || !res.obj.is_finite()
        || res.obj >= inc_obj - 1e-9 * (1.0 + inc_obj.abs())
    {
        return None;
    }
    match validate_seed_incumbent(
        &res.x, ns, is_int, &base.csc, &base.b, &base.c, &base.l, &base.u, base.m, base.n,
    ) {
        Some((sx, sobj)) => {
            crate::profile::incr(crate::profile::Ctr::StallRediveImproved);
            Some((sx, sobj + obj_const))
        }
        None => {
            crate::profile::incr(crate::profile::Ctr::StallRediveRejected);
            None
        }
    }
}

// ---------------------------------------------------------------------------
// D2 W2 randomized rounding (`DISCOPT_MILP_RAND_ROUND`, default ON since stage 1d-5)
// ---------------------------------------------------------------------------
// HiGHS's first incumbent on the no-incumbent D2 rows comes from randomized rounding
// (`HighsPrimalHeuristics.cpp:1117-1202`, source letter `R`: `2122` and `issue-2446` at
// the root, measured 2026-11-07), not from feasibility jump. Each integer column of a
// relaxation point is rounded up when no row locks it up, down when none locks it down,
// and to `floor(x + U(0.1, 0.9))` otherwise; it is fixed and the box propagated; then
// the LP over the remaining continuous columns is solved on the BASE problem. HiGHS
// runs it at the root and at every dive start while there is no incumbent
// (`HighsMipSolverData.cpp:1859, 2112`, `HighsMipSolver.cpp:769`); here it runs on the
// batch's best-bound fractional node at each batch boundary while there is none.
// Soundness is the sub-MIP argument: a point is injected only after
// `validate_seed_incumbent` re-verifies every original row, bound and integrality.

/// `DISCOPT_MILP_FEAS_JUMP` / `DISCOPT_MILP_TRIVIAL_HEUR`: HiGHS's pre-root
/// heuristics (`bnb::feas_jump`), run once before the root LP of a top-level solve
/// with no seed. **Default ON** since the 2026-11-14 population panel (120 rows, 20 s,
/// interleaved, BLAS pinned; `highs-mip-replacement-plan.md` §9): 0 violations over
/// 336 solves, certified 11 -> 12, incumbents 63 -> 83, dual gap better/worse 11/5,
/// primal 7/9 at a median +0.2%. `=0` opts out; garbage is refused.
fn trivial_heur_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_MILP_TRIVIAL_HEUR") {
        Err(_) => true,
        Ok(v) => parse_switch("DISCOPT_MILP_TRIVIAL_HEUR", &v),
    })
}

/// `DISCOPT_MILP_FEAS_JUMP`: see [`trivial_heur_enabled`] (same panel, same default).
fn feas_jump_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_MILP_FEAS_JUMP") {
        Err(_) => true,
        Ok(v) => parse_switch("DISCOPT_MILP_FEAS_JUMP", &v),
    })
}

/// A set `0`/`1` heuristic switch; garbage is refused.
fn parse_switch(var: &str, v: &str) -> bool {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" | "" => false,
        other => panic!("{var}={other:?} is not recognized (expected 1 or 0)"),
    }
}

/// HiGHS's pre-root heuristics on the working standard form: the trivial points
/// (pure-integer models) and then feasibility jump, started from the best trivial
/// point when there is one, as HiGHS starts it from its incumbent
/// (`HighsMipSolver.cpp:187-210`). Every candidate is re-verified by
/// [`validate_seed_incumbent`]; the best verified one is returned as a seed in
/// structural space. `None` when neither flag is on, the rows cannot be put in
/// row form (a slack that is not a zero-cost singleton), or nothing verified.
#[allow(clippy::too_many_arguments)]
fn pre_root_heuristic_seed(
    csc: &SparseCols,
    m: usize,
    n: usize,
    ns: usize,
    b: &[f64],
    c: &[f64],
    l: &[f64],
    u: &[f64],
    is_int_full: &[bool],
    heur_is_int: &[bool],
    deadline: Option<std::time::Instant>,
) -> Option<Vec<f64>> {
    let (trivial_on, fj_on) = (trivial_heur_enabled(), feas_jump_enabled());
    if !(trivial_on || fj_on) || ns == 0 {
        return None;
    }
    let _t = crate::profile::Timer::new(crate::profile::Phase::PreRootHeur);
    crate::profile::incr(crate::profile::Ctr::PreRootHeurRuns);
    let fin = |v: f64| {
        if v <= -INF {
            f64::NEG_INFINITY
        } else if v >= INF {
            f64::INFINITY
        } else {
            v
        }
    };
    // Row form `lo <= A_s x <= up` (structural columns), each inequality's range
    // from its singleton slack, as `solve_presolved` builds it.
    let mut slack: Vec<Option<(usize, f64)>> = vec![None; m];
    for (j, &cj) in c.iter().enumerate().take(n).skip(ns) {
        let (ri, rv) = csc.col(j);
        let nz: Vec<(usize, f64)> = ri
            .iter()
            .zip(rv)
            .filter(|(_, &v)| v != 0.0)
            .map(|(&i, &v)| (i, v))
            .collect();
        if nz.len() != 1 || cj != 0.0 || slack[nz[0].0].is_some() {
            crate::profile::incr(crate::profile::Ctr::PreRootSkipNoRowForm);
            return None;
        }
        slack[nz[0].0] = Some((j, nz[0].1));
    }
    let (mut lo, mut up) = (vec![0.0; m], vec![0.0; m]);
    for i in 0..m {
        match slack[i] {
            None => {
                lo[i] = b[i];
                up[i] = b[i];
            }
            Some((j, sigma)) => {
                let (e1, e2) = (b[i] - sigma * fin(l[j]), b[i] - sigma * fin(u[j]));
                let (a, z) = if sigma > 0.0 { (e2, e1) } else { (e1, e2) };
                lo[i] = if a.is_nan() { f64::NEG_INFINITY } else { a };
                up[i] = if z.is_nan() { f64::INFINITY } else { z };
            }
        }
    }
    let mut row_ptr = vec![0usize; m + 1];
    for j in 0..ns {
        for &i in csc.col(j).0 {
            row_ptr[i + 1] += 1;
        }
    }
    for i in 0..m {
        row_ptr[i + 1] += row_ptr[i];
    }
    let mut next = row_ptr.clone();
    let nnz = row_ptr[m];
    let (mut row_idx, mut row_val) = (vec![0usize; nnz], vec![0.0; nnz]);
    for j in 0..ns {
        let (ri, rv) = csc.col(j);
        for (&i, &v) in ri.iter().zip(rv) {
            row_idx[next[i]] = j;
            row_val[next[i]] = v;
            next[i] += 1;
        }
    }
    let ls: Vec<f64> = l[..ns].iter().map(|&v| fin(v)).collect();
    let us: Vec<f64> = u[..ns].iter().map(|&v| fin(v)).collect();
    let model = crate::bnb::feas_jump::RowModel {
        row_ptr: &row_ptr,
        row_idx: &row_idx,
        row_val: &row_val,
        lo: &lo,
        up: &up,
        l: &ls,
        u: &us,
        c: &c[..ns],
        is_int: &is_int_full[..ns],
    };
    let validate = |x: &[f64]| validate_seed_incumbent(x, ns, heur_is_int, csc, b, c, l, u, m, n);
    let mut best: Option<(Vec<f64>, f64)> = None;
    let keep = |cand: (Vec<f64>, f64), best: &mut Option<(Vec<f64>, f64)>| {
        if best.as_ref().is_none_or(|(_, v)| cand.1 < *v) {
            *best = Some(cand);
        }
    };
    if trivial_on {
        for p in crate::bnb::feas_jump::trivial_points(&model) {
            crate::profile::incr(crate::profile::Ctr::TrivialFound);
            if let Some(v) = validate(&p) {
                crate::profile::incr(crate::profile::Ctr::TrivialAccepted);
                keep(v, &mut best);
            }
        }
    }
    if fj_on {
        crate::profile::incr(crate::profile::Ctr::FeasJumpRuns);
        let start = best.as_ref().map(|(x, _)| x.clone());
        let stop = || deadline.is_some_and(|d| std::time::Instant::now() >= d);
        if let Some((x, _effort)) =
            crate::bnb::feas_jump::feasibility_jump(&model, start.as_deref(), stop)
        {
            crate::profile::incr(crate::profile::Ctr::FeasJumpFound);
            if let Some(v) = validate(&x) {
                crate::profile::incr(crate::profile::Ctr::FeasJumpAccepted);
                keep(v, &mut best);
            }
        }
    }
    best.map(|(x, _)| x)
}

/// `DISCOPT_MILP_RAND_ROUND`, read once. Default ON since the stage 1d-5 graduation panel (`docs/dev/flag-retirement-audit.md`); `0` opts out.
/// Garbage is refused.
fn rand_round_enabled() -> bool {
    if crate::lp::cmir::legacy_defaults() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_MILP_RAND_ROUND").unwrap_or_default();
        parse_rand_round(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

fn parse_rand_round(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        // Default ON since stage 1d-5's graduation panel; `0` opts out.
        "" | "1" | "true" | "yes" => Ok(true),
        "0" | "false" | "no" => Ok(false),
        other => Err(format!(
            "DISCOPT_MILP_RAND_ROUND={other:?} is not recognized (expected 1/true/yes or \
             0/false/no). Refusing rather than silently picking an arm."
        )),
    }
}

/// Fix-and-propagate work budget per rounding attempt, in matrix nonzeros touched
/// (`fixes / stride × nnz`): integers are fixed in strides so the full-box FBBT runs
/// at most `RAND_ROUND_WORK / nnz` times. HiGHS propagates incrementally after every
/// fix; a stride of 1 matches it whenever the budget allows.
const RAND_ROUND_WORK: usize = 20_000_000;

/// Up/down locks of the structural columns (HiGHS `uplocks`/`downlocks`): the number
/// of rows that moving the column up (down) can violate. A row `Σ a_j x_j + c_s s = b`
/// with a continuous single-entry slack `s` absorbs a move of `x_j` unless the bound
/// `s` would have to move toward is finite; a row without such a slack locks both ways.
fn rounding_locks(base: &SubMipBase, ns: usize) -> (Vec<u32>, Vec<u32>) {
    let (cp, ri, vals) = base.csc.raw();
    // Each row's absorbing slack: (coefficient, lower, upper).
    let mut slack: Vec<Option<(f64, f64, f64)>> = vec![None; base.m];
    for k in ns..base.n {
        if cp[k + 1] - cp[k] == 1 && !base.is_int_full[k] {
            let r = ri[cp[k]];
            if slack[r].is_none() {
                slack[r] = Some((vals[cp[k]], base.l[k], base.u[k]));
            }
        }
    }
    let (mut up, mut down) = (vec![0u32; ns], vec![0u32; ns]);
    for j in 0..ns {
        for idx in cp[j]..cp[j + 1] {
            let a = vals[idx];
            if a == 0.0 {
                continue;
            }
            match slack[ri[idx]] {
                None => {
                    up[j] += 1;
                    down[j] += 1;
                }
                Some((cs, sl, su)) => {
                    // x_j up by d needs s to move by -a d / cs.
                    let s_up_when_x_up = -a / cs > 0.0;
                    let (lim_up, lim_down) = (su < INF, sl > -INF);
                    if if s_up_when_x_up { lim_up } else { lim_down } {
                        up[j] += 1;
                    }
                    if if s_up_when_x_up { lim_down } else { lim_up } {
                        down[j] += 1;
                    }
                }
            }
        }
    }
    (up, down)
}

/// Deterministic uniform draw in `[0, 1)` (splitmix64).
fn rr_uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// One HiGHS randomized-rounding attempt from relaxation point `node_x`. Returns a
/// re-validated feasible point `(x over the structural columns, obj incl. obj_const)`.
#[allow(clippy::too_many_arguments)]
fn try_randomized_rounding(
    base: &SubMipBase,
    locks: &(Vec<u32>, Vec<u32>),
    obj_const: f64,
    ns: usize,
    is_int: &[bool],
    node_x: &[f64],
    seed: u64,
    opts: &MilpOptions,
    deadline: Option<std::time::Instant>,
) -> Option<(Vec<f64>, f64)> {
    if node_x.len() < ns {
        return None;
    }
    let _t = crate::profile::Timer::new(crate::profile::Phase::RandRound);
    crate::profile::incr(crate::profile::Ctr::RandRoundRuns);
    let feastol = opts.simplex.tol.max(1e-6);
    let mut rng = seed ^ 0xD1B5_4A32_D192_ED03;
    let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
    let mut value = |j: usize| {
        let x = node_x[j];
        if locks.0[j] == 0 {
            (x - feastol).ceil()
        } else if locks.1[j] == 0 {
            (x + feastol).floor()
        } else {
            (x + 0.1 + 0.8 * rr_uniform(&mut rng)).floor()
        }
    };
    match fix_and_complete(
        base, obj_const, ns, is_int, &ints, &mut value, opts, deadline,
    ) {
        Ok(found) => {
            crate::profile::incr(crate::profile::Ctr::RandRoundFound);
            Some(found)
        }
        Err(FixFail::PropInfeasible) => {
            crate::profile::incr(crate::profile::Ctr::RandRoundPropInfeas);
            None
        }
        Err(FixFail::LpFailed) => {
            crate::profile::incr(crate::profile::Ctr::RandRoundLpFail);
            None
        }
        Err(FixFail::Rejected) => {
            crate::profile::incr(crate::profile::Ctr::RandRoundRejected);
            None
        }
        Err(FixFail::NoTime) => None,
    }
}

/// `DISCOPT_MILP_ROOT_ROUND_BOUND`: floor the root node at the NS bound of each
/// finished root separation round's LP (HiGHS updates its lower bound from every
/// root round's LP). Bound-changing only where the tree's own root bound is weaker
/// than an earlier round's (after cut cleanup) or missing (a deadline stopped the
/// post-loop root solve); sound either way, since NS is rigorous for any dual.
/// **Default ON** since the 2026-11-15 population panel (bundled with
/// `DISCOPT_LP_PERTURB_PRIMAL_CLEANUP`; `data/highs-parity/population/
/// population_panel_s3.*`): 0 violations over 336 solves, certified 13 -> 14, rows
/// with a bound 99 -> 103. `=0` opts out; garbage is refused.
fn root_round_bound_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_MILP_ROOT_ROUND_BOUND") {
        Err(_) => true,
        Ok(v) => parse_switch("DISCOPT_MILP_ROOT_ROUND_BOUND", &v),
    })
}

/// `DISCOPT_MILP_ROOT_ROUND_LADDER`: certify a root separation round's LP through
/// the node NS ladder ([`ns_ladder`]) where the bare NS bound abstains, so a
/// root loop stopped by its budget still leaves a bound (highs-mip-replacement-plan
/// 8.33: neos6 under a longer root, 18 of 18 rounds abstained and the solve ended
/// with none). Sound by the ladder's own argument. **Default ON** since its §5 panel
/// (8.34: 0 problems over 336 solves, neutral at today's root budget, fires on 55 of
/// 112 models at no measurable cost; graduated as a prerequisite of a longer root
/// loop); `=0` opts out. Read per solve, refusing garbage.
fn root_round_ladder_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_ROOT_ROUND_LADDER") {
        Err(_) => true,
        Ok(v) => parse_switch("DISCOPT_MILP_ROOT_ROUND_LADDER", &v),
    }
}

/// `DISCOPT_MILP_ROOT_GAP_EXIT`: end the root separation loop once the certified
/// root bound closes the gap to the incumbent (HiGHS `checkLimits` in its root loop).
/// **Default ON** since its §5 panel (highs-mip-replacement-plan 8.35: 0 problems over
/// 336 solves, certified 19 = 19, rows both arms certify 129.5 -> 103.2 s); `=0` opts
/// out. Read per solve, refusing garbage.
fn root_gap_exit_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_ROOT_GAP_EXIT") {
        Err(_) => true,
        Ok(v) => parse_switch("DISCOPT_MILP_ROOT_GAP_EXIT", &v),
    }
}

/// `DISCOPT_MILP_CENTRAL_ROUNDING`: HiGHS's central rounding at the root (default
/// OFF until its population panel). Garbage is refused.
fn central_rounding_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_MILP_CENTRAL_ROUNDING") {
        Err(_) => false,
        Ok(v) => parse_switch("DISCOPT_MILP_CENTRAL_ROUNDING", &v),
    })
}

/// HiGHS uses the analytic centre after this many root separation rounds
/// (`HighsMipSolverData.cpp:2202`, `nseparounds >= 5`), or at the end of the root
/// when the loop stops sooner (`:2312`).
const CENTRAL_ROUNDING_AFTER_ROUNDS: usize = 5;

/// Share of the remaining wall budget the analytic centre and the rounding may use
/// (discopt's addition: HiGHS computes the centre in a parallel task with only an
/// iteration limit).
const CENTRAL_ROUNDING_TIME_SHARE: f64 = 0.1;

/// HiGHS's central rounding (`HighsPrimalHeuristics::centralRounding` /
/// `linesearchRounding`, `HighsPrimalHeuristics.cpp:1061-1115, 1697-1714`): the analytic
/// centre of the base relaxation (`lp::analytic_center`), then rounding along the
/// segment from the first root LP point to it. At each step every integer column is
/// rounded up when nothing locks it up, down when nothing locks it down, and to the
/// nearest integer of the convex combination otherwise; the step advances to the next
/// alpha at which some column's rounding changes. Each rounded point goes through
/// [`fix_and_complete`] and the first that completes and verifies is returned.
#[allow(clippy::too_many_arguments)]
fn try_central_rounding(
    base: &SubMipBase,
    locks: &(Vec<u32>, Vec<u32>),
    obj_const: f64,
    ns: usize,
    is_int: &[bool],
    first_lp_x: &[f64],
    opts: &MilpOptions,
    deadline: Option<std::time::Instant>,
) -> Option<(Vec<f64>, f64)> {
    if first_lp_x.len() < ns {
        return None;
    }
    let _t = crate::profile::Timer::new(crate::profile::Phase::CentralRounding);
    crate::profile::incr(crate::profile::Ctr::CentralRoundingRuns);
    let local = deadline.map(|d| {
        let left = d.saturating_duration_since(std::time::Instant::now());
        std::time::Instant::now() + left.mul_f64(CENTRAL_ROUNDING_TIME_SHARE)
    });
    let center = crate::lp::analytic_center::analytic_center(
        &base.csc,
        base.m,
        base.n,
        &base.b,
        &base.l,
        &base.u,
        crate::lp::analytic_center::MAX_ITER,
        local,
    );
    let Some(center) = center else {
        crate::profile::incr(crate::profile::Ctr::CentralRoundingNoCenter);
        return None;
    };
    crate::profile::incr(crate::profile::Ctr::CentralRoundingCenters);
    let p2 = &center.x[..ns];
    let p1 = &first_lp_x[..ns];
    let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
    let (found, tries) = linesearch_rounding(
        base, locks, obj_const, ns, is_int, &ints, p1, p2, opts, local,
    );
    crate::profile::incr_by(crate::profile::Ctr::CentralRoundingTries, tries as u64);
    if found.is_some() {
        crate::profile::incr(crate::profile::Ctr::CentralRoundingFound);
    }
    found
}

/// HiGHS `linesearchRounding` (`HighsPrimalHeuristics.cpp`, 1.16.1 `:1053-1107`): round
/// along the segment from `p1` to `p2`. At each step every integer column is rounded up
/// when nothing locks it up, down when nothing locks it down, and to the nearest integer
/// of the convex combination otherwise; the step advances to the next alpha at which
/// some column's rounding changes. Each rounded point goes through [`fix_and_complete`]
/// (HiGHS `tryRoundedPoint`); the first that completes and verifies is returned, with
/// the number of points tried.
#[allow(clippy::too_many_arguments)]
fn linesearch_rounding(
    base: &SubMipBase,
    locks: &(Vec<u32>, Vec<u32>),
    obj_const: f64,
    ns: usize,
    is_int: &[bool],
    ints: &[usize],
    p1: &[f64],
    p2: &[f64],
    opts: &MilpOptions,
    local: Option<std::time::Instant>,
) -> (Option<(Vec<f64>, f64)>, usize) {
    let feastol = opts.simplex.tol.max(1e-6);
    let mut rounded = vec![0.0; ns];
    let mut alpha = 0.0f64;
    let mut tries = 0usize;
    while alpha < 1.0 {
        if local.is_some_and(|d| std::time::Instant::now() >= d) {
            return (None, tries);
        }
        let mut next_alpha = 1.0f64;
        let mut reached_p2 = true;
        for &j in ints {
            if locks.0[j] == 0 {
                rounded[j] = (p1[j].max(p2[j]) - feastol).ceil();
                continue;
            }
            if locks.1[j] == 0 {
                rounded[j] = (p1[j].min(p2[j]) + feastol).floor();
                continue;
            }
            let comb = (1.0 - alpha) * p1[j] + alpha * p2[j];
            let int_p2 = (p2[j] + 0.5).floor();
            rounded[j] = (comb + 0.5).floor();
            if rounded[j] == int_p2 {
                continue;
            }
            reached_p2 = false;
            let t = (rounded[j] + 0.5 + feastol - p1[j]) / (p2[j] - p1[j]).abs();
            if t < next_alpha && t > alpha + 1e-2 {
                next_alpha = t;
            }
        }
        tries += 1;
        let mut value = |j: usize| rounded[j];
        if let Ok(found) =
            fix_and_complete(base, obj_const, ns, is_int, ints, &mut value, opts, local)
        {
            return (Some(found), tries);
        }
        if reached_p2 {
            return (None, tries);
        }
        alpha = next_alpha;
    }
    (None, tries)
}

/// `DISCOPT_MILP_FEASIBILITY_PUMP`: HiGHS's root feasibility pump
/// ([`try_feasibility_pump`]) when the root ends without an incumbent (#2231). Default
/// ON since its §5 panel (2026-12-05, 112 pairs at 20 s: 0 problems, certified 19 -> 20,
/// incumbents 88 -> 89, mean gap 0.488 -> 0.484, wall +1%); `=0` is the opt-out. Read
/// per solve, refusing garbage.
fn feasibility_pump_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_FEASIBILITY_PUMP") {
        Err(_) => true,
        Ok(v) => parse_switch("DISCOPT_MILP_FEASIBILITY_PUMP", &v),
    }
}

/// Share of the remaining wall budget the pump may use (discopt's addition: HiGHS
/// bounds it by LP iterations only, which are kept below as well).
const FEASIBILITY_PUMP_TIME_SHARE: f64 = 0.1;

/// HiGHS's feasibility pump (`HighsPrimalHeuristics::feasibilityPump`,
/// `HighsPrimalHeuristics.cpp` 1.16.1 `:1570-1678`; HiGHS is MIT licensed, Copyright (c)
/// HiGHS, license text in `THIRD_PARTY_NOTICES.md`), run at the end of the root when
/// there is no incumbent (`HighsMipSolverData::evaluateRootNode`). Starting from the LP
/// optimum, while the LP point has fractional integers:
///
/// 1. round each integer column to `floor(x + U(0.4, 0.6))`, clamped into the bounds that
///    propagating the earlier roundings left ([`IncProp`], HiGHS's `localdom`);
/// 2. a rounded point seen before is a cycle: up to twice, flip 10 random integer columns
///    (toward the LP point, or to a bound when it equals it); still a cycle, stop;
/// 3. [`linesearch_rounding`] from the LP point to the rounded point; a verified point
///    ends the pump;
/// 4. stop after `1000 + 5 * root_iters` LP iterations;
/// 5. set the objective to `-1` on integer columns whose LP value is at or above the
///    rounded value and `+1` on the others (`0` where a lock is zero), each with a
///    `U(-1e-4, 1e-4)` perturbation, and re-solve warm with a limit of `5 * root_iters`
///    iterations.
///
/// An LP point with no fractional integer is the pump's own incumbent. Every point is
/// re-verified on the original rows ([`validate_seed_incumbent`]).
///
/// Departures from HiGHS: the LP is the base relaxation without the root cuts; the
/// average root LP iteration count is the iteration count of this pump's first LP
/// solve; a wall-clock share bounds it too; and an LP solve that ends without an
/// optimal status ends the pump (HiGHS carries on with whatever point the LP left).
/// Step 5's signs are HiGHS's as written (they move the LP away from the rounded point,
/// not toward it as the textbook distance objective does); a faithful baseline first.
#[allow(clippy::too_many_arguments)]
fn try_feasibility_pump(
    base: &SubMipBase,
    locks: &(Vec<u32>, Vec<u32>),
    obj_const: f64,
    ns: usize,
    is_int: &[bool],
    opts: &MilpOptions,
    deadline: Option<std::time::Instant>,
    seed: u64,
) -> Option<(Vec<f64>, f64)> {
    crate::profile::incr(crate::profile::Ctr::FeasPumpRuns);
    let local = deadline.map(|d| {
        let left = d.saturating_duration_since(std::time::Instant::now());
        std::time::Instant::now() + left.mul_f64(FEASIBILITY_PUMP_TIME_SHARE)
    });
    let feastol = opts.simplex.tol.max(1e-6);
    let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
    if ints.is_empty() {
        return None;
    }
    let mut simplex = opts.simplex.clone();
    simplex.deadline = match (simplex.deadline, local) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let _dse_carry = crate::lp::simplex::dual::DseCarryScope::enter();
    let mut sol = solve_lp_root_csc(
        &base.csc, base.m, base.n, &base.c, &base.l, &base.u, &base.b, &simplex,
    );
    if sol.status != LpStatus::Optimal || sol.x.len() < ns {
        return None;
    }
    let root_iters = sol.iters.max(1);
    let mut total_iters = sol.iters;
    simplex.max_iter = 5 * root_iters;
    let mut rng = seed ^ 0x5EED_F00D_CAFE_D00D;
    let uniform = |lo: f64, hi: f64, rng: &mut u64| lo + (hi - lo) * rr_uniform(rng);
    let mut cost = vec![0.0; base.n];
    let template = IncProp::new(
        &base.csc,
        base.m,
        base.n,
        &base.b,
        &base.is_int_full,
        &base.l,
        &base.u,
    );
    let mut seen: HashSet<Vec<i64>> = HashSet::new();
    let fractional = |x: &[f64]| ints.iter().any(|&j| (x[j] - x[j].round()).abs() > feastol);
    while fractional(&sol.x) {
        if local.is_some_and(|d| std::time::Instant::now() >= d) {
            return None;
        }
        crate::profile::incr(crate::profile::Ctr::FeasPumpRounds);
        let lpsol = sol.x.clone();
        let mut rounded = lpsol[..ns].to_vec();
        let mut refpoint: Vec<i64> = Vec::with_capacity(ints.len());
        let mut prop = template.clone();
        let mut dom_ok = true;
        for &j in &ints {
            let (lo, hi) = if dom_ok {
                (prop.l[j], prop.u[j])
            } else {
                (base.l[j], base.u[j])
            };
            let v = (rounded[j] + uniform(0.4, 0.6, &mut rng))
                .floor()
                .max(lo)
                .min(hi);
            rounded[j] = v;
            refpoint.push(v as i64);
            if dom_ok && !prop.set(j, v, v) {
                dom_ok = false;
            }
        }
        let mut cycle = !seen.insert(refpoint.clone());
        for _ in 0..2 {
            if !cycle {
                break;
            }
            for _ in 0..10 {
                let pos = ((rr_uniform(&mut rng) * ints.len() as f64) as usize).min(ints.len() - 1);
                let j = ints[pos];
                rounded[j] = if rounded[j] > lpsol[j] {
                    lpsol[j].floor()
                } else if rounded[j] < lpsol[j] {
                    lpsol[j].ceil()
                } else if rounded[j] < base.u[j] {
                    base.u[j]
                } else {
                    base.l[j]
                };
                refpoint[pos] = rounded[j] as i64;
            }
            cycle = !seen.insert(refpoint.clone());
        }
        if cycle {
            crate::profile::incr(crate::profile::Ctr::FeasPumpCycles);
            return None;
        }
        let (found, _) = linesearch_rounding(
            base,
            locks,
            obj_const,
            ns,
            is_int,
            &ints,
            &lpsol[..ns],
            &rounded,
            opts,
            local,
        );
        if let Some(f) = found {
            crate::profile::incr(crate::profile::Ctr::FeasPumpFound);
            return Some(f);
        }
        if total_iters >= 1000 + 5 * root_iters {
            break;
        }
        for &j in &ints {
            cost[j] = if locks.0[j] == 0 || locks.1[j] == 0 {
                0.0
            } else if lpsol[j] > rounded[j] - feastol {
                -1.0 + uniform(-1e-4, 1e-4, &mut rng)
            } else {
                1.0 + uniform(-1e-4, 1e-4, &mut rng)
            };
        }
        let lp = LpView {
            a: &[],
            m: base.m,
            n: base.n,
            c: &cost,
            l: &base.l,
            u: &base.u,
        };
        let next = solve_lp_warm_scaled_csc(&lp, &base.b, &sol.basis, &simplex, &base.csc);
        crate::profile::incr_by(crate::profile::Ctr::FeasPumpLpIters, next.iters as u64);
        if next.iters == 0 || next.status != LpStatus::Optimal || next.x.len() < ns {
            break;
        }
        total_iters += next.iters;
        sol = next;
    }
    if fractional(&sol.x) {
        return None;
    }
    let (x, obj) = validate_seed_incumbent(
        &sol.x[..ns],
        ns,
        is_int,
        &base.csc,
        &base.b,
        &base.c,
        &base.l,
        &base.u,
        base.m,
        base.n,
    )?;
    crate::profile::incr(crate::profile::Ctr::FeasPumpFound);
    Some((x, obj + obj_const))
}

/// Why [`fix_and_complete`] produced no point.
enum FixFail {
    /// Propagating the fixings proved the box empty.
    PropInfeasible,
    /// The completion LP over the remaining columns was not `Optimal`.
    LpFailed,
    /// The completed point failed re-verification on the original rows.
    Rejected,
    /// The deadline had passed before the completion LP.
    NoTime,
}

/// HiGHS's `tryRoundedPoint` step shared by randomized and central rounding: fix
/// each integer column in `ints` (in order) at `value(j)`, clamped into its current
/// (propagated) bounds, propagate, solve the LP over the remaining columns on the
/// BASE problem and re-verify the point on the original rows. `value` is called
/// once per column, in `ints` order, so a randomized caller's draws are unchanged.
#[allow(clippy::too_many_arguments)]
fn fix_and_complete(
    base: &SubMipBase,
    obj_const: f64,
    ns: usize,
    is_int: &[bool],
    ints: &[usize],
    value: &mut dyn FnMut(usize) -> f64,
    opts: &MilpOptions,
    deadline: Option<std::time::Instant>,
) -> Result<(Vec<f64>, f64), FixFail> {
    // A deadline-bounded heuristic: how far it gets depends on the clock, so the DSE
    // weights it stores must not reach the solves after it (`DseCarryScope`).
    let _dse_carry = crate::lp::simplex::dual::DseCarryScope::enter();
    let nnz = base.csc.raw().2.len().max(1);
    let stride = (ints.len() * nnz).div_ceil(RAND_ROUND_WORK).max(1);
    let (mut sl, mut su) = (base.l.clone(), base.u.clone());
    if crate::lp::cmir::root_cmir_mode().on() {
        let mut prop = IncProp::new(
            &base.csc,
            base.m,
            base.n,
            &base.b,
            &base.is_int_full,
            &sl,
            &su,
        );
        for &j in ints {
            let v = value(j).min(prop.u[j]).max(prop.l[j]);
            if !prop.set(j, v, v) {
                return Err(FixFail::PropInfeasible);
            }
        }
        sl = prop.l;
        su = prop.u;
    } else {
        for (k, &j) in ints.iter().enumerate() {
            let v = value(j).min(su[j]).max(sl[j]);
            sl[j] = v;
            su[j] = v;
            if (k + 1) % stride == 0 || k + 1 == ints.len() {
                let pr = fbbt_rows_exact(
                    &base.csc,
                    base.m,
                    base.n,
                    &sl,
                    &su,
                    &base.b,
                    &base.is_int_full,
                    opts.simplex.tol,
                );
                if pr.infeasible {
                    return Err(FixFail::PropInfeasible);
                }
                sl = pr.l;
                su = pr.u;
            }
        }
    }
    let mut simplex = opts.simplex.clone();
    if let Some(d) = deadline {
        let left = d.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return Err(FixFail::NoTime);
        }
        simplex.deadline = Some(std::time::Instant::now() + left.mul_f64(0.25));
    }
    let sol = solve_lp_root_csc(
        &base.csc, base.m, base.n, &base.c, &sl, &su, &base.b, &simplex,
    );
    if sol.status != LpStatus::Optimal || sol.x.len() < ns {
        return Err(FixFail::LpFailed);
    }
    match validate_seed_incumbent(
        &sol.x[..ns],
        ns,
        is_int,
        &base.csc,
        &base.b,
        &base.c,
        &base.l,
        &base.u,
        base.m,
        base.n,
    ) {
        Some((x, obj)) => Ok((x, obj + obj_const)),
        None => Err(FixFail::Rejected),
    }
}

/// `DISCOPT_MILP_DIVE_BACKTRACK`: the RENS/RINS dive of [`try_rens_highs`] branches
/// and backtracks as HiGHS's does (`HighsPrimalHeuristics::RENS`/`RINS` on a
/// `HighsSearch`). Each bound change is one decision (`x_j >= v` or `x_j <= v`) with
/// an undo log. A node proved infeasible, by propagation or by its LP, flips the most
/// recent untried decision, up to 10 times. Today's dive instead reverts the whole
/// batch and stops. Measured 2026-11-15 on 10teams: every RENS neighbourhood the
/// current dive built was proved infeasible by its sub-MIP. Changes which
/// neighbourhood a heuristic searches, never a bound. Default OFF until its panel;
/// garbage is refused.
fn dive_backtrack_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_MILP_DIVE_BACKTRACK") {
        Err(_) => false,
        Ok(v) => parse_switch("DISCOPT_MILP_DIVE_BACKTRACK", &v),
    })
}

/// The dive's propagation: the box after propagating `l`/`u`, or `None` (infeasible).
type DiveProp<'a> = dyn Fn(&[f64], &[f64]) -> Option<(Vec<f64>, Vec<f64>)> + 'a;

/// The read-only inputs of [`dive_with_backtracking`].
struct DiveCtx<'a> {
    cut: &'a SubMipBase,
    order: &'a [usize],
    inc: Option<(&'a [f64], f64)>,
    node_x: &'a [f64],
    root_x: Option<&'a [f64]>,
    ns: usize,
    ft: f64,
    target: f64,
    min_rate_rins: f64,
    simplex: &'a SimplexOptions,
    dive_deadline: std::time::Instant,
}

/// One branching decision of the dive: `x_j >= val` (`lower`) or `x_j <= val`, with
/// the bounds it (and its propagation) changed, to restore on backtracking.
struct DiveDecision {
    j: usize,
    lower: bool,
    val: f64,
    flipped: bool,
    undo: Vec<(usize, f64, f64)>,
}

/// HiGHS's RENS/RINS dive with backtracking (see [`dive_backtrack_enabled`]). Leaves
/// `l`/`u` at the dive's last feasible node (never at a node proved infeasible); the
/// caller solves the sub-MIP over that box.
#[allow(clippy::too_many_arguments)]
fn dive_with_backtracking(
    l: &mut Vec<f64>,
    u: &mut Vec<f64>,
    x: &mut [f64],
    basis: &mut Option<Basis>,
    prop: &DiveProp<'_>,
    rate: &dyn Fn(&[f64], &[f64]) -> f64,
    cx: DiveCtx<'_>,
) {
    const MAX_BACKTRACKS: usize = 10;
    let mut stack: Vec<DiveDecision> = Vec::new();
    let mut nback = 0usize;
    // Apply one decision and propagate. `false`: the node is infeasible; the decision
    // is still recorded (flipped later) and `l`/`u` are as before it.
    let decide = |l: &mut Vec<f64>,
                  u: &mut Vec<f64>,
                  stack: &mut Vec<DiveDecision>,
                  j: usize,
                  lower: bool,
                  val: f64,
                  flipped: bool|
     -> bool {
        let (ol, ou) = (l[j], u[j]);
        let (before_l, before_u) = (l.clone(), u.clone());
        if lower {
            l[j] = val;
        } else {
            u[j] = val;
        }
        match prop(l, u) {
            Some((pl, pu)) => {
                let undo: Vec<(usize, f64, f64)> = (0..pl.len())
                    .filter(|&c| pl[c] != before_l[c] || pu[c] != before_u[c])
                    .map(|c| (c, before_l[c], before_u[c]))
                    .collect();
                *l = pl;
                *u = pu;
                stack.push(DiveDecision {
                    j,
                    lower,
                    val,
                    flipped,
                    undo,
                });
                true
            }
            None => {
                l[j] = ol;
                u[j] = ou;
                stack.push(DiveDecision {
                    j,
                    lower,
                    val,
                    flipped,
                    undo: Vec::new(),
                });
                false
            }
        }
    };
    // HiGHS `HighsSearch::backtrack`: undo decisions back to the most recent untried
    // one and take its other side. `false`: nothing left to try (or the backtrack
    // budget is spent); `l`/`u` are then at the last ancestor reached.
    let backtrack = |l: &mut Vec<f64>,
                     u: &mut Vec<f64>,
                     stack: &mut Vec<DiveDecision>,
                     nback: &mut usize|
     -> bool {
        while let Some(d) = stack.pop() {
            for &(c, ol, ou) in d.undo.iter().rev() {
                l[c] = ol;
                u[c] = ou;
            }
            if d.flipped {
                continue;
            }
            *nback += 1;
            if *nback > MAX_BACKTRACKS {
                return false;
            }
            let (lower, val) = if d.lower {
                (false, d.val - 1.0)
            } else {
                (true, d.val + 1.0)
            };
            if (lower && val > u[d.j]) || (!lower && val < l[d.j]) {
                continue; // the other side is empty: that node is infeasible too
            }
            if decide(l, u, stack, d.j, lower, val, true) {
                crate::profile::incr(crate::profile::Ctr::SubMipDiveBacktracks);
                return true;
            }
        }
        false
    };
    let ft = cx.ft;
    let mut fixtolpsol = cx.inc.is_some();
    let mut need_lp = false;
    for _ in 0..200 {
        if std::time::Instant::now() >= cx.dive_deadline {
            break;
        }
        if need_lp {
            // HiGHS `evaluateNode`: the node LP over the current box.
            let lp = LpView {
                a: &[],
                m: cx.cut.m,
                n: cx.cut.n,
                c: &cx.cut.c,
                l,
                u,
            };
            let warm = basis.is_some();
            let mut sol = match basis.as_ref() {
                Some(bs) => solve_lp_warm_scaled_csc(&lp, &cx.cut.b, bs, cx.simplex, &cx.cut.csc),
                None => solve_lp_root_csc(
                    &cx.cut.csc,
                    cx.cut.m,
                    cx.cut.n,
                    &cx.cut.c,
                    l,
                    u,
                    &cx.cut.b,
                    cx.simplex,
                ),
            };
            if warm && !matches!(sol.status, LpStatus::Optimal | LpStatus::Infeasible) {
                sol = solve_lp_root_csc(
                    &cx.cut.csc,
                    cx.cut.m,
                    cx.cut.n,
                    &cx.cut.c,
                    l,
                    u,
                    &cx.cut.b,
                    cx.simplex,
                );
            }
            if sol.status == LpStatus::Infeasible {
                if !backtrack(l, u, &mut stack, &mut nback) {
                    break;
                }
                continue;
            }
            if sol.status != LpStatus::Optimal || sol.x.len() < cx.ns {
                break; // undecided: stop diving at this node
            }
            x.copy_from_slice(&sol.x[..cx.ns]);
            if sol.basis.basic_vars.len() == cx.cut.m && sol.basis.col_status.len() == cx.cut.n {
                *basis = Some(sol.basis);
            }
        }
        let fixing = rate(l, u);
        if fixing >= cx.target || nback >= MAX_BACKTRACKS {
            break;
        }
        let stop_rate = (1.0 - (1.0 - fixing) * 0.9).min(cx.target);
        let mut branched = 0usize;
        let mut infeasible = false;
        if let (Some((ix, _)), true) = (cx.inc, fixtolpsol) {
            let any_frac_agree = cx.order.iter().any(|&j| {
                l[j] < u[j]
                    && (x[j] - x[j].round()).abs() > ft
                    && (cx.node_x[j] - ix[j]).abs() <= ft
            });
            if !any_frac_agree {
                'fix: for &j in cx.order {
                    if l[j] >= u[j] || (x[j] - ix[j]).abs() > ft {
                        continue;
                    }
                    let v = x[j].round().min(u[j]).max(l[j]);
                    for lower in [true, false] {
                        let needed = if lower { l[j] < v } else { u[j] > v };
                        if !needed {
                            continue;
                        }
                        branched += 1;
                        if !decide(l, u, &mut stack, j, lower, v, false) {
                            infeasible = true;
                            break 'fix;
                        }
                    }
                    if rate(l, u) >= stop_rate {
                        break;
                    }
                }
                if !infeasible && branched == 0 {
                    if rate(l, u) >= cx.min_rate_rins {
                        break;
                    }
                    fixtolpsol = false;
                }
            }
        }
        if cx.inc.is_none() && !infeasible {
            'box_: for &j in cx.order {
                if l[j] >= u[j] {
                    continue;
                }
                let down = (x[j] + ft).floor().min(u[j]);
                let up = (x[j] - ft).ceil().max(l[j]);
                if l[j] < down {
                    branched += 1;
                    if !decide(l, u, &mut stack, j, true, down, false) {
                        infeasible = true;
                        break 'box_;
                    }
                }
                if u[j] > up {
                    branched += 1;
                    if !decide(l, u, &mut stack, j, false, up, false) {
                        infeasible = true;
                        break 'box_;
                    }
                }
                if rate(l, u) >= stop_rate {
                    break;
                }
            }
        }
        if !infeasible && branched == 0 {
            let rins_lp = fixtolpsol && cx.inc.is_some();
            let fixval = |j: usize, l: &[f64], u: &[f64]| {
                if rins_lp {
                    return (cx.node_x[j] + 0.5).floor().min(u[j]).max(l[j]);
                }
                let xv = x[j];
                let rc = cx.root_x.map_or(0.0, |r| xv - r[j]);
                let v = if rc >= 0.4 {
                    xv.ceil()
                } else if rc <= -0.4 {
                    xv.floor()
                } else if cx.cut.c[j] > 0.0 {
                    xv.ceil()
                } else if cx.cut.c[j] < 0.0 {
                    xv.floor()
                } else {
                    (xv + 0.5).floor()
                };
                v.min(u[j]).max(l[j])
            };
            let mut frac: Vec<(f64, usize)> = cx
                .order
                .iter()
                .copied()
                .filter(|&j| l[j] < u[j] && (x[j] - x[j].round()).abs() > ft)
                .filter(|&j| {
                    !rins_lp
                        || cx
                            .inc
                            .is_some_and(|(ix, _)| (cx.node_x[j] - ix[j]).abs() <= ft)
                })
                .map(|j| ((fixval(j, l, u) - x[j]).abs(), j))
                .collect();
            frac.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut change = 0.0;
            for (_, j) in frac {
                if l[j] >= u[j] {
                    continue;
                }
                let v = fixval(j, l, u);
                // HiGHS branches one side: up to `v` when rounding up, else down.
                let lower = v > x[j];
                branched += 1;
                if !decide(l, u, &mut stack, j, lower, v, false) {
                    infeasible = true;
                    break;
                }
                if rate(l, u) >= cx.target {
                    break;
                }
                change += (v - x[j]).abs();
                if change >= 0.5 {
                    break;
                }
            }
        }
        if infeasible {
            if !backtrack(l, u, &mut stack, &mut nback) {
                break;
            }
            need_lp = true;
            continue;
        }
        if branched == 0 {
            break;
        }
        need_lp = true;
    }
}

/// Gap plan P3 (under `DISCOPT_MILP_ROOT_CMIR`): HiGHS's RENS (`HighsPrimalHeuristics.cpp:394-640`).
///
/// 1. Neighbourhood dive (`:430-570`): restrict every integer to `[floor, ceil]` of the
///    LP point and propagate; when nothing is restricted, fix the fractional integers in
///    order of `|fixval - x|` (`calcFixVal`, `:377`) until the cumulative change reaches
///    0.5, propagate, re-solve the LP, repeat until the fixing rate reaches the target
///    (0.6, `determineTargetFixingRate` with no observations, `:249`).
/// 2. Sub-MIP (`solveSubMip`, `:77-140`) over the post-root LP **with its tight root cuts**
///    (`heurlp.removeObsoleteRows`, `:616`; our root cleanup already keeps only those),
///    with at most 5 root separation rounds (`HighsMipSolverData.cpp:1990-1993`), no
///    strong branching (`mip_pscost_minreliable = 0`) and the node limit `200 + nodes/20`.
///
/// Sound: a returned point is re-verified against the ORIGINAL rows (`orig`) before it
/// is injected, exactly as the existing sub-MIP's are.
#[allow(clippy::too_many_arguments)]
fn try_rens_highs(
    cut: &SubMipBase,
    orig: &SubMipBase,
    order: &[usize],
    obj_const: f64,
    ns: usize,
    is_int: &[bool],
    node_x: &[f64],
    root_x: Option<&[f64]>,
    inc: Option<(&[f64], f64)>,
    start_basis: Option<&Basis>,
    opts: &MilpOptions,
    deadline: Option<std::time::Instant>,
    parent_nodes: usize,
) -> Option<(Vec<f64>, f64)> {
    // A deadline-bounded heuristic: how far it gets depends on the clock, so the DSE
    // weights it stores must not reach the solves after it (`DseCarryScope`).
    let _dse_carry = crate::lp::simplex::dual::DseCarryScope::enter();
    if node_x.len() < ns || inc.is_some_and(|(ix, _)| ix.len() < ns) {
        return None;
    }
    let ft = 1e-6;
    // RINS (`HighsPrimalHeuristics.cpp` RINS): fix towards the incumbent where the LP
    // agrees with it; stop once the fixing rate reaches 0.25.
    let mut fixtolpsol = inc.is_some();
    let min_rate_rins = 0.25;
    let target = target_fixing_rate_here();
    let t0 = std::time::Instant::now();
    let left = deadline.map_or(10.0, |d| d.saturating_duration_since(t0).as_secs_f64());
    if left <= 0.0 {
        return None;
    }
    let dive_deadline = t0 + std::time::Duration::from_secs_f64((0.1 * left).min(1.0));
    crate::profile::incr(crate::profile::Ctr::SubMipRensRun);
    let (mut l, mut u) = (cut.l.clone(), cut.u.clone());
    let free_ints: Vec<usize> = order.iter().copied().filter(|&j| l[j] < u[j]).collect();
    let n_total = free_ints.len();
    if n_total == 0 {
        return None;
    }
    let rate = |l: &[f64], u: &[f64]| {
        free_ints.iter().filter(|&&j| l[j] >= u[j]).count() as f64 / n_total as f64
    };
    let inc_on = crate::lp::cmir::root_cmir_mode().on();
    let incp = std::cell::RefCell::new(inc_on.then(|| {
        IncProp::new(
            &cut.csc,
            cut.m,
            cut.n,
            &cut.b,
            &cut.is_int_full,
            &cut.l,
            &cut.u,
        )
    }));
    let prop = |l: &[f64], u: &[f64]| {
        if let Some(p) = incp.borrow_mut().as_mut() {
            // Loosened anywhere (a restored snapshot): restart from this box.
            if (0..l.len()).any(|j| l[j] < p.l[j] || u[j] > p.u[j]) {
                *p = IncProp::new(&cut.csc, cut.m, cut.n, &cut.b, &cut.is_int_full, l, u);
                for j in 0..l.len() {
                    p.push_col(j);
                }
            } else {
                for j in 0..l.len() {
                    if l[j] > p.l[j] || u[j] < p.u[j] {
                        p.l[j] = l[j];
                        p.u[j] = u[j];
                        p.push_col(j);
                    }
                }
            }
            return p.propagate().then(|| (p.l.clone(), p.u.clone()));
        }
        let pr = fbbt_rows_exact(
            &cut.csc,
            cut.m,
            cut.n,
            l,
            u,
            &cut.b,
            &cut.is_int_full,
            opts.simplex.tol,
        );
        (!pr.infeasible).then_some((pr.l, pr.u))
    };
    let mut simplex = opts.simplex.clone();
    simplex.deadline = Some(dive_deadline);
    let mut x: Vec<f64> = node_x[..ns].to_vec();
    // Warm-start the dive from the node's optimal basis when it spans this LP (the
    // node LP and the post-root LP are the same matrix unless rows were added since).
    let mut basis: Option<Basis> = start_basis
        .filter(|b| b.basic_vars.len() == cut.m && b.col_status.len() == cut.n)
        .cloned();
    let mut fixing: f64;
    if dive_backtrack_enabled() {
        dive_with_backtracking(
            &mut l,
            &mut u,
            &mut x,
            &mut basis,
            &prop,
            &rate,
            DiveCtx {
                cut,
                order,
                inc,
                node_x,
                root_x,
                ns,
                ft,
                target,
                min_rate_rins,
                simplex: &simplex,
                dive_deadline,
            },
        );
    } else {
        for _ in 0..200 {
            if std::time::Instant::now() >= dive_deadline {
                break;
            }
            fixing = rate(&l, &u);
            if fixing >= target {
                break;
            }
            let snap = (l.clone(), u.clone());
            let mut branched = 0usize;
            let stop_rate = (1.0 - (1.0 - fixing) * 0.9).min(target);
            let mut infeasible = false;
            if let (Some((ix, _)), true) = (inc, fixtolpsol) {
                // RINS phase A: no fractional integer agrees with the incumbent at the node
                // point -> fix the integers where the current LP equals the incumbent.
                let any_frac_agree = order.iter().any(|&j| {
                    l[j] < u[j]
                        && (x[j] - x[j].round()).abs() > ft
                        && (node_x[j] - ix[j]).abs() <= ft
                });
                if !any_frac_agree {
                    for &j in order {
                        if l[j] >= u[j] || (x[j] - ix[j]).abs() > ft {
                            continue;
                        }
                        let v = x[j].round().min(u[j]).max(l[j]);
                        if l[j] < v || u[j] > v {
                            l[j] = v;
                            u[j] = v;
                            branched += 1;
                            match prop(&l, &u) {
                                Some((pl, pu)) => {
                                    l = pl;
                                    u = pu;
                                }
                                None => {
                                    infeasible = true;
                                    break;
                                }
                            }
                            if rate(&l, &u) >= stop_rate {
                                break;
                            }
                        }
                    }
                    if !infeasible && branched == 0 {
                        if rate(&l, &u) >= min_rate_rins {
                            break;
                        }
                        fixtolpsol = false;
                    }
                }
            }
            for &j in order {
                if inc.is_some() {
                    break; // RINS has no RENS box phase
                }
                if l[j] >= u[j] {
                    continue;
                }
                let down = (x[j] + ft).floor().min(u[j]);
                let up = (x[j] - ft).ceil().max(l[j]);
                let mut changed = false;
                if l[j] < down {
                    l[j] = down;
                    changed = true;
                }
                if u[j] > up {
                    u[j] = up;
                    changed = true;
                }
                if changed {
                    branched += 1;
                    match prop(&l, &u) {
                        Some((pl, pu)) => {
                            l = pl;
                            u = pu;
                        }
                        None => {
                            infeasible = true;
                            break;
                        }
                    }
                    if rate(&l, &u) >= stop_rate {
                        break;
                    }
                }
            }
            if !infeasible && branched == 0 {
                // Fix the fractional integers, least change first (`:500-560`).
                let rins_lp = fixtolpsol && inc.is_some();
                let fixval = |j: usize, l: &[f64], u: &[f64]| {
                    if rins_lp {
                        return (node_x[j] + 0.5).floor().min(u[j]).max(l[j]);
                    }
                    let xv = x[j];
                    let rc = root_x.map_or(0.0, |r| xv - r[j]);
                    let v = if rc >= 0.4 {
                        xv.ceil()
                    } else if rc <= -0.4 {
                        xv.floor()
                    } else if cut.c[j] > 0.0 {
                        xv.ceil()
                    } else if cut.c[j] < 0.0 {
                        xv.floor()
                    } else {
                        (xv + 0.5).floor()
                    };
                    v.min(u[j]).max(l[j])
                };
                let mut frac: Vec<(f64, usize)> = order
                    .iter()
                    .copied()
                    .filter(|&j| l[j] < u[j] && (x[j] - x[j].round()).abs() > ft)
                    .filter(|&j| {
                        !rins_lp || inc.is_some_and(|(ix, _)| (node_x[j] - ix[j]).abs() <= ft)
                    })
                    .map(|j| ((fixval(j, &l, &u) - x[j]).abs(), j))
                    .collect();
                frac.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let mut change = 0.0;
                for (_, j) in frac {
                    if l[j] >= u[j] {
                        continue;
                    }
                    let v = fixval(j, &l, &u);
                    l[j] = v;
                    u[j] = v;
                    branched += 1;
                    match prop(&l, &u) {
                        Some((pl, pu)) => {
                            l = pl;
                            u = pu;
                        }
                        None => {
                            infeasible = true;
                            break;
                        }
                    }
                    if rate(&l, &u) >= target {
                        break;
                    }
                    change += (v - x[j]).abs();
                    if change >= 0.5 {
                        break;
                    }
                }
            }
            if infeasible {
                (l, u) = snap;
                break;
            }
            if branched == 0 {
                break;
            }
            // Re-solve the LP over the restricted box (`heurlp.flushDomain` + evaluateNode).
            let lp = LpView {
                a: &[],
                m: cut.m,
                n: cut.n,
                c: &cut.c,
                l: &l,
                u: &u,
            };
            let warm = basis.is_some();
            let mut sol = match basis.as_ref() {
                Some(bs) => solve_lp_warm_scaled_csc(&lp, &cut.b, bs, &simplex, &cut.csc),
                None => solve_lp_root_csc(&cut.csc, cut.m, cut.n, &cut.c, &l, &u, &cut.b, &simplex),
            };
            if warm && !matches!(sol.status, LpStatus::Optimal | LpStatus::Infeasible) {
                sol = solve_lp_root_csc(&cut.csc, cut.m, cut.n, &cut.c, &l, &u, &cut.b, &simplex);
            }
            if sol.status != LpStatus::Optimal || sol.x.len() < ns {
                (l, u) = snap;
                break;
            }
            x.copy_from_slice(&sol.x[..ns]);
            if sol.basis.basic_vars.len() == cut.m && sol.basis.col_status.len() == cut.n {
                basis = Some(sol.basis);
            }
        }
    }
    fixing = rate(&l, &u);
    let rens_trace = std::env::var_os("DISCOPT_RENS_TRACE").is_some();
    if rens_trace {
        eprintln!(
            "RENS depth={} rins={} free_ints={} fixing={:.3} dive_s={:.3}",
            MILP_DEPTH.with(|d| d.get()),
            inc.is_some(),
            n_total,
            fixing,
            t0.elapsed().as_secs_f64()
        );
    }
    if fixing < 0.1 {
        return None;
    }
    let left = deadline.map_or(10.0, |d| {
        d.saturating_duration_since(std::time::Instant::now())
            .as_secs_f64()
    });
    // A sub-MIP launched from inside a heuristic sub-MIP (this call's own nest is
    // entered later). Not `MILP_DEPTH > 1`: since the MILP presolve the top-level
    // search itself runs one level down (`solve_presolved`), so that test budgeted
    // every root sub-MIP of a presolved solve as nested.
    let nested = in_sub_mip();
    let share = if nested {
        // A nested sub-MIP gets half the time left, not a quarter: at a quarter the
        // depth-2 solve of nexp-50-20-4-2's neighbourhood ran out before its root LP.
        NESTED_SUB_MIP_SHARE
    } else {
        0.25
    };
    // The work-bounded budget is for the root RENS only (`parent_nodes == 0`): HiGHS
    // runs that one unconditionally and gates in-tree heuristics by effort.
    let budget = sub_mip_budget(left, share, nested || parent_nodes > 0);
    if budget <= 0.05 && submip_work_budget() == 0 {
        return None;
    }
    let sub_nodes = 200 + parent_nodes / 20;
    let seed = inc.and_then(|(ix, _)| {
        (0..ns)
            .all(|j| ix[j] >= l[j] - 1e-9 && ix[j] <= u[j] + 1e-9)
            .then(|| ix[..ns].to_vec())
    });
    let mut base_sub = sub_solve_options(opts, sub_nodes, seed);
    base_sub.cut_rounds = base_sub.cut_rounds.min(5);
    base_sub.strong_branch = false;
    // Work phase: bounded by its iteration cap, its rounds and the parent's deadline.
    let mut work = base_sub.clone();
    if deadline.is_some() {
        work.time_limit_s = Some(base_sub.time_limit_s.map_or(left, |t| t.min(left)));
    }
    let share_sub = (budget > 0.05).then(|| {
        let mut sub = base_sub.clone();
        sub.time_limit_s = Some(sub.time_limit_s.map_or(budget, |t| t.min(budget)));
        sub.root_cut_time_s = Some(budget * 0.3);
        sub
    });
    let n_int_heur = is_int.iter().take(ns).filter(|&&b| b).count();
    let res = {
        let _t = crate::profile::Timer::new(crate::profile::Phase::SubMip);
        let _nest = SubMipNest::enter();
        run_sub_mip_budgeted(cut.m + cut.n, work, share_sub, |o| {
            solve_milp_node_hooked(
                cut.csc.clone(),
                cut.m,
                cut.n,
                &cut.c,
                &l,
                &u,
                &cut.b,
                obj_const,
                o,
                None,
                None,
                None,
            )
        })
    };
    let res = res?;
    charge_sub_mip(res.lp_iters, fixing, n_int_heur, ns - n_int_heur);
    if rens_trace {
        eprintln!(
            "RENS sub status={:?} obj={:e} bound={:e} nodes={} budget_s={:.2} took_s={:.2} inc={:?} lp_iters={} m={} n={}",
            res.status,
            res.obj + obj_const,
            res.bound + obj_const,
            res.nodes,
            budget,
            t0.elapsed().as_secs_f64(),
            inc.map(|(_, v)| v),
            res.lp_iters,
            cut.m,
            cut.n
        );
    }
    crate::profile::incr_by(crate::profile::Ctr::SubMipSubNodes, res.nodes as u64);
    if res.status == MilpStatus::Infeasible {
        record_fixing_outcome(fixing, true, false);
    }
    if !sub_mip_found_point(&res) || res.x.len() < ns {
        return None;
    }
    if inc.is_some_and(|(_, v)| res.obj >= v - 1e-9 * (1.0 + v.abs())) {
        return None;
    }
    match validate_seed_incumbent(
        &res.x[..ns],
        ns,
        is_int,
        &orig.csc,
        &orig.b,
        &orig.c,
        &orig.l,
        &orig.u,
        orig.m,
        orig.n,
    ) {
        Some((sx, sobj)) => {
            crate::profile::incr(crate::profile::Ctr::SubMipImproved);
            let better = inc.is_none_or(|(_, v)| sobj + obj_const < v - 1e-9 * (1.0 + v.abs()));
            if better {
                record_fixing_outcome(fixing, false, true);
            }
            Some((sx, sobj + obj_const))
        }
        None => {
            crate::profile::incr(crate::profile::Ctr::SubMipRejected);
            None
        }
    }
}

thread_local! {
    /// Recursion depth of the MILP driver on this thread. A nested driver call
    /// (the retired A12 RINS sub-solve was one) must not call
    /// `profile::begin_solve`, which RESETS the counters -- a nested reset would
    /// wipe the parent's measurement mid-run and read as "this path never
    /// executed", the CLAUDE.md §6 failure mode.
    static MILP_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Heuristic sub-MIP solves enclosing this point (`mipsolver.submip`).
    static SUB_MIP_NEST: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// HiGHS's `heuristic_lp_iterations` per driver depth: the sub-MIP iterations a
    /// solve at that depth has spent on heuristics ([`charge_sub_mip`]).
    static HEUR_LP_ITERS: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) };
    /// HiGHS's heuristic fixing-rate observations per driver depth
    /// ([`target_fixing_rate_here`]).
    static HEUR_FIX_STATS: std::cell::RefCell<Vec<FixStats>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// HiGHS's `successObservations` / `infeasObservations` (`HighsPrimalHeuristics.cpp:
/// 229-243`) and its `randgen` for one solve: the fixing rates of sub-MIPs that
/// improved the incumbent and of those proved infeasible.
#[derive(Clone)]
struct FixStats {
    succ_sum: f64,
    succ_n: u32,
    inf_sum: f64,
    inf_n: u32,
    rng: crate::lp::highs_cutgen::random::HighsRandom,
}

impl FixStats {
    fn new() -> Self {
        FixStats {
            succ_sum: 0.0,
            succ_n: 0,
            inf_sum: 0.0,
            inf_n: 0,
            rng: crate::lp::highs_cutgen::random::HighsRandom::new(0),
        }
    }
}

/// `DISCOPT_MILP_ADAPTIVE_FIXING_RATE`: RENS/RINS draw their target fixing rate as
/// HiGHS's `determineTargetFixingRate` does (`HighsPrimalHeuristics.cpp:249-274`)
/// instead of a constant 0.6: after infeasible sub-MIPs, at most 0.9x their mean rate;
/// after improving ones, around 0.9-1.1x theirs; uniformly between. Measured
/// 2026-11-15 on 10teams: four RENS sub-MIPs at the constant 0.6 were all proved
/// infeasible, so the root never got a point. Changes which neighbourhood a heuristic
/// searches, never a bound. **Default ON** since the 2026-11-15 population panel
/// (`population_panel_dse.*`, arm `ours_afr`): 0 violations, certified 15 = 15,
/// incumbents 87 -> 89 (none lost), primal better/worse 5/4, dual 14/8. `=0` opts
/// out; garbage is refused.
fn adaptive_fixing_rate_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(
        || match std::env::var("DISCOPT_MILP_ADAPTIVE_FIXING_RATE") {
            Err(_) => true,
            Ok(v) => parse_switch("DISCOPT_MILP_ADAPTIVE_FIXING_RATE", &v),
        },
    )
}

fn with_fix_stats<R>(f: impl FnOnce(&mut FixStats) -> R) -> R {
    let d = MILP_DEPTH.with(|x| x.get()) as usize;
    HEUR_FIX_STATS.with(|v| {
        let mut v = v.borrow_mut();
        if v.len() <= d {
            v.resize(d + 1, FixStats::new());
        }
        f(&mut v[d])
    })
}

/// The target fixing rate for this depth's next RENS/RINS (HiGHS
/// `determineTargetFixingRate`); the constant 0.6 when the flag is off.
fn target_fixing_rate_here() -> f64 {
    if !adaptive_fixing_rate_enabled() {
        return 0.6;
    }
    with_fix_stats(|st| {
        let (mut lo, mut hi) = (0.6f64, 0.6f64);
        if st.inf_n != 0 {
            hi = 0.9 * (st.inf_sum / st.inf_n as f64);
            lo = lo.min(hi);
        }
        if st.succ_n != 0 {
            let r = st.succ_sum / st.succ_n as f64;
            lo = lo.min(0.9 * r);
            hi = hi.max(r * 1.1);
        }
        st.rng.real(lo, hi)
    })
}

/// Record a sub-MIP's outcome at `rate` (HiGHS records an infeasible one, and an
/// improving one).
fn record_fixing_outcome(rate: f64, infeasible: bool, improved: bool) {
    with_fix_stats(|st| {
        if infeasible {
            st.inf_sum += rate;
            st.inf_n += 1;
        }
        if improved {
            st.succ_sum += rate;
            st.succ_n += 1;
        }
    });
}

/// RAII marker for [`SUB_MIP_NEST`] around a heuristic sub-MIP solve.
struct SubMipNest;

impl SubMipNest {
    fn enter() -> Self {
        SUB_MIP_NEST.with(|c| c.set(c.get() + 1));
        SubMipNest
    }
}

impl Drop for SubMipNest {
    fn drop(&mut self) {
        SUB_MIP_NEST.with(|c| c.set(c.get().saturating_sub(1)));
    }
}

/// Whether this solve is itself a heuristic sub-MIP.
fn in_sub_mip() -> bool {
    SUB_MIP_NEST.with(|c| c.get()) > 0
}

/// Charge a finished sub-MIP to the calling solve's heuristic LP iterations, as
/// HiGHS's `solveSubMip` does (scaled by the share of columns left free).
fn charge_sub_mip(sub_iters: usize, fixing_rate: f64, n_integral: usize, n_cont: usize) {
    let c = crate::bnb::highs_search::heur_effort::sub_mip_charge(
        sub_iters as i64,
        fixing_rate,
        n_integral,
        n_cont,
    );
    let d = MILP_DEPTH.with(|x| x.get()) as usize;
    HEUR_LP_ITERS.with(|v| {
        let mut v = v.borrow_mut();
        if v.len() <= d {
            v.resize(d + 1, 0);
        }
        v[d] += c;
    });
}

/// The heuristic LP iterations charged at this driver depth.
fn heur_lp_iters_here() -> i64 {
    let d = MILP_DEPTH.with(|x| x.get()) as usize;
    HEUR_LP_ITERS.with(|v| v.borrow().get(d).copied().unwrap_or(0))
}

/// Start this depth's heuristic count from zero (a new solve at this depth), and its
/// fixing-rate observations with it.
fn reset_heur_lp_iters_here() {
    with_fix_stats(|st| *st = FixStats::new());
    let d = MILP_DEPTH.with(|x| x.get()) as usize;
    HEUR_LP_ITERS.with(|v| {
        let mut v = v.borrow_mut();
        if v.len() <= d {
            v.resize(d + 1, 0);
        }
        v[d] = 0;
    });
}

/// RAII depth counter for [`MILP_DEPTH`]. The driver has many early returns; a
/// manual decrement would be missed by one of them and leave the thread
/// permanently "nested", silently disabling profiling for the rest of the
/// process.
struct MilpDepthGuard;

impl MilpDepthGuard {
    /// Enter one level; yields the depth *before* entry (0 = outermost solve).
    fn enter() -> (Self, u32) {
        let d = MILP_DEPTH.with(|c| c.get());
        MILP_DEPTH.with(|c| c.set(d + 1));
        (MilpDepthGuard, d)
    }
}

impl Drop for MilpDepthGuard {
    fn drop(&mut self) {
        MILP_DEPTH.with(|c| c.set(c.get().saturating_sub(1)));
    }
}

/// #1953: whether a node's LP bound is the NS safe bound from its own dual
/// (`ns_safe_bound_csc` over the node box) rather than the vertex objective.
/// `DISCOPT_MILP_NS_NODE_BOUND`, read once. Default ON; `=0` is the opt-out that
/// lets the shipped default be A/B'd (CLAUDE.md §5 out-of-scope class), restoring
/// the vertex-objective bound.
fn ns_node_bound_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_MILP_NS_NODE_BOUND")
            .ok()
            .map(|v| !matches!(v.trim(), "0" | "false" | "False"))
            .unwrap_or(true)
    })
}

/// Whether the node NS bound may fall back to the #2115 exact dual projection
/// (`DISCOPT_NS_PROJECT`, read once). **Default ON** since the #2115 graduation
/// panel; `=0` opts out and restores the pre-#2115 ladder exactly. See
/// [`node_ns_bound_projected`].
///
/// Graduated on the CLAUDE.md §5 panel
/// (`discopt_benchmarks/scripts/issue2115_graduation_panel.py`: the
/// 74-instance in-repo corpus plus 17 MINLPLib layout / OA-master instances, 60 s,
/// default route, `pyscipopt` blocked as in the default install, arms interleaved;
/// data `docs/dev/data/2115-ns-project/`). *Cert-clean*: 952 executed checks, no
/// bound past a reference optimum or its incumbent, no certification lost, every
/// incumbent through the false-primal screen. *Net-positive*: certified 63 -> 64
/// (`m6`: `feasible` at 60 s, bound 62.83, -> `optimal` in 14.8 s), wall on the 7
/// instances where it ran 223.6 s -> 161.6 s (`m7` 55.6 -> 44.3 s, `slay07m`
/// 28.8 -> 25.2 s), node abstentions there 11 143 -> 7; corpus nodes -1.9 %.
fn ns_project_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_NS_PROJECT")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| !matches!(v.trim(), "0" | "false" | "False"))
            .unwrap_or(true)
    })
}

/// #2115: the NS bound from `y` projected so that every open column whose reduced
/// cost rides its open side by rounding noise has reduced cost **exactly** zero
/// (`crate::lp::simplex::project`), evaluated rigorously over the projection's
/// enclosure. The last resort of the `ns` ladder in [`node_ns_bound`]: the plain
/// bound and the sign-and-scale repair have both abstained.
///
/// The class it targets is a translation-invariant master: free (split `x⁺ − x⁻`)
/// or one-sided-open structural columns with zero cost whose reduced cost is zero
/// only up to rounding. Scaling `y` cannot repair a `c_j = 0` column with the wrong
/// noise sign, and a free column needs `r_j = 0` exactly, which scaling cannot
/// produce. Valid for any `y`: weak duality holds for the exact `y*`, and the
/// evaluation is a lower bound over every point of its enclosure.
fn node_ns_bound_projected(d: &NsData, y: &[f64], l: &[f64], u: &[f64]) -> Option<f64> {
    use crate::lp::simplex::project::{ns_bound_enclosed, project_dual_closed, ProjectFail};
    if !ns_project_enabled() {
        return None;
    }
    let (m, n) = (d.m, d.n);
    let pd = match project_dual_closed(y, d.c, d.csc, m, n, l, |j| u[j] >= INF) {
        Ok(pd) => pd,
        Err(ProjectFail::Nothing) => return None,
        Err(ProjectFail::Singular) => {
            crate::profile::incr(crate::profile::Ctr::NodeNsProjectTry);
            crate::profile::incr(crate::profile::Ctr::NodeNsProjectSingular);
            return None;
        }
        Err(ProjectFail::TooLarge) => {
            crate::profile::incr(crate::profile::Ctr::NodeNsProjectTry);
            return None;
        }
    };
    crate::profile::incr(crate::profile::Ctr::NodeNsProjectTry);
    let g = ns_bound_enclosed(&pd, d.c, d.csc, m, n, d.b, l, u);
    if g.is_some() {
        crate::profile::incr(crate::profile::Ctr::NodeNsProjectRescue);
    }
    g
}

/// What the NS ladder ([`ns_ladder`]) reads: an LP's **unscaled** rows `A x = b`
/// (`csc`, `m` x `n`), costs, column integrality for FBBT, the simplex tolerance,
/// and the incumbent value (objective constant included) for the cutoff step.
struct NsData<'a> {
    csc: &'a SparseCols,
    c: &'a [f64],
    b: &'a [f64],
    m: usize,
    n: usize,
    is_int_full: &'a [bool],
    tol: f64,
    inc: Option<f64>,
    obj_const: f64,
}

/// [`ns_ladder`] over a tree node's LP.
fn node_ns_bound(ctx: &NodeCtx, y: &[f64], l: &[f64], u: &[f64]) -> Option<f64> {
    let d = NsData {
        csc: ctx.csc_rc,
        c: ctx.c_w,
        b: ctx.b_w,
        m: ctx.m_w,
        n: ctx.n_w,
        is_int_full: ctx.is_int_full,
        tol: ctx.opts.simplex.tol,
        inc: ctx.inc_snapshot,
        obj_const: ctx.obj_const,
    };
    ns_ladder(&d, y, l, u)
}

/// #1953: the NS safe bound for a node (or, with `DISCOPT_MILP_ROOT_ROUND_LADDER`, a
/// finished root separation round) from its unscaled dual `y`, or `None`.
///
/// Each stage tries `y`, then its open-column repair
/// (`scaled_dual_for_open_columns_csc`, the Python ladder's #1729 step), then the
/// #2115 exact dual projection ([`node_ns_bound_projected`]), which handles the
/// open columns the repair cannot (a free pair, or a `c_j = 0` column whose
/// reduced cost is noise of the wrong sign).
///
/// First over the node box. NS abstains when an open column's reduced-cost
/// enclosure straddles zero (#1956) -- a basic surplus or cut slack, whose
/// reduced cost is zero only up to rounding, is the common case. Then it is
/// retried over the box FBBT implies from the node's rows (`tighten_bounds_csc`,
/// outward-rounded): every feasible point of the node lies in that box, so the
/// bound over it is still a valid node bound, and it closes the open sides the
/// rows bound (the Python ladder's `fbbt_box` step). A proven-empty box returns
/// `None` rather than a fathom; the caller then treats the node as unsettled.
///
/// Last, with an incumbent `U`, over the box FBBT implies from the rows plus the
/// cutoff `c x <= U - obj_const` (rhs rounded up). An OA master's epigraph column
/// is bounded above by nothing else, and the cut slacks only through it. A bound
/// `L'` over the node cut down to `{c x <= U}` gives `min(L', U)` for the whole
/// node: either the node holds a point better than `U`, whose value is then
/// `>= L'`, or every point is `>= U`.
fn ns_ladder(d: &NsData, y: &[f64], l: &[f64], u: &[f64]) -> Option<f64> {
    let (cp, ri, vals) = d.csc.raw();
    // NS from `y`, then from its open-column repair over the same box.
    let ns = |l: &[f64], u: &[f64]| {
        ns_safe_bound_csc(y, d.c, cp, ri, vals, d.m, d.n, d.b, l, u)
            .or_else(|| {
                let y2 = scaled_dual_for_open_columns_csc(y, d.c, cp, ri, vals, d.n, l, u)?;
                ns_safe_bound_csc(&y2, d.c, cp, ri, vals, d.m, d.n, d.b, l, u)
            })
            .or_else(|| node_ns_bound_projected(d, y, l, u))
    };
    if let Some(g) = ns(l, u) {
        return Some(g);
    }
    let pr = fbbt_rows(d.csc, d.m, d.n, l, u, d.b, d.is_int_full, d.tol);
    if pr.infeasible {
        return None;
    }
    if let Some(g) = ns(&pr.l, &pr.u) {
        crate::profile::incr(crate::profile::Ctr::NodeNsFbbt);
        return Some(g);
    }
    let inc = d.inc.filter(|v| v.is_finite())?;
    let pr = fbbt_rows_with_row(
        d.csc,
        d.m,
        d.n,
        &pr.l,
        &pr.u,
        d.b,
        d.is_int_full,
        d.tol,
        Some((d.c, sub_up(inc, d.obj_const))),
    );
    // Empty under the cutoff: no point of the node beats the incumbent.
    let cap = sub_down(inc, d.obj_const);
    let g = if pr.infeasible {
        Some(cap)
    } else {
        ns(&pr.l, &pr.u).map(|g| g.min(cap))
    };
    if g.is_some() {
        crate::profile::incr(crate::profile::Ctr::NodeNsCutoff);
    }
    g
}

/// Every integer structural column of `xs` within [`INT_TOL`] of an integer.
fn feasible_integral(ctx: &NodeCtx, xs: &[f64]) -> bool {
    ctx.is_int
        .iter()
        .enumerate()
        .all(|(j, &it)| !it || frac(xs[j]) <= INT_TOL)
}

/// Map the search's terminal state to a [`MilpStatus`]. Pure so it can be
/// unit-tested against the exact orphaned-node scenario (C-2) without driving a
/// full solve.
///
/// The C-2 invariant lives here: `Infeasible` is returned **only** on a rigorous
/// empty-tree proof — `tree_finished && !search_incomplete && !tree_unresolved`.
/// `search_incomplete` is true whenever a node was deferred un-solved (deadline),
/// which leaves it popped off the heap and `Evaluated`, invisible to the tree's
/// `open_count()`. `tree_unresolved` is true whenever the tree fathomed a node
/// without a proof (a failed relaxation with no branch direction left — the
/// `bound_unresolved` pin of #467 or the `unresolved_floor` of #598): its
/// subtree was never searched, so an empty tree is not an emptiness proof. In
/// either case the honest terminus is a limit status, never a false
/// "infeasible".
///
/// `Optimal` requires the final gap to actually be closed (`gap_closed` is
/// computed from the tree's frontier bound, which already folds in the #598
/// unresolved floor) with no search truncation (`gap_certified`). A finished
/// tree does NOT imply a closed gap: an unresolved-floor fathom can drain the
/// open set while the bound honestly stays below the incumbent, and that must
/// exit `Feasible`, not `Optimal`. (Conversely, a rigorously drained tree with
/// an incumbent always collapses the bound to the incumbent — gap 0 — so
/// dropping the old `tree_finished ||` disjunct loses no true certificate.)
// Eight orthogonal terminal-state bits; a parameter struct would only obscure
// the truth table this function IS.
#[allow(clippy::too_many_arguments)]
fn decide_status(
    unbounded: bool,
    has_inc: bool,
    tree_finished: bool,
    search_incomplete: bool,
    tree_unresolved: bool,
    gap_closed: bool,
    gap_certified: bool,
    node_limit_hit: bool,
) -> MilpStatus {
    if unbounded {
        MilpStatus::Unbounded
    } else if !has_inc {
        if tree_finished && !search_incomplete && !tree_unresolved {
            MilpStatus::Infeasible
        } else {
            MilpStatus::NodeLimit
        }
    } else if gap_closed && gap_certified {
        MilpStatus::Optimal
    } else if node_limit_hit {
        MilpStatus::NodeLimit
    } else {
        MilpStatus::Feasible
    }
}

/// Solve `min cᵀx + obj_const s.t. A x = b, l ≤ x ≤ u` with `integer_cols`
/// integer-constrained, by Rust-internal warm-started-simplex branch and bound.
pub fn solve_milp(lp: &LpView<'_>, b: &[f64], obj_const: f64, opts: &MilpOptions) -> MilpResult {
    // Dense entry: build the working CSC from `lp.a` once and hand it to the fully
    // sparse driver core. The CSC entry (`solve_milp_csc`) skips this densify.
    solve_milp_hooked(
        SparseCols::from_dense(lp.a, lp.m, lp.n),
        lp.m,
        lp.n,
        lp.c,
        lp.l,
        lp.u,
        b,
        obj_const,
        opts,
        None,
    )
}

/// The MILP branch-and-bound driver core, taking the constraint matrix as a
/// column-major [`SparseCols`] (`m` rows, `n` cols) — **no dense `m×n` matrix is ever
/// materialized** (docs/dev/sparse-milp-plan.md T3b5/T4). `hook` is an optional
/// interactive-debugger hook; when `None` this is bit-for-bit identical to a plain
/// solve (all fire-sites short-circuit).
#[allow(clippy::too_many_arguments)]
pub fn solve_milp_hooked(
    csc_w: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    obj_const: f64,
    opts: &MilpOptions,
    hook: Option<&dyn MilpDebugHook>,
) -> MilpResult {
    solve_milp_lazy_hooked(csc_w, m, n, c, l, u, b, obj_const, opts, hook, None)
}

/// [`solve_milp_hooked`] plus an optional lazy-constraint separator (#1060).
///
/// `lazy` turns the driver into a single-tree lazy-cut engine: every
/// integer-feasible point is offered to the separator before it can become the
/// incumbent, and the globally-valid rows a veto returns are folded into the
/// shared matrix at the batch boundary — the same mechanism the node cut pool
/// already uses. A vetoed node is **re-queued**, not fathomed. When `lazy` is
/// `None` this is exactly [`solve_milp_hooked`].
#[allow(clippy::too_many_arguments)]
pub fn solve_milp_lazy_hooked(
    csc_w: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    obj_const: f64,
    opts: &MilpOptions,
    hook: Option<&dyn MilpDebugHook>,
    lazy: Option<&dyn MilpLazyHook>,
) -> MilpResult {
    solve_milp_node_hooked(csc_w, m, n, c, l, u, b, obj_const, opts, hook, lazy, None)
}

/// [`solve_milp_lazy_hooked`] plus an optional **fractional**-node cut separator
/// (#1141).
///
/// `node` completes the single-tree branch-and-cut picture: `lazy` fires at
/// integer-feasible points (the caller's constraints must hold there), `node`
/// fires at the fractional node relaxations in between (the caller's convex
/// constraints can be *linearized* there). Rows from either are globally valid
/// and fold into the shared matrix at the batch boundary.
///
/// The two hooks differ in what a separation means. A lazy veto is mandatory —
/// it is the only thing keeping a point out of the incumbent — so a vetoed node
/// is re-queued and exhausting the re-queue cap costs certification. A node
/// separation is optional — it only tightens a relaxation — so exhausting
/// `MilpOptions::node_hook_rounds` simply imports the node's own valid LP bound
/// and certification is untouched.
///
/// When `node` is `None` (or `opts.node_hook_rounds == 0`) this is exactly
/// [`solve_milp_lazy_hooked`].
#[allow(clippy::too_many_arguments)]
pub fn solve_milp_node_hooked(
    csc_w: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    obj_const: f64,
    opts: &MilpOptions,
    hook: Option<&dyn MilpDebugHook>,
    lazy: Option<&dyn MilpLazyHook>,
    node: Option<&dyn MilpNodeHook>,
) -> MilpResult {
    // A solve's DSE carry starts empty: nothing an earlier solve on this thread left.
    let _dse_carry = crate::lp::simplex::dual::DseCarryScope::enter();
    // The caller's wall-time budgets run from here: entry preparation and MILP presolve
    // spend them too (`clock_from`).
    let t0 = std::time::Instant::now();
    // Read the opt-in flags here, so a garbage value is refused on every model,
    // including one that presolve or the root closes before any search reads them.
    let _ = crate::bnb::milp_symmetry::sym_lex_enabled();
    let _ = crate::bnb::milp_symmetry::orbitope_enabled();
    let _ = crate::bnb::milp_symmetry::sym_dynamic_enabled();
    let _ = crate::bnb::milp_symmetry::sym_orbital_enabled();
    let _ = crate::bnb::milp_symmetry::orbitopal_enabled();
    let _ = highs_env::conflict_enabled();
    if let Some(mask) = opts.relaxable_rows.as_ref() {
        // #2223: the mask trades incumbent feasibility on the marked rows for a
        // certificate; only a lazy separator that re-validates every accepted point
        // makes that trade sound. Refuse loudly rather than run without one.
        assert!(
            lazy.is_some(),
            "MilpOptions::relaxable_rows requires a lazy-constraint hook to \
             re-validate accepted points"
        );
        assert_eq!(
            mask.len(),
            m,
            "MilpOptions::relaxable_rows has {} flags for {m} rows",
            mask.len()
        );
    }
    let prep = prepare_entry(csc_w, m, n, c, l, u, b, opts);
    let l = prep.l.as_deref().unwrap_or(l);
    let u = prep.u.as_deref().unwrap_or(u);
    let (n_relaxed, unscalable) = (prep.n_relaxed, prep.unscalable);
    let n_relaxed_masked = prep.n_relaxed_masked;
    // Gap plan §12.34: MILP presolve at the top level, no callbacks.
    // The caller's `presolve: false` covers MILP presolve; a seeded incumbent is in
    // the original columns and is not carried into the reduced problem, so a seeded
    // solve skips presolve rather than drop the seed.
    // A seed file (`DISCOPT_MILP_SEED_POINT`, read by the depth-0 search) is a seed too:
    // with presolve on, the search runs one level down and would silently ignore it.
    let seed_file_set =
        MILP_DEPTH.with(|d| d.get()) == 0 && std::env::var_os("DISCOPT_MILP_SEED_POINT").is_some();
    // #2354: a verified repair of a reduced-search point the original rows rejected.
    let mut repair_seed: Option<Vec<f64>> = None;
    if milp_presolve_enabled()
        && opts.presolve
        && opts.initial_incumbent.is_none()
        && !seed_file_set
        && hook.is_none()
        && lazy.is_none()
        && node.is_none()
        && opts.bound_hook.is_none()
        && (MILP_DEPTH.with(|d| d.get()) == 0 || (in_sub_mip() && submip_presolve_enabled()))
    {
        if let Some(mut res) = solve_presolved(
            &prep.csc,
            m,
            n,
            c,
            l,
            u,
            b,
            obj_const,
            opts,
            t0,
            &mut repair_seed,
        ) {
            crate::profile::incr_by(crate::profile::Ctr::MilpNoiseEntriesRelaxed, n_relaxed);
            if unscalable {
                // Counted for the top-level solve only (see below).
                if MILP_DEPTH.with(|d| d.get()) == 0 {
                    crate::profile::incr(crate::profile::Ctr::MilpTinyEntryDecert);
                }
                withdraw_certificate(&mut res);
            }
            return res;
        }
    }
    // Presolve may have run and declined (no reduction, a refused or unverified
    // reduced solve): the original search gets what is left of the budget, not all of it.
    let mut opts_run = clock_from(opts, t0);
    if repair_seed.is_some() {
        // Presolve ran only because no incumbent was seeded, so this replaces nothing.
        // The driver re-validates a seed before using it.
        opts_run.initial_incumbent = repair_seed;
    }
    // #2223: the mask is an entry-stage decision on the caller's rows; nested
    // sub-MIPs (their rows differ) must never inherit it.
    opts_run.relaxable_rows = None;
    let opts = &opts_run;
    // Kept for the unbounded check below (the search consumes and extends the matrix).
    let top_level = MILP_DEPTH.with(|d| d.get()) == 0;
    let csc_orig = (top_level && !opts.integer_cols.is_empty()).then(|| prep.csc.clone());
    let mut res = solve_milp_node_search_sym(
        prep.csc, m, n, c, l, u, b, obj_const, opts, hook, lazy, node,
    );
    if res.status == MilpStatus::Unbounded && !opts.integer_cols.is_empty() {
        settle_unbounded(&mut res, csc_orig, m, n, l, u, b, opts, lazy, node, t0);
    }
    // After the search: its `begin_solve` resets the counters.
    crate::profile::incr_by(crate::profile::Ctr::MilpNoiseEntriesRelaxed, n_relaxed);
    crate::profile::incr_by(
        crate::profile::Ctr::MilpNoiseEntriesRelaxedMasked,
        n_relaxed_masked,
    );
    if unscalable {
        // The counter describes the top-level solve: a nested sub-MIP (a root
        // heuristic) on the same rows withdraws its own certificate too, but counting
        // it reported 2 decertifications for one solve (measured on the #1537
        // row-scaled witness).
        if MILP_DEPTH.with(|d| d.get()) == 0 {
            crate::profile::incr(crate::profile::Ctr::MilpTinyEntryDecert);
        }
        withdraw_certificate(&mut res);
    }
    res
}

/// [`solve_milp_node_search`] with `DISCOPT_MILP_SYM_LEX`: the verified formulation
/// symmetry's lexicographic-leader rows ([`crate::bnb::milp_symmetry`]) appended to the
/// model this search solves (the caller's, or the presolved one in
/// [`solve_presolved`]), whose automorphisms they are verified on. Only where nothing
/// outside the rows constrains the solve: no lazy, node or bound hook (rows the
/// detection cannot see), no debugger, no seeded incumbent (not necessarily an
/// orbit's lex-max) and not a heuristic sub-MIP. Presolve-implied integer columns are
/// treated as continuous (they stay out of every lex prefix). The appended rows only
/// add columns past `n` (their surplus slacks), so the result's structural part needs
/// no mapping back.
#[allow(clippy::too_many_arguments)]
fn solve_milp_node_search_sym(
    csc_w: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    obj_const: f64,
    opts: &MilpOptions,
    hook: Option<&dyn MilpDebugHook>,
    lazy: Option<&dyn MilpLazyHook>,
    node: Option<&dyn MilpNodeHook>,
) -> MilpResult {
    let lex = crate::bnb::milp_symmetry::sym_lex_enabled();
    let orb = crate::bnb::milp_symmetry::orbitope_enabled();
    let dynamic = crate::bnb::milp_symmetry::sym_dynamic_enabled();
    let orbital = crate::bnb::milp_symmetry::sym_orbital_enabled();
    let orbitopal = crate::bnb::milp_symmetry::orbitopal_enabled();
    let on = (lex || orb || dynamic || orbital || orbitopal)
        && !in_sub_mip()
        && !opts.integer_cols.is_empty()
        && hook.is_none()
        && lazy.is_none()
        && node.is_none()
        && opts.bound_hook.is_none()
        && opts.initial_incumbent.is_none();
    if !on {
        return solve_milp_node_search(csc_w, m, n, c, l, u, b, obj_const, opts, hook, lazy, node);
    }
    let mut is_int = vec![false; n];
    for &j in &opts.integer_cols {
        is_int[j] = true;
    }
    for &j in &opts.implied_int_cols {
        if j < n {
            is_int[j] = false;
        }
    }
    let f = crate::bnb::milp_symmetry::Form {
        csc: &csc_w,
        m,
        n,
        ns: opts.n_struct,
        c,
        l,
        u,
        b,
        is_int: &is_int,
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut s = crate::bnb::milp_symmetry::detect(&f, 1000, Some(deadline));
    let orbs = if orb || orbitopal {
        crate::bnb::milp_symmetry::orbitopes(&f, &s)
    } else {
        Vec::new()
    };
    let n_orbs = orbs.len();
    let n_orb_cols: usize = orbs.iter().map(|o| o.cols.len()).sum();
    // The options copy that carries this model's orbitopes and automorphisms: it
    // reaches only the search below, on this model (both re-check the fingerprint).
    // With dynamic orbitopal fixing, the branching-order methods get only the
    // generators that move no orbitope entry: the two groups then act on disjoint
    // columns (sharing the orbitope's swaps loses orbits; see the negative control in
    // `sym_orbitopal`).
    let mut member = vec![false; opts.n_struct];
    if orbitopal {
        for o in &orbs {
            for col in &o.cols {
                for &j in col {
                    member[j] = true;
                }
            }
        }
    }
    let rest: Vec<Vec<usize>> = s
        .generators
        .iter()
        .filter(|g| (0..opts.n_struct).all(|j| g[j] == j || !member[j]))
        .cloned()
        .collect();
    let dyn_on = dynamic && !rest.is_empty();
    let orbital_on = orbital && !rest.is_empty();
    let mut opts_o;
    let opts = if orbs.is_empty() && !dyn_on && !orbital_on {
        opts
    } else {
        opts_o = opts.clone();
        if !orbs.is_empty() {
            let o = crate::lp::highs_cutgen::orbitope::Orbitopes::new(orbs, opts.n_struct, c);
            if orbitopal {
                opts_o.sym_orbitopal =
                    Some(crate::lp::highs_cutgen::sym_orbitopal::DynamicOrbitopes::new(o));
            } else {
                opts_o.orbitopes = Some(o);
            }
        }
        if dyn_on {
            // The same verified generators; the search applies them in its own
            // branching order (no rows, no static order).
            opts_o.sym_dynamic = Some(crate::lp::highs_cutgen::sym_dynamic::DynamicLex::new(
                &rest,
                opts.n_struct,
                c,
                &is_int,
            ));
        }
        if orbital_on {
            opts_o.sym_orbital = Some(crate::lp::highs_cutgen::sym_orbital::OrbitalReduction::new(
                &rest,
                opts.n_struct,
                c,
            ));
        }
        &opts_o
    };
    if !lex {
        s.rows.clear();
    }
    let aug = (!s.rows.is_empty()).then(|| crate::bnb::milp_symmetry::augment(&f, &s.rows));
    let res = match aug {
        Some((csc_a, m_a, n_a, c_a, l_a, u_a, b_a)) => solve_milp_node_search(
            csc_a, m_a, n_a, &c_a, &l_a, &u_a, &b_a, obj_const, opts, hook, lazy, node,
        ),
        None => solve_milp_node_search(csc_w, m, n, c, l, u, b, obj_const, opts, hook, lazy, node),
    };
    // After the search: its `begin_solve` resets the counters.
    use crate::profile::{incr_by, Ctr};
    incr_by(Ctr::MilpSymLexGenerators, s.generators.len() as u64);
    incr_by(Ctr::MilpSymLexTried, s.tried as u64);
    incr_by(Ctr::MilpSymLexRows, s.rows.len() as u64);
    incr_by(Ctr::MilpOrbitopes, n_orbs as u64);
    incr_by(Ctr::MilpOrbitopeColumns, n_orb_cols as u64);
    if dynamic {
        incr_by(Ctr::MilpSymDynGenerators, rest.len() as u64);
    }
    if orbital {
        incr_by(Ctr::MilpSymOrbGenerators, rest.len() as u64);
    }
    res
}

/// An unbounded LP relaxation is not an unbounded MILP: `2 x0 - 2 x1 = 1` over free
/// integers has an unbounded relaxation for `min x0` and no integer point at all. For
/// rational data (every `f64` is rational) an unbounded relaxation together with one
/// feasible integer point does prove the MILP unbounded (Meyer 1974, "On the existence
/// of optimal solutions to integer and mixed-integer programming problems"), so the
/// verdict is settled by a zero-objective solve of the same problem: a point keeps
/// `Unbounded`, a proof of no point gives `Infeasible`, and anything else is a
/// `NodeLimit` with no claim. HiGHS stops at `kUnboundedOrInfeasible` when it holds no
/// point; this resolves the case instead of naming it. A nested solve (`csc` `None`)
/// is not re-solved and never claims `Unbounded` without that check.
/// Node budget of the feasibility solve in [`settle_unbounded`]. Branching cannot
/// prove some unbounded integer sets empty at all (`2 x0 - 2 x1 = 1` needs a gcd
/// argument), and those exhaust any budget; past it the verdict is an unclaimed
/// `NodeLimit`, where HiGHS returns `kUnboundedOrInfeasible` at once.
const UNBOUNDED_SETTLE_MAX_NODES: usize = 2_000;

#[allow(clippy::too_many_arguments)]
fn settle_unbounded(
    res: &mut MilpResult,
    csc: Option<SparseCols>,
    m: usize,
    n: usize,
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &MilpOptions,
    lazy: Option<&dyn MilpLazyHook>,
    node: Option<&dyn MilpNodeHook>,
    t0: std::time::Instant,
) {
    crate::profile::incr(crate::profile::Ctr::MilpUnboundedSettle);
    let verdict = match csc {
        None => MilpStatus::NodeLimit,
        Some(csc) => {
            let zero = vec![0.0; n];
            let mut o = clock_from(opts, t0);
            o.initial_incumbent = None;
            // The caller's node-bound hook bounds the caller's objective, not this
            // zero-objective feasibility search (review of #2220).
            o.bound_hook = None;
            o.max_nodes = o.max_nodes.min(UNBOUNDED_SETTLE_MAX_NODES);
            let feas = solve_milp_node_search(csc, m, n, &zero, l, u, b, 0.0, &o, None, lazy, node);
            match feas.status {
                MilpStatus::Optimal | MilpStatus::Feasible => MilpStatus::Unbounded,
                MilpStatus::Infeasible => MilpStatus::Infeasible,
                // A zero objective cannot be unbounded; a limit decides nothing.
                _ => MilpStatus::NodeLimit,
            }
        }
    };
    if verdict != MilpStatus::Unbounded {
        crate::profile::incr(crate::profile::Ctr::MilpUnboundedDemoted);
        res.status = verdict;
        res.obj = f64::INFINITY;
        res.bound = if verdict == MilpStatus::Infeasible {
            f64::INFINITY
        } else {
            // No incumbent and no proof: the relaxation is unbounded below.
            f64::NEG_INFINITY
        };
    }
}

/// `DISCOPT_MILP_PRESOLVE` (gap plan §12.34): run [`crate::bnb::milp_presolve`] on the
/// top-level MILP and solve the reduced problem. Default ON since the stage 1d-5 graduation panel (`docs/dev/flag-retirement-audit.md`);
/// `0` opts out (so does the caller's `presolve: false`). Garbage is refused.
fn milp_presolve_enabled() -> bool {
    if crate::lp::cmir::legacy_defaults() {
        return false;
    }
    match std::env::var("DISCOPT_MILP_PRESOLVE") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE={other:?} is not recognized (expected 1 or 0)"),
        },
    }
}

/// `DISCOPT_MILP_IMPLIED_INT` (default OFF): MILP presolve marks continuous columns
/// integral by HiGHS's implied-integer rule (`milp_presolve::presolve_opts`). Entry
/// evidence (`highs-mip-replacement-plan.md`, root strength): on bppc8-02 the one
/// implied-integer column takes discopt's root bound from 486.5 (the LP bound) to 504
/// (optimum 507), because the root separators may then round on it; HiGHS's own root
/// with presolve gets 495. Garbage is refused.
fn milp_implied_int_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_IMPLIED_INT") {
        Err(_) => crate::highs_config::enabled(),
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_MILP_IMPLIED_INT={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// `DISCOPT_HIGHS_SUBMIP_PRESOLVE`: run the MILP presolve on heuristic sub-MIPs (RENS,
/// and any other unseeded sub-solve), as HiGHS's `solveSubMip` does
/// (`submipoptions.presolve = kHighsOnString`, `HighsPrimalHeuristics.cpp:125-128`).
/// A seeded sub-solve (RINS, stall re-dive) still skips it, as every seeded solve
/// does, since the seed lives in the original columns. Sound by the same checks as
/// the top-level presolve: `solve_presolved` re-verifies the postsolved point and its
/// objective, and the sub-MIP's result is validated again before injection. Member
/// of `DISCOPT_HIGHS_CONFIG`; garbage refused. Entry (20 s, graduated configuration):
/// mik-250-20-75-5's root finds the optimum -51,532 (was -39,884) with root sub-MIP
/// time 3.0 -> 1.7 s, and its 20 s bound -52,146 -> -51,961.
fn submip_presolve_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_SUBMIP_PRESOLVE") {
        Err(_) => crate::highs_config::enabled(),
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!(
                "DISCOPT_HIGHS_SUBMIP_PRESOLVE={other:?} is not recognized (expected 1 or 0)"
            ),
        },
    }
}

/// `DISCOPT_MILP_SPARSIFY`: add HiGHS's sparsify (`milp_presolve::Work::sparsify`,
/// multiples of equality rows added to other rows to cancel nonzeros) to the MILP
/// presolve. Default OFF; `1` turns it on. Garbage is refused.
fn milp_sparsify_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_SPARSIFY") {
        Err(_) => crate::highs_config::enabled(),
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => panic!("DISCOPT_MILP_SPARSIFY={other:?} is not recognized (expected 1 or 0)"),
        },
    }
}

/// `MilpOptions::implied_int_cols` must name structural columns of `integer_cols`; a
/// caller that marks a column implied without making it integer has mislabelled its
/// problem, which is refused rather than silently repaired.
fn assert_implied_subset(opts: &MilpOptions) {
    if opts.implied_int_cols.is_empty() {
        return;
    }
    let mut int = vec![false; opts.n_struct];
    for &j in &opts.integer_cols {
        if j < opts.n_struct {
            int[j] = true;
        }
    }
    for &j in &opts.implied_int_cols {
        assert!(
            j < opts.n_struct && int[j],
            "implied_int_cols must be a subset of integer_cols (column {j})"
        );
    }
}

/// Whether the stall guard (`MilpOptions::stall_time_s`) stops a search that has no
/// incumbent at the slice. Not when the caller offered `extend_no_incumbent_s`: that
/// asks for the opposite (keep searching without an incumbent), and the guard firing
/// first made the offer dead -- the Python engine passes both, so every no-incumbent
/// solve stopped at half its budget (16 of 112 rows of the 2026-11-13 population panel,
/// 8.6-17.7 s on a 20 s limit) under a route label claiming it had searched the whole
/// budget. The guard's other role, the stall re-solve with an incumbent, is unchanged.
fn stall_stops(opts: &MilpOptions) -> bool {
    opts.extend_no_incumbent_s.is_none()
}

/// `opts` with its wall-time budgets counted from `t0` rather than from now:
/// `time_limit_s`, `stall_time_s` and `extend_no_incumbent_s` (each "seconds from the
/// start") lose the time already spent, floored at zero. `root_cut_time_s` is a budget
/// of the root's own, measured from the root, and is unchanged.
fn clock_from(opts: &MilpOptions, t0: std::time::Instant) -> MilpOptions {
    let spent = t0.elapsed().as_secs_f64();
    let left = |t: Option<f64>| t.map(|t| (t - spent).max(0.0));
    let mut o = opts.clone();
    o.time_limit_s = left(opts.time_limit_s);
    o.stall_time_s = left(opts.stall_time_s);
    o.extend_no_incumbent_s = left(opts.extend_no_incumbent_s);
    o
}

/// Presolve the standard-form MILP (`A x = b`, structural columns `0..n_struct`, one
/// singleton slack per inequality row after them), solve the reduced problem, map the
/// answer back and re-verify it on the original rows. `None` means "solve the original
/// instead": the slack structure is not clean, presolve reduced nothing, presolve
/// claimed infeasibility (never trusted as a certificate here), or the postsolved
/// point failed verification and its fixed-integer repair ([`repair_postsolved`]) did
/// not settle it. When the repair verified but does not keep the reduced verdict, it
/// is left in `seed` for the original solve to start from (#2354).
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn solve_presolved(
    csc: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    obj_const: f64,
    opts: &MilpOptions,
    t0: std::time::Instant,
    seed: &mut Option<Vec<f64>>,
) -> Option<MilpResult> {
    use crate::bnb::milp_presolve::{presolve_until, RowForm};
    assert_implied_subset(opts);
    let ns = opts.n_struct.min(n);
    let fin = |v: f64| {
        if v <= -INF {
            f64::NEG_INFINITY
        } else if v >= INF {
            f64::INFINITY
        } else {
            v
        }
    };
    // Row form: structural entries, range from the row's singleton slack.
    let mut rows: Vec<(Vec<usize>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); m];
    for j in 0..ns {
        let (ri, rv) = csc.col(j);
        for (&i, &v) in ri.iter().zip(rv) {
            if v != 0.0 {
                rows[i].0.push(j);
                rows[i].1.push(v);
            }
        }
    }
    let mut slack: Vec<Option<(usize, f64)>> = vec![None; m];
    for j in ns..n {
        let (ri, rv) = csc.col(j);
        let nz: Vec<(usize, f64)> = ri
            .iter()
            .zip(rv)
            .filter(|(_, &v)| v != 0.0)
            .map(|(&i, &v)| (i, v))
            .collect();
        if nz.len() != 1 || c[j] != 0.0 || slack[nz[0].0].is_some() {
            return None;
        }
        slack[nz[0].0] = Some((j, nz[0].1));
    }
    let (mut lo, mut up) = (vec![0.0; m], vec![0.0; m]);
    for i in 0..m {
        match slack[i] {
            None => {
                lo[i] = b[i];
                up[i] = b[i];
            }
            Some((j, sigma)) => {
                let (sl, su) = (fin(l[j]), fin(u[j]));
                let (e1, e2) = (b[i] - sigma * sl, b[i] - sigma * su);
                let (a, z) = if sigma > 0.0 { (e2, e1) } else { (e1, e2) };
                lo[i] = if a.is_nan() { f64::NEG_INFINITY } else { a };
                up[i] = if z.is_nan() { f64::INFINITY } else { z };
            }
        }
    }
    let mut is_int = vec![false; ns];
    for &j in &opts.integer_cols {
        if j < ns {
            is_int[j] = true;
        }
    }
    let rf = RowForm {
        n: ns,
        rows,
        lo,
        up,
        c: c[..ns].to_vec(),
        l: l[..ns].iter().map(|&v| fin(v)).collect(),
        u: u[..ns].iter().map(|&v| fin(v)).collect(),
        is_int,
    };
    let presolve_t0 = std::time::Instant::now();
    // Not an RAII `Timer`: the search below starts with `profile::begin_solve`, whose
    // reset zeroed a phase recorded here, so a presolve that spent the whole budget
    // read as 0 ms in `DISCOPT_PROFILE` (measured: nsrand-ipx, 17 s of presolve, no
    // `MilpPresolve` line). Recorded after the search, with the presolve counters.
    let p = {
        presolve_until(
            &rf,
            1e-9,
            20,
            milp_implied_int_enabled(),
            milp_sparsify_enabled(),
            opts.time_limit_s
                .filter(|t| t.is_finite() && *t >= 0.0)
                .map(|t| t0 + std::time::Duration::from_secs_f64(t)),
        )
    };
    let presolve_dur = presolve_t0.elapsed();
    // Diagnostic: write the reduced problem as free MPS, so another solver's presolve can
    // show what is left to remove (gap plan §12.36).
    if let Ok(path) = std::env::var("DISCOPT_MILP_PRESOLVE_DUMP") {
        if let Err(e) = std::fs::write(&path, crate::bnb::milp_presolve::to_free_mps(&p.form)) {
            eprintln!("MILP presolve: could not write {path}: {e}");
        }
    }
    if std::env::var("DISCOPT_MILP_PRESOLVE_LOG").is_ok() {
        eprintln!(
            "MILP presolve: {}x{} -> {}x{} (offset {:e}, infeasible {}, {:.3} s) {:?}",
            m,
            ns,
            p.form.rows.len(),
            p.keep_cols.len(),
            p.offset,
            p.infeasible,
            presolve_t0.elapsed().as_secs_f64(),
            p.stats
        );
    }
    if p.infeasible {
        // Never trusted as a certificate: the original is solved instead.
        return None;
    }
    let implied = p.stats.implied_int_primal + p.stats.implied_int_dual;
    if p.keep_cols.len() == ns && p.form.rows.len() == m && implied == 0 {
        return None;
    }
    // Rebuild in the ORIGINAL layout: each kept row keeps its own slack column (same
    // orientation, same column order) and its right-hand side shifted by the constants
    // presolve moved out; the slack's bounds follow from the row's new range. The engine
    // relies on that layout (aligned slacks): a rebuild with re-oriented slacks alone
    // cost supportcase14 0.7 -> 4.0 s and beavma 0.9 -> 11 s (gap plan §12.35).
    let f = &p.form;
    let k = f.n;
    let m2 = f.rows.len();
    let mut red_row = vec![usize::MAX; m];
    for (r2, &i) in p.keep_rows.iter().enumerate() {
        // A row index past `m` is a row presolve added (Fourier-Motzkin): it has no
        // original slack and gets a fresh one below.
        if i < m {
            red_row[i] = r2;
        }
    }
    let b2: Vec<f64> = (0..m2)
        .map(|r2| {
            let i = p.keep_rows[r2];
            if i < m {
                b[i] - p.row_shift[r2]
            } else {
                0.0
            }
        })
        .collect();
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k];
    for (r2, (ri, rv)) in f.rows.iter().enumerate() {
        for (&j, &v) in ri.iter().zip(rv) {
            cols[j].push((r2, v));
        }
    }
    let mut c2 = f.c.clone();
    let mut l2: Vec<f64> =
        f.l.iter()
            .map(|&v| if v.is_finite() { v } else { -INF })
            .collect();
    let mut u2: Vec<f64> =
        f.u.iter()
            .map(|&v| if v.is_finite() { v } else { INF })
            .collect();
    let mut has_slack = vec![false; m2];
    // Recorded after the search (its `begin_solve` resets the counters).
    let mut rewritten_kept = 0u64;
    for j in ns..n {
        let (ri, rv) = csc.col(j);
        let (i, sigma) = ri
            .iter()
            .zip(rv)
            .find(|(_, &v)| v != 0.0)
            .map(|(&i, &v)| (i, v))?;
        let r2 = red_row[i];
        if r2 == usize::MAX {
            continue;
        }
        has_slack[r2] = true;
        // a x + sigma s = b2, a x in [lo, up]  =>  s in (b2 - [lo, up]) / sigma.
        let (e_lo, e_hi) = ((b2[r2] - f.up[r2]) / sigma, (b2[r2] - f.lo[r2]) / sigma);
        let (mut sl, mut su) = if sigma > 0.0 {
            (e_lo, e_hi)
        } else {
            (e_hi, e_lo)
        };
        if sl.is_nan() {
            sl = f64::NEG_INFINITY;
        }
        if su.is_nan() {
            su = f64::INFINITY;
        }
        // The range carries the rounding of the shifted right-hand side: widen it by a
        // relative 1e-9 so the rebuilt row is a relaxation of the reduced one, not a
        // hair tighter (as `domain_lp_box` does for activity-implied slack ranges).
        let (sl0, su0) = (sl, su);
        sl -= 1e-9 * (1.0 + sl.abs());
        su += 1e-9 * (1.0 + su.abs());
        cols.push(vec![(r2, sigma)]);
        c2.push(0.0);
        // A side of a row presolve rewrote past its shift (`Presolved::row_rewritten`)
        // that moved past the original slack's bound (beyond the rounding allowance) is
        // taken as is: that bound belongs to the original coefficients, and imposing it
        // on the rewritten row cuts feasible points off. Every other side keeps the
        // intersection, which then only undoes the widening above.
        let (ol, ou) = (fin(l[j]), fin(u[j]));
        let past = |reduced: f64, orig: f64, below: bool| {
            orig.is_finite()
                && (if below {
                    reduced < orig - 1e-9 * (1.0 + orig.abs())
                } else {
                    reduced > orig + 1e-9 * (1.0 + orig.abs())
                })
        };
        let (keep_lo, keep_hi) = if p.row_rewritten[r2] {
            (past(sl0, ol, true), past(su0, ou, false))
        } else {
            (false, false)
        };
        if keep_lo || keep_hi {
            rewritten_kept += 1;
        }
        l2.push(if keep_lo {
            if sl.is_finite() {
                sl
            } else {
                -INF
            }
        } else if sl.is_finite() {
            sl.max(ol)
        } else {
            l[j]
        });
        u2.push(if keep_hi {
            if su.is_finite() {
                su
            } else {
                INF
            }
        } else if su.is_finite() {
            su.min(ou)
        } else {
            u[j]
        });
    }
    // Rows presolve added: `a x + s = 0` with `s` in `[-up, -lo]`, widened as above.
    for r2 in 0..m2 {
        if p.keep_rows[r2] < m {
            continue;
        }
        has_slack[r2] = true;
        let (mut sl, mut su) = (-f.up[r2], -f.lo[r2]);
        sl -= 1e-9 * (1.0 + sl.abs());
        su += 1e-9 * (1.0 + su.abs());
        cols.push(vec![(r2, 1.0)]);
        c2.push(0.0);
        l2.push(if sl.is_finite() { sl } else { -INF });
        u2.push(if su.is_finite() { su } else { INF });
    }
    // A slack's box comes from its row's reduced range intersected with the slack's own
    // bounds. When that range is a point, rounding in the shifted right-hand side can
    // put it a hair outside the slack's bounds and leave an empty box (measured on the
    // fac2 OA master: ten slacks at [7.1e-15, 0], [0, -2.2e-15], ...), which the engine
    // then proves infeasible -- a false verdict on a feasible problem. An empty box
    // within rounding is widened to its two ends, a relaxation of the row by at most
    // that much (the postsolved point is re-verified on the original rows). A wider
    // one means presolve missed an infeasibility: the original is solved instead.
    for (lo, hi) in l2.iter_mut().zip(u2.iter_mut()) {
        if *lo > *hi {
            if *lo - *hi <= 1e-9 * (1.0 + lo.abs() + hi.abs()) {
                std::mem::swap(lo, hi);
                crate::profile::incr(crate::profile::Ctr::MilpPresolveEmptyBoxWidened);
            } else {
                return None;
            }
        }
    }
    // A row without a slack is an equality: its reduced range must be a point.
    for r2 in 0..m2 {
        if !has_slack[r2] && f.lo[r2] != f.up[r2] {
            return None;
        }
    }
    let n2 = cols.len();
    let mut cp = vec![0usize];
    let (mut ri2, mut rv2) = (Vec::new(), Vec::new());
    for col in &cols {
        let mut col = col.clone();
        col.sort_by_key(|e| e.0);
        for (i, v) in col {
            ri2.push(i);
            rv2.push(v);
        }
        cp.push(ri2.len());
    }
    let csc2 = SparseCols::from_csc(cp, ri2, rv2);
    // The reduced search gets what presolve left of the budget.
    let mut o2 = clock_from(opts, t0);
    o2.n_struct = k;
    o2.integer_cols = (0..k).filter(|&q| f.is_int[q]).collect();
    // HiGHS's `integer_cols` / `integral_cols` split: the presolve-proved columns stay
    // integral for branching, cuts and propagation, but the heuristics leave them
    // continuous (they are continuous in `rf`, whose verification below is what
    // accepts a point). The caller's own marks (none at today's entry points, which
    // all pass an empty list) are carried through for the columns presolve kept
    // integer.
    assert!(
        p.implied_int_cols.len() == implied
            && p.implied_int_cols
                .iter()
                .all(|&q| f.is_int[q] && !rf.is_int[p.keep_cols[q]]),
        "MILP presolve: implied-integer columns out of step with the stats"
    );
    let mut caller_implied = vec![false; ns];
    for &j in &opts.implied_int_cols {
        if j < ns {
            caller_implied[j] = true;
        }
    }
    o2.implied_int_cols = (0..k)
        .filter(|&q| {
            p.implied_int_cols.binary_search(&q).is_ok()
                || (f.is_int[q] && caller_implied[p.keep_cols[q]])
        })
        .collect();
    o2.initial_incumbent = opts
        .initial_incumbent
        .as_ref()
        .map(|x| p.keep_cols.iter().map(|&j| x[j]).collect());
    let res2 = solve_milp_node_search_sym(
        csc2,
        m2,
        n2,
        &c2,
        &l2,
        &u2,
        &b2,
        obj_const + p.offset,
        &o2,
        None,
        None,
        None,
    );
    // After the search: its `begin_solve` resets the counters.
    crate::profile::record_phase(crate::profile::Phase::MilpPresolve, presolve_dur);
    crate::profile::incr(crate::profile::Ctr::MilpPresolveRuns);
    crate::profile::incr_by(
        crate::profile::Ctr::MilpPresolveRewrittenRowKept,
        rewritten_kept,
    );
    crate::profile::incr_by(crate::profile::Ctr::PresolveImpliedInt, implied as u64);
    crate::profile::incr_by(
        crate::profile::Ctr::MilpPresolveColsRemoved,
        (ns - p.keep_cols.len()) as u64,
    );
    crate::profile::incr_by(
        crate::profile::Ctr::MilpPresolveRowsRemoved,
        m.saturating_sub(p.form.rows.len()) as u64,
    );
    // The reduced problem's verdict is not a certificate for the original: an
    // unbounded one may be a relaxation that dropped implied bounds (aggregator), and
    // an infeasible one rests on a rebuild whose right-hand sides carry the rounding of
    // presolve's shifts (measured: the fac2 OA master, feasible with a verified
    // witness, came back infeasible at the root). Presolve's own infeasibility flag is
    // never trusted either: both are re-decided on the original.
    if matches!(res2.status, MilpStatus::Unbounded | MilpStatus::Infeasible) {
        if std::env::var("DISCOPT_MILP_PRESOLVE_LOG").is_ok() {
            eprintln!(
                "MILP presolve: reduced problem {:?}; solving the original",
                res2.status
            );
        }
        crate::profile::incr(crate::profile::Ctr::MilpPresolveVerifyFallback);
        return None;
    }
    // An incumbent is carried by `obj` (finite), not by the status: a search stopped
    // by a node or time limit returns its incumbent under `IterationLimit`/`TimeLimit`.
    // Keying on `Optimal | Feasible` returned such an incumbent's objective with the
    // zero vector as its point (measured: `max_nodes = 0` on a 6-column equality
    // knapsack, objective 5.0 with x = 0, which violates `sum x = 1`).
    let has_x = res2.obj.is_finite();
    let mut res = res2;
    if has_x {
        let x = p.postsolve(&res.x, ns);
        let x = match settle_postsolved(csc, m, n, c, l, u, b, obj_const, &rf, x, &mut res, opts) {
            Ok(x) => x,
            Err(s) => {
                *seed = s;
                return None;
            }
        };
        // The reported objective is the reduced problem's; it must be the postsolved
        // point's on the ORIGINAL costs, or the solve would report one value for a
        // point worth another. Presolve keeps them equal by construction; a reduction
        // that does not (a noise-coefficient pivot did, `presolve_never_divides_by_a_
        // noise_coefficient`) sends the solve back to the original.
        let xv: f64 = (0..ns).map(|j| c[j] * x[j]).sum::<f64>() + obj_const;
        if !(xv - res.obj).abs().le(&(1e-6 * (1.0 + res.obj.abs()))) {
            if std::env::var("DISCOPT_MILP_PRESOLVE_LOG").is_ok() {
                eprintln!(
                    "MILP presolve: postsolved objective {xv} != reduced {}; solving the original",
                    res.obj
                );
            }
            crate::profile::incr(crate::profile::Ctr::MilpPresolveVerifyFallback);
            return None;
        }
        // Verified on `rf`, where the implied columns are continuous: a point with one
        // of them off integral is a feasible point of the caller's problem.
        if o2
            .implied_int_cols
            .iter()
            .any(|&q| (res.x[q] - res.x[q].round()).abs() > 1e-9)
        {
            crate::profile::incr(crate::profile::Ctr::PresolveImpliedFracResult);
        }
        res.x = x;
    } else {
        res.x = vec![0.0; ns];
    }
    Some(res)
}

/// The tolerance [`settle_postsolved`] verifies a postsolved point at on the original
/// rows (it predates #2354 as a literal; named so the repair LP can match it).
const PRESOLVE_VERIFY_TOL: f64 = 1e-6;

/// #2354: the verification step of [`solve_presolved`]. `x` is the postsolved
/// incumbent of the reduced search `res` (structural columns of the original). `Ok`
/// carries the point to return, which passed `row_form_feasible(rf, ., 1e-6)`, with
/// `res.obj` set to its value when it is a repair. `Err` means "solve the original",
/// with a verified repair to seed that solve when there is one.
///
/// A point that meets the reduced rows can miss the original ones. The measured cause
/// is tolerance, not presolve: aggregation scales rows, so a residual inside a reduced
/// row's relative tolerance (`= 78000`, activity 77999.99818) violates the original
/// row it came from (`<= 0`, activity 1/550; an OA master of `portfol_roundlot`). The
/// whole reduced search used to be discarded for it and the original solved cold.
/// Instead the point is repaired as HiGHS does ([`repair_postsolved`]), and the
/// repair passes the same, unchanged verification or is not used.
#[allow(clippy::too_many_arguments)]
fn settle_postsolved(
    csc: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    obj_const: f64,
    rf: &crate::bnb::milp_presolve::RowForm,
    x: Vec<f64>,
    res: &mut MilpResult,
    opts: &MilpOptions,
) -> Result<Vec<f64>, Option<Vec<f64>>> {
    use crate::bnb::milp_presolve::row_form_feasible;
    if row_form_feasible(rf, &x, PRESOLVE_VERIFY_TOL) {
        return Ok(x);
    }
    let log = std::env::var("DISCOPT_MILP_PRESOLVE_LOG").is_ok();
    let Some((xr, vr)) = repair_postsolved(csc, m, n, c, l, u, b, obj_const, rf, &x, opts) else {
        if log {
            eprintln!(
                "MILP presolve: postsolved point failed verification and its fixed-integer \
                 repair did not verify; solving the original"
            );
        }
        crate::profile::incr(crate::profile::Ctr::MilpPresolveVerifyFallback);
        return Err(None);
    };
    // The repair is a feasible point of the original, so its value is at least the
    // true optimum, which the reduced bound does not exceed. A value below the bound
    // means the two disagree numerically, and neither is trusted.
    let bound_ok = vr >= res.bound - 1e-9 * (1.0 + res.bound.abs());
    // A certificate stays one only if the repair still closes the gap under the
    // search's own stopping rule (`gap_closed`).
    let gap = (vr - res.bound).max(0.0);
    let denom = if opts.rel_gap_max_abs {
        vr.abs().max(res.bound.abs()).max(1e-10)
    } else {
        vr.abs().max(1.0)
    };
    let closes = gap / denom <= opts.gap_tol || opts.abs_gap_tol.is_some_and(|t| gap <= t);
    if !bound_ok || (res.status == MilpStatus::Optimal && !closes) {
        if log {
            eprintln!(
                "MILP presolve: repaired point {vr} (reduced {}, bound {}) does not keep the \
                 reduced verdict; solving the original{}",
                res.obj,
                res.bound,
                if bound_ok { " seeded with it" } else { "" }
            );
        }
        crate::profile::incr(crate::profile::Ctr::MilpPresolveVerifyFallback);
        if !bound_ok {
            return Err(None);
        }
        crate::profile::incr(crate::profile::Ctr::MilpPresolveRepairSeeded);
        return Err(Some(xr));
    }
    if log {
        eprintln!(
            "MILP presolve: postsolved point failed verification; repaired by the \
             fixed-integer LP (objective {vr}, reduced {})",
            res.obj
        );
    }
    crate::profile::incr(crate::profile::Ctr::MilpPresolveRepaired);
    // `bound_ok` admits a repair up to 1e-9 relative below the bound (measured on the
    // #2354 master: 6.6e-10). Lowering the bound to it is sound and keeps the
    // certificate's `bound <= incumbent`.
    res.bound = res.bound.min(vr);
    res.obj = vr;
    Ok(xr)
}

/// #2354: the fixed-integer repair of a postsolved point `x` (structural columns of
/// the original) that failed `row_form_feasible` on `rf`. Port of the repair step in
/// HiGHS's `HighsMipSolverData::transformNewIntegerFeasibleSolution`
/// (`HighsMipSolverData.cpp:1096`; HiGHS is MIT-licensed, see `THIRD_PARTY_NOTICES.md`):
/// every integer column of the original is fixed at `round(x_j)` (refused when that
/// leaves its bounds), and the original LP, slacks included, is solved cold for the
/// rest. HiGHS solves that LP at the MIP feasibility tolerance
/// (`HighsMipSolverData.cpp:1156`); the in-house equivalent is a priced elastic
/// column per row and sign, bounded by half the verification tolerance (see the body).
/// The point must then pass the caller's unchanged verification,
/// `row_form_feasible(rf, ., PRESOLVE_VERIFY_TOL)`, with integers written exactly.
///
/// Returns the repaired structural point and its objective `cᵀx + obj_const` on the
/// original costs, or `None` when the LP is not `Optimal` or the point does not
/// verify. The point is a candidate only: what it may certify is the caller's call.
#[allow(clippy::too_many_arguments)]
fn repair_postsolved(
    csc: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    obj_const: f64,
    rf: &crate::bnb::milp_presolve::RowForm,
    x: &[f64],
    opts: &MilpOptions,
) -> Option<(Vec<f64>, f64)> {
    use crate::bnb::milp_presolve::row_form_feasible;
    crate::profile::incr(crate::profile::Ctr::MilpPresolveRepairAttempts);
    let refuse = |why: std::fmt::Arguments<'_>| {
        if std::env::var("DISCOPT_MILP_PRESOLVE_LOG").is_ok() {
            eprintln!("MILP presolve: fixed-integer repair refused: {why}");
        }
        None
    };
    let ns = rf.n;
    let (mut fl, mut fu) = (l.to_vec(), u.to_vec());
    for j in 0..ns {
        if rf.is_int[j] {
            let r = x[j].round();
            if r < l[j] || r > u[j] {
                return refuse(format_args!(
                    "column {j} rounds to {r} outside [{}, {}]",
                    l[j], u[j]
                ));
            }
            fl[j] = r;
            fu[j] = r;
        }
    }
    // HiGHS solves the repair LP at the MIP feasibility tolerance and keeps any primal
    // feasible answer (`primal_feasibility_tolerance = mip_feasibility_tolerance`). The
    // in-house engine's tolerance is not that knob -- it is one feasibility/optimality
    // tolerance in scaled space, so raising it does not make the LP accept a point that
    // misses a row by less than the verification allows. The equivalent here is
    // explicit: each row gets an elastic column bounded by half the verification's
    // tolerance (`row_form_feasible` allows `tol * (1 + |activity|)`, never less than
    // `tol`), so every LP-feasible point is inside what the unchanged verification
    // accepts, and the verification still decides. Measured on the #2354 master:
    // lot-sizing rows fix the continuous columns at `n_k / lot_k`, the budget row then
    // misses `= 1` by 2.3e-8, and the exact fixed LP is infeasible (HiGHS at 1e-7
    // agrees; at 1e-6 it is feasible), so without the elastic columns the engine
    // returns `Numerical` with the residual pushed onto a lot row (1.8e-3).
    let elastic = 0.5 * PRESOLVE_VERIFY_TOL;
    // The elastic columns are priced, so the LP uses only the violation it needs: free
    // violation would buy objective (measured on the #2354 master: 5e-7 below the
    // reduced bound, which the caller then rightly refuses). At this price a column
    // pays for itself only through a row whose dual exceeds 1e4 times the largest cost.
    let price = 1e4 * (1.0 + c[..n].iter().fold(0.0_f64, |a, v| a.max(v.abs())));
    let (cp, ri, va) = csc.raw();
    let (mut cp2, mut ri2, mut va2) = (cp.to_vec(), ri.to_vec(), va.to_vec());
    for sign in [1.0, -1.0] {
        for i in 0..m {
            ri2.push(i);
            va2.push(sign);
            cp2.push(ri2.len());
        }
    }
    let cols = SparseCols::from_csc(cp2, ri2, va2);
    let mut c2 = c.to_vec();
    c2.resize(n + 2 * m, price);
    fl.resize(n + 2 * m, 0.0);
    fu.resize(n + 2 * m, elastic);
    // The engine's own cold entry (equilibration, the #1935 original-space audit and
    // the #2212 logical-basis rescue), so `x` comes back in original coordinates.
    let sol = crate::lp::simplex::solve_lp_cols_scaled(
        cols,
        m,
        n + 2 * m,
        &c2,
        &fl,
        &fu,
        b,
        &opts.simplex,
    );
    if sol.status != LpStatus::Optimal || sol.x.len() != n + 2 * m {
        return refuse(format_args!("repair LP {:?}", sol.status));
    }
    let mut xr = sol.x[..ns].to_vec();
    for j in 0..ns {
        if rf.is_int[j] {
            xr[j] = fl[j];
        }
    }
    if !row_form_feasible(rf, &xr, PRESOLVE_VERIFY_TOL) {
        return refuse(format_args!(
            "repaired point (LP {:?}) misses the original rows",
            sol.status
        ));
    }
    let v = (0..ns).map(|j| c[j] * xr[j]).sum::<f64>() + obj_const;
    v.is_finite().then_some((xr, v))
}

/// The box the #1296 gate measures an entry's reach over (#2107): the caller's
/// bounds contracted by FBBT on the caller's own rows.
///
/// The gate asks whether an entry the LP ignores can move its row past the
/// feasibility tolerance at some *feasible* point. FBBT is a sound contraction (it
/// removes only points that violate a row, with outward-rounded arithmetic), so
/// every feasible point lies in this box and the reach it gives is still an upper
/// bound on the term's effect -- the question is unchanged, only answered over a
/// smaller superset of the feasible set. Measured on the `clay0204hfsg` OA master
/// (#2107): gradient noise of 2e-14 to 1e-11 on columns declared `[0, inf)` whose
/// rows bound them by 12.4-87 withdrew every certificate, so the in-house engine
/// could never confirm a HiGHS master claim there. The #1296 witnesses keep their
/// verdict: `y - 1e11 t <= 0`, `t <= 1` bounds `y` only by `1e11`, and an `eps*y`
/// noise entry still moves its row by O(1) over it.
///
/// This runs whether or not `opts.presolve` is set: it decides only the gate, not
/// the box the search uses. A box FBBT proves empty falls back to the caller's
/// bounds; the search itself then reports the infeasibility.
fn tiny_entry_gate_box(
    csc: &SparseCols,
    m: usize,
    n: usize,
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &MilpOptions,
) -> (Vec<f64>, Vec<f64>) {
    let mut is_int = vec![false; n];
    for &j in &opts.integer_cols {
        if j < opts.n_struct.min(n) {
            is_int[j] = true;
        }
    }
    let pr = fbbt_rows(csc, m, n, l, u, b, &is_int, opts.simplex.tol);
    if pr.infeasible {
        return (l.to_vec(), u.to_vec());
    }
    (pr.l, pr.u)
}

/// Whether the constraint matrix holds an entry the LP layer cannot represent
/// faithfully (#1296).
///
/// Equilibration ignores an entry below [`MAX_LINE_RANGE`] times its row's or
/// column's largest magnitude, so such an entry is never scaled up and sits under
/// the simplex's zero tolerances: the node LPs behave as if it were absent. That
/// is harmless when the term `a_ij x_j` cannot move its row past the feasibility
/// tolerance over the column's box. It is not harmless when the column is open or
/// wide: on `W x - 1e-11 y <= cap`, `y - 1e11 t <= 0`, the dropped term is worth
/// O(1), and the driver certified an optimum 0.36 above a point it had itself
/// found. Any such entry withdraws the certificate; the incumbent is untouched.
///
/// Open bounds are tested on the bound against the `1e20` sentinel, never on the
/// product (see `presolve::contrib`).
fn has_unscalable_tiny_entry(
    csc: &SparseCols,
    m: usize,
    n: usize,
    l: &[f64],
    u: &[f64],
    b: &[f64],
) -> bool {
    let (col_ptr, row_idx, vals) = csc.raw();
    let mut row_max = vec![0.0f64; m];
    let mut col_max = vec![0.0f64; n];
    for j in 0..n {
        for idx in col_ptr[j]..col_ptr[j + 1] {
            let a = vals[idx].abs();
            row_max[row_idx[idx]] = row_max[row_idx[idx]].max(a);
            col_max[j] = col_max[j].max(a);
        }
    }
    for j in 0..n {
        let open = l[j] <= -INF || u[j] >= INF;
        let reach = l[j].abs().max(u[j].abs());
        for idx in col_ptr[j]..col_ptr[j + 1] {
            let a = vals[idx].abs();
            let i = row_idx[idx];
            if a == 0.0 || (a >= MAX_LINE_RANGE * row_max[i] && a >= MAX_LINE_RANGE * col_max[j]) {
                continue;
            }
            if open || a * reach > TINY_ENTRY_ROW_TOL * b[i].abs().max(1.0) {
                return true;
            }
        }
    }
    false
}

/// Row movement a noise-floor entry may cause before it withdraws a certificate:
/// the node LP's own primal feasibility scale.
const TINY_ENTRY_ROW_TOL: f64 = 1e-9;

/// Largest effect, relative to its row's own scale `max(|b_i|, max_j |a_ij|)`, a
/// noise entry may have and still be relaxed into the row's slack (#2107).
///
/// Soundness does not depend on this value -- any relaxation is a superset of the
/// feasible set -- it caps the bound strength given up. It is relative with no
/// unit floor on purpose: on the #1537 row-scaled witness (`1e-6 (x - y) <= 1e-6`)
/// an absolute 1e-6 would be the whole row, and the entry must keep withdrawing.
const NOISE_RELAX_ROW_TOL: f64 = 1e-6;

/// Largest TOTAL effect the relaxed entries of one row may have, in the row's own
/// units (#2107). The search runs on the relaxed rows, and so does its incumbent
/// check: a point it accepts satisfies an original row only to within the effect
/// relaxed out of it. This cap keeps that below the 1e-6 feasibility tolerance
/// incumbents are verified at downstream. Without it, `x - 1e12 z <= 0` with
/// `x in [0, 10]` (the #1537 big-M fixture) relaxed `x` away, an effect of 10
/// that is negligible only next to 1e12, and the driver returned `x = 10, z = 0`,
/// infeasible by 10.
const NOISE_RELAX_ABS_TOL: f64 = 1e-7;

/// `DISCOPT_MILP_NOISE_RELAX` (#2107): relax negligible noise-floor entries into
/// their row's slack instead of withdrawing the certificate, and measure the #1296
/// gate over the FBBT-implied box ([`tiny_entry_gate_box`]). Default ON; `=0`
/// restores the #1296 behaviour exactly (the gate on the caller's box, every
/// flagged entry withdraws).
///
/// Kept as an opt-out for a shipped default (CLAUDE.md section 5): a master with
/// no noise entry is untouched bit-for-bit, and one with only noise entries the
/// gate already tolerated is too; only a solve that would otherwise report
/// `bound = -inf` changes.
fn noise_relax_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("DISCOPT_MILP_NOISE_RELAX")
            .is_ok_and(|v| matches!(v.trim(), "0" | "false" | "no" | "off"))
    })
}

/// The relaxed problem [`relax_noise_entries`] builds.
struct NoiseRelaxation {
    csc: SparseCols,
    l: Vec<f64>,
    u: Vec<f64>,
    relaxed: usize,
    /// Of `relaxed`, entries admitted only through `MilpOptions::relaxable_rows`.
    relaxed_by_mask: usize,
}

/// Remove every noise-floor entry the #1296 gate would withdraw on, when its
/// effect can be absorbed into its row's slack (#2107).
///
/// **Mechanism.** Row `i` is `sum_j a_ij z_j + s z_k = b_i` with `z_k` its slack: a
/// continuous, zero-cost column with no other entry. For a noise entry `a_id` on a
/// column whose implied box (`gate_l`/`gate_u`, see [`tiny_entry_gate_box`]) is
/// finite, substitute `z_k' = z_k + a_id z_d / s`. Row `i` becomes the same row
/// without the entry, and `z_k'` ranges over `[l_k, u_k] + a_id [gl_d, gu_d] / s`
/// (outward-rounded). Column `k` appears nowhere else and costs nothing, so every
/// feasible point of the original maps to a feasible point of the relaxed problem
/// with the same objective: its optimum, and so every dual bound the search
/// derives on it, is a valid lower bound on the original. Integrality is untouched.
///
/// Only an entry whose worst-case effect `|a_id| * reach_d` is at most
/// [`NOISE_RELAX_ROW_TOL`] of the row's scale, and keeps the row's total relaxed
/// effect within [`NOISE_RELAX_ABS_TOL`], is relaxed; the rest are left for the
/// gate. Measured on the `clay0204hfsg` OA master (#2107): 9 gradient-noise entries
/// (2e-14 to 6.5e-11) on columns declared `[0, inf)` with implied reach <= 58.5,
/// worst effect 3.7e-9 against a row scale near 1. Returns `None` when nothing was
/// relaxed, so a model with no such entry runs on the caller's data unchanged.
#[allow(clippy::too_many_arguments)]
fn relax_noise_entries(
    csc: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    gate_l: &[f64],
    gate_u: &[f64],
    opts: &MilpOptions,
) -> Option<NoiseRelaxation> {
    let (col_ptr, row_idx, vals) = csc.raw();
    let ns = opts.n_struct.min(n);
    let mut is_int = vec![false; n];
    for &j in &opts.integer_cols {
        if j < ns {
            is_int[j] = true;
        }
    }
    let mut row_max = vec![0.0f64; m];
    let mut col_max = vec![0.0f64; n];
    for j in 0..n {
        for idx in col_ptr[j]..col_ptr[j + 1] {
            let a = vals[idx].abs();
            row_max[row_idx[idx]] = row_max[row_idx[idx]].max(a);
            col_max[j] = col_max[j].max(a);
        }
    }
    // A row's slack: a non-structural, continuous, zero-cost singleton column.
    let mut slack: Vec<Option<(usize, f64)>> = vec![None; m];
    for k in ns..n {
        if col_ptr[k + 1] - col_ptr[k] == 1 && c[k] == 0.0 && !is_int[k] {
            let idx = col_ptr[k];
            if vals[idx] != 0.0 && slack[row_idx[idx]].is_none() {
                slack[row_idx[idx]] = Some((k, vals[idx]));
            }
        }
    }
    let mut keep = vec![true; vals.len()];
    let mut l_new = l.to_vec();
    let mut u_new = u.to_vec();
    let mut relaxed = 0usize;
    let mut relaxed_by_mask = 0usize;
    let mut row_effect = vec![0.0f64; m];
    for j in 0..n {
        let (gl, gu) = (gate_l[j], gate_u[j]);
        if gl <= -INF || gu >= INF {
            continue;
        }
        let reach = gl.abs().max(gu.abs());
        for idx in col_ptr[j]..col_ptr[j + 1] {
            let a = vals[idx];
            let i = row_idx[idx];
            if a == 0.0
                || (a.abs() >= MAX_LINE_RANGE * row_max[i]
                    && a.abs() >= MAX_LINE_RANGE * col_max[j])
            {
                continue;
            }
            let Some((k, s)) = slack[i] else { continue };
            let effect = a.abs() * reach;
            let row_scale = b[i].abs().max(row_max[i]);
            // #2223: a caller-marked row (see `MilpOptions::relaxable_rows`) caps
            // its total at the relative feasibility tolerance on its right-hand side
            // (unit floor) instead of the absolute cap; never tighter than the
            // unmasked cap. Measured against `|b_i|`, not the row's largest entry,
            // so a big-M row (`x - 1e12 z <= 0`, #1537) still cannot relax away an
            // O(1) term: its cap is 1e-6.
            let masked = opts
                .relaxable_rows
                .as_ref()
                .is_some_and(|r| r.get(i).copied().unwrap_or(false));
            let row_cap = if masked {
                NOISE_RELAX_ABS_TOL.max(NOISE_RELAX_ROW_TOL * b[i].abs().max(1.0))
            } else {
                NOISE_RELAX_ABS_TOL
            };
            if k == j
                || effect > NOISE_RELAX_ROW_TOL * row_scale
                || row_effect[i] + effect > row_cap
            {
                continue;
            }
            if row_effect[i] + effect > NOISE_RELAX_ABS_TOL {
                relaxed_by_mask += 1;
            }
            row_effect[i] += effect;
            // a * z_j over [gl, gu], rounded outward, then divided by the slack's s.
            let tmin = mul_down(a, gl).min(mul_down(a, gu));
            let tmax = mul_up(a, gl).max(mul_up(a, gu));
            let (dlo, dhi) = if s > 0.0 {
                (div_down(tmin, s), div_up(tmax, s))
            } else {
                (div_down(tmax, s), div_up(tmin, s))
            };
            if l_new[k] > -INF {
                l_new[k] = add_down(l_new[k], dlo);
            }
            if u_new[k] < INF {
                u_new[k] = add_up(u_new[k], dhi);
            }
            keep[idx] = false;
            relaxed += 1;
        }
    }
    if relaxed == 0 {
        return None;
    }
    let mut cp = Vec::with_capacity(n + 1);
    let mut ri = Vec::with_capacity(vals.len() - relaxed);
    let mut vv = Vec::with_capacity(vals.len() - relaxed);
    cp.push(0usize);
    for j in 0..n {
        for idx in col_ptr[j]..col_ptr[j + 1] {
            if keep[idx] {
                ri.push(row_idx[idx]);
                vv.push(vals[idx]);
            }
        }
        cp.push(ri.len());
    }
    Some(NoiseRelaxation {
        csc: SparseCols::from_csc(cp, ri, vv),
        l: l_new,
        u: u_new,
        relaxed,
        relaxed_by_mask,
    })
}

/// Downgrade a result whose search ran on an LP that could not be trusted
/// (#1296). The incumbent, if any, was re-verified on the original rows and is
/// kept; every proof is dropped: `Optimal` becomes `Feasible`, `Infeasible` and
/// `Unbounded` become `NodeLimit` (no claim either way), and the bound becomes
/// `-inf`.
fn withdraw_certificate(res: &mut MilpResult) {
    res.status = match res.status {
        MilpStatus::Optimal | MilpStatus::Feasible => MilpStatus::Feasible,
        MilpStatus::Infeasible | MilpStatus::Unbounded | MilpStatus::NodeLimit => {
            MilpStatus::NodeLimit
        }
    };
    res.bound = f64::NEG_INFINITY;
}

/// The root box the search starts from: integer columns rounded to integer bounds
/// (#1287), then -- when `opts.presolve` -- root presolve's sound bound tightening.
/// `None` when either step proves the box empty.
struct RootBox {
    base_l: Vec<f64>,
    base_u: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn root_box(
    csc_w: &SparseCols,
    m: usize,
    n: usize,
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &MilpOptions,
    is_int: &[bool],
    is_int_full: &[bool],
) -> Option<RootBox> {
    let ns = opts.n_struct;
    // #1287: integer columns take integer bounds before anything reads them.
    let mut l_round = l.to_vec();
    let mut u_round = u.to_vec();
    if !round_integer_bounds(&mut l_round[..ns], &mut u_round[..ns], is_int) {
        return None;
    }
    if row_side_round_enabled() {
        let k = round_integral_row_sides(
            csc_w,
            m,
            n,
            ns,
            is_int,
            &mut l_round,
            &mut u_round,
            b,
            opts.relaxable_rows.as_deref(),
        );
        crate::profile::incr_by(crate::profile::Ctr::MilpRowSidesRounded, k as u64);
    }
    // --- presolve: sound, dimension-preserving root bound tightening ---
    // Only narrows bounds (interval/FBBT contraction), so it never cuts a
    // feasible solution and needs no postsolve; the tightened bounds seed both
    // the tree's global bounds and the node LPs. A proven-empty box ⇒ infeasible.
    let (base_l, base_u) = if opts.presolve {
        // cert:T0.3 — time root presolve bound reduction.
        let pr = {
            let _t = crate::profile::Timer::new(crate::profile::Phase::NodeReduce);
            fbbt_rows(
                csc_w,
                m,
                n,
                &l_round,
                &u_round,
                b,
                is_int_full,
                opts.simplex.tol,
            )
        };
        if pr.infeasible {
            return None;
        }
        (pr.l, pr.u)
    } else {
        (l_round, u_round)
    };
    Some(RootBox { base_l, base_u })
}

/// What a solve's root preparation concludes, without searching (highs-parity P3.1,
/// the handle's `presolve_only()`): the same #2107 entry relaxation
/// ([`prepare_entry`]), #1287 integer rounding and root presolve the search runs,
/// with root presolve forced on. `true` means that box is proven empty -- the
/// verdict a `presolve=true` solve returns as `Infeasible` with zero nodes;
/// `false` decides nothing.
#[allow(clippy::too_many_arguments)]
pub fn milp_presolve_verdict(
    csc: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &MilpOptions,
) -> bool {
    let mut o = opts.clone();
    o.presolve = true;
    let prep = prepare_entry(csc, m, n, c, l, u, b, &o);
    let l = prep.l.as_deref().unwrap_or(l);
    let u = prep.u.as_deref().unwrap_or(u);
    let ns = o.n_struct;
    let mut is_int = vec![false; ns];
    for &j in &o.integer_cols {
        if j < ns {
            is_int[j] = true;
        }
    }
    let mut is_int_full = vec![false; n];
    is_int_full[..ns].copy_from_slice(&is_int);
    root_box(&prep.csc, m, n, l, u, b, &o, &is_int, &is_int_full).is_none()
}

/// The #2107 / #1296 entry stage of [`solve_milp_node_hooked`]: the noise-entry
/// relaxation (when enabled) and the unscalable-entry gate, on the caller's rows.
struct PreparedEntry {
    csc: SparseCols,
    l: Option<Vec<f64>>,
    u: Option<Vec<f64>>,
    n_relaxed: u64,
    n_relaxed_masked: u64,
    unscalable: bool,
}

#[allow(clippy::too_many_arguments)]
fn prepare_entry(
    csc_w: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &MilpOptions,
) -> PreparedEntry {
    // #1296: decided on the caller's rows, before any cut changes them, over the
    // box those rows imply (#2107; see `tiny_entry_gate_box`).
    let (mut gate_l, mut gate_u) = if noise_relax_enabled() {
        tiny_entry_gate_box(&csc_w, m, n, l, u, b, opts)
    } else {
        (l.to_vec(), u.to_vec())
    };
    // #2107: a noise entry whose effect is negligible on its row's own scale is
    // relaxed into the row's slack rather than left to withdraw the certificate.
    let mut csc_w = csc_w;
    let mut l_relaxed: Option<Vec<f64>> = None;
    let mut u_relaxed: Option<Vec<f64>> = None;
    let mut n_relaxed = 0u64;
    let mut n_relaxed_masked = 0u64;
    if noise_relax_enabled() {
        if let Some(r) = relax_noise_entries(&csc_w, m, n, c, l, u, b, &gate_l, &gate_u, opts) {
            n_relaxed = r.relaxed as u64;
            n_relaxed_masked = r.relaxed_by_mask as u64;
            csc_w = r.csc;
            (gate_l, gate_u) = tiny_entry_gate_box(&csc_w, m, n, &r.l, &r.u, b, opts);
            l_relaxed = Some(r.l);
            u_relaxed = Some(r.u);
        }
    }
    let unscalable = has_unscalable_tiny_entry(&csc_w, m, n, &gate_l, &gate_u, b);
    PreparedEntry {
        csc: csc_w,
        l: l_relaxed,
        u: u_relaxed,
        n_relaxed,
        n_relaxed_masked,
        unscalable,
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_milp_node_search(
    mut csc_w: SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    obj_const: f64,
    opts: &MilpOptions,
    hook: Option<&dyn MilpDebugHook>,
    lazy: Option<&dyn MilpLazyHook>,
    node: Option<&dyn MilpNodeHook>,
) -> MilpResult {
    // The HiGHS configuration's LP-level members (graduated default-ON for the MILP
    // engine, `highs_config`): set here, on the engine's own LP options, so LPs solved
    // outside the engine keep `SimplexOptions::default()`'s values.
    let milp_opts: MilpOptions;
    let opts = {
        let mut s = opts.simplex.clone();
        crate::lp::simplex::dual::milp_lp_members(&mut s);
        let same = s.dual_noise_rows == opts.simplex.dual_noise_rows
            && s.dual_perturb_first == opts.simplex.dual_perturb_first
            && s.subtol_ladder == opts.simplex.subtol_ladder
            && s.warm_flip_boxed == opts.simplex.warm_flip_boxed;
        if same {
            opts
        } else {
            let mut o = opts.clone();
            o.simplex = s;
            milp_opts = o;
            &milp_opts
        }
    };
    // A hook with a zero round budget can never fire; drop it here so every
    // fire-site downstream is a single `Option` test and the "zero effect when
    // absent" guarantee covers "present but disabled" too.
    let node = if opts.node_hook_rounds == 0 || opts.node_hook_cut_cap == 0 {
        None
    } else {
        node
    };
    // Depth is tracked for the whole call, including every early return, by the
    // RAII guard. Only the OUTERMOST solve may reset the profile counters: a
    // nested driver call would otherwise wipe the parent's measurement mid-run
    // (CLAUDE.md §6).
    let (_milp_depth_guard, milp_depth) = MilpDepthGuard::enter();
    if milp_depth == 0 {
        crate::profile::begin_solve();
    }
    reset_heur_lp_iters_here();
    let ns = opts.n_struct;
    let is_int = {
        let mut v = vec![false; ns];
        for &j in &opts.integer_cols {
            if j < ns {
                v[j] = true;
            }
        }
        v
    };
    let int_info: Vec<VarBranchInfo> = (0..ns)
        .filter(|&j| is_int[j])
        .map(|j| VarBranchInfo {
            offset: j,
            size: 1,
            is_integer: true,
        })
        .collect();

    let mut is_int_full = vec![false; n];
    is_int_full[..ns].copy_from_slice(&is_int);
    // HiGHS's `integer_cols` beside `integral_cols` (`HighsMipSolverData.cpp:1013-1050`):
    // the columns a primal heuristic rounds, fixes or checks for integrality are the
    // true integers only; the presolve-implied ones (`opts.implied_int_cols`) are left
    // continuous there (`HighsPrimalHeuristics.cpp:44`). Branching, node integer
    // feasibility, cuts, propagation, reduced-cost fixing and the lattice keep `is_int`.
    let heur_is_int = {
        let mut v = is_int.clone();
        assert_implied_subset(opts);
        for &j in &opts.implied_int_cols {
            v[j] = false;
        }
        v
    };

    // #1287 integer rounding, then root presolve: one helper, shared with
    // `milp_presolve_verdict` (highs-parity P3.1) so a handle's `presolve_only()`
    // reports exactly the verdict this search would reach.
    let Some(rb) = root_box(&csc_w, m, n, l, u, b, opts, &is_int, &is_int_full) else {
        return MilpResult {
            status: MilpStatus::Infeasible,
            stop: MilpStop::None,
            x: vec![0.0; ns],
            obj: f64::INFINITY,
            bound: f64::INFINITY,
            nodes: 0,
            lp_iters: 0,
            lazy_calls: 0,
            lazy_requeues: 0,
            node_calls: 0,
            node_cuts_added: 0,
            root_cut_rows: 0,
            strong_probe_lps: 0,
            bound_hook_calls: 0,
            bound_hook_raised: 0,
        };
    };
    let RootBox { base_l, base_u } = rb;

    let glb = base_l[..ns].to_vec();
    let gub = base_u[..ns].to_vec();
    let mut tm = TreeManager::new(ns, glb, gub, int_info, opts.selection);
    tm.set_branch_rule(opts.branch_rule);
    // Objective-lattice fathoming. Derived from the ORIGINAL cost vector and
    // integrality pattern, before any cut adds a slack column to `c_w`: the
    // lattice is a property of the model, and appended slacks carry zero cost so
    // they would not change it, but reading `c` here keeps that independent of
    // what the cut loop does later.
    let lattice = if obj_integrality_enabled() {
        let base = crate::bnb::obj_integral::objective_granularity(
            &c[..ns],
            &is_int,
            &base_l[..ns],
            &base_u[..ns],
        );
        if obj_lattice_subst_enabled() {
            // Bounds are the presolved ones on purpose: presolve only narrows and
            // never cuts a feasible point, so a column it fixed is fixed at every
            // point the tree can still reach -- which is all the lattice claim is
            // quantified over, and it resolves strictly more objectives.
            let subst = crate::bnb::obj_integral::objective_lattice_opts(
                c,
                &is_int,
                &base_l,
                &base_u,
                &crate::bnb::obj_integral::LatticeRows {
                    csc: &csc_w,
                    b,
                    m,
                    n,
                },
                obj_lattice_interval_enabled().then_some((l, u)),
            );
            // Counted for the top-level solve only: a nested sub-MIP (root RENS) on the
            // same rows resolves the lattice again and reported 2 for one solve.
            if base.is_none() && subst.is_some() && milp_depth == 0 {
                crate::profile::incr(crate::profile::Ctr::ObjLatticeSubst);
            }
            subst
        } else {
            base
        }
    } else {
        None
    };
    tm.set_objective_lattice(
        lattice.map(|l| l.spacing),
        obj_const + lattice.map_or(0.0, |l| l.shift),
        lattice.map_or(0.0, |l| l.drift),
    );
    // A lattice built over presolve-implied integer columns (`opts.implied_int_cols`)
    // holds at the integral points the tree branches to, not at every feasible point:
    // the heuristics leave those columns continuous (HiGHS's `integer_cols`), so an
    // incumbent may sit off the lattice. A dual-detected column is integral at some
    // optimum only, and a primal-detected one is integral at a heuristic's point only
    // up to its feasibility tolerance. Either way the lattice is an `optimum_only` one:
    // the optimal value is still a lattice point (some optimum has every implied column
    // integral), so the bound lift stays sound, and `cutoff_for` cuts below the largest
    // lattice point under an off-lattice incumbent.
    let lattice = lattice.map(|mut l| {
        l.optimum_only |= !opts.implied_int_cols.is_empty();
        l
    });
    tm.set_objective_lattice_optimum_only(lattice.is_some_and(|l| l.optimum_only));
    if lattice.is_some_and(|l| l.optimum_only) && milp_depth == 0 {
        crate::profile::incr(crate::profile::Ctr::ObjLatticeInterval);
    }
    tm.initialize();

    // Working LP, possibly augmented with root cuts. Cuts add rows + slack
    // columns; structural columns [0, ns) are untouched, so the tree's
    // structural bounds still apply unchanged.
    let mut b_w = b.to_vec();
    let mut c_w = c.to_vec();
    let mut l_w = base_l;
    let mut u_w = base_u;
    let mut m_w = m;
    let mut n_w = n;

    // --- Lazy separation state (only live when `lazy` is Some) ---
    // Cuts a lazy separator produced, awaiting the next batch-boundary fold.
    // Kept apart from the node-cut pool because a lazy cut is not optional: it
    // is the only thing that stops the vetoed point from coming back, so it is
    // exempt from the pool's `node_cut_cap` budget.
    let mut lazy_pending: Vec<GomoryCut> = Vec::new();
    let mut lazy_sigs: HashSet<Vec<(u32, i64)>> = HashSet::new();
    // Per-node lazy re-solve counts, against `LAZY_REQUEUE_CAP`.
    let mut lazy_requeues: HashMap<NodeId, u32> = HashMap::new();
    // Set when the separator itself failed; the search stops uncertified.
    let mut lazy_failed = false;
    // Set when the FRACTIONAL separator itself failed; the search stops
    // uncertified for the same reason (CLAUDE.md §7): a caller that asked for
    // cuts and got an exception must not be handed a result that reads as if the
    // separator simply found nothing.
    let mut node_failed = false;
    // Executed separator calls, for the caller's anti-vacuity check (§6).
    let mut lazy_calls: usize = 0;
    // Total re-queue events across all nodes (the per-node counts above are
    // consumed by the cap; this one is reported).
    let mut lazy_requeue_events: usize = 0;

    // --- Fractional-node separation state (only live when `node` is Some) ---
    // Rows the node separator produced, awaiting the next batch-boundary fold.
    // Kept in the same vector family as the lazy ones but budgeted separately:
    // a fractional cut only tightens, so it is optional and capped, where a lazy
    // cut is mandatory and exempt.
    let mut node_pending: Vec<GomoryCut> = Vec::new();
    // Executed node-separator calls, for the caller's anti-vacuity check (§6).
    let mut node_calls: usize = 0;
    // Rows the node separator contributed that survived dedup and the cap.
    let mut node_cuts_added: usize = 0;
    // Per-node separation-round counts, against `opts.node_hook_rounds`.
    let mut node_rounds: HashMap<NodeId, u32> = HashMap::new();
    // Dedup + record a batch of separator rows into `lazy_pending`. Returns how
    // many were new (a fully-duplicate veto cannot make progress, so the caller
    // counts on the re-queue cap to break the loop).
    macro_rules! stage_lazy_cuts {
        ($cuts:expr) => {{
            let mut fresh = 0usize;
            for cut in $cuts {
                if lazy_sigs.insert(cut_signature(&cut)) {
                    lazy_pending.push(cut);
                    fresh += 1;
                }
            }
            fresh
        }};
    }

    // #2302: after a veto, ask the separator for a point it has verified on its
    // own terms (the LP/NLP-BB master's fixed-NLP solution). The point is held to
    // the same terms as a seed -- integral, in the box, every current row within
    // tolerance -- and then to the separator itself, and becomes the incumbent only
    // if all three accept it and it improves. A hook without the method returns
    // `None`, so a search without it is unchanged to the instruction.
    macro_rules! offer_lazy_candidate {
        ($h:expr) => {{
            if let Some(cand) = $h.incumbent_candidate() {
                if let Some((sx, sobj)) = validate_seed_incumbent(
                    &cand,
                    ns,
                    &heur_is_int,
                    &csc_w,
                    &b_w,
                    &c_w,
                    &l_w,
                    &u_w,
                    m_w,
                    n_w,
                ) {
                    let improves = tm.incumbent().is_none_or(|(_, v)| sobj + obj_const < v);
                    if improves {
                        lazy_calls += 1;
                        match $h.separate(&sx) {
                            MilpLazyVerdict::Accept => {
                                tm.inject_incumbent(sx, sobj + obj_const);
                            }
                            MilpLazyVerdict::Reject(cuts) => {
                                let _ = stage_lazy_cuts!(cuts);
                            }
                            MilpLazyVerdict::Failed => {
                                lazy_failed = true;
                            }
                        }
                    }
                }
            }
        }};
    }

    // Dedup + record a batch of fractional-separator rows into `node_pending`,
    // honouring `node_hook_cut_cap`. Shares `lazy_sigs` with the lazy separator
    // so a row already in the relaxation is never added twice, whichever hook
    // produced it. Returns how many were new (zero means the round separated
    // nothing the matrix does not already carry, so re-solving the node cannot
    // move its bound and the caller must not re-queue it).
    macro_rules! stage_node_cuts {
        ($cuts:expr) => {{
            let mut fresh = 0usize;
            for cut in $cuts {
                if node_cuts_added + fresh >= opts.node_hook_cut_cap {
                    break;
                }
                if lazy_sigs.insert(cut_signature(&cut)) {
                    node_pending.push(cut);
                    fresh += 1;
                }
            }
            node_cuts_added += fresh;
            fresh
        }};
    }

    // --- Caller-seeded incumbent: validate, then inject before the search ---
    // Runs on the pre-cut matrix (all rows are original rows here) with the
    // presolve-tightened bounds (FBBT never cuts a feasible point, so a
    // genuinely feasible seed survives the tightening). A seed that cannot be
    // proven feasible is dropped silently — seeding is an optimization and
    // must never be able to produce a false certificate.
    // Diagnostic instrument (gap plan §12.27): `DISCOPT_MILP_SEED_POINT=<file>` seeds the
    // top-level solve with a point in the driver's own column space (the format
    // `DISCOPT_MILP_DUMP_INCUMBENT` writes), for entry experiments that need an
    // incumbent from the start. It goes through the same validation as any seed, so a
    // wrong file is dropped, never trusted. Off when unset.
    let seed_file: Option<Vec<f64>> = if milp_depth == 0 && opts.initial_incumbent.is_none() {
        std::env::var("DISCOPT_MILP_SEED_POINT").ok().map(|path| {
            std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("DISCOPT_MILP_SEED_POINT {path}: {e}"))
                .split_ascii_whitespace()
                .map(|t| t.parse::<f64>().expect("seed point value"))
                .collect()
        })
    } else {
        None
    };
    // HiGHS's pre-root heuristics (`DISCOPT_MILP_TRIVIAL_HEUR`,
    // `DISCOPT_MILP_FEAS_JUMP`): a top-level solve with no seed and no lazy
    // separator; the point goes through the same validation and separator as any
    // seed below.
    let pre_root_seed: Option<Vec<f64>> = (milp_depth == 0
        && opts.heuristics
        && lazy.is_none()
        && opts.initial_incumbent.is_none()
        && seed_file.is_none())
    .then(|| {
        let deadline = opts
            .time_limit_s
            .map(|tl| std::time::Instant::now() + std::time::Duration::from_secs_f64(tl));
        pre_root_heuristic_seed(
            &csc_w,
            m_w,
            n_w,
            ns,
            &b_w,
            &c_w,
            &l_w,
            &u_w,
            &is_int_full,
            &heur_is_int,
            deadline,
        )
    })
    .flatten();
    if let Some(seed) = opts
        .initial_incumbent
        .as_ref()
        .or(seed_file.as_ref())
        .or(pre_root_seed.as_ref())
    {
        if let Some((sx, sobj)) = validate_seed_incumbent(
            seed,
            ns,
            &heur_is_int,
            &csc_w,
            &b_w,
            &c_w,
            &l_w,
            &u_w,
            m_w,
            n_w,
        ) {
            // A seed is an integer-feasible point like any other, so it goes to
            // the separator first: seeding an incumbent the caller's lazy
            // constraints exclude would prune the tree against a point that is
            // not actually feasible. A vetoed seed is simply not seeded (seeding
            // is an optimization), but its cuts are kept — they are globally
            // valid and the first batch boundary folds them in.
            let accept = match lazy {
                None => true,
                Some(h) => {
                    lazy_calls += 1;
                    match h.separate(&sx) {
                        MilpLazyVerdict::Accept => true,
                        MilpLazyVerdict::Reject(cuts) => {
                            let _ = stage_lazy_cuts!(cuts);
                            offer_lazy_candidate!(h);
                            false
                        }
                        MilpLazyVerdict::Failed => {
                            lazy_failed = true;
                            false
                        }
                    }
                }
            };
            if accept {
                if seed_file.is_some() {
                    eprintln!(
                        "DISCOPT_MILP_SEED_POINT accepted, objective {:e}",
                        sobj + obj_const
                    );
                }
                tm.inject_incumbent(sx, sobj + obj_const);
            }
        }
    }

    let mut lp_iters = 0usize;
    // Root LP solves behind `lp_iters` at the search's start (`avgrootlpiters`).
    let mut root_solves = 0usize;
    // Pivots spent by improving dives (`DISCOPT_MILP_IMPROVE_DIVE`), budgeted against
    // `lp_iters` by `improve_dive_batch_eligible`.
    let mut improve_dive_iters = 0usize;
    let mut unbounded = false;
    // False once the SEARCH was truncated (deadline deferral, node/time limit,
    // debugger stop): the driver then reports a limit/feasible status, never
    // `Optimal`. A node LP *failure* does NOT clear this (#598): the tree keeps
    // failed nodes soundly accounted (parent-bound floor + branch, or the
    // permanent `unresolved_floor`), so a closed gap stays a rigorous
    // certificate — see the IterLimit/Numerical arm of `solve_node`.
    let mut gap_certified = true;
    // C-2: set whenever a node is dropped un-solved (deadline deferral). A
    // deferred node was already popped off the heap and left `Evaluated`, so it
    // is invisible to `open_count()` — `is_finished()` can then read `true` even
    // though that node's subtree was never searched. Without this flag, an empty
    // tree with no incumbent is mislabeled `Infeasible` (a false certificate)
    // when the real terminus is a time-limit cut-off. The no-incumbent status
    // branch gates on this so a deadline yields a limit status, not `Infeasible`.
    let mut search_incomplete = false;

    // Original constraint rows (before any cuts) are the knapsack candidates for
    // cover separation; later rows are themselves cuts.
    let n_orig_rows = m_w;
    let n_orig_cols = n_w;

    // --- D2: sub-MIP heuristic (`DISCOPT_MILP_SUBMIP`): snapshot the base problem ---
    // Before the root cut loop, so every sub-solve and re-validation runs against the
    // original rows. Not under a lazy separator (a point must be screened there first)
    // and not inside a sub-solve (no recursion).
    let mut sub_mip_spent: usize = 0;
    let mut sub_mip_fail_streak: u32 = 0;
    // Gap plan P1: the stall-point root re-solve runs at most once per solve.
    let mut stall_redive_done = false;
    let mut sub_mip_since: usize = SUB_MIP_BATCH_STRIDE;
    let sub_mip_base: Option<SubMipBase> = (sub_mip_enabled()
        && opts.heuristics
        && (milp_depth == 0 || (milp_depth == 1 && crate::lp::cmir::root_cmir_mode().on()))
        && lazy.is_none()
        && !opts.integer_cols.is_empty())
    .then(|| SubMipBase {
        csc: csc_w.clone(),
        m: m_w,
        n: n_w,
        c: c_w.clone(),
        l: l_w.clone(),
        u: u_w.clone(),
        b: b_w.clone(),
        is_int_full: is_int_full.clone(),
    });
    // D2 W2 (`DISCOPT_MILP_RAND_ROUND`): rounding locks over the base problem.
    let rr_locks: Option<(Vec<u32>, Vec<u32>)> = sub_mip_base
        .as_ref()
        .filter(|_| rand_round_enabled())
        .map(|b| rounding_locks(b, ns));
    // Global cut pool signatures — globally-valid cover cuts found anywhere in
    // the tree are added once and shared by all nodes.
    let mut pool_sigs: HashSet<Vec<(u32, i64)>> = HashSet::new();
    // highs-parity P4.5 entry: the first node imported is the root; its fixings are counted.
    let mut root_fix_counted = false;

    // Node-cut policy (issue #331 node-count sweep). Separating cover cuts at
    // fractional nodes closes the integrality gap deep in the tree and cuts the
    // node count hard (−70–80% on sparse knapsacks, toward SCIP). Two grounded
    // guardrails make it a *wall* win rather than a 2× regression:
    //   * Density gate. A cover cut spans the support of its source row, so on
    //     dense-row models it is itself dense and bloats every node's LP for no
    //     node benefit (measured: dense knapsacks +2× wall, ~0 node change). Only
    //     separate when the structural rows are sparse, where cover cuts are
    //     row-local and cheap. (Set-covering ≥-rows yield no knapsack covers, so
    //     this is a no-op there regardless.)
    //   * Tight pool cap ≈ 2× the original row count. The win is at a small active
    //     set; loose caps (≈8×) drive the per-node LP cost up and erase it. Cuts
    //     are kept globally valid and never removed, so a tight cap is the cheap
    //     stand-in for SCIP-style aging.
    // Nonzeros in the structural columns [0, ns): the CSC's column pointer at `ns`
    // (columns are stored contiguously) — identical to the dense per-row count.
    let struct_nnz: usize = csc_w.raw().0[ns];
    let row_density = struct_nnz as f64 / (m_w.max(1) * ns.max(1)) as f64;
    const NODE_CUT_MAX_DENSITY: f64 = 0.5;
    let node_cuts_on = opts.node_cuts && row_density < NODE_CUT_MAX_DENSITY;
    let node_cut_cap = (2 * n_orig_rows).min(opts.max_pool_cuts);
    // D2 B1': node GMI with the global pool. Under a lazy separator (the OA / LP-NLP-BB
    // master, D3) only with `DISCOPT_MILP_NODE_GMI_LAZY`: the pool rows only lift node
    // BOUNDS (incumbents still come from the shared LP and are screened by the lazy
    // callback), and a Gomory cut valid for the current master's integer hull stays
    // valid as lazy cuts tighten the master (the true feasible set is always inside it).
    let node_gmi_on = node_gmi_enabled() && (lazy.is_none() || node_gmi_lazy_enabled());
    // Global GMI pool (`DISCOPT_MILP_NODE_GMI`): globally valid cuts separated at nodes,
    // with the batches since each was last used. Not folded into the shared matrix; each
    // node appends the ones its point violates to a node-local copy.
    let mut gmi_pool: Vec<GomoryCut> = Vec::new();
    let mut gmi_pool_age: Vec<u32> = Vec::new();
    let mut gmi_pool_sigs: HashSet<Vec<(u32, i64)>> = HashSet::new();
    // D2 W1 (`DISCOPT_MILP_CUT_LP`): pool cuts folded into the shared LP, their aging
    // state, and HiGHS's adaptive selection state.
    let cut_lp_on = node_gmi_on && cut_lp_enabled() && lazy.is_none();
    let cut_lp_readmit_on = cut_lp_on && cut_lp_readmit_enabled();
    let mut cut_lp_rows: Vec<CutLpRow> = Vec::new();
    let mut cut_lp_fold: Vec<GomoryCut> = Vec::new();
    let mut cut_lp_best_score: f64 = 0.0;
    let mut cut_lp_min_factor: f64 = CUT_LP_MIN_SCORE_FACTOR0;
    let mut cut_lp_epoch: usize = 0;
    let cut_lp_max_len = 100 + (0.15 * ns as f64) as usize;

    // Absolute wall-clock deadline for the whole solve (root cuts + B&B),
    // computed up front so even the root-cut LP solves below honour it. The
    // simplex options carry it into every primal/dual loop, so a single
    // pathological dense LP cannot run past the budget; `node_simplex` is the
    // deadline-aware variant used for all LP solves here. See
    // `SimplexOptions::deadline`.
    let t_start = std::time::Instant::now();
    let mut deadline = opts
        .time_limit_s
        .map(|tl| t_start + std::time::Duration::from_secs_f64(tl));
    let mut node_simplex = {
        let mut sx = opts.simplex.clone();
        sx.deadline = deadline;
        // Gap plan P3 (under `DISCOPT_MILP_ROOT_CMIR`): full bases from cold solves, so warm starts engage.
        if crate::lp::cmir::root_cmir_mode().on() {
            sx.expel_zero_artificials = true;
        }
        sx
    };
    // `extend_no_incumbent_s`: the effective time limit, and whether it already moved.
    let mut eff_time_limit = opts.time_limit_s;
    let mut extended = false;
    // D2: the root cut loop's LP options (`DISCOPT_MILP_ROOT_FULL_BASIS`).
    let root_simplex = {
        let mut sx = node_simplex.clone();
        if root_full_basis_enabled() {
            sx.expel_zero_artificials = true;
        }
        if crate::lp::cmir::root_cmir_mode().on() {
            sx.subtol_repair = false;
        }
        sx
    };

    // --- P5/P8: multi-round root GMI cuts from the native simplex basis ---
    // Each round re-solves the (growing) root LP and separates GMI cuts off its
    // native basis, adding them as `coeffs·x − s = rhs` surplus rows. Iterating
    // rounds (Gomory's classic approach) tightens the relaxation far more than a
    // single pass; we stop on the cut cap, when no violated cut is found, or when
    // the bound stops improving (tailing off).
    // Optimal basis from the last successful root-cut solve, with the matrix size
    // (`n_w`) it was computed at. Reused to warm-start the root B&B node so it does
    // not re-derive the augmented LP from a cold slack basis. See `root_warm_basis`.
    let mut root_basis: Option<(Basis, usize)> = None;
    // Snapshot of the matrix as it stood before any root cut, kept so the cut
    // cleanup after the loop can rebuild from it with a subset of the cuts. Only
    // taken when more than one round can run: with `cut_rounds == 1` every cut is
    // separated off the single root solve and is violated there by construction,
    // so the cleanup below provably keeps all of them and the clone would be pure
    // cost. (`cut_rounds == 1` is the shipped default.)
    let prune_base: Option<(SparseCols, usize, usize)> =
        if opts.root_cut_prune && opts.root_cuts > 0 && opts.cut_rounds > 1 {
            Some((csc_w.clone(), m_w, n_w))
        } else {
            None
        };
    let mut all_root_cuts: Vec<GomoryCut> = Vec::new();
    let mut cut_ages: Vec<u32> = Vec::new();
    // P3: cuts aged out of the root LP stay available (HiGHS keeps them in its cut pool
    // and re-adds them when violated again, `HighsCutPool::separate`).
    let mut aged_pool: Vec<GomoryCut> = Vec::new();
    let (mut root_sel_best, mut root_sel_factor) = (0.0f64, 0.9f64);
    let hs_stall_on = crate::lp::cmir::root_cmir_mode().on();
    let mut hs_first: Option<(Vec<f64>, f64)> = None;
    let mut hs_avg: Vec<f64> = vec![0.0; ns];
    let (mut hs_smooth, mut hs_prev_obj, mut hs_rounds, mut hs_stall) =
        (0.0f64, 0.0f64, 0usize, 0usize);
    let mut cut_epochs: u32 = 0;
    let mut root_duals: Vec<f64>;
    let mut last_root_x: Option<Vec<f64>> = None;
    // Row-major view of the pre-cut matrix, and the running list of cuts already
    // appended (each already rewritten into structural space). Together these let
    // every newly separated cut be expressed over structural columns only, which
    // is what keeps each slack column a singleton and so keeps node warm starts
    // usable. See `substitute_slacks_to_structural`.
    let (m_base0, n_base0) = (m_w, n_w);
    let base_rows = BaseRows::build(&csc_w, m_base0, n_base0, ns, &b_w);
    let cut_max_len = CUT_LEN_BASE + (CUT_LEN_FRAC * ns as f64) as usize;
    let mut structural_cuts: Vec<GomoryCut> = Vec::new();
    // Gap plan P3 option A (`DISCOPT_MILP_ROOT_CMIR=highs`): the ported HiGHS
    // separation subsystem (separators + cut pool) runs the root rounds. `pool_ids`
    // tracks, per `all_root_cuts` entry, the cut's index in that pool.
    let mut highs_sep: Option<crate::lp::highs_cutgen::bridge::RootSeparation> =
        if crate::lp::cmir::root_cmir_mode().highs_sepa() {
            let nnz: usize = (0..ns)
                .map(|j| csc_w.col(j).0.iter().filter(|&&r| r < n_orig_rows).count())
                .sum();
            Some(crate::lp::highs_cutgen::bridge::RootSeparation::new(
                ns,
                n_orig_rows,
                nnz,
                milp_depth == 0,
            ))
        } else {
            None
        };
    // Bumped whenever the working matrix changes (fold, cut-row deletion): part of the
    // sequential search domain's rebuild key with the size and every bound (§12.31).
    let mut lp_version: u64 = 0;
    let mut pool_ids: Vec<i32> = Vec::new();
    let mut round_pool_ids: Vec<i32> = Vec::new();
    // Gap plan §12.27: root RENS between root passes (`highs_root_rens`).
    let root_rens_on = highs_sep.is_some() && sub_mip_base.is_some() && highs_root_rens();
    // Central rounding's inputs: the first root LP point, and whether it is still owed.
    let mut first_root_x: Option<Vec<f64>> = None;
    let mut central_pending = central_rounding_enabled() && milp_depth == 0 && opts.heuristics;
    let mut root_rens_ran = false;
    if opts.root_cuts > 0 {
        let _t = crate::profile::Timer::new(crate::profile::Phase::RootCutLoop);
        let mut total_cuts = 0usize;
        let mut prev_obj = f64::NEG_INFINITY;
        let mut root_stalled = 0usize;
        // Gap plan P3 (`DISCOPT_MILP_ROOT_CMIR=1`): rounds separate c-MIR alone until
        // the bound stalls or c-MIR finds nothing, then GMI joins. Off that arm GMI
        // runs from the first round, as before (`gmi_phase` starts true).
        let cmir_first = opts.cmir_cuts && opts.gmi_cuts && crate::lp::cmir::root_cmir_mode().on();
        let mut gmi_phase = !cmir_first;
        // Wall bound for the separation phase: the earlier of the caller's own
        // deadline and the (optional) root-cut sub-budget. Checked at the top of
        // each round -- a round in flight always finishes, so the loop never
        // leaves a half-augmented matrix behind.
        //
        // `root_cut_time_s` is the substantive half: it is the only thing that
        // stops a high `cut_rounds` from spending the whole budget separating.
        //
        // The `deadline` half is a cheap early exit, NOT a fix for an overrun.
        // The loop already stopped at the caller's deadline indirectly: each
        // round's root LP carries `node_simplex.deadline`, and a deadline-aborted
        // LP comes back non-`Optimal`, which breaks the loop below. Testing the
        // clock here just skips mounting a round whose LP would abort anyway,
        // along with the separation work that would follow it.
        let root_cut_deadline: Option<std::time::Instant> = match (deadline, opts.root_cut_time_s) {
            (Some(dl), Some(rc)) => {
                Some(dl.min(t_start + std::time::Duration::from_secs_f64(rc.max(0.0))))
            }
            (Some(dl), None) => Some(dl),
            (None, Some(rc)) => Some(t_start + std::time::Duration::from_secs_f64(rc.max(0.0))),
            (None, None) => None,
        };
        // HiGHS's root round cap (`HighsMipSolverData.cpp:1990-1993, 1044-1046`):
        // 2 sqrt(maxTreeSizeLog2), each unfixed integer adding ceil(log2(min(1024,
        // 1 + u - l))) (under `DISCOPT_MILP_ROOT_CMIR`).
        for root_pass in 0..if root_rens_on { 2 } else { 1 } {
            if root_pass > 0 {
                // Root RENS (HiGHS `evaluateRootNode`): on the root LP point, after the
                // first pass of rounds. Only an improved incumbent earns a second pass.
                if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    break;
                }
                let (Some(base), Some(rx)) = (sub_mip_base.as_ref(), last_root_x.as_ref()) else {
                    break;
                };
                if rx.len() < ns {
                    break;
                }
                let cut = SubMipBase {
                    csc: csc_w.clone(),
                    m: m_w,
                    n: n_w,
                    c: c_w.clone(),
                    l: l_w.clone(),
                    u: u_w.clone(),
                    b: b_w.clone(),
                    is_int_full: is_int_full.clone(),
                };
                let (up, dn) = rounding_locks(base, ns);
                let mut order: Vec<usize> = (0..ns).filter(|&j| heur_is_int[j]).collect();
                let score = |j: usize| (1e-6 + up[j] as f64) * (1e-6 + dn[j] as f64);
                order.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
                let start: Option<Basis> = root_basis.as_ref().map(|(b, bn)| {
                    if *bn < n_w {
                        extend_basis(b.clone(), n_w)
                    } else {
                        b.clone()
                    }
                });
                let live = |v: f64| v.is_finite() && v < INFEAS_SENTINEL - 1.0;
                let before = tm.incumbent().map(|(_, v)| v).filter(|&v| live(v));
                root_rens_ran = true;
                crate::profile::incr(crate::profile::Ctr::RootRensRuns);
                if let Some((sx, sobj)) = try_rens_highs(
                    &cut,
                    base,
                    &order,
                    obj_const,
                    ns,
                    &heur_is_int,
                    &rx[..ns],
                    Some(&rx[..ns]),
                    None,
                    start.as_ref(),
                    opts,
                    deadline,
                    0,
                ) {
                    tm.inject_incumbent(sx, sobj);
                }
                let after = tm.incumbent().map(|(_, v)| v).filter(|&v| live(v));
                let improved = match (before, after) {
                    (_, None) => false,
                    (None, Some(_)) => true,
                    (Some(b), Some(a)) => a < b - 1e-9 * (1.0 + b.abs()),
                };
                if !improved {
                    break;
                }
                crate::profile::incr(crate::profile::Ctr::RootRensImproved);
                root_stalled = 0;
                hs_stall = 0;
            }
            for round in 0..opts.cut_rounds {
                if total_cuts >= opts.root_cuts {
                    break;
                }
                if opts
                    .max_work
                    .is_some_and(|k| sub_mip_work(lp_iters, 0, m + n) >= k)
                {
                    break;
                }
                if let Some(dl) = root_cut_deadline {
                    if std::time::Instant::now() >= dl {
                        break;
                    }
                }
                // `root_cut_noinc_time_s`: with no incumbent yet, the root stops at its
                // shorter budget and leaves the rest to the primal search (8.36).
                if let Some(rc) = opts.root_cut_noinc_time_s {
                    if !in_sub_mip()
                        && tm.incumbent().is_none()
                        && t_start.elapsed().as_secs_f64() >= rc.max(0.0)
                    {
                        crate::profile::incr(crate::profile::Ctr::RootNoIncumbentStop);
                        break;
                    }
                }
                crate::profile::incr(crate::profile::Ctr::RootCutRounds);
                let root = {
                    let _t = crate::profile::Timer::new(crate::profile::Phase::RootSolve);
                    // Re-optimize from the PREVIOUS round's optimal basis instead of
                    // re-deriving the augmented LP from scratch. Appending a cut adds a
                    // row and its surplus slack; `extend_basis` makes that slack basic,
                    // which leaves the basis nonsingular and still dual-feasible (the
                    // slack's cost is 0), so a warm DUAL re-solve is the textbook
                    // re-optimizer — it pivots in the few violated cut rows rather than
                    // running a fresh primal phase-1 over the whole matrix.
                    //
                    // The loop already kept `root_basis` for the post-loop root node; it
                    // simply never fed it back in, so every round paid a cold solve.
                    // Measured on the rsyn0840m OA master at `root_cuts=500,
                    // cut_rounds=15`: 14 cold root solves = 23.1 s of the 24.2 s cut
                    // loop, 16127 phase-1 pivots, `EntryColsWarm = 0`.
                    //
                    // Bound-safe: the LP optimum does not depend on the starting basis,
                    // and the warm solve falls back to the cold `solve_lp_root_csc` on
                    // IterLimit/Numerical exactly as the node path does. Only which
                    // optimal vertex is reached — hence which Gomory cuts are read off
                    // the basis — can differ, the same latitude the post-loop
                    // `root_warm_basis` path already has.
                    // Borrowed, not taken: a round whose LP comes back non-Optimal
                    // breaks out of the loop *without* refreshing `root_basis`, and the
                    // post-loop root node still wants the last good basis to warm-start
                    // from. Taking it here would silently cold-solve that root.
                    match root_basis.as_ref() {
                        Some(&(ref b, basis_n)) => {
                            crate::profile::incr(crate::profile::Ctr::RootCutWarmReopt);
                            let b = if basis_n < n_w {
                                extend_basis(b.clone(), n_w)
                            } else {
                                b.clone()
                            };
                            let lp = LpView {
                                a: &[],
                                m: m_w,
                                n: n_w,
                                c: &c_w,
                                l: &l_w,
                                u: &u_w,
                            };
                            let warm = solve_lp_warm_scaled_csc(
                                &lp,
                                &b_w,
                                &b,
                                &warm_root_opts(&root_simplex, m_w, n_w),
                                &csc_w,
                            );
                            // Gap plan P3 (under `DISCOPT_MILP_ROOT_CMIR`): a failed warm re-solve ends the
                            // round loop (HiGHS stops separating on an LP failure) instead of a
                            // cold solve, which cost ~3 s each on the nexp neighbourhood.
                            let nocold = crate::lp::cmir::root_cmir_mode().on();
                            if warm.status == LpStatus::Numerical
                                && nocold
                                && warm.basis.basic_vars.len() == m_w
                                && warm.basis.col_status.len() == n_w
                                && warm.x.len() == n_w
                                && warm.obj.is_finite()
                                && {
                                    // Only a vertex that satisfies `A x = b` and the box.
                                    let x = &warm.x;
                                    let mut r = b_w.clone();
                                    let (cp, ri, va) = csc_w.raw();
                                    for j in 0..n_w {
                                        for k in cp[j]..cp[j + 1] {
                                            r[ri[k]] -= va[k] * x[j];
                                        }
                                    }
                                    r.iter()
                                        .zip(&b_w)
                                        .all(|(ri, bi)| ri.abs() <= 1e-6 * (1.0 + bi.abs()))
                                        && (0..n_w).all(|j| {
                                            x[j] >= l_w[j] - 1e-6 * (1.0 + l_w[j].abs().min(1e6))
                                                && x[j]
                                                    <= u_w[j] + 1e-6 * (1.0 + u_w[j].abs().min(1e6))
                                        })
                                }
                            {
                                // `=2`: the dual reached its vertex and only the sub-tolerance
                                // repair failed; separate from that vertex. A cut is valid
                                // whatever point it separates, and this loop's LP value is
                                // never a bound (the root node is re-solved in the tree).
                                let mut w = warm;
                                w.status = LpStatus::Optimal;
                                w
                            } else if matches!(
                                warm.status,
                                LpStatus::IterLimit | LpStatus::Numerical
                            ) && nocold
                            {
                                warm
                            } else {
                                match warm.status {
                                    LpStatus::IterLimit | LpStatus::Numerical => solve_lp_root_csc(
                                        &csc_w,
                                        m_w,
                                        n_w,
                                        &c_w,
                                        &l_w,
                                        &u_w,
                                        &b_w,
                                        &root_simplex,
                                    ),
                                    _ => warm,
                                }
                            }
                        }
                        None => solve_lp_root_csc(
                            &csc_w,
                            m_w,
                            n_w,
                            &c_w,
                            &l_w,
                            &u_w,
                            &b_w,
                            &root_simplex,
                        ),
                    }
                };
                lp_iters += root.iters;
                root_solves += 1;
                if root.status != LpStatus::Optimal {
                    break;
                }
                // `DISCOPT_MILP_ROOT_ROUND_BOUND`: a finished round's LP (original rows
                // plus valid cuts, over the root box) is a relaxation of the MILP, so the
                // NS bound of its duals floors the root node. HiGHS raises its lower
                // bound from every separation round's LP the same way. Without it a
                // deadline that stops the post-loop root re-solve leaves no bound at
                // all: drayage-25-27 solved its first root LP in 2.3 s and still
                // reported none at 20 s, its cut rounds having spent the rest.
                if root_round_bound_enabled() {
                    let (cp, ri, va) = csc_w.raw();
                    // `DISCOPT_MILP_ROOT_ROUND_LADDER`: where the bare bound abstains (an
                    // open cut slack or surplus whose reduced cost is zero only up to
                    // rounding), the node ladder: open-column repair, exact projection,
                    // the FBBT box, the incumbent cutoff (8.28, 8.33).
                    let g =
                        ns_safe_bound_csc(&root.dual, &c_w, cp, ri, va, m_w, n_w, &b_w, &l_w, &u_w)
                            .or_else(|| {
                                if !root_round_ladder_enabled() {
                                    return None;
                                }
                                let mut iff = is_int_full.clone();
                                iff.resize(n_w, false);
                                let d = NsData {
                                    csc: &csc_w,
                                    c: &c_w,
                                    b: &b_w,
                                    m: m_w,
                                    n: n_w,
                                    is_int_full: &iff,
                                    tol: opts.simplex.tol,
                                    inc: tm.incumbent().map(|(_, v)| v),
                                    obj_const,
                                };
                                let g = ns_ladder(&d, &root.dual, &l_w, &u_w);
                                if g.is_some() {
                                    crate::profile::incr(crate::profile::Ctr::RootRoundBoundLadder);
                                }
                                g
                            });
                    if let Some(g) = g {
                        tm.seed_root_bound(g.min(root.obj) + obj_const);
                        crate::profile::incr(crate::profile::Ctr::RootRoundBoundSeeded);
                    } else {
                        crate::profile::incr(crate::profile::Ctr::RootRoundBoundAbstain);
                    }
                }
                // `DISCOPT_MILP_ROOT_GAP_EXIT`: HiGHS ends root separation once the gap is
                // within tolerance (`checkLimits()` at the head of every round,
                // `HighsMipSolverData.cpp:2172`; `evaluateRootLp` prunes past
                // `optimality_limit`). The test is the tree's own (`gap_closed`, on the
                // certified global bound the round bound just seeded), so the loop stops
                // exactly when the tree would certify; further cuts cannot help (8.35).
                if root_gap_exit_enabled() && gap_closed(&tm, opts) {
                    crate::profile::incr(crate::profile::Ctr::RootGapExit);
                    break;
                }
                // Keep this round's optimal basis for the root B&B node. If the loop
                // exits now (tailing off / no cuts) it already spans the final matrix;
                // if more cuts are appended below it is extended to the new size after
                // the loop. The clone is cheap next to the solve it came from.
                root_basis = Some((root.basis.clone(), n_w));
                root_duals = root.dual.clone();
                if prune_base.is_some() {
                    last_root_x = Some(root.x.clone());
                }
                if hs_stall_on {
                    // HiGHS's root stall rule (`HighsMipSolverData.cpp:2215-2245`), ported
                    // literally: the LP point's movement from the first root LP point,
                    // smoothed; a round stalls when that progress grows < 1 % and the bound
                    // gain is <= 1.001 x the previous gain; 3 stalled rounds end the loop.
                    gmi_phase = true;
                    if hs_first.is_none() {
                        hs_first = Some((root.x[..ns].to_vec(), root.obj));
                        hs_prev_obj = root.obj;
                    } else if let Some((fx, fobj)) = hs_first.as_ref() {
                        hs_rounds += 1;
                        let cur: Vec<f64> = (0..ns).map(|j| fx[j] - root.x[j]).collect();
                        let sq: f64 = cur.iter().map(|v| v * v).sum();
                        let progress = if sq > 0.0 {
                            let scale = 1.0 / sq.sqrt();
                            let mut an = 0.0;
                            let mut dot = 0.0;
                            for j in 0..ns {
                                hs_avg[j] = (scale * cur[j] - hs_avg[j]) / hs_rounds as f64;
                                an += hs_avg[j] * hs_avg[j];
                                dot += hs_avg[j] * cur[j];
                            }
                            if an > 0.0 {
                                dot / an.sqrt()
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };
                        if hs_rounds == 1 {
                            hs_smooth = progress;
                        } else {
                            let next = (2.0 / 3.0) * hs_smooth + progress / 3.0;
                            if next < hs_smooth * 1.01
                                && (root.obj - fobj) <= (hs_prev_obj - fobj) * 1.001
                            {
                                hs_stall += 1;
                            } else {
                                hs_stall = 0;
                            }
                            hs_smooth = next;
                        }
                        hs_prev_obj = root.obj;
                        if hs_stall >= 3 {
                            break;
                        }
                    }
                    prev_obj = prev_obj.max(root.obj);
                } else
                // Tailing off: stop once added cuts barely move the bound.
                if root.obj <= prev_obj + 1e-7 * (1.0 + prev_obj.abs())
                    && prev_obj > f64::NEG_INFINITY
                {
                    // Gap plan P3 (`DISCOPT_MILP_ROOT_CMIR`): with c-MIR on, allow a few
                    // consecutive stalled rounds. A dual-degenerate root (assignment rows)
                    // moves to an equal-objective vertex for several rounds before the
                    // bound rises (`neos-911970`, gap plan §12.2 item 1); SCIP allows
                    // stalled root rounds too. Off the flag the loop stops at the first
                    // stalled round, as before.
                    root_stalled += 1;
                    // Gap plan P3: c-MIR first, GMI once it stalls. The first stalled
                    // round of the c-MIR phase hands over to GMI (with a fresh stall
                    // allowance) instead of counting toward the stop.
                    if !gmi_phase {
                        gmi_phase = true;
                        root_stalled = 0;
                        crate::profile::incr(crate::profile::Ctr::RootCmirGmiHandover);
                    }
                    let allow = if opts.cmir_cuts && crate::lp::cmir::root_cmir_mode().on() {
                        ROOT_CMIR_STALL_ROUNDS
                    } else {
                        0
                    };
                    if root_stalled > allow {
                        break;
                    }
                } else {
                    root_stalled = 0;
                }
                prev_obj = prev_obj.max(root.obj);
                // HiGHS runs randomized rounding on the FIRST root LP point whatever
                // the incumbent (`HighsMipSolverData.cpp:2112`, after the pre-root
                // trivial / feasibility-jump heuristics may already have found one),
                // and on every later root round's point while there is no incumbent
                // (`:1858-1865`). The first-point call is what keeps a weak pre-root
                // incumbent from switching rounding off (measured: pg5_34's primal gap
                // 5.1e-2 -> 1.0 with feasibility jump on and only the second rule).
                // The completion LP is over the uncut base rows, as in HiGHS.
                if let (Some(base), Some(locks)) = (sub_mip_base.as_ref(), rr_locks.as_ref()) {
                    if (root_pass == 0 && round == 0)
                        || tm
                            .incumbent()
                            .is_none_or(|(_, v)| v >= INFEAS_SENTINEL - 1.0)
                    {
                        if let Some((x, v)) = try_randomized_rounding(
                            base,
                            locks,
                            obj_const,
                            ns,
                            &heur_is_int,
                            &root.x,
                            0x5EED_0000 + round as u64,
                            opts,
                            deadline,
                        ) {
                            tm.inject_incumbent(x, v);
                        }
                    }
                }
                // HiGHS's central rounding (`DISCOPT_MILP_CENTRAL_ROUNDING`): from the
                // first root LP point towards the analytic centre, once, after
                // `CENTRAL_ROUNDING_AFTER_ROUNDS` rounds (or at the end of the root).
                if root_pass == 0 && round == 0 {
                    first_root_x = Some(root.x.clone());
                }
                if central_pending && round + 1 >= CENTRAL_ROUNDING_AFTER_ROUNDS {
                    central_pending = false;
                    if let (Some(base), Some(locks), Some(x0)) = (
                        sub_mip_base.as_ref(),
                        rr_locks.as_ref(),
                        first_root_x.as_ref(),
                    ) {
                        if let Some((x, v)) = try_central_rounding(
                            base,
                            locks,
                            obj_const,
                            ns,
                            &heur_is_int,
                            x0,
                            opts,
                            deadline,
                        ) {
                            tm.inject_incumbent(x, v);
                        }
                    }
                }

                if highs_sep.is_some() && (highs_sepa_propagate() || root_rens_on) {
                    // HiGHS's root rounds propagate the global domain after every LP
                    // (`HighsSeparation::separationRound` -> `propagateAndResolve`, and
                    // `evaluateRootLp`), over the model rows AND the cut pool's rows, and
                    // fix by reduced cost against the incumbent
                    // (`redcostfixing.addRootRedcost/propagateRootRedcost`). Here: reduced-
                    // cost fixing at this round's LP, then FBBT over every LP row (cuts
                    // included), into the root box the next round and the tree start from.
                    // Both are sound contractions: RC fixing keeps every point at least as
                    // good as the incumbent (with a margin on the LP value), FBBT keeps
                    // every point satisfying globally valid rows.
                    let _t = crate::profile::Timer::new(crate::profile::Phase::RedCostFix);
                    let mut changed = false;
                    if let Some((_, inc)) = tm
                        .incumbent()
                        .filter(|(_, v)| v.is_finite() && *v < INFEAS_SENTINEL - 1.0)
                    {
                        let margin = 1e-6 * (1.0 + root.obj.abs());
                        if let Some((rl, ru)) = reduced_cost_fix(
                            &csc_w,
                            m_w,
                            &c_w,
                            &root.basis,
                            &root.dual,
                            root.obj + obj_const - margin,
                            inc,
                            &l_w,
                            &u_w,
                            ns,
                            &is_int_full,
                            opts.simplex.tol,
                        ) {
                            for j in 0..ns {
                                if rl[j] > l_w[j] && rl[j] <= u_w[j] {
                                    l_w[j] = rl[j];
                                    changed = true;
                                }
                                if ru[j] < u_w[j] && ru[j] >= l_w[j] {
                                    u_w[j] = ru[j];
                                    changed = true;
                                }
                            }
                        }
                    }
                    let pr = fbbt_rows(
                        &csc_w,
                        m_w,
                        n_w,
                        &l_w,
                        &u_w,
                        &b_w,
                        &is_int_full,
                        opts.simplex.tol,
                    );
                    if !pr.infeasible {
                        for j in 0..n_w {
                            if pr.l[j] > l_w[j] {
                                l_w[j] = pr.l[j];
                                changed = true;
                            }
                            if pr.u[j] < u_w[j] {
                                u_w[j] = pr.u[j];
                                changed = true;
                            }
                        }
                    }
                    if changed {
                        crate::profile::incr(crate::profile::Ctr::RootHighsPropagated);
                        tm.tighten_root_box(&l_w[..ns], &u_w[..ns]);
                    }
                }
                let new_cuts = if let Some(hs) = highs_sep.as_mut() {
                    let _t = crate::profile::Timer::new(crate::profile::Phase::SepCmir);
                    hs.add_lp_iterations(root.iters as i64);
                    // HiGHS separates over its global domain, which propagates the
                    // objective cutoff (`highs_sepa_cutoff_box`).
                    let sep_box = if highs_sepa_cutoff_box() {
                        sepa_cutoff_box(
                            &csc_w,
                            m_w,
                            n_w,
                            &l_w,
                            &u_w,
                            &b_w,
                            &is_int_full,
                            &c_w,
                            tm.incumbent().map(|(_, v)| v),
                            obj_const,
                            opts.simplex.tol,
                        )
                    } else {
                        None
                    };
                    let (sep_l, sep_u) = match sep_box.as_ref() {
                        Some((gl, gu)) => (&gl[..], &gu[..]),
                        None => (&l_w[..], &u_w[..]),
                    };
                    let rc = hs.round(&crate::lp::highs_cutgen::bridge::StdFormRound {
                        csc: &csc_w,
                        m: m_w,
                        n: n_w,
                        ns,
                        b: &b_w,
                        l: sep_l,
                        u: sep_u,
                        is_int: &is_int_full,
                        x: &root.x,
                        y: &root.dual,
                        basic_vars: &root.basis.basic_vars,
                        deadline,
                        open_nodes: None,
                        col_dual: None,
                    });
                    crate::profile::incr_by(crate::profile::Ctr::SepCmirCuts, rc.generated as u64);
                    let remaining = opts.root_cuts - total_cuts;
                    round_pool_ids.clear();
                    let mut out = Vec::new();
                    for (k, (id, cut)) in rc.cuts.into_iter().enumerate() {
                        if k < remaining {
                            round_pool_ids.push(id);
                            out.push(cut);
                        } else {
                            // Over the root-cut budget: not in the LP after all.
                            hs.lp_cut_removed(id);
                        }
                    }
                    out
                } else {
                    // Knapsack cover cuts (sparse, strong on knapsack structure) plus
                    // Gomory mixed-integer cuts off the native basis.
                    let mut cuts = {
                        let _t = crate::profile::Timer::new(crate::profile::Phase::SepCover);
                        separate_cover_csc(
                            &csc_w,
                            n_w,
                            m_w,
                            &l_w,
                            &u_w,
                            &b_w,
                            &root.x,
                            ns,
                            &is_int_full,
                            n_orig_rows,
                            opts.simplex.tol,
                        )
                    };
                    if opts.cmir_cuts {
                        // #2107: aggregated c-MIR with variable-bound substitution, from the
                        // original rows only (`n_orig_rows`). Its cuts are over the original
                        // structural and slack columns, rewritten below like every other cut.
                        let _t = crate::profile::Timer::new(crate::profile::Phase::SepCmir);
                        let found = separate_cmir_csc(
                            &csc_w,
                            n_w,
                            m_w,
                            &l_w,
                            &u_w,
                            &b_w,
                            &root.x,
                            &is_int_full,
                            // P3 (under `DISCOPT_MILP_ROOT_CMIR`): HiGHS's path separator walks every LP
                            // row, the current cuts included (`HighsPathSeparator.cpp:30-50`).
                            if crate::lp::cmir::root_cmir_mode().on() {
                                m_w
                            } else {
                                n_orig_rows
                            },
                            if crate::lp::cmir::root_cmir_mode().on() {
                                CMIR_MAX_AGGR_DESIGN
                            } else {
                                CMIR_MAX_AGGR
                            },
                            CMIR_MAX_CUTS,
                            opts.simplex.tol,
                        );
                        crate::profile::incr_by(
                            crate::profile::Ctr::SepCmirCuts,
                            found.len() as u64,
                        );
                        if found.is_empty() && !gmi_phase {
                            // c-MIR has nothing left at this point: GMI joins this round.
                            gmi_phase = true;
                            crate::profile::incr(crate::profile::Ctr::RootCmirGmiHandover);
                        }
                        cuts.extend(found);
                    }
                    // Gap plan P3 (under `DISCOPT_MILP_ROOT_CMIR`): HiGHS's tableau separator (c-MIR on tableau-row
                    // aggregations) every round; `1` replaces GMI with it, `2` runs both.
                    let tableau_on = opts.cmir_cuts && crate::lp::cmir::root_cmir_mode().on();
                    if opts.gmi_cuts && tableau_on {
                        let _t = crate::profile::Timer::new(crate::profile::Phase::SepCmir);
                        cuts.extend(crate::lp::cmir::separate_tableau_cmir_csc(
                            &csc_w,
                            n_w,
                            m_w,
                            &l_w,
                            &u_w,
                            &b_w,
                            &root.x,
                            &root.basis,
                            &is_int_full,
                            n_orig_rows,
                            CMIR_MAX_CUTS,
                            opts.simplex.tol,
                        ));
                    }
                    if opts.gmi_cuts && gmi_phase && !tableau_on {
                        let _t = crate::profile::Timer::new(crate::profile::Phase::SepGomory);
                        cuts.extend(separate_gomory_cols(
                            &csc_w,
                            m_w,
                            n_w,
                            &l_w,
                            &u_w,
                            &b_w,
                            &root.basis,
                            &is_int_full,
                            opts.simplex.tol,
                            1e7,
                        ));
                    }
                    // Rewrite every separated cut over structural columns only, before
                    // anything downstream looks at it. Doing it here (rather than at
                    // append time) means selection scores, dedup signatures and the
                    // cleanup's tightness test all see one consistent space, and no cut
                    // row ever references another row's slack.
                    {
                        let _t = crate::profile::Timer::new(crate::profile::Phase::SepGomory);
                        let before = cuts.len();
                        let gmi_repair = crate::lp::gomory::gmi_repair_enabled();
                        cuts = cuts
                            .iter()
                            .filter_map(|c| {
                                substitute_slacks_to_structural(
                                    c,
                                    &base_rows,
                                    &structural_cuts,
                                    ns,
                                    n_base0,
                                    &root.x,
                                    &l_w,
                                    &u_w,
                                    cut_max_len,
                                    opts.simplex.tol,
                                    1e7,
                                    gmi_repair,
                                )
                            })
                            .collect();
                        crate::profile::incr_by(
                            crate::profile::Ctr::RootCutsSubstDropped,
                            (before - cuts.len()) as u64,
                        );
                    }
                    if !aged_pool.is_empty() {
                        let mut back = 0u64;
                        aged_pool.retain(|pc| {
                            let act: f64 = pc.coeffs.iter().zip(&root.x).map(|(a, x)| a * x).sum();
                            if act < pc.rhs - 1e-6 * (1.0 + pc.rhs.abs()) {
                                cuts.push(pc.clone());
                                back += 1;
                                false
                            } else {
                                true
                            }
                        });
                        crate::profile::incr_by(crate::profile::Ctr::RootCutsGenerated, back);
                    }
                    // Keep the strongest, most diverse few (efficacy + orthogonality)
                    // up to the remaining root-cut budget; otherwise add first-come.
                    let remaining = opts.root_cuts - total_cuts;
                    let selected = if opts.cut_select && crate::lp::cmir::root_cmir_mode().on() {
                        // HiGHS's root selection (`HighsCutPool::separate`, `:300-418`): score
                        // viol / (active nnz * sqrt(active row norm)) over columns strictly inside
                        // their bounds, the adaptive min-score factor, parallelism <= 0.1.
                        let x = &root.x;
                        let mut cands: Vec<(f64, usize)> = Vec::new();
                        for (k, c) in cuts.iter().enumerate() {
                            let act: f64 = c.coeffs.iter().zip(x).map(|(a, v)| a * v).sum();
                            let viol = c.rhs - act;
                            if viol <= 1e-6 * (1.0 + c.rhs.abs()) {
                                continue;
                            }
                            let (mut nrm, mut nact) = (0.0f64, 0usize);
                            for (j, &a) in c.coeffs.iter().enumerate() {
                                if a != 0.0
                                    && j < x.len()
                                    && x[j] > l_w[j] + 1e-6
                                    && x[j] < u_w[j] - 1e-6
                                {
                                    nrm += a * a;
                                    nact += 1;
                                }
                            }
                            if nact == 0 || nrm <= 0.0 {
                                continue;
                            }
                            cands.push((viol / (nact as f64 * nrm.sqrt()), k));
                        }
                        let sel = cut_lp_select(
                            cands,
                            &cuts,
                            &[],
                            &mut root_sel_best,
                            &mut root_sel_factor,
                        );
                        let mut keep = vec![false; cuts.len()];
                        for k in sel.into_iter().take(remaining) {
                            keep[k] = true;
                        }
                        cuts.into_iter()
                            .zip(keep)
                            .filter(|(_, k)| *k)
                            .map(|(c, _)| c)
                            .collect()
                    } else if opts.cut_select {
                        select_cuts(cuts, &root.x, remaining, CUT_MIN_EFFICACY, CUT_MAX_PARALLEL)
                    } else {
                        cuts.truncate(remaining);
                        cuts
                    };
                    dedup_new_cuts(selected, &mut pool_sigs, usize::MAX)
                };
                if new_cuts.is_empty() {
                    break;
                }
                total_cuts += new_cuts.len();
                // Cut `i` occupies column `n_base0 + i`; later rounds expand a
                // reference to that slack through this entry, so the order here must
                // match the append order below exactly.
                structural_cuts.extend(new_cuts.iter().cloned());
                let (nw_csc, nm, nn) = augment_csc_with_cuts(
                    &csc_w,
                    &mut b_w,
                    &mut c_w,
                    &mut l_w,
                    &mut u_w,
                    &mut is_int_full,
                    m_w,
                    n_w,
                    &new_cuts,
                );
                csc_w = nw_csc;
                lp_version += 1;
                m_w = nm;
                n_w = nn;
                if prune_base.is_some() {
                    all_root_cuts.extend(new_cuts);
                    if highs_sep.is_some() {
                        pool_ids.append(&mut round_pool_ids);
                    }
                }
                // Gap plan P3 (under `DISCOPT_MILP_ROOT_CMIR`): drop, every round, the cuts whose slack is
                // BASIC at this round's optimal basis (zero dual: removing the row keeps
                // this round's optimum), instead of carrying every generated cut to the
                // post-loop cleanup. HiGHS ages inactive cuts out of the LP the same way.
                if let (Some((csc_base, m_base, n_base)), Some((rb, rn)), true) = (
                    prune_base.as_ref(),
                    root_basis.as_ref(),
                    crate::lp::cmir::root_cmir_mode().on(),
                ) {
                    let (m_base, n_base, rn) = (*m_base, *n_base, *rn);
                    let total = all_root_cuts.len();
                    debug_assert_eq!(n_w, n_base + total);
                    let n_old = rn.saturating_sub(n_base).min(total);
                    // HiGHS `performAging(true)` (`HighsLpRelaxation.cpp:629-675`): a cut
                    // whose slack is basic ages by one, one with a nonzero dual resets to 0;
                    // rows are deleted only every max(agelimit/2, 2) epochs, those with age
                    // above min(epochs, agelimit), agelimit = `mip_lp_age_limit` = 10.
                    cut_ages.resize(total, 0);
                    cut_epochs += 1;
                    const AGE_LIMIT: u32 = 10;
                    let delete_now = cut_epochs % (AGE_LIMIT / 2).max(2) == 0;
                    let limit = AGE_LIMIT.min(cut_epochs);
                    let mut keep = vec![true; total];
                    for (i, k) in keep.iter_mut().enumerate().take(n_old) {
                        if rb.col_status.get(n_base + i) == Some(&BASIC) {
                            cut_ages[i] += 1;
                            if delete_now && cut_ages[i] > limit {
                                *k = false;
                            }
                        } else if root_duals.get(m_base + i).is_some_and(|d| d.abs() > 1e-9) {
                            cut_ages[i] = 0;
                        }
                    }
                    for ci in (0..total).rev() {
                        if keep[ci] {
                            for (j, &a) in all_root_cuts[ci].coeffs.iter().enumerate() {
                                if a != 0.0 && j >= n_base && j - n_base < ci {
                                    keep[j - n_base] = true;
                                }
                            }
                        }
                    }
                    let n_keep = keep.iter().filter(|&&k| k).count();
                    if n_keep < total {
                        if let Some(hs) = highs_sep.as_mut() {
                            // The pool re-offers a dropped cut when it is violated again.
                            for (c, &k) in keep.iter().enumerate() {
                                if !k {
                                    if let Some(&id) = pool_ids.get(c) {
                                        hs.lp_cut_removed(id);
                                    }
                                }
                            }
                            pool_ids = pool_ids
                                .iter()
                                .enumerate()
                                .filter(|(c, _)| keep[*c])
                                .map(|(_, &id)| id)
                                .collect();
                        }
                        for (c, cut) in all_root_cuts.iter().enumerate() {
                            if highs_sep.is_some() {
                                break;
                            }
                            if !keep[c] && cut.coeffs.iter().skip(n_base).all(|&v| v == 0.0) {
                                pool_sigs.remove(&cut_signature(cut));
                                let mut pc = cut.clone();
                                pc.coeffs.truncate(n_base);
                                aged_pool.push(pc);
                            }
                        }
                        let mut newidx = vec![usize::MAX; total];
                        let mut next = 0usize;
                        for (c, &k) in keep.iter().enumerate() {
                            if k {
                                newidx[c] = next;
                                next += 1;
                            }
                        }
                        let kept: Vec<GomoryCut> = all_root_cuts
                            .iter()
                            .enumerate()
                            .filter(|(c, _)| keep[*c])
                            .map(|(_, cut)| {
                                let mut coeffs = vec![0.0; n_base + n_keep];
                                for (j, &a) in cut.coeffs.iter().enumerate() {
                                    if a == 0.0 {
                                        continue;
                                    }
                                    if j < n_base {
                                        coeffs[j] = a;
                                    } else {
                                        coeffs[n_base + newidx[j - n_base]] = a;
                                    }
                                }
                                GomoryCut {
                                    coeffs,
                                    rhs: cut.rhs,
                                }
                            })
                            .collect();
                        // The basis over the kept columns: a dropped row's slack is basic,
                        // so removing row and slack together leaves a square, nonsingular
                        // basis with the same reduced costs.
                        let mut col_status: Vec<i8> = rb.col_status[..n_base].to_vec();
                        #[allow(clippy::needless_range_loop)]
                        for i in 0..n_old {
                            if keep[i] {
                                col_status.push(rb.col_status[n_base + i]);
                            }
                        }
                        let basic_vars: Vec<usize> = rb
                            .basic_vars
                            .iter()
                            .filter_map(|&j| {
                                if j < n_base {
                                    Some(j)
                                } else if keep[j - n_base] {
                                    Some(n_base + newidx[j - n_base])
                                } else {
                                    None
                                }
                            })
                            .collect();
                        let new_rn = col_status.len();
                        root_basis = Some((
                            Basis {
                                col_status,
                                basic_vars,
                            },
                            new_rn,
                        ));
                        b_w.truncate(m_base);
                        c_w.truncate(n_base);
                        l_w.truncate(n_base);
                        u_w.truncate(n_base);
                        is_int_full.truncate(n_base);
                        for cut in &kept {
                            b_w.push(cut.rhs);
                            c_w.push(0.0);
                            l_w.push(0.0);
                            u_w.push(INF);
                            is_int_full.push(false);
                        }
                        csc_w = rebuild_csc_with_cuts(csc_base, m_base, n_base, &kept);
                        m_w = m_base + kept.len();
                        n_w = n_base + kept.len();
                        structural_cuts = kept.clone();
                        all_root_cuts = kept;
                        cut_ages = cut_ages
                            .iter()
                            .enumerate()
                            .filter(|(c, _)| keep[*c])
                            .map(|(_, &a)| a)
                            .collect();
                        if let Some(x) = last_root_x.as_ref() {
                            let mut nx: Vec<f64> = x[..n_base.min(x.len())].to_vec();
                            #[allow(clippy::needless_range_loop)]
                            for i in 0..n_old {
                                if keep[i] {
                                    nx.push(x.get(n_base + i).copied().unwrap_or(0.0));
                                }
                            }
                            last_root_x = Some(nx);
                        }
                        crate::profile::incr_by(
                            crate::profile::Ctr::RootCutsSubstDropped,
                            (total - n_keep) as u64,
                        );
                    }
                }
            }
        }
    }

    // Central rounding not yet run (the root loop stopped before
    // `CENTRAL_ROUNDING_AFTER_ROUNDS` rounds): at the end of the root, as HiGHS
    // (`HighsMipSolverData.cpp:2312-2323`).
    if central_pending {
        if let (Some(base), Some(locks), Some(x0)) = (
            sub_mip_base.as_ref(),
            rr_locks.as_ref(),
            first_root_x.as_ref(),
        ) {
            if let Some((x, v)) =
                try_central_rounding(base, locks, obj_const, ns, &heur_is_int, x0, opts, deadline)
            {
                tm.inject_incumbent(x, v);
            }
        }
    }

    // HiGHS's feasibility pump (#2231): at the end of the root, while there is no
    // incumbent (`HighsMipSolverData::evaluateRootNode`, `upper_limit == inf && !submip`).
    if feasibility_pump_enabled()
        && milp_depth == 0
        && opts.heuristics
        && tm
            .incumbent()
            .is_none_or(|(_, v)| v >= INFEAS_SENTINEL - 1.0)
    {
        if let (Some(base), Some(locks)) = (sub_mip_base.as_ref(), rr_locks.as_ref()) {
            if let Some((x, v)) = try_feasibility_pump(
                base,
                locks,
                obj_const,
                ns,
                &heur_is_int,
                opts,
                deadline,
                0x5EED_F00D,
            ) {
                tm.inject_incumbent(x, v);
            }
        }
    }

    // --- Root cut cleanup: keep only the cuts the root LP actually leans on ---
    //
    // Every cut generated above rides in *every* node LP for the rest of the
    // solve. Across 50 rounds that is hundreds of extra rows, and the measured
    // cost is severe: on the cflp family the 500-cut budget turned a 0.04 s solve
    // into 31 s while the bound was no better. But a cut that is *slack* at the
    // final root solution contributed nothing to the root bound, and dropping it
    // is provably bound-neutral there: its dual multiplier is zero, so the root
    // optimum and its KKT certificate survive the row's removal unchanged. Deeper
    // in the tree a dropped cut could have become tight, so the node bounds may
    // differ — weaker, never invalid, since the remaining rows are still globally
    // valid cuts. This is a bound-CHANGING change under CLAUDE.md #5.
    //
    // A GMI cut's coefficients span the slack columns of the cuts before it, so a
    // cut can only be dropped if nothing kept depends on it; the reverse sweep
    // closes that dependency set before anything is removed.
    if let (Some((csc_base, m_base, n_base)), Some(x)) = (prune_base.as_ref(), last_root_x.as_ref())
    {
        let (m_base, n_base) = (*m_base, *n_base);
        let p3_prune_dual = crate::lp::cmir::root_cmir_mode().on();
        let mut keep = vec![false; all_root_cuts.len()];
        for ci in (0..all_root_cuts.len()).rev() {
            let cut = &all_root_cuts[ci];
            // `coeffs · x >= rhs`; the surplus is the amount by which the final
            // root solution over-satisfies the cut. Cuts separated after the last
            // solve have a negative surplus there (they were violated, which is
            // why they were separated) and are always kept.
            let act: f64 = cut
                .coeffs
                .iter()
                .enumerate()
                .take(x.len())
                .map(|(j, &a)| a * x[j])
                .sum();
            let mut tight = act - cut.rhs <= 1e-6 * (1.0 + cut.rhs.abs());
            if tight && p3_prune_dual {
                // P3 experiment: a tight cut whose slack is BASIC at the final root
                // basis has a zero dual -- dropping it is root-bound-neutral too.
                if let Some((rb, rn)) = root_basis.as_ref() {
                    let col = n_base + ci;
                    if col < *rn && rb.col_status.get(col) == Some(&BASIC) {
                        tight = false;
                    }
                }
            }
            if tight || keep[ci] {
                keep[ci] = true;
                for (j, &a) in cut.coeffs.iter().enumerate() {
                    if a != 0.0 && j >= n_base {
                        let dep = j - n_base;
                        // A cut only ever sees the slacks of cuts before it, so
                        // `dep < ci` and the reverse sweep still has it ahead.
                        if dep < ci {
                            keep[dep] = true;
                        }
                    }
                }
            }
        }
        let n_keep = keep.iter().filter(|&&k| k).count();
        crate::profile::incr_by(
            crate::profile::Ctr::RootCutsGenerated,
            all_root_cuts.len() as u64,
        );
        crate::profile::incr_by(crate::profile::Ctr::RootCutsKept, n_keep as u64);
        if n_keep < all_root_cuts.len() {
            let mut newidx = vec![usize::MAX; all_root_cuts.len()];
            let mut next = 0usize;
            for (c, &k) in keep.iter().enumerate() {
                if k {
                    newidx[c] = next;
                    next += 1;
                }
            }
            if node_gmi_on && highs_sep.is_some() && highs_root_pool() {
                // Dropped cuts over the base columns only (none of a dropped row's
                // slack): valid globally, so they seed the node pool, fresh.
                for (c, cut) in all_root_cuts.iter().enumerate() {
                    if keep[c] || cut.coeffs.iter().skip(n_base).any(|&a| a != 0.0) {
                        continue;
                    }
                    let mut coeffs = cut.coeffs.clone();
                    coeffs.truncate(n_base);
                    let pc = GomoryCut {
                        coeffs,
                        rhs: cut.rhs,
                    };
                    if gmi_pool_sigs.insert(cut_signature(&pc)) {
                        gmi_pool.push(pc);
                        gmi_pool_age.push(0);
                        crate::profile::incr(crate::profile::Ctr::RootPoolSeeded);
                    }
                }
            }
            let kept: Vec<GomoryCut> = all_root_cuts
                .iter()
                .enumerate()
                .filter(|(c, _)| keep[*c])
                .map(|(_, cut)| {
                    let mut coeffs = vec![0.0; n_base + n_keep];
                    for (j, &a) in cut.coeffs.iter().enumerate() {
                        if a == 0.0 {
                            continue;
                        }
                        if j < n_base {
                            coeffs[j] = a;
                        } else {
                            // Kept by the dependency closure above; indexing a
                            // `usize::MAX` here would panic rather than corrupt.
                            coeffs[n_base + newidx[j - n_base]] = a;
                        }
                    }
                    GomoryCut {
                        coeffs,
                        rhs: cut.rhs,
                    }
                })
                .collect();
            b_w.truncate(m_base);
            c_w.truncate(n_base);
            l_w.truncate(n_base);
            u_w.truncate(n_base);
            is_int_full.truncate(n_base);
            for cut in &kept {
                b_w.push(cut.rhs);
                c_w.push(0.0);
                l_w.push(0.0);
                u_w.push(INF);
                is_int_full.push(false);
            }
            csc_w = rebuild_csc_with_cuts(csc_base, m_base, n_base, &kept);
            m_w = m_base + kept.len();
            n_w = n_base + kept.len();
            // The stored basis indexes the pre-cleanup matrix (dropped rows'
            // slacks are basic in it, by definition of being slack), so it cannot
            // be extended onto the smaller one. The root node cold-solves the
            // reduced LP instead -- cheaper than the solve that produced the
            // basis, and far cheaper than carrying the dropped rows all tree.
            //
            // P3 (under `DISCOPT_MILP_ROOT_CMIR`): unless the basis can be remapped. A dropped
            // cut whose slack is BASIC leaves with its row as a basic pair, so the
            // remaining basis is square, nonsingular and keeps its reduced costs;
            // that is exactly the in-loop ageing remap. On neos-911970 the cold
            // solve this replaces took 2.4 s of a 20 s budget.
            let remapped = (crate::lp::cmir::root_cmir_mode().on())
                .then_some(())
                .and(root_basis.as_ref())
                .and_then(|(rb, rn)| {
                    let n_old = rn.saturating_sub(n_base).min(keep.len());
                    let all_basic = (0..n_old)
                        .all(|i| keep[i] || rb.col_status.get(n_base + i) == Some(&BASIC));
                    if !all_basic || rb.col_status.len() != *rn {
                        return None;
                    }
                    let mut col_status: Vec<i8> = rb.col_status[..n_base].to_vec();
                    #[allow(clippy::needless_range_loop)]
                    for i in 0..n_old {
                        if keep[i] {
                            col_status.push(rb.col_status[n_base + i]);
                        }
                    }
                    let basic_vars: Vec<usize> = rb
                        .basic_vars
                        .iter()
                        .filter_map(|&j| {
                            if j < n_base {
                                Some(j)
                            } else if j - n_base < n_old && keep[j - n_base] {
                                Some(n_base + newidx[j - n_base])
                            } else {
                                None
                            }
                        })
                        .collect();
                    let n_new = col_status.len();
                    let basic_count = col_status.iter().filter(|&&s| s == BASIC).count();
                    (basic_count == basic_vars.len()).then_some((
                        Basis {
                            col_status,
                            basic_vars,
                        },
                        n_new,
                    ))
                });
            root_basis = remapped;
        }
    }

    let mut slack_l = l_w[ns..].to_vec();
    let mut slack_u = u_w[ns..].to_vec();
    // Gap plan P3 (under `DISCOPT_MILP_ROOT_CMIR`): the post-root LP with its kept (tight) root cuts, for
    // the HiGHS RENS port ([`try_rens_highs`]).
    let p3_rens = sub_mip_base.is_some() && crate::lp::cmir::root_cmir_mode().on();
    let rens_cut_base: Option<SubMipBase> = p3_rens.then(|| SubMipBase {
        csc: csc_w.clone(),
        m: m_w,
        n: n_w,
        c: c_w.clone(),
        l: l_w.clone(),
        u: u_w.clone(),
        b: b_w.clone(),
        is_int_full: is_int_full.clone(),
    });
    // The tree's first RENS is skipped when the root already ran it (§12.27).
    let mut rens_root_done = root_rens_ran;
    let rens_root_x: Option<Vec<f64>> = last_root_x
        .as_ref()
        .filter(|x| x.len() >= ns)
        .map(|x| x[..ns].to_vec());
    // HiGHS's `intcols` order: lock score descending (`HighsPrimalHeuristics.cpp:43-73`).
    let rens_order: Vec<usize> = match (p3_rens, sub_mip_base.as_ref()) {
        (true, Some(b)) => {
            let (up, dn) = rounding_locks(b, ns);
            let mut o: Vec<usize> = (0..ns).filter(|&j| heur_is_int[j]).collect();
            let score = |j: usize| (1e-6 + up[j] as f64) * (1e-6 + dn[j] as f64);
            o.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
            o
        }
        _ => Vec::new(),
    };

    // Extend the kept root basis to the final matrix size: rounds after the last
    // solve appended cut rows/slacks, and `extend_basis` makes those new slacks
    // basic (a valid, dual-repairable starting basis). When the last solve already
    // spanned the final matrix this is a no-op. The root node warm-starts from it.
    let root_warm_basis: Option<Basis> = root_basis.map(|(b, basis_n)| {
        if basis_n < n_w {
            extend_basis(b, n_w)
        } else {
            b
        }
    });
    // P3: the post-root LP's basis, for the RENS/RINS dive's first LP (same matrix).
    let rens_root_basis: Option<Basis> = if rens_cut_base.is_some() {
        root_warm_basis.clone()
    } else {
        None
    };

    // `deadline` (computed above, before the root cuts) drives two layers of
    // budget enforcement: the loop-top check below stops *dispatching* new
    // batches once it passes; `solve_node` reads it to drop each node's
    // *optional* effort (strong branching, cover separation, rounding) once it is
    // reached — leaving only the cheap LP solve that yields the node's valid
    // bound — so the in-flight batch drains quickly instead of running to
    // completion; and `node_simplex.deadline` bounds each individual LP solve
    // from inside the simplex loop. Soundness is untouched: those steps only
    // change branching choice / cut tightness / early incumbents, never a
    // bound's validity.
    // Gap plan §12.23: node separation under the HiGHS port reads the root's
    // variable bounds (shared, read only) and the model's density limits.
    let highs_node_vb: Option<crate::lp::highs_cutgen::vbound::VarBoundStore> =
        match highs_sep.as_mut() {
            // Under `DISCOPT_HIGHS_SEARCH_SEPA` the search's node separation runs on
            // the subsystem itself, which keeps its variable bounds.
            Some(hs)
                if crate::lp::highs_cutgen::bridge::node_sepa_enabled()
                    && !highs_env::search_sepa_enabled() =>
            {
                hs.take_vbounds()
            }
            _ => None,
        };
    let highs_node: Option<HighsNodeCtx<'_>> = (highs_sep.is_some()
        && crate::lp::highs_cutgen::bridge::node_sepa_enabled())
    .then(|| HighsNodeCtx {
        add_gmi: crate::lp::highs_cutgen::bridge::node_sepa_mode()
            == crate::lp::highs_cutgen::bridge::NodeSepaMode::Add,
        vbounds: highs_node_vb.as_ref(),
        model_rows: n_orig_rows,
        model_nnz: (0..ns)
            .map(|j| csc_w.col(j).0.iter().filter(|&&r| r < n_orig_rows).count())
            .sum(),
        top_level: milp_depth == 0,
    });
    // Gap plan §12.28: plunging under the highs arm.
    let search_on = highs_sep.is_some() && highs_search() && lazy.is_none();
    let search_domain_on = search_on && highs_search_domain();
    let dive_on = highs_sep.is_some() && (highs_dive() || search_on);
    let mut hs_domain: Option<(u64, crate::lp::highs_cutgen::domain::Domain)> = None;
    let mut hs_slacks: Vec<Option<(usize, f64)>> = Vec::new();
    let sb_tree_on = highs_sep.is_some() && highs_sb_tree();
    if dive_on {
        tm.enable_plunging(
            last_root_x
                .as_ref()
                .map(|x| x[..ns.min(x.len())].to_vec())
                .unwrap_or_default(),
        );
    }
    // Experiment knob (gap plan §12.29): batch size under dives (HiGHS is sequential).
    let dive_batch_size: usize = std::env::var("DISCOPT_HIGHS_DIVE_BATCH")
        .ok()
        .map(|v| {
            v.trim()
                .parse()
                .unwrap_or_else(|_| panic!("DISCOPT_HIGHS_DIVE_BATCH={v:?} is not a count"))
        })
        .unwrap_or(if search_on {
            HIGHS_SEARCH_PLUNGE_SLOTS
        } else {
            64
        })
        .max(1);
    let mut plunge_next: Vec<NodeId> = Vec::new();
    let mut plunge_len: HashMap<NodeId, usize> = HashMap::new();
    let _t_search = crate::profile::Timer::new(crate::profile::Phase::SearchLoop);
    let root_cut_rows = m_w.saturating_sub(m_base0);
    let mut strong_probe_lps: usize = 0;
    let mut bound_hook_calls: usize = 0;
    let mut bound_hook_raised: usize = 0;

    // Interactive debugger bookkeeping. `dbg_iter` mirrors the Python loops'
    // iteration counter; `dbg_last_inc` tracks the incumbent so the
    // `IncumbentFound` event fires exactly on a strict improvement. When `hook`
    // is `None` the macro below expands to `false` and nothing is read.
    let mut dbg_iter: usize = 0;
    let mut dbg_last_inc: f64 = f64::INFINITY;
    macro_rules! fire_dbg {
        ($cp:expr) => {
            fire_dbg!($cp, None, None)
        };
        ($cp:expr, $lineage:expr, $created:expr) => {
            fire_dbg!($cp, $lineage, $created, None, None)
        };
        ($cp:expr, $lineage:expr, $created:expr, $best_bound:expr, $best_x:expr) => {{
            if let Some(h) = hook {
                let s = tm.stats();
                let inc = tm.incumbent().map(|(_, v)| v);
                let state = MilpDebugState {
                    checkpoint: $cp,
                    iteration: dbg_iter,
                    total_nodes: s.total_nodes,
                    open_nodes: s.open_nodes,
                    incumbent: inc,
                    bound: s.global_lower_bound,
                    gap: s.gap,
                    elapsed: t_start.elapsed().as_secs_f64(),
                    n_vars: ns,
                    batch_lb: None,
                    batch_ub: None,
                    batch_ids: None,
                    batch_lineage: $lineage,
                    created: $created,
                    batch_best_bound: $best_bound,
                    batch_best_x: $best_x,
                };
                matches!(h.checkpoint(&state), MilpDebugControl::Stop)
            } else {
                false
            }
        }};
    }

    // #1060 no-incumbent dive schedule. Both counters live in the sequential
    // driver loop (never inside the parallel node map), so the schedule is a pure
    // function of batch order and the search stays deterministic.
    let mut batch_index: usize = 0;
    let mut nonroot_dives: usize = 0;
    let mut frontier_capped = false;
    let mut work_capped = false;
    // #2239: which budget ended the loop (descriptive only; see [`MilpStop`]).
    let mut stop = MilpStop::None;

    // Stage 1d-5: the HiGHS-design search runs once, at the first batch, from the
    // root working LP; its outcome replaces the batched search's.
    // The route implements HiGHS's branching and node selection; a caller's other
    // branching rule or selection keeps the batched search, which implements them.
    // Likewise `node_propagation = false`: the route always propagates its local
    // domain (HiGHS's design), so a caller who turned propagation off gets the search
    // that honours it rather than a silently ignored option. And the off-root repair
    // dive (`DISCOPT_MILP_DIVE_STRIDE`, opt-in), which only the batched search runs.
    let mut highs_route = !opts.batched_search
        && highs_mip_search()
        && lazy.is_none()
        && node.is_none()
        && opts.node_propagation
        && dive_stride() == DIVE_STRIDE_DEFAULT
        && opts.branch_rule == crate::bnb::branching::BranchRule::Reliability
        && opts.selection == SelectionStrategy::BestFirst;
    let mut highs_outcome: Option<highs_env::Outcome> = None;
    'search: loop {
        if fire_dbg!(MilpCheckpoint::IterStart) {
            // #2223: a hook stop is a limit, never an emptiness proof.
            gap_certified = false;
            search_incomplete = true;
            stop = MilpStop::Interrupted;
            break;
        }
        // #2163: stop on the caller's gap test or a drained tree, never on
        // `is_finished`'s fixed 1e-8 gap shortcut (see `TreeManager::is_drained`).
        if tm.is_drained() || gap_closed(&tm, opts) {
            break;
        }
        if tm.stats().total_nodes >= opts.max_nodes {
            gap_certified = false;
            stop = MilpStop::Nodes;
            break;
        }
        if opts
            .max_work
            .is_some_and(|k| sub_mip_work(lp_iters, tm.stats().total_nodes, m + n) >= k)
        {
            gap_certified = false;
            work_capped = true;
            stop = MilpStop::Work;
            break;
        }
        if opts
            .max_open_nodes
            .is_some_and(|k| tm.open_upper_bound() > k)
        {
            gap_certified = false;
            frontier_capped = true;
            stop = MilpStop::OpenNodes;
            break;
        }
        if let Some(tl) = eff_time_limit {
            if t_start.elapsed().as_secs_f64() >= tl {
                let has_inc = tm
                    .incumbent()
                    .is_some_and(|(_, v)| v < INFEAS_SENTINEL - 1.0);
                match opts.extend_no_incumbent_s {
                    Some(ext) if !extended && !has_inc && ext > tl => {
                        // No incumbent at the limit: keep searching to `ext`.
                        extended = true;
                        eff_time_limit = Some(ext);
                        deadline = Some(t_start + std::time::Duration::from_secs_f64(ext));
                        node_simplex.deadline = deadline;
                        crate::profile::incr(crate::profile::Ctr::MilpNoIncumbentExtend);
                    }
                    _ => {
                        gap_certified = false;
                        stop = MilpStop::Time;
                        break;
                    }
                }
            }
        }
        if let Some(st) = opts.stall_time_s.filter(|_| stall_stops(opts)) {
            let has_inc = tm
                .incumbent()
                .is_some_and(|(_, v)| v < INFEAS_SENTINEL - 1.0);
            if !has_inc && t_start.elapsed().as_secs_f64() >= st {
                crate::profile::incr(crate::profile::Ctr::MilpStallGuardStop);
                gap_certified = false;
                stop = MilpStop::Stall;
                break;
            }
        }
        let (batch, n_plunge_cont) = if dive_on {
            tm.export_batch_preferring(&plunge_next, dive_batch_size)
        } else {
            (tm.export_batch(64), 0)
        };
        // Per batch slot: plunge length so far (0 = a plunge start).
        let slot_plunge_len: Vec<usize> = batch
            .node_ids
            .iter()
            .enumerate()
            .map(|(k, id)| {
                if k < n_plunge_cont {
                    plunge_len.get(id).copied().unwrap_or(0)
                } else {
                    0
                }
            })
            .collect();
        // Node separation slots: plunge starts under dives, else the leading
        // best-bound nodes.
        let gmi_slots: Vec<bool> = (0..batch.node_ids.len())
            .map(|k| {
                if dive_on {
                    k >= n_plunge_cont
                } else {
                    k < NODE_GMI_PER_BATCH
                }
            })
            .collect();
        if dive_on {
            crate::profile::incr_by(crate::profile::Ctr::PlungeContinued, n_plunge_cont as u64);
            crate::profile::incr_by(
                crate::profile::Ctr::PlungeStarts,
                (batch.node_ids.len() - n_plunge_cont) as u64,
            );
        }
        if batch.node_ids.is_empty() {
            break;
        }

        // Interactive debugger: nodes selected — expose the batch's boxes/ids so
        // `print node <i>` works on this pure-Rust path too. Gated on the hook.
        if let Some(h) = hook {
            let s = tm.stats();
            let inc = tm.incumbent().map(|(_, v)| v);
            let lineage = batch_lineage(&tm, &batch.node_ids);
            let state = MilpDebugState {
                checkpoint: MilpCheckpoint::AfterSelect,
                iteration: dbg_iter,
                total_nodes: s.total_nodes,
                open_nodes: s.open_nodes,
                incumbent: inc,
                bound: s.global_lower_bound,
                gap: s.gap,
                elapsed: t_start.elapsed().as_secs_f64(),
                n_vars: ns,
                batch_lb: Some(&batch.lb),
                batch_ub: Some(&batch.ub),
                batch_ids: Some(&batch.node_ids),
                batch_lineage: Some(&lineage),
                created: None,
                batch_best_bound: None,
                batch_best_x: None,
            };
            if matches!(h.checkpoint(&state), MilpDebugControl::Stop) {
                // #2223: `export_batch` already popped these nodes and marked them
                // `Evaluated`, so the frontier's `open_count()` no longer sees them.
                // Breaking without putting them back let a stop in the last batch of a
                // search with no incumbent read as an empty tree, and `decide_status`
                // returned `Infeasible` for a search that never looked at those boxes.
                // Re-open every one (each keeps its parent-inherited bound, which the
                // global bound already counts) and record the truncation: a stop is a
                // limit, never an emptiness proof (the C-2 invariant).
                for &id in &batch.node_ids {
                    tm.requeue_node(id);
                }
                gap_certified = false;
                search_incomplete = true;
                stop = MilpStop::Interrupted;
                break 'search;
            }
        }

        // Equilibration scaling for the working matrix, computed once per batch
        // and shared by every node solve below. The matrix is constant within a
        // batch (cuts are folded in only between batches), so re-equilibrating it
        // per node — as the auto-scaling entry points would — is pure waste. On an
        // ill-scaled lifted LP this is the dominant per-node cost; sharing it lets
        // the 64 nodes pay one equilibration. When the matrix is well-conditioned
        // (`None`) the nodes solve the original LP unchanged.
        //
        // #1945: the batch's `ScaledProblem` owns the original working CSC, the
        // factors and the scaled CSC, and every node / strong-branch / dive LP is
        // solved through it, so an `Optimal` is verified against the ORIGINAL data
        // (the simplex's own audit runs in scaled units) before the tree sees it.
        let problem = ScaledProblem::new(csc_w.clone(), m_w, n_w, &c_w, &b_w);
        let cut_lp_ids: Vec<(usize, usize)> = cut_lp_rows.iter().map(|r| (r.row, r.col)).collect();
        // Relaxed folded rows (index into `cut_lp_rows`, cut), for re-admission
        // (`DISCOPT_MILP_CUT_LP_READMIT`) or, in profile builds, the R1 instrument.
        let cut_lp_relaxed_idx: Vec<usize> = if cut_lp_readmit_on || crate::profile::enabled() {
            (0..cut_lp_rows.len())
                .filter(|&i| cut_lp_rows[i].relaxed)
                .collect()
        } else {
            Vec::new()
        };
        let cut_lp_relaxed: Vec<&GomoryCut> = cut_lp_relaxed_idx
            .iter()
            .map(|&i| &cut_lp_rows[i].cut)
            .collect();
        let scaling = problem.scaling();
        // Solve-space objective/rhs/CSC (scaled when `scaling` is `Some`); node
        // bounds are scaled per node (cheap). Never densified.
        let (sc, sb) = (problem.solve_c(), problem.solve_b());
        let csc_batch = problem.solve_matrix();
        // Reduced-cost fixing (and the unscaled per-node consumers) reason in true
        // objective units, so they use the CSC of the *unscaled* working matrix. When
        // the matrix isn't scaled this is the same matrix as `csc_batch`.
        let csc_rc: &SparseCols = problem.original_matrix();
        // Branching rule (retirement step 4): `Strong` probes at every node whatever
        // the node budget and `strong_branch`; the fractionality rules never probe
        // (a probe's hint would override them).
        let sb_active = match opts.branch_rule {
            crate::bnb::branching::BranchRule::Reliability => {
                opts.strong_branch && (sb_tree_on || tm.stats().total_nodes < opts.sb_node_budget)
            }
            crate::bnb::branching::BranchRule::Strong => true,
            _ => false,
        };
        let mut results = Vec::with_capacity(batch.node_ids.len());
        let mut point_values: Vec<f64> = Vec::with_capacity(batch.node_ids.len());
        let mut pending_cuts: Vec<GomoryCut> = Vec::new();

        // --- per-node evaluation (parallelizable) ---
        // Each node's relaxation solve is independent and reads only the
        // immutable working LP plus a snapshot of the tree's read-only state, so
        // the bodies run concurrently and the resulting `NodeOutput`s are folded
        // back into the tree sequentially, in batch order, below. The snapshot
        // (incumbent/reliability/pool-room) is taken once per batch; pseudocosts
        // are likewise constant within a batch (updated in `process_evaluated`),
        // so each node's computation is independent of thread scheduling and the
        // search stays deterministic.
        // `ctx` is scoped to the map so its immutable borrow of `tm` ends before
        // the mutable reduce below.
        // #1060: does this batch get a continuous-repair dive away from the root?
        // Only while the tree holds NO incumbent — with nothing to prune against,
        // every node in the batch is doing bound-free work, so spending one node's
        // budget on the one heuristic that can produce a first feasible point is
        // the cheapest thing in the batch. The moment an incumbent exists the
        // schedule switches off on its own.
        let this_batch = batch_index;
        batch_index += 1;
        let dive_batch = dive_batch_eligible(
            dive_stride(),
            this_batch,
            tm.incumbent().is_some(),
            nonroot_dives,
        );
        if dive_batch {
            nonroot_dives += 1;
        }
        // D2 R1 prototype: the improving dive, once an incumbent exists.
        let improve_batch = improve_dive_batch_eligible(
            improve_dive_stride(),
            this_batch,
            tm.incumbent().is_some(),
            improve_dive_iters,
            lp_iters,
        );
        let dive_batch = dive_batch || improve_batch;

        // Gap plan §12.31: under the sequential search, bring the persistent domain to
        // the node's box (incrementally when the box refines the domain) and propagate.
        let domain_pre: Option<DomainPre> = if search_domain_on && batch.node_ids.len() == 1 {
            let _t = crate::profile::Timer::new(crate::profile::Phase::Fbbt);
            let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (m_w as u64) ^ ((n_w as u64) << 20);
            h = h.wrapping_mul(0x100_0000_01b3) ^ lp_version;
            for v in l_w.iter().chain(u_w.iter()) {
                h = (h ^ v.to_bits()).wrapping_mul(0x100_0000_01b3);
            }
            if hs_domain.as_ref().is_none_or(|(k, _)| *k != h) {
                let built = domain_from_lp(
                    csc_rc,
                    m_w,
                    n_w,
                    ns,
                    &b_w,
                    &l_w,
                    &u_w,
                    &is_int_full,
                    &[],
                    None,
                );
                crate::profile::incr(crate::profile::Ctr::HsDomainRebuilds);
                match built {
                    Some((d, slack_map)) => {
                        hs_slacks = slack_map;
                        hs_domain = Some((h, d));
                    }
                    // The global rows alone are infeasible over the global box: no
                    // domain to keep; the node falls back to its own FBBT.
                    None => hs_domain = None,
                }
            }
            hs_domain.as_mut().map(|(_, d)| {
                use crate::lp::highs_cutgen::domain::{BoundType, DomainChange, Reason};
                let id = batch.node_ids[0];
                let tl: Vec<f64> = batch.lb[0]
                    .iter()
                    .map(|&v| if v <= -INF { f64::NEG_INFINITY } else { v })
                    .collect();
                let tu: Vec<f64> = batch.ub[0]
                    .iter()
                    .map(|&v| if v >= INF { f64::INFINITY } else { v })
                    .collect();
                let refines = !d.infeasible()
                    && (0..ns).all(|j| tl[j] >= d.col_lower[j] && tu[j] <= d.col_upper[j]);
                if !refines {
                    d.backtrack_to_global();
                    crate::profile::incr(crate::profile::Ctr::HsDomainJumps);
                }
                for j in 0..ns {
                    if d.infeasible() {
                        break;
                    }
                    if tl[j] > d.col_lower[j] {
                        d.change_bound(
                            DomainChange {
                                boundval: tl[j],
                                column: j,
                                boundtype: BoundType::Lower,
                            },
                            Reason::Branching,
                        );
                    }
                    if tu[j] < d.col_upper[j] && !d.infeasible() {
                        d.change_bound(
                            DomainChange {
                                boundval: tu[j],
                                column: j,
                                boundtype: BoundType::Upper,
                            },
                            Reason::Branching,
                        );
                    }
                }
                if !d.infeasible() {
                    d.propagate();
                }
                d.clear_changed_cols();
                if d.infeasible() {
                    crate::profile::incr(crate::profile::Ctr::HsDomainInfeasible);
                    (id, None)
                } else {
                    let (fl, fu) =
                        domain_lp_box(d, &hs_slacks, &b_w[..m_w], &l_w[..n_w], &u_w[..n_w], ns);
                    (id, Some((fl, fu)))
                }
            })
        } else {
            None
        };
        let outputs: Vec<NodeOutput> = {
            let ctx = NodeCtx {
                b_w: &b_w,
                c_w: &c_w,
                l_w: &l_w,
                u_w: &u_w,
                scaling,
                sc,
                sb,
                csc: csc_batch,
                csc_rc,
                problem: &problem,
                n_orig_cols,
                slack_l: &slack_l,
                slack_u: &slack_u,
                is_int: &is_int,
                heur_is_int: &heur_is_int,
                is_int_full: &is_int_full,
                ns,
                m_w,
                n_w,
                n_orig_rows,
                obj_const,
                opts,
                simplex: &node_simplex,
                sb_active,
                inc_snapshot: tm.incumbent().map(|(_, inc)| inc),
                improve_dive: improve_batch,
                node_gmi: node_gmi_on,
                gmi_pool: &gmi_pool,
                cut_lp: cut_lp_on,
                cut_lp_rows: &cut_lp_ids,
                cut_lp_relaxed: &cut_lp_relaxed,
                cut_lp_readmit: cut_lp_readmit_on,
                reliability: if opts.branch_rule == crate::bnb::branching::BranchRule::Strong {
                    u32::MAX
                } else {
                    tm.get_reliability_threshold()
                },
                pool_room: node_cuts_on && pool_sigs.len() < node_cut_cap,
                root_warm_basis: root_warm_basis.as_ref(),
                deadline,
                dive_deadline: if crate::lp::cmir::root_cmir_mode().on() {
                    let left = deadline.map_or(ROOT_DIVE_MAX_S, |d| {
                        d.saturating_duration_since(std::time::Instant::now())
                            .as_secs_f64()
                    });
                    Some(
                        std::time::Instant::now()
                            + std::time::Duration::from_secs_f64(
                                (left * ROOT_DIVE_SHARE).min(ROOT_DIVE_MAX_S),
                            ),
                    )
                } else {
                    None
                },
                tm: &tm,
                highs_node,
                domain_pre: domain_pre.as_ref(),
            };
            let outs: Vec<NodeOutput> = {
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    // Small batches don't amortize task-spawn overhead; solve those
                    // serially. PAR_MIN_BATCH is conservative — the bench tunes it.
                    const PAR_MIN_BATCH: usize = 4;
                    // And only where rayon can actually build its pool: that build
                    // panics rather than erroring on a threadless platform, which
                    // no caller can catch (see `crate::parallel`).
                    if batch.node_ids.len() >= PAR_MIN_BATCH && crate::parallel::threads_available()
                    {
                        let sink = crate::work::current();
                        (0..batch.node_ids.len())
                            .into_par_iter()
                            .map(|k| {
                                let _w = crate::work::Scope::enter(sink.clone());
                                solve_node(
                                    batch.node_ids[k],
                                    &batch.lb[k],
                                    &batch.ub[k],
                                    &ctx,
                                    dive_batch && k == 0,
                                    gmi_slots[k],
                                )
                            })
                            .collect()
                    } else {
                        (0..batch.node_ids.len())
                            .map(|k| {
                                solve_node(
                                    batch.node_ids[k],
                                    &batch.lb[k],
                                    &batch.ub[k],
                                    &ctx,
                                    dive_batch && k == 0,
                                    gmi_slots[k],
                                )
                            })
                            .collect()
                    }
                }
                #[cfg(not(feature = "parallel"))]
                {
                    (0..batch.node_ids.len())
                        .map(|k| {
                            solve_node(
                                batch.node_ids[k],
                                &batch.lb[k],
                                &batch.ub[k],
                                &ctx,
                                dive_batch && k == 0,
                                gmi_slots[k],
                            )
                        })
                        .collect()
                }
            };
            // Stage 1d-2 gate: the HiGHS-search evaluation on the same nodes (tests only).
            #[cfg(test)]
            highs_eval::diff::batch(&ctx, &batch.node_ids, &batch.lb, &batch.ub, &outs);
            #[cfg(test)]
            highs_branch::e2e::maybe_run(&ctx);
            // An unbounded relaxation is decided by the batched reduce below
            // (`hit_unbounded` -> `Unbounded`), never handed to the HiGHS search: with
            // an incumbent in hand, that search could close the gap against the
            // bound carried from this unbounded evaluation and report `Optimal`
            // (measured: `min -x0, x0 >= 0` integer, seeded by the pre-root
            // heuristics with x0 = 0, came back Optimal 0 instead of Unbounded).
            if highs_route && outs.iter().any(|o| o.unbounded) {
                highs_route = false;
            }
            if highs_route && batch.node_ids.len() == 1 {
                highs_route = false;
                let lim = highs_env::Limits {
                    max_nodes: opts.max_nodes.saturating_sub(tm.stats().total_nodes),
                    max_open_nodes: opts.max_open_nodes,
                    deadline,
                    gap_tol: opts.gap_tol,
                    rel_gap_max_abs: opts.rel_gap_max_abs,
                    abs_gap_tol: opts.abs_gap_tol,
                    heuristics: opts.heuristics,
                    strong_branch: opts.strong_branch,
                    stall_at: opts
                        .stall_time_s
                        .map(|st| t_start + std::time::Duration::from_secs_f64(st)),
                    stall_keeps_searching: !stall_stops(opts),
                    heur_effort: highs_env::heur_effort_enabled(),
                    max_stall_nodes: opts.max_stall_nodes,
                    max_leaves: opts.max_leaves,
                    max_work: opts.max_work,
                    work_size: m + n,
                    nodes_before: tm.stats().total_nodes,
                    submip: in_sub_mip(),
                    iters_before: lp_iters as i64,
                    root_solves,
                    node_iter_limit: highs_env::node_iter_limit_enabled(),
                };
                // The best verified point so far: the tree's, or the root
                // evaluation's heuristic candidate.
                let mut initial: Option<(Vec<f64>, f64)> = tm
                    .incumbent()
                    .filter(|(_, v)| *v < INFEAS_SENTINEL - 1.0)
                    .map(|(x, v)| (x.to_vec(), v));
                if let Some((x, v)) = &outs[0].incumbent {
                    if initial.as_ref().is_none_or(|(_, w)| v < w) {
                        initial = Some((x.clone(), *v));
                    }
                }
                // The root evaluation's bound (node-local cuts included), when
                // trusted; HiGHS does not separate the root node again either.
                let r0 = &outs[0].result;
                // Tests model a root node evaluation whose LP stopped: no bound from it.
                #[cfg(test)]
                let r0_untrusted = FORCE_ROOT_HANDOFF_UNTRUSTED.with(|f| f.get());
                #[cfg(not(test))]
                let r0_untrusted = false;
                let root_bound = if !r0_untrusted
                    && r0.lower_bound.is_finite()
                    && r0.lower_bound < INFEAS_SENTINEL - 1.0
                {
                    r0.lower_bound
                } else {
                    f64::NEG_INFINITY
                };
                // The tree's global bound already holds every proved root floor: the
                // root cut rounds' NS bounds (`seed_root_bound`) and the root node's own.
                // Without it a root node whose LP hit the deadline handed the search
                // `-inf`, and the result reported no bound although one was proved:
                // neos-3703351-marne at 20 s seeded 317,056.2104 (its optimum) at
                // 0.68 s and returned `bound None` (highs-mip-replacement-plan 8.29).
                let tree_bound = tm.stats().global_lower_bound;
                let root_bound = if tree_bound.is_finite() && tree_bound < INFEAS_SENTINEL - 1.0 {
                    root_bound.max(tree_bound)
                } else {
                    root_bound
                };
                // The batched search's sub-MIP heuristics (RENS without an incumbent,
                // RINS with one; the HiGHS RENS variant when its base exists), on the
                // same schedule: due every SUB_MIP_BATCH_STRIDE * 64 nodes, backing
                // off on failures, within the node budget. Called from the search's
                // `runHeuristics` slot with the installed node's LP point.
                let mut since_nodes = SUB_MIP_BATCH_STRIDE * 64;
                let mut last_nodes = 0usize;
                let mut sub_mip = |call: highs_env::HeurCall<'_>| {
                    let base = sub_mip_base.as_ref()?;
                    let (x, inc, nodes) = match call {
                        highs_env::HeurCall::StallRedive { inc: (ix, iv) } => {
                            return try_stall_redive(
                                base,
                                obj_const,
                                ns,
                                &heur_is_int,
                                ix,
                                iv,
                                opts,
                                deadline,
                                &mut sub_mip_spent,
                            );
                        }
                        highs_env::HeurCall::SubMip { x, inc, nodes } => (x, inc, nodes),
                    };
                    since_nodes += nodes.saturating_sub(last_nodes);
                    last_nodes = nodes;
                    let budget = sub_mip_node_budget(nodes, sub_mip_spent);
                    let stride =
                        sub_mip_backoff_stride(SUB_MIP_BATCH_STRIDE * 64, sub_mip_fail_streak);
                    if since_nodes < stride || budget == 0 || x.len() < ns {
                        return None;
                    }
                    since_nodes = 0;
                    let kind = if inc.is_some() {
                        SubMipKind::Rins
                    } else {
                        SubMipKind::Rens
                    };
                    let rens_now = kind == SubMipKind::Rens || !rens_root_done;
                    rens_root_done = true;
                    let rens_highs = rens_cut_base.as_ref().map(|cb| {
                        try_rens_highs(
                            cb,
                            base,
                            &rens_order,
                            obj_const,
                            ns,
                            &heur_is_int,
                            x,
                            rens_root_x.as_deref(),
                            if rens_now { None } else { inc },
                            rens_root_basis.as_ref(),
                            opts,
                            deadline,
                            nodes,
                        )
                    });
                    let found = rens_highs.unwrap_or_else(|| {
                        try_sub_mip(
                            kind,
                            base,
                            obj_const,
                            ns,
                            &heur_is_int,
                            x,
                            inc,
                            opts,
                            deadline,
                            budget,
                            &mut sub_mip_spent,
                        )
                    });
                    if found.is_some() {
                        sub_mip_fail_streak = 0;
                    } else {
                        sub_mip_fail_streak = sub_mip_fail_streak.saturating_add(1);
                    }
                    found
                };
                // The debugger continues on the search: the root batch's `IterStart` and
                // `AfterSelect` have fired above; the search reports from the root's
                // `AfterProcess` on, and fires `Terminated`.
                let dbg = hook.map(|h| {
                    highs_env::Debugger::new(
                        h,
                        t_start,
                        dbg_iter,
                        batch.node_ids[0].0 as u64,
                        (batch.lb[0].clone(), batch.ub[0].clone()),
                        (root_bound.is_finite() && r0.solution.len() >= ns)
                            .then(|| (root_bound, r0.solution[..ns].to_vec())),
                        dbg_last_inc,
                    )
                });
                let seed_pool = if highs_env::search_cut_lp_enabled() {
                    highs_sep
                        .as_ref()
                        .map(|h| h.export_cuts())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let cliques = if highs_env::clique_domain_enabled() {
                    highs_sep
                        .as_ref()
                        .and_then(|h| h.clique_table().map(|t| (t, h.root_probed())))
                        .map(|(t, rp)| (t, r0.solution[..ns.min(r0.solution.len())].to_vec(), rp))
                } else {
                    None
                };
                highs_outcome = highs_env::run(
                    &ctx,
                    &lim,
                    initial,
                    root_bound,
                    Some(&mut sub_mip),
                    dbg,
                    seed_pool,
                    milp_depth == 0,
                    cliques,
                    highs_sep
                        .as_mut()
                        .filter(|_| highs_env::search_sepa_enabled()),
                );
                if let Some(o) = &highs_outcome {
                    use crate::profile::{incr, incr_by, Ctr};
                    incr(Ctr::HighsMipSearchRuns);
                    incr_by(Ctr::HighsMipSearchNodes, o.nodes as u64);
                    incr_by(Ctr::HighsMipSearchBranched, o.branched as u64);
                    incr_by(Ctr::HighsMipSearchSbIters, o.sb_iters as u64);
                    incr_by(Ctr::HighsMipSearchCommits, o.commits as u64);
                    incr_by(Ctr::HighsMipSearchHeuristicHits, o.heuristic_hits as u64);
                    incr_by(Ctr::HighsMipSearchSepCalls, o.sep_calls as u64);
                    incr_by(Ctr::HighsMipSearchSepLifts, o.sep_lifts as u64);
                    incr_by(Ctr::HighsMipSearchSubMipHits, o.sub_mip_hits as u64);
                    incr_by(Ctr::PreIncScoreBranchings, o.preinc_branchings as u64);
                    incr_by(Ctr::HighsSearchCutRowsAdded, o.cut_rows_added as u64);
                    incr_by(Ctr::HighsSearchCutRowsDeleted, o.cut_rows_deleted as u64);
                    incr_by(Ctr::HighsSearchCutEpochs, o.cut_epochs as u64);
                    incr_by(Ctr::HighsSearchPoolSeeded, o.seeded_pool as u64);
                    incr_by(Ctr::HighsMipSearchEvaluations, o.eval.evaluations as u64);
                    incr_by(Ctr::HighsMipSearchLpInfeasible, o.eval.lp_infeasible as u64);
                    incr_by(
                        Ctr::HighsMipSearchDomainInfeasible,
                        o.eval.domain_infeasible as u64,
                    );
                    incr_by(
                        Ctr::HighsMipSearchBoundExceeding,
                        o.eval.bound_exceeding as u64,
                    );
                    incr_by(Ctr::HighsMipSearchConflicts, o.conflicts.0);
                    incr_by(Ctr::HighsMipSearchProofConflicts, o.conflicts.1);
                    incr_by(Ctr::HighsMipSearchGlobalConflictFixings, o.conflicts.2);
                    incr_by(Ctr::HighsMipSearchConflictCuts, o.conflict_cuts.0);
                    incr_by(Ctr::HighsMipSearchPropagatedPoolCuts, o.conflict_cuts.1);
                }
            }
            outs
        };

        if let Some(o) = highs_outcome.take() {
            return highs_search_result(
                o,
                c,
                ns,
                obj_const,
                opts,
                gap_certified,
                search_incomplete,
                lp_iters,
                root_cut_rows,
                milp_depth == 0,
            );
        }
        // --- sequential reduce: apply tree mutations in batch order ---
        let mut hit_unbounded = false;
        // D2 B1': global GMI cuts separated this batch, and pool cuts the batch used.
        let mut batch_new_gmi: Vec<GomoryCut> = Vec::new();
        let mut batch_used_gmi: Vec<usize> = Vec::new();
        // D2 W1: best HiGHS score of each violated pool cut over the batch's nodes.
        let mut batch_cut_score: HashMap<usize, f64> = HashMap::new();
        // DISCOPT_MILP_CUT_LP_READMIT: the same, for relaxed folded rows (index into
        // `cut_lp_relaxed_idx`).
        let mut batch_relaxed_score: HashMap<usize, f64> = HashMap::new();
        for (k, mut out) in outputs.into_iter().enumerate() {
            let id = batch.node_ids[k];
            lp_iters += out.iters;
            improve_dive_iters += out.dive_iters;
            for (&c, &sc) in out.gmi_used.iter().zip(out.gmi_scores.iter()) {
                let e = batch_cut_score.entry(c).or_insert(sc);
                if sc > *e {
                    *e = sc;
                }
            }
            for (&c, &sc) in out.relaxed_used.iter().zip(out.relaxed_scores.iter()) {
                let e = batch_relaxed_score.entry(c).or_insert(sc);
                if sc > *e {
                    *e = sc;
                }
            }
            batch_new_gmi.append(&mut out.gmi_new);
            batch_used_gmi.append(&mut out.gmi_used);
            if out.deferred
                && opts.extend_no_incumbent_s.is_some()
                && !extended
                && !tm
                    .incumbent()
                    .is_some_and(|(_, v)| v < INFEAS_SENTINEL - 1.0)
            {
                // The deadline may still move (`extend_no_incumbent_s`): put the node back
                // open with its parent-inherited bound instead of dropping it. Sound
                // either way: an open node keeps a valid bound, and a search that then
                // stops is a limit status, never a certificate.
                tm.requeue_node(id);
                continue;
            }
            if out.deferred {
                // Deadline hit before this node's LP solve. Skip it entirely: do
                // not import a result, so the node keeps its parent-inherited
                // bound. This is a search TRUNCATION (unlike a node-LP failure,
                // which stays certifiable — see below), so the gap is not
                // certified; the loop-top deadline check breaks the search on
                // the next iteration.
                //
                // C-2: the node was popped off the heap by `export_batch` and is
                // now stuck `Evaluated`, so `open_count()` no longer sees it. If
                // the rest of this final batch fathoms rigorously and no incumbent
                // exists, `is_finished()` would read `true` and the driver would
                // return `Infeasible` — a false certificate, since this node's
                // subtree was never searched. Record that the search was cut short
                // so the no-incumbent status resolves to a limit status instead.
                gap_certified = false;
                search_incomplete = true;
                // #2239: the loop-top clock check normally records this on the next
                // iteration; a batch that drains the tree otherwise ends with no
                // reason although the deadline cut it short.
                if stop == MilpStop::None {
                    stop = MilpStop::Time;
                }
                continue;
            }
            if out.unbounded {
                hit_unbounded = true;
                break;
            }
            // An iter-limit/numerical node LP exit does NOT decertify the gap
            // (#598). Such a node is handed back with a raw -inf bound and an
            // untrusted midpoint solution; the tree keeps it SOUND end to end:
            // `import_results` floors the -inf at the node's parent-inherited
            // bound (valid over the child box), and `process_evaluated` only
            // ever (a) prunes it against the incumbent using that valid bound,
            // (b) branches it — its children re-solve fresh LPs, so the subtree
            // stays searched and its bounds stay in the frontier minimum — or
            // (c) when no branch direction remains, fathoms it into the
            // tree's permanent `unresolved_floor`, which participates in
            // `tm.gap()`. Every removal is therefore proof-backed or floored,
            // so a closed gap is a rigorous certificate even after node-LP
            // failures; withholding `Optimal` here was pure over-conservatism.
            if let Some(basis) = out.basis {
                // D2 W1: age every folded row on this node's LP solve, in batch order:
                // reset when active (nonbasic with a nonzero dual), +1 otherwise. HiGHS
                // ages per LP solve the same way (`HighsLpRelaxation.cpp:660-673`).
                // The rows folded at the end of the previous batch are exactly
                // `cut_lp_rows` here (nothing is folded mid-batch).
                if out.cut_lp_active.len() == cut_lp_rows.len() {
                    for (r, &act) in cut_lp_rows.iter_mut().zip(&out.cut_lp_active) {
                        if act {
                            r.age = 0;
                        } else {
                            r.age = r.age.saturating_add(1);
                        }
                    }
                }
                if !cut_lp_rows.is_empty() {
                    let basic = cut_lp_rows
                        .iter()
                        .filter(|r| basis.col_status.get(r.col).is_none_or(|&st| st == BASIC))
                        .count();
                    crate::profile::incr_by(
                        crate::profile::Ctr::NodeGmiFoldRowsSeen,
                        cut_lp_rows.len() as u64,
                    );
                    crate::profile::incr_by(
                        crate::profile::Ctr::NodeGmiFoldRowsBasic,
                        basic as u64,
                    );
                }
                tm.set_node_basis(id, Some(basis));
            }
            if let Some((cand, cobj)) = out.incumbent {
                // A heuristic candidate is an integer-feasible point, so it goes
                // through the separator on the same terms as a node's own
                // integral relaxation. Nothing to re-queue here: the candidate is
                // not this node's LP solution, so vetoing it leaves the node's
                // own result (fractional, or handled below) untouched.
                let accept = match lazy {
                    None => true,
                    Some(h) => {
                        lazy_calls += 1;
                        match h.separate(&cand) {
                            MilpLazyVerdict::Accept => true,
                            MilpLazyVerdict::Reject(cuts) => {
                                let _ = stage_lazy_cuts!(cuts);
                                offer_lazy_candidate!(h);
                                false
                            }
                            MilpLazyVerdict::Failed => {
                                lazy_failed = true;
                                false
                            }
                        }
                    }
                };
                if accept {
                    tm.inject_incumbent(cand, cobj);
                }
            }
            if let Some(v) = out.branch_hint {
                tm.set_branch_hint(id, v);
            }
            // Feed this node's strong-branch probes into the shared pseudocosts,
            // in batch order, so the reliability mechanism graduates those
            // variables and stops re-probing them at later nodes. Selection-only:
            // never affects a bound, so determinism and soundness hold.
            if !out.sb_observations.is_empty() {
                tm.record_sb_observations(&out.sb_observations);
            }
            strong_probe_lps += out.sb_probes;
            // highs-parity P4.5 entry (counters only): how many free integer columns
            // the ROOT node's FBBT + reduced-cost fixing pins, against the root box.
            if !root_fix_counted {
                root_fix_counted = true;
                if crate::profile::enabled() {
                    let mut free = 0u64;
                    let mut fixed = 0u64;
                    for j in 0..ns {
                        if is_int_full[j] && u_w[j] - l_w[j] > 0.5 {
                            free += 1;
                            if let Some((tl, tu)) = out.tightened.as_ref() {
                                if tu[j] - tl[j] < 0.5 {
                                    fixed += 1;
                                }
                            }
                        }
                    }
                    crate::profile::incr_by(crate::profile::Ctr::RootIntFree, free);
                    crate::profile::incr_by(crate::profile::Ctr::RootIntFixed, fixed);
                }
            }
            // Store node-propagation tightened bounds so children inherit them.
            if let Some((tl, tu)) = out.tightened {
                tm.set_node_bounds(id, tl, tu);
            }
            // Dedup this node's cuts against the shared pool *in order*, with the
            // same room check the serial path applied, so the pool is identical.
            if !out.found_cuts.is_empty() && pool_sigs.len() < node_cut_cap {
                let fresh = dedup_new_cuts(out.found_cuts, &mut pool_sigs, node_cut_cap);
                crate::profile::incr_by(crate::profile::Ctr::NodeCutsFolded, fresh.len() as u64);
                pending_cuts.extend(fresh);
            }
            // Lazy separation of this node's OWN relaxation solution. The point
            // has to be screened here, before `import_results`, because
            // `process_evaluated` fathoms an integer-feasible node and promotes
            // its solution to the incumbent in one step — after that the point
            // is already the answer.
            //
            // The predicate must match the one `process_evaluated` uses
            // (`result.is_feasible || is_integer_feasible(solution)`), or a point
            // it treats as integral would slip past unseparated.
            // UNCHANGED from the pre-#1141 lazy predicate — it must keep matching
            // the one `process_evaluated` uses (`result.is_feasible ||
            // is_integer_feasible(solution)`), or a point that path treats as
            // integral would slip past unseparated.
            // `INFEAS_SENTINEL` is a FINITE 1e30, so `is_finite()` alone admits an
            // INFEASIBLE node -- and such a node carries a placeholder solution
            // vector of zeros, which `solution_is_integral` then happily accepts.
            // The lazy separator was therefore called on infeasible nodes with a
            // meaningless point, returned a (valid but useless) cut for it, and the
            // node was re-queued... against a matrix the point still violates,
            // because the point was never a solution of it. Measured on MINLPLib
            // `tls2` (#1141 item 4): ONE distinct assignment re-proposed 1386 times,
            // the returned point violating 31 of the 35 cut rows already in its own
            // matrix, until `LAZY_REQUEUE_CAP` exhausted -- which drops
            // `gap_certified` and marks the search incomplete. That is why the
            // in-house master could not certify instances the HiGHS master closes in
            // 13 subproblems, and it cost `tls2` its incumbent entirely.
            //
            // Same test the fractional hook already applies (`node_result_usable`);
            // it was added there in this issue and the lazy path was left alone,
            // which is the bug.
            let node_usable = out.result.lower_bound.is_finite()
                && out.result.lower_bound < INFEAS_SENTINEL - 1.0;
            let integral = node_usable
                && (out.result.is_feasible || solution_is_integral(&out.result.solution, &is_int));
            // The fractional separator's own admission test is stricter, and only
            // it: `INFEAS_SENTINEL` (1e30) is a FINITE number meaning "this node's
            // LP was infeasible or excluded", carried with a placeholder solution.
            // Firing on that placeholder is sound (a convex tangent is valid wherever
            // it is taken) but pure waste, and it would re-queue a node the tree is
            // about to fathom — invisible until an incumbent exists to make the prune
            // test below catch it.
            let node_result_usable = out.result.lower_bound.is_finite()
                && out.result.lower_bound < INFEAS_SENTINEL - 1.0;
            // Fractional separation (#1141). Only at a point the integral branch
            // below will not handle, and only while this node has separation
            // rounds left. A node whose own bound already meets the incumbent is
            // about to be pruned, so separating there buys nothing.
            if let Some(h) = node {
                let prunable = tm
                    .incumbent()
                    .map(|(_, v)| out.result.lower_bound >= v)
                    .unwrap_or(false);
                let rounds = node_rounds.get(&id).copied().unwrap_or(0);
                if node_result_usable
                    && !integral
                    && !prunable
                    && (rounds as usize) < opts.node_hook_rounds
                    && node_cuts_added < opts.node_hook_cut_cap
                {
                    node_calls += 1;
                    match h.separate_node(&out.result.solution) {
                        MilpNodeVerdict::None => {}
                        MilpNodeVerdict::Cuts(cuts) => {
                            let fresh = stage_node_cuts!(cuts);
                            if fresh > 0 {
                                // Re-open the node so it re-solves against the
                                // tightened matrix (the rows fold in at this
                                // batch's boundary). Its stored basis was saved
                                // above, so the re-solve warm-starts through the
                                // dual simplex once the cut rows are appended.
                                //
                                // Discarding this evaluation costs nothing in
                                // soundness: the node keeps its parent-inherited
                                // bound, which is valid over its box, and the
                                // re-solve can only sharpen it.
                                node_rounds.insert(id, rounds + 1);
                                // Keep the bound this evaluation proved before
                                // re-opening. `requeue_node` alone would leave
                                // the node on its parent-inherited bound, and the
                                // frontier minimum is what the driver reports as
                                // the dual bound — so discarding a valid, tighter
                                // node bound shows up directly as a weaker
                                // certificate at the time limit (`clay0303hfsg`:
                                // 1700.0 -> 3.98e-12). Sound: the node's LP
                                // optimum over its own box is a valid lower bound
                                // for that box, and the cuts just staged can only
                                // tighten it further.
                                tm.raise_node_bound(id, out.result.lower_bound);
                                tm.requeue_node(id);
                                continue;
                            }
                            // Every row was already in the relaxation, so a
                            // re-solve would return this same point. Import the
                            // result and let the node branch.
                        }
                        MilpNodeVerdict::Failed => {
                            node_failed = true;
                        }
                    }
                }
            }
            if let Some(h) = lazy {
                if integral {
                    lazy_calls += 1;
                    // #1561: the separator judges the vertex's INTEGRAL REALISATION
                    // (integers rounded), as every exit gate does. A raw vertex
                    // within `INT_TOL` of integral can satisfy a nonlinear row its
                    // realisation violates (`v0^2+v1^2+s <= 32-8e-6` at
                    // v = (3.9999995, 4)).
                    let realised: Vec<f64> = out
                        .result
                        .solution
                        .iter()
                        .enumerate()
                        .map(|(j, &v)| {
                            if is_int.get(j).copied().unwrap_or(false) {
                                v.round()
                            } else {
                                v
                            }
                        })
                        .collect();
                    // The integer column furthest from its rounding, if the vertex
                    // is not exactly integral.
                    let off = (0..out.result.solution.len().min(is_int.len()))
                        .filter(|&j| is_int[j])
                        .map(|j| {
                            (
                                j,
                                (out.result.solution[j] - out.result.solution[j].round()).abs(),
                            )
                        })
                        .filter(|&(_, d)| d > 0.0)
                        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
                    match h.separate(&realised) {
                        MilpLazyVerdict::Accept => {}
                        MilpLazyVerdict::Reject(cuts)
                            if off.is_some() && lazy_requeues.get(&id).is_some_and(|&k| k >= 1) =>
                        {
                            // The realisation is vetoed AGAIN after a re-solve against
                            // the previous veto's rows, and only the integrality
                            // tolerance admits this vertex: the new rows cut it off by
                            // less than the LP tolerance, so re-solving would loop to
                            // `LAZY_REQUEUE_CAP`. Branch on the column whose rounding
                            // was assumed (`x <= floor(v)` / `x >= floor(v)+1`, a valid
                            // cover of an integer column). The first veto still
                            // re-solves (below): on most models the rows move the
                            // vertex and the re-solve's bound is the sharper one
                            // (`test_1658` perspective portfolio: branching on the
                            // first veto left the master at a 0.7 % gap). The node keeps
                            // its own LP bound, valid over its box; the cuts are staged.
                            let _ = stage_lazy_cuts!(cuts);
                            offer_lazy_candidate!(h);
                            let (j, _) = off.expect("guarded");
                            crate::profile::incr(crate::profile::Ctr::LazyNearIntegralBranch);
                            out.result.is_feasible = false;
                            out.point_value = f64::NAN;
                            tm.set_branch_hint(id, j);
                        }
                        MilpLazyVerdict::Reject(cuts) => {
                            let _ = stage_lazy_cuts!(cuts);
                            offer_lazy_candidate!(h);
                            let seen = lazy_requeues.entry(id).or_insert(0);
                            *seen += 1;
                            if *seen <= LAZY_REQUEUE_CAP {
                                lazy_requeue_events += 1;
                                // Re-open the node instead of importing a result.
                                // The cuts fold in at this batch's boundary, so
                                // the re-solve runs against a matrix that
                                // excludes the vetoed point. The node keeps its
                                // parent-inherited bound meanwhile — valid, just
                                // not sharpened by this evaluation.
                                // The node's optimal basis was already
                                // stored above, so the re-solve warm-starts from
                                // it through the dual simplex once the new cut
                                // rows are appended (`extend_basis`).
                                tm.requeue_node(id);
                                continue;
                            }
                            // Cap exhausted: a separator that keeps vetoing
                            // without making progress. Fall back to the sentinel
                            // (the node is excluded) — which is a NON-RIGOROUS
                            // fathom, so certification is dropped: this run may
                            // report `Feasible`, never a false `Optimal`.
                            out.result.lower_bound = INFEAS_SENTINEL;
                            out.result.is_feasible = false;
                            out.point_value = f64::NAN;
                            gap_certified = false;
                            search_incomplete = true;
                        }
                        MilpLazyVerdict::Failed => {
                            lazy_failed = true;
                        }
                    }
                }
            }
            // External node bound (`MilpBoundHook`): max-combined into the node's
            // real LP bound; never consulted for a sentinel, an integral node, or a
            // failed solve. Sequential, in batch order, so the search is deterministic.
            if let Some(h) = opts.bound_hook.as_ref() {
                let lb0 = out.result.lower_bound;
                if batch_index % opts.bound_hook_every.max(1) == 0
                    && !out.result.is_feasible
                    && lb0.is_finite()
                    && lb0 < INFEAS_SENTINEL
                {
                    bound_hook_calls += 1;
                    if let Some(v) = h.node_bound(&batch.lb[k], &batch.ub[k]) {
                        if v.is_finite() && v < INFEAS_SENTINEL && v > lb0 {
                            out.result.lower_bound = v;
                            bound_hook_raised += 1;
                        }
                    }
                }
            }
            point_values.push(out.point_value);
            results.push(out.result);
        }
        if lazy_failed || node_failed {
            // A separator that raised leaves constraints unenforced; continuing
            // would report a result built against a model the caller did not
            // ask for. Stop, uncertified (CLAUDE.md §7).
            gap_certified = false;
            search_incomplete = true;
            stop = MilpStop::HookFailed;
            tm.import_results_with_point_values(&results, &point_values)
                .expect("one point value per node result");
            tm.process_evaluated();
            break 'search;
        }
        if hit_unbounded {
            unbounded = true;
            break 'search;
        }
        tm.import_results_with_point_values(&results, &point_values)
            .expect("one point value per node result");
        tm.process_evaluated();
        if dive_on {
            // Continue each plunge into its node's preferred child, in batch order.
            let len_of: HashMap<NodeId, usize> = batch
                .node_ids
                .iter()
                .copied()
                .zip(slot_plunge_len.iter().copied())
                .collect();
            plunge_next.clear();
            plunge_len.clear();
            for (parent, child) in tm.take_plunge_children() {
                let Some(&l) = len_of.get(&parent) else {
                    continue;
                };
                if l + 1 < PLUNGE_LIMIT {
                    plunge_next.push(child);
                    plunge_len.insert(child, l + 1);
                }
            }
        }
        // D2 B1': update the global GMI pool, in batch order (deterministic): reset the
        // age of every cut a node used, age the rest, admit the new cuts (deduplicated),
        // then drop cuts past the age limit and the oldest beyond the cap.
        // Gap plan §12.31-12.32: under the sequential search the pool, its ageing and
        // the fold into the shared LP are maintained only after a batch in which some
        // slot started a plunge (node separation runs only there), so the LP stays fixed
        // while every slot is mid-dive, as in HiGHS (pool cuts enter its LP only in
        // `separate` at the node from the queue).
        if node_gmi_on && (!search_on || n_plunge_cont < batch.node_ids.len()) {
            for a in gmi_pool_age.iter_mut() {
                *a = a.saturating_add(1);
            }
            for k in batch_used_gmi {
                if let Some(a) = gmi_pool_age.get_mut(k) {
                    *a = 0;
                }
            }
            for cut in batch_new_gmi {
                if cut_lp_on {
                    // HiGHS length cap (`HighsCutGeneration.cpp:974`).
                    let nz = cut.coeffs.iter().filter(|v| **v != 0.0).count();
                    if nz > cut_lp_max_len {
                        crate::profile::incr(crate::profile::Ctr::CutLpLenRejected);
                        continue;
                    }
                }
                if gmi_pool_sigs.insert(cut_signature(&cut)) {
                    gmi_pool.push(cut);
                    gmi_pool_age.push(if cut_lp_on {
                        NODE_GMI_POOL_AGE - CUT_LP_POOL_NEW_AGE_HEADROOM
                    } else {
                        0
                    });
                    crate::profile::incr(crate::profile::Ctr::NodeGmiPoolAdded);
                }
            }
            // D2 W1: select this batch's violated pool cuts for the shared LP. They
            // leave the pool (their signature stays, so a re-separated copy is not
            // re-admitted while the row is in the LP).
            let mut fold = vec![false; gmi_pool.len()];
            if cut_lp_on && (!batch_cut_score.is_empty() || !batch_relaxed_score.is_empty()) {
                // Relaxed rows compete with pool cuts in one selection, indexed after
                // the pool, as HiGHS's removed LP cuts compete in its pool.
                let np = gmi_pool.len();
                let mut cands: Vec<(f64, usize)> =
                    batch_cut_score.iter().map(|(&k, &sc)| (sc, k)).collect();
                cands.extend(batch_relaxed_score.iter().map(|(&i, &sc)| (sc, np + i)));
                cands.sort_by_key(|&(_, k)| k);
                let extra: Vec<&GomoryCut> = cut_lp_relaxed_idx
                    .iter()
                    .map(|&i| &cut_lp_rows[i].cut)
                    .collect();
                let sel = cut_lp_select(
                    cands,
                    &gmi_pool,
                    &extra,
                    &mut cut_lp_best_score,
                    &mut cut_lp_min_factor,
                );
                let mut readmit: Vec<usize> = Vec::new();
                for k in sel {
                    if k < np {
                        fold[k] = true;
                    } else {
                        readmit.push(cut_lp_relaxed_idx[k - np]);
                    }
                }
                // Re-admit in place: the slack back to its fold bounds `[0, inf)`, age 0.
                // A stored basis had the freed slack nonbasic at 0 (the two-sided
                // encoding); it is re-labelled at its lower bound 0, so every stored
                // basis keeps its primal point.
                if !readmit.is_empty() {
                    let cols: HashSet<usize> =
                        readmit.iter().map(|&i| cut_lp_rows[i].col).collect();
                    for &i in &readmit {
                        let r = &mut cut_lp_rows[i];
                        l_w[r.col] = 0.0;
                        u_w[r.col] = INF;
                        r.relaxed = false;
                        r.age = 0;
                    }
                    slack_l = l_w[ns..].to_vec();
                    slack_u = u_w[ns..].to_vec();
                    tm.map_bases(|b| {
                        let mut nb = b.clone();
                        for &c in &cols {
                            if let Some(st) = nb.col_status.get_mut(c) {
                                if *st != BASIC {
                                    *st = AT_LOWER;
                                }
                            }
                        }
                        Some(nb)
                    });
                    crate::profile::incr_by(
                        crate::profile::Ctr::CutLpReadmitted,
                        readmit.len() as u64,
                    );
                }
            }
            let over = gmi_pool.len().saturating_sub(NODE_GMI_POOL_CAP);
            let mut order: Vec<usize> = (0..gmi_pool.len()).collect();
            order.sort_by_key(|&k| std::cmp::Reverse(gmi_pool_age[k]));
            let mut drop = vec![false; gmi_pool.len()];
            for (rank, &k) in order.iter().enumerate() {
                if fold[k] {
                    continue;
                }
                if gmi_pool_age[k] > NODE_GMI_POOL_AGE || rank < over {
                    drop[k] = true;
                }
            }
            if drop.iter().any(|&d| d) || fold.iter().any(|&f| f) {
                let mut keep_pool = Vec::with_capacity(gmi_pool.len());
                let mut keep_age = Vec::with_capacity(gmi_pool.len());
                for (k, mut cut) in gmi_pool.drain(..).enumerate() {
                    if fold[k] {
                        cut.coeffs.resize(n_w, 0.0);
                        cut_lp_fold.push(cut);
                    } else if drop[k] {
                        gmi_pool_sigs.remove(&cut_signature(&cut));
                        crate::profile::incr(crate::profile::Ctr::NodeGmiPoolDropped);
                    } else {
                        keep_pool.push(cut);
                        keep_age.push(gmi_pool_age[k]);
                    }
                }
                gmi_pool = keep_pool;
                gmi_pool_age = keep_age;
            }
        }

        // --- D2 sub-MIP (`DISCOPT_MILP_SUBMIP`): one attempt at the batch boundary ---
        // In the sequential reduce, so it is deterministic. RENS while the tree holds no
        // incumbent, RINS once it does; the candidate is the batch's best-bound
        // fractional node.
        // D2 W2 (`DISCOPT_MILP_RAND_ROUND`): HiGHS randomized rounding on the batch's
        // best-bound fractional node, every batch while there is no incumbent.
        if let (Some(base), Some(locks)) = (sub_mip_base.as_ref(), rr_locks.as_ref()) {
            let no_inc = tm
                .incumbent()
                .is_none_or(|(_, v)| v >= INFEAS_SENTINEL - 1.0);
            if no_inc {
                let cand = results
                    .iter()
                    .filter(|r| {
                        !r.is_feasible
                            && r.lower_bound < INFEAS_SENTINEL - 1.0
                            && r.solution.len() >= ns
                    })
                    .min_by(|a, b| a.lower_bound.total_cmp(&b.lower_bound));
                if let Some(r) = cand {
                    if let Some((x, v)) = try_randomized_rounding(
                        base,
                        locks,
                        obj_const,
                        ns,
                        &heur_is_int,
                        &r.solution,
                        batch_index as u64,
                        opts,
                        deadline,
                    ) {
                        tm.inject_incumbent(x, v);
                    }
                }
            }
        }
        // Gap plan P1 (`DISCOPT_MILP_RUN1_CONTINUE`): at the first batch boundary past
        // the #291 stall slice with an incumbent in hand, the root re-solve that run 2
        // used to supply -- once, primal only. See [`try_stall_redive`].
        if let (Some(st), Some(base)) = (opts.stall_time_s, sub_mip_base.as_ref()) {
            if !stall_redive_done && t_start.elapsed().as_secs_f64() >= st {
                let inc = tm.incumbent().and_then(|(x, v)| {
                    (v < INFEAS_SENTINEL - 1.0 && x.len() >= ns).then(|| (x.to_vec(), v))
                });
                if let Some((ix, iv)) = inc {
                    stall_redive_done = true;
                    if let Some((sx, sobj)) = try_stall_redive(
                        base,
                        obj_const,
                        ns,
                        &heur_is_int,
                        &ix,
                        iv,
                        opts,
                        deadline,
                        &mut sub_mip_spent,
                    ) {
                        tm.inject_incumbent(sx, sobj);
                    }
                }
            }
        }
        if let Some(base) = sub_mip_base.as_ref() {
            let budget = sub_mip_node_budget(tm.stats().total_nodes, sub_mip_spent);
            // Under dives the stride counts nodes (16 batches of 64), so the sub-MIP
            // effort does not grow as the dive batch shrinks (gap plan §12.29).
            let (step, base_stride) = if dive_on {
                (results.len(), SUB_MIP_BATCH_STRIDE * 64)
            } else {
                (1, SUB_MIP_BATCH_STRIDE)
            };
            sub_mip_since += step;
            let due = sub_mip_since >= sub_mip_backoff_stride(base_stride, sub_mip_fail_streak);
            if due && budget > 0 {
                let inc = tm.incumbent().and_then(|(x, v)| {
                    (v < INFEAS_SENTINEL - 1.0 && x.len() >= ns).then(|| (x.to_vec(), v))
                });
                let cand = results
                    .iter()
                    .filter(|r| {
                        !r.is_feasible
                            && r.lower_bound < INFEAS_SENTINEL - 1.0
                            && r.solution.len() >= ns
                    })
                    .min_by(|a, b| a.lower_bound.total_cmp(&b.lower_bound));
                if let Some(r) = cand {
                    sub_mip_since = 0;
                    let kind = if inc.is_some() {
                        SubMipKind::Rins
                    } else {
                        SubMipKind::Rens
                    };
                    // HiGHS runs RENS once at the end of the root whatever the incumbent
                    // (`HighsMipSolverData.cpp:2398`), RENS in the tree only without one.
                    let rens_now = kind == SubMipKind::Rens || !rens_root_done;
                    rens_root_done = true;
                    let rens_highs = rens_cut_base.as_ref().map(|cb| {
                        try_rens_highs(
                            cb,
                            base,
                            &rens_order,
                            obj_const,
                            ns,
                            &heur_is_int,
                            &r.solution,
                            rens_root_x.as_deref(),
                            if rens_now {
                                None
                            } else {
                                inc.as_ref().map(|(x, v)| (x.as_slice(), *v))
                            },
                            rens_root_basis.as_ref(),
                            opts,
                            deadline,
                            tm.stats().total_nodes,
                        )
                    });
                    match rens_highs.unwrap_or_else(|| {
                        try_sub_mip(
                            kind,
                            base,
                            obj_const,
                            ns,
                            &heur_is_int,
                            &r.solution,
                            inc.as_ref().map(|(x, v)| (x.as_slice(), *v)),
                            opts,
                            deadline,
                            budget,
                            &mut sub_mip_spent,
                        )
                    }) {
                        Some((sx, sobj)) => {
                            tm.inject_incumbent(sx, sobj);
                            sub_mip_fail_streak = 0;
                        }
                        None => {
                            sub_mip_fail_streak = sub_mip_fail_streak.saturating_add(1);
                        }
                    }
                }
            }
        }

        // Interactive debugger: post prune/branch/fathom, plus the new-incumbent
        // event on a strict improvement (from any source this batch).
        if let Some(v) = tm.incumbent().map(|(_, v)| v) {
            if v < dbg_last_inc - 1e-9 {
                dbg_last_inc = v;
                if fire_dbg!(MilpCheckpoint::IncumbentFound) {
                    gap_certified = false;
                    search_incomplete = true;
                    stop = MilpStop::Interrupted;
                    break 'search;
                }
            }
        }
        let (dbg_lineage, dbg_created) = if hook.is_some() {
            let created: Vec<NodeId> = tm.last_created().map(NodeId).collect();
            (
                batch_lineage(&tm, &batch.node_ids),
                batch_lineage(&tm, &created),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        // The batch's best relaxation (hook only): the node with the lowest finite LP
        // bound that is not a sentinel, and its structural point.
        let dbg_best: Option<(f64, &[f64])> = if hook.is_some() {
            results
                .iter()
                .filter(|r| {
                    r.lower_bound.is_finite()
                        && r.lower_bound < INFEAS_SENTINEL - 1.0
                        && !r.certified_infeasible
                        && r.solution.len() >= ns
                })
                .min_by(|a, b| a.lower_bound.total_cmp(&b.lower_bound))
                .map(|r| (r.lower_bound, &r.solution[..ns]))
        } else {
            None
        };
        if fire_dbg!(
            MilpCheckpoint::AfterProcess,
            Some(&dbg_lineage),
            Some(&dbg_created),
            dbg_best.map(|(b, _)| b),
            dbg_best.map(|(_, x)| x)
        ) {
            // #2223: a hook stop is a limit, never an emptiness proof.
            gap_certified = false;
            search_incomplete = true;
            stop = MilpStop::Interrupted;
            break 'search;
        }
        dbg_iter += 1;

        // Lazy cuts join the fold unconditionally — after the node-cut dedup
        // above and outside the `node_cut_cap` budget, because dropping one
        // would leave the vetoed point in the relaxation and the node would be
        // re-queued forever against a matrix that never changed.
        if !lazy_pending.is_empty() {
            pending_cuts.append(&mut lazy_pending);
        }
        // Fractional-separator rows join the same fold. They are already capped
        // by `node_hook_cut_cap` at staging time, so they do not go through the
        // node-cut pool budget a second time.
        if !node_pending.is_empty() {
            pending_cuts.append(&mut node_pending);
        }
        // D2 W1: append the newly selected pool cuts (tracked so they can be aged and
        // deleted).
        if !cut_lp_fold.is_empty() {
            let base = pending_cuts.len();
            for (i, cut) in cut_lp_fold.iter().enumerate() {
                cut_lp_rows.push(CutLpRow {
                    row: m_w + base + i,
                    col: n_w + base + i,
                    age: 0,
                    cut: cut.clone(),
                    relaxed: false,
                });
            }
            crate::profile::incr_by(crate::profile::Ctr::CutLpFolded, cut_lp_fold.len() as u64);
            pending_cuts.append(&mut cut_lp_fold);
        }

        // Fold this batch's newly-found global cuts into the shared matrix.
        // Stored node bases are extended lazily on their next solve, so children
        // warm-start through the dual simplex from the cut-augmented basis.
        if !pending_cuts.is_empty() {
            let (nw_csc, nm, nn) = augment_csc_with_cuts(
                &csc_w,
                &mut b_w,
                &mut c_w,
                &mut l_w,
                &mut u_w,
                &mut is_int_full,
                m_w,
                n_w,
                &pending_cuts,
            );
            csc_w = nw_csc;
            lp_version += 1;
            m_w = nm;
            n_w = nn;
            slack_l = l_w[ns..].to_vec();
            slack_u = u_w[ns..].to_vec();
        }

        // D2 W1: every CUT_LP_DELETE_EVERY batches, delete folded rows whose slack has
        // been basic for more than CUT_LP_AGE_LIMIT node solves and is basic in every
        // stored frontier basis; they go back to the pool. A row whose slack column is
        // used by a matrix row that is not a folded cut is kept (that row could not be
        // rewritten); folded rows that use it are rewritten by substitution.
        cut_lp_epoch += 1;
        let delete_due = if search_on {
            n_plunge_cont < batch.node_ids.len()
        } else {
            cut_lp_epoch % CUT_LP_DELETE_EVERY == 0
        };
        if cut_lp_on && delete_due && !cut_lp_rows.is_empty() {
            let managed: HashSet<usize> = cut_lp_rows.iter().map(|r| r.row).collect();
            let mut del: Vec<usize> = Vec::new();
            let mut relaxed_any = false;
            for (i, r) in cut_lp_rows.iter_mut().enumerate() {
                if r.age <= CUT_LP_AGE_LIMIT {
                    continue;
                }
                let (rows, _) = csc_w.col(r.col);
                if rows.iter().any(|q| !managed.contains(q)) {
                    crate::profile::incr(crate::profile::Ctr::CutLpDeleteBlockedRow);
                    continue;
                }
                let basic_everywhere = tm
                    .frontier_bases()
                    .all(|b| b.col_status.get(r.col).is_none_or(|&st| st == BASIC));
                if basic_everywhere {
                    del.push(i);
                } else if !r.relaxed {
                    // Lazy deletion: free the slack so the row stops binding; every
                    // stored basis stays a basis of the LP (a free nonbasic column is
                    // the engines' two-sided encoding). Dropping a constraint only
                    // relaxes the LP, so every node bound stays valid.
                    let col = r.col;
                    l_w[col] = -INF;
                    u_w[col] = INF;
                    r.relaxed = true;
                    relaxed_any = true;
                    crate::profile::incr(crate::profile::Ctr::CutLpRelaxed);
                } else {
                    crate::profile::incr(crate::profile::Ctr::CutLpDeleteBlocked);
                }
            }
            if relaxed_any {
                slack_l = l_w[ns..].to_vec();
                slack_u = u_w[ns..].to_vec();
            }
            if !del.is_empty() {
                crate::profile::incr_by(crate::profile::Ctr::CutLpDeleted, del.len() as u64);
                let del_set: HashSet<usize> = del.iter().copied().collect();
                let mut gone: Vec<CutLpRow> = Vec::new();
                let mut kept: Vec<CutLpRow> = Vec::new();
                for (i, r) in cut_lp_rows.drain(..).enumerate() {
                    if del_set.contains(&i) {
                        gone.push(r);
                    } else {
                        kept.push(r);
                    }
                }
                let d = delete_cut_rows(&csc_w, m_w, n_w, &b_w, &mut gone, &mut kept);
                csc_w = d.csc;
                lp_version += 1;
                b_w = d.b;
                let keep_col = |j: usize| d.col_map[j] != usize::MAX;
                c_w = c_w
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| keep_col(*j))
                    .map(|(_, &v)| v)
                    .collect();
                l_w = l_w
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| keep_col(*j))
                    .map(|(_, &v)| v)
                    .collect();
                u_w = u_w
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| keep_col(*j))
                    .map(|(_, &v)| v)
                    .collect();
                is_int_full = is_int_full
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| keep_col(*j))
                    .map(|(_, &v)| v)
                    .collect();
                m_w -= gone.len();
                n_w -= gone.len();
                slack_l = l_w[ns..].to_vec();
                slack_u = u_w[ns..].to_vec();
                // Pool cuts: the same substitution (they are not in the matrix).
                let subs: Vec<(usize, &GomoryCut)> = d.subs.iter().map(|(c, k)| (*c, k)).collect();
                for cut in gmi_pool.iter_mut() {
                    substitute_deleted_slacks(cut, &subs, &d.col_map);
                }
                cut_lp_rows = kept;
                // Deleted rows return to the pool at age 1 (`HighsCutPool.cpp:150-160`).
                for r in gone {
                    gmi_pool.push(r.cut);
                    gmi_pool_age.push(1);
                }
                gmi_pool_sigs = gmi_pool
                    .iter()
                    .chain(cut_lp_rows.iter().map(|r| &r.cut))
                    .map(cut_signature)
                    .collect();
                tm.map_bases(|b| {
                    let nb = remap_basis_after_delete(b, &d.col_map);
                    if nb.is_none() {
                        crate::profile::incr(crate::profile::Ctr::CutLpBasisDropped);
                    }
                    nb
                });
            }
        }
    }

    // Interactive debugger: terminal checkpoint (return value is advisory only —
    // the solve is already over, so its control is ignored).
    let _ = fire_dbg!(MilpCheckpoint::Terminated);

    let stats = tm.stats();
    let bound = stats.global_lower_bound;
    // An all-integer placeholder at an infeasible node can be fathomed by the
    // tree as a sentinel-valued "incumbent"; it never blocks a real (finite)
    // incumbent, so treat obj ≥ the sentinel threshold as "no real solution".
    // An unbounded relaxation reports no point and `obj = INFINITY` whether or not
    // a heuristic found a feasible one first (the pre-root heuristics can seed one
    // on an unbounded MILP): the contract an `Unbounded` result always had.
    let (x, obj, has_inc) = match tm.incumbent() {
        Some((xi, oi)) if oi < INFEAS_SENTINEL - 1.0 && !unbounded => (xi.to_vec(), oi, true),
        _ => (vec![0.0; ns], f64::INFINITY, false),
    };
    // #1296: report the value of the point returned, recomputed. The tree's
    // incumbent value is the node LP's objective, which agrees with `cᵀx` up to
    // the LP tolerance; it is never allowed to stand in for it. Slack columns
    // are not in `x`, so this is only possible when they carry no cost (every
    // entry point builds them that way).
    let obj = if has_inc && c[ns..].iter().all(|&v| v == 0.0) {
        x.iter().zip(&c[..ns]).map(|(xj, cj)| xj * cj).sum::<f64>() + obj_const
    } else {
        obj
    };
    let status = decide_status(
        unbounded,
        has_inc,
        tm.is_finished(),
        search_incomplete,
        // A subtree was removed without proof (#467 -inf pin or #598 floor):
        // an empty tree is then not an emptiness proof. The Optimal arm needs
        // no such flag — the floor already participates in `tm.gap()`.
        stats.bound_unresolved || stats.unresolved_floor.is_finite(),
        gap_closed(&tm, opts),
        gap_certified,
        stats.total_nodes >= opts.max_nodes || frontier_capped || work_capped,
    );

    if milp_depth == 0 && has_inc {
        dump_incumbent(&x, ns, opts);
    }
    let mut res = MilpResult {
        status,
        stop,
        x,
        obj,
        bound,
        nodes: stats.total_nodes,
        lp_iters,
        lazy_calls,
        lazy_requeues: lazy_requeue_events,
        node_calls,
        node_cuts_added,
        root_cut_rows,
        strong_probe_lps,
        bound_hook_calls,
        bound_hook_raised,
    };
    // #1296: a feasible point below an ancestor's bound means that bound was
    // wrong, so nothing derived from the tree's bound is a certificate.
    if stats.bound_contradicted {
        crate::profile::incr(crate::profile::Ctr::MilpBoundContradictedDecert);
        withdraw_certificate(&mut res);
    }
    // #2136 backstop: every gap test, cutoff and the incumbent cap on the bound
    // use the tree's incumbent VALUE, while `res.obj` is the recomputed `cᵀx` of
    // the point returned. The root cause of a disagreement -- integral nodes
    // promoted with their NS safe bound as the incumbent value -- is fixed in the
    // node evaluation (`NodeOutput::point_value`); measured before that fix, a
    // clay0203 GDP master with its default-box columns closed returned `Optimal`
    // 41907.46 / bound -752904 (true optimum 41420.27). Any remaining disagreement
    // beyond LP noise means the gap the tree closed is not the returned point's,
    // so the certificate is withdrawn. The bound goes too: a point BETTER than
    // its recorded value can sit below the tree's bound, and this guard is not
    // meant to reason about which direction it caught.
    if has_inc && incumbent_misvalued(res.obj, stats.incumbent_value) {
        crate::profile::incr(crate::profile::Ctr::MilpIncumbentMisvaluedDecert);
        withdraw_certificate(&mut res);
    }
    res
}

/// Diagnostic instrument (`DISCOPT_MILP_DUMP_INCUMBENT=<file>`): the top-level
/// solve's final incumbent in the driver's column space (the root LP's structural
/// columns), one value per line. It is the reference point for
/// `DISCOPT_HIGHS_SEPA_CHECK_POINT`, which judges root cuts on the same LP. A process
/// can make several top-level engine calls (an LP-only one included), so each call
/// with integer columns and an incumbent writes `<path>.<k>`. Both result paths call
/// it (the batched search's tail and [`highs_search_result`]); off when unset.
fn dump_incumbent(x: &[f64], ns: usize, opts: &MilpOptions) {
    if opts.integer_cols.is_empty() {
        return;
    }
    if let Ok(path) = std::env::var("DISCOPT_MILP_DUMP_INCUMBENT") {
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let k = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let take = ns.min(x.len());
        let text: Vec<String> = x[..take].iter().map(|v| format!("{v:?}")).collect();
        let path = format!("{path}.{k}");
        std::fs::write(&path, text.join("\n"))
            .unwrap_or_else(|e| panic!("incumbent dump {path}: {e}"));
    }
}

/// The driver's result from a finished HiGHS-design search (`DISCOPT_HIGHS_MIP_SEARCH`):
/// the same status decision, objective recomputation (#1296) and misvaluation guard
/// (#2136) as the batched search's tail.
#[allow(clippy::too_many_arguments)]
fn highs_search_result(
    o: highs_env::Outcome,
    c: &[f64],
    ns: usize,
    obj_const: f64,
    opts: &MilpOptions,
    gap_certified: bool,
    search_incomplete: bool,
    lp_iters: usize,
    root_cut_rows: usize,
    top_level: bool,
) -> MilpResult {
    let has_inc = o.best.is_some();
    let (x, tree_v) = match &o.best {
        Some((x, v)) => (x.clone(), *v),
        None => (vec![0.0; ns], f64::INFINITY),
    };
    let obj = if has_inc && c[ns..].iter().all(|&v| v == 0.0) {
        x.iter().zip(&c[..ns]).map(|(xj, cj)| xj * cj).sum::<f64>() + obj_const
    } else {
        tree_v
    };
    let gap_ok = has_inc && {
        let raw = tree_v - o.bound;
        let denom = if opts.rel_gap_max_abs {
            tree_v.abs().max(o.bound.abs()).max(1e-10)
        } else {
            tree_v.abs().max(1.0)
        };
        (raw / denom).max(0.0) <= opts.gap_tol
            || opts.abs_gap_tol.is_some_and(|t| raw.max(0.0) <= t)
    };
    let status = decide_status(
        false,
        has_inc,
        o.complete,
        search_incomplete || !o.complete,
        o.unresolved,
        gap_ok,
        gap_certified && o.complete,
        matches!(
            o.stop,
            Some(
                highs_env::Stop::Nodes
                    | highs_env::Stop::OpenNodes
                    | highs_env::Stop::StallNodes
                    | highs_env::Stop::Leaves
                    | highs_env::Stop::Work
            )
        ),
    );
    let mut res = MilpResult {
        status,
        stop: match o.stop {
            None => MilpStop::None,
            Some(highs_env::Stop::Nodes) => MilpStop::Nodes,
            Some(highs_env::Stop::OpenNodes) => MilpStop::OpenNodes,
            Some(highs_env::Stop::Time) => MilpStop::Time,
            Some(highs_env::Stop::Stall) => MilpStop::Stall,
            Some(highs_env::Stop::Debugger) => MilpStop::Interrupted,
            Some(highs_env::Stop::StallNodes | highs_env::Stop::Leaves | highs_env::Stop::Work) => {
                MilpStop::Work
            }
        },
        x,
        obj,
        bound: o.bound,
        nodes: o.nodes as usize,
        lp_iters: lp_iters + o.lp_iters as usize,
        lazy_calls: 0,
        lazy_requeues: 0,
        node_calls: 0,
        node_cuts_added: 0,
        root_cut_rows,
        strong_probe_lps: 0,
        bound_hook_calls: o.bound_hook_calls,
        bound_hook_raised: o.bound_hook_raised,
    };
    if top_level && has_inc {
        dump_incumbent(&res.x, ns, opts);
    }
    if has_inc && incumbent_misvalued(res.obj, tree_v) {
        crate::profile::incr(crate::profile::Ctr::MilpIncumbentMisvaluedDecert);
        withdraw_certificate(&mut res);
    }
    res
}

/// Whether the returned point's recomputed objective `obj` disagrees with the
/// tree's incumbent value `tree_inc` by more than LP noise (#2136).
///
/// The allowance is `1e-6 · max(1, |obj|)`, the solver's absolute/relative
/// objective tolerance. A healthy node LP matches `cᵀx` to ~1e-9 relative, so
/// this never fires on an honest solve; a disagreement past it means the
/// tree's gap tests were run against a value the returned point does not
/// have. Either direction is disqualifying: a point WORSE than recorded means
/// `Optimal` was declared on a gap that is not closed for the returned point;
/// a point BETTER than recorded can sit below the reported bound.
fn incumbent_misvalued(obj: f64, tree_inc: f64) -> bool {
    if !obj.is_finite() || !tree_inc.is_finite() {
        return obj.is_finite() != tree_inc.is_finite();
    }
    (obj - tree_inc).abs() > 1e-6 * obj.abs().max(1.0)
}

/// Immutable per-batch context shared by every node evaluation. Holds the
/// working LP (constant within a batch), the options, and a snapshot of the
/// tree's read-only state. All fields are `Sync`, so `solve_node` runs under
/// `rayon`'s `into_par_iter` over the batch.
#[derive(Clone, Copy)]
struct NodeCtx<'a> {
    b_w: &'a [f64],
    c_w: &'a [f64],
    l_w: &'a [f64],
    u_w: &'a [f64],
    /// Equilibration for the working matrix (shared across the batch), or `None`
    /// when it is well-conditioned. When `Some`, the node LP is solved on the
    /// pre-scaled `csc`/`sc`/`sb` and the solution is unscaled before use.
    scaling: Option<&'a Scaling>,
    /// Solve-space objective / rhs: scaled copies when `scaling` is `Some`, else the
    /// originals (`c_w`/`b_w`).
    sc: &'a [f64],
    sb: &'a [f64],
    /// CSC view of the solve-space (scaled when `scaling` is `Some`) working matrix,
    /// built **once per batch** and shared by every node/strong-branch/dive LP solve
    /// in the batch. The working matrix is constant within a batch (cuts fold in only
    /// between batches). The MILP driver is fully sparse: no dense `m×n` working
    /// matrix is ever materialized, so a large sparse relaxation never blows up.
    csc: &'a SparseCols,
    /// CSC view of the **unscaled** working matrix `a_w`, for reduced-cost fixing
    /// (which reasons in true objective units, so it needs unscaled duals/reduced
    /// costs). Equals `csc` when the matrix isn't scaled. Lets `reduced_cost_fix`
    /// compute the node duals via the sparse LU (btran, O(nnz)) instead of a dense
    /// O(m³) refactor — the asymmetry that made it cheap on knapsack but ruinous
    /// on many-row covering LPs.
    csc_rc: &'a SparseCols,
    /// #1945: the batch's working LP. Every node / strong-branch / dive LP solve goes
    /// through it, so an `Optimal` reaching the tree holds on the ORIGINAL data
    /// (`ScaledProblem::verify`). `scaling`/`sc`/`sb`/`csc`/`csc_rc` are its views.
    problem: &'a ScaledProblem,
    /// Columns of the working matrix before any cut was appended (structurals plus
    /// the original rows' slacks); cut slacks follow them.
    n_orig_cols: usize,
    slack_l: &'a [f64],
    slack_u: &'a [f64],
    /// Integer structural columns, presolve-implied ones included (branching, node
    /// integer feasibility, cuts, propagation, reduced-cost fixing).
    is_int: &'a [bool],
    /// The true integer structurals only (`MilpOptions::implied_int_cols` excluded):
    /// the columns a primal heuristic rounds or fixes and a heuristic point's
    /// realisation snaps (HiGHS `integer_cols`).
    heur_is_int: &'a [bool],
    is_int_full: &'a [bool],
    ns: usize,
    m_w: usize,
    n_w: usize,
    n_orig_rows: usize,
    obj_const: f64,
    opts: &'a MilpOptions,
    /// Deadline-aware simplex options (a clone of `opts.simplex` carrying the
    /// solve's wall-clock `deadline`). Used for every node/strong-branch LP solve
    /// so a single dense, degenerate relaxation cannot overrun the time budget.
    simplex: &'a SimplexOptions,
    sb_active: bool,
    /// Incumbent value at batch start (for the strong-branch prunable check).
    inc_snapshot: Option<f64>,
    /// This batch's dive slot is an improving dive (`DISCOPT_MILP_IMPROVE_DIVE`).
    improve_dive: bool,
    /// `DISCOPT_MILP_NODE_GMI` is on (the per-node slot is `solve_node`'s `gmi_slot`).
    node_gmi: bool,
    /// The global GMI pool (`DISCOPT_MILP_NODE_GMI`), over the working columns at the
    /// time each cut was separated (shorter than `n_w` after a fold: pad with zeros).
    gmi_pool: &'a [GomoryCut],
    /// `DISCOPT_MILP_CUT_LP`: pool cuts are folded into the shared LP at the batch
    /// boundary; the node only reports the violated ones with their HiGHS score.
    cut_lp: bool,
    /// `DISCOPT_MILP_CUT_LP`: the folded rows `(row, slack column)` of this batch's LP.
    cut_lp_rows: &'a [(usize, usize)],
    /// The cuts of the lazily relaxed folded rows, in `cut_lp_relaxed_idx` order: scored
    /// at the node point when `cut_lp_readmit` is on (or counted, profile builds only).
    cut_lp_relaxed: &'a [&'a GomoryCut],
    /// `DISCOPT_MILP_CUT_LP_READMIT`: report violated relaxed rows for re-admission.
    cut_lp_readmit: bool,
    reliability: u32,
    /// Whether the cut pool had room at batch start (gates separation work).
    pool_room: bool,
    /// Optimal basis of the (final) root-cut LP, extended to the current matrix
    /// size. The root B&B node — the only node solved cold — warm-starts from it
    /// instead of the slack basis, so it pivots in just the few cut rows added
    /// after the last root solve rather than re-deriving the whole augmented LP.
    /// `None` when no root cuts ran (then the root falls back to the slack basis).
    root_warm_basis: Option<&'a Basis>,
    /// Absolute wall-clock deadline. Once passed, each node still computes its
    /// (valid) LP bound but skips the optional rounding heuristic, cover
    /// separation, and strong branching — none of which affect bound validity
    /// or feasibility — so the in-flight batch drains quickly. `None` = no limit.
    deadline: Option<std::time::Instant>,
    /// Gap plan P3 (`DISCOPT_MILP_ROOT_CMIR`): wall-clock cap on one dive, or `None`
    /// (unbounded, the default path). See [`ROOT_DIVE_SHARE`].
    dive_deadline: Option<std::time::Instant>,
    tm: &'a TreeManager,
    /// Gap plan §12.23 (`DISCOPT_HIGHS_SEPA_NODE` under `DISCOPT_MILP_ROOT_CMIR=highs`):
    /// node rounds run the ported HiGHS separators instead of discopt's node GMI.
    highs_node: Option<HighsNodeCtx<'a>>,
    /// Gap plan §12.31: the persistent domain's propagated box for this node (`None`
    /// inside: proven infeasible), replacing the node's own FBBT.
    domain_pre: Option<&'a DomainPre>,
}

/// What node separation under the HiGHS port reads beyond the node LP.
#[derive(Clone, Copy)]
struct HighsNodeCtx<'a> {
    /// Also run node GMI and keep its selection alongside the ported cuts.
    add_gmi: bool,
    vbounds: Option<&'a crate::lp::highs_cutgen::vbound::VarBoundStore>,
    model_rows: usize,
    model_nnz: usize,
    top_level: bool,
}

/// One strong-branch pseudocost sample harvested from a probe:
/// `(var_index, frac, Δobj, is_down)`. Fed into the shared pseudocost tracker so
/// the reliability mechanism can graduate the variable. See [`strong_branch`].
type SbObservation = (usize, f64, f64, bool);

/// The product of one node's evaluation, applied to the tree later in the
/// sequential reduce (in batch order). Keeping every tree mutation out of the
/// parallel region is what preserves determinism: parallelism changes only
/// *when* a node's LP is solved, never the order results fold into the tree.
struct NodeOutput {
    result: NodeResult,
    /// The node LP's safe bound (with `obj_const`) before any node-local lift (node
    /// GMI); NaN when the LP gave no bound. Read by the stage 1d-2 gate.
    #[cfg_attr(not(test), allow(dead_code))]
    lp_bound: f64,
    /// Optimal basis to store on the node (for children to warm-start from).
    basis: Option<Basis>,
    /// Incumbent candidate from the rounding heuristic.
    incumbent: Option<(Vec<f64>, f64)>,
    /// Cover cuts found at this node (raw; deduped against the pool in reduce).
    found_cuts: Vec<GomoryCut>,
    /// Strong-branching variable hint.
    branch_hint: Option<usize>,
    /// Pseudocost samples harvested from the strong-branch probes at this node,
    /// each `(var, frac, Δobj, is_down)`. Applied to the shared pseudocost tracker
    /// in the sequential reduce (batch order) so the reliability mechanism can
    /// graduate these variables and stop re-probing them. Empty when the node did
    /// no strong branching.
    sb_observations: Vec<SbObservation>,
    /// Strong-branching probe LPs this node solved.
    sb_probes: usize,
    /// Node-propagation result: tightened structural bounds `(lb, ub)` to store
    /// on the node so its children inherit them. `None` when propagation is off
    /// or changed nothing.
    tightened: Option<(Vec<f64>, Vec<f64>)>,
    /// Simplex pivots spent on this node (LP solve + strong-branch probes).
    iters: usize,
    /// Pivots spent by an improving dive at this node (0 otherwise).
    dive_iters: usize,
    /// `DISCOPT_MILP_NODE_GMI`: new global cuts for the pool, and pool indices used.
    gmi_new: Vec<GomoryCut>,
    gmi_used: Vec<usize>,
    /// `DISCOPT_MILP_CUT_LP`: HiGHS pool score of each `gmi_used` cut at this node.
    gmi_scores: Vec<f64>,
    /// `DISCOPT_MILP_CUT_LP`: per `ctx.cut_lp_rows` entry, active at this optimum.
    cut_lp_active: Vec<bool>,
    /// `DISCOPT_MILP_CUT_LP_READMIT`: relaxed folded rows (index into the batch's
    /// `cut_lp_relaxed`) this node's point violates, with their HiGHS pool score.
    relaxed_used: Vec<usize>,
    relaxed_scores: Vec<f64>,
    /// Relaxation was unbounded — the whole search terminates.
    unbounded: bool,
    /// #2136: the objective of `result.solution` when `result.is_feasible` (an
    /// integral, verified vertex); `NaN` otherwise. Imported through
    /// `TreeManager::import_results_with_point_values`, so the incumbent records
    /// the point's own value while `result.lower_bound` (the NS safe bound, which
    /// can sit far below it) stays the node's bound and floors the global dual
    /// bound via `safe_fathom_floor` (#2067).
    point_value: f64,
    /// The wall-clock deadline had already passed when this node was dequeued, so
    /// its (expensive) LP solve was skipped entirely. The reduce drops it without
    /// importing a result, leaving the node Evaluated with its parent-inherited
    /// bound — so the returned dual bound stays valid (just not sharpened by this
    /// node) and the in-flight batch drains in O(0) instead of running every
    /// remaining node's relaxation past the deadline.
    deferred: bool,
}

/// [`farkas_robust_csc`] for a node ray `y_scaled` (solve coordinates) over the
/// node box `l`, `u` (original units).
fn robust_infeasible(ctx: &NodeCtx<'_>, y_scaled: &[f64], l: &[f64], u: &[f64]) -> bool {
    let mut y = y_scaled.to_vec();
    if let Some(s) = ctx.scaling {
        s.unscale_dual(&mut y);
    }
    let eps = row_tolerances(ctx.csc_rc, ctx.m_w, ctx.n_w, ctx.b_w, l, u);
    farkas_robust_csc(&y, ctx.csc_rc, ctx.b_w, &eps, l, u, ctx.m_w, ctx.n_w)
}

/// #2225: an exact Farkas test, in ORIGINAL units, of the ray `y_scaled` (solve
/// coordinates) over the box `l`, `u` -- the full tolerance relaxation of a node, whose
/// rows are exact (each row's tolerance is already in its slack's box).
fn farkas_box_infeasible(ctx: &NodeCtx<'_>, y_scaled: &[f64], l: &[f64], u: &[f64]) -> bool {
    let mut y = y_scaled.to_vec();
    if let Some(s) = ctx.scaling {
        s.unscale_dual(&mut y);
    }
    let zero = vec![0.0; ctx.m_w];
    farkas_robust_csc(&y, ctx.csc_rc, ctx.b_w, &zero, l, u, ctx.m_w, ctx.n_w)
}

/// The node box with each row's own slack (its singleton column past the
/// structurals) widened. `full = false`: by half the slack's own bound tolerance
/// `AUDIT_FEAS * (1 + |bound|)`, so an LP point in it still passes `bounds_hold` with
/// half of that in hand (an incumbent CANDIDATE). `full = true`: by the row's whole
/// acceptance tolerance ([`row_tolerances`]) over the slack coefficient, the LP
/// relaxation of every acceptable point of the node (a BOUND box). A row without a
/// singleton slack is left exact there, which can only remove points from the
/// candidate box; the bound box then misses that row's tolerance, so the NS bound
/// over it is used only when every row has its slack (`None` otherwise).
fn relax_row_slacks(
    ctx: &NodeCtx<'_>,
    l: &[f64],
    u: &[f64],
    full: bool,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let (mut rl, mut ru) = (l.to_vec(), u.to_vec());
    let eps = row_tolerances(ctx.csc_rc, ctx.m_w, ctx.n_w, ctx.b_w, l, u);
    let mut done = vec![false; ctx.m_w];
    for j in ctx.ns..ctx.n_w {
        let (rows, vals) = ctx.csc_rc.col(j);
        if rows.len() != 1 || vals[0] == 0.0 || done[rows[0]] {
            continue;
        }
        let i = rows[0];
        done[i] = true;
        let audit = crate::lp::simplex::primal::AUDIT_FEAS;
        let a = vals[0].abs();
        if full && tol_robust_sided_enabled() {
            // #2225: the row's tolerance less what `row_tolerances` charged it for
            // this slack's bounds (at the larger side's magnitude), plus this side's
            // own bound tolerance: the projection of what `point_verified` accepts
            // (rows within `ROW_VERIFY_TOL`, the slack within `bounds_hold`). Only the
            // BOUND box changes; the candidate box below is untouched, so no point is
            // accepted that was not before.
            let mag = [l[j], u[j]]
                .iter()
                .filter(|v| v.abs() < INF)
                .fold(0.0f64, |acc, v| acc.max(v.abs()));
            let rest = (eps[i] / a - audit * (1.0 + mag)).max(0.0);
            if rl[j] > -INF {
                rl[j] -= rest + audit * (1.0 + rl[j].abs());
            }
            if ru[j] < INF {
                ru[j] += rest + audit * (1.0 + ru[j].abs());
            }
            continue;
        }
        if rl[j] > -INF {
            rl[j] -= if full {
                eps[i] / a
            } else {
                0.5 * audit * (1.0 + rl[j].abs())
            };
        }
        if ru[j] < INF {
            ru[j] += if full {
                eps[i] / a
            } else {
                0.5 * audit * (1.0 + ru[j].abs())
            };
        }
    }
    if full && done.iter().any(|d| !d) {
        return None;
    }
    Some((rl, ru))
}

/// Evaluate a single B&B node: solve its LP relaxation (cold, or warm from the
/// basis it inherited), then run the optional rounding heuristic, cover
/// separation, and strong branching. Pure given `ctx` (the immutable working LP
/// plus a read-only tree snapshot), so it is safe to call concurrently across a
/// batch. Returns a [`NodeOutput`] the caller folds into the tree sequentially.
///
/// `dive_slot` is the caller's per-node permission to run the continuous-repair
/// dive away from the root (#1060). The caller grants it to exactly one node per
/// eligible batch, chosen by position and not by thread order, so the schedule is
/// the same on every run — the determinism the batch map relies on.
fn solve_node(
    id: NodeId,
    lb_k: &[f64],
    ub_k: &[f64],
    ctx: &NodeCtx<'_>,
    dive_slot: bool,
    gmi_slot: bool,
) -> NodeOutput {
    // The node may run on any rayon worker: it sees only the DSE weights it carries.
    let _dse_carry = crate::lp::simplex::dual::DseCarryScope::enter();
    // Deadline guard BEFORE the expensive LP solve. The loop-top check only stops
    // *dispatching* new batches; a single batch of N nodes whose per-node LP costs
    // ~seconds (e.g. a dense lifted McCormick relaxation) would otherwise run the
    // whole batch past the deadline — N x per-node-LP overshoot. Checking here lets
    // every node dequeued after the deadline return immediately, so the in-flight
    // batch drains and the loop-top check fires, bounding overshoot to the handful
    // of nodes already mid-solve. Sound: the node is left Evaluated with its
    // parent-inherited bound (the reduce skips importing a deferred result), so the
    // returned dual lower bound stays valid — only sharpening is skipped, never a
    // bound's validity. gap is decertified on the deadline path regardless.
    if ctx.deadline.is_some_and(|d| std::time::Instant::now() >= d) {
        return NodeOutput {
            result: NodeResult {
                node_id: id,
                lower_bound: f64::NEG_INFINITY,
                solution: Vec::new(),
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
            basis: None,
            incumbent: None,
            found_cuts: Vec::new(),
            branch_hint: None,
            sb_observations: Vec::new(),
            sb_probes: 0,
            tightened: None,
            iters: 0,
            unbounded: false,
            point_value: f64::NAN,
            deferred: true,
            dive_iters: 0,
            gmi_new: Vec::new(),
            gmi_used: Vec::new(),
            gmi_scores: Vec::new(),
            cut_lp_active: Vec::new(),
            relaxed_used: Vec::new(),
            relaxed_scores: Vec::new(),
            lp_bound: f64::NAN,
        };
    }
    let mut full_l = vec![0.0; ctx.n_w];
    let mut full_u = vec![0.0; ctx.n_w];
    full_l[..ctx.ns].copy_from_slice(lb_k);
    full_u[..ctx.ns].copy_from_slice(ub_k);
    full_l[ctx.ns..].copy_from_slice(ctx.slack_l);
    full_u[ctx.ns..].copy_from_slice(ctx.slack_u);

    // Node-level propagation (FBBT): a sound contraction of this node's bounds.
    // Deep in the tree branching has tightened the slacks, so FBBT fixes/contracts
    // further integer variables the LP would leave fractional — proving some
    // subtrees infeasible outright and shrinking the rest (children inherit the
    // tightened structural bounds via the reduce). Runs on the working matrix
    // (including cut rows) with the node's local bounds.
    let mut tightened: Option<(Vec<f64>, Vec<f64>)> = None;
    let dpre = ctx.domain_pre.filter(|(pid, _)| *pid == id);
    if ctx.opts.node_propagation || dpre.is_some() {
        let pr = if let Some((_, pre)) = dpre {
            let mut l = full_l.clone();
            let mut u = full_u.clone();
            if let Some((dl, du)) = pre {
                let k = dl.len().min(l.len());
                l[..k].copy_from_slice(&dl[..k]);
                u[..k].copy_from_slice(&du[..k]);
            }
            {
                crate::lp::simplex::presolve::PresolveResult {
                    l,
                    u,
                    infeasible: pre.is_none(),
                }
            }
        } else {
            // cert:T0.3 — time per-node FBBT/constraint propagation. T3b5: FBBT on
            // the UNSCALED working CSC (`ctx.csc_rc`; the dense `prop_lp.a` was
            // `ctx.a_w`, unscaled), bit-identical to the dense `tighten_bounds`.
            let _t = crate::profile::Timer::new(crate::profile::Phase::Fbbt);
            fbbt_rows(
                ctx.csc_rc,
                ctx.m_w,
                ctx.n_w,
                &full_l,
                &full_u,
                ctx.b_w,
                ctx.is_int_full,
                ctx.opts.simplex.tol,
            )
        };
        if pr.infeasible {
            // Proven-empty box ⇒ prune this node (a valid fathom, like an
            // infeasible LP). No incumbent, no basis, nothing to branch.
            return NodeOutput {
                result: NodeResult {
                    node_id: id,
                    lower_bound: INFEAS_SENTINEL,
                    solution: vec![0.0; ctx.ns],
                    is_feasible: false,
                    certified_infeasible: false,
                    sentinel_is_exclusion: true,
                },
                basis: None,
                incumbent: None,
                found_cuts: Vec::new(),
                branch_hint: None,
                sb_observations: Vec::new(),
                sb_probes: 0,
                tightened: None,
                iters: 0,
                unbounded: false,
                point_value: f64::NAN,
                deferred: false,
                dive_iters: 0,
                gmi_new: Vec::new(),
                gmi_used: Vec::new(),
                gmi_scores: Vec::new(),
                cut_lp_active: Vec::new(),
                relaxed_used: Vec::new(),
                relaxed_scores: Vec::new(),
                lp_bound: f64::NAN,
            };
        }
        // Record tightened structural bounds for the children to inherit, only
        // if propagation actually changed something.
        if pr.l[..ctx.ns] != full_l[..ctx.ns] || pr.u[..ctx.ns] != full_u[..ctx.ns] {
            tightened = Some((pr.l[..ctx.ns].to_vec(), pr.u[..ctx.ns].to_vec()));
        }
        full_l = pr.l;
        full_u = pr.u;
    }
    // The root is the only node solved cold (no inherited basis); the diving
    // heuristic runs there once so its cost (up to n_int warm re-solves) is paid
    // a single time for the whole search.
    // A node with no stored basis is taken for the root. Off the root that happens only
    // when the parent's LP returned no basis (counted: `NodeNoBasisOffRoot` measured 0 in
    // every default arm; the retired DISCOPT_MILP_CUT_LP_DROP_RELAXED path, which
    // dropped stored bases, was the case that needed a depth-based test).
    let start = ctx.tm.node_basis(id);
    let no_basis = start.is_none();
    if no_basis && ctx.tm.node_depth(id).is_some_and(|d| d > 0) {
        crate::profile::incr(crate::profile::Ctr::NodeNoBasisOffRoot);
    }
    let is_root = no_basis;
    let nl = node_lp(ctx, start, &full_l, &full_u);
    let untrusted = |id| NodeResult {
        node_id: id,
        lower_bound: f64::NEG_INFINITY,
        solution: midpoint(lb_k, ub_k),
        is_feasible: false,
        certified_infeasible: false,
        sentinel_is_exclusion: false,
    };
    let mut out = NodeOutput {
        result: NodeResult {
            node_id: id,
            lower_bound: 0.0,
            solution: Vec::new(),
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        },
        basis: None,
        incumbent: None,
        found_cuts: Vec::new(),
        branch_hint: None,
        sb_observations: Vec::new(),
        sb_probes: 0,
        tightened,
        iters: nl.sol.iters,
        unbounded: false,
        point_value: f64::NAN,
        deferred: false,
        dive_iters: 0,
        gmi_new: Vec::new(),
        gmi_used: Vec::new(),
        gmi_scores: Vec::new(),
        cut_lp_active: Vec::new(),
        relaxed_used: Vec::new(),
        relaxed_scores: Vec::new(),
        lp_bound: f64::NAN,
    };
    if nl.sol.status == LpStatus::Optimal {
        // D2 W1: which folded cut rows are active at this optimum -- slack
        // nonbasic AND |dual| above the dual tolerance, HiGHS's age-reset test
        // (`HighsLpRelaxation.cpp:660-673`). A degenerate row (nonbasic at a zero
        // dual) ages like a basic one.
        if !ctx.cut_lp_rows.is_empty() {
            let rc_dual = nl.rc_dual();
            out.cut_lp_active = ctx
                .cut_lp_rows
                .iter()
                .map(|&(r, c)| {
                    nl.sol
                        .basis
                        .col_status
                        .get(c)
                        .is_some_and(|&st| st != BASIC)
                        && rc_dual.get(r).is_some_and(|y| y.abs() > CUT_LP_DUAL_TOL)
                })
                .collect();
        }
    }
    let (node_lp_bound, feasible) = match nl.verdict {
        NodeLpVerdict::Bound { bound, integral } => (bound, integral),
        NodeLpVerdict::Abstain { ref incumbent } => {
            out.incumbent = incumbent.clone();
            out.result = untrusted(id);
            return out;
        }
        NodeLpVerdict::UnverifiedPoint => {
            out.result = untrusted(id);
            return out;
        }
        NodeLpVerdict::SnapRefused {
            bound,
            col,
            ref incumbent,
        } => {
            out.basis = Some(nl.sol.basis.clone());
            out.incumbent = incumbent.clone();
            out.branch_hint = Some(col);
            out.lp_bound = bound + ctx.obj_const;
            out.result = NodeResult {
                node_id: id,
                lower_bound: bound + ctx.obj_const,
                solution: nl.sol.x[..ctx.ns].to_vec(),
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            };
            return out;
        }
        NodeLpVerdict::InfeasibleProved => {
            out.result = NodeResult {
                node_id: id,
                lower_bound: INFEAS_SENTINEL, // pruned
                solution: vec![0.0; ctx.ns],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: true,
            };
            return out;
        }
        // Cannot trust this LP's bound: never prune off it (could drop the
        // optimum). Hand the node back with a raw -inf (non-pruning) bound
        // and the box midpoint. This stays fully SOUND without decertifying
        // the whole search (#598): `import_results` floors the -inf at the
        // node's parent-inherited bound — a valid bound over this child box,
        // proved at the ancestor's LP solve — and `process_evaluated` then
        // only prunes it against the incumbent on that valid bound, branches
        // it (children re-solve fresh LPs, so the subtree stays searched), or
        // — when nothing is left to branch — folds the valid bound into the
        // tree's permanent `unresolved_floor`. The untrusted midpoint can
        // never fathom the node as integer-feasible or become the incumbent
        // (`PendingResult::bound_trusted` gates both), so a closed gap
        // remains a rigorous optimality certificate.
        NodeLpVerdict::Untrusted => {
            out.result = untrusted(id);
            return out;
        }
        NodeLpVerdict::Unbounded => {
            out.unbounded = true;
            return out;
        }
    };
    #[allow(unused_mut)]
    let mut node_lp_bound = node_lp_bound;
    out.basis = Some(nl.sol.basis.clone());
    out.lp_bound = node_lp_bound + ctx.obj_const;
    let rc_dual = nl.rc_dual().to_vec();
    let sol = nl.sol;
    let xs = &sol.x[..ctx.ns];
    {
        {
            // Past the deadline, skip every optional per-node effort below. The
            // LP bound (above) is already computed and valid; the heuristic,
            // cover separation, and strong branching only sharpen branching /
            // cuts / early incumbents, never the bound or feasibility. Dropping
            // them lets the in-flight batch drain in cheap-LP time so the
            // loop-top deadline check can actually fire instead of being
            // overshot by a batch of expensive strong-branch probes.
            let time_up = ctx.deadline.is_some_and(|d| std::time::Instant::now() >= d);
            // Reduced-cost fixing: contract this node's integer bounds against the
            // incumbent using the LP duals. Children inherit the fixings (merged
            // with any FBBT tightening already in `out.tightened`). Pure bound
            // contraction — never touches the node's own valid LP bound.
            if ctx.opts.reduced_cost_fixing && !feasible {
                let _t_rcf = crate::profile::Timer::new(crate::profile::Phase::RedCostFix);
                crate::profile::incr(crate::profile::Ctr::RcFixCalls);
                // #1953: the node's bound, not the vertex value: fixing argues
                // `cᵀx >= z + |r_j| (x_j - bound_j)`, true for the safe bound `z`.
                if let Some((rl, ru)) = reduced_cost_fix(
                    ctx.csc_rc,
                    ctx.m_w,
                    ctx.c_w,
                    &sol.basis,
                    &rc_dual,
                    node_lp_bound + ctx.obj_const,
                    ctx.inc_snapshot.unwrap_or(f64::INFINITY),
                    &full_l,
                    &full_u,
                    ctx.ns,
                    ctx.is_int_full,
                    ctx.opts.simplex.tol,
                ) {
                    let k = (0..ctx.ns)
                        .filter(|&j| rl[j] > full_l[j] || ru[j] < full_u[j])
                        .count();
                    crate::profile::incr(crate::profile::Ctr::RcFixNodesHit);
                    crate::profile::incr_by(crate::profile::Ctr::RcFixCols, k as u64);
                    out.tightened = Some(match out.tightened.take() {
                        Some((mut tl, mut tu)) => {
                            for j in 0..ctx.ns {
                                tl[j] = tl[j].max(rl[j]);
                                tu[j] = tu[j].min(ru[j]);
                            }
                            (tl, tu)
                        }
                        None => (rl, ru),
                    });
                }
            }
            // Primal heuristic: round this fractional point so the reduce can
            // inject a feasible incumbent early and prune more of the tree.
            if ctx.opts.heuristics && !feasible && !time_up {
                out.incumbent = try_rounding_csc(
                    &sol.x,
                    ctx.ns,
                    ctx.heur_is_int,
                    ctx.csc_rc, // T3b5: unscaled working CSC (was ctx.a_w)
                    ctx.b_w,
                    ctx.c_w,
                    ctx.l_w,
                    ctx.u_w,
                    ctx.n_orig_rows,
                    ctx.n_w,
                    ctx.obj_const,
                );
                // Continuous-repair fractional dive: plain rounding never
                // re-solves the continuous variables for the rounded integer
                // assignment, so on weak-relaxation (big-M) models it finds no
                // incumbent at all and the search runs with no bound-based
                // pruning (tree explosion). The dive fixes integers one at a time
                // and re-solves between fixes, repairing the continuous variables
                // and avoiding infeasible combinations.
                //
                // It runs at the root, and — when `DISCOPT_MILP_DIVE_STRIDE` is
                // on — again on scheduled batches for as long as the tree holds
                // NO incumbent (#1060). Root-only was the whole story before, and
                // it leaves exactly one chance to find a first feasible point: if
                // the root dive misses, or (on the single-tree LP/NLP-BB master)
                // its candidate is cut off by the lazy separator, the search then
                // runs to its node limit with nothing to prune against. The
                // caller grants the slot to one node per eligible batch and stops
                // granting it the moment an incumbent exists, so the cost is
                // bounded and the warm-started search + cuts still take over.
                //
                // Sound at any node: the dive fixes within `[lb_k, ub_k]`, a
                // restriction of the root box, so any point it returns is feasible
                // for the model — and `inject_incumbent` re-validates it besides.
                if out.incumbent.is_none() && (is_root || dive_slot) {
                    let _t = crate::profile::Timer::new(crate::profile::Phase::DiveRepair);
                    let improve = ctx.improve_dive && !is_root;
                    let mut piv = 0usize;
                    out.incumbent =
                        try_dive_repair(ctx, lb_k, ub_k, &sol.x, &sol.basis, improve, &mut piv);
                    if improve {
                        out.dive_iters = piv;
                    }
                    if improve {
                        crate::profile::incr(crate::profile::Ctr::ImproveDiveRuns);
                        if out.incumbent.is_some() {
                            crate::profile::incr(crate::profile::Ctr::ImproveDiveHits);
                        }
                    }
                    if !is_root {
                        crate::profile::incr(crate::profile::Ctr::DiveOffRoot);
                        if out.incumbent.is_some() {
                            crate::profile::incr(crate::profile::Ctr::DiveOffRootHits);
                        }
                    }
                }
            }
            // Node-level cover separation: a fractional node exposes violated
            // covers the root never sees. These are globally valid; the reduce
            // dedups them into the shared pool to tighten the whole tree.
            if !feasible && ctx.pool_room && !time_up {
                let _t = crate::profile::Timer::new(crate::profile::Phase::SepCover);
                out.found_cuts = separate_cover_csc(
                    ctx.csc_rc, // T3b5: unscaled working CSC (was node_lp.a = ctx.a_w)
                    ctx.n_w,
                    ctx.m_w,
                    ctx.l_w,
                    ctx.u_w,
                    ctx.b_w,
                    &sol.x,
                    ctx.ns,
                    ctx.is_int_full,
                    ctx.n_orig_rows,
                    ctx.opts.simplex.tol,
                );
            }
            // Strong branching: for a fractional node that won't be pruned, probe
            // the unreliable candidates and hint the best branching variable.
            // Only the *choice* of variable changes, so this never affects
            // correctness — only the node count. The prunable check uses the
            // batch-start incumbent snapshot (an effort decision, not a bound).
            if ctx.sb_active && !feasible && !time_up {
                let node_bound = sol.obj + ctx.obj_const;
                let prunable = ctx
                    .inc_snapshot
                    .map(|inc| node_bound >= inc - 1e-9)
                    .unwrap_or(false);
                if !prunable {
                    let _t = crate::profile::Timer::new(crate::profile::Phase::StrongBranch);
                    let cands = ctx.tm.score_candidates(xs);
                    let (best, piv, sb_obs, n_probes) =
                        strong_branch(ctx, &full_l, &full_u, &sol.basis, &sol.x, sol.obj, &cands);
                    out.iters += piv;
                    out.sb_probes = n_probes;
                    out.branch_hint = best;
                    out.sb_observations = sb_obs;
                }
            }
            // #2136: an integral vertex's incumbent value is its own objective,
            // `cᵀx` over the full working vector (exact whatever the slack costs),
            // not `node_lp_bound`. With the NS bound on, `node_lp_bound` is
            // `min(safe bound, vertex value)` -- a bound on the box, which on a
            // closed default box measured -752904 for a vertex whose `cᵀx` is
            // 41907 (clay0203 master). Recording the bound as the incumbent value
            // pruned against a value no point attains and certified a gap that
            // was not closed for the returned point.
            if feasible {
                out.point_value = sol
                    .x
                    .iter()
                    .zip(ctx.c_w.iter())
                    .map(|(x, c)| x * c)
                    .sum::<f64>()
                    + ctx.obj_const;
            }
            // D2 B1' (`DISCOPT_MILP_NODE_GMI`): node-local Gomory rounds lift the node's
            // bound. Skipped when the node is already prunable at the dispatch-time
            // incumbent (nothing to gain) and at integral vertices.
            let mut node_lp_bound = node_lp_bound;
            // Pool cuts this node's point violates (top by efficacy), padded to the
            // current working width.
            let mut pool_pick: Vec<(f64, usize)> = Vec::new();
            if ctx.cut_lp && !feasible && !ctx.gmi_pool.is_empty() {
                // D2 W1: report the violated pool cuts with their HiGHS score; the
                // batch boundary folds the selected ones into the shared LP.
                let _t = crate::profile::Timer::new(crate::profile::Phase::NodeGmiScan);
                for (k, cut) in ctx.gmi_pool.iter().enumerate() {
                    if let Some(sc) =
                        cut_pool_score(cut, &sol.x, &full_l, &full_u, ctx.opts.simplex.tol)
                    {
                        out.gmi_used.push(k);
                        out.gmi_scores.push(sc);
                    }
                }
                // D2 review R1 entry (instrument only, profile builds): would a lazily
                // relaxed row's cut tighten this node? It is in neither the LP nor the pool.
                if !ctx.cut_lp_relaxed.is_empty() {
                    let mut hit = 0u64;
                    for (i, cut) in ctx.cut_lp_relaxed.iter().enumerate() {
                        if let Some(sc) =
                            cut_pool_score(cut, &sol.x, &full_l, &full_u, ctx.opts.simplex.tol)
                        {
                            hit += 1;
                            if ctx.cut_lp_readmit {
                                out.relaxed_used.push(i);
                                out.relaxed_scores.push(sc);
                            }
                        }
                    }
                    crate::profile::incr_by(
                        crate::profile::Ctr::CutLpRelaxedChecked,
                        ctx.cut_lp_relaxed.len() as u64,
                    );
                    crate::profile::incr_by(crate::profile::Ctr::CutLpRelaxedViolated, hit);
                    if hit > 0 {
                        crate::profile::incr(crate::profile::Ctr::CutLpRelaxedViolatedNodes);
                    }
                }
            } else if ctx.node_gmi && !feasible && !ctx.gmi_pool.is_empty() {
                let _t = crate::profile::Timer::new(crate::profile::Phase::NodeGmiScan);
                for (k, cut) in ctx.gmi_pool.iter().enumerate() {
                    let mut act = 0.0;
                    let mut nrm = 0.0;
                    for (j, &a) in cut.coeffs.iter().enumerate() {
                        if a != 0.0 {
                            act += a * sol.x[j];
                            nrm += a * a;
                        }
                    }
                    let viol = cut.rhs - act;
                    if nrm > 0.0 && viol > 0.0 {
                        let eff = viol / nrm.sqrt();
                        if eff >= CUT_MIN_EFFICACY {
                            pool_pick.push((eff, k));
                        }
                    }
                }
                pool_pick.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                pool_pick.truncate(NODE_GMI_POOL_PER_NODE);
            }
            if ctx.node_gmi
                && (gmi_slot || !pool_pick.is_empty())
                && !feasible
                && !time_up
                && !ctx
                    .inc_snapshot
                    .is_some_and(|inc| node_lp_bound + ctx.obj_const >= inc)
            {
                let _t = crate::profile::Timer::new(crate::profile::Phase::SepGomory);
                if gmi_slot {
                    crate::profile::incr(crate::profile::Ctr::NodeGmiNodes);
                }
                let rows: Vec<GomoryCut> = pool_pick
                    .iter()
                    .map(|&(_, k)| &ctx.gmi_pool[k])
                    .map(|c| {
                        let mut coeffs = c.coeffs.clone();
                        coeffs.resize(ctx.n_w, 0.0);
                        GomoryCut { coeffs, rhs: c.rhs }
                    })
                    .collect();
                crate::profile::incr_by(crate::profile::Ctr::NodeGmiPoolUsed, rows.len() as u64);
                if !ctx.cut_lp {
                    out.gmi_used = pool_pick.iter().map(|&(_, k)| k).collect();
                }
                let lg = node_local_gmi_bound(
                    ctx,
                    &full_l,
                    &full_u,
                    &sol.x,
                    &sol.dual,
                    &sol.basis,
                    &rows,
                    if gmi_slot { NODE_GMI_ROUNDS } else { 0 },
                    id.0 as i64,
                    ctx.inc_snapshot,
                );
                out.iters += lg.pivots;
                if let Some(g) = lg.bound {
                    if g > node_lp_bound {
                        crate::profile::incr(crate::profile::Ctr::NodeGmiLifted);
                        node_lp_bound = g;
                    }
                }
                out.gmi_new = lg.new_cuts;
            }
            out.result = NodeResult {
                node_id: id,
                lower_bound: node_lp_bound + ctx.obj_const,
                solution: xs.to_vec(),
                is_feasible: feasible,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            };
        }
    }
    out
}

/// A node LP's verdict through the safety layer (#1953 NS bound, #1287/#1945 point
/// verification, #2163 snap check, C-14 Farkas verification). Shared by
/// [`solve_node`] and the HiGHS-search node evaluation, so both trust exactly the
/// same LP outcomes.
enum NodeLpVerdict {
    /// A safe bound over the box (solve space, without `obj_const`); `integral`: the
    /// vertex is integral and verified on the original rows and bounds.
    Bound { bound: f64, integral: bool },
    /// Optimal, but no safe bound could be taken: a verified integral vertex is
    /// offered as an incumbent candidate; the node is otherwise untrusted.
    Abstain { incumbent: Option<(Vec<f64>, f64)> },
    /// An integral vertex that fails verification: bound and point untrusted.
    UnverifiedPoint,
    /// An integral vertex whose integral realisation misses a row: the polished
    /// incumbent candidate and the column to branch on; the node keeps `bound`.
    SnapRefused {
        bound: f64,
        col: usize,
        incumbent: Option<(Vec<f64>, f64)>,
    },
    /// The Farkas ray verified: the box is empty.
    InfeasibleProved,
    /// An infeasibility that does not verify, an iteration limit or numerical
    /// trouble: no bound, never a fathom.
    Untrusted,
    /// The LP is unbounded.
    Unbounded,
}

/// [`node_lp`]'s result: the solve (`x` unscaled, `dual` in the solve space), the
/// unscaled row duals when the LP was optimal on a scaled matrix (else empty: use
/// `sol.dual`), and the verdict.
struct NodeLp {
    sol: crate::lp::simplex::LpSolve,
    rc_dual: Vec<f64>,
    verdict: NodeLpVerdict,
}

impl NodeLp {
    /// The unscaled row duals.
    fn rc_dual(&self) -> &[f64] {
        if self.rc_dual.is_empty() {
            &self.sol.dual
        } else {
            &self.rc_dual
        }
    }
}

/// Solve a node's LP over the box `full_l..full_u` (all working columns), warm from
/// `start` or, with no basis, as the root (root-cut basis, dual slack basis, cold),
/// and pass the outcome through the safety layer.
fn node_lp(ctx: &NodeCtx<'_>, start: Option<Basis>, full_l: &[f64], full_u: &[f64]) -> NodeLp {
    let full_l = full_l.to_vec();
    let full_u = full_u.to_vec();
    // Solve on the batch's shared (pre-scaled, when ill-conditioned) matrix. Only
    // the per-node bounds are scaled here; the matrix/objective/rhs were scaled
    // once for the whole batch. The basis is scaling-invariant, so a warm start
    // and the returned basis transfer across the original/scaled spaces; the
    // objective is invariant too. We unscale the primal `x` back to the original
    // space so everything downstream (separation, rounding, branching) is unchanged.
    // Lazily extend a basis stored before later cuts grew the matrix: the
    // appended cut slacks become basic (a valid, dual-repairable starting basis).
    let (sl, su) = match ctx.scaling {
        Some(s) => (s.scale_lower(&full_l), s.scale_upper(&full_u)),
        None => (full_l.clone(), full_u.clone()),
    };
    let _t_node = crate::profile::Timer::new(crate::profile::Phase::NodeLpSolve);
    let mut sol = match &start {
        Some(basis) => {
            let basis = extend_basis(basis.clone(), ctx.n_w);
            ctx.problem
                .solve_warm(&full_l, &full_u, &basis, ctx.simplex)
        }
        // The only node solved cold is the root. Prefer the root-cut loop's own
        // optimal basis (extended over any cuts added after its last solve): the
        // augmented LP is already solved there, so the root node just pivots in the
        // few trailing cut rows instead of re-deriving it. Failing that, try the
        // dual simplex from the slack basis (built from the unscaled working matrix
        // — scaling-invariant, dual feasibility preserved) before the cold primal,
        // the same covering-LP speedup the root-cut loop gets. The warm solve
        // re-verifies the start basis and cold-solves on any difficulty, so the
        // optimal objective — hence the node's bound — is identical either way; only
        // which optimal vertex is reached (and thus branching) can differ, exactly
        // as the existing slack-basis path already does. The batch CSC (`ctx.csc`)
        // is reused so this cold-root warm solve also skips the per-solve rebuild.
        None => {
            if let Some(rb) = ctx.root_warm_basis {
                let basis = extend_basis(rb.clone(), ctx.n_w);
                ctx.problem
                    .solve_warm(&full_l, &full_u, &basis, ctx.simplex)
            } else {
                match dual_slack_basis(
                    // The unscaled CSC of the working matrix (== `from_dense(a_w)`);
                    // dual_slack_basis reads only singleton structure + `c`, both
                    // scale-invariant, so this is bit-identical to the old dense arg.
                    ctx.csc_rc,
                    ctx.m_w,
                    ctx.n_w,
                    ctx.c_w,
                    &full_l,
                    &full_u,
                    ctx.simplex.tol,
                ) {
                    // Same pivot-bounded guard as `solve_lp_root` (#350): a qualifying
                    // slack basis whose dual solve then stalls on an ill-conditioned
                    // relaxation must fall back to the cold primal, not grind to the
                    // deadline.
                    Some(basis) => {
                        let warm = ctx.problem.solve_warm(
                            &full_l,
                            &full_u,
                            &basis,
                            &warm_root_opts(ctx.simplex, ctx.m_w, ctx.n_w),
                        );
                        match warm.status {
                            LpStatus::IterLimit | LpStatus::Numerical => {
                                ctx.problem.solve_cold(&full_l, &full_u, ctx.simplex)
                            }
                            _ => warm,
                        }
                    }
                    None => ctx.problem.solve_cold(&full_l, &full_u, ctx.simplex),
                }
            }
        }
    };
    // The box the node's NS bound is taken over: the node box, or (below) its full
    // tolerance relaxation when the LP had to be re-solved there.
    let mut bound_box: Option<(Vec<f64>, Vec<f64>)> = None;
    // #2225: the full tolerance relaxation, when the LP that came back infeasible was
    // solved over it (`DISCOPT_MILP_TOL_ROBUST_SIDED`).
    let mut farkas_box: Option<(Vec<f64>, Vec<f64>)> = None;
    // DISCOPT_MILP_TOL_ROBUST: an LP that is infeasible, but not robustly so, holds
    // no exact point yet may hold an acceptable one. Re-solve it over the rows
    // relaxed by their acceptance tolerance (each row's slack widened); that LP is a
    // relaxation of the node over the accepted set, so whatever it returns (an
    // optimum whose bound is valid there, or a ray tested below) replaces the exact
    // verdict.
    if tol_robust_enabled()
        && sol.status == LpStatus::Infeasible
        && !robust_infeasible(ctx, &sol.dual, &full_l, &full_u)
    {
        crate::profile::incr(crate::profile::Ctr::TolRobustRelaxedSolves);
        let solve = |l: &[f64], u: &[f64]| match &start {
            Some(basis) => {
                let basis = extend_basis(basis.clone(), ctx.n_w);
                ctx.problem.solve_warm(l, u, &basis, ctx.simplex)
            }
            None => ctx.problem.solve_cold(l, u, ctx.simplex),
        };
        // The candidate LP (half the slack tolerance) first; if it is empty too, the
        // full relaxation decides (its ray, if robust, fathoms; its optimum bounds
        // the node). The node keeps its ORIGINAL box for everything else, the
        // incumbent check above all; only the NS bound is taken over the full
        // relaxation (`bound_box`), so it holds for every acceptable point.
        if let Some((cl, cu)) = relax_row_slacks(ctx, &full_l, &full_u, false) {
            let mut alt = solve(&cl, &cu);
            let full_box = relax_row_slacks(ctx, &full_l, &full_u, true);
            if alt.status == LpStatus::Infeasible {
                if let Some((rl, ru)) = &full_box {
                    alt = solve(rl, ru);
                }
            }
            if alt.status == LpStatus::Optimal && full_box.is_some() {
                crate::profile::incr(crate::profile::Ctr::TolRobustRelaxedOptimal);
                sol = alt;
                bound_box = full_box;
            } else if alt.status == LpStatus::Infeasible {
                if tol_robust_sided_enabled() {
                    // #2225: the ray is of the LP over the full (sided) box; that box,
                    // not the node's, is what it can prove empty.
                    farkas_box = full_box;
                }
                sol = alt;
            }
        }
    }
    if let Some(s) = ctx.scaling {
        s.unscale_x(&mut sol.x);
        // NOTE (#1066): `sol.dual` deliberately stays in the SCALED space here. The
        // `LpStatus::Infeasible` arm below verifies the Farkas ray against the scaled
        // working CSC (`ctx.csc`, `ctx.sb`, `sl`/`su`) and unscaling it there would
        // mix coordinate systems, fail every verification, and stop the driver from
        // fathoming provably empty nodes. Reduced-cost fixing wants the unscaled
        // duals instead, so it unscales its own copy at the call site.
    }
    drop(_t_node);
    let sol = sol;
    let mut rc_dual: Vec<f64> = Vec::new();
    let full_l = &full_l[..];
    let full_u = &full_u[..];
    let verdict = match sol.status {
        LpStatus::Optimal => {
            let xs = &sol.x[..ctx.ns];
            // #1066: the solve exports the row duals in the scaled space (`ŷ`);
            // the NS bound and `reduced_cost_fix` read them against the UNSCALED
            // working matrix `ctx.csc_rc` / cost `ctx.c_w`, so map this copy back
            // with the same exact power-of-two factors `unscale_x` uses. `sol.dual`
            // itself is left scaled for the Farkas arm (see the note after the
            // node solve).
            if let Some(s) = ctx.scaling {
                rc_dual = sol.dual.clone();
                s.unscale_dual(&mut rc_dual);
            }
            let rc: &[f64] = if ctx.scaling.is_some() {
                &rc_dual
            } else {
                &sol.dual
            };
            // #1953: the node's bound. With the gate on, the NS safe bound from the
            // node's own dual over its box (capped at the vertex value); the vertex
            // value alone is only as good as the simplex's optimality test, and a
            // vertex the test passed early sits ABOVE the node's LP minimum.
            // A relaxed re-solve's LP value is not a bound over the acceptable
            // points, only its NS bound over `bound_box` is: require it.
            let node_lp_bound = if ns_node_bound_enabled() || bound_box.is_some() {
                match &bound_box {
                    Some((bl, bu)) => node_ns_bound(ctx, rc, bl, bu),
                    None => node_ns_bound(ctx, rc, full_l, full_u),
                }
                .map(|g| g.min(sol.obj))
            } else {
                Some(sol.obj)
            };
            match node_lp_bound {
                None => {
                    // No safe bound: the node goes back exactly as an `IterLimit` one
                    // (parent-floored -inf bound, untrusted point). A verified
                    // integral vertex is still a feasible point, so it is offered as
                    // an incumbent candidate, which the tree re-validates -- it just
                    // does not fathom the node.
                    crate::profile::incr(crate::profile::Ctr::NodeNsAbstain);
                    let incumbent = (feasible_integral(ctx, xs)
                        && incumbent_verified(ctx, full_l, full_u, &sol.x))
                    .then(|| (xs.to_vec(), sol.obj + ctx.obj_const));
                    NodeLpVerdict::Abstain { incumbent }
                }
                Some(node_lp_bound) => {
                    if ns_node_bound_enabled() {
                        crate::profile::incr(crate::profile::Ctr::NodeNsBound);
                    }
                    crate::profile::incr(crate::profile::Ctr::NodeLpOptimal);
                    crate::profile::incr_by(crate::profile::Ctr::NodeLpIters, sol.iters as u64);
                    if ctx
                        .inc_snapshot
                        .is_some_and(|inc| node_lp_bound + ctx.obj_const >= inc)
                    {
                        crate::profile::incr(crate::profile::Ctr::NodeLpOverInc);
                        crate::profile::incr_by(
                            crate::profile::Ctr::NodeLpItersOverInc,
                            sol.iters as u64,
                        );
                    }
                    // Fractionality of the value clamped to the node box, as HiGHS's
                    // `resolveLp` tests it (see `HighsEval::fractional_integers`): a
                    // vertex within the LP's tolerance outside an integral bound sits
                    // on that bound. The point still passes `point_verified` and the
                    // snap check below before it is offered or fathoms the node.
                    let integral = ctx.is_int.iter().enumerate().all(|(j, &it)| {
                        !it || frac(highs_branch::clamp_to_box(xs[j], full_l[j], full_u[j]))
                            <= INT_TOL
                    });
                    node_lp_optimal_verdict(ctx, &sol, full_l, full_u, node_lp_bound, integral)
                }
            }
        }
        LpStatus::Infeasible => {
            // C-14: the simplex reports `Infeasible` with a Farkas *dual ray
            // candidate* in `sol.dual` (contract: `lp/simplex/mod.rs`), sound only
            // once the caller verifies it. Fathoming on the status alone can drop a
            // node — possibly containing the optimum — when a numerically tight
            // phase-1 artificial sum trips the absolute threshold on a feasible box.
            // Verify the ray (`g0(±y) > margin`, a weak-duality certificate of
            // emptiness) on the *scaled solve-space* data — where the ray lives —
            // before pruning. The safe-bound identity is invariant under
            // equilibration (`scaling.rs`), so the scaled-space verdict equals the
            // original-space one. On verification failure the box is NOT provably
            // empty: never fathom -- the node goes back untrusted (a raw -inf,
            // non-pruning bound) so it is branched/re-solved and the optimum can
            // never be silently cut (same sound handling as the IterLimit /
            // Numerical arm). A sound infeasible LP always exports a verifiable
            // ray, so this costs one mat-vec and never changes a correct fathom.
            // T3b5: farkas check on the SCALED working CSC (`ctx.csc`; the dual/ray
            // and `sl`/`su`/`ctx.sb` are all in scaled space, as `ctx.sa` was).
            // DISCOPT_MILP_TOL_ROBUST: only a ray that survives every row's acceptance
            // tolerance fathoms (an exact-only one left the node above re-solved).
            let proved = if let Some((fl, fu)) = &farkas_box {
                // #2225: the full box's LP is infeasible. Its rows are exact and every
                // row's acceptance tolerance is in its slack's box, so a ray verified
                // over that box proves no acceptable point exists in the node.
                let r = robust_infeasible(ctx, &sol.dual, full_l, full_u)
                    || farkas_box_infeasible(ctx, &sol.dual, fl, fu);
                crate::profile::incr(if r {
                    crate::profile::Ctr::TolRobustSidedProved
                } else {
                    crate::profile::Ctr::TolRobustSidedRefused
                });
                r
            } else if tol_robust_enabled() {
                let r = robust_infeasible(ctx, &sol.dual, full_l, full_u);
                if !r {
                    crate::profile::incr(crate::profile::Ctr::TolRobustFarkasRefused);
                }
                r
            } else {
                verify_farkas_infeasible_csc(&sol.dual, ctx.csc, ctx.sb, &sl, &su, ctx.m_w, ctx.n_w)
            };
            if proved {
                // highs-parity P4.7 entry (counters only): how many LOCAL bound
                // changes (node bound tighter than the root's, on the side the ray
                // uses) this infeasibility proof rests on. Scaling is positive, so
                // the sign and support of (A^T y)_j are the same in both spaces.
                // The smaller count over the two ray orientations is taken.
                if crate::profile::enabled() {
                    let rcs: Vec<f64> = (0..ctx.ns).map(|j| ctx.csc.dot(j, &sol.dual)).collect();
                    let big = rcs.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                    let count = |sgn: f64| {
                        rcs.iter()
                            .enumerate()
                            .filter(|&(j, &r)| {
                                let r = sgn * r;
                                (r > 1e-9 * big && full_u[j] < ctx.u_w[j] - 1e-9)
                                    || (r < -1e-9 * big && full_l[j] > ctx.l_w[j] + 1e-9)
                            })
                            .count() as u64
                    };
                    let k = count(1.0).min(count(-1.0));
                    crate::profile::incr(crate::profile::Ctr::ConflictInfeasNodes);
                    crate::profile::incr_by(crate::profile::Ctr::ConflictLocalBoundsSum, k);
                    if k <= 10 {
                        crate::profile::incr(crate::profile::Ctr::ConflictSmall);
                    }
                }
                NodeLpVerdict::InfeasibleProved
            } else {
                NodeLpVerdict::Untrusted
            }
        }
        LpStatus::Unbounded => NodeLpVerdict::Unbounded,
        // Cannot trust this LP's bound: never prune off it (could drop the optimum).
        LpStatus::IterLimit | LpStatus::Numerical => NodeLpVerdict::Untrusted,
    };
    NodeLp {
        sol,
        rc_dual,
        verdict,
    }
}

/// The verdict on an optimal node LP with a safe bound: the integral-vertex checks.
fn node_lp_optimal_verdict(
    ctx: &NodeCtx<'_>,
    sol: &crate::lp::simplex::LpSolve,
    full_l: &[f64],
    full_u: &[f64],
    bound: f64,
    integral: bool,
) -> NodeLpVerdict {
    // #1287/#1945: an integral vertex is promoted to the incumbent by the tree,
    // so its original rows AND bounds must hold verifiably. One that fails is
    // handled like a failed LP: its bound and point are both untrusted.
    if integral && !point_verified(ctx, full_l, full_u, &sol.x) {
        return NodeLpVerdict::UnverifiedPoint;
    }
    // #2163 (the driver side of #1414): the vertex verifies as computed,
    // but the point it CLAIMS is its integral realisation, and that one
    // may miss a row -- a binary at `1 - 5.3e-6` on a big-M row with
    // `M ~ 30` buys ~3e-6 of slack. Fathoming here certified the slack:
    // on a CMIR-augmented knapsack the driver reported `Optimal` at
    // 36.929960309 against a true optimum of 36.929960372, and on a trained
    // ReLU big-M MILP the adopted vertex was refused by `verify_point` and
    // the solve came back `feasible`. Do what the Python tree does for the
    // same class: offer the fixed-integer polish of the vertex as an
    // incumbent (verified, exact integers), and hand the node back with a
    // branch hint on the column whose rounding moved furthest. The node
    // keeps its OWN LP bound: that bound is a valid bound over the box
    // whether or not the vertex is integral (an untrusted `-inf` handback
    // left the root with no dual bound at all -- #2165 review). The tree
    // never fathoms a node whose hinted column is not exactly integral
    // (`process_evaluated`, #2163), so it branches; the child that fixes
    // the column settles it with its own LP. Branching is always a valid
    // cover; the domain strictly shrinks, so the search terminates.
    if integral {
        if let Some(zs) = snap_integral(ctx, &sol.x) {
            if !point_verified(ctx, full_l, full_u, &zs) {
                crate::profile::incr(crate::profile::Ctr::DriverIncumbentSnapRefused);
                let mut col = None;
                let mut moved = 0.0f64;
                for (j, (&is_int, (&zj, &xj))) in ctx
                    .heur_is_int
                    .iter()
                    .zip(zs.iter().zip(&sol.x))
                    .enumerate()
                {
                    let d = (zj - xj).abs();
                    if is_int && d > moved {
                        moved = d;
                        col = Some(j);
                    }
                }
                if let Some(col) = col {
                    let incumbent = polish_integral_vertex(ctx, full_l, full_u, &sol.x, &sol.basis)
                        .map(|(xp, vp)| (xp[..ctx.ns].to_vec(), vp));
                    return NodeLpVerdict::SnapRefused {
                        bound,
                        col,
                        incumbent,
                    };
                }
            }
        }
    }
    NodeLpVerdict::Bound { bound, integral }
}

/// Verify a Farkas infeasibility certificate for the LP `{ A x = b, l ≤ x ≤ u }`.
///
/// The simplex exports `y` (length `m`) on `LpStatus::Infeasible` as a *candidate*
/// dual ray (contract in `lp/simplex/mod.rs`); this is the caller-side check the
/// contract requires before an infeasible fathom is trusted. By Farkas' lemma /
/// weak duality, the box is provably empty iff the objective-free safe bound
///
/// ```text
///     g0(y) = bᵀy + Σⱼ min_{zⱼ∈[lⱼ,uⱼ]} (−Aᵀy)ⱼ zⱼ
/// ```
///
/// is strictly positive for `y` or `−y` (the ray sign the simplex returns is not
/// fixed): `g0 > 0` means every point of the box violates `Σ yᵢ(Aᵢx − bᵢ) = 0`, so
/// no `x` in the box satisfies `Ax = b`. `g0(y) ≤ 0 ≤ g0` by weak duality for any
/// feasible LP, so a positive value can only arise when the feasible set is truly
/// empty — the check never false-certifies emptiness.
///
/// The margin is scaled by the magnitudes entering `g0` (‖b‖∞ and the max
/// per-column box contribution) so a genuinely-empty box clears it while a ray that
/// only grazes zero — the numerically-tight case C-14 is about — does not, forcing
/// the caller to keep (branch) the node instead of fathoming it.
///
/// Columns with an infinite bound on the contributing side yield `−∞` (that column
/// cannot help certify emptiness); such a `g0` is `≤ 0` and correctly fails to
/// certify. Runs on the scaled solve-space data (`sa`, `sb`, scaled `l`/`u`), where
/// the returned ray lives; the safe-bound identity is invariant under
/// equilibration, so the verdict matches the original space.
#[allow(dead_code)] // retained as the differential oracle for the CSC port (tests)
fn verify_farkas_infeasible(
    y: &[f64],
    a: &[f64],
    b: &[f64],
    l: &[f64],
    u: &[f64],
    m: usize,
    n: usize,
) -> bool {
    // No certificate exported ⇒ cannot verify ⇒ do not trust the fathom.
    if y.len() != m || m == 0 {
        return false;
    }
    farkas_safe_bound(y, a, b, l, u, m, n) || {
        let neg: Vec<f64> = y.iter().map(|v| -v).collect();
        farkas_safe_bound(&neg, a, b, l, u, m, n)
    }
}

/// Objective-free safe bound `g0(y) = bᵀy + Σⱼ min_box((−Aᵀy)ⱼ zⱼ)`, returning
/// `true` iff it clears a magnitude-scaled positive margin — a rigorous certificate
/// that `{Ax=b, l≤x≤u}` is empty for this `y`.
///
/// A column open to ±∞ can only contribute a finite term when its reduced cost
/// `(Aᵀy)ⱼ` is zero; the warm-simplex ray carries rounding noise there, so a reduced
/// cost within a ray-scaled tolerance of zero is treated as exactly zero (otherwise a
/// `1e-18` dribble would send `g0` to `−∞` and reject a valid certificate). A reduced
/// cost genuinely past that tolerance toward an infinite bound does push `g0` to
/// `−∞`: this ray cannot certify emptiness and the caller keeps the node.
#[allow(dead_code)] // retained as the differential oracle for the CSC port (tests)
fn farkas_safe_bound(
    y: &[f64],
    a: &[f64],
    b: &[f64],
    l: &[f64],
    u: &[f64],
    m: usize,
    n: usize,
) -> bool {
    // Reduced-cost zero-tolerance, scaled by the ray magnitude so it tracks the
    // noise floor of `Aᵀy` rather than being an absolute constant.
    let ynorm = y.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let rc_tol = 1e-7 * ynorm.max(1.0);
    let mut g = 0.0f64;
    let mut scale = 0.0f64; // running magnitude of the terms, for the margin
    for i in 0..m {
        g += b[i] * y[i];
        scale = scale.max((b[i] * y[i]).abs());
    }
    for j in 0..n {
        let mut aty = 0.0f64;
        for i in 0..m {
            aty += a[i * n + j] * y[i];
        }
        let mut rc = -aty; // objective is zero: reduced cost is −(Aᵀy)ⱼ
        if rc.abs() <= rc_tol {
            rc = 0.0;
        }
        let term = if rc > 0.0 {
            if l[j] <= -INF {
                return false; // genuine −∞ contribution ⇒ this y can't certify
            }
            rc * l[j]
        } else if rc < 0.0 {
            if u[j] >= INF {
                return false;
            }
            rc * u[j]
        } else {
            0.0
        };
        g += term;
        scale = scale.max(term.abs());
    }
    // Magnitude-scaled margin: a genuinely-empty box clears `g0 > 0` with room to
    // spare, while a ray grazing zero on a numerically-tight feasible box does not.
    let margin = 1e-9 * scale.max(1.0);
    g > margin
}

/// CSC port of [`farkas_safe_bound`] (docs/dev/sparse-milp-plan.md T3b1). Bit-identical:
/// the only matrix use is `(Aᵀy)ⱼ`, which `csc.dot(j, y)` computes as the same sum of
/// the same nonzero products (multiplication commutes; structural zeros add `0.0`
/// exactly; CSC preserves ascending row order). Never materializes the dense matrix.
#[allow(dead_code)] // wired into the driver at T3b5
fn farkas_safe_bound_csc(
    y: &[f64],
    csc: &SparseCols,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    m: usize,
    n: usize,
) -> bool {
    let ynorm = y.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let rc_tol = 1e-7 * ynorm.max(1.0);
    let mut g = 0.0f64;
    let mut scale = 0.0f64;
    for i in 0..m {
        g += b[i] * y[i];
        scale = scale.max((b[i] * y[i]).abs());
    }
    for j in 0..n {
        let aty = csc.dot(j, y);
        let mut rc = -aty;
        if rc.abs() <= rc_tol {
            rc = 0.0;
        }
        let term = if rc > 0.0 {
            if l[j] <= -INF {
                return false;
            }
            rc * l[j]
        } else if rc < 0.0 {
            if u[j] >= INF {
                return false;
            }
            rc * u[j]
        } else {
            0.0
        };
        g += term;
        scale = scale.max(term.abs());
    }
    let margin = 1e-9 * scale.max(1.0);
    g > margin
}

/// CSC port of [`verify_farkas_infeasible`].
#[allow(dead_code)] // wired into the driver at T3b5
fn verify_farkas_infeasible_csc(
    y: &[f64],
    csc: &SparseCols,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    m: usize,
    n: usize,
) -> bool {
    if y.len() != m || m == 0 {
        return false;
    }
    farkas_safe_bound_csc(y, csc, b, l, u, m, n) || {
        let neg: Vec<f64> = y.iter().map(|v| -v).collect();
        farkas_safe_bound_csc(&neg, csc, b, l, u, m, n)
    }
}

/// Limited strong branching. For the *unreliable* fractional candidates (those
/// whose pseudocosts aren't trusted yet), probe both child bounds with a warm
/// dual re-solve from the node's basis and pick the variable with the best
/// product score `max(Δ↓,ε)·max(Δ↑,ε)` (an infeasible child scores high — it
/// prunes immediately). Returns the chosen structural variable, if any, and the
/// simplex pivots spent. Cheap because each probe is a few warm pivots, and it
/// tapers automatically as pseudocosts mature past the reliability threshold.
fn strong_branch(
    ctx: &NodeCtx<'_>,
    orig_l: &[f64],
    orig_u: &[f64],
    basis: &Basis,
    x: &[f64],
    node_obj: f64,
    cands: &[(usize, f64, u32, f64)],
) -> (Option<usize>, usize, Vec<SbObservation>, usize) {
    let simplex = ctx.simplex;
    let mut n_probes = 0usize;
    // Unreliable candidates, most-fractional (nearest 0.5) first.
    let mut cand: Vec<(usize, f64)> = cands
        .iter()
        .filter(|c| c.2 < ctx.reliability)
        .map(|c| (c.0, c.1))
        .collect();
    if cand.is_empty() {
        return (None, 0, Vec::new(), 0);
    }
    cand.sort_by(|a, c| {
        (c.1 - 0.5)
            .abs()
            .partial_cmp(&(a.1 - 0.5).abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if ctx.opts.branch_rule != crate::bnb::branching::BranchRule::Strong {
        cand.truncate(ctx.opts.sb_max_cands.max(1));
    }

    const INFEAS_DELTA: f64 = 1e7; // a pruned child is a strong branching signal
    let eps = 1e-6;
    // Every probe re-optimizes from the *same* node basis on the *same* matrix,
    // differing only in one bound. Prepare (factorize + verify dual feasibility)
    // that basis once on the batch's pre-scaled matrix (`ctx.sa`/`sc`/`sb`); each
    // probe then clones the pristine factorization instead of refactorizing the
    // identical basis ~2·max_cands times. Branching bounds (floor/ceil of the
    // fractional value) are set in the original space, then scaled to match. The
    // basis is scaling-invariant and the objective gap `obj − node_obj` is
    // invariant, so scores match an unscaled probe — and a wrong score could only
    // pick a worse branching variable, never an unsound bound. If the basis is not
    // warm-startable, fall back to a per-probe scaled warm solve.
    let mut l = orig_l.to_vec();
    let mut u = orig_u.to_vec();
    let scale_bounds = |l: &[f64], u: &[f64]| -> (Vec<f64>, Vec<f64>) {
        match ctx.scaling {
            Some(s) => (s.scale_lower(l), s.scale_upper(u)),
            None => (l.to_vec(), u.to_vec()),
        }
    };
    // Reference scaled bounds (the node's own) at which the basis is dual-feasible.
    let (ref_l, ref_u) = scale_bounds(orig_l, orig_u);
    let prep_view = LpView {
        // T3b3: strong branching solves only through `PreparedDual`/`solve_lp_warm_scaled_csc`,
        // which read the matrix from `ctx.csc`, never `LpView.a`. The `.a` is vestigial —
        // pass an empty slice so this path carries no dense-matrix dependency.
        a: &[],
        m: ctx.m_w,
        n: ctx.n_w,
        c: ctx.sc,
        l: &ref_l,
        u: &ref_u,
    };
    let prepared = PreparedDual::prepare(&prep_view, basis, simplex, ctx.csc);
    // #1945: both arms are verified against the ORIGINAL data (`l`, `u` are the
    // probe's original-space bounds).
    let probe = |l: &[f64], u: &[f64]| -> crate::lp::simplex::LpSolve {
        match &prepared {
            Some(p) => {
                let (sl, su) = scale_bounds(l, u);
                let sol = if sb_armed_enabled() {
                    p.reoptimize_armed(&sl, &su, ctx.sb, basis, simplex)
                } else {
                    p.reoptimize(&sl, &su, ctx.sb, simplex)
                };
                ctx.problem.verify(sol, l, u, Some(basis), simplex)
            }
            None => ctx.problem.solve_warm(l, u, basis, simplex),
        }
    };
    let mut best: Option<usize> = None;
    let mut best_score = f64::NEG_INFINITY;
    let mut pivots = 0usize;
    // Exact pseudocost samples harvested from the probes: `(var, frac, Δobj,
    // is_down)`. Each optimal probe *is* a pseudocost observation (the canonical
    // reliability-branching feedback); recording them lets a variable reach the
    // reliability threshold and drop out of strong branching at later nodes,
    // instead of being re-probed every time it turns up fractional. Infeasible /
    // non-optimal probes are excluded — a pruned child is a branching signal, not
    // a finite degradation sample, and feeding it would corrupt the average.
    let mut obs: Vec<SbObservation> = Vec::new();
    for (idx, _f) in cand {
        // Past the solve's deadline, stop probing and branch on the best candidate so
        // far: only the branching variable can change, never a bound. Measured (gap
        // plan §12.7): with `DISCOPT_MILP_ROOT_CMIR`'s dense root rows, 8 strong-branch
        // calls took 33.7 s and a 20 s solve returned at 39.5 s, because the deadline
        // was only checked once per node, before probing began.
        if ctx.deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            crate::profile::incr(crate::profile::Ctr::StrongBranchDeadlineStop);
            break;
        }
        let xi = x[idx];
        let (lo0, hi0) = (orig_l[idx], orig_u[idx]);
        let frac = xi - xi.floor();

        // Down branch: x_idx ≤ floor(x_idx).
        u[idx] = xi.floor();
        let dn = probe(&l, &u);
        n_probes += 1;
        u[idx] = hi0;
        pivots += dn.iters;
        let d_dn = match dn.status {
            LpStatus::Optimal => {
                let d = (dn.obj - node_obj).max(0.0);
                obs.push((idx, frac, d, true));
                d
            }
            LpStatus::Infeasible => INFEAS_DELTA,
            _ => 0.0,
        };

        // Up branch: x_idx ≥ ceil(x_idx).
        l[idx] = xi.ceil();
        let up = probe(&l, &u);
        n_probes += 1;
        l[idx] = lo0;
        pivots += up.iters;
        let d_up = match up.status {
            LpStatus::Optimal => {
                let d = (up.obj - node_obj).max(0.0);
                obs.push((idx, frac, d, false));
                d
            }
            LpStatus::Infeasible => INFEAS_DELTA,
            _ => 0.0,
        };

        let score = d_dn.max(eps) * d_up.max(eps);
        if score > best_score {
            best_score = score;
            best = Some(idx);
        }
    }
    (best, pivots, obs, n_probes)
}

/// Opt-out (`DISCOPT_MILP_RC_FIX_REFACTOR=1`) that forces reduced-cost fixing to
/// re-derive the node duals from a fresh sparse LU instead of reusing the ones the
/// LP solve already exported. Off by default; it exists so the reuse path and the
/// legacy refactor path can be run against each other on the same binary (the
/// differential test in this module, and any interleaved A/B timing per CLAUDE.md §9).
/// Whether objective-lattice fathoming is active (`DISCOPT_OBJ_INTEGRALITY`,
/// default ON; set to `0` for the legacy incumbent-only cutoff).
///
/// A bound-changing lever, so it ships with the CLAUDE.md §5 opt-out intact: the
/// OFF arm is the exact pre-change search, which is what the differential panel
/// A/Bs against.
fn obj_integrality_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("DISCOPT_OBJ_INTEGRALITY")
            .is_ok_and(|v| matches!(v.trim(), "0" | "false" | "no"))
    })
}

/// Whether a costed *continuous* objective column may be resolved through an
/// equality row that pins it to integer columns (`DISCOPT_OBJ_LATTICE_SUBST`,
/// default ON; set to `0` for the legacy detector-only lattice).
///
/// Bound-changing, so it shipped behind a default-OFF opt-in until a differential
/// panel cleared both CLAUDE.md §5 bars; it graduated default-ON on that panel
/// (44 MIPLIB instances, 20 s each, arms interleaved per instance: 83 incumbents
/// independently feasibility-verified, zero cert violations, 25/44 solved vs
/// 23/44 with none lost, both-solved wall -11.6% and nodes -7.8%, and among the
/// 21 instances neither arm closed the dual bound improved on 6 and worsened on
/// none). The `=0`
/// opt-out and the legacy path stay intact: with it set, the base detector's
/// result is what reaches the tree, bit-identical to the pre-change search.
///
/// Read fresh on every solve rather than cached in a `OnceLock`. A cached read is
/// what a differential panel cannot survive: the first solve in the process fixes
/// the arm for every later one, so the ON arm silently runs the OFF code and the
/// panel reports a tidy table of a comparison that never happened. That is exactly
/// how the first attempt at this panel came back with both arms at an identical
/// 313,441 nodes. One `getenv` per solve is not measurable.
///
/// An unrecognized value is a hard **refusal**, for the same reason: a panel that
/// exports `DISCOPT_OBJ_LATTICE_SUBST=on` and is quietly handed the OFF arm
/// measures nothing and reads as a result.
/// `DISCOPT_MILP_OBJ_LATTICE_INTERVAL` (default ON since its 2026-11-12 panel;
/// `=0` opts out): the objective lattice may resolve a costed continuous column
/// bounded by inequalities against lattice columns (`obj_integral::interval_lattice`;
/// b-ball, and 7 of the 240 MIPLIB 2017 benchmark instances by a static census).
/// Such a lattice holds at some optimum only, and the fathoming cutoff accounts for
/// an off-lattice incumbent (`TreeManager::cutoff_for`). Panel (62 rows, 20 s): 51 ->
/// 52 certified (+b-ball, 20.1 -> 0.3 s), 0 violations. Garbage is refused.
fn obj_lattice_interval_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_OBJ_LATTICE_INTERVAL") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            "" => true,
            other => panic!(
                "DISCOPT_MILP_OBJ_LATTICE_INTERVAL={other:?} is not recognized (expected 1 or 0)"
            ),
        },
    }
}

fn obj_lattice_subst_enabled() -> bool {
    match std::env::var("DISCOPT_OBJ_LATTICE_SUBST") {
        Err(_) => true,
        Ok(v) => match parse_obj_lattice_subst_flag(&v) {
            Ok(on) => on,
            Err(msg) => panic!("{msg}"),
        },
    }
}

/// Parse a `DISCOPT_OBJ_LATTICE_SUBST` value. Pure so the refusal can be asserted
/// directly rather than by setting a process-wide variable (CLAUDE.md §6).
fn parse_obj_lattice_subst_flag(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        // An empty value is how a shell spells "unset", so it takes the default
        // rather than silently meaning the opposite arm.
        "" => Ok(true),
        "0" | "false" | "no" => Ok(false),
        "1" | "true" | "yes" => Ok(true),
        other => Err(format!(
            "DISCOPT_OBJ_LATTICE_SUBST={other:?} is not recognized (expected \
             1/true/yes or 0/false/no). Refusing rather than silently picking an arm."
        )),
    }
}

fn rc_fix_force_refactor() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DISCOPT_MILP_RC_FIX_REFACTOR").is_ok_and(|v| v.trim() == "1"))
}

/// Reduced-cost (objective) fixing at a node. Given the node's optimal basis,
/// its LP dual bound `node_obj` (= `z`), and the incumbent `incumbent` (= `U`,
/// both in the engine's minimize sense), tighten each nonbasic integer
/// variable's bound: a variable at its lower bound with reduced cost `d > 0` can
/// rise at most `⌊(U − z)/d⌋` units before the objective reaches `U`, so any
/// improving solution keeps it within that — symmetrically at the upper bound.
///
/// Duals are recovered from the (scaling-invariant) basis on the **unscaled**
/// working matrix: solve `Bᵀ y = c_B`, then `d_j = c_j − A_jᵀ y`. Returns the
/// tightened structural bounds `(l, u)` when anything changed, else `None`.
///
/// Sound: it only ever removes solutions whose objective is `≥ U` (no better than
/// the incumbent). A small positive slack on the gap and an inward integer floor
/// keep numerical error on the *safe* side (never fixing out an improving point);
/// a singular/ill-conditioned basis solve returns `None` (no fixing).
///
/// The gap slack is **not** on its own enough, and #1409 is the measurement that
/// says so: it is relative to the *gap*, while the dominant error is relative to the
/// *divisor* `d_j`, which is a cancelling difference whose round-off is bounded by
/// `S_j = |c_j| + Σ|a_ij y_i|` rather than by `|d_j|`. Overstating `|d_j|` shrinks
/// `⌊gap/|d_j|⌋`, so the two errors are not in the same currency and the wrong one
/// was being covered. On the #1409 witness (`S_j = 2e14`, `d_j = 1e7`) the computed
/// divisor was high by 6.25e-3, turning a valid `maxk = 3` into `2` and excluding a
/// point that beat the incumbent by 9.37e-3 — 9374× the solver's absolute tolerance
/// — while the slack supplied a relative widening of only 3.3e-14. The divisor is
/// therefore deflated toward zero by its own error bound before the division, and a
/// column whose reduced-cost *sign* is unresolved at its own scale is skipped.
#[allow(clippy::too_many_arguments)]
fn reduced_cost_fix(
    sp: &SparseCols,
    m: usize,
    c: &[f64],
    basis: &Basis,
    dual: &[f64],
    node_obj: f64,
    incumbent: f64,
    l: &[f64],
    u: &[f64],
    ns: usize,
    is_int: &[bool],
    tol: f64,
) -> Option<(Vec<f64>, Vec<f64>)> {
    if !incumbent.is_finite() || m == 0 {
        return None;
    }
    // Gap U − z, with a small positive slack so floating-point noise can only
    // *loosen* the fixing (never cut an improving solution).
    let gap = (incumbent - node_obj) + 1e-6 * (1.0 + incumbent.abs());
    if gap <= 0.0 {
        return None; // node should be pruned anyway; nothing improving here
    }

    // Node duals `y = B⁻ᵀ c_B`. The LP solve already computed exactly this vector
    // from its own final factorization and exported it as `LpSolve::dual` (both the
    // warm dual and the cold primal fill it on `Optimal`), so #1066 takes it as-is
    // instead of rebuilding the basis' sparse LU from scratch. That rebuild was a
    // second full factorization *per node* — on rsyn0820m02m it was 47% of every LU
    // factorization in the solve — spent recomputing a value already in hand.
    //
    // The fallback below is not dead: `dual` is empty when the solve's own btran
    // failed, and `DISCOPT_MILP_RC_FIX_REFACTOR=1` forces it so the two paths can be
    // differentially tested against each other. It uses the *sparse* LU (factorize
    // O(nnz) + btran), not a dense m×m refactor: the earlier dense `solve_dense` was
    // O(m³) per node, trivial on few-row knapsacks but ruinous on 800–1500-row
    // covering LPs. Either way the basis is scaling-invariant and `sp`/`c` are
    // unscaled, so `y` is the unscaled dual the integer bound fixing needs, and a
    // singular basis ⇒ `None` (sound: just no fixing).
    let y: Vec<f64> =
        if !rc_fix_force_refactor() && dual.len() == m && dual.iter().all(|v| v.is_finite()) {
            crate::profile::incr(crate::profile::Ctr::RcFixDualReuse);
            dual.to_vec()
        } else {
            crate::profile::incr(crate::profile::Ctr::RcFixRefactor);
            let mut lu = FeralLU::new();
            let cols: Vec<Vec<(usize, f64)>> = basis
                .basic_vars
                .iter()
                .map(|&bv| {
                    let (rows, vals) = sp.col(bv);
                    rows.iter().zip(vals).map(|(&r, &v)| (r, v)).collect()
                })
                .collect();
            if lu.factorize_sparse(m, &cols).is_err() {
                return None;
            }
            let mut y: Vec<f64> = basis.basic_vars.iter().map(|&bv| c[bv]).collect();
            if lu.btran(&mut y).is_err() || !y.iter().all(|v| v.is_finite()) {
                return None;
            }
            y
        };

    let mut new_l = l[..ns].to_vec();
    let mut new_u = u[..ns].to_vec();
    let mut changed = false;
    for j in 0..ns {
        if !is_int[j] || basis.col_status[j] == BASIC {
            continue;
        }
        // Reduced cost d_j = c_j − A_jᵀ y (sparse dot over column j's nonzeros),
        // carrying the magnitude sum its round-off is bounded by. `d_j` is a
        // cancelling difference, so `|d_j|` says nothing about its own accuracy:
        // the error is governed by `S_j = |c_j| + Σ|a_ij y_i|` (#1409).
        let (dot, dot_abs, nnz) = sp.dot_with_magnitude(j, &y);
        let dj = c[j] - dot;
        let s_j = c[j].abs() + dot_abs;
        // The divisor must be deflated *toward zero* before dividing: overstating
        // `|d_j|` shrinks `⌊gap/|d_j|⌋` and can land it a whole integer low, which
        // fixes an improving point out of the box. The gap's own `1e-6` relative
        // slack cannot cover this — it is relative to the *gap*, this error is
        // relative to the *divisor*, and on the #1409 witness the divisor error was
        // four orders of magnitude the wider of the two. `None` means the sign of
        // `d_j` is not resolved at this column's scale, so no fixing is justified.
        let Some(dj_safe) = crate::numeric::deflated_magnitude(dj, s_j, nnz) else {
            continue;
        };
        // `tol` is unchanged (#1397's non-goal: the yardstick changes, never the
        // tolerance) — it is now applied to the deflated magnitude, which is the
        // quantity the division actually rests on.
        if dj_safe <= tol {
            continue;
        }
        match basis.col_status[j] {
            x if x == AT_LOWER && dj > 0.0 => {
                let maxk = (gap / dj_safe).floor();
                let nu = new_l[j] + maxk;
                if nu < new_u[j] - 0.5 {
                    new_u[j] = nu;
                    changed = true;
                }
            }
            x if x == AT_UPPER && dj < 0.0 => {
                let maxk = (gap / dj_safe).floor();
                let nl = new_u[j] - maxk;
                if nl > new_l[j] + 0.5 {
                    new_l[j] = nl;
                    changed = true;
                }
            }
            _ => {}
        }
    }
    if changed {
        Some((new_l, new_u))
    } else {
        None
    }
}

/// Append `cuts` (each `coeffs·x ≥ rhs`, coeffs length `n_w`) to the working LP
/// as `coeffs·x − s = rhs` surplus rows (`s ≥ 0`), growing the dense matrix and
/// the bound/cost/integrality vectors. Returns the new `(m, n)`.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)] // retained as the differential oracle for the CSC port (tests)
fn augment_with_cuts(
    a_w: &mut Vec<f64>,
    b_w: &mut Vec<f64>,
    c_w: &mut Vec<f64>,
    l_w: &mut Vec<f64>,
    u_w: &mut Vec<f64>,
    is_int_full: &mut Vec<bool>,
    m_w: usize,
    n_w: usize,
    cuts: &[GomoryCut],
) -> (usize, usize) {
    let k = cuts.len();
    if k == 0 {
        return (m_w, n_w);
    }
    let _t = crate::profile::Timer::new(crate::profile::Phase::Augment);
    let (m_old, n_old) = (m_w, n_w);
    let (m_new, n_new) = (m_old + k, n_old + k);
    let mut a_new = vec![0.0; m_new * n_new];
    for i in 0..m_old {
        a_new[i * n_new..i * n_new + n_old].copy_from_slice(&a_w[i * n_old..(i + 1) * n_old]);
    }
    for (ci, cut) in cuts.iter().enumerate() {
        let row = m_old + ci;
        let w = cut.coeffs.len().min(n_old);
        a_new[row * n_new..row * n_new + w].copy_from_slice(&cut.coeffs[..w]);
        a_new[row * n_new + n_old + ci] = -1.0; // surplus: coeffs·x − s = rhs
        b_w.push(cut.rhs);
        c_w.push(0.0);
        l_w.push(0.0);
        u_w.push(INF);
        is_int_full.push(false);
    }
    *a_w = a_new;
    (m_new, n_new)
}

/// CSC analogue of [`augment_with_cuts`]'s MATRIX augmentation (docs/dev/sparse-milp-plan.md,
/// T3): append `k` cut rows and `k` surplus-slack columns to a column-major matrix,
/// producing EXACTLY the nonzeros `from_dense(augment_with_cuts(dense,..))` would.
/// Bit-identical by construction and `O(nnz + cut_nnz)` — never materializes the dense
/// `m×n` matrix, which is what lets the driver drop the dense `a_w` at T3b. The caller
/// appends to `b/c/l/u/is_int` itself (those are independent of the matrix layout).
#[allow(dead_code)] // wired into the driver at T3b (replaces the dense a_w path)
fn augment_cols_with_cuts(sp: &SparseCols, m: usize, n: usize, cuts: &[GomoryCut]) -> SparseCols {
    let k = cuts.len();
    if k == 0 {
        return sp.clone();
    }
    let (col_ptr, row_idx, vals) = sp.raw();
    let mut new_col_ptr: Vec<usize> = Vec::with_capacity(n + k + 1);
    let mut new_row_idx: Vec<usize> = Vec::with_capacity(row_idx.len() + n * k + k);
    let mut new_vals: Vec<f64> = Vec::with_capacity(vals.len() + n * k + k);
    new_col_ptr.push(0);
    for j in 0..n {
        // Existing entries (rows 0..m, already sorted ascending) …
        for idx in col_ptr[j]..col_ptr[j + 1] {
            new_row_idx.push(row_idx[idx]);
            new_vals.push(vals[idx]);
        }
        // … then this column's coefficient in each cut row (rows m..m+k, strictly
        // greater, so the column stays row-sorted). Matches the dense path's
        // `coeffs[..min(len, n)]`: columns j >= cut.coeffs.len() contribute nothing.
        for (ci, cut) in cuts.iter().enumerate() {
            if let Some(&v) = cut.coeffs.get(j) {
                if v != 0.0 {
                    new_row_idx.push(m + ci);
                    new_vals.push(v);
                }
            }
        }
        new_col_ptr.push(new_row_idx.len());
    }
    // Surplus slack columns n..n+k: a singleton `-1.0` at the cut's row.
    for ci in 0..k {
        new_row_idx.push(m + ci);
        new_vals.push(-1.0);
        new_col_ptr.push(new_row_idx.len());
    }
    SparseCols::from_csc(new_col_ptr, new_row_idx, new_vals)
}
/// Row-major structural block of the base matrix, plus each base row's rhs and
/// the coefficient on that row's own slack column. Built once per solve and used
/// to rewrite cut coefficients out of slack space (`substitute_slacks_to_structural`).
struct BaseRows {
    /// CSR over structural columns only (`0..ns`) for rows `0..m_base`.
    ptr: Vec<usize>,
    idx: Vec<usize>,
    val: Vec<f64>,
    /// `b_w[r]` for each base row.
    rhs: Vec<f64>,
    /// Coefficient of column `ns + r` in row `r` (the `-1` of the `[A | -I]`
    /// convention), or `None` when that column is not a clean singleton for the
    /// row — in which case rows are not substitutable and the cut is dropped.
    slack_coef: Vec<Option<f64>>,
    /// highs-parity P4.4 (`DISCOPT_MILP_ROOT_GMI_REPAIR`): for each slack-range
    /// column `ns + t`, the row it is a clean singleton slack OF and its
    /// coefficient, whatever that row's index. `slack_coef` assumes column `ns + r`
    /// is row `r`'s slack; when some rows have no slack the columns shift and a
    /// cut over them was dropped although each such column still satisfies
    /// `s = (b_q - A_q x) / alpha` for its own row `q`. Same two conditions as
    /// `slack_coef`: a singleton, in a row holding no other base slack.
    slack_row: Vec<Option<(usize, f64)>>,
}

impl BaseRows {
    fn build(csc: &SparseCols, m_base: usize, n_base: usize, ns: usize, b: &[f64]) -> Self {
        let mut counts = vec![0usize; m_base];
        for j in 0..ns {
            let (rows, _) = csc.col(j);
            for &r in rows {
                if r < m_base {
                    counts[r] += 1;
                }
            }
        }
        let mut ptr = Vec::with_capacity(m_base + 1);
        ptr.push(0);
        for r in 0..m_base {
            ptr.push(ptr[r] + counts[r]);
        }
        let nnz = ptr[m_base];
        let mut idx = vec![0usize; nnz];
        let mut val = vec![0.0f64; nnz];
        let mut fill = ptr.clone();
        for j in 0..ns {
            let (rows, vals) = csc.col(j);
            for (&r, &v) in rows.iter().zip(vals) {
                if r < m_base {
                    idx[fill[r]] = j;
                    val[fill[r]] = v;
                    fill[r] += 1;
                }
            }
        }
        // The identity `s_r = (b_r - A_r·x) / alpha` needs TWO things, and only one
        // of them is a statement about column `ns+r`:
        //
        //   1. column `ns+r` sits alone in row `r`, so `alpha` is well defined; and
        //   2. row `r` contains no OTHER base slack, because `ptr/idx/val` above
        //      spans structural columns only -- a second slack in the row would be
        //      silently dropped by the rewrite, producing a cut that is not implied
        //      by the LP. That is a false-bound class of bug, so it is refused
        //      rather than assumed.
        //
        // (1) does not imply (2): if some column `ns+q` is *not* a singleton and
        // reaches into row `r`, then `slack_coef[q]` is correctly `None` while
        // `slack_coef[r]` would still look fine. Hence the separate per-row tally.
        // The `[A | -I]` build satisfies both; anything else declines the rewrite
        // and the cut is dropped.
        let mut slacks_in_row = vec![0usize; m_base];
        for j in ns..n_base {
            let (rows, _) = csc.col(j);
            for &r in rows {
                if r < m_base {
                    slacks_in_row[r] += 1;
                }
            }
        }
        let mut slack_coef = vec![None; m_base];
        for r in 0..m_base {
            let j = ns + r;
            if j >= n_base {
                continue;
            }
            let (rows, vals) = csc.col(j);
            if rows.len() == 1 && rows[0] == r && vals[0] != 0.0 && slacks_in_row[r] == 1 {
                slack_coef[r] = Some(vals[0]);
            }
        }
        let slack_row = (ns..n_base)
            .map(|j| {
                let (rows, vals) = csc.col(j);
                (rows.len() == 1
                    && rows[0] < m_base
                    && vals[0] != 0.0
                    && slacks_in_row[rows[0]] == 1)
                    .then(|| (rows[0], vals[0]))
            })
            .collect();
        BaseRows {
            ptr,
            idx,
            val,
            rhs: b[..m_base].to_vec(),
            slack_coef,
            slack_row,
        }
    }
}

/// Rewrite `cut` so it references only structural columns `0..ns`.
///
/// A GMI cut separated off the tableau carries coefficients over *every* column,
/// slacks included (`separate_gomory_cols` loops `j in 0..n`). Those slack
/// references are what make cut rows structurally coupled: a coefficient on
/// column `ns + r` puts a second nonzero into that column, so it is no longer a
/// singleton, and `solve_lp_cols_warm`'s `slack_for_row` can no longer name a
/// substitute when row `r`'s logical ends up basic. The basis it returns is then
/// *short*, `PreparedDual::prepare` refuses it on shape, every node LP cold-solves,
/// and `separate_gomory_cols` (which requires `basic_vars.len() == m`) silently
/// stops separating. Measured on `sp150x300d` at 200x8: 1.1% of node LPs accepted
/// their warm basis and 2079.6 simplex iterations were spent per node, against
/// 100% and 9.1 for the same root bound (60) once cuts are structural.
///
/// Every substitution is an *equality* identity drawn from a row of the LP:
///   base row `r`   : `s_r = (b_r - A_r·x) / alpha_r`
///   cut  row `i`   : `s_i = c_i·x - rhs_i`      (cut rows are `c·x - s = rhs`, `s >= 0`)
/// so the rewritten inequality is the same half-space over the feasible set, not a
/// relaxation. Because it derives only from globally valid rows it also stays valid
/// after any of those rows are removed, which is what makes dropping cuts safe.
///
/// Expanding a slack pulls in that row's whole support, so the rewrite can turn a
/// short tableau cut into a long one, and a long cut costs every node LP that
/// carries it. Past `max_len` nonzeros the cut is *shortened* rather than dropped,
/// the same way HiGHS does after `untransform` (`HighsCutGeneration.cpp:982-1012`):
/// a term whose variable sits at the bound that makes it contribute its minimum at
/// `x_star` is relaxed into the rhs, smallest coefficient first. That step IS a
/// relaxation — the cut gets weaker — but it is still valid (the rhs absorbs the
/// term's minimum over the variable's box, which requires that bound to be finite)
/// and, because only terms slack at `x_star` are chosen, it is violated there by
/// the same margin, so it still cuts off the point it was separated for.
///
/// Returns `None` when the cut cannot be expressed structurally (an unsubstitutable
/// row), cannot be shortened enough, or is numerically wild. Dropping a cut is
/// always sound.
#[allow(clippy::too_many_arguments)]
fn substitute_slacks_to_structural(
    cut: &GomoryCut,
    base: &BaseRows,
    prior: &[GomoryCut],
    ns: usize,
    n_base: usize,
    x_star: &[f64],
    l: &[f64],
    u: &[f64],
    max_len: usize,
    tol: f64,
    max_dynamism: f64,
    slack_by_column: bool,
) -> Option<GomoryCut> {
    let mut coeffs = vec![0.0f64; ns];
    let head = ns.min(cut.coeffs.len());
    coeffs[..head].copy_from_slice(&cut.coeffs[..head]);
    let mut rhs = cut.rhs;
    for j in ns..cut.coeffs.len() {
        let a = cut.coeffs[j];
        if a == 0.0 {
            continue;
        }
        // A FIXED column (an equality row's slack pinned at [0, 0] by the route's
        // aligned standard form, D2) takes the value `l[j]` at every feasible point, so
        // its term is the constant `a * l[j]`: move it to the rhs exactly instead of
        // expanding it through its row, which only densifies the cut.
        if j < n_base && j < l.len() && j < u.len() && l[j] == u[j] && l[j].is_finite() {
            crate::profile::incr(crate::profile::Ctr::SubstFixedSlack);
            rhs -= a * l[j];
            continue;
        }
        if j < n_base {
            let (r, alpha) = match base.slack_coef.get(j - ns).copied().flatten() {
                Some(alpha) => (j - ns, alpha),
                None => {
                    // P4.4: the column is not row `j - ns`'s slack; when the flag is
                    // on, rewrite it through the row it IS the slack of.
                    match base.slack_row.get(j - ns).copied().flatten() {
                        Some((q, alpha)) if slack_by_column => {
                            crate::profile::incr(crate::profile::Ctr::SubstSlackByColumn);
                            (q, alpha)
                        }
                        _ => {
                            crate::profile::incr(crate::profile::Ctr::SubstDropNoSlack);
                            return None;
                        }
                    }
                }
            };
            let f = a / alpha;
            for k in base.ptr[r]..base.ptr[r + 1] {
                coeffs[base.idx[k]] -= f * base.val[k];
            }
            rhs -= f * base.rhs[r];
        } else {
            // A prior cut, already structural by induction: this pass runs on every
            // cut before it is appended, so `prior` never carries slack references.
            let Some(c_i) = prior.get(j - n_base) else {
                crate::profile::incr(crate::profile::Ctr::SubstDropNoPrior);
                return None;
            };
            let w = ns.min(c_i.coeffs.len());
            for (dst, src) in coeffs.iter_mut().zip(c_i.coeffs.iter()).take(w) {
                *dst += a * src;
            }
            rhs += a * c_i.rhs;
        }
    }
    if !rhs.is_finite() {
        crate::profile::incr(crate::profile::Ctr::SubstDropDegenerate);
        return None;
    }

    // Substitution builds each coefficient as a sum of scaled row entries, so
    // cancellation routinely leaves a scatter of near-zero terms. Rejecting the cut
    // for the resulting coefficient range would throw away nearly everything: with
    // a plain dynamism gate, 217 of 217 cuts on `fiber` and 75 of 75 on
    // `mik-250-20-75-1` were refused for that reason alone and the root bounds
    // regressed (fiber 388985 -> 267429).
    //
    // The box `l`/`u` used to weaken is the ROOT box. That is what makes both
    // weakening steps valid for the whole tree: every node's box is a subset, so a
    // relaxation sound on the root box is sound on all of them. It holds because
    // the bounds here come from presolve/FBBT, which are feasibility-based and so
    // globally valid -- objective-based tightening (reduced-cost fixing, line
    // ~2256) runs inside the node loop, strictly after this. Moving any
    // objective-based fixing ahead of the root cut loop would make these bounds
    // valid only relative to an incumbent and would need re-arguing here.
    //
    // HiGHS does not gate on dynamism -- its only `dynamism` line
    // (`HighsCutGeneration.cpp:1061`) sits inside an `#if 0` debug block. It
    // *removes* the negligible terms instead (`:783`,
    // `minCoefficientValue = 100 * feastol * max(maxAbsValue, 1e-3)`) and moves each
    // to the right-hand side. Same rule here, in `>=` form: dropping term `k`
    // subtracts its MAXIMUM over the box, which is a relaxation of the original --
    // never something the original does not imply. A term whose maximising bound is
    // infinite cannot move, and only then is the cut refused (HiGHS returns `false`
    // at the same point).
    {
        let mut maxabs = 0.0f64;
        for &v in coeffs.iter() {
            maxabs = maxabs.max(v.abs());
        }
        let min_coef = 100.0 * tol * maxabs.max(1e-3);
        for k in 0..ns {
            let a = coeffs[k];
            if a == 0.0 || a.abs() > min_coef {
                continue;
            }
            let pin = if a > 0.0 { u[k] } else { l[k] };
            if pin.abs() >= INF {
                // The term cannot be moved to the rhs: weakening across an
                // unbounded direction is not a bound. HiGHS refuses the cut at
                // the same point (`HighsCutGeneration.cpp:783`, returns `false`).
                //
                // KEEPING the coefficient instead is exact and was tried: it
                // costs nothing in soundness and, combined with a dynamism cap
                // raised past 1e12, recovers 99 cuts on `gsvm2rl3` (root gap
                // 85.16 % -> 76.11 %) and improves the root gap on 7 of 38
                // instances against 2 worsened. It is NOT shipped: at a fixed
                // 5000-node budget the panel came out 3 better / 3 worse, 14
                // solved either way, 132,724 vs 133,680 nodes -- cert-clean but
                // neutral, so it stays out under CLAUDE.md §5 (the
                // `DISCOPT_CUT_INHERIT` rule: sound is not the same as helpful).
                // Rescuing `gsvm2rl3` needs a cut family whose coefficients are
                // conditioned, not a laxer numerical gate.
                crate::profile::incr(crate::profile::Ctr::SubstDropUnbounded);
                return None;
            }
            rhs -= a * pin;
            coeffs[k] = 0.0;
        }
        if !rhs.is_finite() {
            crate::profile::incr(crate::profile::Ctr::SubstDropDegenerate);
            return None;
        }
    }

    let mut nnz = coeffs.iter().filter(|v| **v != 0.0).count();
    if nnz == 0 {
        crate::profile::incr(crate::profile::Ctr::SubstDropDegenerate);
        return None;
    }
    // The ceiling bounds the *inflation* substitution causes, not a cut's intrinsic
    // length. A cut that was already long costs what it always cost -- capping it
    // here would discard cuts the engine has always accepted (a 300-item knapsack
    // separates ~300-nonzero GMI cuts by nature) for a problem the rewrite did not
    // create. So the effective limit never falls below the row's original nonzero
    // count; only genuine growth is shortened.
    let nnz_before = cut.coeffs.iter().filter(|v| **v != 0.0).count();
    let max_len = max_len.max(nnz_before);
    if nnz > max_len {
        // Terms that are already at their minimum at `x_star` cost no violation to
        // relax away; take the smallest such coefficients until the cut is short
        // enough. A term can only move to the rhs if the bound it is pinned at is
        // finite -- INF in this layer is the 1e20 sentinel, not f64::INFINITY.
        let mut cancellable: Vec<usize> = (0..ns)
            .filter(|&k| {
                let a = coeffs[k];
                if a == 0.0 {
                    return false;
                }
                // Free exactly when the term is already at its MAXIMUM at
                // `x_star`: the violation after removal is
                // `old_violation - a*(max_k - x_star[k])`, so pinning at the max
                // preserves it.
                if a > 0.0 {
                    u[k] < INF && (u[k] - x_star[k]).abs() <= tol
                } else {
                    l[k] > -INF && (x_star[k] - l[k]).abs() <= tol
                }
            })
            .collect();
        if nnz - cancellable.len() > max_len {
            crate::profile::incr(crate::profile::Ctr::SubstDropTooLong);
            return None;
        }
        cancellable.sort_by(|&a, &b| {
            coeffs[a]
                .abs()
                .partial_cmp(&coeffs[b].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        for &k in &cancellable {
            if nnz <= max_len {
                break;
            }
            let a = coeffs[k];
            // The cut is `coeffs·x >= rhs`, so dropping term `k` requires
            // subtracting that term's MAXIMUM over the box:
            //   sum_{j!=k} a_j x_j = sum_j a_j x_j - a_k x_k >= rhs - max(a_k x_k)
            // Subtracting the minimum instead would give an inequality the
            // original does not imply -- it could cut off a feasible point and
            // produce a false bound. (HiGHS's rule at `HighsCutGeneration.cpp:998`
            // is the mirror of this because its cuts are in `<=` form.)
            rhs -= a * if a > 0.0 { u[k] } else { l[k] };
            coeffs[k] = 0.0;
            nnz -= 1;
        }
        if nnz > max_len || !rhs.is_finite() {
            crate::profile::incr(crate::profile::Ctr::SubstDropTooLong);
            return None;
        }
    }

    let (mut amin, mut amax) = (f64::INFINITY, 0.0f64);
    for &v in &coeffs {
        if v != 0.0 {
            amin = amin.min(v.abs());
            amax = amax.max(v.abs());
        }
    }
    // After the small-coefficient cleanup the range is bounded by construction
    // (`maxabs / min_coef = 1 / (100 * tol)` whenever `maxabs >= 1e-3`), so this is
    // a backstop for the tiny-`maxabs` corner the cleanup's `1e-3` floor leaves
    // open, not the primary filter it used to be.
    // Split deliberately: a non-finite coefficient and a merely ill-conditioned
    // one are different failures with different fixes, and folding them into one
    // counter made this branch mis-diagnosed three times running.
    if !amax.is_finite() {
        crate::profile::incr(crate::profile::Ctr::SubstDropNonFinite);
        return None;
    }
    if amax / amin > max_dynamism {
        crate::profile::incr(crate::profile::Ctr::SubstDropDynamism);
        return None;
    }
    Some(GomoryCut { coeffs, rhs })
}

fn rebuild_csc_with_cuts(
    base: &SparseCols,
    m_base: usize,
    n_base: usize,
    cuts: &[GomoryCut],
) -> SparseCols {
    let k = cuts.len();
    if k == 0 {
        return base.clone();
    }
    let (col_ptr, row_idx, vals) = base.raw();
    let mut new_col_ptr: Vec<usize> = Vec::with_capacity(n_base + k + 1);
    let mut new_row_idx: Vec<usize> = Vec::with_capacity(row_idx.len() + n_base * k + k);
    let mut new_vals: Vec<f64> = Vec::with_capacity(vals.len() + n_base * k + k);
    new_col_ptr.push(0);
    // Original columns: their base entries (rows 0..m_base) then their coefficient
    // in each cut row (rows m_base.., strictly greater, so rows stay sorted).
    for j in 0..n_base {
        for idx in col_ptr[j]..col_ptr[j + 1] {
            new_row_idx.push(row_idx[idx]);
            new_vals.push(vals[idx]);
        }
        for (ci, cut) in cuts.iter().enumerate() {
            if let Some(&v) = cut.coeffs.get(j) {
                if v != 0.0 {
                    new_row_idx.push(m_base + ci);
                    new_vals.push(v);
                }
            }
        }
        new_col_ptr.push(new_row_idx.len());
    }
    // Cut slack columns: the surplus `-1` on the cut's own row, then any later
    // cut's coefficient on this slack (again a strictly greater row index).
    for c in 0..k {
        new_row_idx.push(m_base + c);
        new_vals.push(-1.0);
        for (ci, cut) in cuts.iter().enumerate().skip(c + 1) {
            if let Some(&v) = cut.coeffs.get(n_base + c) {
                if v != 0.0 {
                    new_row_idx.push(m_base + ci);
                    new_vals.push(v);
                }
            }
        }
        new_col_ptr.push(new_row_idx.len());
    }
    SparseCols::from_csc(new_col_ptr, new_row_idx, new_vals)
}

/// Full CSC analogue of [`augment_with_cuts`] (T3b5): augment the matrix via
/// [`augment_cols_with_cuts`] AND append the `k` surplus rows/cols to
/// `b/c/l/u/is_int` exactly as the dense version does. Returns the grown CSC and new
/// `(m, n)`.
#[allow(clippy::too_many_arguments)]
fn augment_csc_with_cuts(
    csc: &SparseCols,
    b_w: &mut Vec<f64>,
    c_w: &mut Vec<f64>,
    l_w: &mut Vec<f64>,
    u_w: &mut Vec<f64>,
    is_int_full: &mut Vec<bool>,
    m_w: usize,
    n_w: usize,
    cuts: &[GomoryCut],
) -> (SparseCols, usize, usize) {
    let k = cuts.len();
    if k == 0 {
        return (csc.clone(), m_w, n_w);
    }
    let new_csc = augment_cols_with_cuts(csc, m_w, n_w, cuts);
    for cut in cuts {
        b_w.push(cut.rhs);
        c_w.push(0.0);
        l_w.push(0.0);
        u_w.push(INF);
        is_int_full.push(false);
    }
    (new_csc, m_w + k, n_w + k)
}

/// Sparse signature of a cut for pool deduplication: its nonzero `(col, coeff)`
/// pairs (quantized) plus the rhs, so an identical cut found at many nodes is
/// added to the pool only once.
fn cut_signature(cut: &GomoryCut) -> Vec<(u32, i64)> {
    let mut s: Vec<(u32, i64)> = cut
        .coeffs
        .iter()
        .enumerate()
        .filter(|(_, &v)| v != 0.0)
        .map(|(j, &v)| (j as u32, (v * 1e6).round() as i64))
        .collect();
    s.push((u32::MAX, (cut.rhs * 1e6).round() as i64));
    s
}

/// Keep only cuts whose signature is new (recording it), up to a pool budget.
fn dedup_new_cuts(
    cuts: Vec<GomoryCut>,
    sigs: &mut HashSet<Vec<(u32, i64)>>,
    max_pool: usize,
) -> Vec<GomoryCut> {
    let mut out = Vec::new();
    for cut in cuts {
        if sigs.len() >= max_pool {
            break;
        }
        if sigs.insert(cut_signature(&cut)) {
            out.push(cut);
        }
    }
    out
}

/// Extend a stored basis to the current matrix size after cuts were appended:
/// each new column is a cut's surplus slack (a −e on its new row), so making the
/// new slacks basic gives a valid (block-triangular, nonsingular) basis the dual
/// simplex can repair from. No-op when the basis already spans the matrix.
fn extend_basis(mut basis: Basis, n_w: usize) -> Basis {
    let n0 = basis.col_status.len();
    for j in n0..n_w {
        basis.col_status.push(BASIC);
        basis.basic_vars.push(j);
    }
    basis
}

/// Rounding primal heuristic: round the integer variables of an LP point and,
/// if the rounded point satisfies the original `≤` rows and the (global)
/// variable bounds, return it with its objective. Tries nearest-rounding, then
/// floor (which can only lower the activity of a nonnegative-weight `≤` row, so
/// it is feasible for knapsack-like rows). Returns the better feasible candidate.
/// Cheap (`O(ns · n_orig_rows)`); an early incumbent prunes the whole tree.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)] // retained as the differential oracle for the CSC port (tests)
fn try_rounding(
    x: &[f64],
    ns: usize,
    is_int: &[bool],
    a_w: &[f64],
    b_w: &[f64],
    c_w: &[f64],
    l_w: &[f64],
    u_w: &[f64],
    n_orig_rows: usize,
    n_w: usize,
    obj_const: f64,
) -> Option<(Vec<f64>, f64)> {
    let feasible = |xc: &[f64]| -> bool {
        for i in 0..n_orig_rows {
            let mut act = 0.0;
            for j in 0..ns {
                act += a_w[i * n_w + j] * xc[j];
            }
            // The row's slack columns must cover the residual `b - act`. Sum the
            // achievable range of the slack contributions over this row: an
            // equality row has no slack (range [0, 0], so `act` must equal `b`);
            // a `<=` row a non-negative slack (range [0, +∞), so `act <= b`); a
            // `>=` row a non-positive one. A plain `act <= b` test is unsound for
            // equality rows — it wrongly accepts e.g. all-zeros for `Σx == k`,
            // injecting an infeasible incumbent (the zero-objective feasibility
            // MILP failure). Using the slack bounds makes the check correct for
            // every row sense.
            let resid = b_w[i] - act;
            let mut lo = 0.0;
            let mut hi = 0.0;
            for k in ns..n_w {
                let aik = a_w[i * n_w + k];
                if aik == 0.0 {
                    continue;
                }
                let (c1, c2) = (aik * l_w[k], aik * u_w[k]);
                lo += c1.min(c2);
                hi += c1.max(c2);
            }
            if resid < lo - 1e-6 || resid > hi + 1e-6 {
                return false;
            }
        }
        true
    };
    let obj = |xc: &[f64]| -> f64 { (0..ns).map(|j| c_w[j] * xc[j]).sum::<f64>() + obj_const };

    let make = |round: &dyn Fn(f64) -> f64| -> Vec<f64> {
        (0..ns)
            .map(|j| {
                let v = if is_int[j] { round(x[j]) } else { x[j] };
                // Guard against rounding-induced bound inversion (l_w[j] a few ULP
                // above u_w[j] on a near-fixed variable): f64::clamp panics when
                // min > max. Clamp into the well-ordered interval — identical to
                // the direct clamp when bounds are ordered, and collapses to the
                // degenerate (ULP-wide) box when they cross.
                let (lo, hi) = if l_w[j] <= u_w[j] {
                    (l_w[j], u_w[j])
                } else {
                    (u_w[j], l_w[j])
                };
                v.clamp(lo, hi)
            })
            .collect()
    };

    let mut best: Option<(Vec<f64>, f64)> = None;
    let mut consider = |xc: Vec<f64>| {
        if feasible(&xc) {
            let o = obj(&xc);
            if best.as_ref().map(|(_, bo)| o < *bo).unwrap_or(true) {
                best = Some((xc, o));
            }
        }
    };
    consider(make(&|v: f64| v.round()));
    consider(make(&|v: f64| v.floor()));
    best
}

/// CSC port of [`try_rounding`] (docs/dev/sparse-milp-plan.md T3b1). Bit-identical:
/// the slack range (`slack_lo/hi`, xc-independent) and the per-row activity `act` are
/// accumulated by CSC column iteration in the SAME ascending order as the dense
/// per-row loops, and a structural `0.0` adds exactly, so every row sum matches
/// term-for-term. Never materializes the dense matrix.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)] // wired into the driver at T3b5
fn try_rounding_csc(
    x: &[f64],
    ns: usize,
    is_int: &[bool],
    csc: &SparseCols,
    b_w: &[f64],
    c_w: &[f64],
    l_w: &[f64],
    u_w: &[f64],
    n_orig_rows: usize,
    n_w: usize,
    obj_const: f64,
) -> Option<(Vec<f64>, f64)> {
    let (col_ptr, row_idx, vals) = csc.raw();
    let mut slack_lo = vec![0.0f64; n_orig_rows];
    let mut slack_hi = vec![0.0f64; n_orig_rows];
    for k in ns..n_w {
        for idx in col_ptr[k]..col_ptr[k + 1] {
            let i = row_idx[idx];
            if i >= n_orig_rows {
                continue;
            }
            let aik = vals[idx];
            let (c1, c2) = (aik * l_w[k], aik * u_w[k]);
            slack_lo[i] += c1.min(c2);
            slack_hi[i] += c1.max(c2);
        }
    }
    let feasible = |xc: &[f64]| -> bool {
        let mut act = vec![0.0f64; n_orig_rows];
        for j in 0..ns {
            for idx in col_ptr[j]..col_ptr[j + 1] {
                let i = row_idx[idx];
                if i >= n_orig_rows {
                    continue;
                }
                act[i] += vals[idx] * xc[j];
            }
        }
        for i in 0..n_orig_rows {
            let resid = b_w[i] - act[i];
            if resid < slack_lo[i] - 1e-6 || resid > slack_hi[i] + 1e-6 {
                return false;
            }
        }
        true
    };
    let obj = |xc: &[f64]| -> f64 { (0..ns).map(|j| c_w[j] * xc[j]).sum::<f64>() + obj_const };
    let make = |round: &dyn Fn(f64) -> f64| -> Vec<f64> {
        (0..ns)
            .map(|j| {
                let v = if is_int[j] { round(x[j]) } else { x[j] };
                let (lo, hi) = if l_w[j] <= u_w[j] {
                    (l_w[j], u_w[j])
                } else {
                    (u_w[j], l_w[j])
                };
                v.clamp(lo, hi)
            })
            .collect()
    };
    let mut best: Option<(Vec<f64>, f64)> = None;
    let mut consider = |xc: Vec<f64>| {
        if feasible(&xc) {
            let o = obj(&xc);
            if best.as_ref().map(|(_, bo)| o < *bo).unwrap_or(true) {
                best = Some((xc, o));
            }
        }
    };
    consider(make(&|v: f64| v.round()));
    consider(make(&|v: f64| v.floor()));
    best
}

/// Validate a caller-supplied structural seed point (see
/// [`MilpOptions::initial_incumbent`]) and return `(x, cᵀx)` ready for
/// `inject_incumbent`, or `None` when it cannot be *proven* feasible here.
/// Mirrors [`try_rounding_csc`]'s feasibility test: integer columns must sit
/// on integer values (within `1e-6`, then snapped exactly), every column must
/// lie within its (presolve-tightened) bounds (within `1e-6`, then clamped),
/// and each original row's residual must be coverable by its slack columns'
/// bound range. The objective is recomputed from `c_w` — a caller-claimed
/// value is never trusted. Rejection is silent: an unverifiable seed simply
/// does not seed, so a bad caller point can never prune the true optimum.
// The arguments ARE the standard-form LP slices, same shape as the sibling
// heuristics (`try_rounding_csc`); a parameter struct would only obscure that.
#[allow(clippy::too_many_arguments)]
fn validate_seed_incumbent(
    seed: &[f64],
    ns: usize,
    is_int: &[bool],
    csc: &SparseCols,
    b_w: &[f64],
    c_w: &[f64],
    l_w: &[f64],
    u_w: &[f64],
    n_orig_rows: usize,
    n_w: usize,
) -> Option<(Vec<f64>, f64)> {
    const TOL: f64 = 1e-6;
    if seed.len() != ns {
        return None;
    }
    let mut x = Vec::with_capacity(ns);
    for j in 0..ns {
        let mut v = seed[j];
        if !v.is_finite() {
            return None;
        }
        if is_int[j] {
            let r = v.round();
            if (v - r).abs() > TOL {
                return None;
            }
            v = r;
        }
        let (lo, hi) = if l_w[j] <= u_w[j] {
            (l_w[j], u_w[j])
        } else {
            (u_w[j], l_w[j])
        };
        if v < lo - TOL || v > hi + TOL {
            return None;
        }
        x.push(v.clamp(lo, hi));
    }
    let (col_ptr, row_idx, vals) = csc.raw();
    let mut slack_lo = vec![0.0f64; n_orig_rows];
    let mut slack_hi = vec![0.0f64; n_orig_rows];
    for k in ns..n_w {
        for idx in col_ptr[k]..col_ptr[k + 1] {
            let i = row_idx[idx];
            if i >= n_orig_rows {
                continue;
            }
            let aik = vals[idx];
            let (c1, c2) = (aik * l_w[k], aik * u_w[k]);
            slack_lo[i] += c1.min(c2);
            slack_hi[i] += c1.max(c2);
        }
    }
    let mut act = vec![0.0f64; n_orig_rows];
    for (j, &xj) in x.iter().enumerate() {
        if xj == 0.0 {
            continue;
        }
        for idx in col_ptr[j]..col_ptr[j + 1] {
            let i = row_idx[idx];
            if i >= n_orig_rows {
                continue;
            }
            act[i] += vals[idx] * xj;
        }
    }
    for i in 0..n_orig_rows {
        let resid = b_w[i] - act[i];
        if resid < slack_lo[i] - TOL || resid > slack_hi[i] + TOL {
            return None;
        }
    }
    let obj = x
        .iter()
        .zip(c_w.iter())
        .map(|(xj, cj)| cj * xj)
        .sum::<f64>();
    Some((x, obj))
}

/// Fractional-diving primal heuristic with continuous repair: repeatedly fix the
/// most-fractional unfixed integer to its nearest integer and **re-solve the LP**
/// (warm-started — the bound-change case the dual simplex re-optimizes cheaply),
/// until every integer is integral (a feasible incumbent) or a fix makes the LP
/// infeasible (dive abandoned). Returns the incumbent (structural `x`, true
/// objective) or `None`.
///
/// Re-solving *between* fixes is the whole point: it repairs the continuous
/// variables to each partial integer assignment and keeps the remaining
/// relaxed integers feasible-fractional, so the dive avoids the infeasible
/// combinations (e.g. cyclic big-M precedences) that defeat one-shot rounding.
/// Plain [`try_rounding`] fixes nothing and never re-solves, so on weak-
/// relaxation (big-M) models it finds no incumbent at all — leaving the search
/// with no bound-based pruning. Up to `n_int` warm solves; run once at the root
/// so the cost is bounded. Sound: integers land on integer values and the final
/// LP optimum satisfies every row, so the point is feasible; the caller's
/// `inject_incumbent` enforces strict improvement.
fn try_dive_repair(
    ctx: &NodeCtx<'_>,
    lb_k: &[f64],
    ub_k: &[f64],
    x_start: &[f64],
    start_basis: &Basis,
    improve: bool,
    pivots: &mut usize,
) -> Option<(Vec<f64>, f64)> {
    // A deadline-bounded heuristic: how far it gets depends on the clock, so the DSE
    // weights it stores must not reach the solves after it (`DseCarryScope`).
    let _dse_carry = crate::lp::simplex::dual::DseCarryScope::enter();
    let ns = ctx.ns;
    // Improve mode (`DISCOPT_MILP_IMPROVE_DIVE`): the dive can only matter if it ends
    // below the incumbent, and its LP objective never decreases as columns are fixed,
    // so a step whose objective reaches the dispatch-time incumbent ends the dive.
    // The incumbent includes `obj_const`, like the tree's.
    let cutoff = if improve {
        ctx.inc_snapshot.filter(|v| v.is_finite())
    } else {
        None
    };
    // Structural bounds, progressively fixed; slacks keep their bounds.
    let mut l = lb_k.to_vec();
    let mut u = ub_k.to_vec();
    let mut x = x_start.to_vec();
    // Warm-start each fix from the previous step's optimal basis: fixing one
    // integer is a single bound change, exactly the dual-simplex re-optimization
    // case (a few pivots), versus a cold phase-1/phase-2 solve from scratch per
    // step. `solve_lp_warm_scaled` falls back to a cold solve on *any* difficulty
    // (a dual-infeasible/over-updated basis, the iteration cap, the wall-clock
    // deadline), so the big-M robustness the cold-per-step recipe gave is retained
    // — the warm path only ever saves time, never changes a result. The dive is a
    // heuristic, so a (possibly different) warm optimum is just as valid an
    // incumbent; `inject_incumbent` still enforces strict improvement and the
    // Python feasibility gate re-checks the point.
    let mut cur_basis = start_basis.clone();
    let max_steps = ctx.heur_is_int.iter().filter(|&&it| it).count() + 1;
    crate::profile::incr(crate::profile::Ctr::DiveRuns);
    // Gap plan P3: the dive's own LP solves stop at the dive cap too; a cold
    // fallback from a refused warm start otherwise ran 9.7 s against a 2 s cap.
    // The cap is measured from the dive's own start: the batch-time deadline in
    // `ctx.dive_deadline` was already spent by the root node's solve on neos-911970.
    let dive_deadline: Option<std::time::Instant> = ctx.dive_deadline.map(|_| {
        let now = std::time::Instant::now();
        let left = ctx.deadline.map_or(ROOT_DIVE_MAX_S, |d| {
            d.saturating_duration_since(now).as_secs_f64()
        });
        let share = ROOT_DIVE_SHARE;
        let cap = ROOT_DIVE_MAX_S;
        now + std::time::Duration::from_secs_f64((left * share).min(cap))
    });
    let dive_simplex = match dive_deadline {
        Some(d) => {
            let mut o = ctx.simplex.clone();
            o.deadline = Some(o.deadline.map_or(d, |e| e.min(d)));
            o
        }
        None => ctx.simplex.clone(),
    };
    for _ in 0..max_steps {
        // Gap plan P3: the dive is a heuristic; past its wall cap it gives up (no
        // point, never a wrong one).
        if dive_deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            crate::profile::incr(crate::profile::Ctr::DiveCapped);
            return None;
        }
        // Most-fractional unfixed integer column.
        let mut pick: Option<usize> = None;
        let mut best = INT_TOL;
        for j in 0..ns {
            if ctx.heur_is_int[j] && l[j] != u[j] {
                let f = frac(x[j]);
                if f > best {
                    best = f;
                    pick = Some(j);
                }
            }
        }
        let j = match pick {
            // No fractional integer remains: round the (near-integral) integers
            // exactly and return the repaired point.
            None => {
                // #1945: the dive's point becomes an incumbent; hold it to the same
                // test as a node's integral vertex (it had no check of its own).
                let mut fl = vec![0.0; ctx.n_w];
                let mut fu = vec![0.0; ctx.n_w];
                fl[..ns].copy_from_slice(&l);
                fu[..ns].copy_from_slice(&u);
                fl[ns..].copy_from_slice(ctx.slack_l);
                fu[ns..].copy_from_slice(ctx.slack_u);
                if !incumbent_verified(ctx, &fl, &fu, &x) {
                    return None;
                }
                let mut xc = x[..ns].to_vec();
                for (k, xk) in xc.iter_mut().enumerate() {
                    if ctx.heur_is_int[k] {
                        *xk = xk.round();
                    }
                }
                let obj = (0..ns).map(|k| ctx.c_w[k] * xc[k]).sum::<f64>() + ctx.obj_const;
                crate::profile::incr(crate::profile::Ctr::DiveHitIntegral);
                return Some((xc, obj));
            }
            Some(j) => j,
        };
        // Fix the picked integer and re-solve. Try the nearest integer first; if
        // that makes the LP infeasible (the rounded assignment is part of an
        // infeasible combination, e.g. a cyclic big-M precedence), try the other
        // rounding direction before abandoning the dive — a cheap single-variable
        // backtrack that rescues many big-M dives.
        let (lo, hi) = if l[j] <= u[j] {
            (l[j], u[j])
        } else {
            (u[j], l[j])
        };
        let nearest = x[j].round().clamp(lo, hi);
        let other = if x[j] >= nearest {
            (nearest + 1.0).min(hi)
        } else {
            (nearest - 1.0).max(lo)
        };
        let mut next_x: Option<Vec<f64>> = None;
        let mut tried = Vec::with_capacity(2);
        for &v in &[nearest, other] {
            if tried.contains(&v.to_bits()) {
                continue;
            }
            tried.push(v.to_bits());
            // Re-solve on the batch's shared (pre-scaled, when ill-conditioned)
            // matrix — the same robust recipe as the node LP solve. Warm-start
            // from the running basis (one fixed bound → a few dual pivots); the
            // warm path cold-solves on any difficulty, so this is never less
            // robust than the old cold-per-step solve, only faster on the common
            // well-conditioned case.
            let mut full_l = vec![0.0; ctx.n_w];
            let mut full_u = vec![0.0; ctx.n_w];
            full_l[..ns].copy_from_slice(&l);
            full_u[..ns].copy_from_slice(&u);
            full_l[j] = v;
            full_u[j] = v;
            full_l[ns..].copy_from_slice(ctx.slack_l);
            full_u[ns..].copy_from_slice(ctx.slack_u);
            // Improve mode: propagate the fixing (FBBT over the working rows) so
            // the columns it implies are fixed with it; an empty box is the same
            // verdict as an infeasible LP for this value. Sound as a restriction:
            // FBBT only removes points that violate a row, so the dive's box
            // still contains every feasible completion of the fixing.
            if improve {
                let pr = fbbt_rows_exact(
                    ctx.csc_rc,
                    ctx.m_w,
                    ctx.n_w,
                    &full_l,
                    &full_u,
                    ctx.b_w,
                    ctx.is_int_full,
                    ctx.opts.simplex.tol,
                );
                if pr.infeasible {
                    crate::profile::incr(crate::profile::Ctr::ImproveDivePropInfeas);
                    continue;
                }
                full_l = pr.l;
                full_u = pr.u;
            }
            // #1945: verified against the ORIGINAL data, like every node solve.
            let mut sol = ctx
                .problem
                .solve_warm(&full_l, &full_u, &cur_basis, &dive_simplex);
            *pivots += sol.iters;
            if sol.status == LpStatus::Optimal {
                if let Some(c) = cutoff {
                    if sol.obj + ctx.obj_const >= c {
                        crate::profile::incr(crate::profile::Ctr::ImproveDiveCutoff);
                        return None;
                    }
                }
                if let Some(s) = ctx.scaling {
                    s.unscale_x(&mut sol.x);
                }
                if improve {
                    l.copy_from_slice(&full_l[..ns]);
                    u.copy_from_slice(&full_u[..ns]);
                }
                l[j] = v;
                u[j] = v;
                // Carry this step's optimal basis into the next fix's warm start --
                // only a well-formed one (`m` basic columns). A short basis came back
                // from some solves (sp150x300d: 523 basic of 565 rows) and refused
                // every later warm start, so each step paid a cold solve; the previous
                // step's basis differs from this LP only in bounds, so it stays a valid,
                // dual-feasible start.
                if sol.basis.basic_vars.len() == ctx.m_w && sol.basis.col_status.len() == ctx.n_w {
                    cur_basis = sol.basis;
                }
                next_x = Some(sol.x);
                break;
            }
        }
        // `None` means both roundings were infeasible -> abandon the dive.
        x = match next_x {
            Some(v) => v,
            None => {
                crate::profile::incr(crate::profile::Ctr::DiveAbandonedInfeasible);
                return None;
            }
        };
        crate::profile::incr(crate::profile::Ctr::DiveSteps);
    }
    crate::profile::incr(crate::profile::Ctr::DiveExhaustedSteps);
    None
}

fn frac(v: f64) -> f64 {
    let f = v - v.floor();
    f.min(1.0 - f)
}

/// Integrality screen for the lazy separator, deliberately identical to the one
/// `TreeManager::process_evaluated` applies (`branching::is_integer_feasible`
/// over the tree's `integer_vars`, tolerance `INTEGRALITY_TOL`).
///
/// It is re-derived here over the structural mask rather than borrowed from the
/// tree because `int_info` is moved into `TreeManager::new`. The two must agree:
/// a point the tree treats as integer-feasible but this screen skips would be
/// promoted to the incumbent without ever reaching the separator. The driver's
/// `is_int` is built from the same `opts.integer_cols`, and every `VarBranchInfo`
/// the driver constructs has `size == 1`, so the predicates coincide.
///
/// `INT_TOL` here and `branching::INTEGRALITY_TOL` there are both 1e-5; the
/// latter is private to that module, so the agreement is pinned by
/// `lazy_screen_matches_tree_integrality_predicate` in the tests below rather
/// than by a shared constant.
fn solution_is_integral(solution: &[f64], is_int: &[bool]) -> bool {
    for (j, &it) in is_int.iter().enumerate() {
        if !it {
            continue;
        }
        // Matches `is_integer_feasible`'s short-circuit on a truncated solution.
        if j >= solution.len() {
            return false;
        }
        if frac(solution[j]) > INT_TOL {
            return false;
        }
    }
    true
}

/// Round the finite bounds of integer columns inward (#1287): `ceil` the lower,
/// `floor` the upper, each within `INT_TOL` of an integer so a bound of
/// `2 - 1e-9` still reads as `2`. Returns `false` when a column's rounded box is
/// empty, i.e. no integer lies between its declared bounds.
///
/// Without this a fractional bound was a legal LP vertex value: `x ∈ [0, 1.5]`
/// integer came back as `x = 1.5`, and the dive clamped a rounded value to the
/// unrounded box, so a lazy master returned `x = 4` against `ub = 3.5`. The
/// rounding is a valid tightening, since no integer point lies in the part it
/// removes.
/// `DISCOPT_MILP_ROW_SIDE_ROUND`: whether the root tightens the sides of a row whose
/// columns are all integer with integral coefficients to integers
/// ([`round_integral_row_sides`]). Default ON since its §5 panel (highs-mip-replacement
/// plan 8.32: certified 17 -> 19 of 112, none lost, 0 problems); `=0` opts out. Read
/// per solve, refusing garbage.
fn row_side_round_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_ROW_SIDE_ROUND") {
        Err(_) => true,
        Ok(v) => parse_row_side_round(&v).unwrap_or_else(|e| panic!("{e}")),
    }
}

fn parse_row_side_round(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        // "" is the shell's spelling of unset: the default (on).
        "1" | "true" | "yes" | "on" | "" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!(
            "DISCOPT_MILP_ROW_SIDE_ROUND={other:?} is not recognized (expected 1 or 0)"
        )),
    }
}

/// HiGHS's integral-row side rounding (`HighsMipSolverData::runSetup`,
/// `HighsMipSolverData.cpp:964-971`, HiGHS v1.15.1, MIT; see `THIRD_PARTY_NOTICES.md`):
/// a row whose columns are all integer with integral coefficients (fractionality
/// <= `small_matrix_value`, 1e-9) has an integer activity, so its lower side becomes
/// `ceil(lower - feastol)` and its upper side `floor(upper + feastol)`. HiGHS applies it
/// to the presolved model the LP is loaded from; discopt had it only in the separators'
/// view (`lp/highs_cutgen/bridge.rs`), so its root LP was weaker (neos-555001: 910,619
/// vs HiGHS's 962,625 before any cut).
///
/// In the driver's standard form a row's sides are its slack column's bounds
/// (`a x + sigma s = b`), so the rounding is a tightening of that slack's box. Unlike
/// HiGHS, a side is only ever moved inward (`max(lower, ceil(lower - feastol))`): a
/// lower side of `3 + 5e-7` stays, where HiGHS would relax it to 3, so no point the
/// caller's rows reject is admitted. The new slack bound is nudged outward until the
/// row side it implies is no tighter than the integer, so float division cannot cut
/// an integer point either. Rows with no slack (equalities), with more than one
/// slack, marked relaxable (#2223) or whose rounded sides would cross are left alone.
/// Returns the number of sides tightened.
#[allow(clippy::too_many_arguments)]
fn round_integral_row_sides(
    csc_w: &SparseCols,
    m: usize,
    n: usize,
    ns: usize,
    is_int: &[bool],
    l: &mut [f64],
    u: &mut [f64],
    b: &[f64],
    relaxable: Option<&[bool]>,
) -> usize {
    const FEASTOL: f64 = 1e-6; // HiGHS mip_feasibility_tolerance
    const EPSILON: f64 = 1e-9; // HiGHS small_matrix_value
    let mut integral = vec![true; m];
    let mut nonempty = vec![false; m];
    for (j, &int_j) in is_int.iter().enumerate().take(ns) {
        let (ri, rv) = csc_w.col(j);
        for (&i, &v) in ri.iter().zip(rv) {
            if v == 0.0 {
                continue;
            }
            nonempty[i] = true;
            if !int_j || (v - v.round()).abs() > EPSILON {
                integral[i] = false;
            }
        }
    }
    let mut slack: Vec<Option<(usize, f64)>> = vec![None; m];
    let mut n_slack = vec![0usize; m];
    for j in ns..n {
        let (ri, rv) = csc_w.col(j);
        let nz: Vec<(usize, f64)> = ri
            .iter()
            .zip(rv)
            .filter(|(_, v)| **v != 0.0)
            .map(|(&i, &v)| (i, v))
            .collect();
        for &(i, _) in &nz {
            n_slack[i] += 1;
        }
        if nz.len() == 1 {
            slack[nz[0].0] = Some((j, nz[0].1));
        }
    }
    let mut changed = 0usize;
    for i in 0..m {
        if !integral[i] || !nonempty[i] || n_slack[i] != 1 {
            continue;
        }
        if relaxable.is_some_and(|r| r.get(i).copied().unwrap_or(false)) {
            continue;
        }
        let Some((j, sigma)) = slack[i] else { continue };
        if !sigma.is_finite() || !b[i].is_finite() {
            continue;
        }
        // Row activity r = b - sigma * s.
        let (sl, su) = (l[j], u[j]);
        let side = |s: f64, inf: f64| {
            if s.abs() >= INF {
                inf
            } else {
                b[i] - sigma * s
            }
        };
        let (rlo, rup) = if sigma > 0.0 {
            (side(su, -INF), side(sl, INF))
        } else {
            (side(sl, -INF), side(su, INF))
        };
        let rlo_new = if rlo > -INF {
            rlo.max((rlo - FEASTOL).ceil())
        } else {
            rlo
        };
        let rup_new = if rup < INF {
            rup.min((rup + FEASTOL).floor())
        } else {
            rup
        };
        if rlo_new > rup_new {
            continue;
        }
        // The slack bound that puts the row side at `r`, nudged so that the side it
        // implies is never tighter than `r` (`toward_row_lo`: implied side <= r).
        let slack_for = |r: f64, toward_row_lo: bool| -> f64 {
            let mut s = (b[i] - r) / sigma;
            for _ in 0..4 {
                let implied = b[i] - sigma * s;
                let ok = if toward_row_lo {
                    implied <= r
                } else {
                    implied >= r
                };
                if ok {
                    break;
                }
                // Moving s in the direction of sign(sigma) lowers the implied side.
                let down_side = toward_row_lo == (sigma > 0.0);
                s = if down_side {
                    next_toward(s, true)
                } else {
                    next_toward(s, false)
                };
            }
            s
        };
        let mut moved = false;
        if rlo_new > rlo {
            let s = slack_for(rlo_new, true);
            let ok = (b[i] - sigma * s) <= rlo_new;
            if ok {
                if sigma > 0.0 {
                    if s < u[j] {
                        u[j] = s;
                        moved = true;
                    }
                } else if s > l[j] {
                    l[j] = s;
                    moved = true;
                }
            }
            if moved {
                changed += 1;
            }
        }
        if rup_new < rup {
            let s = slack_for(rup_new, false);
            if (b[i] - sigma * s) >= rup_new {
                if sigma > 0.0 {
                    if s > l[j] {
                        l[j] = s;
                        changed += 1;
                    }
                } else if s < u[j] {
                    u[j] = s;
                    changed += 1;
                }
            }
        }
    }
    changed
}

/// The adjacent `f64` above (`up`) or below a finite `x` (`f64::next_up` /
/// `next_down` are newer than the crate's MSRV, 1.84).
fn next_toward(x: f64, up: bool) -> f64 {
    if x == 0.0 {
        let tiny = f64::from_bits(1);
        return if up { tiny } else { -tiny };
    }
    let bits = x.to_bits();
    // Away from zero is +1 on the bit pattern, toward zero -1, for either sign.
    let away = (x > 0.0) == up;
    f64::from_bits(if away { bits + 1 } else { bits - 1 })
}

fn round_integer_bounds(l: &mut [f64], u: &mut [f64], is_int: &[bool]) -> bool {
    for (j, &it) in is_int.iter().enumerate() {
        if !it {
            continue;
        }
        if l[j] > -INF {
            l[j] = (l[j] - INT_TOL).ceil();
        }
        if u[j] < INF {
            u[j] = (u[j] + INT_TOL).floor();
        }
        if l[j] > u[j] {
            return false;
        }
    }
    true
}

/// Row residual tolerance for accepting an LP vertex as an integer-feasible
/// point, relative to `1 + |b_i|`.
const ROW_VERIFY_TOL: f64 = 1e-6;
/// Largest floating-point error bound on a row activity, relative to
/// `1 + |b_i|`, at which the row's residual still says anything.
const ROW_ROUNDOFF_CAP: f64 = 1e-3;

/// Whether `z` satisfies the first `n_rows` rows of `A z = b` **verifiably** in
/// floating point (#1287).
///
/// The activity of row `i` is summed with its magnitude `Σ|a_ij z_j|`; the
/// round-off in that sum is bounded by `16·ε·(Σ|a_ij z_j| + |b_i|)`. A row whose
/// bound exceeds `ROW_ROUNDOFF_CAP·(1 + |b_i|)` cannot be verified at all: the
/// computed residual is noise. That is the default-box case, where
/// `y = 9.999e19, w = -9.999e19` makes `y + w` cancel to `0` and an infeasible
/// point reads as satisfying its rows. Otherwise the residual must be within
/// `ROW_VERIFY_TOL·(1 + |b_i|)` plus the round-off bound.
/// #1945: the MILP driver's single test for promoting an integral LP vertex `z` to
/// an incumbent: its ORIGINAL rows hold ([`rows_verified`]) and its original columns
/// (structurals and the original rows' slacks, i.e. a negative inequality slack too)
/// lie within the node's bounds `l`, `u` under the LP audit's own bound test
/// ([`crate::lp::simplex::primal::bounds_hold`]). `ScaledProblem::verify` already
/// refuses a scaled `Optimal` that fails the original audit; this keeps the tree
/// from adopting a point that is out of bounds whatever produced it.
fn incumbent_verified(ctx: &NodeCtx<'_>, l: &[f64], u: &[f64], z: &[f64]) -> bool {
    if !point_verified(ctx, l, u, z) {
        return false;
    }
    // #2163: the point a near-integral vertex CLAIMS is its integral realisation --
    // the dive returns it rounded and `verify_point` judges it snapped (#1380) --
    // so that point must verify too, not just the vertex as computed. A binary at
    // `1 - 5.3e-6` (inside `INT_TOL`) on a big-M row with `M ~ 30` buys ~3e-6 of
    // slack: the vertex verifies and its realisation misses the row. A point whose
    // integers are already exact snaps to itself and is judged exactly as before.
    match snap_integral(ctx, z) {
        Some(zs) => {
            let ok = point_verified(ctx, l, u, &zs);
            if !ok {
                crate::profile::incr(crate::profile::Ctr::DriverIncumbentSnapRefused);
            }
            ok
        }
        None => true,
    }
}

/// `z` with every true-integer structural column (`NodeCtx::heur_is_int`) rounded to
/// its nearest integer, or `None` when that moves nothing (the point is already its own
/// realisation). A presolve-implied column keeps its value: it is continuous in the
/// caller's problem, so the realisation needs no integrality there, and rounding it
/// would only perturb the rows (HiGHS's `checkSolution` tests `integer_cols` alone).
fn snap_integral(ctx: &NodeCtx<'_>, z: &[f64]) -> Option<Vec<f64>> {
    let k = ctx.heur_is_int.len().min(z.len());
    if (0..k).all(|j| !ctx.heur_is_int[j] || z[j] == z[j].round()) {
        return None;
    }
    let mut zs = z.to_vec();
    for (zj, &is_int) in zs.iter_mut().zip(ctx.heur_is_int) {
        if is_int {
            *zj = zj.round();
        }
    }
    Some(zs)
}

/// The original rows and the original columns' bounds hold at `z`.
fn point_verified(ctx: &NodeCtx<'_>, l: &[f64], u: &[f64], z: &[f64]) -> bool {
    if !rows_verified(ctx.csc_rc, ctx.n_w, ctx.n_orig_rows, ctx.b_w, z) {
        return false;
    }
    let k = ctx.n_orig_cols.min(z.len()).min(l.len()).min(u.len());
    let ok = crate::lp::simplex::primal::bounds_hold(&l[..k], &u[..k], &z[..k]);
    if !ok {
        crate::profile::incr(crate::profile::Ctr::DriverIncumbentBoundsRefused);
    }
    ok
}

/// #2163: the fixed-integer polish of a near-integral node vertex whose integral
/// realisation misses a row (the driver side of the Python dive's #1414 repair).
/// Fix every structural integer column at its rounded value (inside the node's
/// box, else `None`) and re-solve the node LP warm from the vertex's own basis, so
/// the continuous columns move to a point that satisfies the rows at exact
/// integers. Returns the polished full working vector (original space) and its
/// objective `cᵀx + const` when that solve is `Optimal` and the point verifies;
/// `None` otherwise.
///
/// Used only as an incumbent CANDIDATE: a verified point of the node's box (rows
/// and bounds in original units, integers exact), offered to `inject_incumbent`
/// like any heuristic point. It never fathoms the node and never touches a bound.
fn polish_integral_vertex(
    ctx: &NodeCtx<'_>,
    full_l: &[f64],
    full_u: &[f64],
    x: &[f64],
    basis: &Basis,
) -> Option<(Vec<f64>, f64)> {
    crate::profile::incr(crate::profile::Ctr::DriverPolishAttempts);
    let mut fl = full_l.to_vec();
    let mut fu = full_u.to_vec();
    for j in 0..ctx.ns {
        if ctx.heur_is_int[j] {
            let r = x[j].round();
            if r < full_l[j] || r > full_u[j] {
                return None;
            }
            fl[j] = r;
            fu[j] = r;
        }
    }
    let mut sol = ctx.problem.solve_warm(&fl, &fu, basis, ctx.simplex);
    if sol.status != LpStatus::Optimal {
        return None;
    }
    if let Some(s) = ctx.scaling {
        s.unscale_x(&mut sol.x);
    }
    // Exact integers: the solve's own value for a fixed column is its bound, but
    // write it explicitly so no rounding of the unscale can leave a residue.
    for ((xj, &fj), &is_int) in sol.x.iter_mut().zip(&fl).zip(ctx.heur_is_int) {
        if is_int {
            *xj = fj;
        }
    }
    if !point_verified(ctx, full_l, full_u, &sol.x) {
        return None;
    }
    crate::profile::incr(crate::profile::Ctr::DriverPolishVerified);
    let value = sol
        .x
        .iter()
        .zip(ctx.c_w.iter())
        .map(|(x, c)| x * c)
        .sum::<f64>()
        + ctx.obj_const;
    Some((sol.x, value))
}

fn rows_verified(csc: &SparseCols, n_cols: usize, n_rows: usize, b: &[f64], z: &[f64]) -> bool {
    let (col_ptr, row_idx, vals) = csc.raw();
    let mut act = vec![0.0f64; n_rows];
    let mut mag = vec![0.0f64; n_rows];
    for j in 0..n_cols.min(z.len()) {
        let zj = z[j];
        if zj == 0.0 {
            continue;
        }
        for p in col_ptr[j]..col_ptr[j + 1] {
            let i = row_idx[p];
            if i < n_rows {
                let t = vals[p] * zj;
                act[i] += t;
                mag[i] += t.abs();
            }
        }
    }
    (0..n_rows).all(|i| {
        let scale = 1.0 + b[i].abs();
        let roundoff = 16.0 * f64::EPSILON * (mag[i] + b[i].abs());
        roundoff.is_finite()
            && roundoff <= ROW_ROUNDOFF_CAP * scale
            && (act[i] - b[i]).abs() <= ROW_VERIFY_TOL * scale + roundoff
    })
}

fn midpoint(lb: &[f64], ub: &[f64]) -> Vec<f64> {
    lb.iter()
        .zip(ub)
        .map(|(&l, &u)| 0.5 * (l.clamp(-INF, INF) + u.clamp(-INF, INF)))
        .collect()
}

/// Build the **slack starting basis** for a standard-form LP: one zero-cost
/// singleton (slack) column per row, basic; every other column nonbasic at the
/// bound that makes its `y = 0` reduced cost `d_j = c_j` dual-feasible (lower if
/// `c_j ≥ 0`, upper if `c_j < 0`). On a covering/packing-style LP this basis is
/// dual-feasible and primal-infeasible — the dual simplex's home turf, solving it
/// in a fraction of the cold primal's phase-1+phase-2 pivots.
///
/// Returns `None` when a row has no available zero-cost singleton, or a nonbasic
/// variable can't be made dual-feasible at a *finite* bound (a free variable with
/// nonzero cost) — the caller then cold-solves. The returned basis is only ever a
/// *hint*: [`solve_lp_warm`] re-verifies dual feasibility and falls back to the
/// cold primal if it does not actually hold, so a wrong guess costs one
/// factorization, never correctness.
// The nonbasic sweep indexes `c`/`l`/`u`/`col_status` by the same `j`, so a range
// loop reads clearer than zipping four slices (matches the simplex modules).
#[allow(clippy::needless_range_loop)]
fn dual_slack_basis(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    tol: f64,
) -> Option<Basis> {
    // Assign each row a distinct zero-cost singleton column (a slack).
    let mut row_basic: Vec<i64> = vec![-1; m];
    for j in 0..n {
        if c[j] != 0.0 {
            continue; // slacks carry no objective cost (keeps y = 0)
        }
        let (rows, _vals) = sp.col(j);
        if rows.len() == 1 {
            let i = rows[0];
            if row_basic[i] < 0 {
                row_basic[i] = j as i64;
            }
        }
    }
    if row_basic.iter().any(|&x| x < 0) {
        return None; // some row has no slack (e.g. a pure equality) → cold solve
    }
    let mut is_basic = vec![false; n];
    for &j in &row_basic {
        is_basic[j as usize] = true;
    }
    // Nonbasic columns sit at the dual-feasible bound for d_j = c_j.
    let mut col_status = vec![AT_LOWER; n];
    for j in 0..n {
        if is_basic[j] {
            col_status[j] = BASIC;
        } else if c[j] > tol {
            if l[j] <= -INF {
                return None; // free var, c_j > 0 → not dual-feasible at a bound
            }
            col_status[j] = AT_LOWER;
        } else if c[j] < -tol {
            if u[j] >= INF {
                return None;
            }
            col_status[j] = AT_UPPER;
        } else {
            // |c_j| ≈ 0: dual-feasible at either bound; prefer a finite one. A FREE
            // column has neither, and must take `AT_LOWER`, the engine's "free, sits
            // at 0" encoding (`primal.rs` `run`/`nb_value`). Labeling it `AT_UPPER`
            // made every readback (`dual.rs` `assemble`, `reduced_rhs`) return
            // `u_j = 1e20`: paired sentinels cancel exactly in the rows that pair
            // them, so an infeasible point came back `optimal` (#1229).
            col_status[j] = if l[j] > -INF || u[j] >= INF {
                AT_LOWER
            } else {
                AT_UPPER
            };
        }
    }
    let basic_vars: Vec<usize> = row_basic.iter().map(|&j| j as usize).collect();
    Some(Basis {
        col_status,
        basic_vars,
    })
}

/// Cold-solve an LP, but try the dual simplex from the [`dual_slack_basis`] first
/// (a large win on covering/packing relaxations where the cold primal stalls in
/// degenerate phase-2 pivots). `solve_lp_warm` falls back to the cold primal when
/// the slack basis is unavailable or not actually dual-feasible, so the result is
/// always the same optimum — only the path differs.
///
/// Superseded in the driver by [`solve_lp_root_csc`] (T2); retained as the
/// differential ORACLE the `sparse_milp_diff` tests check the CSC root solve against
/// bit-for-bit. Removed with the dense driver at T5.
#[allow(dead_code)]
fn solve_lp_root(lp: &LpView<'_>, b: &[f64], opts: &SimplexOptions) -> crate::lp::simplex::LpSolve {
    match dual_slack_basis(
        &SparseCols::from_dense(lp.a, lp.m, lp.n),
        lp.m,
        lp.n,
        lp.c,
        lp.l,
        lp.u,
        opts.tol,
    ) {
        Some(basis) => {
            // The dual-slack warm start is an *optimization*, not a requirement: on
            // covering/packing relaxations the dual simplex reaches the optimum in a
            // handful of pivots (the #334 win). But on an ill-conditioned relaxation
            // — e.g. nvs06's geometric-mean-equilibrated McCormick LP (#350) — the
            // dual simplex degenerate-cycles to `max_iter` and burns the whole
            // enclosing MILP budget, while the cold primal solves it instantly. The
            // existing fallback only fires when the slack basis does not *qualify*
            // (`dual_slack_basis` -> None); it does NOT catch a qualifying basis whose
            // dual solve then stalls. Cap the warm attempt to a small pivot budget and
            // fall back to the cold primal when it stalls (IterLimit / Numerical).
            // Optimal/Infeasible/Unbounded warm results are exact and kept.
            let warm = solve_lp_warm(lp, b, &basis, &warm_root_opts(opts, lp.m, lp.n));
            match warm.status {
                LpStatus::IterLimit | LpStatus::Numerical => solve_lp(lp, b, opts),
                _ => warm,
            }
        }
        None => solve_lp(lp, b, opts),
    }
}

/// Sparse-native equivalent of [`solve_lp_root`] (docs/dev/sparse-milp-plan.md, T2).
/// Bit-identical to `solve_lp_root` on the same LP — the dual-slack warm start reads
/// only singleton structure + `c` (scale-invariant), the warm re-solve uses the same
/// `solve_lp_warm_scaled_csc` the node solves already trust with the same pivot cap,
/// and the cold fallback uses [`solve_lp_cols_scaled`] which reproduces `solve_lp`'s
/// `ScaledLp` equilibration exactly. It NEVER materializes the dense `m×n` matrix, so
/// the root relaxation of a large sparse binary QP solves from CSC without the dense
/// blow-up. `cols` is the (unscaled) CSC of the working matrix; `c/l/u/b` and the
/// slack layout match the dense root LP.
#[allow(clippy::too_many_arguments)] // inherent LP signature: cols + m,n,c,l,u,b,opts
fn solve_lp_root_csc(
    cols: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
) -> crate::lp::simplex::LpSolve {
    match dual_slack_basis(cols, m, n, c, l, u, opts.tol) {
        Some(basis) => {
            let lp = LpView {
                a: &[],
                m,
                n,
                c,
                l,
                u,
            };
            let warm = solve_lp_warm_scaled_csc(&lp, b, &basis, &warm_root_opts(opts, m, n), cols);
            match warm.status {
                LpStatus::IterLimit | LpStatus::Numerical => {
                    solve_lp_cols_scaled(cols.clone(), m, n, c, l, u, b, opts)
                }
                _ => warm,
            }
        }
        None => solve_lp_cols_scaled(cols.clone(), m, n, c, l, u, b, opts),
    }
}

/// Pivot-bounded options for a dual-slack *warm* root attempt. The dual-slack
/// start only ever pays off when it converges quickly (the covering-LP win is a
/// few hundred to a low-thousands pivots); past a generous multiple of the problem
/// size it is stalling, so cap it and let the caller cold-solve. The
/// size-proportional `8·(m+n)` term sits far above the largest validated
/// covering-LP win (sc2000 root ≈ 1384 pivots at m+n ≈ 2800 ⇒ cap ≈ 22400), so
/// that win is untouched; the small absolute floor only affects genuinely tiny LPs.
fn warm_root_opts(opts: &SimplexOptions, m: usize, n: usize) -> SimplexOptions {
    // Covering/packing relaxations converge in O(m+n) dual pivots (sc2000 root:
    // ≈1384 for m+n≈2800), so a generous size-proportional cap preserves that win
    // by a wide margin while a degenerate stall (nvs06: ~max_iter pivots on a tiny
    // ill-conditioned LP, #350) trips it almost immediately. The small floor keeps
    // genuinely tiny LPs from a too-eager bail (their cold solve is cheap anyway).
    let cap = (8 * (m + n)).max(512);
    let mut o = opts.clone();
    o.max_iter = o.max_iter.min(cap);
    o
}

/// Reconstruct the dense row-major `m×n` matrix from a column-major
/// [`SparseCols`]. **Temporary T1 bridge** (docs/dev/sparse-milp-plan.md): the CSC
/// entry densifies here and calls the reference dense driver so the CSC path is
/// provably bit-identical to the dense path, while T2/T3 sparsify the driver
/// internals (root solve, scaling, cut appends) and remove this densification. It
/// therefore does NOT yet fix the memory blow-up on a large sparse relaxation —
/// that is T3's job — it only establishes the entry point and its differential gate.
fn csc_to_dense(csc: &SparseCols, m: usize, n: usize) -> Vec<f64> {
    let mut a = vec![0.0; m * n];
    for j in 0..n {
        let (rows, vals) = csc.col(j);
        for (&i, &v) in rows.iter().zip(vals) {
            a[i * n + j] = v;
        }
    }
    a
}

/// CSC-input entry to the MILP branch-and-bound driver
/// (docs/dev/sparse-milp-plan.md, T1). Identical contract and result to
/// [`solve_milp`], but the equality-constraint matrix arrives column-major as a
/// [`SparseCols`] (`m` rows, `n` columns) so a large *sparse* relaxation need not be
/// densified by the caller / Python boundary. T1 bridges to the dense driver via
/// [`csc_to_dense`]; the differential harness gates it bit-identical to
/// [`solve_milp`] on the panel, and T2/T3 remove the internal densification so the
/// sparse matrix flows through untouched.
#[allow(clippy::too_many_arguments)] // inherent LP signature: csc + m,n,c,l,u,b,obj_const,opts
pub fn solve_milp_csc(
    csc: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    obj_const: f64,
    opts: &MilpOptions,
) -> MilpResult {
    let a = csc_to_dense(csc, m, n);
    let lp = LpView {
        a: &a,
        m,
        n,
        c,
        l,
        u,
    };
    solve_milp(&lp, b, obj_const, opts)
}

#[cfg(test)]
mod tests {

    /// One row `a x + sigma s = b` over integer `x` (bounds [-3, 3]) and slack box
    /// `[sl, su]`, in the driver's standard form.
    fn one_row(
        a: &[f64],
        sigma: f64,
        b: f64,
        sl: f64,
        su: f64,
    ) -> (SparseCols, Vec<f64>, Vec<f64>) {
        let ns = a.len();
        let mut dense = a.to_vec();
        dense.push(sigma);
        let sp = SparseCols::from_dense(&dense, 1, ns + 1);
        let mut l = vec![-3.0; ns];
        let mut u = vec![3.0; ns];
        l.push(sl);
        u.push(su);
        let _ = b;
        (sp, l, u)
    }

    fn round_one(
        a: &[f64],
        is_int: &[bool],
        sigma: f64,
        b: f64,
        sl: f64,
        su: f64,
    ) -> (f64, f64, usize) {
        let ns = a.len();
        let (sp, mut l, mut u) = one_row(a, sigma, b, sl, su);
        let k = round_integral_row_sides(&sp, 1, ns + 1, ns, is_int, &mut l, &mut u, &[b], None);
        (l[ns], u[ns], k)
    }

    /// neos-555001's shape: `2x + 3y >= 7.5` (surplus slack, `2x + 3y - s = 0`,
    /// `s >= 7.5`) has an integer activity, so its lower side is 8; `<= 7.5` (`+ s =
    /// 7.5`, `s >= 0`) becomes `<= 7`.
    #[test]
    fn integral_row_sides_round_inward() {
        let (sl, su, k) = round_one(&[2.0, 3.0], &[true, true], -1.0, 0.0, 7.5, INF);
        assert_eq!((k, su), (1, INF));
        assert!(sl >= 8.0 && sl <= 8.0 + 1e-12, "{sl}");
        let (sl, su, k) = round_one(&[2.0, 3.0], &[true, true], 1.0, 7.5, 0.0, INF);
        assert_eq!((k, su), (1, INF));
        assert!((sl - 0.5).abs() < 1e-12 && 7.5 - sl <= 7.0, "{sl}");
        // Both sides, scaled slack: 2.5 <= 2x - y <= 6.2 written as 2x - y + 0.5 s = 0.
        let (sl, su, k) = round_one(&[2.0, -1.0], &[true, true], 0.5, 0.0, -12.4, -5.0);
        assert_eq!(k, 2);
        assert!(-0.5 * sl <= 6.0 && -0.5 * sl > 6.0 - 1e-12, "{sl}");
        assert!(-0.5 * su >= 3.0 && -0.5 * su < 3.0 + 1e-12, "{su}");
    }

    #[test]
    fn row_side_rounding_leaves_non_integral_rows_alone() {
        // A continuous column, a fractional coefficient, a side within feastol above an
        // integer (HiGHS would relax it to the integer; we never move a side outward).
        for (a, is_int, sl) in [
            (vec![2.0, 3.0], vec![true, false], 7.5),
            (vec![2.0, 0.5], vec![true, true], 7.5),
            (vec![2.0, 3.0], vec![true, true], 3.0 + 5e-7),
            (vec![2.0, 3.0], vec![true, true], 8.0),
        ] {
            let (l2, u2, k) = round_one(&a, &is_int, -1.0, 0.0, sl, INF);
            assert_eq!((k, l2, u2), (0, sl, INF), "{a:?} {is_int:?} {sl}");
        }
        // Just below an integer, within feastol: ceil(2.9999999 - 1e-6) = 3.
        let (l2, _, k) = round_one(&[1.0, 1.0], &[true, true], -1.0, 0.0, 2.9999999, INF);
        assert_eq!((k, l2), (1, 3.0));
        // An equality row (no slack) is untouched.
        let sp = SparseCols::from_dense(&[2.0, 3.0], 1, 2);
        let (mut l, mut u) = (vec![-3.0; 2], vec![3.0; 2]);
        let k = round_integral_row_sides(&sp, 1, 2, 2, &[true, true], &mut l, &mut u, &[7.5], None);
        assert_eq!((k, l, u), (0, vec![-3.0; 2], vec![3.0; 2]));
        // A relaxable row (#2223) is untouched.
        let (sp, mut l, mut u) = one_row(&[2.0, 3.0], -1.0, 0.0, 7.5, INF);
        let k = round_integral_row_sides(
            &sp,
            1,
            3,
            2,
            &[true, true],
            &mut l,
            &mut u,
            &[0.0],
            Some(&[true]),
        );
        assert_eq!((k, l[2]), (0, 7.5));
    }

    /// Soundness sweep: on random integral rows with fractional sides and slack
    /// coefficients, every integer point the original slack box admits (checked
    /// with no tolerance) is admitted by the rounded one, and the rounding never
    /// loosens a bound.
    #[test]
    fn row_side_rounding_keeps_every_integer_point() {
        let mut seed = 2429u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 1_000_000) as f64 / 1_000_000.0
        };
        let (mut checked, mut rounded) = (0usize, 0usize);
        for _ in 0..400 {
            let a: Vec<f64> = (0..3).map(|_| (rnd() * 9.0).floor() - 4.0).collect();
            let sigma = [1.0, -1.0, 2.5, -0.3, 1e-3][(rnd() * 5.0) as usize % 5];
            let b = (rnd() - 0.5) * 20.0;
            let r1 = (rnd() - 0.5) * 20.0;
            let r2 = r1 + rnd() * 10.0;
            // Slack box from a row-activity window [r1, r2]; one side open at times.
            let (s1, s2) = ((b - r1) / sigma, (b - r2) / sigma);
            let (mut sl, mut su) = (s1.min(s2), s1.max(s2));
            if rnd() < 0.25 {
                sl = -INF;
            } else if rnd() < 0.33 {
                su = INF;
            }
            let (sp, l0, u0) = one_row(&a, sigma, b, sl, su);
            let (mut l, mut u) = (l0.clone(), u0.clone());
            rounded +=
                round_integral_row_sides(&sp, 1, 4, 3, &[true; 3], &mut l, &mut u, &[b], None);
            assert!(
                l[3] >= l0[3] && u[3] <= u0[3],
                "loosened: {l0:?}/{u0:?} -> {l:?}/{u:?}"
            );
            for x0 in -3..=3 {
                for x1 in -3..=3 {
                    for x2 in -3..=3 {
                        let act = a[0] * x0 as f64 + a[1] * x1 as f64 + a[2] * x2 as f64;
                        let s = (b - act) / sigma;
                        if s >= l0[3] && s <= u0[3] {
                            checked += 1;
                            assert!(
                                s >= l[3] && s <= u[3],
                                "cut ({x0},{x1},{x2}): s={s} not in [{}, {}] (a={a:?} sigma={sigma} b={b})",
                                l[3],
                                u[3]
                            );
                        }
                    }
                }
            }
        }
        assert!(
            checked > 10_000 && rounded > 100,
            "checked {checked}, rounded {rounded}"
        );
    }

    /// 8.33: a root round's bare NS bound abstains on a basic surplus whose reduced
    /// cost is rounding noise of the wrong sign (its box is open above, so the noise
    /// times infinity sinks the bound); the node ladder certifies it. `min x + y`,
    /// `x + y - s1 = 1`, `x - s2 = 2`, optimum 2 with duals (0, 1); noise of -1e-12 on
    /// the first dual gives `s1` a reduced cost of -1e-12.
    #[test]
    fn ns_ladder_certifies_what_the_bare_bound_abstains_on() {
        let a = [1.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0, -1.0];
        let csc = SparseCols::from_dense(&a, 2, 4);
        let c = [1.0, 1.0, 0.0, 0.0];
        let b = [1.0, 2.0];
        let l = [0.0; 4];
        let u = [10.0, 10.0, INF, INF];
        let y = [-1e-12, 1.0];
        let (cp, ri, va) = csc.raw();
        assert!(
            ns_safe_bound_csc(&y, &c, cp, ri, va, 2, 4, &b, &l, &u).is_none(),
            "the fixture no longer abstains: it tests nothing"
        );
        let d = NsData {
            csc: &csc,
            c: &c,
            b: &b,
            m: 2,
            n: 4,
            is_int_full: &[false; 4],
            tol: 1e-9,
            inc: None,
            obj_const: 0.0,
        };
        let g = ns_ladder(&d, &y, &l, &u).expect("the ladder abstained too");
        assert!(
            g <= 2.0 + 1e-12,
            "a bound above the LP optimum is unsound: {g}"
        );
        assert!(g >= 2.0 - 1e-9, "a loose ladder bound: {g}");
    }

    #[test]
    fn next_toward_steps_one_ulp() {
        for x in [1.0f64, -1.0, 7.5, -0.3, 1e-300, -1e300, 0.0] {
            let (up, down) = (next_toward(x, true), next_toward(x, false));
            assert!(up > x && down < x, "{x}: {down} {up}");
            assert_eq!(next_toward(up, false), if x == 0.0 { 0.0 } else { x });
            assert_eq!(next_toward(down, true), if x == 0.0 { 0.0 } else { x });
        }
    }

    #[test]
    fn row_side_round_flag_refuses_garbage() {
        for on in ["1", "true", " YES ", "on", "", "  "] {
            assert_eq!(parse_row_side_round(on), Ok(true), "{on:?}");
        }
        for off in ["0", "false", "no", "off", " OFF "] {
            assert_eq!(parse_row_side_round(off), Ok(false), "{off:?}");
        }
        assert!(parse_row_side_round("maybe").is_err());
    }

    /// An unrecognized flag value must refuse loudly, not fall through to an arm.
    /// A panel that exports `=on` and is handed OFF produces a comparison of the
    /// OFF arm against itself and reports it as a result (CLAUDE.md §6).
    #[test]
    fn obj_lattice_subst_flag_refuses_garbage_instead_of_picking_an_arm() {
        for off in ["0", "false", "no", " NO ", "False"] {
            assert!(
                !parse_obj_lattice_subst_flag(off).unwrap(),
                "{off:?} must read as off"
            );
        }
        // "" is the shell's way of spelling "unset", so it takes the default (on)
        // rather than quietly selecting the opposite arm.
        for on in ["", "  ", "1", "true", "yes", " YES ", "True"] {
            assert!(
                parse_obj_lattice_subst_flag(on).unwrap(),
                "{on:?} must read as on"
            );
        }
        for bad in ["on", "2", "enable", "-1", "0.0"] {
            assert!(
                parse_obj_lattice_subst_flag(bad).is_err(),
                "{bad:?} must be refused, not silently mapped to an arm"
            );
        }
    }
    use super::*;

    /// #1229: a zero-cost FREE column must never be parked `AT_UPPER` by the slack
    /// basis — its upper bound is the `INF` sentinel, so every readback returned
    /// `1e20` for it and `issue-2388.lp` came back `optimal` at an infeasible point.
    #[test]
    fn dual_slack_basis_never_parks_a_free_column_at_the_sentinel() {
        // Row 0: s0 + x1 + x2 = 1. Columns: s0 slack in [0, inf] (the first
        // zero-cost singleton, so it is the row's basic column), x1 free, x2 in
        // [-inf, 3], x3 free and in no row. All costs 0.
        let (m, n) = (1, 4);
        let dense = vec![1.0, 1.0, 1.0, 0.0];
        let sp = SparseCols::from_dense(&dense, m, n);
        let c = vec![0.0; n];
        let l = vec![0.0, -INF, -INF, -INF];
        let u = vec![INF, INF, 3.0, INF];
        let basis = dual_slack_basis(&sp, m, n, &c, &l, &u, 1e-9).expect("slack basis exists");
        assert_eq!(basis.basic_vars, vec![0]);
        assert_eq!(basis.col_status[0], BASIC);
        for j in [1, 3] {
            assert_eq!(
                basis.col_status[j], AT_LOWER,
                "free column {j} must sit at 0 (AT_LOWER), not at the sentinel upper bound"
            );
        }
        // An open-below column with a finite upper bound still takes that bound.
        assert_eq!(basis.col_status[2], AT_UPPER);
    }

    // ---- objective-lattice fathoming (DISCOPT_OBJ_INTEGRALITY) ----

    /// The odd-hole vertex cover on `k` vertices (`k` odd): `min Σ x_i` subject to
    /// `x_i + x_{i+1} >= 1` around the cycle, `x` binary. Its LP relaxation sits at
    /// exactly `k/2` (all halves) while the integer optimum is `(k+1)/2` — a gap of
    /// half a unit that **no** cut in the engine closes and that branching can only
    /// close by enumerating the cycle. The half unit is precisely what objective
    /// integrality is for, so this fixture isolates the rule.
    ///
    /// Working form: `A x = b` with a surplus column per row.
    fn odd_cycle_cover(
        k: usize,
    ) -> (
        SparseCols,
        usize,
        usize,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        assert!(k >= 3 && k % 2 == 1, "odd hole needs an odd k >= 3");
        let (ns, m) = (k, k);
        let n = ns + m;
        let mut dense = vec![0.0f64; m * n];
        for i in 0..m {
            dense[i * n + i] = 1.0;
            dense[i * n + (i + 1) % k] = 1.0;
            dense[i * n + ns + i] = -1.0;
        }
        let sp = SparseCols::from_dense(&dense, m, n);
        let mut c = vec![0.0f64; n];
        for cj in c.iter_mut().take(ns) {
            *cj = 1.0;
        }
        let b = vec![1.0; m];
        let l = vec![0.0; n];
        let mut u = vec![INF; n];
        for uj in u.iter_mut().take(ns) {
            *uj = 1.0;
        }
        (sp, m, ns, c, b, l, u)
    }

    /// Cycle length for the fixture. Odd, and large enough that the OFF arm has to
    /// enumerate rather than stumble into the answer at the root.
    const K: usize = 15;

    /// Driver options for the cover fixture: the engine's own defaults for every
    /// lever, so the test measures the lattice rule and not a bespoke configuration.
    fn cover_opts(ns: usize) -> MilpOptions {
        MilpOptions {
            n_struct: ns,
            integer_cols: (0..ns).collect(),
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_work: None,
            max_nodes: 100_000,
            max_open_nodes: None,
            time_limit_s: None,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            rel_gap_max_abs: false,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            sym_dynamic: None,
            sym_orbital: None,
            sym_orbitopal: None,
            extend_no_incumbent_s: None,
            gap_tol: 1e-9,
            abs_gap_tol: None,
            root_cuts: 0,
            cut_rounds: 1,
            gmi_cuts: false,
            cmir_cuts: false,
            cut_select: false,
            node_cuts: false,
            max_pool_cuts: 0,
            heuristics: true,
            presolve: true,
            strong_branch: true,
            node_propagation: false,
            reduced_cost_fixing: true,
            sb_max_cands: 8,
            sb_node_budget: 1000,
            initial_incumbent: None,
            node_hook_rounds: 0,
            node_hook_cut_cap: 0,
            root_cut_time_s: None,
            root_cut_noinc_time_s: None,
            relaxable_rows: None,
            batched_search: false,
            root_cut_prune: true,
            simplex: SimplexOptions::default(),
        }
    }

    /// #2354 fixture, the measured signature in miniature: `x` integer, `w`, `y`
    /// continuous (`y` costs 5), one slack. Row 0 `x + w + y = 78000.05`, row 1
    /// `1000 w <= 0`. Aggregating `w` out of row 1 gives a row with right-hand side
    /// 7.8e7, whose relative tolerance (78) admits `x = 78000, y = 0`; postsolved,
    /// that point has `w = 0.05` and misses row 1 by 50. Returns the standard form
    /// `(csc, m, n, c, l, u, b)` and its row form.
    #[allow(clippy::type_complexity)]
    fn repair_fixture(
        y_ub: f64,
    ) -> (
        SparseCols,
        usize,
        usize,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        crate::bnb::milp_presolve::RowForm,
    ) {
        // Columns x, w, y, s1 (row 1's slack, s1 >= 0).
        let csc = SparseCols::from_csc(
            vec![0, 1, 3, 4, 5],
            vec![0, 0, 1, 0, 1],
            vec![1.0, 1.0, 1000.0, 1.0, 1.0],
        );
        let c = vec![1.0, 0.0, 5.0, 0.0];
        let l = vec![0.0, -1e6, 0.0, 0.0];
        let u = vec![2e5, 1e6, y_ub, INF];
        let b = vec![78000.05, 0.0];
        let rf = crate::bnb::milp_presolve::RowForm {
            n: 3,
            rows: vec![
                (vec![0, 1, 2], vec![1.0, 1.0, 1.0]),
                (vec![1], vec![1000.0]),
            ],
            lo: vec![78000.05, f64::NEG_INFINITY],
            up: vec![78000.05, 0.0],
            c: c[..3].to_vec(),
            l: l[..3].to_vec(),
            u: u[..3].to_vec(),
            is_int: vec![true, false, false],
        };
        (csc, 2, 4, c, l, u, b, rf)
    }

    fn reduced_result(status: MilpStatus, obj: f64, bound: f64) -> MilpResult {
        MilpResult {
            status,
            stop: MilpStop::None,
            x: Vec::new(),
            obj,
            bound,
            nodes: 7,
            lp_iters: 11,
            lazy_calls: 0,
            lazy_requeues: 0,
            node_calls: 0,
            node_cuts_added: 0,
            root_cut_rows: 0,
            strong_probe_lps: 0,
            bound_hook_calls: 0,
            bound_hook_raised: 0,
        }
    }

    /// The tolerance-accepted reduced point, postsolved.
    const REPAIR_BAD_X: [f64; 3] = [78000.0, 0.05, 0.0];

    /// #2354: a postsolved point that misses an original row is repaired (integers
    /// fixed, the LP re-solved for the continuous columns) instead of discarding the
    /// reduced search; the repair passes the unchanged verification, carries its own
    /// objective, and keeps the reduced certificate because it closes the gap.
    #[test]
    fn presolve_repairs_a_postsolved_point_the_original_rows_reject() {
        use crate::bnb::milp_presolve::row_form_feasible;
        let (csc, m, n, c, l, u, b, rf) = repair_fixture(1.0);
        assert!(
            !row_form_feasible(&rf, &REPAIR_BAD_X, 1e-6),
            "the fixture must fail (§6)"
        );
        // The true optimum: x = 78000, w = 0, y = 0.05, objective 78000.25.
        let mut res = reduced_result(MilpStatus::Optimal, 78000.0, 78000.25 - 1e-7);
        let opts = cover_opts(3);
        let got = settle_postsolved(
            &csc,
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            0.0,
            &rf,
            REPAIR_BAD_X.to_vec(),
            &mut res,
            &opts,
        )
        .expect("the fixed-integer repair verifies and closes the gap");
        assert!(row_form_feasible(&rf, &got, 1e-6), "{got:?}");
        assert_eq!(got[0], 78000.0, "the integer stays at its rounded value");
        assert!(
            (got[2] - 0.05).abs() <= 1e-9 && got[1].abs() <= 1e-9,
            "{got:?}"
        );
        assert!(
            (res.obj - 78000.25).abs() <= 1e-9,
            "objective is the repair's: {}",
            res.obj
        );
        assert_eq!(res.status, MilpStatus::Optimal);
        assert_eq!(
            (res.nodes, res.lp_iters),
            (7, 11),
            "the reduced search is kept"
        );
    }

    /// #2354: a repair that does not close the reduced gap is no certificate; the
    /// original is solved, seeded with the verified repair rather than cold. A
    /// limit-stopped reduced search keeps its status and returns the repair.
    #[test]
    fn presolve_repair_that_misses_the_gap_seeds_the_original_solve() {
        use crate::bnb::milp_presolve::row_form_feasible;
        let (csc, m, n, c, l, u, b, rf) = repair_fixture(1.0);
        let mut opts = cover_opts(3);
        opts.gap_tol = 1e-9;
        opts.abs_gap_tol = None;
        let mut res = reduced_result(MilpStatus::Optimal, 78000.0, 78000.0);
        let seed = settle_postsolved(
            &csc,
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            0.0,
            &rf,
            REPAIR_BAD_X.to_vec(),
            &mut res,
            &opts,
        )
        .expect_err("an open gap is not a certificate");
        let seed = seed.expect("the verified repair seeds the original solve");
        assert!(row_form_feasible(&rf, &seed, 1e-6), "{seed:?}");
        let mut res = reduced_result(MilpStatus::NodeLimit, 78000.0, 78000.0);
        let got = settle_postsolved(
            &csc,
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            0.0,
            &rf,
            REPAIR_BAD_X.to_vec(),
            &mut res,
            &opts,
        )
        .expect("a limit-stopped search returns its repaired incumbent");
        assert!(row_form_feasible(&rf, &got, 1e-6));
        assert_eq!(res.status, MilpStatus::NodeLimit);
        assert!((res.obj - 78000.25).abs() <= 1e-9);
    }

    /// #2354: integers that admit no exact completion, only one within the
    /// verification tolerance (the measured master in miniature: a lot row
    /// `78000 w = x` and a budget row that the lot value misses by 2.3e-8). The exact
    /// fixed LP is infeasible; the repair finds the tolerance completion, putting the
    /// residual on the budget row rather than the lot row, and it verifies.
    #[test]
    fn presolve_repair_finds_a_completion_only_the_tolerance_admits() {
        use crate::bnb::milp_presolve::row_form_feasible;
        let budget = 848.0 / 78000.0 + 2.3e-8;
        // Columns x (integer), w; rows: 78000 w - x = 0, w = budget. No slacks.
        let csc = SparseCols::from_csc(vec![0, 1, 3], vec![0, 0, 1], vec![-1.0, 78000.0, 1.0]);
        let (c, l, u, b) = (
            vec![0.0, 1.0],
            vec![0.0, 0.0],
            vec![1e4, 1.0],
            vec![0.0, budget],
        );
        let rf = crate::bnb::milp_presolve::RowForm {
            n: 2,
            rows: vec![(vec![0, 1], vec![-1.0, 78000.0]), (vec![1], vec![1.0])],
            lo: vec![0.0, budget],
            up: vec![0.0, budget],
            c: c.clone(),
            l: l.clone(),
            u: u.clone(),
            is_int: vec![true, false],
        };
        let bad = vec![848.0, budget];
        assert!(
            !row_form_feasible(&rf, &bad, PRESOLVE_VERIFY_TOL),
            "fixture (§6)"
        );
        let exact = crate::lp::simplex::solve_lp_cols_scaled(
            csc.clone(),
            2,
            2,
            &c,
            &[848.0, 0.0],
            &[848.0, 1.0],
            &b,
            &cover_opts(2).simplex,
        );
        // The exact fixed LP has no point. The LP route used to say so; since primal
        // pricing skips the fixed `x` (`DISCOPT_LP_PRIMAL_SKIP_FIXED`) it may return a
        // point within its feasibility tolerance instead, which must then be one the
        // presolve verification also admits.
        if exact.status == LpStatus::Optimal {
            assert!(
                row_form_feasible(&rf, &exact.x, PRESOLVE_VERIFY_TOL),
                "{:?}",
                exact.x
            );
        }
        let (xr, vr) =
            repair_postsolved(&csc, 2, 2, &c, &l, &u, &b, 0.0, &rf, &bad, &cover_opts(2))
                .expect("a completion within the verification tolerance exists");
        assert!(row_form_feasible(&rf, &xr, PRESOLVE_VERIFY_TOL), "{xr:?}");
        assert_eq!(xr[0], 848.0);
        assert!(
            (xr[1] - 848.0 / 78000.0).abs() <= 1e-12,
            "lot row kept exact: {xr:?}"
        );
        assert!((vr - xr[1]).abs() <= 1e-15);
    }

    /// #2354: the repair never weakens anything. No continuous room (`y` fixed at 0):
    /// the repair LP is infeasible and the original is solved cold, unseeded. A repair
    /// below the reduced bound means the two disagree, and neither is used. A point
    /// that already verifies is returned untouched.
    #[test]
    fn presolve_repair_refuses_what_it_cannot_verify() {
        let opts = cover_opts(3);
        let (csc, m, n, c, l, u, b, rf) = repair_fixture(0.0);
        let mut res = reduced_result(MilpStatus::Optimal, 78000.0, 78000.0);
        let out = settle_postsolved(
            &csc,
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            0.0,
            &rf,
            REPAIR_BAD_X.to_vec(),
            &mut res,
            &opts,
        );
        assert_eq!(out, Err(None), "no fixed-integer completion exists");
        let (csc, m, n, c, l, u, b, rf) = repair_fixture(1.0);
        let mut res = reduced_result(MilpStatus::NodeLimit, 78000.0, 78001.0);
        let out = settle_postsolved(
            &csc,
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            0.0,
            &rf,
            REPAIR_BAD_X.to_vec(),
            &mut res,
            &opts,
        );
        assert_eq!(out, Err(None), "a repair below the bound is not trusted");
        let good = vec![78000.0, 0.0, 0.05];
        let mut res = reduced_result(MilpStatus::Optimal, 78000.25, 78000.25);
        let out = settle_postsolved(
            &csc,
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            0.0,
            &rf,
            good.clone(),
            &mut res,
            &opts,
        );
        assert_eq!(out, Ok(good));
        assert_eq!(res.obj, 78000.25);
    }

    #[test]
    fn odd_cycle_cover_lp_bound_really_is_fractional() {
        // Anti-vacuity (CLAUDE.md §6): if the relaxation were already integral the
        // fathoming test below would prove nothing about the lattice rule.
        let (sp, m, ns, c, b, l, u) = odd_cycle_cover(K);
        let n = l.len();
        let sol =
            crate::lp::simplex::solve_lp_cols(sp, m, n, &c, &l, &u, &b, &SimplexOptions::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(
            (sol.obj - K as f64 / 2.0).abs() < 1e-6,
            "fixture must relax to k/2, got {} (ns={ns})",
            sol.obj
        );
    }

    /// End-to-end soundness: the driver wires the lattice in, and the answer is
    /// still right. The node-level behaviour of the rule is pinned in
    /// `tree_manager`'s tests; what this covers is the wiring — a granularity read
    /// off the wrong vector, or applied in the wrong objective sense, shows up here
    /// as a wrong optimum or a bound above it.
    #[test]
    fn odd_cycle_cover_solves_correctly_with_the_lattice_wired_in() {
        let (sp, m, ns, c, b, l, u) = odd_cycle_cover(K);
        let n = l.len();
        let is_int: Vec<bool> = (0..n).map(|j| j < ns).collect();
        // Anti-vacuity (CLAUDE.md §6): the driver's detector must actually fire on
        // this fixture, or the run below exercises nothing.
        assert_eq!(
            crate::bnb::obj_integral::objective_granularity(
                &c[..ns],
                &is_int[..ns],
                &l[..ns],
                &u[..ns]
            )
            .map(|lat| lat.spacing),
            Some(1.0),
            "fixture must present a unit objective lattice"
        );
        let opts = cover_opts(ns);
        let res = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &opts);
        let optimum = ((K + 1) / 2) as f64;
        assert_eq!(
            res.status,
            MilpStatus::Optimal,
            "must certify, not merely find"
        );
        assert!(
            (res.obj - optimum).abs() < 1e-6,
            "optimum is {optimum}, got {} -- a wrong objective here means the cutoff \
             fathomed the optimum (CLAUDE.md §1)",
            res.obj
        );
        assert!(
            res.bound <= optimum + 1e-6,
            "dual bound {} exceeds the true optimum -- false certificate",
            res.bound
        );
    }

    /// HiGHS's `integer_cols` / `integral_cols` split (`MilpOptions::implied_int_cols`).
    ///
    /// `min 2 x0 + x1 + 2 x2` s.t. `2 x0 + 2 x2 >= 3`, `x0 + x1 + x2 >= 2`; `x0, x2` in
    /// `[0, 5]` integer, `x1` in `[0, 10]` continuous in the caller's problem but
    /// integral at some optimum (HiGHS's dual implied-integer rule: its one row has
    /// every other column integer with unit ratio and an integral side, and its bounds
    /// are integral), so it is passed as `integer_cols` and marked implied. The LP
    /// optimum is 3.5 (`x0 + x2 = 1.5`, `x1 = 0.5`), the integer optimum 4
    /// (`x0 + x2 = 2`, `x1 = 0`), and the lattice over `integer_cols` has spacing 1.
    ///
    /// 1. A heuristic point with `x1` fractional (the seed `(2, 0.5, 0)`, objective 4.5)
    ///    is accepted when `x1` is implied, and refused when it is a true integer.
    /// 2. The lattice cutoff stays sound with that off-lattice incumbent: `4.5 - 1`
    ///    would fathom the root (bound 3.5, lifted to 4) and certify 4.5; the
    ///    `optimum_only` cutoff (largest lattice point below 4.5, i.e. 4) keeps it.
    #[test]
    fn implied_integer_columns_are_continuous_for_heuristics_only() {
        let (ns, m) = (3usize, 2usize);
        let n = ns + m;
        #[rustfmt::skip]
        let dense = vec![
            2.0, 0.0, 2.0, -1.0, 0.0,
            1.0, 1.0, 1.0, 0.0, -1.0,
        ];
        let sp = SparseCols::from_dense(&dense, m, n);
        let c = vec![2.0, 1.0, 2.0, 0.0, 0.0];
        let b = vec![3.0, 2.0];
        let l = vec![0.0; n];
        let u = vec![5.0, 10.0, 5.0, INF, INF];
        let seed = vec![2.0, 0.5, 0.0];
        let mut checks = 0usize;
        let run = |implied: Vec<usize>, max_nodes: usize| {
            let mut o = cover_opts(ns);
            o.implied_int_cols = implied;
            o.max_nodes = max_nodes;
            o.heuristics = false;
            o.strong_branch = false;
            o.initial_incumbent = Some(seed.clone());
            solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &o)
        };
        // Anti-vacuity: the relaxation is fractional and the lattice fires, or the
        // cutoff arm below proves nothing.
        let lp = crate::lp::simplex::solve_lp_cols(
            sp.clone(),
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            &SimplexOptions::default(),
        );
        assert_eq!(lp.status, LpStatus::Optimal);
        assert!((lp.obj - 3.5).abs() < 1e-9, "LP bound {}", lp.obj);
        checks += 1;
        // 1. The seed alone (no node solved): accepted only with `x1` implied.
        let with = run(vec![1], 0);
        assert!(
            (with.obj - 4.5).abs() < 1e-9 && (with.x[1] - 0.5).abs() < 1e-12,
            "seed with a fractional implied column must be the incumbent: obj {} x {:?}",
            with.obj,
            with.x
        );
        checks += 1;
        let without = run(Vec::new(), 0);
        assert!(
            !without.obj.is_finite(),
            "the same seed must be refused when x1 is a true integer: obj {}",
            without.obj
        );
        checks += 1;
        // 2. The full solve from the off-lattice incumbent certifies the optimum.
        let full = run(vec![1], 100_000);
        assert_eq!(full.status, MilpStatus::Optimal, "must certify");
        assert!(
            (full.obj - 4.0).abs() < 1e-6,
            "optimum is 4, got {} -- 4.5 means the lattice cutoff fathomed the optimum \
             from an off-lattice incumbent (CLAUDE.md §1)",
            full.obj
        );
        assert!(
            full.bound <= 4.0 + 1e-6,
            "bound {} above the optimum",
            full.bound
        );
        checks += 1;
        // An implied column outside `integer_cols` is refused loudly.
        let bad = std::panic::catch_unwind(|| {
            let mut o = cover_opts(ns);
            o.integer_cols = vec![0, 2];
            o.implied_int_cols = vec![1];
            solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &o)
        });
        assert!(
            bad.is_err(),
            "implied_int_cols outside integer_cols must panic"
        );
        checks += 1;
        eprintln!("implied-int heuristic mask: {checks} checks");
        assert_eq!(checks, 5);
    }

    /// Same cover, but one unit of continuous cost. The objective can now take any
    /// value, so the detector must refuse — pruning on `U - 1` here could fathom a
    /// solution worth `U - 0.3`.
    #[test]
    fn a_continuous_cost_column_disables_the_lattice_rule() {
        let (sp, m, ns, mut c, b, l, mut u) = odd_cycle_cover(K);
        let n = l.len();
        // Give the first surplus column a real cost and a finite bound.
        c[ns] = 0.3;
        u[ns] = 1.0;
        let is_int: Vec<bool> = (0..n).map(|j| j < ns).collect();
        assert_eq!(
            crate::bnb::obj_integral::objective_granularity(&c, &is_int, &l, &u)
                .map(|lat| lat.spacing),
            None,
            "a costed continuous column must disable the lattice"
        );
        let opts = cover_opts(ns);
        let res = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &opts);
        assert_eq!(res.status, MilpStatus::Optimal);
        assert!(
            res.bound <= res.obj + 1e-6,
            "bound {} above incumbent {}",
            res.bound,
            res.obj
        );
    }

    // ---- #1066: reduced-cost fixing reuses the LP's own duals ----

    /// A small covering-style LP with integer structurals, in the driver's working
    /// form `A x = b, l <= x <= u` (explicit slacks), plus an incumbent loose enough
    /// that the gap actually admits fixings.
    fn rc_fix_fixture() -> (
        SparseCols,
        usize,
        usize,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        // min  4a + 3b + 5c   s.t.  a + b + c >= 1,  a + 2b + 4c >= 1,  0 <= . <= 3
        // Rows carry surplus columns (coefficient -1) to reach equality form.
        //
        // The upper bound is 3, not 1, on purpose: with a unit box the optimum puts
        // `b` ON its bound, so every integer column comes back nonbasic-at-bound or
        // basic-and-skipped and reduced-cost fixing has nothing to fix. Here the
        // optimum is `b = 1` (basic, interior), `a = c = 0` at their lower bounds
        // with strictly positive reduced costs 1 and 2 -- so the fixing actually
        // bites and a test over this fixture is not vacuous (CLAUDE.md §6).
        let (ns, m) = (3usize, 2usize);
        let n = ns + m;
        let mut dense = vec![0.0f64; m * n];
        let rows = [[1.0, 1.0, 1.0], [1.0, 2.0, 4.0]];
        for (i, r) in rows.iter().enumerate() {
            for (j, v) in r.iter().enumerate() {
                dense[i * n + j] = *v;
            }
            dense[i * n + ns + i] = -1.0;
        }
        let sp = SparseCols::from_dense(&dense, m, n);
        let c = vec![4.0, 3.0, 5.0, 0.0, 0.0];
        let b = vec![1.0, 1.0];
        let l = vec![0.0; n];
        let u = vec![3.0, 3.0, 3.0, INF, INF];
        (sp, m, ns, c, b, l, u)
    }

    #[test]
    fn rc_fix_reuses_the_solve_duals_and_matches_the_refactor_path() {
        // The #1066 claim: the duals the LP solve exports ARE `y = B^-T c_B`, so
        // reusing them must produce exactly the fixings the from-scratch sparse
        // refactorization produced. If the two disagree the reuse is not a
        // bound-neutral refactor and must not ship.
        let (sp, m, ns, c, b, l, u) = rc_fix_fixture();
        let n = l.len();
        let opts = SimplexOptions::default();
        let sol = crate::lp::simplex::solve_lp_cols(sp.clone(), m, n, &c, &l, &u, &b, &opts);
        assert_eq!(sol.status, LpStatus::Optimal, "fixture LP must solve");
        assert_eq!(
            sol.dual.len(),
            m,
            "Optimal must export row duals (#1066 rests on it)"
        );
        let is_int = vec![true, true, true, false, false];

        let mut checks = 0;
        let mut fixed = 0;
        // Sweep incumbents so the gap ranges from tight (fixings bite) to loose
        // (none do): both regimes must agree, not just the one that happens to fix.
        for k in 0..12 {
            let incumbent = sol.obj + 0.25 * k as f64;
            let reuse = reduced_cost_fix(
                &sp, m, &c, &sol.basis, &sol.dual, sol.obj, incumbent, &l, &u, ns, &is_int,
                opts.tol,
            );
            // An empty `dual` is exactly what a failed btran leaves behind, and it
            // is what drives the legacy from-scratch factorization branch.
            let refac = reduced_cost_fix(
                &sp,
                m,
                &c,
                &sol.basis,
                &[],
                sol.obj,
                incumbent,
                &l,
                &u,
                ns,
                &is_int,
                opts.tol,
            );
            assert_eq!(
                reuse.is_some(),
                refac.is_some(),
                "k={k}: the two dual sources disagree on whether anything was fixed"
            );
            if let (Some((rl, ru)), Some((fl, fu))) = (reuse, refac) {
                assert_eq!(rl, fl, "k={k}: lower bounds differ between dual sources");
                assert_eq!(ru, fu, "k={k}: upper bounds differ between dual sources");
                fixed += 1;
            }
            checks += 1;
        }
        assert_eq!(checks, 12, "probe must have compared every incumbent");
        // Agreement on twelve `None`s would be agreement about nothing: at least one
        // rung must actually have produced a fixing for the comparison to mean
        // anything (CLAUDE.md §6).
        assert!(
            fixed >= 1,
            "no incumbent on the ladder produced a fixing at all"
        );
    }

    /// #1409 Finding 1: the divisor `d_j = c_j − A_jᵀy` is a cancelling difference, so
    /// its round-off is bounded by `S_j = |c_j| + Σ|a_ij y_i|`, not by `|d_j|`.
    /// **Over**-stating `|d_j|` shrinks `⌊gap/|d_j|⌋` and can land it a whole integer
    /// low, writing an upper bound that excludes an improving point — a false
    /// tightening on a default-ON, certifying path.
    ///
    /// The witness below was derived in exact rational arithmetic (`fractions.Fraction`,
    /// so no float stands in for the truth anywhere in its construction) and its
    /// before/after behaviour predicted before this fix was written:
    ///
    /// | quantity | value |
    /// |---|---|
    /// | `S_j` | 2.0000001e14 |
    /// | `d_j` exact | `10000000.0` |
    /// | `d_j` as the CSC loop computes it | `10000000.00625` |
    /// | `U − z` | `30000000.0093745` |
    /// | valid `maxk = ⌊(U−z)/d_j⌋` | **3** |
    /// | `maxk` the pre-fix code wrote | **2** |
    ///
    /// Objective at `x_j = 3` is `z + 3·d_j = −0.0093745`, i.e. it beats the incumbent
    /// `U = 0` by 9.37e-3 — **9374× the solver's 1e-6 absolute tolerance**, so the
    /// excluded point is not within noise of the incumbent. Meanwhile the gap's `1e-6`
    /// relative slack supplies a widening of only 3.3e-14 here: it is relative to the
    /// *gap* while the error is relative to the *divisor*, which is why it cannot cover
    /// this and why the fix deflates the divisor rather than widening the gap further.
    #[test]
    fn rc_fix_never_excludes_an_improving_point_when_the_divisor_cancels() {
        let mut asserts = 0usize;

        // One structural integer column on a box [0, 10], plus one slack per row so
        // the `m` slacks can be the basis and the structural column sits AT_LOWER.
        let (ns, m) = (1usize, 4usize);
        let n = ns + m;
        // Column 0's nonzeros, in CSC (row) order. Summed left to right against
        // y = 1 this is fl(1e14 + 0.1 − 1e14 − 10000000.1): the two 1e14 partial sums
        // round, and the residue lands 6.25e-3 ABOVE the exact −1e7.
        let col0 = [1e14, 0.1, -1e14, -10000000.1];
        let mut dense = vec![0.0f64; m * n];
        for (i, v) in col0.iter().enumerate() {
            dense[i * n] = *v;
            dense[i * n + ns + i] = 1.0; // slack column i, row i
        }
        let sp = SparseCols::from_dense(&dense, m, n);

        let c = vec![0.0; n];
        let l = vec![0.0; n];
        let mut u = vec![INF; n];
        u[0] = 10.0;
        let is_int = {
            let mut v = vec![false; n];
            v[0] = true;
            v
        };
        // Duals are handed in directly (the reuse path): `dual.len() == m` and finite,
        // so no factorization is attempted and `y` is exactly this vector.
        let y = vec![1.0f64; m];
        let basis = Basis::from_basic(n, (ns..n).collect());
        assert_eq!(
            basis.col_status[0], AT_LOWER,
            "the column under test must be nonbasic at its lower bound"
        );
        asserts += 1;

        // --- the premise: this fixture really does mis-compute the divisor ---
        // Without this, a fix that made the function refuse everything would pass the
        // soundness assertion below vacuously (CLAUDE.md §6).
        let (dot, dot_abs, nnz) = sp.dot_with_magnitude(0, &y);
        let dj_computed = c[0] - dot;
        const DJ_EXACT: f64 = 10_000_000.0;
        assert_eq!(nnz, 4, "the witness column must have all four nonzeros");
        asserts += 1;
        assert!(
            dj_computed > DJ_EXACT,
            "premise broken: the computed divisor {dj_computed:?} must OVERSTATE the \
             exact {DJ_EXACT:?}, else this fixture cannot express the defect"
        );
        asserts += 1;
        assert!(
            dot_abs > 1e14,
            "premise broken: S_j = {dot_abs:?} must dwarf |d_j| for the cancellation \
             to matter"
        );
        asserts += 1;

        // --- the soundness property ---
        // z chosen so ⌊(U − z)/d_j_exact⌋ = 3 with x_j = 3 strictly improving.
        let node_obj = -30_000_000.009_374_5f64;
        let incumbent = 0.0f64;
        const MAXK_VALID: f64 = 3.0;
        let obj_at_maxk = node_obj + MAXK_VALID * DJ_EXACT;
        assert!(
            obj_at_maxk < incumbent - 1e-6,
            "premise broken: x_j = {MAXK_VALID} must beat the incumbent by more than \
             the solver's own absolute tolerance, got objective {obj_at_maxk:?}"
        );
        asserts += 1;

        let fixed = reduced_cost_fix(
            &sp, m, &c, &basis, &y, node_obj, incumbent, &l, &u, ns, &is_int, 1e-9,
        );
        let (_, new_u) = fixed.expect(
            "the fixture must still produce a fixing — a `None` here would satisfy \
             'the optimum survived' trivially and prove nothing (CLAUDE.md §6)",
        );
        // The bound must not exclude the improving point. Pre-fix this wrote 2.0.
        assert!(
            new_u[0] >= MAXK_VALID,
            "FALSE TIGHTENING: new_u[0] = {:?} excludes the improving point x_j = \
             {MAXK_VALID}, whose objective {obj_at_maxk:?} beats the incumbent \
             {incumbent:?}",
            new_u[0]
        );
        asserts += 1;
        // ...and it must still be a real tightening, or the fix bought soundness by
        // disabling the feature.
        assert!(
            new_u[0] < u[0] - 0.5,
            "the fixing became a no-op: new_u[0] = {:?} vs the original box upper \
             bound {:?}",
            new_u[0],
            u[0]
        );
        asserts += 1;

        assert_eq!(asserts, 7, "probe must have executed every assertion");
    }

    /// The capability control for the test above: deflating the divisor must not turn
    /// reduced-cost fixing off on an ordinary well-scaled column, where `S_j` is the
    /// same order as `|d_j|` and the error bound is negligible. Without this, the
    /// #1409 fix could be "refuse everything" and the soundness test would still pass.
    #[test]
    fn rc_fix_still_fixes_an_ordinary_well_scaled_column() {
        let (sp, m, ns, c, _b, l, u) = rc_fix_fixture();
        let n = l.len();
        let opts = SimplexOptions::default();
        let sol = crate::lp::simplex::solve_lp_cols(sp.clone(), m, n, &c, &l, &u, &_b, &opts);
        assert_eq!(sol.status, LpStatus::Optimal, "fixture LP must solve");
        let is_int = vec![true, true, true, false, false];

        let mut fixings = 0usize;
        for k in 0..12 {
            let incumbent = sol.obj + 0.25 * k as f64;
            if reduced_cost_fix(
                &sp, m, &c, &sol.basis, &sol.dual, sol.obj, incumbent, &l, &u, ns, &is_int,
                opts.tol,
            )
            .is_some()
            {
                fixings += 1;
            }
        }
        assert!(
            fixings >= 1,
            "the divisor deflation disabled reduced-cost fixing on a well-scaled \
             column: no incumbent on a 12-rung ladder produced a fixing"
        );
    }

    #[test]
    fn rc_fix_with_solve_duals_does_not_factorize() {
        // The point of the change is the factorization it removes; without a probe
        // for it the reuse could silently fall through to the legacy branch on every
        // node and read exactly like a working optimization (CLAUDE.md §6).
        //
        // The discriminator is a deliberately SINGULAR basis: `basic_vars` is every
        // column set to the same index, so `factorize_sparse` cannot succeed. Only
        // the legacy branch touches `basic_vars` (the reuse branch reads `dual` and
        // `col_status` alone), so "still returns a fixing" is proof that no
        // factorization was attempted. This is checked on the return value rather
        // than a `profile` counter on purpose: `ENABLED` and the counter arrays are
        // process-global and `solve_milp` calls `init_from_env()` on entry, so any
        // driver test on a sibling thread disarms a counter-based probe mid-flight
        // and it reads 0 -- the exact §6 failure the counters were added to catch.
        let (sp, m, ns, c, b, l, u) = rc_fix_fixture();
        let n = l.len();
        let opts = SimplexOptions::default();
        let sol = crate::lp::simplex::solve_lp_cols(sp.clone(), m, n, &c, &l, &u, &b, &opts);
        assert_eq!(sol.status, LpStatus::Optimal);
        assert_eq!(
            sol.dual.len(),
            m,
            "Optimal must export row duals (#1066 rests on it)"
        );
        let is_int = vec![true, true, true, false, false];

        let mut singular = sol.basis.clone();
        for bv in singular.basic_vars.iter_mut() {
            *bv = 0;
        }
        // Sweep the same incumbent ladder as the sibling test: with the basis
        // sabotaged, the legacy path can never return a fixing, while the reuse path
        // must still return the ones the intact basis produced -- at least one of
        // them, or the probe would pass vacuously on a ladder where nothing fixes.
        let mut reuse_fixed = 0;
        let mut refac_attempts = 0;
        for k in 0..12 {
            let incumbent = sol.obj + 0.25 * k as f64;
            assert!(
                reduced_cost_fix(
                    &sp,
                    m,
                    &c,
                    &singular,
                    &[],
                    sol.obj,
                    incumbent,
                    &l,
                    &u,
                    ns,
                    &is_int,
                    opts.tol,
                )
                .is_none(),
                "k={k}: a singular basis must defeat the refactor path -- otherwise \
                 this test cannot tell the two paths apart"
            );
            refac_attempts += 1;
            if reduced_cost_fix(
                &sp, m, &c, &singular, &sol.dual, sol.obj, incumbent, &l, &u, ns, &is_int, opts.tol,
            )
            .is_some()
            {
                reuse_fixed += 1;
            }
        }
        assert_eq!(
            refac_attempts, 12,
            "probe must have exercised every incumbent"
        );
        assert!(
            reuse_fixed >= 1,
            "with the solve's own duals in hand, reduced-cost fixing must produce a \
             fixing without ever factorizing the basis (0/12 did)"
        );
    }

    // ---- #1060: the no-incumbent continuous-repair dive schedule ----

    #[test]
    fn dive_stride_zero_is_the_legacy_root_only_dive() {
        // The shipped default. Every batch must be ineligible, which is what makes
        // an unset `DISCOPT_MILP_DIVE_STRIDE` bit-identical to the driver before
        // the schedule existed -- the claim the golden/determinism panels below
        // silently rest on.
        let mut checks = 0;
        for b in 0..64 {
            assert!(
                !dive_batch_eligible(0, b, false, 0),
                "batch {b} eligible at stride 0"
            );
            checks += 1;
        }
        assert_eq!(DIVE_STRIDE_DEFAULT, 0);
        assert_eq!(checks, 64);
    }

    #[test]
    fn dive_schedule_stops_the_moment_an_incumbent_exists() {
        // The whole justification for diving off-root is that there is nothing to
        // prune against. With an incumbent in hand the ordinary search is the
        // better use of the node budget, so the schedule must switch itself off.
        assert!(dive_batch_eligible(8, 0, false, 0));
        assert!(!dive_batch_eligible(8, 0, true, 0));
        assert!(dive_batch_eligible(8, 16, false, 3));
        assert!(!dive_batch_eligible(8, 16, true, 3));
    }

    #[test]
    fn dive_schedule_honors_stride_and_cap() {
        let stride = 8;
        let eligible: Vec<usize> = (0..40)
            .filter(|&b| dive_batch_eligible(stride, b, false, 0))
            .collect();
        assert_eq!(eligible, vec![0, 8, 16, 24, 32]);
        // A model the dive can never repair must not pay for it forever.
        assert!(!dive_batch_eligible(
            stride,
            0,
            false,
            DIVE_NO_INCUMBENT_CAP
        ));
        assert!(!dive_batch_eligible(
            stride,
            800,
            false,
            DIVE_NO_INCUMBENT_CAP + 5
        ));
    }

    #[test]
    fn dive_stride_parse_refuses_garbage_instead_of_defaulting() {
        // An A/B arm whose value silently reads as the default makes the harness
        // measure one arm twice (the DISCOPT_LP_REFAC_INTERVAL precedent).
        assert_eq!(parse_dive_stride("").unwrap(), DIVE_STRIDE_DEFAULT);
        assert_eq!(parse_dive_stride("  ").unwrap(), DIVE_STRIDE_DEFAULT);
        assert_eq!(parse_dive_stride("0").unwrap(), 0);
        assert_eq!(parse_dive_stride("8").unwrap(), 8);
        assert_eq!(parse_dive_stride(" 12 ").unwrap(), 12);
        for bad in ["-1", "eight", "1.5", "8x"] {
            assert!(parse_dive_stride(bad).is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn node_gmi_parse_refuses_garbage() {
        // Graduated default ON: unset/empty reads as on; `0` is the opt-out.
        for off in ["0", "false", "NO"] {
            assert!(!parse_node_gmi(off).unwrap(), "{off:?} must read as off");
        }
        for on in ["", " ", "1", "true", " yes "] {
            assert!(parse_node_gmi(on).unwrap(), "{on:?} must read as on");
        }
        for bad in ["2", "on", "y"] {
            assert!(parse_node_gmi(bad).is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn sb_armed_parse_refuses_garbage() {
        // Graduated default ON: unset/empty reads as on; `0` is the opt-out.
        for off in ["0", "false", "NO"] {
            assert!(!parse_sb_armed(off).unwrap(), "{off:?} must read as off");
        }
        for on in ["", " ", "1", "true", " yes "] {
            assert!(parse_sb_armed(on).unwrap(), "{on:?} must read as on");
        }
        for bad in ["2", "on", "y"] {
            assert!(parse_sb_armed(bad).is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn rand_round_parse_and_locks() {
        // Default ON since the stage 1d-5 graduation: unset/empty arms it.
        for off in ["0", "no", "false"] {
            assert!(!parse_rand_round(off).unwrap());
        }
        assert!(parse_rand_round("").unwrap());
        assert!(parse_rand_round(" 1 ").unwrap());
        assert!(parse_rand_round("on").is_err());
        // Rows over x0, x1 (both integer) with aligned slacks (cols 2, 3, 4):
        //   r0: x0 + x1 + s0 = 4, s0 in [0, inf)   (x0 + x1 <= 4: locks UP only)
        //   r1: x0 - s1 = 1,      s1 in [0, inf)   (x0 >= 1: locks x0 DOWN only)
        //   r2: x1 + s2 = 2,      s2 in [0, 0]     (equality: locks x1 both ways)
        let csc = SparseCols::from_csc(
            vec![0, 2, 4, 5, 6, 7],
            vec![0, 1, 0, 2, 0, 1, 2],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0],
        );
        let base = SubMipBase {
            csc,
            m: 3,
            n: 5,
            c: vec![0.0; 5],
            l: vec![0.0, 0.0, 0.0, 0.0, 0.0],
            u: vec![10.0, 10.0, INF, INF, 0.0],
            b: vec![4.0, 1.0, 2.0],
            is_int_full: vec![true, true, false, false, false],
        };
        let (up, down) = rounding_locks(&base, 2);
        assert_eq!(up, vec![1, 2], "x0 up-locked by r0; x1 by r0 and r2");
        assert_eq!(down, vec![1, 1], "x0 down-locked by r1; x1 by r2");
        // The draw is deterministic and in [0, 1).
        let (mut a, mut b) = (7u64, 7u64);
        for _ in 0..100 {
            let (u, v) = (rr_uniform(&mut a), rr_uniform(&mut b));
            assert_eq!(u, v);
            assert!((0.0..1.0).contains(&u));
        }
    }

    /// The feasibility pump (#2231) returns only verified points: on random small
    /// equality-form MILPs (integer structurals, `<=` rows with a continuous slack), every
    /// point it returns is integral, satisfies every row and bound, is valued as `c x`,
    /// and is no better than the enumerated optimum; and it finds a point on a real share
    /// of the feasible ones (the probe fires). `XSEED` reseeds.
    #[test]
    fn feasibility_pump_returns_verified_points() {
        let mut st: u64 = std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2231);
        let mut int = |lo: i64, hi: i64| lo + (rr_uniform(&mut st) * (hi - lo + 1) as f64) as i64;
        let opts = cover_opts(6);
        let (mut feasible, mut found, mut runs) = (0usize, 0usize, 0usize);
        for _ in 0..400 {
            let ns = int(2, 6) as usize;
            let m = int(1, 4) as usize;
            let n = ns + m;
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
            let mut b = vec![0.0; m];
            for (r, br) in b.iter_mut().enumerate() {
                for col in cols.iter_mut().take(ns) {
                    if int(0, 2) > 0 {
                        let v = int(-3, 5) as f64;
                        if v != 0.0 {
                            col.push((r, v));
                        }
                    }
                }
                cols[ns + r].push((r, 1.0));
                *br = int(2, 12) as f64 + if int(0, 3) == 0 { 0.5 } else { 0.0 };
            }
            let (mut cp, mut ri, mut va) = (vec![0usize], Vec::new(), Vec::new());
            for col in &cols {
                for &(r, v) in col {
                    ri.push(r);
                    va.push(v);
                }
                cp.push(ri.len());
            }
            let csc = SparseCols::from_csc(cp, ri, va);
            let mut c: Vec<f64> = (0..ns).map(|_| -(int(0, 5) as f64)).collect();
            c.extend(std::iter::repeat_n(0.0, m));
            let mut l = vec![0.0; n];
            let mut u: Vec<f64> = (0..ns).map(|_| int(1, 4) as f64).collect();
            u.extend(std::iter::repeat_n(INF, m));
            for j in 0..ns {
                l[j] = 0.0;
            }
            let mut is_int_full = vec![true; ns];
            is_int_full.extend(std::iter::repeat_n(false, m));
            let base = SubMipBase {
                csc,
                m,
                n,
                c: c.clone(),
                l: l.clone(),
                u: u.clone(),
                b: b.clone(),
                is_int_full,
            };
            // Enumerated optimum over the structurals (slack = b - A x >= 0).
            let mut best: Option<f64> = None;
            let mut x = vec![0.0; ns];
            loop {
                let ok = (0..m).all(|r| {
                    let act: f64 = (0..ns)
                        .map(|j| {
                            cols[j]
                                .iter()
                                .filter(|e| e.0 == r)
                                .map(|e| e.1 * x[j])
                                .sum::<f64>()
                        })
                        .sum();
                    act <= b[r] + 1e-9
                });
                if ok {
                    let v: f64 = (0..ns).map(|j| c[j] * x[j]).sum();
                    best = Some(best.map_or(v, |bv: f64| bv.min(v)));
                }
                let mut j = 0;
                while j < ns {
                    x[j] += 1.0;
                    if x[j] <= u[j] {
                        break;
                    }
                    x[j] = 0.0;
                    j += 1;
                }
                if j == ns {
                    break;
                }
            }
            let locks = rounding_locks(&base, ns);
            let is_int = vec![true; ns];
            runs += 1;
            let got = try_feasibility_pump(&base, &locks, 0.0, ns, &is_int, &opts, None, 7);
            if best.is_some() {
                feasible += 1;
            }
            if let Some((px, pv)) = got {
                found += 1;
                let opt = best.expect("pump found a point in an infeasible problem");
                assert!(
                    px.iter().all(|v| (v - v.round()).abs() <= 1e-9),
                    "fractional {px:?}"
                );
                for r in 0..m {
                    let act: f64 = (0..ns)
                        .map(|j| {
                            cols[j]
                                .iter()
                                .filter(|e| e.0 == r)
                                .map(|e| e.1 * px[j])
                                .sum::<f64>()
                        })
                        .sum();
                    assert!(act <= b[r] + 1e-6, "row {r} violated: {act} > {}", b[r]);
                }
                assert!((0..ns).all(|j| px[j] >= -1e-9 && px[j] <= u[j] + 1e-9));
                let v: f64 = (0..ns).map(|j| c[j] * px[j]).sum();
                assert!(
                    (v - pv).abs() <= 1e-6 * (1.0 + v.abs()),
                    "value {pv} vs c x {v}"
                );
                assert!(pv >= opt - 1e-6, "pump point {pv} beats the optimum {opt}");
            }
        }
        eprintln!("feasibility pump: runs {runs} feasible {feasible} found {found}");
        assert!(
            runs == 400 && feasible > 200 && found > feasible / 5,
            "pump fired too little: feasible {feasible} found {found}"
        );
    }

    #[test]
    fn cut_lp_parse_refuses_garbage() {
        // Graduated default ON: unset/empty reads as on; `0` is the opt-out.
        for off in ["0", "false", "NO"] {
            assert!(!parse_cut_lp(off).unwrap(), "{off:?} must read as off");
        }
        for on in ["", " ", "1", "true", " yes "] {
            assert!(parse_cut_lp(on).unwrap(), "{on:?} must read as on");
        }
        for bad in ["2", "on", "y"] {
            assert!(parse_cut_lp(bad).is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn cut_pool_score_matches_highs_definition() {
        // x0 + x1 + x2 >= 2 at x = (0.5, 0.5, 0) over [0,1]^3: viol 1. x2 sits at its
        // lower bound, which minimizes a positive term, so it is active; none is at its
        // activity-maximizing upper bound -> 3 active, norm sqrt(3).
        let cut = GomoryCut {
            coeffs: vec![1.0, 1.0, 1.0],
            rhs: 2.0,
        };
        let (l, u) = (vec![0.0; 3], vec![1.0; 3]);
        let sc = cut_pool_score(&cut, &[0.5, 0.5, 0.0], &l, &u, 1e-9).unwrap();
        assert!((sc - 1.0 / (3.0 * 3f64.sqrt())).abs() < 1e-12, "{sc}");
        // x2 at its upper bound (activity max) is not active: 2 active, norm sqrt(2).
        let cut2 = GomoryCut {
            coeffs: vec![1.0, 1.0, 1.0],
            rhs: 3.0,
        };
        let sc2 = cut_pool_score(&cut2, &[0.5, 0.5, 1.0], &l, &u, 1e-9).unwrap();
        assert!((sc2 - 1.0 / (2.0 * 2f64.sqrt())).abs() < 1e-12, "{sc2}");
        // Satisfied (or violated by at most feastol) -> None.
        assert!(cut_pool_score(&cut, &[1.0, 1.0, 0.0], &l, &u, 1e-9).is_none());
        // A negative coefficient is active unless its column is at the lower bound.
        let neg = GomoryCut {
            coeffs: vec![-1.0, 0.0, 0.0],
            rhs: -0.25,
        };
        assert!(cut_pool_score(&neg, &[0.0, 0.0, 0.0], &l, &u, 1e-9).is_none());
        let sn = cut_pool_score(&neg, &[0.5, 0.0, 0.0], &l, &u, 1e-9).unwrap();
        assert!((sn - 0.25).abs() < 1e-12, "{sn}");
    }

    #[test]
    fn cut_lp_select_applies_threshold_and_parallelism() {
        let pool = vec![
            GomoryCut {
                coeffs: vec![1.0, 0.0, 0.0],
                rhs: 1.0,
            },
            GomoryCut {
                coeffs: vec![2.0, 0.0, 0.0],
                rhs: 1.0,
            }, // parallel to 0
            GomoryCut {
                coeffs: vec![0.0, 1.0, 0.0],
                rhs: 1.0,
            },
            GomoryCut {
                coeffs: vec![0.0, 0.0, 1.0],
                rhs: 1.0,
            },
        ];
        // Scores 1.0, 0.95, 0.92 pass 0.9 * best; 0.1 does not (and 1 of 4 is above
        // len/20 = 0, so the factor is unchanged).
        let (mut best, mut f) = (0.0, CUT_LP_MIN_SCORE_FACTOR0);
        let sel = cut_lp_select(
            vec![(0.95, 1), (1.0, 0), (0.92, 2), (0.1, 3)],
            &pool,
            &[],
            &mut best,
            &mut f,
        );
        assert_eq!(
            sel,
            vec![0, 2],
            "cut 1 is parallel to cut 0; cut 3 is below the threshold"
        );
        assert_eq!(best, 1.0);
        assert_eq!(f, CUT_LP_MIN_SCORE_FACTOR0);
        // All above the threshold: num > len-1, so the factor drops to the last score.
        let (mut best, mut f) = (0.0, CUT_LP_MIN_SCORE_FACTOR0);
        let sel = cut_lp_select(
            vec![(1.0, 0), (0.99, 2), (0.98, 3)],
            &pool,
            &[],
            &mut best,
            &mut f,
        );
        assert_eq!(sel, vec![0, 2, 3]);
        assert!((f - 0.98).abs() < 1e-12, "{f}");
        // A remembered best that nothing reaches: fall back to the top half and lower
        // the factor (HiGHS's `numefficacious <= lowerThreshold` arm).
        let (mut best, mut f) = (10.0, CUT_LP_MIN_SCORE_FACTOR0);
        let sel = cut_lp_select(
            vec![(1.0, 0), (0.5, 2), (0.4, 3), (0.3, 1)],
            &pool,
            &[],
            &mut best,
            &mut f,
        );
        assert_eq!(sel, vec![0, 2]);
        assert!((f - 0.05).abs() < 1e-12, "{f}");
    }

    /// Evaluate every row of a CSC system at `v` minus `b`.
    fn row_residuals(sp: &SparseCols, m: usize, n: usize, b: &[f64], v: &[f64]) -> Vec<f64> {
        let (cp, ri, vals) = sp.raw();
        let mut act = vec![0.0; m];
        for j in 0..n {
            for idx in cp[j]..cp[j + 1] {
                act[ri[idx]] += vals[idx] * v[j];
            }
        }
        act.iter().zip(b).map(|(a, bb)| a - bb).collect()
    }

    /// highs-parity D3 (`DISCOPT_MILP_TOL_ROBUST`): a Farkas ray that proves a box
    /// empty only by less than the rows' tolerance is refused; one with a real margin
    /// is accepted. Row `x0 + x1 = b`, `x` in [0, 0.5]^2: empty for `b > 1`.
    #[test]
    fn robust_farkas_refuses_a_ray_inside_the_tolerance() {
        let sp = SparseCols::from_dense(&[1.0, 1.0], 1, 2);
        let (l, u) = (vec![0.0, 0.0], vec![0.5, 0.5]);
        let y = [1.0];
        let eps = [1e-6];
        let mut checked = 0;
        for (b, exact_empty, robust_empty) in [(1.0 + 3e-7, true, false), (1.1, true, true)] {
            assert_eq!(
                farkas_safe_bound_csc(&y, &sp, &[b], &l, &u, 1, 2),
                exact_empty,
                "b={b}"
            );
            assert_eq!(
                farkas_robust_csc(&y, &sp, &[b], &eps, &l, &u, 1, 2),
                robust_empty,
                "b={b}"
            );
            checked += 1;
        }
        assert_eq!(checked, 2);
        assert!(parse_tol_robust("1").unwrap() && parse_tol_robust("").unwrap());
        assert!(!parse_tol_robust("0").unwrap());
        assert!(parse_tol_robust("maybe").is_err());
        // #2225: the sided box's switch, same table.
        assert!(parse_tol_robust_sided("1").unwrap() && parse_tol_robust_sided("").unwrap());
        assert!(!parse_tol_robust_sided("0").unwrap() && !parse_tol_robust_sided("no").unwrap());
        assert!(parse_tol_robust_sided("sided").is_err());
    }

    #[test]
    fn deleting_cut_rows_keeps_every_row_equivalent() {
        // Working LP over 2 structurals and one model row (col 2 its slack), then four
        // folded cut rows `a_r·x - s_r = rhs_r` (slack cols 3..6) where later cuts use
        // earlier cut slacks: the case the first deletion dropped silently (it removed
        // a slack column that a kept cut row still used; p0548 certified 9154 > 8691).
        let c1 = GomoryCut {
            coeffs: vec![1.0, 2.0, 0.0],
            rhs: 1.0,
        };
        let c2 = GomoryCut {
            coeffs: vec![0.5, 0.0, 0.0, 3.0],
            rhs: 2.0,
        };
        let c3 = GomoryCut {
            coeffs: vec![0.0, 1.0, 0.0, -1.0, 2.0],
            rhs: -1.0,
        };
        let c4 = GomoryCut {
            coeffs: vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.5],
            rhs: 0.0,
        };
        let base = SparseCols::from_csc(vec![0, 1, 2, 3], vec![0, 0, 0], vec![1.0, 1.0, -1.0]);
        let mut b = vec![0.0];
        let (mut c, mut l, mut u) = (vec![0.0; 3], vec![0.0; 3], vec![10.0; 3]);
        let mut is_int = vec![false; 3];
        let cuts = [c1.clone(), c2.clone(), c3.clone(), c4.clone()];
        // One fold per cut, as in the driver: each cut only uses columns that exist
        // when it is appended.
        let (mut sp, mut m, mut n) = (base.clone(), 1, 3);
        for k in &cuts {
            let (nsp, nm, nn) = augment_csc_with_cuts(
                &sp,
                &mut b,
                &mut c,
                &mut l,
                &mut u,
                &mut is_int,
                m,
                n,
                std::slice::from_ref(k),
            );
            (sp, m, n) = (nsp, nm, nn);
        }
        assert_eq!((m, n), (5, 7));
        let row = |i: usize, k: &GomoryCut| CutLpRow {
            row: 1 + i,
            col: 3 + i,
            age: 99,
            cut: k.clone(),
            relaxed: false,
        };
        // Delete cut rows 1 and 2 (slacks 3, 4); keep 3 and 4, both of which use them.
        let mut gone = vec![row(1, &c2), row(0, &c1)];
        let mut kept = vec![row(2, &c3), row(3, &c4)];
        let d = delete_cut_rows(&sp, m, n, &b, &mut gone, &mut kept);
        assert_eq!(d.col_map, vec![0, 1, 2, usize::MAX, usize::MAX, 3, 4]);
        assert_eq!(
            (kept[0].row, kept[0].col, kept[1].row, kept[1].col),
            (1, 3, 2, 4)
        );
        // A pool cut using every cut slack, rewritten the same way.
        let mut pc = GomoryCut {
            coeffs: vec![1.0, -1.0, 0.0, 2.0, -0.5, 1.5, -2.0],
            rhs: 0.25,
        };
        let orig = pc.clone();
        let subs: Vec<(usize, &GomoryCut)> = d.subs.iter().map(|(c, k)| (*c, k)).collect();
        substitute_deleted_slacks(&mut pc, &subs, &d.col_map);
        let mut checked = 0;
        for &(x0, x1) in &[(0.0, 0.0), (1.5, -2.0), (7.0, 3.0), (-0.3, 0.9)] {
            // Slacks from the ORIGINAL rows, in order (each cut uses earlier slacks).
            let mut v = vec![x0, x1, 0.0];
            v[2] = x0 + x1; // model row x0 + x1 - s = 0
            for k in &cuts {
                let a: f64 = k.coeffs.iter().zip(&v).map(|(a, x)| a * x).sum();
                v.push(a - k.rhs);
            }
            assert!(row_residuals(&sp, m, n, &b, &v)
                .iter()
                .all(|r| r.abs() < 1e-12));
            // The same point, projected: every row of the new LP must hold.
            let w: Vec<f64> = (0..n)
                .filter(|&j| d.col_map[j] != usize::MAX)
                .map(|j| v[j])
                .collect();
            let res = row_residuals(&d.csc, m - 2, n - 2, &d.b, &w);
            assert!(res.iter().all(|r| r.abs() < 1e-12), "{res:?}");
            let old: f64 = orig.coeffs.iter().zip(&v).map(|(a, x)| a * x).sum::<f64>() - orig.rhs;
            let new: f64 = pc.coeffs.iter().zip(&w).map(|(a, x)| a * x).sum::<f64>() - pc.rhs;
            assert!((old - new).abs() < 1e-12, "{old} vs {new}");
            for g in &gone {
                // A returned cut equals its own (deleted) slack over the new columns.
                let val: f64 =
                    g.cut.coeffs.iter().zip(&w).map(|(a, x)| a * x).sum::<f64>() - g.cut.rhs;
                let s_old = v[g.col]; // `gone` keeps its old indices
                assert!((val - s_old).abs() < 1e-12, "{val} vs {s_old}");
            }
            checked += 1;
        }
        assert_eq!(checked, 4);
        // Bases: the deleted slacks basic -> remapped; one nonbasic -> refused; a basis
        // shorter than the matrix (slacks implicitly basic) -> kept.
        let cm = &d.col_map;
        let basis = Basis {
            basic_vars: vec![0, 3, 4, 5, 6],
            col_status: vec![BASIC, AT_LOWER, AT_LOWER, BASIC, BASIC, BASIC, BASIC],
        };
        let r = remap_basis_after_delete(&basis, cm).unwrap();
        assert_eq!(r.basic_vars, vec![0, 3, 4]);
        assert_eq!(r.col_status, vec![BASIC, AT_LOWER, AT_LOWER, BASIC, BASIC]);
        let bad = Basis {
            basic_vars: vec![0, 1, 4, 5, 6],
            col_status: vec![BASIC, BASIC, AT_LOWER, AT_LOWER, BASIC, BASIC, BASIC],
        };
        assert!(remap_basis_after_delete(&bad, cm).is_none());
        let short = Basis {
            basic_vars: vec![0],
            col_status: vec![BASIC, AT_LOWER, AT_LOWER],
        };
        assert_eq!(
            remap_basis_after_delete(&short, cm)
                .unwrap()
                .col_status
                .len(),
            3
        );
    }

    #[test]
    fn improve_dive_parse_and_schedule() {
        // Unset is off (the driver stays byte-identical); garbage is refused.
        assert_eq!(parse_improve_dive("").unwrap(), 0);
        assert_eq!(parse_improve_dive(" 4 ").unwrap(), 4);
        for bad in ["-1", "on", "1.5"] {
            assert!(parse_improve_dive(bad).is_err(), "{bad:?} must be refused");
        }
        // Off at stride 0, and never without an incumbent (that regime belongs to
        // DISCOPT_MILP_DIVE_STRIDE); with one, every `stride`-th batch.
        assert!((0..64).all(|b| !improve_dive_batch_eligible(0, b, true, 0, 100)));
        assert!((0..64).all(|b| !improve_dive_batch_eligible(4, b, false, 0, 100)));
        let on: Vec<usize> = (0..12)
            .filter(|&b| improve_dive_batch_eligible(4, b, true, 0, 100))
            .collect();
        assert_eq!(on, vec![0, 4, 8]);
        // The effort budget: dives may spend at most IMPROVE_DIVE_EFFORT of the
        // tree's pivots.
        assert!(improve_dive_batch_eligible(1, 3, true, 10, 100));
        assert!(!improve_dive_batch_eligible(1, 3, true, 11, 100));
    }

    fn opts(ns: usize, int_cols: Vec<usize>) -> MilpOptions {
        MilpOptions {
            n_struct: ns,
            integer_cols: int_cols,
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_work: None,
            max_nodes: 100_000,
            max_open_nodes: None,
            time_limit_s: None,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            rel_gap_max_abs: false,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            sym_dynamic: None,
            sym_orbital: None,
            sym_orbitopal: None,
            extend_no_incumbent_s: None,
            gap_tol: 1e-9,
            abs_gap_tol: None,
            root_cuts: 16,
            cut_rounds: 3,
            gmi_cuts: true,
            cmir_cuts: false,
            cut_select: true,
            node_cuts: true,
            max_pool_cuts: 500,
            heuristics: true,
            presolve: true,
            strong_branch: true,
            node_propagation: true,
            reduced_cost_fixing: true,
            sb_max_cands: 8,
            sb_node_budget: 1024,
            initial_incumbent: None,
            node_hook_rounds: 0,
            node_hook_cut_cap: 0,
            root_cut_time_s: None,
            root_cut_noinc_time_s: None,
            relaxable_rows: None,
            batched_search: false,
            root_cut_prune: true,
            simplex: SimplexOptions::default(),
        }
    }

    /// #2235: `MilpOptions::batched_search` keeps a solve the HiGHS-design search would
    /// take on the batched search (none of the route's searches run), and it certifies
    /// the same optimum. Without the option the same problems take the route, which
    /// proves the population exercises it.
    #[test]
    fn batched_search_option_keeps_the_batched_search() {
        let mut seed = 2235u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut route_runs, mut compared) = (0usize, 0usize);
        for _ in 0..40 {
            let ns = rnd(8, 14) as usize;
            let m = rnd(4, 8) as usize;
            let c: Vec<f64> = (0..ns).map(|_| -(rnd(1, 9) as f64) - 0.5).collect();
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            let mut b = Vec::new();
            for i in 0..m {
                for col in cols.iter_mut() {
                    let v = rnd(0, 7);
                    if v != 0 {
                        col.push((i, v as f64));
                    }
                }
                b.push(rnd(10, 30) as f64 + 0.5);
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), vec![0.0; ns], vec![4.0; ns]);
            for i in 0..m {
                cols.push(vec![(i, 1.0)]);
                cf.push(0.0);
                lf.push(0.0);
                uf.push(INF);
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let csc = SparseCols::from_csc(cp, rix, rvx);
            let solve = |batched: bool| {
                let mut o = opts(ns, (0..ns).collect());
                o.batched_search = batched;
                FORCE_HIGHS_MIP_SEARCH.with(|f| f.set(Some(true)));
                let runs0 = super::highs_env::RUNS.with(|r| r.get());
                let r = solve_milp_node_search(
                    csc.clone(),
                    m,
                    n,
                    &cf,
                    &lf,
                    &uf,
                    &b,
                    0.0,
                    &o,
                    None,
                    None,
                    None,
                );
                let runs = super::highs_env::RUNS.with(|r| r.get()) - runs0;
                FORCE_HIGHS_MIP_SEARCH.with(|f| f.set(None));
                (r, runs)
            };
            let (h, h_runs) = solve(false);
            let (bt, bt_runs) = solve(true);
            assert_eq!(bt_runs, 0, "batched_search ran the HiGHS-design search");
            route_runs += h_runs;
            assert_eq!(h.status, MilpStatus::Optimal);
            assert_eq!(bt.status, MilpStatus::Optimal);
            let tol = 1e-6 * (1.0 + h.obj.abs());
            assert!(
                (h.obj - bt.obj).abs() <= tol,
                "optima differ: route {} batched {}",
                h.obj,
                bt.obj
            );
            compared += 1;
        }
        assert_eq!(compared, 40);
        assert!(
            route_runs > 0,
            "no problem took the HiGHS-design route: the check above is vacuous"
        );
    }

    /// Stage 1d-5 gate: through the driver's entry point with `DISCOPT_HIGHS_MIP_SEARCH`
    /// on, the HiGHS-design search returns the batched search's status and optimum
    /// with a closed, valid gap; proves infeasible problems infeasible; and under a
    /// node limit returns a bound no higher than the optimum.
    #[test]
    fn highs_mip_search_route_matches_the_batched_search() {
        let mut seed = 77u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut optimal, mut infeasible, mut limited) = (0usize, 0usize, 0usize);
        let runs0 = super::highs_env::RUNS.with(|r| r.get());
        for it in 0..150 {
            let mixed = it % 2 == 1;
            let ns = rnd(8, 18) as usize;
            let m = rnd(5, 11) as usize;
            let contradict = it % 7 == 3;
            let is_int: Vec<bool> = (0..ns)
                .map(|j| (contradict && j < 4) || !mixed || rnd(0, 2) != 0)
                .collect();
            let mut l: Vec<f64> = (0..ns).map(|_| rnd(-3, 0) as f64).collect();
            let mut u: Vec<f64> = l.iter().map(|&v| v + rnd(1, 10) as f64).collect();
            if contradict {
                for j in 0..4 {
                    l[j] = 0.0;
                    u[j] = 1.0;
                }
            }
            let c: Vec<f64> = (0..ns)
                .map(|_| rnd(-9, 9) as f64 + 0.5 * rnd(0, 1) as f64)
                .collect();
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            let mut b = Vec::new();
            // Every 7th problem gets `3 x0 + 5 x1 + 7 x2 + 11 x3 = 13` over binaries:
            // no subset sums to 13, nothing propagates, the LP is feasible -- only the
            // search proves it infeasible.
            for i in 0..m {
                for col in cols.iter_mut() {
                    if rnd(0, 2) != 0 {
                        let v = rnd(-5, 7);
                        if v != 0 {
                            col.push((i, v as f64));
                        }
                    }
                }
                b.push(rnd(5, 30) as f64);
            }
            let mut m = m;
            if contradict {
                for (j, a) in [3.0, 5.0, 7.0, 11.0].into_iter().enumerate() {
                    cols[j].push((m, a));
                }
                b.push(13.0);
                m += 1;
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), l.clone(), u.clone());
            for i in 0..m {
                cols.push(vec![(i, 1.0)]);
                cf.push(0.0);
                lf.push(0.0);
                // The knapsack row is an equality (its slack fixed at 0).
                uf.push(if contradict && i == m - 1 { 0.0 } else { INF });
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let csc = SparseCols::from_csc(cp, rix, rvx);
            let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
            let o = opts(ns, ints);
            let solve = |o: &MilpOptions, on: bool| {
                FORCE_HIGHS_MIP_SEARCH.with(|f| f.set(Some(on)));
                let r = solve_milp_node_search(
                    csc.clone(),
                    m,
                    n,
                    &cf,
                    &lf,
                    &uf,
                    &b,
                    0.0,
                    o,
                    None,
                    None,
                    None,
                );
                FORCE_HIGHS_MIP_SEARCH.with(|f| f.set(None));
                r
            };
            let base = solve(&o, false);
            let h = solve(&o, true);
            let tol = 1e-6 * (1.0 + base.obj.abs());
            match base.status {
                MilpStatus::Optimal => {
                    optimal += 1;
                    assert_eq!(h.status, MilpStatus::Optimal, "route lost the certificate");
                    assert!(
                        (h.obj - base.obj).abs() <= tol,
                        "optimum {} vs {}",
                        h.obj,
                        base.obj
                    );
                    assert!(
                        h.bound <= base.obj + tol,
                        "bound {} above the optimum {}",
                        h.bound,
                        base.obj
                    );
                    // A node limit: still a valid bound, never a false certificate.
                    let mut ol = o.clone();
                    ol.max_nodes = 3;
                    let hl = solve(&ol, true);
                    assert!(
                        hl.bound <= base.obj + tol,
                        "limited bound {} above {}",
                        hl.bound,
                        base.obj
                    );
                    if hl.status != MilpStatus::Optimal {
                        limited += 1;
                    } else {
                        assert!((hl.obj - base.obj).abs() <= tol);
                    }
                }
                MilpStatus::Infeasible => {
                    infeasible += 1;
                    assert_eq!(
                        h.status,
                        MilpStatus::Infeasible,
                        "route on an infeasible problem: {:?}",
                        h.status
                    );
                }
                other => panic!("batched search ended {other:?}"),
            }
        }
        let runs = super::highs_env::RUNS.with(|r| r.get()) - runs0;
        eprintln!("optimal {optimal} infeasible {infeasible} limited {limited} runs {runs}");
        assert!(
            // Measured: 128 optimal, 22 infeasible (21 reaching the search; one is
            // proved before it), 46 node-limited, 277 searches. Runs beyond the two per
            // optimal problem are infeasible problems the search itself refuted.
            optimal > 100 && infeasible > 10 && limited > 20 && runs >= 2 * optimal + 10,
            "probe fired too little: optimal {optimal} infeasible {infeasible} limited {limited} runs {runs}"
        );
    }

    /// #2224 (`DISCOPT_MILP_PREINC_SCORE`): on random pure-integer and mixed MILPs with
    /// equality rows, the raised pre-incumbent score weight reaches the same status and
    /// certified optimum as HiGHS's weights, and a solve in which no branching was taken
    /// without an incumbent (the gate never opened) is bit-identical to the flag-off solve
    /// -- node count, objective and bound -- so the gate does not leak past the first
    /// incumbent.
    #[test]
    fn preinc_score_keeps_the_optimum_and_does_not_leak() {
        use super::highs_env::{FORCE_PREINC_SCORE, PREINC_BRANCHINGS};
        let mut seed = 2224u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut optimal, mut infeasible, mut fired, mut gated_identical) = (0, 0, 0, 0);
        for it in 0..120 {
            // Even problems: parity rows `sum_{j in S_i} x_j - 2 y_i = b_i` over binary
            // `x` and integer `y` (the Lights-Out structure of `enlight*`), equalities, so
            // rounding rarely finds a point and the search branches before its first
            // incumbent. Odd problems: general integer rows `a x + s = b`, every other one
            // an equality, one in three mixed-integer. `b` comes from an integer point
            // `x0` of the box, so every problem is feasible.
            let parity = it % 2 == 0;
            let mixed = !parity && it % 3 == 2;
            let (ns, m) = if parity {
                let nx = rnd(14, 20) as usize;
                let m = rnd(nx as i64 / 2, nx as i64 - 2) as usize;
                (nx + m, m)
            } else {
                (rnd(10, 20) as usize, rnd(4, 9) as usize)
            };
            let nx = if parity { ns - m } else { ns };
            let is_int: Vec<bool> = (0..ns).map(|_| !mixed || rnd(0, 2) != 0).collect();
            let l = vec![0.0; ns];
            let u: Vec<f64> = (0..ns)
                .map(|j| match (parity, j < nx) {
                    (true, true) => 1.0,
                    (true, false) => nx as f64,
                    _ => rnd(1, 4) as f64,
                })
                .collect();
            let c: Vec<f64> = (0..ns)
                .map(|j| match (parity, j < nx) {
                    (true, true) => rnd(1, 5) as f64,
                    (true, false) => 0.0,
                    _ => rnd(-3, 9) as f64,
                })
                .collect();
            let x0: Vec<f64> = (0..nx).map(|j| rnd(0, u[j] as i64) as f64).collect();
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            let mut b = Vec::new();
            let mut eq = Vec::new();
            for i in 0..m {
                let mut ax0 = 0.0;
                for (j, col) in cols.iter_mut().enumerate().take(nx) {
                    let v = if parity {
                        i64::from(rnd(0, 2) == 0)
                    } else if rnd(0, 2) == 0 {
                        rnd(-3, 5)
                    } else {
                        0
                    };
                    if v != 0 {
                        col.push((i, v as f64));
                        ax0 += v as f64 * x0[j];
                    }
                }
                if parity {
                    cols[nx + i].push((i, -2.0));
                    b.push(ax0 % 2.0);
                    eq.push(true);
                } else {
                    b.push(ax0 + if i % 2 == 0 { 0.0 } else { rnd(0, 3) as f64 });
                    eq.push(i % 2 == 0);
                }
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), l.clone(), u.clone());
            for (i, &is_eq) in eq.iter().enumerate() {
                cols.push(vec![(i, 1.0)]);
                cf.push(0.0);
                lf.push(0.0);
                uf.push(if is_eq { 0.0 } else { INF });
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let csc = SparseCols::from_csc(cp, rix, rvx);
            let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
            let o = opts(ns, ints);
            let solve = |on: bool| {
                FORCE_HIGHS_MIP_SEARCH.with(|f| f.set(Some(true)));
                FORCE_PREINC_SCORE.with(|f| f.set(Some(on)));
                PREINC_BRANCHINGS.with(|c| c.set(0));
                let r = solve_milp_node_search(
                    csc.clone(),
                    m,
                    n,
                    &cf,
                    &lf,
                    &uf,
                    &b,
                    0.0,
                    &o,
                    None,
                    None,
                    None,
                );
                FORCE_HIGHS_MIP_SEARCH.with(|f| f.set(None));
                FORCE_PREINC_SCORE.with(|f| f.set(None));
                (r, PREINC_BRANCHINGS.with(|c| c.get()))
            };
            let (off, off_pre) = solve(false);
            let (on, on_pre) = solve(true);
            assert_eq!(off_pre, 0, "flag off took a raised-weight branching");
            assert_eq!(on.status, off.status, "status differs (problem {it})");
            match off.status {
                MilpStatus::Optimal => {
                    optimal += 1;
                    let tol = 1e-6 * (1.0 + off.obj.abs());
                    assert!(
                        (on.obj - off.obj).abs() <= tol,
                        "problem {it}: optimum {} vs {}",
                        on.obj,
                        off.obj
                    );
                    assert!(
                        on.bound <= off.obj + tol,
                        "problem {it}: bound past optimum"
                    );
                }
                MilpStatus::Infeasible => infeasible += 1,
                other => panic!("problem {it}: ended {other:?}"),
            }
            if on_pre > 0 {
                fired += 1;
            } else {
                gated_identical += 1;
                assert_eq!(on.nodes, off.nodes, "problem {it}: gate leaked (nodes)");
                assert_eq!(on.obj.to_bits(), off.obj.to_bits(), "problem {it}: obj");
                assert_eq!(
                    on.bound.to_bits(),
                    off.bound.to_bits(),
                    "problem {it}: bound"
                );
            }
        }
        eprintln!(
            "optimal {optimal} infeasible {infeasible} fired {fired} gated-identical \
             {gated_identical}"
        );
        // Measured: 120 optimal, 21 fired (a branching without an incumbent), 99
        // gated-identical.
        assert!(
            optimal > 100 && fired > 10 && gated_identical > 10,
            "probe fired too little: optimal {optimal} infeasible {infeasible} fired {fired} \
             gated-identical {gated_identical}"
        );
    }

    /// Stage 1d-3 gate: the HiGHS-design search (translated control, node queue, local
    /// domain, `highs_eval` evaluation, `highs_branch` reliability strong branching) run
    /// on the working LP the batched search has at its root reaches the batched
    /// search's certified optimum on random pure-integer and mixed MILPs, closes its own
    /// gap, and returns a point feasible on the original rows, bounds and integrality.
    #[test]
    fn highs_search_reaches_the_certified_optimum() {
        // Pinned to the pre-graduation defaults (batched search, no HiGHS root): this
        // test's subject and measured counts belong to that configuration.
        crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(true));

        use super::highs_branch::e2e::{E2eResult, E2E};
        let mut seed = 31u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut problems, mut optimal, mut infeasible) = (0usize, 0usize, 0usize);
        let mut tot = E2eResult::default();
        for it in 0..120 {
            let mixed = it % 2 == 1;
            let ns = rnd(10, 20) as usize;
            let m = rnd(6, 12) as usize;
            let is_int: Vec<bool> = (0..ns).map(|_| !mixed || rnd(0, 2) != 0).collect();
            let l: Vec<f64> = (0..ns).map(|_| rnd(-3, 0) as f64).collect();
            let u: Vec<f64> = l.iter().map(|&v| v + rnd(1, 10) as f64).collect();
            let c: Vec<f64> = (0..ns)
                .map(|_| rnd(-9, 9) as f64 + 0.5 * rnd(0, 1) as f64)
                .collect();
            let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
            let mut b = Vec::new();
            for row in rows.iter_mut() {
                for j in 0..ns {
                    if rnd(0, 2) != 0 {
                        let v = rnd(-5, 7);
                        if v != 0 {
                            row.push((j, v as f64));
                        }
                    }
                }
                b.push(rnd(5, 30) as f64);
            }
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            for (i, row) in rows.iter().enumerate() {
                for &(j, v) in row {
                    cols[j].push((i, v));
                }
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), l.clone(), u.clone());
            for i in 0..m {
                cols.push(vec![(i, 1.0)]);
                cf.push(0.0);
                lf.push(0.0);
                uf.push(INF);
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let csc = SparseCols::from_csc(cp, rix, rvx);
            let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
            let o = opts(ns, ints);
            E2E.with(|e| *e.borrow_mut() = Some(E2eResult::default()));
            let r = solve_milp_node_search(csc, m, n, &cf, &lf, &uf, &b, 0.0, &o, None, None, None);
            let h = E2E.with(|e| e.borrow_mut().take().unwrap());
            if !h.ran {
                continue;
            }
            problems += 1;
            assert!(
                !h.stopped_by_limit,
                "the HiGHS-design search hit its node limit"
            );
            match r.status {
                MilpStatus::Optimal => {
                    optimal += 1;
                    let tol = 1e-6 * (1.0 + r.obj.abs());
                    let (x, v) = h.best.clone().expect("HiGHS-design search found no point");
                    assert!((v - r.obj).abs() <= tol, "optimum {v} vs batched {}", r.obj);
                    assert!(
                        h.bound >= r.obj - tol && h.bound <= v + tol,
                        "gap not closed: bound {} obj {v}",
                        h.bound
                    );
                    for (i, row) in rows.iter().enumerate() {
                        let a: f64 = row.iter().map(|&(j, w)| w * x[j]).sum();
                        assert!(a <= b[i] + 1e-6 * (1.0 + b[i].abs()), "row {i} violated");
                    }
                    for j in 0..ns {
                        assert!(x[j] >= l[j] - 1e-6 && x[j] <= u[j] + 1e-6, "bound violated");
                        if is_int[j] {
                            assert!((x[j] - x[j].round()).abs() <= 1e-6, "integrality violated");
                        }
                    }
                }
                MilpStatus::Infeasible => {
                    infeasible += 1;
                    assert!(h.best.is_none(), "point found in an infeasible problem");
                }
                other => panic!("batched search ended {other:?}"),
            }
            tot.nodes += h.nodes;
            tot.commits += h.commits;
            tot.branched += h.branched;
            tot.sb_iters += h.sb_iters;
        }
        eprintln!("problems {problems} optimal {optimal} infeasible {infeasible} {tot:?}");
        assert!(
            // Measured (with the `HighsPseudocost` translation): 120 problems, all
            // optimal; 3875 nodes, 2039 branchings, 89 strong-branching commitments,
            // 1888 strong-branching LP iterations, 1600 re-evaluations.
            problems > 100
                && optimal > 100
                && tot.branched > 1000
                && tot.commits > 40
                && tot.sb_iters > 900,
            "probe fired too little: problems {problems} optimal {optimal} {tot:?}"
        );
    }

    /// `DISCOPT_HIGHS_NODE_ITER_LIMIT`: every node evaluation of the search solves
    /// under HiGHS's node iteration limit (`processNodes`' `setIterationLimit`, HiGHS
    /// 1.16), and without the flag under the driver's own `max_iter`. Before the fix
    /// the search had no node limit: on neos17 (2,000 nodes, with
    /// `DISCOPT_HIGHS_SEARCH_SEPA`) warm primal solves ran up to the 100,000-pivot
    /// default, 1,244,493 phase-1 pivots in all against 35,192 without separation.
    #[test]
    fn highs_search_node_lps_run_under_the_node_iteration_limit() {
        use super::highs_branch::e2e::{E2eResult, E2E};
        let mut seed = 17u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut checked_on, mut checked_off) = (0usize, 0usize);
        for _ in 0..20 {
            let ns = rnd(10, 16) as usize;
            let m = rnd(6, 10) as usize;
            let l = vec![0.0; ns];
            let u: Vec<f64> = (0..ns).map(|_| rnd(1, 8) as f64).collect();
            let c: Vec<f64> = (0..ns).map(|_| -(rnd(1, 9) as f64) - 0.5).collect();
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            let mut b = Vec::new();
            for i in 0..m {
                for col in cols.iter_mut() {
                    if rnd(0, 2) != 0 {
                        col.push((i, rnd(1, 7) as f64));
                    }
                }
                b.push(rnd(5, 30) as f64 + 0.5);
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), l.clone(), u.clone());
            for i in 0..m {
                cols.push(vec![(i, 1.0)]);
                cf.push(0.0);
                lf.push(0.0);
                uf.push(INF);
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let o = opts(ns, (0..ns).collect());
            let base = o.simplex.max_iter;
            assert!(
                base > 10_000,
                "the driver's max_iter {base} must exceed the floor"
            );
            for on in [false, true] {
                let csc = SparseCols::from_csc(cp.clone(), rix.clone(), rvx.clone());
                E2E.with(|e| {
                    *e.borrow_mut() = Some(E2eResult {
                        cfg_iter_limit: on,
                        ..Default::default()
                    })
                });
                let _ =
                    solve_milp_node_search(csc, m, n, &cf, &lf, &uf, &b, 0.0, &o, None, None, None);
                let h = E2E.with(|e| e.borrow_mut().take().unwrap());
                let seen = h.node_max_iter.clone();
                if !h.ran {
                    continue;
                }
                // Tiny LPs: every term of the limit is below its 10,000 floor.
                let want = if on { 10_000 } else { base };
                for &mi in &seen {
                    assert_eq!(mi, want, "node LP max_iter with the limit {on}");
                }
                if on {
                    checked_on += seen.len();
                } else {
                    checked_off += seen.len();
                }
            }
        }
        assert!(
            checked_on > 0 && checked_off > 0,
            "no node evaluation checked: on {checked_on}, off {checked_off}"
        );
    }

    #[test]
    fn highs_node_iteration_limit_formula() {
        use highs_env::node_iteration_limit as lim;
        // `max(10000, 10 * max(avgiter, avgrootlpiters), 3 * firstrootlpiters / 2)`.
        assert_eq!(lim(0.0, 0.0, 0), 10_000);
        assert_eq!(lim(2_000.0, 100.0, 0), 20_000);
        assert_eq!(lim(100.0, 2_000.0, 0), 20_000);
        assert_eq!(lim(10.0, 10.0, 20_001), 30_001);
        // `HighsInt iterlimit = 10 * max(...)` truncates.
        assert_eq!(lim(1_234.56, 0.0, 0), 12_345);
    }

    /// The search starts its separators fresh, as HiGHS's does: `HighsMipWorker`
    /// separates the tree's nodes with its own `HighsSeparation`, so tableau
    /// `numCalls`/`numTries` restart at 0 and the path separator's generator at
    /// `random_seed`, while the root's rounds ran on `evaluateRootNode`'s local one.
    /// Before the fix the search (`DISCOPT_HIGHS_SEARCH_SEPA`) kept the root's
    /// counts; on bell5 (presolve off) HiGHS's dump shows the reset at its first
    /// search round (tableau numTries 439 -> 0), and replaying the dump without it
    /// diverged every later path-separator draw.
    #[test]
    fn highs_search_starts_with_fresh_separators() {
        crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(true));
        use super::highs_branch::e2e::{E2eResult, E2E};
        let fresh =
            crate::lp::highs_cutgen::bridge::RootSeparation::new(1, 1, 1, false).separator_state();
        let mut seed = 31u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let mut checked = 0usize;
        for _ in 0..40 {
            let ns = rnd(10, 16) as usize;
            let m = rnd(6, 10) as usize;
            let l = vec![0.0; ns];
            let u: Vec<f64> = (0..ns).map(|_| rnd(1, 8) as f64).collect();
            let c: Vec<f64> = (0..ns).map(|_| -(rnd(1, 9) as f64) - 0.5).collect();
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            let mut b = Vec::new();
            for i in 0..m {
                for col in cols.iter_mut() {
                    if rnd(0, 2) != 0 {
                        col.push((i, rnd(1, 7) as f64));
                    }
                }
                b.push(rnd(5, 30) as f64 + 0.5);
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), l.clone(), u.clone());
            for i in 0..m {
                cols.push(vec![(i, 1.0)]);
                cf.push(0.0);
                lf.push(0.0);
                uf.push(INF);
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let csc = SparseCols::from_csc(cp, rix, rvx);
            let o = opts(ns, (0..ns).collect());
            E2E.with(|e| {
                *e.borrow_mut() = Some(E2eResult {
                    cfg_hsep: true,
                    ..Default::default()
                })
            });
            let _ = solve_milp_node_search(csc, m, n, &cf, &lf, &uf, &b, 0.0, &o, None, None, None);
            let h = E2E.with(|e| e.borrow_mut().take().unwrap());
            if !h.ran {
                continue;
            }
            assert_eq!(
                h.hsep_state,
                Some(fresh),
                "the search kept the root's separator state"
            );
            checked += 1;
        }
        assert!(
            checked >= 5,
            "probe fired too little: {checked} searches checked"
        );
    }

    /// The HiGHS-design search's dual bound counts the queue's suboptimal nodes.
    ///
    /// A node whose bound is above the optimality limit (the incumbent less the gap
    /// allowance) but below the cutoff leaves the active queue for the suboptimal set:
    /// it is not searched, but it still bounds the optimum from below. The search ends
    /// when no active node is left, and its bound was `min(incumbent, best queued
    /// bound)` only while an *active* node remained (`NodeQueue::is_empty` counts
    /// active nodes only), so a search that ended with suboptimal nodes reported the
    /// incumbent itself as the bound: above the optimum whenever the incumbent was not
    /// optimal. Found on neos17 (`DISCOPT_HIGHS_SEARCH_CUT_LP=1
    /// DISCOPT_HIGHS_SEPA_NODE=1`, MIPLIB optimum 0.1500025774): `optimal`,
    /// objective 0.150069, bound 0.150069; reproduced deterministically from a seeded
    /// incumbent at 0.15005, where the node holding the optimum was queued as
    /// suboptimal at bound 0.149966 (optimality limit 0.14995) and the search reported
    /// 0.15005. Here, a 1 % gap on random MILPs: every reported bound must stay at or
    /// below the optimum the exact search certifies on the same problem.
    #[test]
    fn highs_search_bound_counts_suboptimal_nodes() {
        crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(true));

        use super::highs_branch::e2e::{E2eResult, E2E};
        let mut seed = 97u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut checked, mut above) = (0usize, 0usize);
        for it in 0..80 {
            let mixed = it % 2 == 1;
            let ns = rnd(10, 18) as usize;
            let m = rnd(6, 10) as usize;
            let is_int: Vec<bool> = (0..ns).map(|_| !mixed || rnd(0, 2) != 0).collect();
            let l: Vec<f64> = (0..ns).map(|_| rnd(-3, 0) as f64).collect();
            let u: Vec<f64> = l.iter().map(|&v| v + rnd(1, 10) as f64).collect();
            let c: Vec<f64> = (0..ns)
                .map(|_| rnd(-9, 9) as f64 + 0.5 * rnd(0, 1) as f64)
                .collect();
            let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
            let mut b = Vec::new();
            for row in rows.iter_mut() {
                for j in 0..ns {
                    if rnd(0, 2) != 0 {
                        let v = rnd(-5, 7);
                        if v != 0 {
                            row.push((j, v as f64));
                        }
                    }
                }
                b.push(rnd(5, 30) as f64);
            }
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            for (i, row) in rows.iter().enumerate() {
                for &(j, v) in row {
                    cols[j].push((i, v));
                }
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), l.clone(), u.clone());
            for i in 0..m {
                cols.push(vec![(i, 1.0)]);
                cf.push(0.0);
                lf.push(0.0);
                uf.push(INF);
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let csc = SparseCols::from_csc(cp, rix, rvx);
            let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
            // The exact optimum (the batched search, gap 1e-9).
            let exact = solve_milp_node_search(
                csc.clone(),
                m,
                n,
                &cf,
                &lf,
                &uf,
                &b,
                0.0,
                &opts(ns, ints.clone()),
                None,
                None,
                None,
            );
            if exact.status != MilpStatus::Optimal {
                continue;
            }
            // The HiGHS-design search at a loose gap, from no incumbent, so its first
            // incumbents are rarely optimal and nodes within the gap of them become
            // suboptimal.
            let mut o = opts(ns, ints);
            o.heuristics = false;
            E2E.with(|e| {
                *e.borrow_mut() = Some(E2eResult {
                    cfg_gap_tol: Some(0.01),
                    cfg_no_initial: true,
                    ..Default::default()
                })
            });
            let _ = solve_milp_node_search(csc, m, n, &cf, &lf, &uf, &b, 0.0, &o, None, None, None);
            let h = E2E.with(|e| e.borrow_mut().take().unwrap());
            if !h.ran || h.stopped_by_limit || !h.complete {
                continue;
            }
            let Some((_, inc)) = h.best.clone() else {
                continue;
            };
            checked += 1;
            let tol = 1e-6 * (1.0 + exact.obj.abs());
            if inc > exact.obj + tol {
                above += 1;
            }
            assert!(
                h.bound <= exact.obj + tol,
                "problem {it}: the search's bound {} is above the optimum {} (incumbent {inc})",
                h.bound,
                exact.obj
            );
        }
        // The probe must have met searches that ended on a suboptimal incumbent, the
        // only case where the bound and the incumbent differ. Measured (seed 97, gap
        // 0.01): 80 searches checked, 6 ended on a suboptimal incumbent; before the
        // fix problem 15 (optimum -231, incumbent -229) reported -229 as its bound.
        eprintln!("checked {checked} incumbent above the optimum {above}");
        assert!(
            checked >= 60 && above >= 3,
            "probe fired too little: {checked} {above}"
        );
    }

    /// Stage 1d-2 gate (`docs/dev/highs-mip-replacement-plan.md`): the HiGHS-search node
    /// evaluation (`highs_eval`) against `solve_node` on every node of real searches over
    /// random pure-integer and mixed MILPs. Same box: verdicts and bounds agree bit for
    /// bit. Full evaluation (local-domain propagation, LP, reduced-cost fixing against a
    /// cutoff just above the optimum, re-evaluation): never prunes a box holding the
    /// reference optimum, never bounds above it, never removes it from the domain.
    #[test]
    fn highs_eval_agrees_with_solve_node_and_never_cuts_the_optimum() {
        // Pinned to the pre-graduation defaults (batched search, no HiGHS root): this
        // test's subject and measured counts belong to that configuration.
        crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(true));

        use super::highs_eval::diff::{EvalDiff, DIFF};
        let mut seed = 7u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let mut total = super::highs_eval::diff::DiffStats::default();
        let mut problems = 0usize;
        for it in 0..160 {
            let mixed = it % 2 == 1;
            let ns = rnd(10, 20) as usize;
            let m = rnd(6, 12) as usize;
            let is_int: Vec<bool> = (0..ns).map(|_| !mixed || rnd(0, 2) != 0).collect();
            let l: Vec<f64> = (0..ns).map(|_| rnd(-3, 0) as f64).collect();
            let u: Vec<f64> = l.iter().map(|&v| v + rnd(1, 10) as f64).collect();
            let c: Vec<f64> = (0..ns)
                .map(|_| rnd(-9, 9) as f64 + 0.5 * rnd(0, 1) as f64)
                .collect();
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            let mut b = Vec::new();
            for i in 0..m {
                for col in cols.iter_mut().take(ns) {
                    if rnd(0, 2) != 0 {
                        let v = rnd(-5, 7);
                        if v != 0 {
                            col.push((i, v as f64));
                        }
                    }
                }
                b.push(rnd(5, 30) as f64);
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), l.clone(), u.clone());
            for i in 0..m {
                cols.push(vec![(i, 1.0)]);
                cf.push(0.0);
                lf.push(0.0);
                uf.push(INF);
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let csc = SparseCols::from_csc(cp, rix, rvx);
            let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
            let base = opts(ns, ints);
            let r0 = solve_milp_node_search(
                csc.clone(),
                m,
                n,
                &cf,
                &lf,
                &uf,
                &b,
                0.0,
                &base,
                None,
                None,
                None,
            );
            if r0.status != MilpStatus::Optimal {
                continue;
            }
            problems += 1;
            // Same-box arm: no node propagation or fixing in `solve_node`, so its box is
            // the node's; the full arm runs the default search.
            for same in [true, false] {
                let mut o = base.clone();
                if same {
                    o.node_propagation = false;
                    o.reduced_cost_fixing = false;
                }
                DIFF.with(|d| {
                    *d.borrow_mut() = Some(EvalDiff {
                        reference: (!same).then(|| (r0.x.clone(), r0.obj)),
                        stats: Default::default(),
                    })
                });
                let r = solve_milp_node_search(
                    csc.clone(),
                    m,
                    n,
                    &cf,
                    &lf,
                    &uf,
                    &b,
                    0.0,
                    &o,
                    None,
                    None,
                    None,
                );
                assert_eq!(r.status, MilpStatus::Optimal);
                let st = DIFF.with(|d| d.borrow_mut().take().unwrap()).stats;
                assert!(
                    st.same_box_mismatch.is_empty(),
                    "same-box mismatch: {:?}",
                    st.same_box_mismatch
                );
                assert!(st.unsound.is_empty(), "unsound: {:?}", st.unsound);
                total.nodes += st.nodes;
                total.same_box += st.same_box;
                total.full += st.full;
                total.ref_in_box += st.ref_in_box;
                total.stronger_prunes += st.stronger_prunes;
                let (a, e) = (&mut total.eval, &st.eval);
                a.evaluations += e.evaluations;
                a.domain_infeasible += e.domain_infeasible;
                a.lp_infeasible += e.lp_infeasible;
                a.bound_exceeding += e.bound_exceeding;
                a.integral += e.integral;
                a.untrusted += e.untrusted;
                a.open += e.open;
                a.redcost_fixings += e.redcost_fixings;
                a.reevaluations += e.reevaluations;
            }
        }
        eprintln!("problems {problems} {total:?}");
        let e = &total.eval;
        assert!(
            // Measured (top-level solves only; sub-MIP batches excluded): 160 problems,
            // 3108 same-box, 446 with x* in the box, 13 domain- and 113 LP-infeasible,
            // 933 bound-exceeding, 4053 fixings, 982 re-evaluations.
            problems > 100
                && total.same_box > 1500
                && total.ref_in_box > 220
                && e.domain_infeasible > 6
                && e.lp_infeasible > 55
                && e.bound_exceeding > 450
                && e.redcost_fixings > 2000
                && e.reevaluations > 450,
            "probe fired too little: problems {problems} {total:?}"
        );
    }

    /// Gap plan §12.35: the MILP presolve path (`solve_presolved`) must reach the same
    /// certified optimum as the unpresolved search on random mixed-integer problems, with a
    /// postsolved point feasible on the original rows. Covers the continuous columns the
    /// enumeration test in `milp_presolve` cannot (aggregator, doubleton substitutions).
    /// `MilpOptions::max_stall_nodes` (HiGHS `mip_max_stall_nodes`, set for heuristic
    /// sub-MIPs by `DISCOPT_HIGHS_SUBMIP_LIMITS`): a search stopped by the stall rule is
    /// a limit stop, never a certificate -- its bound stays at or below the optimum and
    /// an `Optimal` it reports is the true optimum. Random knapsack-like integer
    /// programs; the rule must actually fire (CLAUDE.md §6).
    #[test]
    fn stall_node_limit_stops_without_a_false_certificate() {
        let _guard = crate::profile::test_guard();
        let mut seed = 0x51a1_u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut compared, mut stopped) = (0usize, 0u64);
        for _ in 0..30 {
            let ns = rnd(10, 16) as usize;
            let m = 3usize;
            let n = ns + m;
            let mut a = vec![0.0; m * n];
            for i in 0..m {
                for j in 0..ns {
                    a[i * n + j] = rnd(1, 9) as f64;
                }
                a[i * n + ns + i] = 1.0;
            }
            let b: Vec<f64> = (0..m).map(|_| rnd(15, 30) as f64).collect();
            let mut c: Vec<f64> = (0..ns).map(|_| -(rnd(3, 11) as f64)).collect();
            c.extend(std::iter::repeat_n(0.0, m));
            let l = vec![0.0; n];
            let mut u = vec![1.0; ns];
            u.extend(std::iter::repeat_n(INF, m));
            let lp = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u,
            };
            let o = opts(ns, (0..ns).collect());
            let plain = solve_milp(&lp, &b, 0.0, &o);
            if plain.status != MilpStatus::Optimal {
                continue;
            }
            let mut os = o.clone();
            os.max_stall_nodes = 1;
            crate::profile::set_enabled(true);
            crate::profile::reset();
            let r = solve_milp(&lp, &b, 0.0, &os);
            stopped += crate::profile::counter(crate::profile::Ctr::SearchStallNodeStops);
            crate::profile::set_enabled(false);
            assert!(
                r.bound <= plain.obj + 1e-6 * (1.0 + plain.obj.abs()),
                "stall-stopped bound {} above the optimum {}",
                r.bound,
                plain.obj
            );
            if r.status == MilpStatus::Optimal {
                assert!((r.obj - plain.obj).abs() <= 1e-6 * (1.0 + plain.obj.abs()));
            }
            compared += 1;
        }
        assert!(compared >= 20, "only {compared} compared");
        assert!(stopped >= 1, "the stall rule never fired");
    }

    /// `DISCOPT_HIGHS_SUBMIP_PRESOLVE` (HiGHS `solveSubMip` presolves every sub-MIP): a
    /// solve inside a heuristic sub-MIP (`SubMipNest`) runs the MILP presolve, a merely
    /// nested solve does not, and the optimum is the plain solve's. Random integer
    /// programs `A x + s = b` with a fixed column and a singleton row each, so presolve
    /// always has something to remove. Counts what it checked (CLAUDE.md §6).
    #[test]
    fn heuristic_sub_mips_are_presolved_and_keep_the_optimum() {
        let _guard = crate::profile::test_guard();
        let mut seed = 0x5ab_u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut compared, mut presolved_in_sub, mut presolved_nested) = (0usize, 0usize, 0usize);
        for _ in 0..40 {
            let ns = rnd(4, 7) as usize;
            let m = rnd(2, 4) as usize + 1;
            let n = ns + m;
            let mut a = vec![0.0; m * n];
            for i in 0..m - 1 {
                for j in 0..ns {
                    a[i * n + j] = rnd(-2, 4) as f64;
                }
            }
            // A singleton row x_0 <= 2.
            a[(m - 1) * n] = 1.0;
            for i in 0..m {
                a[i * n + ns + i] = 1.0;
            }
            let mut b: Vec<f64> = (0..m - 1).map(|_| rnd(3, 12) as f64).collect();
            b.push(2.0);
            let c: Vec<f64> = (0..ns)
                .map(|_| -(rnd(1, 5) as f64))
                .collect::<Vec<_>>()
                .into_iter()
                .chain(std::iter::repeat_n(0.0, m))
                .collect();
            let mut l = vec![0.0; n];
            let mut u: Vec<f64> = (0..ns).map(|_| rnd(1, 4) as f64).collect();
            u.extend(std::iter::repeat_n(INF, m));
            // A fixed column.
            l[ns - 1] = 1.0;
            u[ns - 1] = 1.0;
            let lp = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u,
            };
            // Heuristics off: no sub-MIPs of its own, so the counter sees this solve's
            // presolve only.
            let mut o = opts(ns, (0..ns).collect());
            o.heuristics = false;
            let plain = solve_milp(&lp, &b, 0.0, &o);
            let runs = |f: &dyn Fn() -> MilpResult| {
                crate::profile::set_enabled(true);
                crate::profile::reset();
                let r = f();
                let k = crate::profile::counter(crate::profile::Ctr::MilpPresolveRuns);
                crate::profile::set_enabled(false);
                (r, k)
            };
            let (sub, k_sub) = runs(&|| {
                let (_d, _) = MilpDepthGuard::enter();
                let _n = SubMipNest::enter();
                solve_milp(&lp, &b, 0.0, &o)
            });
            let (nested, k_nested) = runs(&|| {
                let (_d, _) = MilpDepthGuard::enter();
                solve_milp(&lp, &b, 0.0, &o)
            });
            if plain.status != MilpStatus::Optimal {
                continue;
            }
            for (r, name) in [(&sub, "sub-MIP"), (&nested, "nested")] {
                assert_eq!(r.status, MilpStatus::Optimal, "{name}: {r:?}");
                assert!(
                    (r.obj - plain.obj).abs() <= 1e-6 * (1.0 + plain.obj.abs()),
                    "{name}: obj {} vs plain {}",
                    r.obj,
                    plain.obj
                );
            }
            if submip_presolve_enabled() {
                assert!(k_sub >= 1, "the sub-MIP solve was not presolved");
            }
            presolved_in_sub += (k_sub >= 1) as usize;
            presolved_nested += (k_nested >= 1) as usize;
            compared += 1;
        }
        assert!(compared >= 20, "only {compared} problems compared");
        assert_eq!(
            presolved_nested, 0,
            "a nested non-heuristic solve was presolved"
        );
        if submip_presolve_enabled() {
            assert_eq!(presolved_in_sub, compared);
        } else {
            assert_eq!(presolved_in_sub, 0);
        }
    }

    #[test]
    fn milp_presolve_keeps_the_certified_optimum_on_mixed_problems() {
        use crate::bnb::milp_presolve::{presolve, RowForm};
        let mut seed = 99u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut compared, mut optimal, mut aggregations) = (0usize, 0usize, 0usize);
        let mut dominated = 0usize;
        let mut fallbacks = 0usize;
        let mut presolve_infeasible = 0usize;
        let mut red_implied = 0usize;
        for _ in 0..300 {
            let ns = rnd(3, 7) as usize;
            let m = rnd(2, 6) as usize;
            let is_int: Vec<bool> = (0..ns).map(|_| rnd(0, 1) == 0).collect();
            let mut l: Vec<f64> = (0..ns).map(|_| rnd(-3, 0) as f64).collect();
            let mut u: Vec<f64> = l.iter().map(|&v| v + rnd(1, 5) as f64).collect();
            let mut c: Vec<f64> = (0..ns).map(|_| rnd(-4, 4) as f64).collect();
            let mut rows: Vec<(Vec<usize>, Vec<f64>, bool, f64)> = Vec::new(); // (cols, vals, eq, b)
            for _ in 0..m {
                let mut ri = Vec::new();
                let mut rv = Vec::new();
                for j in 0..ns {
                    if rnd(0, 1) == 0 {
                        let v = rnd(-3, 3);
                        if v != 0 {
                            ri.push(j);
                            rv.push(v as f64);
                        }
                    }
                }
                if ri.is_empty() {
                    continue;
                }
                rows.push((ri, rv, rnd(0, 3) == 0, rnd(-4, 6) as f64));
            }
            // An aggregation row on a wide continuous column.
            if let Some(sj) = (0..ns).find(|&j| !is_int[j]) {
                l[sj] = -50.0;
                u[sj] = 50.0;
                let others: Vec<usize> = (0..ns).filter(|&j| j != sj).take(3).collect();
                let mut ri = others.clone();
                let mut rv: Vec<f64> = others.iter().map(|_| rnd(1, 2) as f64).collect();
                ri.push(sj);
                rv.push(1.0);
                rows.push((ri, rv, true, rnd(-2, 2) as f64));
                c[sj] = rnd(-2, 2) as f64;
            }
            // Half-unbounded continuous columns with nonnegative cost: their dual
            // constraints bound row duals, which the dominated-column rule uses.
            for j in 0..ns {
                if !is_int[j] && Some(j) != (0..ns).find(|&k| !is_int[k]) && rnd(0, 1) == 0 {
                    u[j] = INF;
                    c[j] = rnd(0, 3) as f64;
                }
            }
            let m = rows.len();
            // Standard form: inequality rows get a slack `a x + s = b`, s >= 0.
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            for (i, (ri, rv, _, _)) in rows.iter().enumerate() {
                for (&j, &v) in ri.iter().zip(rv) {
                    cols[j].push((i, v));
                }
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), l.clone(), u.clone());
            for (i, (_, _, eq, _)) in rows.iter().enumerate() {
                if !eq {
                    cols.push(vec![(i, 1.0)]);
                    cf.push(0.0);
                    lf.push(0.0);
                    uf.push(INF);
                }
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let csc = SparseCols::from_csc(cp, rix, rvx);
            let b: Vec<f64> = rows.iter().map(|r| r.3).collect();
            let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
            let o = opts(ns, ints);
            // Count aggregations on the same problem in row form.
            let rf = RowForm {
                n: ns,
                rows: rows.iter().map(|r| (r.0.clone(), r.1.clone())).collect(),
                lo: rows
                    .iter()
                    .map(|r| if r.2 { r.3 } else { f64::NEG_INFINITY })
                    .collect(),
                up: rows.iter().map(|r| r.3).collect(),
                c: c.clone(),
                l: l.clone(),
                // The engine's INF sentinel is 1e20; the row form uses true infinities.
                u: u.iter()
                    .map(|&v| if v >= INF { f64::INFINITY } else { v })
                    .collect(),
                is_int: is_int.clone(),
            };
            let pr = presolve(&rf, 1e-9, 20);
            let pre_infeasible = pr.infeasible;
            let st = pr.stats;
            aggregations += st.aggregated;
            dominated += st.dominated_by_derived;
            red_implied += st.redundant_rows_implied;
            let base = solve_milp_node_search(
                csc.clone(),
                m,
                n,
                &cf,
                &lf,
                &uf,
                &b,
                0.0,
                &o,
                None,
                None,
                None,
            );
            if pre_infeasible {
                assert_ne!(
                    base.status,
                    MilpStatus::Optimal,
                    "presolve claimed infeasible on a problem with a certified optimum"
                );
                presolve_infeasible += 1;
            }
            let t0 = std::time::Instant::now();
            let Some(pre) = solve_presolved(&csc, m, n, &cf, &lf, &uf, &b, 0.0, &o, t0, &mut None)
            else {
                fallbacks += 1;
                continue;
            };
            compared += 1;
            match base.status {
                MilpStatus::Optimal => {
                    optimal += 1;
                    assert_eq!(
                        pre.status,
                        MilpStatus::Optimal,
                        "presolve lost the certificate"
                    );
                    assert!(
                        (pre.obj - base.obj).abs() <= 1e-6 * (1.0 + base.obj.abs()),
                        "optimum changed: {} vs {}",
                        pre.obj,
                        base.obj
                    );
                    // The postsolved point satisfies the original rows and integrality.
                    for (ri, rv, eq, bi) in &rows {
                        let act: f64 = ri.iter().zip(rv).map(|(&j, &v)| v * pre.x[j]).sum();
                        let t = 1e-6 * (1.0 + bi.abs());
                        assert!(
                            if *eq {
                                (act - bi).abs() <= t
                            } else {
                                act <= bi + t
                            },
                            "row violated"
                        );
                    }
                    for j in 0..ns {
                        assert!(
                            pre.x[j] >= l[j] - 1e-6 && pre.x[j] <= u[j] + 1e-6,
                            "bound violated"
                        );
                        if is_int[j] {
                            assert!(
                                (pre.x[j] - pre.x[j].round()).abs() <= 1e-6,
                                "integrality violated"
                            );
                        }
                    }
                }
                MilpStatus::Infeasible => {
                    assert_ne!(
                        pre.status,
                        MilpStatus::Optimal,
                        "presolve found a point in an infeasible problem"
                    );
                }
                _ => {}
            }
        }
        eprintln!("compared {compared} optimal {optimal} aggregations {aggregations} dominated(derived) {dominated} fallbacks {fallbacks} presolve_infeasible {presolve_infeasible} redundant-by-implied {red_implied}");
        assert!(compared > 50 && optimal > 30 && aggregations > 20 && dominated > 10 && red_implied > 10,
            "probe fired too little: compared {compared} optimal {optimal} aggregations {aggregations} dominated by derived dual bounds {dominated}");
    }

    /// Zero-cost singletons through the driver (panel 2026-12-05: false certificates on
    /// neos-1067731 and supportcase25). The rule widens a ranged row's sides when it
    /// projects a column out; the rebuild used to intersect the widened range with the
    /// original slack's bounds, which put the projected column's row back on the other
    /// columns and cut the optimum off. Mixed problems with ranged rows (slacks bounded
    /// on both sides), each with a zero-cost continuous column found in it alone, solved
    /// with the rule on through [`solve_presolved`], must certify the unpresolved optimum.
    #[test]
    fn zero_cost_singleton_rows_keep_the_driver_optimum() {
        use crate::bnb::milp_presolve::{presolve, RowForm, ZERO_COST_SINGLETON_TEST};
        let mut seed = 11u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut optimal, mut fired) = (0usize, 0usize);
        for _ in 0..600 {
            let ni = rnd(2, 4) as usize;
            let mut rows: Vec<(Vec<usize>, Vec<f64>)> = Vec::new();
            let (mut b, mut width) = (Vec::new(), Vec::new());
            let mut ns = ni;
            let mut l: Vec<f64> = (0..ni).map(|_| rnd(-2, 0) as f64).collect();
            let mut u: Vec<f64> = l.iter().map(|&v| v + rnd(1, 3) as f64).collect();
            let mut c: Vec<f64> = (0..ni).map(|_| rnd(-4, 4) as f64).collect();
            let mut is_int = vec![true; ni];
            for _ in 0..rnd(2, 4) {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for j in 0..ni {
                    if rnd(0, 1) == 0 {
                        let v = rnd(-3, 3);
                        if v != 0 {
                            ri.push(j);
                            rv.push(v as f64);
                        }
                    }
                }
                if ri.is_empty() {
                    continue;
                }
                if rnd(0, 2) > 0 {
                    // The row's own zero-cost continuous column.
                    ri.push(ns);
                    rv.push(rnd(1, 2) as f64 * if rnd(0, 1) == 0 { -1.0 } else { 1.0 });
                    l.push(rnd(-2, 0) as f64);
                    u.push(rnd(1, 3) as f64);
                    c.push(0.0);
                    is_int.push(false);
                    ns += 1;
                }
                rows.push((ri, rv));
                b.push(rnd(-2, 5) as f64);
                width.push(rnd(0, 3) as f64);
            }
            let m = rows.len();
            if m == 0 {
                continue;
            }
            // `a x + s = b`, `s` in `[0, width]`: `b - width <= a x <= b`.
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            for (i, (ri, rv)) in rows.iter().enumerate() {
                for (&j, &v) in ri.iter().zip(rv) {
                    cols[j].push((i, v));
                }
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), l.clone(), u.clone());
            for (i, &w) in width.iter().enumerate() {
                cols.push(vec![(i, 1.0)]);
                cf.push(0.0);
                lf.push(0.0);
                uf.push(w);
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let csc = SparseCols::from_csc(cp, rix, rvx);
            let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
            let o = opts(ns, ints);
            let base = solve_milp_node_search(
                csc.clone(),
                m,
                n,
                &cf,
                &lf,
                &uf,
                &b,
                0.0,
                &o,
                None,
                None,
                None,
            );
            ZERO_COST_SINGLETON_TEST.with(|t| t.set(Some(true)));
            let rf = RowForm {
                n: ns,
                rows: rows.clone(),
                lo: b.iter().zip(&width).map(|(b, w)| b - w).collect(),
                up: b.clone(),
                c: c.clone(),
                l: l.clone(),
                u: u.clone(),
                is_int: is_int.clone(),
            };
            let st = presolve(&rf, 1e-9, 20).stats;
            let t0 = std::time::Instant::now();
            let pre = solve_presolved(&csc, m, n, &cf, &lf, &uf, &b, 0.0, &o, t0, &mut None);
            ZERO_COST_SINGLETON_TEST.with(|t| t.set(None));
            let Some(pre) = pre else { continue };
            if st.zero_cost_singletons > 0 {
                fired += 1;
            }
            if base.status == MilpStatus::Optimal {
                optimal += 1;
                assert_eq!(
                    pre.status,
                    MilpStatus::Optimal,
                    "presolve lost the certificate"
                );
                assert!(
                    (pre.obj - base.obj).abs() <= 1e-6 * (1.0 + base.obj.abs()),
                    "optimum changed: {} vs {}",
                    pre.obj,
                    base.obj
                );
            } else if base.status == MilpStatus::Infeasible {
                assert_ne!(
                    pre.status,
                    MilpStatus::Optimal,
                    "a point in an infeasible problem"
                );
            }
        }
        eprintln!("zero-cost singleton driver: optimal {optimal} fired {fired}");
        assert!(
            optimal > 200 && fired > 100,
            "probe fired too little: optimal {optimal} fired {fired}"
        );
    }

    /// Fourier-Motzkin through the driver: the rule adds rows past the original `m`,
    /// which the rebuild gives fresh slacks. Mixed problems whose continuous columns
    /// have no cost and sit in `<=` rows only (FM candidates), solved with the rule on
    /// through [`solve_presolved`], must certify the unpresolved optimum with a point
    /// feasible on the original rows.
    #[test]
    fn fourier_motzkin_rows_keep_the_driver_optimum() {
        use crate::bnb::milp_presolve::{presolve, RowForm, FM_TEST};
        let mut seed = 7u64;
        let mut rnd = |lo: i64, hi: i64| -> i64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % ((hi - lo + 1) as u64)) as i64
        };
        let (mut optimal, mut fired, mut added) = (0usize, 0usize, 0usize);
        for _ in 0..1000 {
            let ns = rnd(3, 6) as usize;
            let is_int: Vec<bool> = (0..ns).map(|j| j < 2 || rnd(0, 2) == 0).collect();
            let l: Vec<f64> = (0..ns).map(|_| rnd(-2, 0) as f64).collect();
            let u: Vec<f64> = l
                .iter()
                .enumerate()
                .map(|(j, &v)| {
                    if !is_int[j] && rnd(0, 2) == 0 {
                        INF
                    } else {
                        v + rnd(1, 4) as f64
                    }
                })
                .collect();
            let c: Vec<f64> = (0..ns)
                .map(|j| if is_int[j] { rnd(-4, 4) as f64 } else { 0.0 })
                .collect();
            let mut rows: Vec<(Vec<usize>, Vec<f64>)> = Vec::new();
            let mut b = Vec::new();
            for _ in 0..rnd(2, 5) {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for j in 0..ns {
                    if rnd(0, 1) == 0 {
                        let v = rnd(-3, 3);
                        if v != 0 {
                            ri.push(j);
                            rv.push(v as f64);
                        }
                    }
                }
                if ri.is_empty() {
                    continue;
                }
                rows.push((ri, rv));
                b.push(rnd(-2, 6) as f64);
            }
            let m = rows.len();
            if m == 0 {
                continue;
            }
            let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
            for (i, (ri, rv)) in rows.iter().enumerate() {
                for (&j, &v) in ri.iter().zip(rv) {
                    cols[j].push((i, v));
                }
            }
            let (mut cf, mut lf, mut uf) = (c.clone(), l.clone(), u.clone());
            for i in 0..m {
                cols.push(vec![(i, 1.0)]);
                cf.push(0.0);
                lf.push(0.0);
                uf.push(INF);
            }
            let n = cols.len();
            let mut cp = vec![0usize];
            let (mut rix, mut rvx) = (Vec::new(), Vec::new());
            for col in &cols {
                for &(i, v) in col {
                    rix.push(i);
                    rvx.push(v);
                }
                cp.push(rix.len());
            }
            let csc = SparseCols::from_csc(cp, rix, rvx);
            let ints: Vec<usize> = (0..ns).filter(|&j| is_int[j]).collect();
            let o = opts(ns, ints);
            let base = solve_milp_node_search(
                csc.clone(),
                m,
                n,
                &cf,
                &lf,
                &uf,
                &b,
                0.0,
                &o,
                None,
                None,
                None,
            );
            FM_TEST.with(|t| t.set(Some(true)));
            let rf = RowForm {
                n: ns,
                rows: rows.clone(),
                lo: vec![f64::NEG_INFINITY; m],
                up: b.clone(),
                c: c.clone(),
                l: l.clone(),
                u: u.iter()
                    .map(|&v| if v >= INF { f64::INFINITY } else { v })
                    .collect(),
                is_int: is_int.clone(),
            };
            let st = presolve(&rf, 1e-9, 20).stats;
            let t0 = std::time::Instant::now();
            let pre = solve_presolved(&csc, m, n, &cf, &lf, &uf, &b, 0.0, &o, t0, &mut None);
            FM_TEST.with(|t| t.set(None));
            if st.fm_cols > 0 {
                fired += 1;
                added += st.fm_rows_added;
            }
            let Some(pre) = pre else { continue };
            if base.status == MilpStatus::Optimal {
                optimal += 1;
                assert_eq!(
                    pre.status,
                    MilpStatus::Optimal,
                    "presolve lost the certificate"
                );
                assert!(
                    (pre.obj - base.obj).abs() <= 1e-6 * (1.0 + base.obj.abs()),
                    "optimum changed: {} vs {}",
                    pre.obj,
                    base.obj
                );
                for ((ri, rv), &bi) in rows.iter().zip(&b) {
                    let act: f64 = ri.iter().zip(rv).map(|(&j, &v)| v * pre.x[j]).sum();
                    assert!(act <= bi + 1e-6 * (1.0 + bi.abs()), "row violated");
                }
            } else if base.status == MilpStatus::Infeasible {
                assert_ne!(
                    pre.status,
                    MilpStatus::Optimal,
                    "a point in an infeasible problem"
                );
            }
        }
        eprintln!("fm driver: optimal {optimal} fired {fired} rows added {added}");
        assert!(
            optimal > 100 && fired > 30 && added > 30,
            "probe fired too little: optimal {optimal} fired {fired} added {added}"
        );
    }

    /// #2163 / #2165 review: #1380's witness `min -x + 3z, x <= M z, x in [0, 10]`,
    /// `z` binary, at `M = 1e6`. The root vertex is `z = 1e-5` (inside `INT_TOL`)
    /// with `x = 10`; its integral realisation `z = 0` misses the row by 10, so the
    /// driver refuses it and branches on `z`. The refused root must keep its own
    /// LP bound (about -10): stopped after the root, the search reports that
    /// finite bound, where the untrusted `-inf` handback reported none. Run to the
    /// end, it certifies -7 with a bound that does not cross it, and the reported
    /// binary is exactly 1.
    #[test]
    fn snap_refused_root_keeps_its_lp_bound_2163() {
        // The refusal this test was written around is the pre-graduation engine's (the
        // HiGHS configuration rounds the root differently); its probe is asserted there.
        // The bound property holds under both: checked for each.
        let _guard = crate::profile::test_guard();
        let a = [1.0, -1e6, 1.0];
        let c = [-1.0, 3.0, 0.0];
        let l = [0.0, 0.0, 0.0];
        let u = [10.0, 1.0, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 3,
            c: &c,
            l: &l,
            u: &u,
        };
        let mut checked = 0usize;
        for legacy in [true, false] {
            crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(legacy));
            crate::profile::set_enabled(true);
            crate::profile::reset();
            let mut root_only = opts(2, vec![1]);
            // The loop stops once the tree holds this many nodes: 2 lets the root run
            // and stops as soon as it branches.
            root_only.max_nodes = 2;
            let r1 = solve_milp(&lp, &[0.0], 0.0, &root_only);
            let refused = crate::profile::counter(crate::profile::Ctr::DriverIncumbentSnapRefused);
            crate::profile::set_enabled(false);
            if legacy {
                assert!(
                    refused >= 1,
                    "the root vertex must be refused at its realisation"
                );
            }
            assert!(
                r1.bound.is_finite(),
                "legacy={legacy}: root-capped bound {} must be finite",
                r1.bound
            );
            assert!(
                r1.bound <= -7.0 + 1e-9,
                "legacy={legacy}: bound {} crosses the optimum -7",
                r1.bound
            );

            let r = solve_milp(&lp, &[0.0], 0.0, &opts(2, vec![1]));
            assert_eq!(r.status, MilpStatus::Optimal, "legacy={legacy}: {r:?}");
            assert!(
                (r.obj + 7.0).abs() <= 1e-6,
                "legacy={legacy}: obj {}",
                r.obj
            );
            assert!(r.bound <= -7.0 + 1e-6, "legacy={legacy}: bound {}", r.bound);
            checked += 1;
        }
        crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(false));
        assert_eq!(checked, 2);
    }

    #[test]
    fn binary_knapsack_optimum() {
        // max 10x0+9x1+8x2+x3 s.t. 5Σx ≤ 9, x binary. Slack s. min -obj.
        // Optimum: a single item fits (5+5=10>9), best is x0 → -10.
        let a = [5.0, 5.0, 5.0, 5.0, 1.0];
        let c = [-10.0, -9.0, -8.0, -1.0, 0.0];
        let l = [0.0; 5];
        let u = [1.0, 1.0, 1.0, 1.0, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 5,
            c: &c,
            l: &l,
            u: &u,
        };
        let r = solve_milp(&lp, &[9.0], 0.0, &opts(4, vec![0, 1, 2, 3]));
        assert_eq!(r.status, MilpStatus::Optimal);
        assert!((r.obj - (-10.0)).abs() < 1e-6, "obj {}", r.obj);
    }

    /// `MilpBoundHook` (retirement: `lagrangian_bound`): a hook that returns `None`
    /// is bound-neutral (same nodes, same answer), and a hook returning a valid
    /// bound -- here the true optimum, valid at every node -- raises node bounds and
    /// never changes the certified answer.
    #[test]
    fn bound_hook_is_neutral_when_silent_and_only_tightens() {
        // Pinned to the pre-graduation defaults (batched search, no HiGHS root): this
        // test's subject and measured counts belong to that configuration.
        crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(true));

        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        struct Fixed(Option<f64>, AtomicUsize);
        impl MilpBoundHook for Fixed {
            fn node_bound(&self, lb: &[f64], ub: &[f64]) -> Option<f64> {
                assert_eq!(lb.len(), 8);
                assert_eq!(ub.len(), 8);
                self.1.fetch_add(1, Ordering::Relaxed);
                self.0
            }
        }
        let w = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let mut a = w.to_vec();
        a.push(1.0);
        let mut c: Vec<f64> = w
            .iter()
            .enumerate()
            .map(|(i, v)| -(v + 0.3 * i as f64 + 0.5))
            .collect();
        c.push(0.0);
        let l = [0.0; 9];
        let mut u = vec![1.0; 8];
        u.push(INF);
        let lp = LpView {
            a: &a,
            m: 1,
            n: 9,
            c: &c,
            l: &l,
            u: &u,
        };
        let run = |hook: Option<Arc<dyn MilpBoundHook>>| {
            let mut o = opts(8, (0..8).collect());
            o.root_cuts = 0;
            o.cut_rounds = 0;
            o.gmi_cuts = false;
            o.node_cuts = false;
            o.heuristics = false;
            o.presolve = false;
            o.strong_branch = false;
            o.bound_hook = hook;
            solve_milp(&lp, &[20.5], 0.0, &o)
        };
        let base = run(None);
        assert_eq!(base.status, MilpStatus::Optimal);
        assert!(
            base.nodes > 3,
            "instance too easy to show anything: {}",
            base.nodes
        );
        let silent = Arc::new(Fixed(None, AtomicUsize::new(0)));
        let r0 = run(Some(silent.clone()));
        assert!(silent.1.load(Ordering::Relaxed) > 0, "the hook never ran");
        assert_eq!(r0.bound_hook_calls, silent.1.load(Ordering::Relaxed));
        assert_eq!(r0.bound_hook_raised, 0);
        assert_eq!((r0.nodes, r0.status), (base.nodes, base.status));
        assert_eq!(r0.obj, base.obj);
        let tight = Arc::new(Fixed(Some(base.obj), AtomicUsize::new(0)));
        let r1 = run(Some(tight.clone()));
        assert_eq!(r1.status, MilpStatus::Optimal);
        assert!(
            (r1.obj - base.obj).abs() <= 1e-9,
            "{} vs {}",
            r1.obj,
            base.obj
        );
        assert!(r1.bound_hook_raised > 0, "no node bound was raised");
        assert!(r1.nodes <= base.nodes, "{} > {}", r1.nodes, base.nodes);
    }

    /// The bound hook on the HiGHS-design search (stage 1d-6): the route runs with a
    /// hook attached; a hook that returns `None` is called and changes nothing (same
    /// nodes, same answer); a valid hook (the true optimum, valid at every node) raises
    /// node bounds, keeps the certified answer and does not explore more.
    #[test]
    fn bound_hook_runs_on_the_highs_search() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        struct Fixed(Option<f64>, AtomicUsize);
        impl MilpBoundHook for Fixed {
            fn node_bound(&self, lb: &[f64], ub: &[f64]) -> Option<f64> {
                assert_eq!((lb.len(), ub.len()), (8, 8));
                self.1.fetch_add(1, Ordering::Relaxed);
                self.0
            }
        }
        let w = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let mut a = w.to_vec();
        a.push(1.0);
        let mut c: Vec<f64> = w
            .iter()
            .enumerate()
            .map(|(i, v)| -(v + 0.3 * i as f64 + 0.5))
            .collect();
        c.push(0.0);
        let l = [0.0; 9];
        let mut u = vec![1.0; 8];
        u.push(INF);
        let lp = LpView {
            a: &a,
            m: 1,
            n: 9,
            c: &c,
            l: &l,
            u: &u,
        };
        let run = |hook: Option<Arc<dyn MilpBoundHook>>| {
            let mut o = opts(8, (0..8).collect());
            o.root_cuts = 0;
            o.cut_rounds = 0;
            o.gmi_cuts = false;
            o.node_cuts = false;
            o.heuristics = false;
            o.presolve = false;
            o.strong_branch = false;
            o.bound_hook = hook;
            let runs0 = highs_env::RUNS.with(|r| r.get());
            let r = solve_milp(&lp, &[20.5], 0.0, &o);
            assert!(
                highs_env::RUNS.with(|r| r.get()) > runs0,
                "the solve did not run the HiGHS-design search"
            );
            r
        };
        let base = run(None);
        assert_eq!(base.status, MilpStatus::Optimal);
        assert!(base.nodes > 3, "instance too easy: {} nodes", base.nodes);
        let silent = Arc::new(Fixed(None, AtomicUsize::new(0)));
        let r0 = run(Some(silent.clone()));
        assert!(silent.1.load(Ordering::Relaxed) > 0, "the hook never ran");
        assert_eq!(r0.bound_hook_calls, silent.1.load(Ordering::Relaxed));
        assert_eq!(r0.bound_hook_raised, 0);
        assert_eq!((r0.nodes, r0.status), (base.nodes, base.status));
        assert_eq!(r0.obj, base.obj);
        let tight = Arc::new(Fixed(Some(base.obj), AtomicUsize::new(0)));
        let r1 = run(Some(tight.clone()));
        assert_eq!(r1.status, MilpStatus::Optimal);
        assert!(
            (r1.obj - base.obj).abs() <= 1e-9,
            "{} vs {}",
            r1.obj,
            base.obj
        );
        assert!(r1.bound_hook_raised > 0, "no node bound was raised");
        assert!(r1.nodes <= base.nodes, "{} > {}", r1.nodes, base.nodes);
    }

    /// Retirement step 4 (`branching_rule`): every rule certifies the same optimum
    /// on a bare tree (no cuts/heuristics/presolve), and the rules really are
    /// different searches -- strong branching spends probe pivots the others do not,
    /// and the two fractionality rules branch on different columns.
    #[test]
    fn branch_rules_certify_the_same_optimum() {
        use crate::bnb::branching::BranchRule;
        let w = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let mut a = w.to_vec();
        a.push(1.0);
        let mut c: Vec<f64> = w
            .iter()
            .enumerate()
            .map(|(i, v)| -(v + 0.3 * i as f64 + 0.5))
            .collect();
        c.push(0.0);
        let l = [0.0; 9];
        let mut u = vec![1.0; 8];
        u.push(INF);
        let lp = LpView {
            a: &a,
            m: 1,
            n: 9,
            c: &c,
            l: &l,
            u: &u,
        };
        let run = |rule: BranchRule| {
            let mut o = opts(8, (0..8).collect());
            o.root_cuts = 0;
            o.cut_rounds = 0;
            o.gmi_cuts = false;
            o.node_cuts = false;
            o.heuristics = false;
            o.presolve = false;
            o.strong_branch = false;
            o.branch_rule = rule;
            solve_milp(&lp, &[20.5], 0.0, &o)
        };
        let rel = run(BranchRule::Reliability);
        let most = run(BranchRule::MostFractional);
        let least = run(BranchRule::LeastFractional);
        let strong = run(BranchRule::Strong);
        let mut checked = 0;
        for (name, r) in [
            ("rel", &rel),
            ("most", &most),
            ("least", &least),
            ("strong", &strong),
        ] {
            assert_eq!(r.status, MilpStatus::Optimal, "{name}");
            assert!(
                (r.obj - rel.obj).abs() <= 1e-6,
                "{name}: {} vs {}",
                r.obj,
                rel.obj
            );
            assert!(r.bound <= r.obj + 1e-9, "{name}: bound past incumbent");
            checked += 1;
        }
        assert_eq!(checked, 4);
        // `strong_branch = false` above, so only the Strong rule probes.
        assert!(
            strong.nodes != most.nodes || strong.lp_iters != most.lp_iters,
            "strong {}/{} most {}/{}",
            strong.nodes,
            strong.lp_iters,
            most.nodes,
            most.lp_iters
        );
        assert!(
            most.nodes != least.nodes || most.lp_iters != least.lp_iters,
            "most {}/{} least {}/{}",
            most.nodes,
            most.lp_iters,
            least.nodes,
            least.lp_iters
        );
    }

    /// The caller's budgets run from the entry of `solve_milp_node_hooked`: what
    /// presolve (or anything before the search) spent comes off each "seconds from the
    /// start" budget. Without it a 50 s MILP presolve was followed by a full 20 s
    /// search (neos-4971100-bodrog: 118 s on a 20 s limit).
    #[test]
    fn clock_from_counts_the_time_already_spent() {
        let mut o = opts(2, vec![0]);
        o.time_limit_s = Some(10.0);
        o.stall_time_s = Some(1.0);
        o.extend_no_incumbent_s = None;
        o.root_cut_time_s = Some(5.0);
        let t0 = std::time::Instant::now() - std::time::Duration::from_secs(2);
        let c = clock_from(&o, t0);
        let tl = c.time_limit_s.unwrap();
        assert!((7.0..=8.0).contains(&tl), "{tl}");
        assert_eq!(c.stall_time_s, Some(0.0), "floored at zero");
        assert_eq!(c.extend_no_incumbent_s, None);
        assert_eq!(
            c.root_cut_time_s,
            Some(5.0),
            "the root's own budget is unchanged"
        );
        o.time_limit_s = None;
        o.extend_no_incumbent_s = Some(30.0);
        let c = clock_from(&o, t0);
        assert_eq!(c.time_limit_s, None);
        let ext = c.extend_no_incumbent_s.unwrap();
        assert!((27.0..=28.0).contains(&ext), "{ext}");
    }

    /// The stall guard stops a search with no incumbent at its slice only when the
    /// caller did not offer `extend_no_incumbent_s`; with the offer (the Python engine
    /// passes both) the search keeps going. On a problem whose only feasible points are
    /// found by branching (heuristics off), a slice of 0 s stops the search without an
    /// incumbent, while the same slice with the offer certifies the optimum.
    #[test]
    fn stall_guard_yields_to_the_no_incumbent_extension() {
        let _guard = crate::profile::test_guard();
        crate::profile::set_enabled(true);
        // max sum (v_j) x_j  s.t.  sum w_j x_j = 20 (an equality: x = 0 is infeasible).
        let w = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let c: Vec<f64> = w.iter().map(|v| -(v + 0.5)).collect();
        let l = [0.0; 8];
        let u = [1.0; 8];
        let lp = LpView {
            a: &w,
            m: 1,
            n: 8,
            c: &c,
            l: &l,
            u: &u,
        };
        let run = |extend: Option<f64>| {
            crate::profile::reset();
            let mut o = opts(8, (0..8).collect());
            o.root_cuts = 0;
            o.cut_rounds = 0;
            o.gmi_cuts = false;
            o.node_cuts = false;
            o.presolve = false;
            o.strong_branch = false;
            o.heuristics = false;
            o.stall_time_s = Some(0.0);
            o.time_limit_s = Some(60.0);
            o.extend_no_incumbent_s = extend;
            let r = solve_milp(&lp, &[20.0], 0.0, &o);
            (
                r,
                crate::profile::counter(crate::profile::Ctr::MilpStallGuardStop),
            )
        };
        let (stopped, stops) = run(None);
        let (kept, kept_stops) = run(Some(60.0));
        crate::profile::set_enabled(false);
        assert_eq!(
            stops, 1,
            "no offer: the guard must stop the search ({stopped:?})"
        );
        assert_ne!(stopped.status, MilpStatus::Optimal);
        assert_eq!(kept_stops, 0, "with the offer the guard must not stop it");
        assert_eq!(kept.status, MilpStatus::Optimal, "{kept:?}");
        // Optimum: weights summing to 20 with the largest value: 3+7+10 / 4+6+10 /
        // 5+7+8 / ... all give value 20 + 0.5 * count; 3+4+5+8 = 20 has four items.
        assert!((kept.obj - (-22.0)).abs() <= 1e-9, "{}", kept.obj);
    }

    /// A heuristic sub-solve never inherits the parent's deadline policies: with
    /// `extend_no_incumbent_s` it ran to the parent's whole budget (gap plan §12.7).
    #[test]
    fn sub_solve_options_drop_the_parents_deadline_policies() {
        let mut o = opts(4, vec![0, 1]);
        o.extend_no_incumbent_s = Some(60.0);
        o.stall_time_s = Some(10.0);
        o.time_limit_s = Some(60.0);
        let sub = sub_solve_options(&o, 17, Some(vec![1.0, 0.0]));
        assert_eq!(sub.extend_no_incumbent_s, None);
        assert_eq!(sub.stall_time_s, None);
        assert_eq!(sub.max_nodes, 17);
        assert_eq!(sub.initial_incumbent, Some(vec![1.0, 0.0]));
        // The caller caps the time limit; the parent's is the starting point.
        assert_eq!(sub.time_limit_s, Some(60.0));
    }

    /// Gap plan P1: with `stall_time_s` set and an incumbent in hand, the stall-point
    /// root re-solve runs exactly once (not once per batch), never injects a point the
    /// driver cannot re-validate, and leaves the certified optimum unchanged against
    /// the same search without it. The seed is a poor feasible point so the re-solve
    /// has something to improve on; the root machinery is off so the tree branches.
    #[test]
    fn stall_redive_runs_once_and_keeps_the_optimum() {
        let _guard = crate::profile::test_guard();
        crate::profile::set_enabled(true);
        crate::profile::reset();
        let w = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let mut a = w.to_vec();
        a.push(1.0);
        let mut c: Vec<f64> = w.iter().map(|v| -(v + 0.5)).collect();
        c.push(0.0);
        let l = [0.0; 9];
        let mut u = vec![1.0; 8];
        u.push(INF);
        let lp = LpView {
            a: &a,
            m: 1,
            n: 9,
            c: &c,
            l: &l,
            u: &u,
        };
        let run = |stall: Option<f64>| {
            let mut o = opts(8, (0..8).collect());
            o.root_cuts = 0;
            o.cut_rounds = 0;
            o.gmi_cuts = false;
            o.node_cuts = false;
            o.presolve = false;
            o.strong_branch = false;
            o.initial_incumbent = Some(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            o.stall_time_s = stall;
            solve_milp(&lp, &[20.5], 0.0, &o)
        };
        let plain = run(None);
        assert_eq!(
            crate::profile::counter(crate::profile::Ctr::StallRediveRun),
            0,
            "no stall guard, no re-solve"
        );
        let redive = run(Some(0.0));
        let runs = crate::profile::counter(crate::profile::Ctr::StallRediveRun);
        let rejected = crate::profile::counter(crate::profile::Ctr::StallRediveRejected);
        crate::profile::set_enabled(false);
        assert_eq!(runs, 1, "the re-solve must run exactly once");
        assert_eq!(rejected, 0, "a re-solve point failed re-validation");
        assert_eq!(plain.status, MilpStatus::Optimal);
        assert_eq!(redive.status, MilpStatus::Optimal);
        assert!(
            (plain.obj - redive.obj).abs() <= 1e-9,
            "{} vs {}",
            plain.obj,
            redive.obj
        );
        assert!(
            redive.bound <= redive.obj + 1e-9,
            "bound past the incumbent"
        );
    }

    /// #1874: the open-frontier cap stops the search uncertified, with the
    /// incumbent it holds, and without the cap the same search certifies. Root
    /// machinery is off so the tree has to branch, and the seed is the incumbent.
    #[test]
    fn frontier_cap_stops_uncertified_with_the_incumbent() {
        let w = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let mut a = w.to_vec();
        a.push(1.0);
        let mut c: Vec<f64> = w.iter().map(|v| -(v + 0.5)).collect();
        c.push(0.0);
        let l = [0.0; 9];
        let mut u = vec![1.0; 8];
        u.push(INF);
        let lp = LpView {
            a: &a,
            m: 1,
            n: 9,
            c: &c,
            l: &l,
            u: &u,
        };
        let run = |cap: Option<usize>| {
            let mut o = opts(8, (0..8).collect());
            o.root_cuts = 0;
            o.cut_rounds = 0;
            o.gmi_cuts = false;
            o.node_cuts = false;
            o.heuristics = false;
            o.presolve = false;
            o.strong_branch = false;
            o.initial_incumbent = Some(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            o.max_open_nodes = cap;
            solve_milp(&lp, &[20.5], 0.0, &o)
        };
        let free = run(None);
        assert_eq!(free.status, MilpStatus::Optimal);
        let capped = run(Some(1));
        assert_eq!(
            capped.status,
            MilpStatus::NodeLimit,
            "cap did not stop the search"
        );
        assert!(capped.obj.is_finite() && capped.obj >= free.obj - 1e-9);
        assert!(
            capped.nodes < free.nodes,
            "{} vs {}",
            capped.nodes,
            free.nodes
        );
        assert!(capped.bound <= free.obj + 1e-9, "bound past the optimum");
    }

    /// Same knapsack, driven to a hard truncation (`max_nodes = 0`) so the only
    /// possible incumbent is the seeded one: a valid seed must be adopted (and
    /// reported), an infeasible / fractional / wrong-length one silently
    /// rejected (never trusted — an infeasible incumbent would be a false
    /// certificate). Root machinery (cuts/heuristics/presolve) is disabled so
    /// no other incumbent source can mask the seeding behavior.
    #[test]
    fn seeded_incumbent_validated_then_adopted() {
        let a = [5.0, 5.0, 5.0, 5.0, 1.0];
        let c = [-10.0, -9.0, -8.0, -1.0, 0.0];
        let l = [0.0; 5];
        let u = [1.0, 1.0, 1.0, 1.0, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 5,
            c: &c,
            l: &l,
            u: &u,
        };
        let bare = |seed: Option<Vec<f64>>| {
            let mut o = opts(4, vec![0, 1, 2, 3]);
            o.max_nodes = 0;
            o.root_cuts = 0;
            o.cut_rounds = 0;
            o.gmi_cuts = false;
            o.node_cuts = false;
            o.heuristics = false;
            o.presolve = false;
            o.strong_branch = false;
            o.initial_incumbent = seed;
            solve_milp(&lp, &[9.0], 0.0, &o)
        };
        // Feasible seed (x1 = 1, others 0, obj -9): adopted and reported.
        let r = bare(Some(vec![0.0, 1.0, 0.0, 0.0]));
        assert_ne!(r.status, MilpStatus::Optimal, "truncated search");
        assert!((r.obj - (-9.0)).abs() < 1e-9, "seed not adopted: {}", r.obj);
        assert!((r.x[1] - 1.0).abs() < 1e-9);
        // Row-infeasible seed (two items, 10 > 9): rejected, no incumbent.
        let r = bare(Some(vec![1.0, 1.0, 0.0, 0.0]));
        assert!(!r.obj.is_finite(), "infeasible seed adopted: {}", r.obj);
        // Fractional integer column: rejected.
        let r = bare(Some(vec![0.5, 0.0, 0.0, 0.0]));
        assert!(!r.obj.is_finite(), "fractional seed adopted: {}", r.obj);
        // Wrong length: rejected.
        let r = bare(Some(vec![1.0, 0.0]));
        assert!(!r.obj.is_finite(), "wrong-length seed adopted: {}", r.obj);
        // Out-of-bounds value: rejected.
        let r = bare(Some(vec![2.0, 0.0, 0.0, 0.0]));
        assert!(!r.obj.is_finite(), "out-of-bounds seed adopted: {}", r.obj);
        // A seeded search left to run must still certify the true optimum
        // (seeding is monotone: it can only help pruning, never change math).
        let mut o = opts(4, vec![0, 1, 2, 3]);
        o.initial_incumbent = Some(vec![0.0, 1.0, 0.0, 0.0]);
        let r = solve_milp(&lp, &[9.0], 0.0, &o);
        assert_eq!(r.status, MilpStatus::Optimal);
        assert!((r.obj - (-10.0)).abs() < 1e-6, "obj {}", r.obj);
    }

    /// The debugger on the HiGHS-design search (the default since stage 1d-5): the
    /// route runs with a hook attached, the tree it reports is consistent (a node's
    /// parent was selected before it, its creation was reported before its selection,
    /// depths nest, every selected node is processed with a final status,
    /// `Terminated` fires once and last), and the hook changes nothing: nodes and
    /// objective equal the unhooked solve. MILP presolve does not run with a hook (the
    /// debugger's boxes are in the model's columns), so that solve has it off too.
    #[test]
    fn debug_hook_runs_on_the_highs_search_with_a_consistent_tree() {
        use crate::bnb::node::NodeStatus;
        use std::sync::Mutex;
        #[derive(Clone, Debug)]
        enum Ev {
            Select(Vec<NodeLineage>),
            Process(Vec<NodeLineage>, Vec<NodeLineage>),
            Terminated,
            Other,
        }
        struct Rec(Mutex<Vec<Ev>>);
        impl MilpDebugHook for Rec {
            fn checkpoint(&self, s: &MilpDebugState<'_>) -> MilpDebugControl {
                let ev = match s.checkpoint {
                    MilpCheckpoint::AfterSelect => Ev::Select(s.batch_lineage.unwrap().to_vec()),
                    MilpCheckpoint::AfterProcess => Ev::Process(
                        s.batch_lineage.unwrap().to_vec(),
                        s.created.unwrap().to_vec(),
                    ),
                    MilpCheckpoint::Terminated => Ev::Terminated,
                    _ => Ev::Other,
                };
                self.0.lock().unwrap().push(ev);
                MilpDebugControl::Continue
            }
        }
        // A 2x8 market split (equality rows, slack pairs): no cut closes it, so the
        // search branches.
        let w = [
            [12.0, 47.0, 33.0, 18.0, 29.0, 41.0, 7.0, 25.0],
            [38.0, 9.0, 21.0, 44.0, 16.0, 30.0, 27.0, 13.0],
        ];
        let rhs = [106.0, 99.0];
        let (m, n) = (2, 12);
        let mut a = vec![0.0; m * n];
        let mut c = vec![0.0; n];
        for i in 0..m {
            for j in 0..8 {
                a[i * n + j] = w[i][j];
            }
            a[i * n + 8 + 2 * i] = 1.0;
            a[i * n + 9 + 2 * i] = -1.0;
            c[8 + 2 * i] = 1.0;
            c[9 + 2 * i] = 1.0;
        }
        let l = vec![0.0; n];
        let mut u = vec![1.0; n];
        for v in u.iter_mut().skip(8) {
            *v = 1000.0;
        }
        let mut o = opts(n, (0..8).collect());
        o.presolve = false;
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let base = solve_milp(&lp, &rhs, 0.0, &o);
        let runs0 = highs_env::RUNS.with(|r| r.get());
        let rec = Rec(Mutex::new(Vec::new()));
        let hooked = solve_milp_hooked(
            SparseCols::from_dense(&a, m, n),
            m,
            n,
            &c,
            &l,
            &u,
            &rhs,
            0.0,
            &o,
            Some(&rec),
        );
        assert!(
            highs_env::RUNS.with(|r| r.get()) > runs0,
            "the debugged solve did not run the HiGHS-design search"
        );
        assert_eq!(base.status, hooked.status);
        assert_eq!(
            base.nodes, hooked.nodes,
            "node count drifted with the debugger"
        );
        assert!((base.obj - hooked.obj).abs() < 1e-12);

        let evs = rec.0.into_inner().unwrap();
        assert!(matches!(evs.last(), Some(Ev::Terminated)));
        assert_eq!(
            evs.iter().filter(|e| matches!(e, Ev::Terminated)).count(),
            1
        );
        let mut selected: HashMap<usize, usize> = HashMap::new(); // id -> depth
        let mut created: HashSet<usize> = HashSet::new();
        let mut closed: HashMap<usize, NodeStatus> = HashMap::new();
        let mut children = 0;
        for e in &evs {
            match e {
                Ev::Select(lin) => {
                    for l in lin {
                        if let Some(p) = l.parent {
                            let pd = *selected.get(&p.0).expect("parent selected earlier");
                            assert_eq!(l.depth, pd + 1);
                            assert!(created.contains(&l.id.0), "selected before created");
                            assert!(l.branch.is_some());
                            children += 1;
                        }
                        selected.insert(l.id.0, l.depth);
                    }
                }
                Ev::Process(lin, cr) => {
                    for l in cr {
                        created.insert(l.id.0);
                    }
                    for l in lin {
                        closed.insert(l.id.0, l.status);
                    }
                }
                _ => {}
            }
        }
        assert!(
            children > 5,
            "the search barely branched ({children} children)"
        );
        for id in selected.keys() {
            assert!(
                matches!(
                    closed.get(id),
                    Some(NodeStatus::Branched | NodeStatus::Pruned | NodeStatus::Fathomed)
                ),
                "node {id} selected but never processed: {:?}",
                closed.get(id)
            );
        }
    }

    /// A no-op debug hook must be bound-neutral: identical status / obj / nodes
    /// vs. no hook (CLAUDE.md §5), while still firing at least one checkpoint.
    #[test]
    fn debug_hook_is_bound_neutral() {
        // Pinned to the pre-graduation defaults (batched search, no HiGHS root): this
        // test's subject and measured counts belong to that configuration.
        crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(true));

        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Counter(AtomicUsize);
        impl MilpDebugHook for Counter {
            fn checkpoint(&self, _s: &MilpDebugState<'_>) -> MilpDebugControl {
                self.0.fetch_add(1, Ordering::Relaxed);
                MilpDebugControl::Continue
            }
        }

        // A knapsack big enough to branch (multiple nodes, an incumbent event).
        let a = [5.0, 3.0, 2.0, 4.0, 3.0, 5.0, 1.0];
        let c = [-8.0, -5.0, -3.0, -6.0, -4.0, -7.0, 0.0];
        let l = [0.0; 7];
        let u = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 7,
            c: &c,
            l: &l,
            u: &u,
        };
        let base = solve_milp(&lp, &[10.0], 0.0, &opts(6, vec![0, 1, 2, 3, 4, 5]));

        let hook = Counter(AtomicUsize::new(0));
        let hooked = solve_milp_hooked(
            SparseCols::from_dense(&a, 1, 7),
            1,
            7,
            &c,
            &l,
            &u,
            &[10.0],
            0.0,
            &opts(6, vec![0, 1, 2, 3, 4, 5]),
            Some(&hook),
        );

        assert_eq!(base.status, hooked.status);
        assert_eq!(base.nodes, hooked.nodes, "node count drifted with hook");
        assert!(
            (base.obj - hooked.obj).abs() < 1e-12,
            "obj drifted with hook"
        );
        assert!(
            hook.0.load(Ordering::Relaxed) > 0,
            "hook never fired — checkpoints not wired"
        );
    }

    #[test]
    fn general_integer_optimum() {
        // min -x0 - x1 s.t. x0 + x1 + s = 3 (s≥0), 0≤x≤2 integer.
        // Optimum x0=2,x1=1 (or 1,2) → -3.
        let a = [1.0, 1.0, 1.0];
        let c = [-1.0, -1.0, 0.0];
        let l = [0.0, 0.0, 0.0];
        let u = [2.0, 2.0, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 3,
            c: &c,
            l: &l,
            u: &u,
        };
        let r = solve_milp(&lp, &[3.0], 0.0, &opts(2, vec![0, 1]));
        assert_eq!(r.status, MilpStatus::Optimal);
        assert!((r.obj - (-3.0)).abs() < 1e-6, "obj {}", r.obj);
    }

    #[test]
    fn issue_1287_fractional_integer_bounds_are_rounded() {
        // min -x0 s.t. 0 <= x0 <= 1.5, x0 integer; the bound 1.5 is not integral.
        // The optimum is x0 = 1 (objective -1); x0 = 1.5 is not integer.
        // Once with no rows, once with a slack row that never binds.
        for m in [0usize, 1] {
            let a: Vec<f64> = if m == 0 { vec![] } else { vec![1.0, 1.0] };
            let n = 1 + m;
            let c: Vec<f64> = (0..n).map(|j| if j == 0 { -1.0 } else { 0.0 }).collect();
            let l = vec![0.0; n];
            let u: Vec<f64> = (0..n).map(|j| if j == 0 { 1.5 } else { INF }).collect();
            let lp = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u,
            };
            let b: Vec<f64> = vec![5.0; m];
            let r = solve_milp(&lp, &b, 0.0, &opts(1, vec![0]));
            assert_eq!(r.status, MilpStatus::Optimal, "m={m}");
            assert!((r.x[0] - 1.0).abs() < 1e-9, "m={m}: x0 = {}", r.x[0]);
            assert!((r.obj + 1.0).abs() < 1e-9, "m={m}: obj = {}", r.obj);
        }
    }

    #[test]
    fn issue_1287_integer_bounds_without_an_integer_are_infeasible() {
        // x0 integer in [0.2, 0.8]: no integer lies in the box.
        let a = [1.0, 1.0];
        let c = [1.0, 0.0];
        let l = [0.2, 0.0];
        let u = [0.8, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 2,
            c: &c,
            l: &l,
            u: &u,
        };
        let r = solve_milp(&lp, &[5.0], 0.0, &opts(1, vec![0]));
        assert_eq!(r.status, MilpStatus::Infeasible, "x = {:?}", r.x);
    }

    #[test]
    fn infeasible_milp() {
        // x0 + s = 1 (s≥0), x0 ∈ [2,5] integer → x0≥2 but ≤1 → infeasible.
        let a = [1.0, 1.0];
        let c = [1.0, 0.0];
        let l = [2.0, 0.0];
        let u = [5.0, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 2,
            c: &c,
            l: &l,
            u: &u,
        };
        let r = solve_milp(&lp, &[1.0], 0.0, &opts(1, vec![0]));
        assert_eq!(r.status, MilpStatus::Infeasible);
    }

    // ---- C-2: deadline that orphans a deferred node must NOT report Infeasible ----
    //
    // These drive the terminal-status logic (`decide_status`) directly, which is
    // where the false certificate lived: when the last batch fathoms rigorously
    // and no incumbent exists, a deferred (un-solved) node has been popped off the
    // heap and left `Evaluated`, so the tree reads `is_finished() == true`. The
    // pre-fix code returned `Infeasible` unconditionally on that branch — a false
    // "infeasible" on a time-limit termination whose orphaned subtree may contain
    // the optimum. The fix gates `Infeasible` on `!search_incomplete`.

    #[test]
    fn c2_deferred_node_orphaned_by_deadline_is_not_infeasible() {
        // Empty tree, no incumbent, but a node was deferred un-solved: the search
        // was cut short by the deadline, so the honest status is a limit status,
        // NEVER Infeasible. This is the exact scenario the C-2 card describes.
        let status = decide_status(
            /*unbounded=*/ false, /*has_inc=*/ false,
            /*tree_finished=*/ true, // open_count()==0 because the orphan is Evaluated
            /*search_incomplete=*/ true, // a node was deferred un-solved
            /*tree_unresolved=*/ false, /*gap_closed=*/ false,
            /*gap_certified=*/ false, // gap is correctly decertified on defer
            /*node_limit_hit=*/ false,
        );
        assert_ne!(
            status,
            MilpStatus::Infeasible,
            "deferred-node orphaning must not yield a false Infeasible certificate"
        );
        assert_eq!(status, MilpStatus::NodeLimit);
    }

    #[test]
    fn c2_genuine_infeasible_still_reported_when_search_complete() {
        // Rigorous empty-tree proof: every node fathomed, nothing deferred. The
        // Infeasible certificate must survive the fix — do not weaken it.
        let status = decide_status(
            /*unbounded=*/ false, /*has_inc=*/ false, /*tree_finished=*/ true,
            /*search_incomplete=*/ false, // no node was ever dropped un-solved
            /*tree_unresolved=*/ false, // every removal was proof-backed
            /*gap_closed=*/ false, /*gap_certified=*/ true,
            /*node_limit_hit=*/ false,
        );
        assert_eq!(
            status,
            MilpStatus::Infeasible,
            "a rigorously drained empty tree must still certify Infeasible"
        );
    }

    #[test]
    fn c2_end_to_end_genuine_infeasible_unaffected() {
        // The full-driver infeasible path (no deferral) is unchanged: x0 ∈ [2,5]
        // integer with x0 ≤ 1 is genuinely infeasible and no deadline is set, so
        // `search_incomplete` stays false and the status is Infeasible.
        let a = [1.0, 1.0];
        let c = [1.0, 0.0];
        let l = [2.0, 0.0];
        let u = [5.0, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 2,
            c: &c,
            l: &l,
            u: &u,
        };
        let r = solve_milp(&lp, &[1.0], 0.0, &opts(1, vec![0]));
        assert_eq!(r.status, MilpStatus::Infeasible);
    }

    #[test]
    fn c2_deferred_with_incumbent_reports_feasible_not_infeasible() {
        // Orthogonal guard: a deferred node with an incumbent present is a
        // time-limited feasible solve, not Infeasible (that branch never touched
        // `has_inc==true`, but pin it so a future refactor can't regress it).
        let status = decide_status(
            /*unbounded=*/ false, /*has_inc=*/ true, /*tree_finished=*/ false,
            /*search_incomplete=*/ true, /*tree_unresolved=*/ false,
            /*gap_closed=*/ false, /*gap_certified=*/ false,
            /*node_limit_hit=*/ false,
        );
        assert_eq!(status, MilpStatus::Feasible);
    }

    // ---- #598 (B1-FIX): certification semantics of decide_status ----

    #[test]
    fn b1_gap_closed_certifies_optimal_without_tree_finished() {
        // The certification criterion is the CLOSED FRONTIER GAP (which folds in
        // every valid inherited bound and the unresolved floor), not tree
        // exhaustion: a search that closed the gap mid-tree — even one whose
        // node LPs failed along the way, since those nodes stay soundly
        // accounted (parent-bound floor + branch / unresolved_floor) — is a
        // rigorous optimum.
        let status = decide_status(
            /*unbounded=*/ false, /*has_inc=*/ true, /*tree_finished=*/ false,
            /*search_incomplete=*/ false, /*tree_unresolved=*/ false,
            /*gap_closed=*/ true, /*gap_certified=*/ true,
            /*node_limit_hit=*/ false,
        );
        assert_eq!(status, MilpStatus::Optimal);
    }

    #[test]
    fn b1_finished_tree_with_open_gap_is_feasible_not_optimal() {
        // A drained tree whose gap did NOT close (an unresolved-floor fathom
        // kept the honest bound below the incumbent) must exit Feasible. The
        // pre-fix `(tree_finished || gap_closed)` disjunct would have stamped
        // this Optimal — a false certificate.
        let status = decide_status(
            /*unbounded=*/ false, /*has_inc=*/ true, /*tree_finished=*/ true,
            /*search_incomplete=*/ false, /*tree_unresolved=*/ true,
            /*gap_closed=*/ false, /*gap_certified=*/ true,
            /*node_limit_hit=*/ false,
        );
        assert_eq!(status, MilpStatus::Feasible);
    }

    #[test]
    fn b1_unresolved_fathom_blocks_false_infeasible() {
        // No incumbent and the tree drained, but a subtree was removed without
        // proof (failed relaxation, nothing left to branch): the empty tree is
        // NOT an emptiness proof — a limit status, never Infeasible.
        let status = decide_status(
            /*unbounded=*/ false, /*has_inc=*/ false, /*tree_finished=*/ true,
            /*search_incomplete=*/ false, /*tree_unresolved=*/ true,
            /*gap_closed=*/ false, /*gap_certified=*/ true,
            /*node_limit_hit=*/ false,
        );
        assert_ne!(status, MilpStatus::Infeasible);
        assert_eq!(status, MilpStatus::NodeLimit);
    }

    #[test]
    fn root_cuts_reduce_nodes() {
        // Symmetric knapsack 5Σx + s = 9, x binary, min -16Σx. Optimum -16
        // (one item). The fractional root [0.45]^4 yields a GMI cut Σx ≤ 1.
        let a = [5.0, 5.0, 5.0, 5.0, 1.0];
        let c = [-16.0, -16.0, -16.0, -16.0, 0.0];
        let l = [0.0; 5];
        let u = [1.0, 1.0, 1.0, 1.0, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 5,
            c: &c,
            l: &l,
            u: &u,
        };
        let mut o_cut = opts(4, vec![0, 1, 2, 3]);
        o_cut.root_cuts = 16;
        let mut o_no = opts(4, vec![0, 1, 2, 3]);
        o_no.root_cuts = 0;
        let r_cut = solve_milp(&lp, &[9.0], 0.0, &o_cut);
        let r_no = solve_milp(&lp, &[9.0], 0.0, &o_no);
        assert_eq!(r_cut.status, MilpStatus::Optimal);
        assert_eq!(r_no.status, MilpStatus::Optimal);
        assert!((r_cut.obj - (-16.0)).abs() < 1e-6 && (r_no.obj - (-16.0)).abs() < 1e-6);
        assert!(
            r_cut.nodes <= r_no.nodes,
            "cuts {} vs no-cuts {}",
            r_cut.nodes,
            r_no.nodes
        );
    }

    #[test]
    fn root_cut_rounds_reoptimize_warm_instead_of_cold_solving() {
        // The root cut loop kept each round's optimal basis for the post-loop root
        // node but never fed it back into the NEXT round, so every round re-derived
        // the augmented LP with a cold primal phase-1. Measured on the rsyn0840m OA
        // master at `root_cuts=500, cut_rounds=15`: 14 cold root solves = 23.1 s of
        // the 24.2 s cut loop, 16127 phase-1 pivots, and the enclosing solve could
        // never close the gap. Warm-starting the rounds makes real cut budgets
        // affordable (same instance: 22559 nodes to a certified optimum).
        //
        // The invariant: however many rounds run, only the FIRST derives its basis
        // from scratch; every later round re-optimizes from the previous round's
        // optimum, which `RootCutWarmReopt` records.
        //
        // `RootCutRounds` is asserted `>= 3` so the check cannot pass vacuously on a
        // fixture that happens to finish in one round (CLAUDE.md §6) -- with a single
        // round `EntryCols == 1` holds with or without the fix.
        let _g = crate::profile::test_guard();
        // 3 knapsack rows over 8 binaries with coefficients chosen so the LP
        // relaxation stays fractional across several GMI rounds.
        // 8 binaries + one explicit surplus slack per row (`Σ a·x + s = b`, the
        // standard form this driver's `LpView` takes).
        let n = 11;
        let a = vec![
            7.0, 5.0, 4.0, 3.0, 9.0, 6.0, 5.0, 4.0, 1.0, 0.0, 0.0, //
            3.0, 8.0, 6.0, 7.0, 4.0, 5.0, 9.0, 3.0, 0.0, 1.0, 0.0, //
            6.0, 4.0, 9.0, 5.0, 3.0, 8.0, 4.0, 7.0, 0.0, 0.0, 1.0,
        ];
        let c = vec![
            -9.0, -7.0, -8.0, -6.0, -10.0, -8.0, -7.0, -6.0, 0.0, 0.0, 0.0,
        ];
        let l = vec![0.0; n];
        let mut u = vec![1.0; n];
        u[8] = INF;
        u[9] = INF;
        u[10] = INF;
        let lp = LpView {
            a: &a,
            m: 3,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let b = [15.0, 17.0, 16.0];
        let mut o = opts(8, (0..8).collect());
        // The sub-MIP heuristic's nested driver call runs its own root cut loop
        // (first round cold), which this outer-loop counter invariant cannot see past.
        o.heuristics = false;
        o.root_cuts = 200;
        o.cut_rounds = 12;
        o.cut_select = true;
        o.gmi_cuts = true;

        // Reference optimum from the same driver with cuts switched off entirely:
        // the cut loop may never move the certified objective.
        let mut o_ref = opts(8, (0..8).collect());
        o_ref.root_cuts = 0;
        let r_ref = solve_milp(&lp, &b, 0.0, &o_ref);
        assert_eq!(r_ref.status, MilpStatus::Optimal);

        // `set_enabled(true)` raises the test override, which keeps both halves of
        // the driver's `profile::begin_solve()` -- the env re-arm and the per-solve
        // counter reset -- from touching this measurement, on this thread or a
        // sibling's. Setting `DISCOPT_PROFILE` process-wide from a threaded test
        // (the old way here) armed every concurrent solve as well.
        crate::profile::set_enabled(true);
        crate::profile::reset();
        let r = solve_milp(&lp, &b, 0.0, &o);
        let rounds = crate::profile::counter(crate::profile::Ctr::RootCutRounds);
        let warm_reopt = crate::profile::counter(crate::profile::Ctr::RootCutWarmReopt);
        crate::profile::set_enabled(false);
        assert_eq!(r.status, MilpStatus::Optimal);
        assert!(
            (r.obj - r_ref.obj).abs() < 1e-6,
            "cut loop moved the optimum: {} vs {}",
            r.obj,
            r_ref.obj
        );
        assert!(
            rounds >= 3,
            "fixture ran only {rounds} cut round(s); the cold-solve check would be vacuous"
        );
        assert_eq!(
            warm_reopt,
            rounds - 1,
            "{rounds} cut rounds but only {warm_reopt} warm re-optimizes; every round \
             after the first must start from the previous round's optimal basis"
        );
    }

    #[test]
    fn presolve_matches_no_presolve() {
        // Pinned to the pre-graduation defaults (batched search, no HiGHS root): this
        // test's subject and measured counts belong to that configuration.
        crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(true));

        // Equality-constrained MILP where FBBT actually fires:
        //   min -x0 - 2x1 - x2  s.t.  x0 + x1 + x2 = 3,  2x1 + x2 + s = 4,
        //   x∈[0,3] integer, s≥0. Presolve must not change the optimum.
        let a = [1.0, 1.0, 1.0, 0.0, 0.0, 2.0, 1.0, 1.0];
        let c = [-1.0, -2.0, -1.0, 0.0];
        let l = [0.0, 0.0, 0.0, 0.0];
        let u = [3.0, 3.0, 3.0, INF];
        let lp = LpView {
            a: &a,
            m: 2,
            n: 4,
            c: &c,
            l: &l,
            u: &u,
        };
        let mut on = opts(3, vec![0, 1, 2]);
        on.presolve = true;
        let mut off = opts(3, vec![0, 1, 2]);
        off.presolve = false;
        let r_on = solve_milp(&lp, &[3.0, 4.0], 0.0, &on);
        let r_off = solve_milp(&lp, &[3.0, 4.0], 0.0, &off);
        assert_eq!(r_on.status, MilpStatus::Optimal);
        assert_eq!(r_off.status, MilpStatus::Optimal);
        assert!(
            (r_on.obj - r_off.obj).abs() < 1e-6,
            "presolve {} vs no-presolve {}",
            r_on.obj,
            r_off.obj
        );
        // Tightening should not increase node count.
        assert!(
            r_on.nodes <= r_off.nodes,
            "{} vs {}",
            r_on.nodes,
            r_off.nodes
        );
    }

    #[test]
    fn obj_const_applied() {
        // Same knapsack but with obj_const 100 → optimum -10 + 100 = 90.
        let a = [5.0, 5.0, 5.0, 5.0, 1.0];
        let c = [-10.0, -9.0, -8.0, -1.0, 0.0];
        let l = [0.0; 5];
        let u = [1.0, 1.0, 1.0, 1.0, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 5,
            c: &c,
            l: &l,
            u: &u,
        };
        let r = solve_milp(&lp, &[9.0], 100.0, &opts(4, vec![0, 1, 2, 3]));
        assert_eq!(r.status, MilpStatus::Optimal);
        assert!((r.obj - 90.0).abs() < 1e-6, "obj {}", r.obj);
    }

    // --- C-14: Farkas verification before an infeasible fathom ---------------

    /// A genuinely infeasible LP's exported dual ray verifies, so the node is
    /// (soundly) fathomable. `x0 + s = 1`, `s∈[0,∞)`, `x0∈[2,∞)` ⇒ `x0≥2` yet
    /// `x0≤1` — empty.
    #[test]
    fn c14_valid_farkas_ray_certifies_emptiness() {
        let a = [1.0, 1.0];
        let b = [1.0];
        let c = [0.0, 0.0];
        let l = [2.0, 0.0];
        let u = [INF, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 2,
            c: &c,
            l: &l,
            u: &u,
        };
        let r = solve_lp(&lp, &b, &SimplexOptions::default());
        assert_eq!(r.status, LpStatus::Infeasible);
        assert!(
            verify_farkas_infeasible(&r.dual, &a, &b, &l, &u, 1, 2),
            "a real infeasible LP's ray must verify (else we would refuse a valid fathom)"
        );
    }

    /// The C-14 defect class: a node the simplex *labels* Infeasible but whose
    /// exported ray does NOT certify emptiness (here a corrupted/zeroed ray) must
    /// be refused — `verify_farkas_infeasible` returns false so the caller keeps
    /// the node instead of fathoming a region that may hold the optimum.
    #[test]
    fn c14_non_certifying_ray_is_refused() {
        let a = [1.0, 1.0];
        let b = [1.0];
        let l = [2.0, 0.0];
        let u = [INF, INF];
        // Zero ray: g0 ≡ 0, no certificate ⇒ must not fathom.
        assert!(
            !verify_farkas_infeasible(&[0.0], &a, &b, &l, &u, 1, 2),
            "a zero ray certifies nothing; the node must not be fathomed"
        );
        // Empty certificate (nothing exported) ⇒ must not fathom.
        assert!(
            !verify_farkas_infeasible(&[], &a, &b, &l, &u, 1, 2),
            "an absent ray must never license a fathom"
        );
        // A ray that only *grazes* zero (g0 = 0 exactly) must not clear the
        // magnitude-scaled margin: box {x0∈[0,1], s=... } here is actually
        // feasible, and no free-sign y makes g0 strictly positive.
        let a2 = [1.0, 1.0];
        let b2 = [1.0];
        let l2 = [0.0, 0.0];
        let u2 = [1.0, INF];
        assert!(
            !verify_farkas_infeasible(&[1.0], &a2, &b2, &l2, &u2, 1, 2),
            "a feasible box must not be certified empty by any ray"
        );
    }

    /// #1066 regression. The driver verifies the node's Farkas ray against the
    /// *scaled* batch CSC (`ctx.csc`, `ctx.sb`, scaled node bounds), so `sol.dual`
    /// must stay in solve-space coordinates all the way to that arm. An earlier cut
    /// of the reduced-cost-fixing change unscaled `sol.dual` in place right after
    /// the node solve; the ray then no longer matched the matrix it was checked
    /// against, every verification failed, and provably empty nodes stopped being
    /// fathomed — sound (the bound only ever got weaker) but ruinous, turning a
    /// one-node refutation into a full branch-out. Pinned here on node count.
    ///
    /// The model is LP-infeasible but not row-wise infeasible (`x0 + x1 >= 1.5` and
    /// `x0 + x1 <= 0.5` with `x0, x1` binary), with presolve and node propagation
    /// off so nothing but the LP's own certificate can refute it, and a 1e8 value
    /// range so `Scaling::from_sparse` actually returns `Some` — asserted in the
    /// fixture, because without it the scaled path is never entered and the test
    /// proves nothing.
    #[test]
    fn rc_fix_dual_unscale_does_not_break_the_node_farkas_fathom() {
        // The two refuting rows carry deliberately non-unit magnitudes (2^-10 and
        // 2^10) so equilibration gives them non-unit ROW factors — without that the
        // scaled and unscaled rays coincide on exactly the rows the certificate
        // uses and the coupling under test is invisible. A third, harmless row adds
        // the 1e8 entry that pushes the dynamic range past `SCALE_TRIGGER` (1e6).
        let k0 = 2f64.powi(-10);
        let k1 = 2f64.powi(10);
        let a = [
            k0, k0, 0.0, -k0, 0.0, 0.0, // x0 + x1 - s0 = 1.5  (x0 + x1 >= 1.5)
            k1, k1, 0.0, 0.0, k1, 0.0, // x0 + x1 + s1 = 0.5  (x0 + x1 <= 0.5)
            0.0, 0.0, 1e8, 0.0, 0.0, 1.0, // 1e8·x2 + s2 = 1e8    (feasible; sets the range)
        ];
        let b = [1.5 * k0, 0.5 * k1, 1e8];
        let c = [0.0; 6];
        let l = [0.0; 6];
        let u = [1.0, 1.0, 1.0, INF, INF, INF];
        assert!(
            Scaling::from_sparse(&SparseCols::from_dense(&a, 3, 6), 3, 6).is_some(),
            "fixture must actually trigger equilibration or the scaled path is untested"
        );
        let lp = LpView {
            a: &a,
            m: 3,
            n: 6,
            c: &c,
            l: &l,
            u: &u,
        };
        let o = MilpOptions {
            n_struct: 3,
            integer_cols: vec![0, 1, 2],
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_work: None,
            max_nodes: 5_000,
            max_open_nodes: None,
            time_limit_s: None,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            rel_gap_max_abs: false,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            sym_dynamic: None,
            sym_orbital: None,
            sym_orbitopal: None,
            extend_no_incumbent_s: None,
            gap_tol: 1e-9,
            abs_gap_tol: None,
            root_cuts: 0,
            cut_rounds: 1,
            gmi_cuts: false,
            cmir_cuts: false,
            cut_select: false,
            node_cuts: false,
            max_pool_cuts: 0,
            heuristics: false,
            presolve: false,
            node_propagation: false,
            strong_branch: false,
            reduced_cost_fixing: true,
            sb_max_cands: 0,
            sb_node_budget: 0,
            initial_incumbent: None,
            node_hook_rounds: 0,
            node_hook_cut_cap: 0,
            root_cut_time_s: None,
            root_cut_noinc_time_s: None,
            relaxable_rows: None,
            batched_search: false,
            root_cut_prune: true,
            simplex: SimplexOptions::default(),
        };
        let r = solve_milp(&lp, &b, 0.0, &o);
        assert_eq!(
            r.status,
            MilpStatus::Infeasible,
            "status (nodes {})",
            r.nodes
        );
        assert_eq!(
            r.nodes, 1,
            "the ROOT ray must refute the model outright; branching at all means the \
             scaled certificate was checked in the wrong coordinates"
        );
    }

    /// Scale-invariance of the certificate: an infeasible LP whose exported ray
    /// verifies still verifies after both A/b and the ray are equilibrated by an
    /// arbitrary positive row factor — the property the fathom relies on to check
    /// in scaled solve-space. (`g0(R·ŷ)` over `Â=RA`, `b̂=Rb` equals `g0(y)`.)
    #[test]
    fn c14_certificate_is_scale_invariant() {
        let a = [1.0, 1.0];
        let b = [1.0];
        let c = [0.0, 0.0];
        let l = [2.0, 0.0];
        let u = [INF, INF];
        let lp = LpView {
            a: &a,
            m: 1,
            n: 2,
            c: &c,
            l: &l,
            u: &u,
        };
        let r = solve_lp(&lp, &b, &SimplexOptions::default());
        assert_eq!(r.status, LpStatus::Infeasible);
        // Equilibrate row 0 by 8 (a power of two, as real equilibration snaps to);
        // the scaled ray is ŷ = y / 8, and g0 is invariant, so it still verifies.
        let s = 8.0;
        let a_s = [a[0] * s, a[1] * s];
        let b_s = [b[0] * s];
        let y_s: Vec<f64> = r.dual.iter().map(|v| v / s).collect();
        assert!(
            verify_farkas_infeasible(&y_s, &a_s, &b_s, &l, &u, 1, 2),
            "the safe-bound certificate must be invariant under row equilibration"
        );
    }

    /// Noise robustness (the AMP-relaxation regression that surfaced during the
    /// fix): a warm-simplex ray carries rounding noise, so an infinite-bounded
    /// column with a *noise-level* reduced cost must NOT push `g0` to `−∞` and
    /// reject an otherwise-valid certificate. Here `x0 + s = 1`, `x0∈[2,∞)`,
    /// `s∈[0,∞)` is infeasible; the clean ray is `y=[-1]` (g0 = -1·1 + min over
    /// x0≥2 of (1)·x0 = -1 + 2 = 1 > 0). Perturb `A` on the *infinite* slack column
    /// so `(Aᵀy)` there is a tiny nonzero — the tolerance must absorb it.
    #[test]
    fn c14_infinite_column_noise_does_not_reject_valid_ray() {
        // Ray y=[-1]; column 1 (slack, u=∞) has a[1]=1 → (Aᵀy)_1 = -1, rc=+1 with
        // l=0 contributes 0; column 0 (x0, l=2) rc from a[0]: use the real solve.
        let a = [1.0, 1.0];
        let b = [1.0];
        let l = [2.0, 0.0];
        let u = [INF, INF];
        // A hand-built clean ray for this system: y = [-1].
        let y = [-1.0];
        assert!(
            verify_farkas_infeasible(&y, &a, &b, &l, &u, 1, 2),
            "clean ray must certify the infeasible box"
        );
        // Now perturb the *infinite-bounded* slack column by noise 1e-10: with the
        // ray-scaled rc tolerance, g0 is unchanged and the ray still certifies.
        let a_noisy = [1.0, 1.0 + 1e-10];
        assert!(
            verify_farkas_infeasible(&y, &a_noisy, &b, &l, &u, 1, 2),
            "noise-level reduced cost on an ∞-bounded column must not reject the ray"
        );
    }
}

/// T0 (docs/dev/sparse-milp-plan.md): differential harness for the sparse-MILP
/// conversion. A fixed panel of small MILPs solved through the reference dense
/// [`solve_milp`]. Today it pins the dense results and their determinism; at T1 the
/// CSC entry point plugs into [`Case::solve_csc`] and [`assert_same`] gates it
/// bit-identical to the dense path (same status / obj / bound / node count) — the
/// invariant that keeps the representation change from perturbing any dual bound.
#[cfg(test)]
pub(crate) mod sparse_milp_diff {
    use super::*;
    use crate::lp::simplex::sparse::SparseCols;

    /// One MILP in the panel. Owns its data so the borrowing [`LpView`] can be
    /// rebuilt per solve.
    pub(crate) struct Case {
        pub(crate) name: &'static str,
        pub(crate) a: Vec<f64>, // row-major, m*n
        pub(crate) m: usize,
        pub(crate) n: usize,
        pub(crate) c: Vec<f64>,
        pub(crate) l: Vec<f64>,
        pub(crate) u: Vec<f64>,
        pub(crate) b: Vec<f64>,
        pub(crate) ns: usize,
        pub(crate) int_cols: Vec<usize>,
    }

    impl Case {
        pub(crate) fn opts(&self) -> MilpOptions {
            MilpOptions {
                n_struct: self.ns,
                integer_cols: self.int_cols.clone(),
                implied_int_cols: Vec::new(),
                max_stall_nodes: 0,
                max_leaves: 0,
                max_work: None,
                max_nodes: 100_000,
                max_open_nodes: None,
                time_limit_s: None,
                stall_time_s: None,
                selection: SelectionStrategy::BestFirst,
                branch_rule: crate::bnb::branching::BranchRule::Reliability,
                rel_gap_max_abs: false,
                bound_hook: None,
                bound_hook_every: 1,
                orbitopes: None,
                sym_dynamic: None,
                sym_orbital: None,
                sym_orbitopal: None,
                extend_no_incumbent_s: None,
                gap_tol: 1e-9,
                abs_gap_tol: None,
                root_cuts: 16,
                cut_rounds: 3,
                gmi_cuts: true,
                cmir_cuts: false,
                cut_select: true,
                node_cuts: true,
                max_pool_cuts: 500,
                heuristics: true,
                presolve: true,
                strong_branch: true,
                node_propagation: true,
                reduced_cost_fixing: true,
                sb_max_cands: 8,
                sb_node_budget: 1024,
                initial_incumbent: None,
                node_hook_rounds: 0,
                node_hook_cut_cap: 0,
                root_cut_time_s: None,
                root_cut_noinc_time_s: None,
                relaxable_rows: None,
                batched_search: false,
                root_cut_prune: true,
                simplex: SimplexOptions::default(),
            }
        }

        pub(crate) fn dense_view(&self) -> LpView<'_> {
            LpView {
                a: &self.a,
                m: self.m,
                n: self.n,
                c: &self.c,
                l: &self.l,
                u: &self.u,
            }
        }

        /// Reference solve through the dense driver.
        fn solve_dense(&self) -> MilpResult {
            solve_milp(&self.dense_view(), &self.b, 0.0, &self.opts())
        }

        /// CSC view of this instance's matrix, fed to the CSC driver entry.
        fn csc(&self) -> SparseCols {
            SparseCols::from_dense(&self.a, self.m, self.n)
        }

        /// Solve through the T1 CSC entry point [`solve_milp_csc`].
        fn solve_csc(&self) -> MilpResult {
            let sp = self.csc();
            solve_milp_csc(
                &sp,
                self.m,
                self.n,
                &self.c,
                &self.l,
                &self.u,
                &self.b,
                0.0,
                &self.opts(),
            )
        }
    }

    /// Panel: pure-LP, small binary knapsack, general integer, infeasible,
    /// unbounded, and a cuts-firing knapsack (branches + fires GMI cuts).
    pub(crate) fn panel() -> Vec<Case> {
        vec![
            // pure LP: min -x0 s.t. x0 + s = 1, x0 in [0,1] continuous -> -1.
            Case {
                name: "pure_lp",
                a: vec![1.0, 1.0],
                m: 1,
                n: 2,
                c: vec![-1.0, 0.0],
                l: vec![0.0, 0.0],
                u: vec![1.0, INF],
                b: vec![1.0],
                ns: 1,
                int_cols: vec![],
            },
            // binary knapsack: max 10x0+9x1+8x2+x3 s.t. 5*sum <= 9, binary -> -10.
            Case {
                name: "binary_knapsack",
                a: vec![5.0, 5.0, 5.0, 5.0, 1.0],
                m: 1,
                n: 5,
                c: vec![-10.0, -9.0, -8.0, -1.0, 0.0],
                l: vec![0.0; 5],
                u: vec![1.0, 1.0, 1.0, 1.0, INF],
                b: vec![9.0],
                ns: 4,
                int_cols: vec![0, 1, 2, 3],
            },
            // general integer: min -x0-x1 s.t. x0+x1+s=3, x in [0,2] int -> -3.
            Case {
                name: "general_integer",
                a: vec![1.0, 1.0, 1.0],
                m: 1,
                n: 3,
                c: vec![-1.0, -1.0, 0.0],
                l: vec![0.0, 0.0, 0.0],
                u: vec![2.0, 2.0, INF],
                b: vec![3.0],
                ns: 2,
                int_cols: vec![0, 1],
            },
            // infeasible: x0 + s = 1, x0 in [2,5] int -> infeasible.
            Case {
                name: "infeasible",
                a: vec![1.0, 1.0],
                m: 1,
                n: 2,
                c: vec![1.0, 0.0],
                l: vec![2.0, 0.0],
                u: vec![5.0, INF],
                b: vec![1.0],
                ns: 1,
                int_cols: vec![0],
            },
            // unbounded: min -x0 s.t. 0*x0 + s = 1, x0 in [0,INF) -> unbounded.
            Case {
                name: "unbounded",
                a: vec![0.0, 1.0],
                m: 1,
                n: 2,
                c: vec![-1.0, 0.0],
                l: vec![0.0, 0.0],
                u: vec![INF, INF],
                b: vec![1.0],
                ns: 1,
                int_cols: vec![0],
            },
            // cuts-firing knapsack: 6 binaries, branches and fires GMI cuts.
            Case {
                name: "cuts_firing_knapsack",
                a: vec![5.0, 3.0, 2.0, 4.0, 3.0, 5.0, 1.0],
                m: 1,
                n: 7,
                c: vec![-8.0, -5.0, -3.0, -6.0, -4.0, -7.0, 0.0],
                l: vec![0.0; 7],
                u: vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, INF],
                b: vec![10.0],
                ns: 6,
                int_cols: vec![0, 1, 2, 3, 4, 5],
            },
        ]
    }

    /// Bit-identical gate used by the dense-vs-dense determinism check now and by
    /// the dense-vs-CSC check at T1. Status and node count must match exactly;
    /// obj/bound match to a tight tolerance (finite cases only).
    fn assert_same(name: &str, a: &MilpResult, b: &MilpResult) {
        assert_eq!(a.status, b.status, "{name}: status drift");
        assert_eq!(a.nodes, b.nodes, "{name}: node-count drift");
        if a.obj.is_finite() && b.obj.is_finite() {
            assert!(
                (a.obj - b.obj).abs() < 1e-9,
                "{name}: obj drift {} {}",
                a.obj,
                b.obj
            );
        }
        if a.bound.is_finite() && b.bound.is_finite() {
            assert!(
                (a.bound - b.bound).abs() < 1e-9,
                "{name}: bound drift {} {}",
                a.bound,
                b.bound
            );
        }
    }

    /// An unbounded MILP holding a feasible point must still be `Unbounded`, with
    /// no point and `obj = inf`: seeded through the caller's `initial_incumbent`
    /// (independent of the pre-root heuristics) and through the heuristics. Before
    /// the fix the HiGHS search took over the root's unbounded evaluation, closed
    /// the gap against the seed and returned `Optimal 0`.
    #[test]
    fn unbounded_milp_with_a_feasible_seed_is_still_unbounded() {
        let mut checked = 0;
        for case in panel() {
            if case.name != "unbounded" {
                continue;
            }
            let mut o = case.opts();
            o.initial_incumbent = Some(vec![0.0]);
            let seeded = solve_milp(&case.dense_view(), &case.b, 0.0, &o);
            let plain = case.solve_dense();
            for (label, r) in [("seeded", &seeded), ("heuristics", &plain)] {
                assert_eq!(r.status, MilpStatus::Unbounded, "{label}");
                assert_eq!(r.obj, f64::INFINITY, "{label}: obj");
                checked += 1;
            }
        }
        assert_eq!(checked, 2);
    }

    #[test]
    fn dense_panel_reference_values() {
        for case in panel() {
            let r = case.solve_dense();
            match case.name {
                "pure_lp" => {
                    assert_eq!(r.status, MilpStatus::Optimal, "pure_lp");
                    assert!((r.obj - (-1.0)).abs() < 1e-6, "pure_lp obj {}", r.obj);
                }
                "binary_knapsack" => {
                    assert_eq!(r.status, MilpStatus::Optimal, "binary_knapsack");
                    assert!((r.obj - (-10.0)).abs() < 1e-6, "knapsack obj {}", r.obj);
                }
                "general_integer" => {
                    assert_eq!(r.status, MilpStatus::Optimal, "general_integer");
                    assert!((r.obj - (-3.0)).abs() < 1e-6, "genint obj {}", r.obj);
                }
                "infeasible" => assert_eq!(r.status, MilpStatus::Infeasible, "infeasible"),
                "unbounded" => assert_eq!(r.status, MilpStatus::Unbounded, "unbounded"),
                "cuts_firing_knapsack" => {
                    assert_eq!(r.status, MilpStatus::Optimal, "cuts_firing");
                    assert!(
                        r.obj.is_finite() && r.obj < 0.0,
                        "cuts_firing obj {}",
                        r.obj
                    );
                }
                other => panic!("unhandled case {other}"),
            }
        }
    }

    /// Golden lock on the CURRENT driver's per-instance solve — status, objective,
    /// bound, node count, and simplex pivot count. This is the **driver-wide**
    /// bit-identity gate for the sparse conversion: T2/T3 change the driver internals
    /// for BOTH the dense and CSC entry points, so `csc_entry_matches_dense_on_panel`
    /// (dense-vs-CSC) alone can no longer catch a regression against the *original*
    /// behavior — after conversion both sides move together. `lp_iters` is the
    /// sensitive discriminator: a different root-solve pivot path drifts it even when
    /// the B&B tree is a single node. A change to any value here is a red flag — the
    /// sparse path is a pure representation change and must reproduce these exactly.
    ///
    /// `lp_iters` was re-baselined once, for two compounding reasons, both measured
    /// on this panel with status/nodes/obj/bound bit-identical throughout:
    ///   1. `primal.rs` used to `assemble` every cold solve with a hardcoded
    ///      `iters: 0`, so the primal contributed nothing to this sum (CLAUDE.md §6).
    ///      With the honest pivot count: binary_knapsack 1 → 5, cuts_firing 1 → 8.
    ///   2. The root cut loop now warm dual re-optimizes each round from the previous
    ///      round's optimal basis instead of cold-solving the augmented LP, which is
    ///      the whole point of the change: binary_knapsack 5 → 2, cuts_firing 8 → 2.
    /// The recorded values are therefore the *real* pivot counts of the *current*
    /// engine; the old ones were an under-report of a slower path.
    #[test]
    fn driver_matches_golden() {
        // Pinned to the pre-graduation defaults (batched search, no HiGHS root): this
        // test's subject and measured counts belong to that configuration.
        crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(true));

        for case in panel() {
            let r = case.solve_dense();
            let (status, obj, bound, nodes, iters): (MilpStatus, f64, f64, usize, usize) =
                match case.name {
                    "pure_lp" => (MilpStatus::Optimal, -1.0, -1.0, 1, 0),
                    "binary_knapsack" => (MilpStatus::Optimal, -10.0, -10.0, 1, 2),
                    "general_integer" => (MilpStatus::Optimal, -3.0, -3.0, 1, 1),
                    "infeasible" => (MilpStatus::Infeasible, f64::INFINITY, f64::INFINITY, 0, 0),
                    "unbounded" => (
                        MilpStatus::Unbounded,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        1,
                        0,
                    ),
                    "cuts_firing_knapsack" => (MilpStatus::Optimal, -16.0, -16.0, 1, 2),
                    other => panic!("unhandled case {other}"),
                };
            assert_eq!(r.status, status, "{}: status", case.name);
            assert_eq!(r.nodes, nodes, "{}: nodes", case.name);
            assert_eq!(r.lp_iters, iters, "{}: lp_iters", case.name);
            if obj.is_finite() {
                assert!(
                    (r.obj - obj).abs() < 1e-9,
                    "{}: obj {} != {obj}",
                    case.name,
                    r.obj
                );
            } else {
                assert_eq!(r.obj, obj, "{}: obj", case.name);
            }
            if bound.is_finite() {
                assert!(
                    (r.bound - bound).abs() < 1e-9,
                    "{}: bound {} != {bound}",
                    case.name,
                    r.bound
                );
            } else {
                assert_eq!(r.bound, bound, "{}: bound", case.name);
            }
        }
    }

    /// T3b6 branching integration golden. The panel solves at the root (nodes=1) so
    /// it never runs the per-node engine. This instance FORCES a 13-node tree
    /// (heuristics off, no root GMI) while keeping node cover separation, strong
    /// branching, and FBBT propagation ON — so `separate_cover`, `strong_branch`,
    /// and `tighten_bounds` (and their CSC ports wired in at T3b5) are exercised
    /// end-to-end. The rewire must leave status/obj/node-count/`lp_iters` EXACTLY
    /// unchanged; any drift is a per-node-engine regression the panel would miss.
    #[test]
    fn branching_golden() {
        // Pinned to the pre-graduation defaults (batched search, no HiGHS root, the
        // feral factorization): this test's subject and measured counts belong to that
        // configuration.
        crate::lp::cmir::LEGACY_DEFAULTS.with(|c| c.set(true));
        crate::lp::simplex::linsolve::pin_feral_for_this_thread();

        let a = [
            3.0, 4.0, 5.0, 2.0, 6.0, 1.0, 1.0, 0.0, //
            2.0, 3.0, 1.0, 5.0, 2.0, 4.0, 0.0, 1.0,
        ];
        let c = [-5.0, -6.0, -7.0, -4.0, -8.0, -3.0, 0.0, 0.0];
        let l = [0.0; 8];
        let u = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, INF, INF];
        let lp = LpView {
            a: &a,
            m: 2,
            n: 8,
            c: &c,
            l: &l,
            u: &u,
        };
        let o = MilpOptions {
            n_struct: 6,
            integer_cols: vec![0, 1, 2, 3, 4, 5],
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_work: None,
            max_nodes: 100_000,
            max_open_nodes: None,
            time_limit_s: None,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            rel_gap_max_abs: false,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            sym_dynamic: None,
            sym_orbital: None,
            sym_orbitopal: None,
            extend_no_incumbent_s: None,
            gap_tol: 1e-9,
            abs_gap_tol: None,
            root_cuts: 0,
            cut_rounds: 3,
            gmi_cuts: false,
            cmir_cuts: false,
            cut_select: true,
            node_cuts: true,
            max_pool_cuts: 500,
            heuristics: false,
            presolve: true,
            strong_branch: true,
            node_propagation: true,
            reduced_cost_fixing: true,
            sb_max_cands: 8,
            sb_node_budget: 1024,
            initial_incumbent: None,
            node_hook_rounds: 0,
            node_hook_cut_cap: 0,
            root_cut_time_s: None,
            root_cut_noinc_time_s: None,
            relaxable_rows: None,
            batched_search: false,
            root_cut_prune: true,
            // The recorded counts are Devex's pivot path (DSE graduated 2026-12-02).
            simplex: SimplexOptions {
                dual_dse: false,
                ..SimplexOptions::default()
            },
        };
        let r = solve_milp(&lp, &[10.0, 9.0], 0.0, &o);
        assert_eq!(r.status, MilpStatus::Optimal, "status");
        assert!((r.obj - (-16.0)).abs() < 1e-9, "obj {}", r.obj);
        // highs-parity D2 (`DISCOPT_MILP_NODE_GMI`, graduated default ON): the node-local
        // pool/GMI re-solves add pivots (39 -> 48); the tree (13 nodes) and the
        // objective are unchanged, and `=0` restores exactly 39. D2 W1
        // (`DISCOPT_MILP_CUT_LP`, default ON with node GMI): pool cuts folded into the
        // shared LP prune the tree to 11 nodes; `DISCOPT_MILP_CUT_LP=0` restores 13/48.
        let (expect_nodes, expect_iters) = match (node_gmi_enabled(), cut_lp_enabled()) {
            (false, _) => (13, 39),
            (true, false) => (13, 48),
            (true, true) => (11, GOLDEN_CUT_LP_ITERS),
        };
        assert_eq!(r.nodes, expect_nodes, "node-count drift (per-node engine)");
        assert_eq!(r.lp_iters, expect_iters, "lp_iters drift (per-node engine)");
    }

    /// Determinism: re-solving is bit-identical. This is exactly the property the
    /// CSC path must satisfy against the dense path at T1, so the harness proves the
    /// gate is meaningful (the dense driver itself is reproducible).
    /// `branching_golden` pivots with `DISCOPT_MILP_CUT_LP` (11 nodes).
    const GOLDEN_CUT_LP_ITERS: usize = 45;

    #[test]
    fn dense_panel_is_deterministic() {
        for case in panel() {
            let r1 = case.solve_dense();
            let r2 = case.solve_dense();
            assert_same(case.name, &r1, &r2);
            assert_eq!(r1.lp_iters, r2.lp_iters, "{}: lp_iters drift", case.name);
        }
    }

    /// T1 gate: the CSC entry point [`solve_milp_csc`] is bit-identical to the
    /// dense [`solve_milp`] on every panel case — same status, node count, objective,
    /// bound, and incumbent length. Any drift means the CSC path perturbed the
    /// solve, which would corrupt a dual bound (the whole point of the gate).
    #[test]
    fn csc_entry_matches_dense_on_panel() {
        for case in panel() {
            let dense = case.solve_dense();
            let csc = case.solve_csc();
            assert_same(case.name, &dense, &csc);
            assert_eq!(
                dense.x.len(),
                csc.x.len(),
                "{}: incumbent length",
                case.name
            );
            if dense.status == MilpStatus::Optimal {
                for (k, (xd, xc)) in dense.x.iter().zip(csc.x.iter()).enumerate() {
                    assert!(
                        (xd - xc).abs() < 1e-9,
                        "{}: incumbent[{k}] drift {xd} {xc}",
                        case.name
                    );
                }
            }
        }
    }

    /// T2 direct gate: [`solve_lp_root_csc`] reproduces the dense [`solve_lp_root`]
    /// pivot-for-pivot (status, objective, and **iteration count**) on both a
    /// well-conditioned LP and an ILL-conditioned one whose 1e8 dynamic range trips
    /// the `ScaledLp`/`Scaling::from_sparse` equilibration — the exact path whose
    /// dense-vs-CSC equivalence option A rests on. `iters` drift here would mean the
    /// CSC root solve takes a different pivot path and is NOT bit-identical.
    #[test]
    fn solve_lp_root_csc_matches_dense() {
        // (name, a row-major m*n, m, n, c, l, u, b)
        let cases: Vec<(
            &str,
            Vec<f64>,
            usize,
            usize,
            Vec<f64>,
            Vec<f64>,
            Vec<f64>,
            Vec<f64>,
        )> = vec![
            (
                "well_conditioned",
                vec![1.0, 1.0],
                1,
                2,
                vec![-1.0, 0.0],
                vec![0.0, 0.0],
                vec![1.0, INF],
                vec![1.0],
            ),
            (
                // 1e8*x0 + 1.0*s = 1e8, x0 in [0,1] -> x0=1, obj -1. Range 1e8 > 1e6
                // SCALE_TRIGGER, so both paths equilibrate.
                "ill_conditioned",
                vec![1e8, 1.0],
                1,
                2,
                vec![-1.0, 0.0],
                vec![0.0, 0.0],
                vec![1.0, INF],
                vec![1e8],
            ),
        ];
        let opts = SimplexOptions::default();
        for (name, a, m, n, c, l, u, b) in cases {
            let lp = LpView {
                a: &a,
                m,
                n,
                c: &c,
                l: &l,
                u: &u,
            };
            let dense = solve_lp_root(&lp, &b, &opts);
            let sp = SparseCols::from_dense(&a, m, n);
            let csc = solve_lp_root_csc(&sp, m, n, &c, &l, &u, &b, &opts);
            assert_eq!(dense.status, csc.status, "{name}: status");
            assert_eq!(dense.iters, csc.iters, "{name}: iters (pivot-path) drift");
            assert!(
                (dense.obj - csc.obj).abs() < 1e-6 * (1.0 + dense.obj.abs()),
                "{name}: obj {} vs {}",
                dense.obj,
                csc.obj
            );
        }
    }

    /// T3 gate: the CSC cut augmentation reproduces the dense `augment_with_cuts`
    /// matrix exactly — `augment_cols_with_cuts(from_dense(A))` equals `from_dense`
    /// of the dense-augmented A, nonzero-for-nonzero (same col_ptr/row_idx/vals).
    /// This is what lets T3b append cuts to the CSC and drop `a_w` without perturbing
    /// a single coefficient.
    #[test]
    fn csc_augment_matches_dense_augment() {
        use crate::lp::gomory::GomoryCut;
        // 2×3 base with a structural zero; two cuts, one carrying a zero coeff.
        let a = vec![1.0, 0.0, 2.0, 0.0, 3.0, 4.0];
        let (m, n) = (2usize, 3usize);
        let cuts = vec![
            GomoryCut {
                coeffs: vec![1.0, 0.0, -2.0],
                rhs: 1.0,
            },
            GomoryCut {
                coeffs: vec![0.0, 5.0, 0.0],
                rhs: 2.0,
            },
        ];
        // Reference: dense augment, then to CSC.
        let mut a_w = a.clone();
        let mut b = vec![0.0; m];
        let mut c = vec![0.0; n];
        let mut l = vec![0.0; n];
        let mut u = vec![INF; n];
        let mut ii = vec![false; n];
        let (mn, nn) = augment_with_cuts(
            &mut a_w, &mut b, &mut c, &mut l, &mut u, &mut ii, m, n, &cuts,
        );
        let csc_ref = SparseCols::from_dense(&a_w, mn, nn);
        // CSC augment of the CSC of A.
        let csc_test = augment_cols_with_cuts(&SparseCols::from_dense(&a, m, n), m, n, &cuts);
        assert_eq!(
            csc_ref.raw(),
            csc_test.raw(),
            "csc augment != from_dense(dense augment)"
        );
        // b/c/l/u/is_int side-effects (independent of the matrix layout) match the k
        // appended surplus rows/cols.
        assert_eq!((mn, nn), (m + cuts.len(), n + cuts.len()));
    }

    /// T3b1 gate: `farkas_safe_bound_csc`/`verify_farkas_infeasible_csc` give the
    /// identical verdict to their dense oracles across several rays.
    #[test]
    fn farkas_csc_matches_dense() {
        let a = vec![2.0, 0.0, -1.0, 0.0, 3.0, 1.0, 1.0, -2.0, 0.0]; // 3×3
        let (m, n) = (3usize, 3usize);
        let b = vec![1.0, -2.0, 0.5];
        let l = vec![0.0, 0.0, 0.0];
        let u = vec![INF, INF, INF];
        let csc = SparseCols::from_dense(&a, m, n);
        for y in [
            vec![1.0, -1.0, 2.0],
            vec![0.5, 0.5, 0.5],
            vec![-3.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0],
        ] {
            assert_eq!(
                farkas_safe_bound(&y, &a, &b, &l, &u, m, n),
                farkas_safe_bound_csc(&y, &csc, &b, &l, &u, m, n),
                "farkas verdict drift for y={y:?}"
            );
            assert_eq!(
                verify_farkas_infeasible(&y, &a, &b, &l, &u, m, n),
                verify_farkas_infeasible_csc(&y, &csc, &b, &l, &u, m, n),
            );
        }
    }

    /// T3b1 gate: `try_rounding_csc` returns the identical incumbent (or `None`) as
    /// the dense oracle across fractional/integral start points.
    #[test]
    fn try_rounding_csc_matches_dense() {
        let a = vec![1.0, 1.0, 1.0]; // 1×3: x0 + x1 + s = b
        let (ns, n_orig_rows, n_w) = (2usize, 1usize, 3usize);
        let b = vec![1.0];
        let c = vec![-1.0, -1.0, 0.0];
        let l = vec![0.0, 0.0, 0.0];
        let u = vec![1.0, 1.0, INF];
        let is_int = vec![true, true, false];
        let csc = SparseCols::from_dense(&a, n_orig_rows, n_w);
        for x in [vec![0.6, 0.3], vec![1.0, 1.0], vec![0.0, 0.0]] {
            let dense = try_rounding(&x, ns, &is_int, &a, &b, &c, &l, &u, n_orig_rows, n_w, 0.0);
            let cscr =
                try_rounding_csc(&x, ns, &is_int, &csc, &b, &c, &l, &u, n_orig_rows, n_w, 0.0);
            assert_eq!(dense, cscr, "try_rounding drift for x={x:?}");
        }
    }

    /// The CSC of each instance round-trips the dense matrix's exact nonzeros
    /// (T1 relies on this equivalence). Sanity-checks `from_dense` on the panel.
    #[test]
    fn csc_roundtrips_dense_nonzeros() {
        for case in panel() {
            let sp = case.csc();
            let mut dense_nnz = 0usize;
            for &v in &case.a {
                if v != 0.0 {
                    dense_nnz += 1;
                }
            }
            let (_col_ptr, _row_idx, vals) = sp.raw();
            assert_eq!(vals.len(), dense_nnz, "{}: csc nnz != dense nnz", case.name);
        }
    }
}

/// #1060: the lazy-constraint separator hook that makes single-tree LP/NLP-BB
/// possible without a commercial MILP backend.
///
/// The properties pinned here are the ones the OA caller depends on: a vetoed
/// point never becomes the answer, a vetoed node stays in the search instead of
/// being fathomed, a separator that cannot make progress costs the certificate
/// rather than producing a false one, and `lazy: None` is inert.
#[cfg(test)]
mod lazy_separation {
    use super::*;
    use crate::bnb::branching::is_integer_feasible;
    use crate::lp::simplex::sparse::SparseCols;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Binary knapsack: `min -10x0 -9x1 -8x2 -x3` s.t. `5(x0+x1+x2+x3) + s = 9`,
    /// all four structural columns binary. The budget admits exactly one item,
    /// so the unconstrained optimum is `x0 = 1`, obj `-10`; with `x0` excluded
    /// it is `x1 = 1`, obj `-9`.
    struct Knapsack {
        a: Vec<f64>,
        m: usize,
        n: usize,
        c: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
        b: Vec<f64>,
    }

    impl Knapsack {
        fn new() -> Self {
            Knapsack {
                a: vec![5.0, 5.0, 5.0, 5.0, 1.0],
                m: 1,
                n: 5,
                c: vec![-10.0, -9.0, -8.0, -1.0, 0.0],
                l: vec![0.0; 5],
                u: vec![1.0, 1.0, 1.0, 1.0, INF],
                b: vec![9.0],
            }
        }

        fn opts(&self) -> MilpOptions {
            MilpOptions {
                n_struct: 4,
                integer_cols: vec![0, 1, 2, 3],
                implied_int_cols: Vec::new(),
                max_stall_nodes: 0,
                max_leaves: 0,
                max_work: None,
                max_nodes: 100_000,
                max_open_nodes: None,
                time_limit_s: None,
                stall_time_s: None,
                selection: SelectionStrategy::BestFirst,
                branch_rule: crate::bnb::branching::BranchRule::Reliability,
                rel_gap_max_abs: false,
                bound_hook: None,
                bound_hook_every: 1,
                orbitopes: None,
                sym_dynamic: None,
                sym_orbital: None,
                sym_orbitopal: None,
                extend_no_incumbent_s: None,
                gap_tol: 1e-9,
                abs_gap_tol: None,
                root_cuts: 16,
                cut_rounds: 3,
                gmi_cuts: true,
                cmir_cuts: false,
                cut_select: true,
                node_cuts: true,
                max_pool_cuts: 500,
                heuristics: true,
                presolve: true,
                strong_branch: true,
                node_propagation: true,
                reduced_cost_fixing: true,
                sb_max_cands: 8,
                sb_node_budget: 1024,
                initial_incumbent: None,
                node_hook_rounds: 0,
                node_hook_cut_cap: 0,
                root_cut_time_s: None,
                root_cut_noinc_time_s: None,
                relaxable_rows: None,
                batched_search: false,
                root_cut_prune: true,
                simplex: SimplexOptions::default(),
            }
        }

        fn solve_with(&self, lazy: Option<&dyn MilpLazyHook>) -> MilpResult {
            solve_milp_lazy_hooked(
                SparseCols::from_dense(&self.a, self.m, self.n),
                self.m,
                self.n,
                &self.c,
                &self.l,
                &self.u,
                &self.b,
                0.0,
                &self.opts(),
                None,
                lazy,
            )
        }
    }

    /// Rejects any point that uses item 0, returning the globally valid row
    /// `x0 ≤ 0` in the driver's `coeffs · x ≥ rhs` form (`-x0 ≥ 0`).
    struct VetoItemZero {
        calls: AtomicUsize,
    }

    impl MilpLazyHook for VetoItemZero {
        fn separate(&self, x: &[f64]) -> MilpLazyVerdict {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if x.first().copied().unwrap_or(0.0) > 0.5 {
                let mut coeffs = vec![0.0; 4];
                coeffs[0] = -1.0;
                MilpLazyVerdict::Reject(vec![GomoryCut { coeffs, rhs: 0.0 }])
            } else {
                MilpLazyVerdict::Accept
            }
        }
    }

    /// #2302: vetoes `x0 = 1` like [`VetoItemZero`] and, after each veto, offers
    /// `offer` as a point it has verified, recording every point it is asked about.
    struct VetoAndOffer {
        offer: Vec<f64>,
        asks: AtomicUsize,
        seen: std::sync::Mutex<Vec<Vec<f64>>>,
    }

    impl MilpLazyHook for VetoAndOffer {
        fn separate(&self, x: &[f64]) -> MilpLazyVerdict {
            self.seen.lock().unwrap().push(x.to_vec());
            if x.first().copied().unwrap_or(0.0) > 0.5 {
                let mut coeffs = vec![0.0; 4];
                coeffs[0] = -1.0;
                MilpLazyVerdict::Reject(vec![GomoryCut { coeffs, rhs: 0.0 }])
            } else {
                MilpLazyVerdict::Accept
            }
        }

        fn incumbent_candidate(&self) -> Option<Vec<f64>> {
            self.asks.fetch_add(1, Ordering::SeqCst);
            Some(self.offer.clone())
        }
    }

    /// #2302: a feasible offer reaches the separator and the answer is the true
    /// optimum; an offer violating a row never reaches it and changes nothing.
    #[test]
    fn lazy_incumbent_offer_is_checked_then_separated() {
        let k = Knapsack::new();
        let good = VetoAndOffer {
            offer: vec![0.0, 1.0, 0.0, 0.0],
            asks: AtomicUsize::new(0),
            seen: std::sync::Mutex::new(Vec::new()),
        };
        let r = k.solve_with(Some(&good));
        assert!(
            good.asks.load(Ordering::SeqCst) > 0,
            "the driver never asked"
        );
        assert_eq!(r.status, MilpStatus::Optimal);
        assert!((r.obj - (-9.0)).abs() < 1e-6, "obj {}", r.obj);
        assert!(
            good.seen.lock().unwrap().iter().any(|p| p == &good.offer),
            "the feasible offer was never handed to the separator"
        );

        // 5 * (1 + 1) = 10 > 9: outside the knapsack row, so the row check drops it.
        let bad = VetoAndOffer {
            offer: vec![1.0, 1.0, 0.0, 0.0],
            asks: AtomicUsize::new(0),
            seen: std::sync::Mutex::new(Vec::new()),
        };
        let r = k.solve_with(Some(&bad));
        assert!(
            bad.asks.load(Ordering::SeqCst) > 0,
            "the driver never asked"
        );
        assert_eq!(r.status, MilpStatus::Optimal);
        assert!((r.obj - (-9.0)).abs() < 1e-6, "obj {}", r.obj);
        assert!(
            !bad.seen.lock().unwrap().iter().any(|p| p == &bad.offer),
            "an infeasible offer reached the separator"
        );
    }

    /// Rejects every point and returns nothing that separates it — the
    /// pathological separator the re-queue cap exists for.
    struct VetoEverythingUselessly {
        calls: AtomicUsize,
    }

    impl MilpLazyHook for VetoEverythingUselessly {
        fn separate(&self, _x: &[f64]) -> MilpLazyVerdict {
            self.calls.fetch_add(1, Ordering::SeqCst);
            MilpLazyVerdict::Reject(Vec::new())
        }
    }

    /// A separator that raised on the Python side.
    struct SeparatorFails {
        calls: AtomicUsize,
    }

    impl MilpLazyHook for SeparatorFails {
        fn separate(&self, _x: &[f64]) -> MilpLazyVerdict {
            self.calls.fetch_add(1, Ordering::SeqCst);
            MilpLazyVerdict::Failed
        }
    }

    /// The headline behaviour: the separator sees the MILP optimum, vetoes it,
    /// and the driver returns the best point that survives the cut — still with
    /// a certificate, because the veto was resolved by a genuine cut and not by
    /// removing a box.
    #[test]
    fn veto_of_the_optimum_returns_the_next_best_certified_point() {
        let k = Knapsack::new();
        let baseline = k.solve_with(None);
        assert_eq!(baseline.status, MilpStatus::Optimal, "baseline status");
        assert!(
            (baseline.obj - (-10.0)).abs() < 1e-6,
            "baseline obj {}",
            baseline.obj
        );
        assert_eq!(
            baseline.lazy_calls, 0,
            "no hook must mean no separator call"
        );

        let hook = VetoItemZero {
            calls: AtomicUsize::new(0),
        };
        let r = k.solve_with(Some(&hook));
        assert_eq!(r.status, MilpStatus::Optimal, "vetoed solve status");
        assert!((r.obj - (-9.0)).abs() < 1e-6, "vetoed solve obj {}", r.obj);
        assert!(
            r.x[0] < 0.5,
            "the vetoed item is still in the answer: {:?}",
            r.x
        );
        // Anti-vacuity (CLAUDE.md §6): a pass here must mean the separator ran.
        let fired = hook.calls.load(Ordering::SeqCst);
        assert!(fired > 0, "separator never fired");
        assert_eq!(r.lazy_calls, fired, "reported lazy_calls != actual calls");
        assert!(
            r.lazy_requeues > 0,
            "the node fire-site never re-queued: the veto was resolved somewhere \
             else, so this test does not exercise the mechanism it claims to"
        );
        assert_eq!(baseline.lazy_requeues, 0, "no hook must mean no re-queue");
    }

    /// A separator that keeps vetoing without ever separating must cost the
    /// certificate, never produce a false `Optimal`. This is the property that
    /// makes the re-queue cap safe (CLAUDE.md §1).
    #[test]
    fn a_separator_that_never_makes_progress_loses_the_certificate() {
        let k = Knapsack::new();
        let hook = VetoEverythingUselessly {
            calls: AtomicUsize::new(0),
        };
        let r = k.solve_with(Some(&hook));
        assert_ne!(
            r.status,
            MilpStatus::Optimal,
            "a search that excluded a box it never proved empty must not certify"
        );
        assert!(
            hook.calls.load(Ordering::SeqCst) > 0,
            "separator never fired"
        );
        assert_eq!(r.lazy_calls, hook.calls.load(Ordering::SeqCst));
        assert!(
            r.lazy_requeues >= LAZY_REQUEUE_CAP as usize,
            "the cap was never reached ({} re-queues), so this test did not \
             exercise the exhaustion path",
            r.lazy_requeues
        );
    }

    /// A separator failure is surfaced, not swallowed (CLAUDE.md §7): the search
    /// stops and returns uncertified rather than reporting a result computed
    /// against constraints that were never enforced.
    #[test]
    fn separator_failure_stops_the_search_uncertified() {
        let k = Knapsack::new();
        let hook = SeparatorFails {
            calls: AtomicUsize::new(0),
        };
        let r = k.solve_with(Some(&hook));
        assert_ne!(
            r.status,
            MilpStatus::Optimal,
            "failed separator must not certify"
        );
        assert!(
            hook.calls.load(Ordering::SeqCst) > 0,
            "separator never fired"
        );
    }

    /// `lazy: None` must be inert — same status, objective, bound and node count
    /// as the plain CSC entry point (CLAUDE.md §5, bound-neutral regime).
    #[test]
    fn lazy_none_is_bound_neutral() {
        let k = Knapsack::new();
        let with_none = k.solve_with(None);
        let plain = solve_milp_csc(
            &SparseCols::from_dense(&k.a, k.m, k.n),
            k.m,
            k.n,
            &k.c,
            &k.l,
            &k.u,
            &k.b,
            0.0,
            &k.opts(),
        );
        assert_eq!(with_none.status, plain.status, "status drift");
        assert_eq!(with_none.nodes, plain.nodes, "node-count drift");
        assert!((with_none.obj - plain.obj).abs() < 1e-12, "obj drift");
        assert!((with_none.bound - plain.bound).abs() < 1e-12, "bound drift");
    }

    /// The separator's integrality screen must agree with the one
    /// `TreeManager::process_evaluated` uses, or a point the tree promotes to
    /// the incumbent could bypass separation entirely. Compared directly against
    /// `branching::is_integer_feasible` on the same mask.
    #[test]
    fn lazy_screen_matches_tree_integrality_predicate() {
        let is_int = vec![true, false, true, true];
        let vars: Vec<VarBranchInfo> = (0..is_int.len())
            .filter(|&j| is_int[j])
            .map(|j| VarBranchInfo {
                offset: j,
                size: 1,
                is_integer: true,
            })
            .collect();
        // Integral, fractional on an integer column, fractional only on the
        // continuous column, at-tolerance either side, and negative values.
        let points: Vec<Vec<f64>> = vec![
            vec![0.0, 0.5, 1.0, 3.0],
            vec![0.5, 0.5, 1.0, 3.0],
            vec![0.0, 0.5, 1.4, 3.0],
            vec![1.0 - 1e-6, 0.5, 1.0, 3.0],
            vec![1.0 + 1e-6, 0.5, 1.0, 3.0],
            vec![1.0 - 1e-3, 0.5, 1.0, 3.0],
            vec![-2.0, -0.25, -3.0, 0.0],
            vec![-2.25, 0.0, 0.0, 0.0],
        ];
        let mut compared = 0usize;
        for p in &points {
            assert_eq!(
                solution_is_integral(p, &is_int),
                is_integer_feasible(p, &vars),
                "screen disagrees with the tree on {p:?}"
            );
            compared += 1;
        }
        // A truncated solution is rejected by both.
        let short = vec![0.0, 0.5];
        assert_eq!(
            solution_is_integral(&short, &is_int),
            is_integer_feasible(&short, &vars),
            "screen disagrees with the tree on a truncated solution"
        );
        compared += 1;
        assert_eq!(compared, 9, "integrality-screen comparison count");
    }
}

/// #1141 — fractional-node cut separation ([`MilpNodeHook`]).
///
/// The hook fires where [`MilpLazyHook`] cannot: at node relaxation solutions
/// that are still fractional. Every test here asserts the separator actually
/// fired (`node_calls`) before asserting anything about the answer — a driver
/// that silently ignored the hook would still answer these models correctly and
/// would read as a pass while testing nothing (CLAUDE.md §6).
#[cfg(test)]
mod node_separation {
    use super::*;
    use crate::lp::simplex::sparse::SparseCols;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Binary knapsack `min −5x0 − 4x1 − 3x2` s.t. `2x0 + 3x1 + x2 + s = 4`.
    ///
    /// Its LP relaxation is fractional (`x1 = 1/3` at the root), which is what
    /// gives the fractional separator anything to see; the plain integer optimum
    /// is `(1, 0, 1)`, objective `−8`. [`CapPair`] holds one more constraint,
    /// `x0 + x2 ≤ 1`, that exists ONLY in the hooks — with it the answer is
    /// `(0, 1, 1)`, objective `−7`.
    struct FracKnapsack {
        a: Vec<f64>,
        m: usize,
        n: usize,
        c: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
        b: Vec<f64>,
    }

    impl FracKnapsack {
        fn new() -> Self {
            FracKnapsack {
                a: vec![2.0, 3.0, 1.0, 1.0],
                m: 1,
                n: 4,
                c: vec![-5.0, -4.0, -3.0, 0.0],
                l: vec![0.0; 4],
                u: vec![1.0, 1.0, 1.0, INF],
                b: vec![4.0],
            }
        }

        fn opts(&self, rounds: usize, cap: usize) -> MilpOptions {
            MilpOptions {
                n_struct: 3,
                integer_cols: vec![0, 1, 2],
                implied_int_cols: Vec::new(),
                max_stall_nodes: 0,
                max_leaves: 0,
                max_work: None,
                max_nodes: 100_000,
                max_open_nodes: None,
                time_limit_s: None,
                stall_time_s: None,
                selection: SelectionStrategy::BestFirst,
                branch_rule: crate::bnb::branching::BranchRule::Reliability,
                rel_gap_max_abs: false,
                bound_hook: None,
                bound_hook_every: 1,
                orbitopes: None,
                sym_dynamic: None,
                sym_orbital: None,
                sym_orbitopal: None,
                extend_no_incumbent_s: None,
                gap_tol: 1e-9,
                abs_gap_tol: None,
                root_cuts: 0,
                cut_rounds: 0,
                gmi_cuts: false,
                cmir_cuts: false,
                cut_select: false,
                node_cuts: false,
                max_pool_cuts: 128,
                heuristics: false,
                presolve: true,
                strong_branch: true,
                node_propagation: false,
                reduced_cost_fixing: true,
                sb_max_cands: 6,
                sb_node_budget: 48,
                initial_incumbent: None,
                node_hook_rounds: rounds,
                node_hook_cut_cap: cap,
                root_cut_time_s: None,
                root_cut_noinc_time_s: None,
                relaxable_rows: None,
                batched_search: false,
                root_cut_prune: true,
                simplex: SimplexOptions::default(),
            }
        }

        fn solve(
            &self,
            rounds: usize,
            cap: usize,
            lazy: Option<&dyn MilpLazyHook>,
            node: Option<&dyn MilpNodeHook>,
        ) -> MilpResult {
            solve_milp_node_hooked(
                SparseCols::from_dense(&self.a, self.m, self.n),
                self.m,
                self.n,
                &self.c,
                &self.l,
                &self.u,
                &self.b,
                0.0,
                &self.opts(rounds, cap),
                None,
                lazy,
                node,
            )
        }
    }

    /// Holds `x0 + x2 ≤ 1` (driver form `−x0 − x2 ≥ −1`) and separates it at any
    /// violating point, fractional or integral. Serves as both hooks so the two
    /// arms of the agreement test enforce exactly the same constraint.
    struct CapPair {
        node_calls: AtomicUsize,
        fractional_points: AtomicUsize,
    }

    impl CapPair {
        fn new() -> Self {
            CapPair {
                node_calls: AtomicUsize::new(0),
                fractional_points: AtomicUsize::new(0),
            }
        }

        fn row(x: &[f64]) -> Option<GomoryCut> {
            if x[0] + x[2] > 1.0 + 1e-9 {
                Some(GomoryCut {
                    coeffs: vec![-1.0, 0.0, -1.0],
                    rhs: -1.0,
                })
            } else {
                None
            }
        }
    }

    impl MilpNodeHook for CapPair {
        fn separate_node(&self, x: &[f64]) -> MilpNodeVerdict {
            self.node_calls.fetch_add(1, Ordering::SeqCst);
            if x[..3].iter().any(|v| (v - v.round()).abs() > 1e-7) {
                self.fractional_points.fetch_add(1, Ordering::SeqCst);
            }
            match Self::row(x) {
                Some(cut) => MilpNodeVerdict::Cuts(vec![cut]),
                None => MilpNodeVerdict::None,
            }
        }
    }

    impl MilpLazyHook for CapPair {
        fn separate(&self, x: &[f64]) -> MilpLazyVerdict {
            match Self::row(x) {
                Some(cut) => MilpLazyVerdict::Reject(vec![cut]),
                None => MilpLazyVerdict::Accept,
            }
        }
    }

    struct NodeSeparatorFails;

    impl MilpNodeHook for NodeSeparatorFails {
        fn separate_node(&self, _x: &[f64]) -> MilpNodeVerdict {
            MilpNodeVerdict::Failed
        }
    }

    #[test]
    fn absent_hook_leaves_the_search_untouched() {
        let k = FracKnapsack::new();
        let r = k.solve(4, 100, None, None);
        assert_eq!(r.status, MilpStatus::Optimal);
        assert_eq!(r.node_calls, 0, "no hook must mean no calls");
        assert_eq!(r.node_cuts_added, 0, "no hook must mean no rows");
        assert!((r.obj + 8.0).abs() < 1e-9, "unhooked optimum: {}", r.obj);
    }

    #[test]
    fn a_zero_budget_hook_is_treated_as_absent() {
        let k = FracKnapsack::new();
        for (rounds, cap) in [(0usize, 100usize), (4, 0)] {
            let hook = CapPair::new();
            let r = k.solve(rounds, cap, None, Some(&hook));
            assert_eq!(r.node_calls, 0, "rounds={rounds} cap={cap}");
            assert_eq!(hook.node_calls.load(Ordering::SeqCst), 0);
            assert!((r.obj + 8.0).abs() < 1e-9);
        }
    }

    #[test]
    fn the_separator_sees_fractional_points_and_its_calls_are_counted() {
        let k = FracKnapsack::new();
        let hook = CapPair::new();
        let r = k.solve(4, 100, Some(&hook), Some(&hook));
        assert!(r.node_calls > 0, "the fractional separator never fired");
        assert_eq!(
            r.node_calls,
            hook.node_calls.load(Ordering::SeqCst),
            "the driver's call count disagrees with the hook's own"
        );
        assert!(
            hook.fractional_points.load(Ordering::SeqCst) > 0,
            "the separator only ever saw integral points; this is the LAZY hook's \
             job and the fractional path was never exercised"
        );
        assert!(
            r.node_cuts_added > 0,
            "the fractional separator added no rows"
        );
    }

    #[test]
    fn both_hooks_together_agree_with_the_lazy_only_answer() {
        let k = FracKnapsack::new();
        let lazy_only = CapPair::new();
        let a = k.solve(4, 100, Some(&lazy_only), None);
        let both = CapPair::new();
        let b = k.solve(4, 100, Some(&both), Some(&both));
        assert_eq!(a.status, MilpStatus::Optimal, "lazy-only status");
        assert_eq!(b.status, MilpStatus::Optimal, "both-hooks status");
        assert!(b.node_calls > 0, "the fractional separator never fired");
        assert!(
            (a.obj - b.obj).abs() < 1e-9,
            "adding fractional separation moved the certified optimum: {} vs {}",
            a.obj,
            b.obj
        );
        // The constraint the hooks hold is what makes -7 the answer; -8 would mean
        // it was dropped on both arms and the agreement is vacuous.
        assert!((a.obj + 7.0).abs() < 1e-9, "lazy-only optimum: {}", a.obj);
        assert!(b.bound <= b.obj + 1e-9, "dual bound above the incumbent");
    }

    #[test]
    fn the_cut_cap_bounds_the_rows() {
        let k = FracKnapsack::new();
        let hook = CapPair::new();
        let r = k.solve(4, 1, Some(&hook), Some(&hook));
        assert!(r.node_calls > 0, "the fractional separator never fired");
        assert!(
            r.node_cuts_added <= 1,
            "cap ignored: {} rows",
            r.node_cuts_added
        );
    }

    #[test]
    fn exhausting_the_round_budget_keeps_the_certificate() {
        // A node separation is never a veto: when the per-node round budget runs
        // out the node's own valid LP bound is imported and the search continues,
        // certified. (The lazy hook still enforces the constraint, so the answer
        // is the constrained optimum either way.)
        let k = FracKnapsack::new();
        let hook = CapPair::new();
        let r = k.solve(1, 100, Some(&hook), Some(&hook));
        assert!(r.node_calls > 0, "the fractional separator never fired");
        assert_eq!(
            r.status,
            MilpStatus::Optimal,
            "a spent round budget must not cost certification"
        );
        assert!((r.obj + 7.0).abs() < 1e-9, "optimum: {}", r.obj);
        assert!(r.bound <= r.obj + 1e-9);
    }

    #[test]
    fn a_failed_node_separator_stops_the_search_uncertified() {
        let k = FracKnapsack::new();
        let r = k.solve(4, 100, None, Some(&NodeSeparatorFails));
        assert!(r.node_calls > 0, "the fractional separator never fired");
        assert_ne!(
            r.status,
            MilpStatus::Optimal,
            "a separator that failed left rows unenforced; the run must not certify"
        );
    }
}

#[cfg(test)]
mod lazy_infeasible_node {
    use super::*;
    use crate::lp::simplex::sparse::SparseCols;
    use std::sync::Mutex;

    /// Records every point the lazy separator is shown, and never accepts.
    ///
    /// Rejecting unconditionally is the point: a separator that always vetoes
    /// makes any node it is called on get re-queued, so if the driver calls it on
    /// an INFEASIBLE node the search cannot terminate until `LAZY_REQUEUE_CAP`
    /// exhausts -- which drops `gap_certified`.
    struct RecordAll {
        seen: Mutex<Vec<Vec<f64>>>,
    }

    impl MilpLazyHook for RecordAll {
        fn separate(&self, x: &[f64]) -> MilpLazyVerdict {
            self.seen.lock().unwrap().push(x.to_vec());
            // `-x0 >= 1` i.e. `x0 <= -1`: unsatisfiable inside `x >= 0`, so this
            // rejects whatever it is shown.
            MilpLazyVerdict::Reject(vec![GomoryCut {
                coeffs: vec![-1.0, 0.0],
                rhs: 1.0,
            }])
        }
    }

    /// `x0 + x1 = 1` with `x0, x1` binary and an extra row forcing `x0 >= 2`:
    /// every node is infeasible, so the driver must never reach the separator.
    fn infeasible_binary() -> (
        SparseCols,
        usize,
        usize,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        // rows: x0 + x1 + s = 1 ; x0 - t = 2   (s, t >= 0)
        let a = vec![
            1.0, 1.0, 1.0, 0.0, //
            1.0, 0.0, 0.0, -1.0,
        ];
        let (m, n) = (2usize, 4usize);
        (
            SparseCols::from_dense(&a, m, n),
            m,
            n,
            vec![1.0, 1.0, 0.0, 0.0], // c
            vec![0.0, 0.0, 0.0, 0.0], // l
            vec![1.0, 1.0, INF, INF], // u
            vec![1.0, 2.0],           // b
        )
    }

    fn opts() -> MilpOptions {
        MilpOptions {
            n_struct: 2,
            integer_cols: vec![0, 1],
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_work: None,
            max_nodes: 100_000,
            max_open_nodes: None,
            time_limit_s: None,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            rel_gap_max_abs: false,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            sym_dynamic: None,
            sym_orbital: None,
            sym_orbitopal: None,
            extend_no_incumbent_s: None,
            gap_tol: 1e-9,
            abs_gap_tol: None,
            root_cuts: 0,
            cut_rounds: 0,
            gmi_cuts: false,
            cmir_cuts: false,
            cut_select: false,
            node_cuts: false,
            max_pool_cuts: 128,
            heuristics: false,
            presolve: false,
            strong_branch: false,
            node_propagation: false,
            reduced_cost_fixing: false,
            sb_max_cands: 6,
            sb_node_budget: 48,
            initial_incumbent: None,
            node_hook_rounds: 0,
            node_hook_cut_cap: 0,
            root_cut_time_s: None,
            root_cut_noinc_time_s: None,
            relaxable_rows: None,
            batched_search: false,
            root_cut_prune: true,
            simplex: SimplexOptions::default(),
        }
    }

    /// #1141 item 4: the lazy separator must not be called on an INFEASIBLE node.
    ///
    /// `INFEAS_SENTINEL` is a finite `1e30`, so the old admission test
    /// (`lower_bound.is_finite()`) let an infeasible node through -- and such a
    /// node carries a placeholder solution of zeros, which `solution_is_integral`
    /// accepts. The separator was then handed a point that is not a solution of
    /// anything, returned a cut for it, and the node was re-queued against a
    /// matrix the point still violated. Measured on MINLPLib `tls2`: ONE distinct
    /// assignment re-proposed 1386 times, the point violating 31 of the 35 cut
    /// rows in its own matrix, until the re-queue cap dropped `gap_certified`.
    ///
    /// Fails before the fix: the separator is called and the model is reported
    /// with certification dropped rather than as a clean `Infeasible`.
    #[test]
    fn the_lazy_hook_is_never_called_on_an_infeasible_node() {
        let (csc, m, n, c, l, u, b) = infeasible_binary();
        let hook = RecordAll {
            seen: Mutex::new(Vec::new()),
        };
        let r = solve_milp_lazy_hooked(csc, m, n, &c, &l, &u, &b, 0.0, &opts(), None, Some(&hook));
        let seen = hook.seen.lock().unwrap();
        assert!(
            seen.is_empty(),
            "separator was called {} time(s) on an infeasible model; first point {:?}",
            seen.len(),
            seen.first()
        );
        assert_eq!(r.status, MilpStatus::Infeasible, "bound={}", r.bound);
        assert_eq!(r.lazy_calls, 0);
        assert_eq!(
            r.lazy_requeues, 0,
            "an infeasible node must not be re-queued"
        );
    }

    /// The guard must not cost the separator a node it SHOULD see: the same hook
    /// shape on a feasible model still gets called. Without this the test above
    /// would pass on a driver that never calls the separator at all (§6).
    #[test]
    fn a_feasible_node_still_reaches_the_lazy_hook() {
        // rows: x0 + x1 + s = 1 (drop the infeasible row)
        let a = vec![1.0, 1.0, 1.0];
        let csc = SparseCols::from_dense(&a, 1, 3);
        let hook = RecordAll {
            seen: Mutex::new(Vec::new()),
        };
        let r = solve_milp_lazy_hooked(
            csc,
            1,
            3,
            &[1.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[1.0, 1.0, INF],
            &[1.0],
            0.0,
            &opts(),
            None,
            Some(&hook),
        );
        assert!(
            !hook.seen.lock().unwrap().is_empty(),
            "separator never ran on a FEASIBLE model; the guard above proves nothing"
        );
        let _ = r;
    }
}

/// Tests for the root-cut wall bound (`MilpOptions::root_cut_time_s`) and for the
/// root cut loop's newly-honored `time_limit_s` deadline.
#[cfg(test)]
mod root_cut_budget_tests {
    use super::*;

    /// A 0/1 knapsack big enough that cover/GMI cuts at the root measurably
    /// shrink the tree — the differential the tests below read.
    ///
    /// `max Σ p_j x_j  s.t.  Σ w_j x_j ≤ cap`, written in the driver's minimize
    /// form with one surplus column.
    fn knapsack(
        n: usize,
    ) -> (
        SparseCols,
        usize,
        usize,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        // Deterministic pseudo-random weights/profits (no rng dependency): the
        // pattern is arbitrary but fixed, so node counts are reproducible.
        let w: Vec<f64> = (0..n).map(|j| (7 * j % 23 + 11) as f64).collect();
        let p: Vec<f64> = (0..n).map(|j| (13 * j % 29 + 17) as f64).collect();
        let cap: f64 = w.iter().sum::<f64>() / 2.0;
        let mut dense = vec![0.0; n + 1];
        dense[..n].copy_from_slice(&w);
        dense[n] = 1.0; // slack:  Σ w x + s = cap,  s ≥ 0
        let sp = SparseCols::from_dense(&dense, 1, n + 1);
        let c: Vec<f64> = p.iter().map(|v| -v).chain(std::iter::once(0.0)).collect();
        let l = vec![0.0; n + 1];
        let mut u = vec![1.0; n + 1];
        u[n] = INF;
        (sp, 1, n, c, vec![cap], l, u)
    }

    fn budget_opts(ns: usize, root_cut_time_s: Option<f64>) -> MilpOptions {
        MilpOptions {
            n_struct: ns,
            integer_cols: (0..ns).collect(),
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_work: None,
            max_nodes: 200_000,
            max_open_nodes: None,
            time_limit_s: None,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            rel_gap_max_abs: false,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            sym_dynamic: None,
            sym_orbital: None,
            sym_orbitopal: None,
            extend_no_incumbent_s: None,
            gap_tol: 1e-9,
            abs_gap_tol: None,
            root_cuts: 200,
            cut_rounds: 30,
            gmi_cuts: true,
            cmir_cuts: false,
            cut_select: true,
            node_cuts: false,
            max_pool_cuts: 500,
            heuristics: true,
            presolve: true,
            strong_branch: true,
            node_propagation: false,
            reduced_cost_fixing: true,
            sb_max_cands: 8,
            sb_node_budget: 1024,
            initial_incumbent: None,
            node_hook_rounds: 0,
            node_hook_cut_cap: 0,
            root_cut_time_s,
            root_cut_noinc_time_s: None,
            relaxable_rows: None,
            batched_search: false,
            root_cut_prune: true,
            simplex: SimplexOptions::default(),
        }
    }

    /// Plan 8.29: a root bound proved by the root cut rounds reaches the result when the
    /// root node's own evaluation yields none (its LP stopped by the deadline). Before,
    /// the HiGHS-design search took its root bound from that evaluation alone and a
    /// solve stopped there reported `-inf` (neos-3703351-marne: `bound None` at 20 s with
    /// its optimum proved at 0.68 s).
    #[test]
    fn a_seeded_root_bound_survives_an_untrusted_root_evaluation() {
        let (sp, m, ns, c, b, l, u) = knapsack(200);
        let n = l.len();
        // One cut round and few cuts, so the root does not close the knapsack and the
        // search has a tree to run.
        let base = || {
            let mut o = budget_opts(ns, None);
            o.cut_rounds = 1;
            o.root_cuts = 2;
            o.heuristics = false;
            o.node_propagation = true; // the HiGHS-design search route requires it
            o.gmi_cuts = false;
            o.presolve = false;
            o
        };
        FORCE_HIGHS_MIP_SEARCH.with(|f| f.set(Some(true)));
        let full = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &base());
        assert_eq!(full.status, MilpStatus::Optimal);
        assert!(
            full.nodes > 1,
            "the root closed the instance; the search never ran"
        );
        let opt = full.obj;
        // The root node evaluation proves no bound and every node LP of the search stops
        // at once, so the result's bound is exactly the root bound the search was handed.
        let mut o = base();
        o.max_nodes = 20;
        FORCE_ROOT_HANDOFF_UNTRUSTED.with(|f| f.set(true));
        highs_env::NODE_LP_STOPS.with(|f| f.set(true));
        let r = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &o);
        highs_env::NODE_LP_STOPS.with(|f| f.set(false));
        FORCE_ROOT_HANDOFF_UNTRUSTED.with(|f| f.set(false));
        FORCE_HIGHS_MIP_SEARCH.with(|f| f.set(None));
        assert!(
            r.bound.is_finite(),
            "the root cut rounds proved a bound and the result dropped it: {:?} ({:?})",
            r.bound,
            r.status
        );
        // Soundness: never above the optimum (minimize).
        assert!(
            r.bound <= opt + 1e-9 * (1.0 + opt.abs()),
            "bound {} above optimum {}",
            r.bound,
            opt
        );
    }

    /// The budget really gates the separation phase, and gating it is visible.
    ///
    /// Same instance, same everything else: `root_cut_time_s: Some(0.0)` expires
    /// before the first round is entered, so no root cuts are separated. The
    /// cut-strengthened arm closes the 40-item knapsack at the root (1 node); the
    /// budgeted-out arm has to branch (9 nodes). That strict inequality is the
    /// anti-vacuity check (CLAUDE.md §6) -- if the budget were ignored both arms
    /// would separate cuts and the node counts would be equal.
    #[test]
    fn a_zero_root_cut_budget_skips_the_separation_phase() {
        let (sp, m, ns, c, b, l, u) = knapsack(40);
        let n = l.len();
        let full = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &budget_opts(ns, None));
        let zero = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &budget_opts(ns, Some(0.0)));

        assert_eq!(
            full.status,
            MilpStatus::Optimal,
            "unbudgeted arm must certify"
        );
        assert_eq!(
            zero.status,
            MilpStatus::Optimal,
            "budgeted arm must certify"
        );
        assert!(
            zero.nodes > full.nodes,
            "the root-cut budget did not gate the loop: {} nodes with cuts, {} without \
             -- an equal count means both arms separated and the test proves nothing",
            full.nodes,
            zero.nodes
        );
    }

    /// Gating the cuts must not change the ANSWER. The budget trades search
    /// effort for wall time; a different optimum, or a dual bound above it, would
    /// mean the loop is load-bearing for correctness rather than for speed
    /// (CLAUDE.md §1).
    #[test]
    fn the_root_cut_budget_never_changes_the_certified_optimum() {
        for n_items in [40usize, 300] {
            let (sp, m, ns, c, b, l, u) = knapsack(n_items);
            let n = l.len();
            let full = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &budget_opts(ns, None));
            let zero = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &budget_opts(ns, Some(0.0)));
            assert_eq!(full.status, MilpStatus::Optimal, "n={n_items}");
            assert_eq!(zero.status, MilpStatus::Optimal, "n={n_items}");
            assert!(
                (full.obj - zero.obj).abs() < 1e-6,
                "n={n_items}: budgeted arm found {} but unbudgeted found {}",
                zero.obj,
                full.obj
            );
            for (name, r) in [("unbudgeted", &full), ("budgeted", &zero)] {
                assert!(
                    r.bound <= r.obj + 1e-6,
                    "n={n_items} {name}: dual bound {} above incumbent {} -- false \
                     certificate",
                    r.bound,
                    r.obj
                );
            }
        }
    }

    /// A budget larger than the separation phase needs is a no-op: the loop runs
    /// to its natural stop (cut cap / tailing off) and the tree is the same size
    /// as with no budget at all. Without this the test above could pass with a
    /// budget that always expires, which would make the option useless rather
    /// than working.
    #[test]
    fn a_generous_root_cut_budget_is_indistinguishable_from_none() {
        let (sp, m, ns, c, b, l, u) = knapsack(300);
        let n = l.len();
        let none = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &budget_opts(ns, None));
        let generous = solve_milp_csc(
            &sp,
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            0.0,
            &budget_opts(ns, Some(600.0)),
        );
        assert_eq!(none.status, generous.status);
        assert_eq!(
            none.nodes, generous.nodes,
            "a 600 s budget must not perturb a separation phase that takes \
             milliseconds"
        );
        assert!((none.obj - generous.obj).abs() < 1e-12);
    }

    /// Densify a CSC for element-wise comparison in the tests below.
    fn dense_of(sp: &SparseCols, m: usize, n: usize) -> Vec<f64> {
        let mut d = vec![0.0; m * n];
        for j in 0..n {
            let (rows, vals) = sp.col(j);
            for (&r, &v) in rows.iter().zip(vals) {
                d[r * n + j] = v;
            }
        }
        d
    }

    /// The whole reason `rebuild_csc_with_cuts` exists: a GMI cut's coefficient
    /// vector spans the slack columns of the cuts before it, and the batch
    /// appender cannot place those.
    ///
    /// Two cuts on a 1x2 base; the second has a coefficient on the FIRST cut's
    /// surplus column (`n_base + 0`). The rebuild must carry it. The assertion
    /// against `augment_cols_with_cuts` on the same input is the anti-vacuity
    /// half (CLAUDE.md §6): it pins that the two functions genuinely differ here,
    /// so a future "simplification" back to the batch appender fails loudly
    /// instead of silently installing a different row.
    /// Shared fixtures for the substitution tests: a point and a box wide enough
    /// that no term is at a bound, so the shortening path never fires and these
    /// tests measure the identity alone.
    const X_STAR: [f64; 2] = [0.5, 0.5];
    const LO: [f64; 2] = [-1e3, -1e3];
    const UP: [f64; 2] = [1e3, 1e3];

    /// Substitution leaves a scatter of near-zero coefficients behind (cancellation
    /// between scaled row entries), and rejecting a cut for the resulting
    /// coefficient range threw away 217 of 217 cuts on `fiber`. The negligible terms
    /// are removed instead, HiGHS-style. That is a weakening, so it carries the same
    /// obligation as shortening: the rewritten cut must be *implied by* the original
    /// over the whole box, never removing a point the original kept.
    ///
    /// `x0 - 1e-12*x1 + 0.5*x2 >= 0.3` over `x1 in [2, 3]`: the middle term is far
    /// below `100 * tol * maxabs = 1e-7` and must be gone, with the right-hand side
    /// moved by exactly that term's maximum (`a * l1`).
    /// highs-parity P4.4: when a row has no slack the slack columns shift, so column
    /// `ns + 0` is the slack of row 1, not row 0. The legacy rewrite (`slack_coef`,
    /// "column ns+r is row r's slack") drops a cut over it; with `slack_by_column` the
    /// column is rewritten through its own row, `s = (b_1 - A_1 x) / alpha`.
    #[test]
    fn a_shifted_slack_column_is_rewritten_through_its_own_row() {
        // r0: x0 + x1 = 1 (no slack); r1: x0 - x1 - s = 0, s = column 2 (= ns + 0).
        let csc = SparseCols::from_dense(&[1.0, 1.0, 0.0, 1.0, -1.0, -1.0], 2, 3);
        let base = BaseRows::build(&csc, 2, 3, 2, &[1.0, 0.0]);
        assert_eq!(base.slack_coef, vec![None, None], "the legacy map declines");
        assert_eq!(base.slack_row, vec![Some((1, -1.0))]);
        // s >= 0.5, i.e. x0 - x1 >= 0.5 over the structural columns.
        let cut = GomoryCut {
            coeffs: vec![0.0, 0.0, 1.0],
            rhs: 0.5,
        };
        let (x, lo, up) = ([0.8, 0.2, 0.6], [0.0, 0.0, 0.0], [1.0, 1.0, 1e20]);
        let off = substitute_slacks_to_structural(
            &cut,
            &base,
            &[],
            2,
            3,
            &x,
            &lo,
            &up,
            64,
            1e-9,
            1e7,
            false,
        );
        assert!(off.is_none(), "flag OFF: the cut is dropped, as before");
        let on = substitute_slacks_to_structural(
            &cut,
            &base,
            &[],
            2,
            3,
            &x,
            &lo,
            &up,
            64,
            1e-9,
            1e7,
            true,
        )
        .expect("flag ON: rewritten");
        // Same half-space on the feasible set: check it pointwise on r0/r1-feasible x.
        for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let (x0, x1) = (t, 1.0 - t); // r0 holds; r1 defines s = x0 - x1
            let s = x0 - x1;
            let orig = s >= 0.5 - 1e-12;
            let new = on.coeffs[0] * x0 + on.coeffs[1] * x1 >= on.rhs - 1e-12;
            assert_eq!(orig, new, "t = {t}: {on:?}");
        }
    }

    #[test]
    fn the_small_coefficient_cleanup_only_relaxes_the_cut() {
        let base = BaseRows {
            ptr: vec![0],
            idx: vec![],
            val: vec![],
            rhs: vec![],
            slack_coef: vec![],
            slack_row: vec![],
        };
        let cut = GomoryCut {
            coeffs: vec![1.0, -1e-12, 0.5],
            rhs: 0.3,
        };
        let x_star = [0.1, 2.0, 0.1];
        let lo = [0.0, 2.0, 0.0];
        let up = [1.0, 3.0, 1.0];
        let out = substitute_slacks_to_structural(
            &cut,
            &base,
            &[],
            3,
            3,
            &x_star,
            &lo,
            &up,
            64,
            1e-9,
            1e7,
            false,
        )
        .expect("the cleanup must rewrite this cut, not refuse it");
        assert_eq!(
            out.coeffs[1], 0.0,
            "tiny coefficient survived: {:?}",
            out.coeffs
        );
        assert_eq!(out.coeffs[0], 1.0);
        assert_eq!(out.coeffs[2], 0.5);

        // Every box point the original keeps, the rewrite must keep too.
        let mut checked = 0usize;
        for a in 0..=10 {
            for b in 0..=10 {
                for c in 0..=10 {
                    let x = [a as f64 / 10.0, 2.0 + b as f64 / 10.0, c as f64 / 10.0];
                    let orig: f64 = (0..3).map(|k| cut.coeffs[k] * x[k]).sum();
                    let new: f64 = (0..3).map(|k| out.coeffs[k] * x[k]).sum();
                    if orig >= cut.rhs - 1e-9 {
                        assert!(
                            new >= out.rhs - 1e-9,
                            "cleanup removed a point the original kept: {x:?}"
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 1331, "the implication probe never ran");
    }

    /// Shortening is the one step that genuinely weakens a cut, so it carries the
    /// two properties that make that safe: the shortened cut must be *implied by*
    /// the original over the whole box (never cutting off a point the original
    /// kept -- a false bound), and it must still be violated at the point it was
    /// separated for (or it is useless).
    ///
    /// A 4-column cut `x0 + x1 + x2 + x3 >= 1` with a length cap of 2. Columns 2
    /// and 3 sit at their lower bound 0 at `x_star`, so relaxing them costs
    /// nothing at that point (`rhs -= a * 0`) and the cut stays `>= 1`.
    #[test]
    fn the_cut_shortening_only_weakens_and_keeps_the_violation() {
        let csc = SparseCols::from_dense(&[1.0, 1.0, 1.0, 1.0, -1.0], 1, 5);
        let base = BaseRows::build(&csc, 1, 5, 4, &[0.0]);
        // The cut is written against the row's SLACK -- `-s >= -0.5` -- so it has
        // one nonzero before the rewrite and four after (`s = x0+x1+x2+x3` from the
        // row `x0+x1+x2+x3 - s = 0`). That growth is what the ceiling exists to
        // bound, and it is the only thing that makes the shortening path reachable:
        // the effective limit never falls below the cut's original nonzero count.
        //
        // Rewritten the cut is `-x0 -x1 -x2 -x3 >= -0.5` (the sum is at most 0.5),
        // violated at `x_star` where the sum is 0.8. Columns 2 and 3 carry a
        // negative coefficient and sit at their lower bound, which is where such a
        // term is maximal, so relaxing them is free at `x_star`.
        let cut = GomoryCut {
            coeffs: vec![0.0, 0.0, 0.0, 0.0, -1.0],
            rhs: -0.5,
        };
        let x_star = [0.4, 0.4, 0.0, 0.0];
        let lo = [0.0, 0.0, 0.0, 0.0];
        let up = [1.0, 1.0, 1.0, 1.0];
        // What the rewrite produces before any shortening, for the implication check.
        let expanded = GomoryCut {
            coeffs: vec![-1.0, -1.0, -1.0, -1.0],
            rhs: -0.5,
        };
        let out = substitute_slacks_to_structural(
            &cut,
            &base,
            &[],
            4,
            5,
            &x_star,
            &lo,
            &up,
            2,
            1e-9,
            1e7,
            false,
        )
        .expect("two terms are at their maximising bound and can be relaxed");
        let nnz = out.coeffs.iter().filter(|v| **v != 0.0).count();
        assert!(nnz <= 2, "cut not shortened: {:?}", out.coeffs);

        // Still violated at the point it was separated for.
        let act: f64 = (0..4).map(|k| out.coeffs[k] * x_star[k]).sum();
        assert!(act < out.rhs - 1e-9, "shortened cut no longer cuts x_star");

        // And implied by the original everywhere in the box: any point the
        // shortened cut rejects, the original rejects too.
        let mut checked = 0usize;
        for a in 0..6 {
            for b in 0..6 {
                for c in 0..6 {
                    for d in 0..6 {
                        let x = [
                            a as f64 / 5.0,
                            b as f64 / 5.0,
                            c as f64 / 5.0,
                            d as f64 / 5.0,
                        ];
                        let orig: f64 = (0..4).map(|k| expanded.coeffs[k] * x[k]).sum();
                        let shortened: f64 = (0..4).map(|k| out.coeffs[k] * x[k]).sum();
                        if orig >= expanded.rhs - 1e-9 {
                            assert!(
                                shortened >= out.rhs - 1e-9,
                                "shortened cut removed a point the original kept: {x:?}"
                            );
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 1296, "implication probe must actually have run");
    }

    /// The rewrite reads a base row over its STRUCTURAL columns only, so the
    /// identity `s_r = (b_r - A_r·x) / alpha` is valid only when row `r` holds no
    /// other base slack -- a second one would be silently dropped and the resulting
    /// cut would not be implied by the LP, which is a false bound.
    ///
    /// Column-singleton-ness of `ns+r` does not establish that. Here row 0 carries
    /// both its own slack (column 2, a singleton) and a stray entry from column 3,
    /// so `slack_coef[0]` looks fine by that test alone. The per-row tally must
    /// still refuse it, and any cut referencing that slack must be dropped rather
    /// than rewritten.
    #[test]
    fn a_base_row_with_two_slacks_refuses_the_rewrite() {
        // Row 0: `2x0 + 3x1 - s0 + 5*s1 = 6`. Column 2 (`s0`) is a singleton at
        // row 0; column 3 (`s1`) also reaches into row 0.
        let csc = SparseCols::from_dense(&[2.0, 3.0, -1.0, 5.0], 1, 4);
        let (m_base, n_base, ns) = (1usize, 4usize, 2usize);
        let b = vec![6.0];
        let base = BaseRows::build(&csc, m_base, n_base, ns, &b);
        assert_eq!(
            base.slack_coef[0], None,
            "row 0 holds a second slack; the rewrite is not valid for it"
        );

        let cut = GomoryCut {
            coeffs: vec![1.0, 0.0, 1.0],
            rhs: 4.0,
        };
        assert!(
            substitute_slacks_to_structural(
                &cut,
                &base,
                &[],
                ns,
                n_base,
                &X_STAR,
                &LO,
                &UP,
                64,
                1e-9,
                1e7,
                false,
            )
            .is_none(),
            "a cut on an unexpressible slack must be dropped, not rewritten"
        );
    }

    /// The slack substitution must be an *identity*, not a relaxation: a cut
    /// rewritten over structural columns has to cut off exactly the same points
    /// as the original did in the slack-extended space. If it were even slightly
    /// stronger it could remove a feasible integer point and produce a false
    /// bound, which is the one failure this whole change must not introduce.
    ///
    /// Base: one row `2x0 + 3x1 - s0 = 6` (so `s0 = 2x0 + 3x1 - 6`), structural
    /// width 2, slack column 2. A cut `1*x0 + 1*s0 >= 4` therefore means
    /// `x0 + 2x0 + 3x1 - 6 >= 4`, i.e. `3x0 + 3x1 >= 10`. The rewrite must
    /// produce exactly that. Random feasible points check the identity rather
    /// than only the coefficients, so an algebra slip in either direction fails.
    #[test]
    fn the_slack_substitution_preserves_the_cut_exactly() {
        // [A | -I] over 2 structural columns and 1 row.
        let csc = SparseCols::from_dense(&[2.0, 3.0, -1.0], 1, 3);
        let (m_base, n_base, ns) = (1usize, 3usize, 2usize);
        let b = vec![6.0];
        let base = BaseRows::build(&csc, m_base, n_base, ns, &b);
        assert_eq!(base.slack_coef[0], Some(-1.0), "row 0 slack must be found");

        let cut = GomoryCut {
            coeffs: vec![1.0, 0.0, 1.0],
            rhs: 4.0,
        };
        let out = substitute_slacks_to_structural(
            &cut,
            &base,
            &[],
            ns,
            n_base,
            &X_STAR,
            &LO,
            &UP,
            64,
            1e-9,
            1e7,
            false,
        )
        .expect("cut is expressible over structural columns");
        assert_eq!(
            out.coeffs.len(),
            ns,
            "rewritten cut must be structural-only"
        );

        let mut checked = 0usize;
        for i in 0..40 {
            let x0 = (i as f64) * 0.37 - 5.0;
            for k in 0..40 {
                let x1 = (k as f64) * 0.29 - 4.0;
                // s0 is pinned by the row, exactly as in the LP.
                let s0 = 2.0 * x0 + 3.0 * x1 - 6.0;
                let orig = cut.coeffs[0] * x0 + cut.coeffs[1] * x1 + cut.coeffs[2] * s0;
                let new = out.coeffs[0] * x0 + out.coeffs[1] * x1;
                assert_eq!(
                    orig >= cut.rhs - 1e-9,
                    new >= out.rhs - 1e-9,
                    "substitution changed the half-space at ({x0}, {x1})"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 1600, "identity probe must actually have run");
    }

    /// The anti-vacuity half: the cut above genuinely *did* reference a slack, so
    /// the rewrite is not a no-op copy. Without this a future change that made
    /// `substitute_slacks_to_structural` return its input unchanged would still
    /// pass the identity test.
    #[test]
    fn the_slack_substitution_actually_rewrites_the_coefficients() {
        let csc = SparseCols::from_dense(&[2.0, 3.0, -1.0], 1, 3);
        let base = BaseRows::build(&csc, 1, 3, 2, &[6.0]);
        let cut = GomoryCut {
            coeffs: vec![1.0, 0.0, 1.0],
            rhs: 4.0,
        };
        let out = substitute_slacks_to_structural(
            &cut,
            &base,
            &[],
            2,
            3,
            &X_STAR,
            &LO,
            &UP,
            64,
            1e-9,
            1e7,
            false,
        )
        .unwrap();
        // x0: 1 + 1*2 = 3; x1: 0 + 1*3 = 3; rhs: 4 + 1*6 = 10.
        assert!((out.coeffs[0] - 3.0).abs() < 1e-12, "got {:?}", out.coeffs);
        assert!((out.coeffs[1] - 3.0).abs() < 1e-12, "got {:?}", out.coeffs);
        assert!((out.rhs - 10.0).abs() < 1e-12, "got {}", out.rhs);
        assert_ne!(out.coeffs[0], cut.coeffs[0], "rewrite must not be a copy");
    }

    /// A cut referencing an *earlier cut's* slack expands through that cut, which
    /// is the case that makes rounds 2+ couple. Cut A: `x0 >= 1` (slack column
    /// `n_base + 0`, with `s_A = x0 - 1`). Cut B references it: `x1 + 2*s_A >= 3`
    /// means `x1 + 2x0 - 2 >= 3`, i.e. `2x0 + x1 >= 5`.
    #[test]
    fn the_slack_substitution_expands_an_earlier_cuts_slack() {
        let csc = SparseCols::from_dense(&[2.0, 3.0, -1.0], 1, 3);
        let base = BaseRows::build(&csc, 1, 3, 2, &[6.0]);
        let cut_a = GomoryCut {
            coeffs: vec![1.0, 0.0],
            rhs: 1.0,
        };
        let cut_b = GomoryCut {
            coeffs: vec![0.0, 1.0, 0.0, 2.0],
            rhs: 3.0,
        };
        let out = substitute_slacks_to_structural(
            &cut_b,
            &base,
            &[cut_a],
            2,
            3,
            &X_STAR,
            &LO,
            &UP,
            64,
            1e-9,
            1e7,
            false,
        )
        .unwrap();
        assert!((out.coeffs[0] - 2.0).abs() < 1e-12, "got {:?}", out.coeffs);
        assert!((out.coeffs[1] - 1.0).abs() < 1e-12, "got {:?}", out.coeffs);
        assert!((out.rhs - 5.0).abs() < 1e-12, "got {}", out.rhs);
    }

    #[test]
    fn the_rebuild_places_a_cut_coefficient_on_an_earlier_cuts_slack() {
        let base = SparseCols::from_dense(&[2.0, 3.0], 1, 2);
        let (m_base, n_base) = (1usize, 2usize);
        let cuts = vec![
            GomoryCut {
                coeffs: vec![1.0, 1.0],
                rhs: 1.0,
            },
            GomoryCut {
                // ... plus 0.5 * (cut 0's surplus), column n_base + 0 == 2.
                coeffs: vec![1.0, 0.0, 0.5],
                rhs: 0.25,
            },
        ];
        let m_new = m_base + 2;
        let n_new = n_base + 2;

        let rebuilt = dense_of(
            &rebuild_csc_with_cuts(&base, m_base, n_base, &cuts),
            m_new,
            n_new,
        );
        // row 0: the base row, no surplus columns
        assert_eq!(&rebuilt[0..4], &[2.0, 3.0, 0.0, 0.0]);
        // row 1: cut 0 with its own -1 surplus
        assert_eq!(&rebuilt[4..8], &[1.0, 1.0, -1.0, 0.0]);
        // row 2: cut 1, including the 0.5 on cut 0's surplus column
        assert_eq!(&rebuilt[8..12], &[1.0, 0.0, 0.5, -1.0]);

        let batched = dense_of(
            &augment_cols_with_cuts(&base, m_base, n_base, &cuts),
            m_new,
            n_new,
        );
        assert_eq!(
            batched[8 + 2],
            0.0,
            "augment_cols_with_cuts is expected to DROP the cross-slack coefficient \
             (it only scans j < n_base); if it now keeps it, rebuild_csc_with_cuts \
             is redundant and this test is no longer proving anything"
        );
    }

    /// The cleanup must remove cuts, and removing them must not move the answer.
    ///
    /// A 300-item knapsack under a 200-cut / 30-round budget separates far more
    /// cuts than the final root LP leans on. The counters make the drop visible
    /// (CLAUDE.md §6 -- without the strict `kept < generated` this test would pass
    /// on a cleanup that never fired), and the certified optimum is compared
    /// against the same solve with the separation phase budgeted out entirely.
    #[test]
    fn the_root_cut_cleanup_drops_slack_cuts_without_moving_the_optimum() {
        let _g = crate::profile::test_guard();
        let (sp, m, ns, c, b, l, u) = knapsack(300);
        let n = l.len();

        let reference = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &budget_opts(ns, Some(0.0)));

        crate::profile::set_enabled(true);
        crate::profile::reset();
        let cut = solve_milp_csc(&sp, m, n, &c, &l, &u, &b, 0.0, &budget_opts(ns, None));
        let generated = crate::profile::counter(crate::profile::Ctr::RootCutsGenerated);
        let kept = crate::profile::counter(crate::profile::Ctr::RootCutsKept);
        crate::profile::set_enabled(false);

        assert!(
            generated > 0,
            "no root cuts were separated -- the cleanup had nothing to act on and \
             this test is vacuous"
        );
        assert!(
            kept < generated,
            "cleanup kept all {generated} root cuts; it never removed a row, so the \
             per-node cost it exists to avoid is still being paid"
        );
        assert_eq!(cut.status, MilpStatus::Optimal);
        assert_eq!(reference.status, MilpStatus::Optimal);
        assert!(
            (cut.obj - reference.obj).abs() < 1e-6,
            "cleanup changed the optimum: {} vs {}",
            cut.obj,
            reference.obj
        );
        assert!(
            cut.bound <= cut.obj + 1e-6,
            "dual bound {} above incumbent {} after cleanup -- false certificate",
            cut.bound,
            cut.obj
        );
    }
}

#[cfg(test)]
mod tiny_entry_tests {
    //! #1296: a matrix entry under the equilibration noise floor withdraws the
    //! certificate when it can move its row.
    use super::*;

    fn gate(dense: &[f64], m: usize, l: &[f64], u: &[f64], b: &[f64]) -> bool {
        let n = l.len();
        has_unscalable_tiny_entry(&SparseCols::from_dense(dense, m, n), m, n, l, u, b)
    }

    #[test]
    fn gate_flags_only_significant_noise_floor_entries() {
        let b = [1.0, 0.0];
        // Well scaled: nothing below 1e-10 of its line.
        assert!(!gate(
            &[1.0, 2.0, 0.0, 3.0],
            2,
            &[0.0, 0.0],
            &[1.0, INF],
            &b
        ));
        // 1e-11 against a row max of 1 on an open column: flagged.
        assert!(gate(
            &[1.0, -1e-11, 0.0, 1.0],
            2,
            &[0.0, 0.0],
            &[1.0, INF],
            &b
        ));
        // Same entry on a free-below column: flagged (bound tested, not product).
        assert!(gate(
            &[1.0, -1e-11, 0.0, 1.0],
            2,
            &[0.0, -INF],
            &[1.0, 5.0],
            &b
        ));
        // Same entry on a column of reach 10: moves the row by 1e-10 < 1e-9. Kept.
        assert!(!gate(
            &[1.0, -1e-11, 0.0, 1.0],
            2,
            &[0.0, 0.0],
            &[1.0, 10.0],
            &b
        ));
        // Reach 1e11 (finite but wide): moves the row by O(1). Flagged.
        assert!(gate(
            &[1.0, -1e-11, 0.0, 1.0],
            2,
            &[0.0, 0.0],
            &[1.0, 1e11],
            &b
        ));
        // A small entry that is its row's and column's largest is not noise.
        assert!(!gate(
            &[1e-11, 0.0, 0.0, 1.0],
            2,
            &[0.0, 0.0],
            &[INF, INF],
            &b
        ));
        // Noise relative to its column only (row max is itself): flagged.
        assert!(gate(
            &[1e-11, 0.0, 1.0, 1.0],
            2,
            &[0.0, 0.0],
            &[INF, 1.0],
            &b
        ));
    }

    #[test]
    fn row_scaled_witness_fires_the_gate_1537() {
        // #1537 C (retired row pre-pass): `1e5·(x + y) + s0 = 3.5e5`,
        // `1e-6·(x - y) + s1 = 1e-6`. Column x holds 1e5 and 1e-6 (ratio 1e-11), so
        // the column-first equilibration reads the 1e-6 as noise and the gate
        // withdraws the certificate. That is the row-scale NON-invariance #1537
        // reported (m3/flay03m with rows scaled in 10^[-6,6]); it is sound -- a lost
        // certificate, never a false bound -- and it is the behaviour main keeps
        // after the pre-pass was retired. A fix that makes this row-scale invariant
        // flips the second assertion, and must pass the §5 panel to do so.
        #[rustfmt::skip]
        let dense = [
            1e5,  1e5,  1.0, 0.0,
            1e-6, -1e-6, 0.0, 1.0,
        ];
        let l = [0.0, 0.0, -INF, 0.0];
        let u = [10.0, 100.0, 0.0, INF];
        // The same model written with unit rows does not reach the gate ...
        #[rustfmt::skip]
        let unit = [
            1.0,  1.0, 1.0, 0.0,
            1.0, -1.0, 0.0, 1.0,
        ];
        assert!(!gate(&unit, 2, &l, &u, &[3.5, 1.0]));
        // ... and the row-scaled spelling does.
        assert!(gate(&dense, 2, &l, &u, &[3.5e5, 1e-6]));
    }

    #[test]
    fn incumbent_misvalued_tolerates_lp_noise_only() {
        // #2136: LP noise (~1e-9 relative) on a healthy solve never fires.
        assert!(!incumbent_misvalued(41_420.271_951, 41_420.271_951 + 4e-8));
        assert!(!incumbent_misvalued(0.0, 5e-7));
        assert!(!incumbent_misvalued(-3.0, -3.0));
        // The measured clay0203 case: cᵀx = 41907.46, node LP said -752904.
        assert!(incumbent_misvalued(41_907.46, -752_903.98));
        // Either direction disqualifies (a better point can sit below the bound).
        assert!(incumbent_misvalued(10.0, 10.1));
        assert!(incumbent_misvalued(10.1, 10.0));
        assert!(incumbent_misvalued(0.0, 2e-6));
        // A finite point against a non-finite tree value is a disagreement too.
        assert!(incumbent_misvalued(1.0, f64::NEG_INFINITY));
        assert!(!incumbent_misvalued(f64::INFINITY, f64::INFINITY));
    }

    #[test]
    fn withdraw_keeps_the_point_and_drops_every_proof() {
        for (from, to) in [
            (MilpStatus::Optimal, MilpStatus::Feasible),
            (MilpStatus::Feasible, MilpStatus::Feasible),
            (MilpStatus::Infeasible, MilpStatus::NodeLimit),
            (MilpStatus::Unbounded, MilpStatus::NodeLimit),
            (MilpStatus::NodeLimit, MilpStatus::NodeLimit),
        ] {
            let mut r = big_m(0.1);
            let (x, obj, nodes) = (r.x.clone(), r.obj, r.nodes);
            r.status = from;
            withdraw_certificate(&mut r);
            assert_eq!(r.status, to);
            assert_eq!(r.bound, f64::NEG_INFINITY);
            assert_eq!((r.x.clone(), r.obj, r.nodes), (x, obj, nodes));
        }
    }

    fn opts(ns: usize, int_cols: Vec<usize>) -> MilpOptions {
        MilpOptions {
            n_struct: ns,
            integer_cols: int_cols,
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_work: None,
            max_nodes: 10_000,
            max_open_nodes: None,
            time_limit_s: None,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            rel_gap_max_abs: false,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            sym_dynamic: None,
            sym_orbital: None,
            sym_orbitopal: None,
            extend_no_incumbent_s: None,
            gap_tol: 1e-9,
            abs_gap_tol: None,
            root_cuts: 0,
            cut_rounds: 1,
            gmi_cuts: false,
            cmir_cuts: false,
            cut_select: false,
            node_cuts: false,
            max_pool_cuts: 0,
            heuristics: true,
            presolve: true,
            strong_branch: true,
            node_propagation: true,
            reduced_cost_fixing: true,
            sb_max_cands: 8,
            sb_node_budget: 1000,
            initial_incumbent: None,
            node_hook_rounds: 0,
            node_hook_cut_cap: 0,
            root_cut_time_s: None,
            root_cut_noinc_time_s: None,
            relaxable_rows: None,
            batched_search: false,
            root_cut_prune: true,
            simplex: SimplexOptions::default(),
        }
    }

    /// `min -x + 0.1 t` s.t. `x - eps*y <= 0.5`, `y - (1/eps)*t <= 0`, x in {0,1},
    /// t in [0,1], y >= 0 open. With `eps = 1e-11` the coupling entry is noise to
    /// the LP; with `eps = 0.1` it is ordinary. Optimum `-0.95` either way.
    fn big_m(eps: f64) -> MilpResult {
        // Columns: x, y, t, s0, s1.
        let (m, n, ns) = (2, 5, 3);
        #[rustfmt::skip]
        let dense = vec![
            1.0, -eps, 0.0,       1.0, 0.0,
            0.0, 1.0,  -1.0 / eps, 0.0, 1.0,
        ];
        let c = [-1.0, 0.0, 0.1, 0.0, 0.0];
        let l = [0.0; 5];
        let u = [1.0, INF, 1.0, INF, INF];
        let b = [0.5, 0.0];
        solve_milp_hooked(
            SparseCols::from_dense(&dense, m, n),
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            0.0,
            &opts(ns, vec![0]),
            None,
        )
    }

    #[test]
    fn noise_floor_big_m_is_never_certified() {
        let r = big_m(1e-11);
        assert_ne!(r.status, MilpStatus::Optimal, "{r:?}");
        assert_ne!(r.status, MilpStatus::Infeasible, "{r:?}");
        assert_eq!(r.bound, f64::NEG_INFINITY);
        if r.status == MilpStatus::Feasible {
            let cx = -r.x[0] + 0.1 * r.x[2];
            assert!((r.obj - cx).abs() < 1e-9, "obj {} != c.x {cx}", r.obj);
        }
    }

    #[test]
    fn well_scaled_big_m_keeps_its_certificate() {
        let r = big_m(0.1);
        assert_eq!(r.status, MilpStatus::Optimal, "{r:?}");
        assert!((r.obj + 0.95).abs() < 1e-7, "{r:?}");
        assert!(r.bound <= r.obj + 1e-9 && r.bound >= r.obj - 1e-6, "{r:?}");
    }

    /// #2107: `min -x + cy*y` s.t. `x + 1e-11 y <= 1`, `y <= 1e3` (as a row),
    /// x in {0,1}, y declared `[0, inf)`. The 1e-11 is noise to its row and column
    /// and moves its row by 1e-8 over the box the rows imply, so the #1296 gate
    /// used to withdraw the certificate (bound `-inf`). The true optimum is `-1`
    /// (x = 1, y = 0) whenever `cy >= -1e-11`, and `x = 1, y = 0` is optimal
    /// for `cy = 0`.
    fn noise_row(cy: f64) -> MilpResult {
        // Columns: x, y, s0, s1.
        let (m, n, ns) = (2, 4, 2);
        #[rustfmt::skip]
        let dense = vec![
            1.0, 1e-11, 1.0, 0.0,
            0.0, 1.0,   0.0, 1.0,
        ];
        let c = [-1.0, cy, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [1.0, INF, INF, INF];
        let b = [1.0, 1e3];
        solve_milp_hooked(
            SparseCols::from_dense(&dense, m, n),
            m,
            n,
            &c,
            &l,
            &u,
            &b,
            0.0,
            &opts(ns, vec![0]),
            None,
        )
    }

    #[test]
    fn negligible_noise_entry_is_relaxed_not_decertified_2107() {
        // The test override, not `DISCOPT_PROFILE`: setting the env var from a
        // threaded test arms every sibling solve and breaks the profile tests that
        // read the unset-env behaviour.
        let _guard = crate::profile::test_guard();
        crate::profile::set_enabled(true);
        crate::profile::reset();
        let r = noise_row(0.0);
        let relaxed = crate::profile::counter(crate::profile::Ctr::MilpNoiseEntriesRelaxed);
        crate::profile::set_enabled(false);
        // Anti-vacuity (CLAUDE.md section 6): the relaxation actually ran.
        assert!(relaxed > 0, "the noise entry was not relaxed");
        assert_eq!(r.status, MilpStatus::Optimal, "{r:?}");
        assert!((r.obj + 1.0).abs() < 1e-7, "{r:?}");
        assert!(
            r.bound <= -1.0 + 1e-9,
            "bound {} above the optimum -1",
            r.bound
        );
        assert!(r.bound >= -1.0 - 1e-6, "{r:?}");
    }

    #[test]
    fn relaxed_bound_never_exceeds_the_true_optimum_2107() {
        // A positive y cost makes the relaxation's slack worth using: relaxed, the
        // LP may take y = 1e3 at x = 1 for -1.1. The bound may be weak; it must
        // never sit above the true optimum -1.
        for cy in [-1e-4, -1e-9, 0.0, 1e-4] {
            let r = noise_row(cy);
            assert!(
                r.bound <= -1.0 + 1e-9,
                "cy={cy}: bound {} > -1 ({r:?})",
                r.bound
            );
            if r.status == MilpStatus::Optimal {
                // An incumbent is a point of the ORIGINAL rows (within tolerance).
                assert!(r.x[0] + 1e-11 * r.x[1] <= 1.0 + 1e-6, "{r:?}");
            }
        }
    }

    #[test]
    fn clean_matrix_is_left_untouched_2107() {
        // Bit-identity for every model without a noise entry: nothing to relax.
        let dense = [1.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        let csc = SparseCols::from_dense(&dense, 2, 4);
        let l = [0.0; 4];
        let u = [1.0, INF, INF, INF];
        let b = [1.0, 1e3];
        let o = opts(2, vec![0]);
        let (gl, gu) = tiny_entry_gate_box(&csc, 2, 4, &l, &u, &b, &o);
        assert!(relax_noise_entries(&csc, 2, 4, &[0.0; 4], &l, &u, &b, &gl, &gu, &o).is_none());
    }

    #[test]
    fn relaxed_rows_keep_incumbents_feasible_in_original_units_2107() {
        // `min -x + 3z` s.t. `x - M z <= 0`, x in [0, 10], z binary: the entry on `x`
        // is noise next to M = 1e12 but worth 10 on its row. Relaxing it would let
        // the search accept x = 10, z = 0 (#1537 fixture); the per-row absolute cap
        // must refuse it, so every returned point satisfies the ORIGINAL row.
        for big in [1e9, 1e12, 1e14] {
            let dense = [1.0, -big, 1.0];
            let csc = SparseCols::from_dense(&dense, 1, 3);
            let (l, u, b) = ([0.0; 3], [10.0, 1.0, INF], [0.0]);
            let o = opts(2, vec![1]);
            let (gl, gu) = tiny_entry_gate_box(&csc, 1, 3, &l, &u, &b, &o);
            assert!(
                relax_noise_entries(&csc, 1, 3, &[-1.0, 3.0, 0.0], &l, &u, &b, &gl, &gu, &o)
                    .is_none(),
                "M {big:e}: an O(10) entry was relaxed"
            );
            let r = solve_milp_hooked(csc, 1, 3, &[-1.0, 3.0, 0.0], &l, &u, &b, 0.0, &o, None);
            assert!(r.x[0] - big * r.x[1] <= 1e-6, "M {big:e}: {r:?}");
            assert!(r.bound <= -7.0 + 1e-6, "M {big:e}: {r:?}");
        }
    }

    #[test]
    fn witnesses_are_not_relaxed_2107() {
        // big_m(1e-11): `y` reaches 1e11, so the entry is worth O(1) on its row --
        // far above NOISE_RELAX_ROW_TOL -- and must still withdraw (asserted by
        // `noise_floor_big_m_is_never_certified`). Pin the relaxation's verdict too.
        let eps = 1e-11;
        #[rustfmt::skip]
        let dense = vec![
            1.0, -eps, 0.0,       1.0, 0.0,
            0.0, 1.0,  -1.0 / eps, 0.0, 1.0,
        ];
        let csc = SparseCols::from_dense(&dense, 2, 5);
        let l = [0.0; 5];
        let u = [1.0, INF, 1.0, INF, INF];
        let b = [0.5, 0.0];
        let o = opts(3, vec![0]);
        let (gl, gu) = tiny_entry_gate_box(&csc, 2, 5, &l, &u, &b, &o);
        let c = [-1.0, 0.0, 0.1, 0.0, 0.0];
        assert!(relax_noise_entries(&csc, 2, 5, &c, &l, &u, &b, &gl, &gu, &o).is_none());
    }
}

#[cfg(test)]
mod p3_incprop_tests {
    //! Gap plan P3: `IncProp` (incremental propagation for the primal heuristics) is a
    //! restriction, never a cut: after any sequence of fixings, every integer point of
    //! the original box that satisfies the rows and the fixings stays inside the
    //! propagated box, and an "empty" verdict means there is no such point.
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn incprop_keeps_every_feasible_integer_point() {
        let mut r = Lcg(0x1c9);
        let (mut checked_points, mut empty_verdicts, mut tightenings) = (0usize, 0usize, 0usize);
        for _case in 0..800 {
            // Rows a.x + s = b over 4 integer columns in [0, 3] and one slack per row in
            // [0, S] (S finite or INF), so each row is a ranged inequality.
            let (nx, m) = (4usize, 3usize);
            let n = nx + m;
            let mut a = vec![0.0; m * n];
            let mut b = vec![0.0; m];
            for i in 0..m {
                for j in 0..nx {
                    if r.next() < 0.7 {
                        a[i * n + j] = (r.next() * 7.0).floor() - 3.0;
                    }
                }
                a[i * n + nx + i] = 1.0;
                b[i] = (r.next() * 10.0).floor() - 2.0;
            }
            let mut l = vec![0.0; n];
            let mut u = vec![3.0; n];
            for i in 0..m {
                l[nx + i] = 0.0;
                u[nx + i] = if r.next() < 0.5 {
                    INF
                } else {
                    (r.next() * 8.0).floor()
                };
            }
            let is_int: Vec<bool> = (0..n).map(|j| j < nx).collect();
            let csc = SparseCols::from_dense(&a, m, n);
            // Enumerate the feasible integer points (slack determined by the row).
            let mut feas: Vec<Vec<f64>> = Vec::new();
            for code in 0..(4u32.pow(nx as u32)) {
                let x: Vec<f64> = (0..nx)
                    .map(|j| ((code / 4u32.pow(j as u32)) % 4) as f64)
                    .collect();
                let ok = (0..m).all(|i| {
                    let act: f64 = (0..nx).map(|j| a[i * n + j] * x[j]).sum();
                    let s = b[i] - act;
                    s >= l[nx + i] - 1e-9 && s <= u[nx + i] + 1e-9
                });
                if ok {
                    feas.push(x);
                }
            }
            let mut p = IncProp::new(&csc, m, n, &b, &is_int, &l, &u);
            let mut ok = true;
            let mut fixed: Vec<(usize, f64)> = Vec::new();
            for _ in 0..2 {
                let j = (r.next() * nx as f64) as usize % nx;
                let v = (r.next() * 4.0).floor();
                fixed.push((j, v));
                ok = p.set(j, v, v);
                if !ok {
                    break;
                }
            }
            let consistent: Vec<&Vec<f64>> = feas
                .iter()
                .filter(|x| fixed.iter().all(|&(j, v)| x[j] == v))
                .collect();
            if !ok {
                empty_verdicts += 1;
                assert!(
                    consistent.is_empty(),
                    "empty verdict, but {} feasible points remain",
                    consistent.len()
                );
                continue;
            }
            for j in 0..nx {
                if p.l[j] > 0.0 || p.u[j] < 3.0 {
                    tightenings += 1;
                }
            }
            for x in consistent {
                checked_points += 1;
                for j in 0..nx {
                    assert!(
                        x[j] >= p.l[j] - 1e-9 && x[j] <= p.u[j] + 1e-9,
                        "feasible point {x:?} cut by propagated box [{:?}, {:?}]",
                        &p.l[..nx],
                        &p.u[..nx]
                    );
                }
            }
        }
        eprintln!("IncProp: {checked_points} points, {empty_verdicts} empty verdicts, {tightenings} tightenings");
        assert!(checked_points > 500, "only {checked_points} points checked");
        assert!(
            empty_verdicts > 5 && tightenings > 50,
            "propagation never fired"
        );
    }
}

/// The ported HiGHS separators over a box with a column bounded only through the
/// objective (`DISCOPT_HIGHS_SEPA_CUTOFF_BOX`; measured on `gsvm2rl3`, where 61 such
/// columns made every `transform` refuse and every root and node round return 0 cuts).
#[cfg(test)]
mod sepa_cutoff_box_tests {
    use super::*;
    use crate::lp::highs_cutgen::bridge::{separate_node, NodeSepa, RootSeparation, StdFormRound};

    /// `min s + 0.6 z` s.t. `u + 100 z >= 1` (a big-M row, as in `gsvm2rl3`), `s >= u`,
    /// `s >= -u`, `z` binary, `u` free, `s >= 0`, in discopt's standard form (columns
    /// `z, u, s` then one slack per row). The LP optimum is `z = 0.01, u = s = 0`. Only an
    /// objective cutoff bounds `u`: with the incumbent [`INC`] = 1.5, `|u| <= s <= 1.5`,
    /// over which `u >= 1 - 2.5 z` is valid and cuts the LP point off.
    struct Toy {
        csc: SparseCols,
        b: Vec<f64>,
        c: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
        is_int: Vec<bool>,
        sol: crate::lp::simplex::LpSolve,
    }

    const M: usize = 3;
    const N: usize = 6;
    const NS: usize = 3;

    fn toy() -> Toy {
        #[rustfmt::skip]
        let a = vec![
            // z     u     s    sl0   sl1   sl2
          100.0,  1.0,  0.0, -1.0,  0.0,  0.0, // u + 100z - sl0 = 1
            0.0, -1.0,  1.0,  0.0, -1.0,  0.0, // s - u - sl1 = 0
            0.0,  1.0,  1.0,  0.0,  0.0, -1.0, // s + u - sl2 = 0
        ];
        let csc = SparseCols::from_dense(&a, M, N);
        let b = vec![1.0, 0.0, 0.0];
        let c = vec![0.6, 0.0, 1.0, 0.0, 0.0, 0.0];
        let l = vec![0.0, -INF, 0.0, 0.0, 0.0, 0.0];
        let u = vec![1.0, INF, INF, INF, INF, INF];
        let is_int = vec![true, false, false, false, false, false];
        let sol = solve_lp_root_csc(&csc, M, N, &c, &l, &u, &b, &SimplexOptions::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.obj - 0.006).abs() < 1e-9, "LP optimum {}", sol.obj);
        assert!((sol.x[0] - 0.01).abs() < 1e-9, "z = {}", sol.x[0]);
        Toy {
            csc,
            b,
            c,
            l,
            u,
            is_int,
            sol,
        }
    }

    fn round<'a>(t: &'a Toy, l: &'a [f64], u: &'a [f64]) -> StdFormRound<'a> {
        StdFormRound {
            csc: &t.csc,
            m: M,
            n: N,
            ns: NS,
            b: &t.b,
            l,
            u,
            is_int: &t.is_int,
            x: &t.sol.x,
            y: &t.sol.dual,
            basic_vars: &t.sol.basis.basic_vars,
            deadline: None,
            open_nodes: None,
            col_dual: None,
        }
    }

    fn cutoff_box(t: &Toy, inc: Option<f64>, obj_const: f64) -> Option<(Vec<f64>, Vec<f64>)> {
        sepa_cutoff_box(
            &t.csc, M, N, &t.l, &t.u, &t.b, &t.is_int, &t.c, inc, obj_const, 1e-9,
        )
    }

    /// The incumbent value the tests separate against.
    const INC: f64 = 1.5;

    /// Integer-feasible points no worse than [`INC`], which every cut must keep:
    /// `z = 1` with `u` across `[-0.9, 0.9]`, and `z = 0, u = 1`; `s = |u|`.
    const KEEP: [[f64; NS]; 5] = [
        [1.0, 0.0, 0.0],
        [1.0, -0.9, 0.9],
        [1.0, 0.9, 0.9],
        [0.0, 1.0, 1.0],
        [0.0, 1.5, 1.5],
    ];

    /// Every cut `coeffs . x >= rhs` holds at each [`KEEP`] point and the LP point
    /// violates it. Returns the executed comparisons (CLAUDE.md §6).
    fn assert_cuts(cuts: &[GomoryCut], x_lp: &[f64]) -> usize {
        let mut checks = 0;
        for k in cuts {
            let act = |x: &[f64]| -> f64 { (0..NS).map(|j| k.coeffs[j] * x[j]).sum() };
            for p in &KEEP {
                assert!(
                    act(p) >= k.rhs - 1e-9,
                    "cut {:?} >= {} cuts off {p:?}",
                    k.coeffs,
                    k.rhs
                );
                checks += 1;
            }
            assert!(
                act(x_lp) < k.rhs - 1e-6,
                "cut {:?} >= {} does not separate the LP point",
                k.coeffs,
                k.rhs
            );
            checks += 1;
        }
        checks
    }

    #[test]
    fn cutoff_box_bounds_the_objective_bounded_column() {
        let t = toy();
        assert!(
            cutoff_box(&t, None, 0.0).is_none(),
            "no incumbent, no cutoff box"
        );
        let (gl, gu) = cutoff_box(&t, Some(INC), 0.0).expect("the incumbent stays in the box");
        assert!(
            gl[1] >= -INC - 1e-9 && gu[1] <= INC + 1e-9,
            "u in [{}, {}]",
            gl[1],
            gu[1]
        );
        assert!(gu[2] <= INC + 1e-9, "s <= {}", gu[2]);
        assert!(
            gl[0] == 0.0 && gu[0] == 1.0,
            "z must stay free: [{}, {}]",
            gl[0],
            gu[0]
        );
        for j in 0..N {
            assert!(gl[j] >= t.l[j] && gu[j] <= t.u[j], "column {j} loosened");
        }
        // The cutoff is `incumbent - obj_const`.
        let (_, gu2) = cutoff_box(&t, Some(INC + 1.0), 1.0).unwrap();
        assert!(gu2[2] <= INC + 1e-9, "s <= {}", gu2[2]);
        // A cutoff below every integer point empties the box: nothing to separate for.
        assert!(cutoff_box(&t, Some(0.5), 0.0).is_none());
    }

    #[test]
    fn root_round_separates_only_over_the_cutoff_box() {
        let t = toy();
        // The global box: `u` is free, so every aggregation holding it is refused.
        let mut raw = RootSeparation::new(NS, M, 7, false);
        assert_eq!(raw.round(&round(&t, &t.l, &t.u)).generated, 0);
        let (gl, gu) = cutoff_box(&t, Some(INC), 0.0).unwrap();
        let mut hs = RootSeparation::new(NS, M, 7, false);
        let rc = hs.round(&round(&t, &gl, &gu));
        assert!(rc.generated > 0, "no cut over the cutoff box");
        let cuts: Vec<GomoryCut> = rc.cuts.into_iter().map(|(_, k)| k).collect();
        assert!(assert_cuts(&cuts, &t.sol.x) > 0, "no cut selected");
    }

    #[test]
    fn node_round_separates_only_over_the_cutoff_box() {
        let t = toy();
        let p = NodeSepa {
            node_l: &t.l[..NS],
            node_u: &t.u[..NS],
            model_rows: M,
            model_nnz: 7,
            vbounds: None,
            seed: 0,
            top_level: false,
            max_cuts: 10,
        };
        assert!(separate_node(&round(&t, &t.l, &t.u), &p).is_empty());
        let (gl, gu) = cutoff_box(&t, Some(INC), 0.0).unwrap();
        let cuts = separate_node(&round(&t, &gl, &gu), &p);
        assert!(
            assert_cuts(&cuts, &t.sol.x) > 0,
            "no node cut over the cutoff box"
        );
    }
}

/// The clique separator in the ported root separation (#2225): a set-packing model the
/// LP cannot see through (pairwise conflicts only) gets its clique cut.
#[cfg(test)]
mod sepa_clique_tests {
    use super::*;
    use crate::lp::highs_cutgen::bridge::{RootSeparation, StdFormRound};

    /// `max x0 + x1 + x2` over binaries with the three pairwise rows `x_i + x_j <= 1`
    /// (a triangle of conflicts), in standard form: `x_i + x_j - s_k = 0`, `s_k <= 1`.
    /// The LP optimum is `x = (1/2, 1/2, 1/2)`; the clique `x0 + x1 + x2 <= 1` cuts it off.
    #[test]
    fn root_round_separates_the_triangle_clique() {
        const M: usize = 3;
        const N: usize = 6;
        const NS: usize = 3;
        #[rustfmt::skip]
        let a = vec![
            1.0, 1.0, 0.0, -1.0,  0.0,  0.0,
            1.0, 0.0, 1.0,  0.0, -1.0,  0.0,
            0.0, 1.0, 1.0,  0.0,  0.0, -1.0,
        ];
        let csc = SparseCols::from_dense(&a, M, N);
        let b = vec![0.0; M];
        let c = vec![-1.0, -1.0, -1.0, 0.0, 0.0, 0.0];
        let l = vec![0.0, 0.0, 0.0, -INF, -INF, -INF];
        let u = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let is_int = vec![true, true, true, false, false, false];
        let sol = solve_lp_root_csc(&csc, M, N, &c, &l, &u, &b, &SimplexOptions::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.obj + 1.5).abs() < 1e-9, "LP optimum {}", sol.obj);
        let mut hs = RootSeparation::new(NS, M, 6, false);
        let rc = hs.round(&StdFormRound {
            csc: &csc,
            m: M,
            n: N,
            ns: NS,
            b: &b,
            l: &l,
            u: &u,
            is_int: &is_int,
            x: &sol.x,
            y: &sol.dual,
            basic_vars: &sol.basis.basic_vars,
            deadline: None,
            open_nodes: None,
            col_dual: None,
        });
        // Every binary point satisfying the rows: 0 and the unit vectors.
        let keep: [[f64; NS]; 4] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mut checks = 0usize;
        let mut clique = false;
        for (_, k) in &rc.cuts {
            let act = |x: &[f64]| -> f64 { (0..NS).map(|j| k.coeffs[j] * x[j]).sum() };
            for p in &keep {
                assert!(
                    act(p) >= k.rhs - 1e-9,
                    "cut {:?} >= {} cuts off {p:?}",
                    k.coeffs,
                    k.rhs
                );
                checks += 1;
            }
            assert!(
                act(&sol.x) < k.rhs - 1e-6,
                "cut does not separate the LP point"
            );
            clique |= k.coeffs[..NS] == [-1.0, -1.0, -1.0] && k.rhs == -1.0;
        }
        assert!(clique, "no clique cut among {:?}", rc.cuts);
        assert!(checks >= 4, "only {checks} checks");
    }
}

/// `DISCOPT_HIGHS_SEPA_ROOT_PROBE`: root probing's cuts (global bounds from presolve
/// probing, implied-bound cuts of the LP's fractional binaries) keep every feasible
/// point of random small programs, found by enumeration, and probing never calls a
/// feasible program infeasible.
#[cfg(test)]
mod root_probe_tests {
    use super::*;
    use crate::lp::highs_cutgen::bridge::{RootSeparation, StdFormRound};

    const M: usize = 4;
    const NS: usize = 6;
    const N: usize = NS + M;
    /// Columns 0..4 binary, 4 integer in [0, 3], 5 continuous in [0, 2].
    const NBIN: usize = 4;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn int(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % ((hi - lo + 1) as u64)) as i64
        }
    }

    /// The interval of the continuous column (bounds `[0, 2]`) that satisfies every
    /// row `lo <= a z + a5 y <= hi` with the integer part `z` fixed, or `None`.
    fn y_range(a: &[[f64; NS]], lo: &[f64], hi: &[f64], z: &[f64]) -> Option<(f64, f64)> {
        let (mut ylo, mut yhi) = (0.0f64, 2.0f64);
        for i in 0..M {
            let act: f64 = (0..NS - 1).map(|j| a[i][j] * z[j]).sum();
            let c = a[i][NS - 1];
            let (r_lo, r_hi) = (lo[i] - act, hi[i] - act);
            if c == 0.0 {
                if r_lo > 1e-9 || r_hi < -1e-9 {
                    return None;
                }
            } else if c > 0.0 {
                ylo = ylo.max(r_lo / c);
                yhi = yhi.min(r_hi / c);
            } else {
                ylo = ylo.max(r_hi / c);
                yhi = yhi.min(r_lo / c);
            }
        }
        (ylo <= yhi + 1e-9).then_some((ylo, yhi.max(ylo)))
    }

    #[test]
    fn root_probe_cuts_keep_every_feasible_point() {
        let (mut checks, mut probe_cuts, mut feasible_models) = (0usize, 0usize, 0usize);
        for seed in 0..400u64 {
            let mut g = Lcg(seed.wrapping_mul(0x9E3779B97F4A7C15) + 1);
            let mut a = [[0.0f64; NS]; M];
            let (mut lo, mut hi) = (vec![0.0; M], vec![0.0; M]);
            for i in 0..M {
                for j in 0..NS {
                    if g.int(0, 2) > 0 {
                        a[i][j] = g.int(-3, 3) as f64;
                    }
                }
                let (x, y) = (g.int(-4, 4) as f64, g.int(-4, 4) as f64);
                lo[i] = if g.int(0, 2) == 0 { -INF } else { x.min(y) };
                hi[i] = x.max(y) + g.int(0, 1) as f64;
            }
            // Standard form `a x - s = 0`, `s` in `[lo, hi]`.
            let mut dense = vec![0.0; M * N];
            for i in 0..M {
                for j in 0..NS {
                    dense[i * N + j] = a[i][j];
                }
                dense[i * N + NS + i] = -1.0;
            }
            let csc = SparseCols::from_dense(&dense, M, N);
            let b = vec![0.0; M];
            let mut l = vec![0.0; N];
            let mut u = vec![1.0, 1.0, 1.0, 1.0, 3.0, 2.0];
            u.extend(hi.iter().copied());
            for i in 0..M {
                l[NS + i] = lo[i];
            }
            let mut c: Vec<f64> = (0..NS).map(|_| g.int(-5, 5) as f64).collect();
            c.extend(vec![0.0; M]);
            let is_int: Vec<bool> = (0..N).map(|j| j < NS - 1).collect();
            let sol = solve_lp_root_csc(&csc, M, N, &c, &l, &u, &b, &SimplexOptions::default());
            if sol.status != LpStatus::Optimal {
                continue;
            }
            // Every feasible point, as the continuous column's interval per integer part.
            let mut keep: Vec<([f64; NS], f64, f64)> = Vec::new();
            for bits in 0..(1u32 << NBIN) {
                for k in 0..4 {
                    let mut z = [0.0f64; NS];
                    for (j, zj) in z.iter_mut().enumerate().take(NBIN) {
                        *zj = ((bits >> j) & 1) as f64;
                    }
                    z[NBIN] = k as f64;
                    if let Some((y0, y1)) = y_range(&a, &lo, &hi, &z) {
                        keep.push((z, y0, y1));
                    }
                }
            }
            let mut hs = RootSeparation::new(NS, M, M * NS, false);
            hs.set_root_probe(true);
            for _ in 0..3 {
                hs.round(&StdFormRound {
                    csc: &csc,
                    m: M,
                    n: N,
                    ns: NS,
                    b: &b,
                    l: &l,
                    u: &u,
                    is_int: &is_int,
                    x: &sol.x,
                    y: &sol.dual,
                    basic_vars: &sol.basis.basic_vars,
                    deadline: None,
                    open_nodes: None,
                    col_dual: None,
                });
            }
            if keep.is_empty() {
                continue;
            }
            feasible_models += 1;
            assert!(
                !hs.root_probe_infeasible(),
                "seed {seed}: probing called a feasible program infeasible"
            );
            probe_cuts += hs.root_probe_cuts;
            for k in hs.export_cuts() {
                for (z, y0, y1) in &keep {
                    for y in [*y0, *y1] {
                        let mut p = *z;
                        p[NS - 1] = y;
                        let act: f64 = (0..NS).map(|j| k.coeffs[j] * p[j]).sum();
                        assert!(
                            act >= k.rhs - 1e-6 * (1.0 + k.rhs.abs()),
                            "seed {seed}: cut {:?} >= {} cuts off {p:?}",
                            k.coeffs,
                            k.rhs
                        );
                        checks += 1;
                    }
                }
            }
        }
        // CLAUDE.md §6: the probe fired.
        assert!(
            feasible_models > 50,
            "only {feasible_models} feasible programs"
        );
        assert!(probe_cuts > 0, "root probing added no cut");
        assert!(checks > 1000, "only {checks} checks");
        eprintln!(
            "root_probe: {feasible_models} programs, {probe_cuts} probe cuts, {checks} checks"
        );
    }
}

/// Status edge-case matrix (S1 of the 2026-11-14 review): small MILPs with answers
/// known by enumeration, each solved plain, without heuristics, and seeded with the
/// optimum, a worse feasible point and an infeasible point, through the production
/// entry (`solve_milp`, presolve included). Every new heuristic or incumbent path
/// must keep these green; the `Optimal 0` on a seeded unbounded MILP (`7207bbb6`) is
/// the class this guards.
#[cfg(test)]
mod status_matrix {
    use super::sparse_milp_diff::Case;
    use super::*;

    const BIG: f64 = 1e20;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn int(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % ((hi - lo + 1) as u64)) as i64
        }
    }

    /// A random pure-integer instance: `k` integers in small boxes, `rows` rows of
    /// sense `<=`, `>=` or `=`, slacks after the structurals.
    struct Inst {
        case: Case,
        rows: Vec<(Vec<f64>, char, f64)>,
        lo: Vec<i64>,
        hi: Vec<i64>,
        c: Vec<f64>,
    }

    fn gen(rng: &mut Lcg) -> Inst {
        let k = rng.int(2, 4) as usize;
        let m = rng.int(1, 3) as usize;
        let lo: Vec<i64> = (0..k).map(|_| rng.int(-2, 0)).collect();
        let hi: Vec<i64> = lo.iter().map(|&l| l + rng.int(1, 4)).collect();
        let target: Vec<i64> = (0..k).map(|j| rng.int(lo[j], hi[j])).collect();
        let zero_obj = rng.int(0, 9) == 0;
        let c: Vec<f64> = (0..k)
            .map(|_| if zero_obj { 0.0 } else { rng.int(-3, 3) as f64 })
            .collect();
        let mut rows = Vec::new();
        for _ in 0..m {
            let a: Vec<f64> = (0..k).map(|_| rng.int(-3, 3) as f64).collect();
            let act: f64 = a.iter().zip(&target).map(|(x, &t)| x * t as f64).sum();
            let sense = ['<', '>', '='][rng.int(0, 2) as usize];
            // Sometimes push the right-hand side past the box: an infeasible row.
            let shift = if rng.int(0, 7) == 0 { 40.0 } else { 0.0 };
            let rhs = match sense {
                '<' => act + rng.int(0, 2) as f64 - shift,
                '>' => act - rng.int(0, 2) as f64 + shift,
                _ => act + if shift > 0.0 { 0.5 } else { 0.0 },
            };
            rows.push((a, sense, rhs));
        }
        let ns = k;
        let slacks: Vec<usize> = (0..m).filter(|&i| rows[i].1 != '=').collect();
        let n = ns + slacks.len();
        let mut a = vec![0.0; m * n];
        let (mut l, mut u) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for j in 0..k {
            l.push(lo[j] as f64);
            u.push(hi[j] as f64);
        }
        for (i, (row, sense, _)) in rows.iter().enumerate() {
            for j in 0..k {
                a[i * n + j] = row[j];
            }
            if let Some(p) = slacks.iter().position(|&s| s == i) {
                a[i * n + ns + p] = 1.0;
                // a x + s = rhs: `<=` means s >= 0, `>=` means s <= 0.
                if *sense == '<' {
                    l.push(0.0);
                    u.push(BIG);
                } else {
                    l.push(-BIG);
                    u.push(0.0);
                }
            }
        }
        let mut cfull = c.clone();
        cfull.resize(n, 0.0);
        let case = Case {
            name: "random",
            a,
            m,
            n,
            c: cfull,
            l,
            u,
            b: rows.iter().map(|r| r.2).collect(),
            ns,
            int_cols: (0..k).collect(),
        };
        Inst {
            case,
            rows,
            lo,
            hi,
            c,
        }
    }

    fn feasible(inst: &Inst, x: &[f64]) -> bool {
        inst.rows.iter().all(|(a, sense, rhs)| {
            let act: f64 = a.iter().zip(x).map(|(p, q)| p * q).sum();
            match sense {
                '<' => act <= rhs + 1e-9,
                '>' => act >= rhs - 1e-9,
                _ => (act - rhs).abs() <= 1e-9,
            }
        })
    }

    /// Every integer point of the box, feasible ones with their objective.
    fn enumerate(inst: &Inst) -> (Vec<(Vec<f64>, f64)>, Vec<Vec<f64>>) {
        let k = inst.lo.len();
        let (mut feas, mut infeas) = (Vec::new(), Vec::new());
        let mut x: Vec<i64> = inst.lo.clone();
        loop {
            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            if feasible(inst, &xf) {
                let obj = xf.iter().zip(&inst.c).map(|(p, q)| p * q).sum();
                feas.push((xf, obj));
            } else {
                infeas.push(xf);
            }
            let mut j = 0;
            loop {
                if j == k {
                    return (feas, infeas);
                }
                if x[j] < inst.hi[j] {
                    x[j] += 1;
                    break;
                }
                x[j] = inst.lo[j];
                j += 1;
            }
        }
    }

    #[test]
    fn random_milps_match_enumeration_seeded_and_unseeded() {
        let mut rng = Lcg(2026_11_14);
        let (mut checked, mut infeasible_seen, mut seeded_bad) = (0usize, 0usize, 0usize);
        for t in 0..250 {
            let inst = gen(&mut rng);
            let (feas, infeas) = enumerate(&inst);
            let best = feas.iter().min_by(|p, q| p.1.total_cmp(&q.1)).cloned();
            let worst = feas.iter().max_by(|p, q| p.1.total_cmp(&q.1)).cloned();
            let mut variants: Vec<(&str, MilpOptions)> = Vec::new();
            variants.push(("plain", inst.case.opts()));
            let mut o = inst.case.opts();
            o.heuristics = false;
            variants.push(("no-heuristics", o));
            if let Some((x, _)) = &best {
                let mut o = inst.case.opts();
                o.initial_incumbent = Some(x.clone());
                variants.push(("seed-optimum", o));
            }
            if let Some((x, _)) = &worst {
                let mut o = inst.case.opts();
                o.initial_incumbent = Some(x.clone());
                variants.push(("seed-worse", o));
            }
            if let Some(x) = infeas.first() {
                let mut o = inst.case.opts();
                o.initial_incumbent = Some(x.clone());
                variants.push(("seed-infeasible", o));
                seeded_bad += 1;
            }
            for (label, opts) in variants {
                let r = solve_milp(&inst.case.dense_view(), &inst.case.b, 0.0, &opts);
                match &best {
                    None => {
                        assert_eq!(r.status, MilpStatus::Infeasible, "#{t} {label}");
                        infeasible_seen += 1;
                    }
                    Some((_, opt)) => {
                        assert_eq!(r.status, MilpStatus::Optimal, "#{t} {label}");
                        let tol = 1e-6 * (1.0 + opt.abs());
                        assert!(
                            (r.obj - opt).abs() <= tol,
                            "#{t} {label}: obj {} vs {opt}",
                            r.obj
                        );
                        assert!(
                            r.bound <= opt + tol,
                            "#{t} {label}: bound {} past {opt}",
                            r.bound
                        );
                        let x = &r.x[..inst.lo.len()];
                        assert!(
                            x.iter().all(|v| (v - v.round()).abs() <= 1e-6),
                            "#{t} {label}"
                        );
                        let xr: Vec<f64> = x.iter().map(|v| v.round()).collect();
                        assert!(feasible(&inst, &xr), "#{t} {label}: point infeasible");
                    }
                }
                checked += 1;
            }
        }
        assert!(checked >= 1000, "only {checked} solves checked");
        assert!(
            infeasible_seen > 0 && seeded_bad > 0,
            "{infeasible_seen} / {seeded_bad}"
        );
    }

    fn case(
        a: Vec<f64>,
        m: usize,
        n: usize,
        c: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
        b: Vec<f64>,
        ns: usize,
        ints: Vec<usize>,
    ) -> Case {
        Case {
            name: "hand",
            a,
            m,
            n,
            c,
            l,
            u,
            b,
            ns,
            int_cols: ints,
        }
    }

    /// Hand-built statuses, plain and seeded.
    #[test]
    fn hand_built_statuses_hold_with_and_without_a_seed() {
        let mut checked = 0;
        // All columns fixed by their bounds: x0 = 2, x1 = -1; min x0 + x1 = 1.
        let fixed = case(
            vec![1.0, 1.0, 1.0],
            1,
            3,
            vec![1.0, 1.0, 0.0],
            vec![2.0, -1.0, 0.0],
            vec![2.0, -1.0, BIG],
            vec![5.0],
            2,
            vec![0, 1],
        );
        // Zero objective on a feasible box: any feasible point, value 0.
        let zero = case(
            vec![1.0, 1.0, 1.0],
            1,
            3,
            vec![0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![3.0, 3.0, BIG],
            vec![4.0],
            2,
            vec![0, 1],
        );
        // Integer-infeasible with an LP-feasible bounded relaxation: 2 x0 = 1.
        let parity = case(
            vec![2.0],
            1,
            1,
            vec![1.0],
            vec![-5.0],
            vec![5.0],
            vec![1.0],
            1,
            vec![0],
        );
        // A row presolve removes entirely (0 x0 + s = 1, s >= 0) and min x0 on [1, 4].
        let empty_row = case(
            vec![0.0, 1.0],
            1,
            2,
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![4.0, BIG],
            vec![1.0],
            1,
            vec![0],
        );
        let cases: [(&Case, Option<f64>, Vec<Vec<f64>>); 4] = [
            (&fixed, Some(1.0), vec![vec![2.0, -1.0]]),
            (&zero, Some(0.0), vec![vec![1.0, 1.0], vec![9.0, 9.0]]),
            (&parity, None, vec![vec![0.0], vec![1.0]]),
            (&empty_row, Some(1.0), vec![vec![3.0], vec![0.0]]),
        ];
        for (cs, want, seeds) in cases.iter() {
            let mut variants = vec![cs.opts()];
            for sd in seeds {
                let mut o = cs.opts();
                o.initial_incumbent = Some(sd.clone());
                variants.push(o);
            }
            for o in variants {
                let r = solve_milp(&cs.dense_view(), &cs.b, 0.0, &o);
                match want {
                    Some(v) => {
                        assert_eq!(r.status, MilpStatus::Optimal);
                        assert!((r.obj - v).abs() <= 1e-9, "obj {} vs {v}", r.obj);
                    }
                    None => assert_eq!(r.status, MilpStatus::Infeasible),
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 4 + 1 + 2 + 2 + 2);
    }

    /// LP relaxation unbounded but no integer point at all: `2 x0 - 2 x1 = 1`, both
    /// integer and free, `min x0`. `Unbounded` claims a feasible point exists; before
    /// `settle_unbounded` the engine returned it here.
    #[test]
    fn lp_unbounded_integer_infeasible_is_not_reported_as_unbounded() {
        let cs = case(
            vec![2.0, -2.0],
            1,
            2,
            vec![1.0, 0.0],
            vec![-BIG, -BIG],
            vec![BIG, BIG],
            vec![1.0],
            2,
            vec![0, 1],
        );
        let r = solve_milp(&cs.dense_view(), &cs.b, 0.0, &cs.opts());
        // Branching alone cannot prove `2 x0 - 2 x1 = 1` empty over free integers
        // (that takes a gcd argument), so either verdict short of a claim is right.
        assert!(
            matches!(r.status, MilpStatus::Infeasible | MilpStatus::NodeLimit),
            "{:?}",
            r.status
        );
        assert_eq!(r.obj, f64::INFINITY);
        // An even right-hand side: `2 x0 - 2 x1 = 2` has integer points, so the
        // unbounded relaxation does make the MILP unbounded, seeded or not.
        let ok = case(
            vec![2.0, -2.0],
            1,
            2,
            vec![1.0, 0.0],
            vec![-BIG, -BIG],
            vec![BIG, BIG],
            vec![2.0],
            2,
            vec![0, 1],
        );
        let mut seeded = ok.opts();
        seeded.initial_incumbent = Some(vec![1.0, 0.0]);
        for o in [ok.opts(), seeded] {
            let r = solve_milp(&ok.dense_view(), &ok.b, 0.0, &o);
            assert_eq!(r.status, MilpStatus::Unbounded);
            assert_eq!(r.obj, f64::INFINITY);
        }
    }
}

#[cfg(test)]
mod submip_work_tests {
    use super::*;

    #[test]
    fn a_capped_sub_mip_keeps_the_point_it_found() {
        // trento1 / tinui (#2220): a sub-MIP that found a point and then hit its cap.
        assert!(found_point(MilpStatus::NodeLimit, 610.29));
        assert!(!found_point(MilpStatus::NodeLimit, f64::INFINITY));
        assert!(found_point(MilpStatus::Feasible, 1.0));
        assert!(found_point(MilpStatus::Optimal, 1.0));
        assert!(!found_point(MilpStatus::Infeasible, 1.0));
        assert!(!found_point(MilpStatus::Unbounded, f64::NEG_INFINITY));
    }

    #[test]
    fn a_nested_sub_mip_gets_a_quarter_of_what_is_left() {
        // air04 (#2220): the nested sub-MIP took its parent's whole budget.
        assert_eq!(nested_work_budget(1000), 1000); // top level: the full budget
        let (_s, _o) = crate::work::Scope::new_solve(Some(crate::work::Limit {
            units: 1000,
            weight: [0, 1, 0],
        }));
        assert_eq!(nested_work_budget(1000), 250);
        crate::work::add(crate::work::Kind::Lu, 600);
        assert_eq!(nested_work_budget(1000), 100);
        assert_eq!(nested_work_budget(50), 50);
        crate::work::add(crate::work::Kind::Lu, 400);
        assert_eq!(nested_work_budget(1000), 0);
    }
}

/// #2223 — a debug-hook `Stop` is a limit, never an emptiness proof.
///
/// The hook stop at `AfterSelect` fires after `export_batch` has popped the batch
/// and marked it `Evaluated`. Before #2223 the driver broke out without putting
/// those nodes back, so a stop in a search with no incumbent left an "empty" tree
/// and `decide_status` returned `Infeasible` — a false certificate, exactly the
/// C-2 shape. Every test asserts the hook actually fired and stopped the search
/// (CLAUDE.md §6) before asserting the verdict.
#[cfg(test)]
mod hook_stop_2223 {
    use super::*;
    use crate::lp::simplex::sparse::SparseCols;
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub(super) fn opts(ns: usize, int_cols: Vec<usize>) -> MilpOptions {
        MilpOptions {
            n_struct: ns,
            integer_cols: int_cols,
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_work: None,
            max_nodes: 100_000,
            max_open_nodes: None,
            time_limit_s: None,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            rel_gap_max_abs: false,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            sym_dynamic: None,
            sym_orbital: None,
            sym_orbitopal: None,
            extend_no_incumbent_s: None,
            gap_tol: 1e-9,
            abs_gap_tol: None,
            root_cuts: 16,
            cut_rounds: 3,
            gmi_cuts: true,
            cmir_cuts: false,
            cut_select: true,
            node_cuts: true,
            max_pool_cuts: 500,
            heuristics: true,
            presolve: true,
            strong_branch: true,
            node_propagation: true,
            reduced_cost_fixing: true,
            sb_max_cands: 8,
            sb_node_budget: 1024,
            initial_incumbent: None,
            node_hook_rounds: 0,
            node_hook_cut_cap: 0,
            root_cut_time_s: None,
            root_cut_noinc_time_s: None,
            relaxable_rows: None,
            batched_search: false,
            root_cut_prune: true,
            simplex: SimplexOptions::default(),
        }
    }

    /// Stops at the `k`-th `AfterSelect` check-in (1-based); counts check-ins and
    /// whether it actually returned `Stop`.
    struct StopAt {
        k: usize,
        seen: AtomicUsize,
        stopped: AtomicUsize,
    }

    impl StopAt {
        fn new(k: usize) -> Self {
            StopAt {
                k,
                seen: AtomicUsize::new(0),
                stopped: AtomicUsize::new(0),
            }
        }
    }

    impl MilpDebugHook for StopAt {
        fn checkpoint(&self, s: &MilpDebugState<'_>) -> MilpDebugControl {
            if s.checkpoint != MilpCheckpoint::AfterSelect {
                return MilpDebugControl::Continue;
            }
            let n = self.seen.fetch_add(1, Ordering::SeqCst) + 1;
            if n >= self.k {
                self.stopped.fetch_add(1, Ordering::SeqCst);
                MilpDebugControl::Stop
            } else {
                MilpDebugControl::Continue
            }
        }
    }

    /// Accepts every point: turns the lazy single-tree machinery on (which keeps the
    /// batched search, the route the OA master runs on) without changing the model.
    struct AcceptAll;
    impl MilpLazyHook for AcceptAll {
        fn separate(&self, _x: &[f64]) -> MilpLazyVerdict {
            MilpLazyVerdict::Accept
        }
    }

    /// The lazy constraint `x + y <= 3`, as `-x - y >= -3`.
    struct SumAtMostThree {
        calls: AtomicUsize,
    }
    impl MilpLazyHook for SumAtMostThree {
        fn separate(&self, x: &[f64]) -> MilpLazyVerdict {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if x[0] + x[1] > 3.0 + 1e-9 {
                MilpLazyVerdict::Reject(vec![GomoryCut {
                    coeffs: vec![-1.0, -1.0],
                    rhs: -3.0,
                }])
            } else {
                MilpLazyVerdict::Accept
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        a: &[f64],
        m: usize,
        n: usize,
        c: &[f64],
        l: &[f64],
        u: &[f64],
        b: &[f64],
        o: &MilpOptions,
        hook: Option<&dyn MilpDebugHook>,
        lazy: Option<&dyn MilpLazyHook>,
    ) -> MilpResult {
        solve_milp_node_hooked(
            SparseCols::from_dense(a, m, n),
            m,
            n,
            c,
            l,
            u,
            b,
            0.0,
            o,
            hook,
            lazy,
            None,
        )
    }

    /// `min -x - y`, `x, y ∈ {0..3}`, `x + y <= 4.5` (slack column `s`), lazy
    /// `x + y <= 3`. Optimum `-3`. A stop at the first check-in (the root batch,
    /// no incumbent yet) was reported `Infeasible` before #2223.
    #[test]
    fn hook_stop_without_incumbent_is_a_limit_not_infeasible_2223() {
        let (m, n) = (1, 3);
        let a = [1.0, 1.0, 1.0];
        let c = [-1.0, -1.0, 0.0];
        let l = [0.0, 0.0, 0.0];
        let u = [3.0, 3.0, INF];
        let b = [4.5];
        let o = opts(2, vec![0, 1]);
        // Unstopped control: the lazy constraint binds and the answer is certified.
        let sep0 = SumAtMostThree {
            calls: AtomicUsize::new(0),
        };
        let base = run(&a, m, n, &c, &l, &u, &b, &o, None, Some(&sep0));
        assert_eq!(base.status, MilpStatus::Optimal, "control status");
        assert!((base.obj + 3.0).abs() < 1e-9, "control obj {}", base.obj);
        let mut stops = 0usize;
        for k in 1..=3 {
            let sep = SumAtMostThree {
                calls: AtomicUsize::new(0),
            };
            let hook = StopAt::new(k);
            let r = run(&a, m, n, &c, &l, &u, &b, &o, Some(&hook), Some(&sep));
            if hook.stopped.load(Ordering::SeqCst) == 0 {
                // The search ended before the k-th check-in: it must then be the control.
                assert_eq!(r.status, MilpStatus::Optimal, "k={k} unstopped status");
                continue;
            }
            stops += 1;
            // #2239: the result names the debugger stop.
            assert_eq!(r.stop, MilpStop::Interrupted, "k={k}: stop reason");
            assert_ne!(
                r.status,
                MilpStatus::Infeasible,
                "k={k}: a hook stop was reported as an infeasibility proof"
            );
            assert_ne!(r.status, MilpStatus::Optimal, "k={k}: a stop certified");
            assert!(
                r.bound <= -3.0 + 1e-9,
                "k={k}: stopped bound {} above the optimum -3",
                r.bound
            );
            if r.obj.is_finite() {
                assert!(
                    r.x[0] + r.x[1] <= 3.0 + 1e-9,
                    "k={k}: vetoed point returned"
                );
            } else {
                assert_eq!(r.status, MilpStatus::NodeLimit, "k={k}: no-incumbent stop");
            }
        }
        assert!(
            stops >= 1,
            "no k stopped the search: the test exercised nothing"
        );
    }

    /// Random small knapsacks (min, integer in `[0, 3]`) under an accept-all lazy
    /// hook, stopped at the `k`-th check-in for every `k` until the search finishes
    /// on its own. The stopped bound must never exceed the true optimum, no stop
    /// may read as `Infeasible`, and both a stop with and one without an incumbent
    /// must have been exercised.
    #[test]
    fn hook_stop_bound_is_valid_2223() {
        let mut seed: u64 = 2223;
        let mut rnd = move |lo: u64, hi: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (seed >> 33) % (hi - lo)
        };
        let (mut cmp, mut with_inc, mut without_inc) = (0usize, 0usize, 0usize);
        for _inst in 0..6 {
            let (ns, m) = (10usize, 4usize);
            let n = ns + m;
            let mut a = vec![0.0; m * n];
            let mut b = vec![0.0; m];
            for i in 0..m {
                for j in 0..ns {
                    a[i * n + j] = rnd(1, 30) as f64;
                }
                a[i * n + ns + i] = 1.0;
                b[i] = (0..ns).map(|j| a[i * n + j]).sum::<f64>() * 0.37 + 0.5;
            }
            let mut c = vec![0.0; n];
            for cj in c.iter_mut().take(ns) {
                *cj = -(rnd(5, 40) as f64);
            }
            let l = vec![0.0; n];
            let mut u = vec![3.0; n];
            for uj in u.iter_mut().skip(ns) {
                *uj = INF;
            }
            let o = opts(ns, (0..ns).collect());
            let base = run(&a, m, n, &c, &l, &u, &b, &o, None, Some(&AcceptAll));
            assert_eq!(base.status, MilpStatus::Optimal, "reference status");
            let opt = base.obj;
            for k in 1..=60 {
                let hook = StopAt::new(k);
                let r = run(&a, m, n, &c, &l, &u, &b, &o, Some(&hook), Some(&AcceptAll));
                if hook.stopped.load(Ordering::SeqCst) == 0 {
                    assert_eq!(r.status, MilpStatus::Optimal, "unstopped k={k}");
                    assert!((r.obj - opt).abs() <= 1e-6 * opt.abs().max(1.0));
                    break;
                }
                assert_ne!(r.status, MilpStatus::Infeasible, "stop read as Infeasible");
                assert_ne!(r.status, MilpStatus::Optimal, "a stop certified");
                if r.obj.is_finite() {
                    with_inc += 1;
                    assert!(
                        r.obj >= opt - 1e-6 * opt.abs().max(1.0),
                        "incumbent below opt"
                    );
                } else {
                    without_inc += 1;
                }
                if r.bound.is_finite() {
                    cmp += 1;
                    assert!(
                        r.bound <= opt + 1e-6 * opt.abs().max(1.0),
                        "k={k}: stopped bound {} above the optimum {opt}",
                        r.bound
                    );
                }
            }
        }
        assert!(cmp > 0, "no finite stopped bound was compared");
        assert!(with_inc > 0, "no stop with an incumbent was exercised");
        assert!(
            without_inc > 0,
            "no stop without an incumbent was exercised"
        );
    }
}

/// #2239: `MilpResult::stop` names the budget that ended the search, on both the
/// HiGHS-design route and the batched search. `MilpStatus::NodeLimit` is returned for
/// every budget alike, so a caller labelling a no-incumbent exit had nothing else to go
/// on and called a node-capped run `time_limit`.
#[cfg(test)]
mod stop_reason_2239 {
    use super::hook_stop_2223::opts;
    use super::*;
    use crate::lp::simplex::sparse::SparseCols;

    /// An infeasible market split: `sum a_i x_i = 357`, `x` binary. No subset of `A`
    /// sums to 357 (checked by enumerating subset sums), but the LP relaxation is
    /// feasible everywhere near the root, so the search holds no incumbent and needs
    /// many nodes to prove infeasibility.
    const A: [f64; 12] = [
        37.0, 41.0, 43.0, 47.0, 53.0, 59.0, 61.0, 67.0, 71.0, 73.0, 79.0, 83.0,
    ];

    fn solve(o: &MilpOptions, highs_route: bool) -> MilpResult {
        let n = A.len();
        let c: Vec<f64> = (0..n).map(|j| (j % 3) as f64 - 1.0).collect();
        let l = vec![0.0; n];
        let u = vec![1.0; n];
        let mut o = o.clone();
        o.batched_search = !highs_route;
        FORCE_HIGHS_MIP_SEARCH.with(|f| f.set(Some(highs_route)));
        let r = solve_milp_node_hooked(
            SparseCols::from_dense(&A, 1, n),
            1,
            n,
            &c,
            &l,
            &u,
            &[357.0],
            0.0,
            &o,
            None,
            None,
            None,
        );
        FORCE_HIGHS_MIP_SEARCH.with(|f| f.set(None));
        r
    }

    fn base() -> MilpOptions {
        opts(A.len(), (0..A.len()).collect())
    }

    #[test]
    fn each_budget_is_named() {
        let mut checked = 0usize;
        for highs_route in [true, false] {
            let tag = if highs_route { "highs" } else { "batched" };
            // Control: unlimited, the search proves infeasibility with no budget hit.
            let r = solve(&base(), highs_route);
            assert_eq!(r.status, MilpStatus::Infeasible, "{tag}: control status");
            assert_eq!(r.stop, MilpStop::None, "{tag}: control stop");
            assert!(
                r.nodes > 3,
                "{tag}: control needs a tree ({} nodes)",
                r.nodes
            );
            checked += 1;

            // The node cap.
            let mut o = base();
            o.max_nodes = 3;
            let r = solve(&o, highs_route);
            assert_eq!(r.status, MilpStatus::NodeLimit, "{tag}: node-cap status");
            assert_eq!(r.stop, MilpStop::Nodes, "{tag}: node-cap stop");
            checked += 1;

            // The wall clock, already spent; no node cap. `Some(0.0)` stops before the
            // first node only because both routes test the clock with `>=`
            // (`t_start.elapsed() >= tl` in the batched loop, `now >= deadline` in
            // `HighsEnv::check_limits`); a strict `>` would turn this arm into a
            // search that runs to `None`.
            let mut o = base();
            o.time_limit_s = Some(0.0);
            let r = solve(&o, highs_route);
            assert_eq!(r.status, MilpStatus::NodeLimit, "{tag}: clock status");
            assert_eq!(r.stop, MilpStop::Time, "{tag}: clock stop");
            checked += 1;

            // The #291 stall guard with no incumbent.
            let mut o = base();
            o.stall_time_s = Some(0.0);
            let r = solve(&o, highs_route);
            assert_eq!(r.status, MilpStatus::NodeLimit, "{tag}: stall status");
            assert_eq!(r.stop, MilpStop::Stall, "{tag}: stall stop");
            checked += 1;

            // The frontier cap (Python reads it as `node_limit`).
            let mut o = base();
            o.max_open_nodes = Some(1);
            let r = solve(&o, highs_route);
            assert_eq!(r.status, MilpStatus::NodeLimit, "{tag}: frontier status");
            assert_eq!(r.stop, MilpStop::OpenNodes, "{tag}: frontier stop");
            checked += 1;

            // A deterministic work budget (Python reads it as `iteration_limit`).
            let mut o = base();
            o.max_work = Some(1);
            let r = solve(&o, highs_route);
            assert_eq!(r.status, MilpStatus::NodeLimit, "{tag}: work status");
            assert_eq!(r.stop, MilpStop::Work, "{tag}: work stop");
            checked += 1;
        }
        assert_eq!(checked, 12, "every arm ran");
    }
}

/// #2223 cause B — `MilpOptions::relaxable_rows`: rows a caller marks (the OA
/// master's cut rows) may relax noise entries past the absolute cap, so a
/// gradient-noise entry on a cut row no longer withdraws the certificate. Every
/// test asserts the relaxation counters (CLAUDE.md §6).
#[cfg(test)]
mod relaxable_rows_2223 {
    use super::*;
    use crate::lp::simplex::sparse::SparseCols;

    fn opts(ns: usize, int_cols: Vec<usize>) -> MilpOptions {
        MilpOptions {
            n_struct: ns,
            integer_cols: int_cols,
            implied_int_cols: Vec::new(),
            max_stall_nodes: 0,
            max_leaves: 0,
            max_work: None,
            max_nodes: 10_000,
            max_open_nodes: None,
            time_limit_s: None,
            stall_time_s: None,
            selection: SelectionStrategy::BestFirst,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            rel_gap_max_abs: false,
            bound_hook: None,
            bound_hook_every: 1,
            orbitopes: None,
            sym_dynamic: None,
            sym_orbital: None,
            sym_orbitopal: None,
            extend_no_incumbent_s: None,
            gap_tol: 1e-9,
            abs_gap_tol: None,
            root_cuts: 0,
            cut_rounds: 1,
            gmi_cuts: false,
            cmir_cuts: false,
            cut_select: false,
            node_cuts: false,
            max_pool_cuts: 0,
            heuristics: true,
            presolve: true,
            strong_branch: true,
            node_propagation: true,
            reduced_cost_fixing: true,
            sb_max_cands: 8,
            sb_node_budget: 1000,
            initial_incumbent: None,
            node_hook_rounds: 0,
            node_hook_cut_cap: 0,
            root_cut_time_s: None,
            root_cut_noinc_time_s: None,
            relaxable_rows: None,
            batched_search: false,
            root_cut_prune: true,
            simplex: SimplexOptions::default(),
        }
    }

    struct AcceptAll;
    impl MilpLazyHook for AcceptAll {
        fn separate(&self, _x: &[f64]) -> MilpLazyVerdict {
            MilpLazyVerdict::Accept
        }
    }

    /// Solve under the profile override and return the result plus the
    /// (relaxed, relaxed-by-mask, decertified) counters.
    #[allow(clippy::too_many_arguments)]
    fn run(
        dense: &[f64],
        m: usize,
        n: usize,
        c: &[f64],
        l: &[f64],
        u: &[f64],
        b: &[f64],
        o: &MilpOptions,
    ) -> (MilpResult, u64, u64, u64) {
        use crate::profile::{counter, Ctr};
        let _guard = crate::profile::test_guard();
        crate::profile::set_enabled(true);
        crate::profile::reset();
        let r = solve_milp_node_hooked(
            SparseCols::from_dense(dense, m, n),
            m,
            n,
            c,
            l,
            u,
            b,
            0.0,
            o,
            None,
            Some(&AcceptAll),
            None,
        );
        let out = (
            counter(Ctr::MilpNoiseEntriesRelaxed),
            counter(Ctr::MilpNoiseEntriesRelaxedMasked),
            counter(Ctr::MilpTinyEntryDecert),
        );
        crate::profile::set_enabled(false);
        (r, out.0, out.1, out.2)
    }

    /// `min -x` s.t. `x + 1e-11 y <= 1` (a cut row with a gradient-noise entry),
    /// `y <= 5e4`, x in {0,1}, y declared `[0, inf)`. The entry moves its row by
    /// 5e-7 over the implied box: above the 1e-7 absolute cap (so unmasked it
    /// withdraws the certificate), within 1e-6 of the row. Optimum `-1`.
    #[test]
    fn masked_cut_row_noise_entry_is_relaxed_2223() {
        let (m, n, ns) = (2, 4, 2);
        #[rustfmt::skip]
        let dense = vec![
            1.0, 1e-11, 1.0, 0.0,
            0.0, 1.0,   0.0, 1.0,
        ];
        let c = [-1.0, 0.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [1.0, INF, INF, INF];
        let b = [1.0, 5e4];
        let o = opts(ns, vec![0]);
        let (r0, relaxed0, masked0, decert0) = run(&dense, m, n, &c, &l, &u, &b, &o);
        // Unmasked: the #1296 gate withdraws, exactly as before #2223.
        assert_eq!(relaxed0, 0, "unmasked relaxation ran: {r0:?}");
        assert_eq!(masked0, 0);
        assert_eq!(decert0, 1, "unmasked gate did not withdraw: {r0:?}");
        assert_eq!(r0.status, MilpStatus::Feasible, "{r0:?}");
        assert_eq!(r0.bound, f64::NEG_INFINITY, "{r0:?}");
        // Masked (the cut row only): relaxed, certified, bound valid.
        let mut om = o.clone();
        om.relaxable_rows = Some(vec![true, false]);
        let (r1, relaxed1, masked1, decert1) = run(&dense, m, n, &c, &l, &u, &b, &om);
        assert!(
            relaxed1 > 0 && masked1 > 0,
            "mask did not fire: {relaxed1} {masked1}"
        );
        assert_eq!(decert1, 0, "{r1:?}");
        assert_eq!(r1.status, MilpStatus::Optimal, "{r1:?}");
        assert!((r1.obj + 1.0).abs() < 1e-7, "{r1:?}");
        assert!(
            r1.bound <= -1.0 + 1e-9,
            "bound {} above the optimum",
            r1.bound
        );
        // Masking the other row does nothing for this entry.
        let mut ow = o.clone();
        ow.relaxable_rows = Some(vec![false, true]);
        let (r2, _, masked2, decert2) = run(&dense, m, n, &c, &l, &u, &b, &ow);
        assert_eq!(masked2, 0);
        assert_eq!(decert2, 1, "{r2:?}");
    }

    /// The #1537 big-M fixture: `min -x + 3z` s.t. `x - M z <= 0`, x in [0, 10],
    /// z binary. The entry on `x` is noise next to M but worth 10 on its row; a
    /// mask must not relax it (its cap is `1e-6 * max(|b|, 1)` = 1e-6), so every
    /// returned point satisfies the original row and the bound stays valid.
    #[test]
    fn masked_row_does_not_unlock_the_1537_bigm_fixture_2223() {
        let mut checked = 0usize;
        for big in [1e9, 1e12, 1e14] {
            let dense = [1.0, -big, 1.0];
            let (l, u, b) = ([0.0; 3], [10.0, 1.0, INF], [0.0]);
            let mut o = opts(2, vec![1]);
            o.relaxable_rows = Some(vec![true]);
            let (gl, gu) =
                tiny_entry_gate_box(&SparseCols::from_dense(&dense, 1, 3), 1, 3, &l, &u, &b, &o);
            assert!(
                relax_noise_entries(
                    &SparseCols::from_dense(&dense, 1, 3),
                    1,
                    3,
                    &[-1.0, 3.0, 0.0],
                    &l,
                    &u,
                    &b,
                    &gl,
                    &gu,
                    &o
                )
                .is_none(),
                "M {big:e}: a masked O(10) entry was relaxed"
            );
            let (r, _, masked, _) = run(&dense, 1, 3, &[-1.0, 3.0, 0.0], &l, &u, &b, &o);
            assert_eq!(masked, 0, "M {big:e}");
            assert!(r.x[0] - big * r.x[1] <= 1e-6, "M {big:e}: {r:?}");
            assert!(r.bound <= -7.0 + 1e-6, "M {big:e}: {r:?}");
            checked += 1;
        }
        assert_eq!(checked, 3);
    }

    /// The mask is refused without a lazy hook: only a separator that re-validates
    /// accepted points makes the relaxed incumbents acceptable.
    #[test]
    #[should_panic(expected = "requires a lazy-constraint hook")]
    fn mask_without_a_lazy_hook_is_refused_2223() {
        let dense = [1.0, 1e-11, 1.0];
        let mut o = opts(2, vec![0]);
        o.relaxable_rows = Some(vec![true]);
        let _ = solve_milp_node_hooked(
            SparseCols::from_dense(&dense, 1, 3),
            1,
            3,
            &[-1.0, 0.0, 0.0],
            &[0.0; 3],
            &[1.0, 10.0, INF],
            &[1.0],
            0.0,
            &o,
            None,
            None,
            None,
        );
    }
}
