//! Provenance: the main loop of `HighsMipSolver::run` (install, process, return open
//! nodes, update the lower bound, check limits) from HiGHS
//! (https://github.com/ERGO-Code/HiGHS, Copyright (c) HiGHS, MIT License), translated
//! into Rust and wired to discopt's components, for deep integration with discopt's LP,
//! safety layer and certificate machinery and a pure-Rust build with no C/C++ compiler
//! to ship. See `THIRD_PARTY_NOTICES.md` at the repository root.
//!
//! Stages 1d-4/1d-5 of `docs/dev/highs-mip-replacement-plan.md`: the production
//! [`SearchEnv`] -- the node queue, limits, the local domain, the evaluation
//! (`highs_eval`), branching (`highs_branch`) with the `HighsPseudocost` translation,
//! and the rounding heuristic at nodes -- and [`run`], which searches the whole tree
//! from the working LP the driver has at its root.
//!
//! Limits and certificates are discopt's:
//! * the cutoff is the incumbent value itself (nodes are pruned only when their safe
//!   bound exceeds it), the optimality limit the incumbent less the caller's gap
//!   allowance; nodes between the two stay in the queue's suboptimal set and keep
//!   counting for the dual bound, as in HiGHS;
//! * the dual bound is `min(incumbent, best queued bound, unresolved floor)` -- the
//!   floor holds the bounds of nodes no LP could resolve (HiGHS declares those
//!   infeasible);
//! * time, node and open-node limits stop the search with that valid bound,
//!   uncertified.
//!
//! The debugger (`MilpDebugHook`, which also serves `node_callback`) runs on this
//! search ([`Debugger`]): every evaluated node is a batch of one, with discopt's node
//! identity (`NodeIdent`) carried through the stack and the queue.
//!
//! So does the external node bound (`MilpBoundHook`, [`HighsEnv::apply_bound_hook`]).
//!
//! Not yet re-hosted (the driver keeps the batched search for these): lazy
//! constraints, node hooks, node cuts (the working LP is fixed during this
//! search), and an unbounded LP relaxation. Also routed there, as
//! options this search does not implement: a branching rule other than reliability,
//! a selection other than best-first, `node_propagation = false`, and the off-root
//! repair dive (`DISCOPT_MILP_DIVE_STRIDE`).

use super::ear::{Ear, NodeRelaxation};
use super::highs_branch::{BranchConflict, BranchCtx, BranchPseudocost, ChildSelectionRule};
use super::highs_eval::HighsEval;
use super::*;
use crate::bnb::highs_search::node_queue::NodeIdent;
use crate::bnb::highs_search::node_queue::{DomainChange as QDomainChange, NodeQueue, OpenNode};
use crate::bnb::highs_search::pseudocost::{
    Pseudocost, PseudocostInitialization, DEFAULT_MIN_RELIABLE,
};
use crate::bnb::highs_search::search::{
    BranchOutcome, BranchStep, MainLoop, NodeData, NodeFate, NodeResult as SearchResult, Search,
    SearchEnv, NO_NODE_LIMIT,
};
use crate::bnb::node::{BranchRecord, NodeStatus};
use crate::lp::highs_cutgen::conflict_pool::{ConflictDomainObservers, ConflictPool};
use crate::lp::highs_cutgen::core::{CutGenCore, CutGenParams};
use crate::lp::highs_cutgen::domain::{
    BoundType, ConflictLinks, ConflictScores, Domain, DomainChange, Reason,
};
use crate::lp::highs_cutgen::pool::{CutPool, DomainObservers};
use crate::lp::highs_cutgen::separators::tighten_coefficients_with;
use crate::lp::roundoff::within_err;

mod nodebox;
mod refcheck;
pub(super) mod tree_par;

#[cfg(test)]
thread_local! {
    /// Searches run on this thread (tests prove the route fired).
    pub(super) static RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The simplex `max_iter` each node evaluation of the search solved under
    /// ([`node_iter_limit_enabled`]'s regression test).
    pub(super) static NODE_MAX_ITER: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Every node LP of the search stops at once (`max_iter = 0`), as when the
    /// deadline falls on the search's first node (neos-3703351-marne at 20 s,
    /// highs-mip-replacement-plan 8.29).
    pub(super) static NODE_LP_STOPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Strong-branching LP iterations of the searches run on this thread (#2445's
    /// regression test).
    pub(super) static SB_ITERS: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
    /// Overrides `DISCOPT_HIGHS_DIVE_RELIABILITY_RESET` for this thread (#2445).
    pub(super) static FORCE_DIVE_RELIABILITY_RESET: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Overrides `DISCOPT_HIGHS_LP_OBJ_BOUND` for this thread.
    pub(super) static FORCE_LP_OBJ_BOUND: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Node LPs pruned at their objective bound on this thread (`super::node_lp`).
    pub(super) static OBJ_BOUND_PRUNES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Limits and tolerances for [`run`].
pub(super) struct Limits {
    /// Nodes this search may evaluate.
    pub max_nodes: usize,
    /// Open-node cap (`MilpOptions::max_open_nodes`).
    pub max_open_nodes: Option<usize>,
    /// Wall-clock deadline.
    pub deadline: Option<crate::clock::Instant>,
    /// Relative gap tolerance and its denominator rule, absolute gap tolerance.
    pub gap_tol: f64,
    pub rel_gap_max_abs: bool,
    /// `MilpOptions::gap_obj_offset` (#2733): the relative denominator is taken on
    /// `value + gap_obj_offset`.
    pub gap_obj_offset: f64,
    pub abs_gap_tol: Option<f64>,
    /// Run the rounding heuristic at nodes.
    pub heuristics: bool,
    /// Strong branching allowed (`MilpOptions::strong_branch`; off: `minreliable` 0).
    pub strong_branch: bool,
    /// `MilpOptions::stall_time_s` as an instant: there, a search with no incumbent
    /// stops (uncertified) unless `stall_keeps_searching`, and one with an incumbent
    /// runs the stall re-solve once.
    pub stall_at: Option<crate::clock::Instant>,
    /// The caller offered `MilpOptions::extend_no_incumbent_s`: a search with no
    /// incumbent at `stall_at` keeps searching to its deadline (`stall_stops` in `milp_driver.rs`).
    pub stall_keeps_searching: bool,
    /// HiGHS's heuristic effort budget (`moreHeuristicsAllowed`,
    /// [`heur_effort_enabled`]) gates the node heuristics.
    pub heur_effort: bool,
    /// This solve is a heuristic sub-MIP (`mipsolver.submip`).
    pub submip: bool,
    /// LP iterations the driver spent before the search (root LP and cut loop).
    pub iters_before: i64,
    /// Root LP solves behind `iters_before` (their mean is `avgrootlpiters`).
    pub root_solves: usize,
    /// [`node_iter_limit_enabled`]: HiGHS's node iteration limit on the search's LPs.
    pub node_iter_limit: bool,
    /// `MilpOptions::max_stall_nodes` (0 = none).
    pub max_stall_nodes: usize,
    /// `MilpOptions::max_leaves` (0 = none).
    pub max_leaves: usize,
    /// `MilpOptions::max_improving_sols` (0 = none).
    pub max_improving_sols: usize,
    /// `MilpOptions::max_work` (`super::sub_mip_work`), counted with
    /// `iters_before` and `nodes_before`.
    pub max_work: Option<u64>,
    /// `m + n` of the solve, for `super::sub_mip_work`.
    pub work_size: usize,
    /// Nodes the driver created before the search.
    pub nodes_before: usize,
    /// The nodes without a lower bound after which the search stops
    /// ([`super::WithoutBound::StopAfter`]).
    pub boundless_nodes: usize,
}

/// `DISCOPT_HIGHS_HEUR_EFFORT`: gate the search's node heuristics (rounding, RENS,
/// RINS) by HiGHS's `moreHeuristicsAllowed` -- heuristic LP iterations held to
/// `mip_heuristic_effort` (5 %) of the search's, a sub-MIP charged by the share of
/// columns its fixings left free (`highs_search::heur_effort`). Member of
/// `DISCOPT_HIGHS_CONFIG`; garbage refused. Entry evidence: on 23588 under the
/// configuration six sub-MIPs took ~5 of ~17 s (each runs its own root cut loop),
/// and with sub-MIPs off the configuration certifies in 12.6 s (deterministic, 1,258
/// nodes twice) against 17-22 s.
pub(super) fn heur_effort_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_HEUR_EFFORT") {
        Err(_) => crate::highs_config::enabled(),
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_HIGHS_HEUR_EFFORT={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// Why the search stopped early.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stop {
    Nodes,
    OpenNodes,
    Time,
    /// The stall guard: no incumbent at `stall_at`.
    Stall,
    /// The attached debugger asked the search to stop.
    Debugger,
    /// `mip_max_stall_nodes` consecutive installs at or above the cutoff.
    StallNodes,
    /// `mip_max_leaves` leaves.
    Leaves,
    /// `mip_max_improving_sols` improving solutions.
    ImprovingSols,
    /// `MilpOptions::max_work` work units.
    Work,
    /// [`super::stop_without_exact_point`].
    NoExactPoint,
    /// [`super::WithoutBound::StopAfter`].
    NoBound,
    /// HiGHS's `performRestart` ([`restart_enabled`]): the driver re-presolves on the
    /// global box this search leaves in [`take_restart_request`] and searches again.
    Restart,
}

/// `DISCOPT_HIGHS_RESTART`: HiGHS's restarts (`HighsMipSolverData::performRestart`).
/// When the top-level search's global domain has fixed integer columns (at the root:
/// `percentageInactiveIntegers() >= 2.5`, or any on the first restart,
/// `HighsMipSolverData.cpp` `evaluateRootNode`), or its tree-size estimate says the
/// tree is huge for 10 consecutive checks (`HighsMipSolver.cpp` `checkRestart`), the
/// search stops and the driver presolves the reduced model again on that global box,
/// with the incumbent's value as the objective cutoff, and runs a fresh root and search
/// on what is left ([`super::solve_presolved`]). The box is valid for every point
/// better than the incumbent (its fixings rest on the cutoff), so the restarted
/// search's bound, capped by the incumbent, is a bound for the whole problem.
/// The LP's cut rows take part in that presolve and then enter the root's cut pool
/// (`appendCutsToModel`, `moveCutsToPool`), the pseudocosts carry over
/// (`HighsPseudocostInitialization`), and a root restart caps the restarted root's
/// separation rounds at the first root's (`maxSepaRounds`). Not ported: the root
/// basis. Bound-changing. **ON** by default since its panel (2026-12-06, MIPLIB-38, R
/// arm, 3 rounds, 20 s: certified 105 -> 114, `incorrect_count=0`; plan §8.46);
/// `=0` opts out. Garbage refused. Read on every call (once per search), not cached,
/// so a test that pins it in-process is not overridden by an earlier read.
pub(super) fn restart_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_RESTART") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => panic!("DISCOPT_HIGHS_RESTART={other:?} is not recognized"),
        },
    }
}

/// `DISCOPT_HIGHS_LURKING_REDCOST` (#2452): HiGHS's lurking root reduced-cost bounds
/// (`HighsRedcostFixing::addRootRedcost` / `propagateRootRedcost`, ported in
/// [`super::lurking`]). Every top-level root round's LP stores the reduced-cost bounds
/// a future cutoff would imply; each better incumbent then applies the ones its cutoff
/// reaches to the global domain: at the root rounds, at the search start (an
/// incumbent from a root heuristic after the last round) and on every improving
/// incumbent in the tree (HiGHS's `addIncumbent`). Bound-changing. **Default OFF, a
/// documented opt-in** (`=1`). Cert-clean on every panel, but on the stack merged with
/// PR #2448's `d7ada47c2` it loses mik-250-20-75-5's certificate at 20 s in every rep
/// (the root applies 104 stored bounds against a root incumbent, the restarts take
/// another path: 15.2 -> 25.2 s, same optimum); it was neutral on the stack before.
/// What would change it: a MIPLIB-38 + corpus panel with no certification lost, on a
/// stack with more of HiGHS's root machinery (`DISCOPT_HIGHS_ROOT_RC_CUTOFF` is its
/// partner). Audit row in `docs/dev/flag-retirement-audit.md`. Garbage refused. Read on
/// every call.
pub(super) fn lurking_redcost_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_LURKING_REDCOST") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!("DISCOPT_HIGHS_LURKING_REDCOST={other:?} is not recognized"),
        },
    }
}

thread_local! {
    /// The top-level root's lurking store, handed from the driver's root rounds to the
    /// search ([`run`] takes it).
    static LURKING: std::cell::RefCell<Option<super::lurking::Lurking>> =
        const { std::cell::RefCell::new(None) };
}

thread_local! {
    /// `[stored, applied at the root, at the search start, in the tree]` lurking
    /// bounds and the clique substitutions handed to restarts, over the
    /// whole top-level solve: each restarted search's `begin_solve` resets the
    /// profile, so these are flushed once at its end ([`LurkCounterScope`]).
    static LURK_CTR: std::cell::Cell<[u64; 6]> = const { std::cell::Cell::new([0; 6]) };
    /// Whether a [`LurkCounterScope`] is open on this thread.
    static LURK_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The profile counter behind each `LURK_CTR` slot.
const LURK_CTRS: [crate::profile::Ctr; 6] = [
    crate::profile::Ctr::HighsLurkingStored,
    crate::profile::Ctr::HighsLurkingAppliedRoot,
    crate::profile::Ctr::HighsLurkingAppliedStart,
    crate::profile::Ctr::HighsLurkingAppliedTree,
    crate::profile::Ctr::HighsRestartCliqueSubst,
    crate::profile::Ctr::HighsCliqueSubstAtSearchStart,
];

/// Count `k` into lurking counter `i` (see `LURK_CTR`): held until the open
/// [`LurkCounterScope`] closes, or straight into the profile when none is open (a solve
/// that does not go through `search_with_restarts`, e.g. with presolve off).
pub(super) fn lurk_count(i: usize, k: usize) {
    if !LURK_SCOPE.with(|s| s.get()) {
        crate::profile::incr_by(LURK_CTRS[i], k as u64);
        return;
    }
    LURK_CTR.with(|c| {
        let mut a = c.get();
        a[i] += k as u64;
        c.set(a);
    });
}

/// Starts the lurking counters of a top-level solve from zero and flushes them into
/// the profile when dropped.
pub(super) struct LurkCounterScope;

impl LurkCounterScope {
    pub(super) fn new() -> Self {
        LURK_CTR.with(|c| c.set([0; 6]));
        LURK_SCOPE.with(|s| s.set(true));
        LurkCounterScope
    }
}

impl Drop for LurkCounterScope {
    fn drop(&mut self) {
        LURK_SCOPE.with(|s| s.set(false));
        let a = LURK_CTR.with(|c| c.replace([0; 6]));
        for (ctr, v) in LURK_CTRS.iter().zip(a) {
            crate::profile::incr_by(*ctr, v);
        }
    }
}

/// The driver's top-level root leaves its lurking store for the search (or clears it).
pub(super) fn set_lurking(l: Option<super::lurking::Lurking>) {
    LURKING.with(|r| *r.borrow_mut() = l);
}

/// `DISCOPT_HIGHS_RESTART_CLIQUE_SUBST` (#2452 item 2): HiGHS's restart treats a column
/// the clique table substituted out (`x_c = x_r` or `x_c = 1 - x_r`, from a pair of
/// complementary cliques) as inactive: `percentageInactiveIntegers()` subtracts
/// `cliquetable.getSubstitutions().size()` from the active integer columns, and the
/// restart's presolve removes those columns (`HPresolve::applyConflictGraphSubstitutions`).
/// On: the restart triggers count the substituted columns (each counted once, also
/// when the box fixes it, where HiGHS can count it twice), and the restart hands the
/// substitutions to the re-presolve as model equations, which its doubleton rules
/// eliminate. Sound: a substitution holds at every point of the global box better
/// than the incumbent (the table's cliques are model-implied, or probed on that
/// box). Bound-changing. **Default ON** since its §5 panel (2026-12-07; cert-clean,
/// neutral, a faithful port of HiGHS default behaviour; audit row in
/// `docs/dev/flag-retirement-audit.md`); `=0` opts out. Garbage refused.
pub(super) fn restart_clique_subst_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_RESTART_CLIQUE_SUBST") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => panic!("DISCOPT_HIGHS_RESTART_CLIQUE_SUBST={other:?} is not recognized"),
        },
    }
}

/// What the restarting driver tells the search: the structural count of the model it
/// will re-presolve and the box it started from (fixings are counted against it).
pub(super) struct RestartArm {
    pub ns: usize,
    pub base_l: Vec<f64>,
    pub base_u: Vec<f64>,
}

thread_local! {
    static RESTART_ARM: std::cell::RefCell<Option<RestartArm>> = const { std::cell::RefCell::new(None) };
    static RESTART_REQ: std::cell::RefCell<Option<RestartRequest>> = const { std::cell::RefCell::new(None) };
    /// `(numRestartsRoot, numRestarts - numRestartsRoot)` of the current top-level solve.
    static RESTARTS: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
    /// `(total, strong-branching)` LP iterations of the current top-level solve's
    /// finished runs, heuristics' excluded (`mipdata_->total_lp_iterations` and
    /// `sb_lp_iterations`, which `performRestart` does not reset; #2454).
    static RUN_ITERS: std::cell::Cell<(i64, i64)> = const { std::cell::Cell::new((0, 0)) };
    /// `mipsolver.pscostinit` for the next top-level search: the snapshot and, once
    /// the driver's presolve ran, the map from that search's structurals to the
    /// snapshot's columns (`postSolveStack.getOrigColIndex`; `None` = identity).
    static PSCOST_INIT: std::cell::RefCell<Option<(PseudocostInitialization, Option<Vec<usize>>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Hands the restarted top-level search its pseudocost initialization (or clears it).
pub(super) fn set_pscost_init(init: Option<PseudocostInitialization>) {
    PSCOST_INIT.with(|r| *r.borrow_mut() = init.map(|i| (i, None)));
}

/// The driver's presolve maps the pending initialization's columns: reduced column
/// `q` is snapshot column `keep[q]` (composed with a map already set).
pub(super) fn map_pscost_init(keep: &[usize]) {
    PSCOST_INIT.with(|r| {
        if let Some((_, map)) = r.borrow_mut().as_mut() {
            *map = Some(match map.take() {
                None => keep.to_vec(),
                Some(m) => keep.iter().map(|&q| m[q]).collect(),
            });
        }
    });
}

/// Arms the next top-level search for a restart; disarmed on drop.
pub(super) struct RestartArmGuard;

impl RestartArmGuard {
    pub(super) fn arm(a: RestartArm) -> Self {
        RESTART_ARM.with(|r| *r.borrow_mut() = Some(a));
        RESTART_REQ.with(|r| *r.borrow_mut() = None);
        RestartArmGuard
    }
}

impl Drop for RestartArmGuard {
    fn drop(&mut self) {
        RESTART_ARM.with(|r| *r.borrow_mut() = None);
    }
}

/// The global box `(lower, upper)` over the armed structurals a search stopped for a
/// restart left, drained.
pub(super) fn take_restart_request() -> Option<RestartRequest> {
    RESTART_REQ.with(|r| r.borrow_mut().take())
}

/// The restarts of the current top-level solve so far.
pub(super) fn restarts() -> (u32, u32) {
    RESTARTS.with(|c| c.get())
}

/// Starts a top-level solve's restart count from zero.
pub(super) fn reset_restarts() {
    RESTARTS.with(|c| c.set((0, 0)));
    RUN_ITERS.with(|c| c.set((0, 0)));
}

/// `DISCOPT_HIGHS_SB_BUDGET` (#2454; default ON, `=0` is the legacy budget): the
/// strong-branching budget of `HighsSearch::branch` as HiGHS 1.16.1 computes it.
/// `sbmaxiters = 100000 + (total - heuristic - sb) / 2` over the *solve's* LP
/// iterations (`getTotalLpIterations` and `getStrongBranchingLpIterations` add
/// `mipdata_`'s counts, which include the root's and survive `performRestart`), then
/// quartered while `numRestarts <= 2` (a line 1.16 added; 1.15.1 lacks it). The legacy
/// budget counted only the current search's own iterations, so every restart started
/// a fresh 100,000-iteration allowance, and it was never quartered: with
/// `DISCOPT_HIGHS_DIVE_RELIABILITY_RESET` restoring HiGHS's strong-branching volume,
/// neos-911970 spent 109,699 strong-branching iterations in 20 s against HiGHS 1.16.1's
/// 29,050 for its whole solve, and ended uncertified (MIPLIB-38, Rust engine).
/// The opt-out is kept so the budget can be A/B'd; read per call, refusing garbage.
pub(super) fn sb_budget_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_SB_BUDGET") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => {
                panic!("DISCOPT_HIGHS_SB_BUDGET={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// The strong-branching budget's base for a search starting now (#2454): a top-level
/// search inside a restarted solve sees the solve's restarts and its earlier runs'
/// iterations; any other search (the first run, a sub-MIP, which HiGHS solves with a
/// `mipdata_` of its own) sees none.
fn sb_budget_base(top_level: bool, iters_before: i64) -> Option<super::highs_eval::SbBudgetBase> {
    if !sb_budget_enabled() {
        return None;
    }
    let restarted = top_level && !in_sub_mip() && super::in_restarted_search();
    let ((nr, nt), (lp, sb)) = if restarted {
        (restarts(), RUN_ITERS.with(|c| c.get()))
    } else {
        ((0, 0), (0, 0))
    };
    Some(super::highs_eval::SbBudgetBase {
        num_restarts: nr + nt,
        lp_iters: lp + iters_before,
        sb_iters: sb,
    })
}

/// Counts one restart (`root`: at the root, else in the tree).
pub(super) fn count_restart(root: bool) {
    RESTARTS.with(|c| {
        let (r, t) = c.get();
        c.set(if root { (r + 1, t) } else { (r, t + 1) });
    });
}

/// The two-column equations `x_a = x_b` and `x_a = 1 - x_b` a model holds as rows, closed
/// under composition: a union-find whose links carry whether the two columns are
/// complements.
struct PairEquations {
    parent: Vec<usize>,
    /// Whether the column is its parent's complement.
    flip: Vec<bool>,
}

impl PairEquations {
    /// Reads rows `0..m` of `A x = b` over `ns` structural columns, every later column a
    /// slack. A row counts when it holds exactly two structurals and only fixed slacks.
    /// `l` and `u` must be global bounds: a slack fixed only at one node is no equation.
    fn from_rows(csc: &SparseCols, m: usize, ns: usize, b: &[f64], l: &[f64], u: &[f64]) -> Self {
        // Per row: its structurals, or `None` once it has a third one or an open slack.
        let mut rows: Vec<Option<Vec<(usize, f64)>>> = vec![Some(Vec::new()); m];
        let mut rhs = b[..m].to_vec();
        for j in 0..l.len() {
            let (ri, rv) = csc.col(j);
            for (&i, &v) in ri.iter().zip(rv) {
                if v == 0.0 || i >= m {
                    continue;
                }
                if j >= ns {
                    if l[j] == u[j] {
                        rhs[i] -= v * l[j];
                    } else {
                        rows[i] = None;
                    }
                } else if let Some(r) = rows[i].as_mut() {
                    if r.len() == 2 {
                        rows[i] = None;
                    } else {
                        r.push((j, v));
                    }
                }
            }
        }
        let mut eq = PairEquations {
            parent: (0..ns).collect(),
            flip: vec![false; ns],
        };
        for (r, rhs) in rows.iter().zip(&rhs) {
            let Some([(p, vp), (q, vq)]) = r.as_deref() else {
                continue;
            };
            let tol = 1e-9 * vp.abs();
            if (vp + vq).abs() <= tol && rhs.abs() <= tol {
                eq.link(*p, *q, false);
            } else if (vp - vq).abs() <= tol && (rhs - vp).abs() <= tol {
                eq.link(*p, *q, true);
            }
        }
        eq
    }

    /// The representative of `j`'s class, and whether `j` is its complement. Halves the
    /// path it walks, so long chains of equations stay cheap.
    fn find(&mut self, mut j: usize) -> (usize, bool) {
        let mut flip = false;
        while self.parent[j] != j {
            let p = self.parent[j];
            if self.parent[p] != p {
                self.flip[j] ^= self.flip[p];
                self.parent[j] = self.parent[p];
            }
            flip ^= self.flip[j];
            j = self.parent[j];
        }
        (j, flip)
    }

    fn link(&mut self, a: usize, b: usize, complement: bool) {
        let ((ra, fa), (rb, fb)) = (self.find(a), self.find(b));
        if ra != rb {
            self.parent[ra] = rb;
            self.flip[ra] = fa ^ fb ^ complement;
        }
    }

    /// Whether the rows imply `x_a = x_b` (`x_a = 1 - x_b` when `complement`).
    fn implies(&mut self, a: usize, b: usize, complement: bool) -> bool {
        let ((ra, fa), (rb, fb)) = (self.find(a), self.find(b));
        ra == rb && (fa ^ fb) == complement
    }
}

/// How the clique table's substitutions count for a restart
/// ([`restart_clique_subst_enabled`]; every column `Free` when off).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SubstState {
    /// Not substituted out.
    Free,
    /// Substituted out, and a restart can remove the column.
    New,
    /// Substituted out by an equation the searched model already holds.
    InModel,
}

/// `percentageInactiveIntegers()` of the global box `(gl, gu)` against the armed base:
/// the share of the integer columns active in the base that the box fixes or the clique
/// table substitutes out (`subst`), in percent.
///
/// A column the model's own equations already substitute out ([`SubstState::InModel`]) is
/// not active in the base. HiGHS's restart always searches the presolved model, which no
/// longer has such a column. Here a restarted model whose presolve declines, or whose
/// reduced verdict is re-decided, is searched with the substitutions as rows and the
/// columns still in it. Counting them again restarted that search at its root on the same
/// substitutions without end (#2853, fiber: 45 root restarts in 20 s, each fixing no
/// column).
fn inactive_integer_pct(
    a: &RestartArm,
    is_int: &[bool],
    gl: &[f64],
    gu: &[f64],
    subst: &[SubstState],
) -> f64 {
    let (mut free, mut fixed) = (0usize, 0usize);
    for j in 0..a.ns {
        if !is_int[j] || a.base_u[j] - a.base_l[j] < 0.5 {
            continue;
        }
        let sub = subst.get(j).copied().unwrap_or(SubstState::Free);
        if sub == SubstState::InModel {
            continue;
        }
        free += 1;
        if gu[j] - gl[j] < 0.5 || sub == SubstState::New {
            fixed += 1;
        }
    }
    if free == 0 {
        0.0
    } else {
        100.0 * fixed as f64 / free as f64
    }
}

/// A cut row carried across a restart: `lo <= g x <= hi` over the structurals.
pub(super) struct RestartCut {
    pub g: Vec<(usize, f64)>,
    pub lo: f64,
    pub hi: f64,
}

/// What a search stopped for a restart leaves the driver.
pub(super) struct RestartRequest {
    /// The global box over the structurals.
    pub gl: Vec<f64>,
    pub gu: Vec<f64>,
    /// The LP's cut rows (`appendCutsToModel`).
    pub cuts: Vec<RestartCut>,
    /// Cut rows left out because the incumbent violates them.
    pub dropped: usize,
    /// The clique table's substitutions as equations `lo = hi` over the structurals
    /// (model rows of the restarted model; [`restart_clique_subst_enabled`]).
    pub subst: Vec<RestartCut>,
    /// A root restart (`evaluateRootNode`), not an in-tree one (`checkRestart`).
    pub root: bool,
    /// `HighsPseudocostInitialization(pscost, mip_pscost_minreliable)` over the
    /// search's structurals, for the restarted search ([`set_pscost_init`]).
    pub pscost: PseudocostInitialization,
}

/// `HighsMipSolver.cpp` `checkRestart`'s state (one worker).
struct TreeRestart {
    next_check: i64,
    nodes_last_check: i64,
    treeweight_last_check: f64,
    upper_lim_last_check: f64,
    lower_bound_last_check: f64,
    huge_tree_estim: i64,
}

/// The outcome of [`run`].
#[derive(Debug, Clone)]
pub(super) struct Outcome {
    /// Best verified point (structurals) and its value (with `obj_const`).
    pub best: Option<(Vec<f64>, f64)>,
    /// Valid dual bound (with `obj_const`).
    pub bound: f64,
    /// The search finished (queue empty or the gap closed) without a limit.
    pub complete: bool,
    /// The dual bound rests on nodes no LP resolved.
    pub unresolved: bool,
    pub stop: Option<Stop>,
    pub nodes: i64,
    pub lp_iters: i64,
    pub sb_iters: i64,
    pub commits: usize,
    pub branched: usize,
    pub heuristic_hits: usize,
    pub sep_calls: usize,
    pub sep_lifts: usize,
    /// Better points the sub-MIP heuristics found.
    pub sub_mip_hits: usize,
    /// `MilpBoundHook` calls, and the node bounds they raised.
    pub bound_hook_calls: usize,
    pub bound_hook_raised: usize,
    /// Step 2.1: cut rows added to and deleted from the search's LP, and the root
    /// cuts its pool started with.
    pub cut_rows_added: usize,
    pub cut_rows_deleted: usize,
    pub seeded_pool: usize,
    /// `performAging(true)` epochs on the search's LP.
    pub cut_epochs: u32,
    /// The evaluation's verdict counters.
    pub eval: super::highs_eval::EvalStats,
    /// `DISCOPT_MILP_CONFLICT`: (conflicts from infeasible domains, from LP dual
    /// proofs, global bound changes carried into the local baseline).
    pub conflicts: (u64, u64, u64),
    /// `DISCOPT_MILP_CONFLICT`: (conflict cuts `generateConflict` added to the cut
    /// pool, pool cuts the search's domains propagate).
    pub conflict_cuts: (u64, u64),
}

/// The relative and absolute gap test the driver uses (`gap_closed`).
fn gap_closed(lim: &Limits, inc: f64, lb: f64) -> bool {
    if !inc.is_finite() || lb == f64::NEG_INFINITY {
        return false;
    }
    let raw = inc - lb;
    super::relative_gap(inc, lb, lim.rel_gap_max_abs, lim.gap_obj_offset) <= lim.gap_tol
        || lim.abs_gap_tol.is_some_and(|t| raw.max(0.0) <= t)
}

/// The largest bound at which the gap counts as closed against `inc` (HiGHS's
/// `optimality_limit`): nodes above it are suboptimal.
fn optimality_limit(lim: &Limits, inc: f64) -> f64 {
    if !inc.is_finite() {
        return f64::INFINITY;
    }
    let inc_pub = inc + lim.gap_obj_offset;
    let rel = if lim.rel_gap_max_abs {
        lim.gap_tol * inc_pub.abs()
    } else {
        lim.gap_tol * inc_pub.abs().max(1.0)
    };
    let allow = rel.max(lim.abs_gap_tol.unwrap_or(0.0));
    inc - allow
}

fn to_q(c: &DomainChange) -> QDomainChange {
    QDomainChange {
        col: c.column as i32,
        upper: c.boundtype == BoundType::Upper,
        val: c.boundval,
    }
}

fn from_q(c: &QDomainChange) -> DomainChange {
    DomainChange {
        boundval: c.val,
        column: c.col as usize,
        boundtype: if c.upper {
            BoundType::Upper
        } else {
            BoundType::Lower
        },
    }
}

/// A call into the driver's heuristics.
pub(super) enum HeurCall<'x> {
    /// RENS/RINS (the driver's schedule) from an LP point (structurals), with the
    /// incumbent, at a node count.
    SubMip {
        x: &'x [f64],
        inc: Option<(&'x [f64], f64)>,
        nodes: usize,
    },
    /// The once-per-solve stall re-solve (`try_stall_redive`) around the incumbent.
    StallRedive { inc: (&'x [f64], f64) },
}

/// The driver's heuristics: a verified better point or `None`.
pub(super) type SubMip<'a> = &'a mut dyn FnMut(HeurCall<'_>) -> Option<(Vec<f64>, f64)>;
/// The same, owned (a worker of [`tree_par`] makes its own).
pub(super) type OwnedSubMip<'a> = Box<dyn FnMut(HeurCall<'_>) -> Option<(Vec<f64>, f64)> + 'a>;

/// The debugger attached to the search (`MilpDebugHook`), and what it needs to report
/// the tree the way the batched search does: every evaluated node is a batch of one
/// (`AfterSelect` before its first evaluation, `AfterProcess` when it is branched or
/// closed), with its lineage and the nodes created since the last report.
pub(super) struct Debugger<'a> {
    pub hook: &'a dyn MilpDebugHook,
    /// `hook`, if it only tells one who listens: the search may use several threads.
    ear: Option<&'a Ear<'a>>,
    pub t_start: crate::clock::Instant,
    /// The driver's checkpoint counter, continued.
    pub iter: usize,
    /// The root's id; the driver already fired `IterStart`/`AfterSelect` for it.
    pub root_id: u64,
    lineage: HashMap<u64, NodeLineage>,
    /// Created since the last `AfterProcess`.
    created: Vec<u64>,
    /// Ever selected; selected and not yet processed.
    selected: HashSet<u64>,
    open: HashSet<u64>,
    /// Nodes whose evaluation produced a verified integral point.
    fathomed: HashSet<u64>,
    /// The box reported for a selected node, with how many of its children have been
    /// settled (reported, or pruned at creation); dropped once two have (a branched
    /// node has two; a node committed to one child by strong branching keeps its box
    /// until the search ends, which is bounded by the number of commits). A node reinstalled from the queue carries only
    /// HiGHS's reduced domain-change stack, so before its own propagation its domain
    /// can be wider than its parent's was; its region is inside the parent's box, so
    /// the reported box is the domain intersected with the parent's.
    boxes: HashMap<u64, (Vec<f64>, Vec<f64>, usize)>,
    /// The LP bound and point of the node evaluated last.
    best: Option<(u64, f64, Vec<f64>)>,
    /// A valid dual bound: the root's, then each round's (the stack's nodes are not in
    /// the queue mid-round, so the queue alone is not a bound there).
    bound: f64,
    last_inc: f64,
}

impl<'a> Debugger<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hook: &'a dyn MilpDebugHook,
        ear: Option<&'a Ear<'a>>,
        t_start: crate::clock::Instant,
        iter: usize,
        root_id: u64,
        root_box: (Vec<f64>, Vec<f64>),
        root_relaxation: Option<(f64, Vec<f64>)>,
        last_inc: f64,
    ) -> Self {
        let mut lineage = HashMap::new();
        lineage.insert(
            root_id,
            NodeLineage {
                id: NodeId(root_id as usize),
                parent: None,
                depth: 0,
                branch: None,
                status: NodeStatus::Pending,
            },
        );
        // The driver selected the root (its root batch's `AfterSelect`).
        let selected: HashSet<u64> = [root_id].into_iter().collect();
        let open = selected.clone();
        Debugger {
            hook,
            ear,
            t_start,
            iter,
            root_id,
            lineage,
            created: Vec::new(),
            selected,
            open,
            fathomed: HashSet::new(),
            // The root's box exactly as the driver's `AfterSelect` reported it.
            boxes: [(root_id, (root_box.0, root_box.1, 0))]
                .into_iter()
                .collect(),
            // The driver's root evaluation, for the root's `AfterProcess` when the
            // search closes the root without evaluating it again.
            best: root_relaxation.map(|(b, x)| (root_id, b, x)),
            bound: f64::NEG_INFINITY,
            last_inc,
        }
    }

    /// For a worker of a parallel tree, whose nodes come from the search that forked it.
    fn for_worker(
        ear: &'a Ear<'a>,
        t_start: crate::clock::Instant,
        best: Option<&(Vec<f64>, f64)>,
    ) -> Self {
        Debugger {
            hook: ear,
            ear: Some(ear),
            t_start,
            iter: 0,
            root_id: 0,
            lineage: HashMap::new(),
            created: Vec::new(),
            selected: HashSet::new(),
            open: HashSet::new(),
            fathomed: HashSet::new(),
            boxes: HashMap::new(),
            best: None,
            bound: f64::NEG_INFINITY,
            last_inc: best.map_or(f64::INFINITY, |b| b.1),
        }
    }
}

/// `mipdata_->feastol` in `HighsSeparation::separate`'s progress test.
const FEASTOL_SEPA: f64 = 1e-6;

/// `DISCOPT_HIGHS_NODE_ITER_LIMIT`: the search's LP solves run under HiGHS's node
/// iteration limit. `processNodes` sets `iterlimit = max(10000, 10 * max(avgiter,
/// avgrootlpiters), 3 * firstrootlpiters / 2)` on the worker's LP before each dive
/// (`HighsMipSolver.cpp`, HiGHS 1.16 `f3f113d`), and it holds until set again, so
/// it also bounds the next node's evaluation, strong-branching probes and separation
/// re-solves; before the first node the root's `max(10000, 10 * avgrootlpiters)`
/// holds. Here it is the simplex's `max_iter` (capped by the driver's own), a per
/// simplex-run cap where HiGHS's counts the whole solve. A solve that reaches it ends
/// `IterLimit`, which a node takes as untrusted: it stays open on the bound it
/// inherited and is never fathomed (HiGHS's `kError`; its 200-iteration IPM rescue
/// is not ported). Read once per search, garbage refused. Entry evidence (neos17, 2,000
/// nodes, deterministic, with [`search_sepa_enabled`]): 1,244,493 primal phase-1
/// pivots against 35,192 without it, from warm starts the dual refuses as dual
/// infeasible (`DualPrepRejectDualInf` 104 against 74) that fall to a warm primal
/// solve grinding to the 100,000-pivot default; `NodeLpSolve` took 209 of 213 s.
/// With the limit (same build, 3 interleaved reps, load ~11): phase-1 pivots
/// 1,244,493 -> 171,123, LP iterations 223,557 -> 133,877, wall 115.2 +/- 10.4 s ->
/// 24.5 +/- 2.7 s (separation off: 11.3 +/- 1.2 s), same incumbent and bound at the
/// cap; neos-911970 unchanged (713,488 -> 715,507 iterations, 41.6 -> 40.5 s).
///
/// Default OFF until its §5 panel; the row is in `docs/dev/flag-retirement-audit.md`.
/// `DISCOPT_HIGHS_LP_LU_CARRY` (#2700, default ON; `=0` opts out): the search's own LP solves (node
/// LPs, their re-solves after separation, strong-branching probes) reuse the
/// factorization the solve that returned their start basis ended on, when the start's
/// basis matrix is exactly that one (`SimplexOptions::dual_lu_carry`). HiGHS's search
/// runs on one persistent LP whose factor survives bound changes (`HEkk::updateStatus`,
/// `kNewBounds`), so a child solved straight after its parent does not refactorize.
/// The factorization rides on the returned basis (`Basis::dse`), as the DSE weights do
/// (`DISCOPT_LP_DUAL_DSE_CARRY`), so a hit depends on the solve's own inputs alone.
/// The LU it starts from carries the parent's product-form updates rather than a fresh
/// factorization, so the pivot path can differ; verdicts, safe bounds and certificates
/// are computed as before. Graduated 2026-12-22 on MIPLIB-38 (3 row orders x 38, Rust
/// engine, 20 s, 0 incorrect): wall ON/OFF 0.993 (bootstrap 95% CI 0.953-1.035, 79
/// timed rows), certified 102 vs 101; an earlier run with the dive reliability reset on
/// read 0.984 (CI 0.923-1.048), 103 vs 102. Cert-clean and not harmful, and HiGHS's own
/// behaviour (section 5 bar 2 reason (a)).
pub(super) fn search_lu_carry_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(v) = FORCE_SEARCH_LU_CARRY.with(|c| c.get()) {
        return v;
    }
    *ON.get_or_init(|| match std::env::var("DISCOPT_HIGHS_LP_LU_CARRY") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_HIGHS_LP_LU_CARRY={other:?} is not recognized (expected 1 or 0)")
            }
        },
    })
}

#[cfg(test)]
thread_local! {
    /// Test override for [`search_lu_carry_enabled`].
    pub(crate) static FORCE_SEARCH_LU_CARRY: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// The search's base simplex options: the driver's with the factorization carry
/// ([`search_lu_carry_enabled`]) when it is on; `None` when they are the driver's.
fn search_simplex_base(base: &SimplexOptions) -> Option<SimplexOptions> {
    search_lu_carry_enabled().then(|| {
        let mut o = base.clone();
        o.dual_lu_carry = true;
        o
    })
}

pub(super) fn node_iter_limit_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_NODE_ITER_LIMIT") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!(
                "DISCOPT_HIGHS_NODE_ITER_LIMIT={other:?} is not recognized (expected 1 or 0)"
            ),
        },
    }
}

/// HiGHS's node iteration limit (see [`node_iter_limit_enabled`]).
pub(super) fn node_iteration_limit(
    avgiter: f64,
    avg_root_iters: f64,
    first_root_iters: i64,
) -> usize {
    let iterlimit = (10.0 * avgiter.max(avg_root_iters)) as i64;
    10_000i64.max(iterlimit).max((3 * first_root_iters) / 2) as usize
}

/// `DISCOPT_HIGHS_SEARCH_SEPA`: node separation in the search is HiGHS's
/// `HighsSeparation::separationRound` on the root's persistent separation subsystem
/// (clique, tableau, path and mod-k separators into the global cut pool, the pool's
/// selection over the node's box, the cuts entering the search LP as rows), instead
/// of discopt's per-node GMI over a fresh pool. Needs the search cut LP
/// ([`search_cut_lp_enabled`]). As in HiGHS, the search's separators start fresh
/// ([`RootSeparation::begin_search`]: `HighsMipWorker` owns its own
/// `HighsSeparation`), and the transformed LP's variable-bound choice reads the node
/// queue's open-node counts and the node LP's reduced costs (`getBestVub/Vlb`'s
/// `numNodesDown/Up` rank and `kUseDualsForBreakingTies`). Read per solve, garbage
/// refused. Entry evidence (bell5, presolve off, matched node boxes): at the first
/// diverging node HiGHS's round adds 3 rows and raises the bound by 3,762 while
/// discopt's adds 1 row and 164; downstream discopt is weaker on 1,349 of 1,727 boxes.
///
/// Default ON since 2026-12-21 (graduated with the #2674 bundle, performance-plan section 193); `=0` opts out. Its 2026-11-26 §5 panel alone (MIPLIB-38 + M,
/// 2,000 nodes) was bar-1 clean with -35 % nodes over the both-certified rows, but
/// lost bell5's certificate at the node cap and failed bars 2a/2e; the #2674 bundle
/// it graduated with passed both bars. The row is in `docs/dev/flag-retirement-audit.md`.
///
/// [`RootSeparation::begin_search`]: crate::lp::highs_cutgen::bridge::RootSeparation::begin_search
pub(super) fn search_sepa_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_SEARCH_SEPA") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_HIGHS_SEARCH_SEPA={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// `DISCOPT_HIGHS_SEARCH_CUT_LP` (step 2.1 of `docs/dev/highs-mip-replacement-plan.md`):
/// cuts separated at nodes join the search's own LP as rows that persist for every
/// later node, aged out when non-binding (HiGHS `mip_lp_age_limit`) and re-added from
/// the pool when violated again. Default OFF until its §5 panel; read per solve,
/// garbage refused. Entry evidence: HiGHS with cuts aged out at once goes from 102
/// nodes to 92k on `b-ball` and from a 4.9 to a 23.0 % gap on `gsvm2rl3`, where the
/// search with a fixed LP sits (`data/highs-parity/search/step2_entry.txt`).
pub(super) fn search_cut_lp_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_SEARCH_CUT_LP") {
        Err(_) => crate::highs_config::enabled(),
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_HIGHS_SEARCH_CUT_LP={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// `DISCOPT_MILP_CONFLICT`: HiGHS conflict analysis in the search (`HighsSearch`'s
/// `conflictAnalysis` at every infeasible local domain, `addInfeasibleConflict` from
/// the verified Farkas ray of an infeasible node LP) into a conflict pool that both
/// the local domain and a global domain propagate (`HighsMipSolverData::
/// conflictPool`), aged before each round. A conflict propagated to an empty global
/// domain proves the search complete. Default ON since 2026-11-26 (#2350): graduated
/// jointly with `DISCOPT_MILP_CLIQUE_DOMAIN` (the pair is the HiGHS default) on a
/// CLAUDE.md §5 panel scored with permutation reps (row in
/// `docs/dev/flag-retirement-audit.md`); `=0` restores the search without conflict
/// analysis or the cut pool. Read per search, garbage refused.
pub(super) fn conflict_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_CONFLICT") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!("DISCOPT_MILP_CONFLICT={other:?} is not recognized (expected 1 or 0)"),
        },
    }
}

/// `DISCOPT_MILP_CLIQUE_DOMAIN`: the root's clique table (`mipdata_->cliquetable`,
/// the ported `extractCliques` + `runCliqueMerging` of the root separation), filled by
/// HiGHS's presolve probing schedule (`HPresolve::runProbing`: every binary, scored and
/// budgeted as in HiGHS) and by probing the root LP's fractional binaries
/// (`separateImpliedBounds`' probing loop), both in `lp/highs_cutgen/probing.rs`, then
/// attached with the probing implications to the search's local and global domains.
/// Fixing a binary then fixes the other literals of its cliques (`HighsDomain::
/// changeBound`'s `cliquetable.addImplications`) and re-applies what its probe implied
/// (`implications.applyImplications`), with `Reason::cliqueTable` reasons conflict
/// analysis explains. With `DISCOPT_MILP_CONFLICT` (which supplies the global domain)
/// node separation also runs `separateImpliedBounds`: probe the node LP's unprobed
/// fractional binaries and add the violated implied-bound cuts. Bound-changing.
/// Default ON since 2026-11-26 (#2350), graduated jointly with `DISCOPT_MILP_CONFLICT`
/// on a §5 panel scored with permutation reps (row in
/// `docs/dev/flag-retirement-audit.md`: cert-clean, nodes -20 % to -22 %, no dual loss,
/// median primal gap lower at both caps); `=0` restores the search without the table
/// hook or probing. The per-round root probing is still approximated by one pass at
/// search start (the root separation has no `Domain`). Read per search, garbage refused.
pub(super) fn clique_domain_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_CLIQUE_DOMAIN") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_MILP_CLIQUE_DOMAIN={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// The search's conflict state (`DISCOPT_MILP_CONFLICT`).
///
/// Scope: one [`run`] on one model. A conflict or a global fixing is derived from that
/// model's rows, which under `DISCOPT_MILP_SYM_LEX` include the lex-leader rows: it
/// is valid only for the symmetry-reduced problem. Nothing here leaves the run. The
/// pool is created in `enable_conflicts` and dropped with the environment. The
/// driver's result carries only `status`, `x`, `obj` and `bound`. Each of those is
/// valid for the unreduced model: the rows keep a lex-max point of every orbit, so
/// they keep the optimal value and the feasibility verdict. No thread-local or static
/// state holds a conflict. A re-entry or re-solve builds a fresh pool on its own model.
#[derive(Clone)]
pub(super) struct Conflicts {
    /// HiGHS `conflictPool(5 * mip_pool_age_limit, mip_pool_soft_limit)`.
    pool: ConflictPool,
    /// The global domain (HiGHS `mipdata_->domain`): the local domain's baseline
    /// plus the pool's globally valid consequences.
    gdom: Domain,
    /// The pool's index in both domains.
    cp: usize,
    /// `gdom`'s change-stack length at the last sync into the local baseline.
    synced: usize,
    /// Conflicts from infeasible domains, from LP dual proofs, and global bound
    /// changes carried into the local baseline.
    pub added: u64,
    pub proof_added: u64,
    pub global_fixings: u64,
    /// HiGHS `mipdata_->cutpool`: the conflict cuts `generateConflict` derives from
    /// LP dual proofs and the search's pool cuts, propagated by both domains
    /// (`addCutpool`, HiGHS's `CutpoolPropagation`). Same validity scope as the
    /// conflicts: one run, this model.
    cutpool: CutPool,
    /// The cut pool's index among both domains' cut pools.
    cpi: usize,
    /// The working rows' structural parts, for rewriting a working-LP cut over the
    /// structurals ([`StructRows::to_struct`]).
    srows: StructRows,
    pub conflict_cuts: u64,
    pub pool_cuts: u64,
}

/// One conflict-analysis call's view of the environment: the pools, the queue's
/// open-node counts, the cutoff (objective units without the constant) and the
/// columns' integrality. Built by [`HighsEnv`] for its own node evaluation and handed
/// to branching ([`BranchPseudocost::conflict`]) so the conflicts HiGHS derives
/// inside `selectBranchingCandidate` run on the local domain as it stands there.
pub(super) struct ConflictCtx<'a> {
    cf: &'a mut Conflicts,
    q: &'a NodeQueue,
    lim: f64,
    ns: usize,
    is_int: &'a [bool],
    lp_iters: i64,
}

impl ConflictCtx<'_> {
    /// The conflicts the domains used while propagating (`resetAge`).
    fn reset_ages(&mut self, dom: &mut Domain) {
        let cf = &mut *self.cf;
        let resets: Vec<(usize, usize)> = dom
            .take_conflict_age_resets()
            .into_iter()
            .chain(cf.gdom.take_conflict_age_resets())
            .collect();
        for (pool, c) in resets {
            if pool == cf.cp {
                cf.pool.reset_age(c);
            }
        }
        let cut_resets: Vec<(usize, usize)> = dom
            .take_cut_age_resets()
            .into_iter()
            .chain(cf.gdom.take_cut_age_resets())
            .collect();
        for (pool, c) in cut_resets {
            if pool == cf.cpi && cf.cutpool.is_live(c as i32) {
                cf.cutpool.reset_age(c as i32);
            }
        }
    }

    /// `localdom.conflictAnalysis(conflictPool)` on an infeasible local domain.
    pub(super) fn domain(&mut self, dom: &mut Domain, scores: &mut dyn ConflictScores) {
        if !dom.infeasible() {
            return;
        }
        let cf = &mut *self.cf;
        cf.gdom.set_upper_limit(self.lim);
        let links = ConflictLinks {
            local: Some(cf.cp),
            global: Some(cf.cp),
        };
        let added = dom.conflict_analysis(&mut cf.pool, links, &mut cf.gdom, scores, self.q);
        cf.added += added.len() as u64;
        crate::profile::incr(crate::profile::Ctr::HighsMipSearchDomConflictCalls);
        if !added.is_empty() {
            crate::profile::incr(crate::profile::Ctr::HighsMipSearchDomConflictHits);
        }
        self.reset_ages(dom);
    }

    /// Proof rows `vals . x[inds] <= rhs`, each explained by conflict analysis on the
    /// local domain and offered to conflict cut generation, until one adds a conflict
    /// (HiGHS `addInfeasibleConflict` / `addBoundExceedingConflict`). Whether one did.
    pub(super) fn proofs(
        &mut self,
        dom: &mut Domain,
        scores: &mut dyn ConflictScores,
        proofs: Vec<(Vec<usize>, Vec<f64>, f64)>,
    ) -> bool {
        for (inds, vals, rhs) in proofs {
            let cf = &mut *self.cf;
            cf.gdom.set_upper_limit(self.lim);
            let links = ConflictLinks {
                local: Some(cf.cp),
                global: Some(cf.cp),
            };
            let added = dom.conflict_analysis_proof(
                &inds,
                &vals,
                rhs,
                &mut cf.pool,
                links,
                &mut cf.gdom,
                scores,
                self.q,
            );
            cf.proof_added += added.len() as u64;
            self.reset_ages(dom);
            self.generate(dom, &inds, &vals, rhs);
            if !added.is_empty() {
                crate::profile::incr(crate::profile::Ctr::HighsMipSearchProofHits);
                return true;
            }
        }
        false
    }

    /// A branching-side event ([`BranchConflict`]) on the local domain `dom`.
    pub(super) fn branch_event(
        &mut self,
        ctx: &NodeCtx<'_>,
        dom: &mut Domain,
        scores: &mut dyn ConflictScores,
        ev: BranchConflict<'_>,
    ) {
        use crate::profile::{incr, Ctr};
        match ev {
            BranchConflict::Domain => self.domain(dom, scores),
            BranchConflict::Farkas(ray) => {
                let proofs: Vec<_> = [1.0, -1.0]
                    .iter()
                    .filter_map(|&sgn| farkas_proof_row(ctx, ray, sgn))
                    .collect();
                incr(Ctr::HighsMipBranchConflictFarkas);
                self.proofs(dom, scores, proofs);
            }
            BranchConflict::Bound(y) => {
                if !bound_conflict_enabled() || !self.lim.is_finite() {
                    return;
                }
                incr(Ctr::HighsMipSearchBoundProofCalls);
                let Some(proof) = bound_proof_row(ctx, y, self.lim) else {
                    incr(Ctr::HighsMipSearchBoundProofNoRow);
                    return;
                };
                if self.proofs(dom, scores, vec![proof]) {
                    incr(Ctr::HighsMipSearchBoundProofHits);
                }
            }
        }
    }

    /// HiGHS `HighsCutGeneration::generateConflict` on a dual proof `vals . x[inds]
    /// <= rhs` of the current (infeasible) node: a lifted cover or c-MIR cut from the
    /// proof complemented at the global bounds, post-processed, its coefficients
    /// tightened on the global domain (`tightenCoefficients`) and added to the cut
    /// pool, which both domains propagate (`HighsCutGeneration.cpp:1208-1299`). The
    /// cut is valid wherever the proof is: it is a valid inequality of the proof row
    /// over the global box.
    fn generate(&mut self, dom: &mut Domain, inds: &[usize], vals: &[f64], rhs: f64) {
        let (ns, is_int) = (self.ns, self.is_int);
        let cf = &mut *self.cf;
        if cf.gdom.infeasible() || inds.iter().any(|&j| j >= ns) {
            return;
        }
        let pinds: Vec<i32> = inds.iter().map(|&j| j as i32).collect();
        let glb: Vec<f64> = inds.iter().map(|&j| cf.gdom.col_lower[j]).collect();
        let gub: Vec<f64> = inds.iter().map(|&j| cf.gdom.col_upper[j]).collect();
        let llb: Vec<f64> = inds.iter().map(|&j| dom.col_lower[j]).collect();
        let lub: Vec<f64> = inds.iter().map(|&j| dom.col_upper[j]).collect();
        let col_integral: Vec<bool> = inds.iter().map(|&j| is_int[j]).collect();
        let p = CutGenParams {
            feastol: 1e-6,
            epsilon: 1e-9,
            num_cols: ns,
        };
        let mut gen = CutGenCore::seeded(p, 0, self.lp_iters, cf.cutpool.num_cuts() as i32);
        let Some(core) = gen.generate_conflict_core(
            &pinds,
            vals,
            rhs,
            &glb,
            &gub,
            &llb,
            &lub,
            &col_integral,
            self.q,
        ) else {
            return;
        };
        let gd = &cf.gdom;
        let lb = |c: i32| gd.col_lower[c as usize];
        let ub = |c: i32| gd.col_upper[c as usize];
        let isi = |c: i32| is_int[c as usize];
        let Some(cut) = gen.postprocess_cut(core, &lb, &ub, &isi) else {
            return;
        };
        let integral = cut.integral_support && cut.integral_coefficients;
        let (cinds, mut cvals, mut crhs) = (cut.inds, cut.vals, cut.rhs.to_f64());
        tighten_coefficients_with(&lb, &ub, &isi, 1e-6, &cinds, &mut cvals, &mut crhs);
        if cinds.is_empty() || !crhs.is_finite() {
            return;
        }
        let mut obs = DomainObservers(vec![(&mut cf.gdom, cf.cpi), (dom, cf.cpi)]);
        if cf
            .cutpool
            .add_cut(&mut obs, &cinds, &cvals, crhs, integral, true, true)
            == -1
        {
            return;
        }
        cf.conflict_cuts += 1;
        // Node separation reaches the cut through `cutpool.separate` (HiGHS
        // `separationRound`), which ages it out once it stops being violated. It used
        // to be copied into the never-pruned `pool` as well, whose per-node scan grew
        // with the run (market split, 80k nodes: 5.2x the wall without conflicts).
    }
}

/// The search's pseudocost with its conflict context, handed to branching: every
/// pseudocost call goes to `pc`, and [`BranchPseudocost::conflict`] runs conflict
/// analysis on the branching's local domain when `cx` is present.
struct ConflictingPc<'a> {
    pc: &'a mut Pseudocost,
    cx: Option<ConflictCtx<'a>>,
    /// The symmetry shadow, its path set for the node being branched.
    sym: Option<&'a mut SymShadow>,
    ns: usize,
}

impl BranchPseudocost for ConflictingPc<'_> {
    fn min_reliable(&self) -> i64 {
        BranchPseudocost::min_reliable(&*self.pc)
    }
    fn set_min_reliable(&mut self, v: i64) {
        BranchPseudocost::set_min_reliable(&mut *self.pc, v)
    }
    fn set_degeneracy_factor(&mut self, f: f64) {
        BranchPseudocost::set_degeneracy_factor(&mut *self.pc, f)
    }
    fn is_reliable(&self, col: usize) -> bool {
        BranchPseudocost::is_reliable(&*self.pc, col)
    }
    fn pseudocost_up(&self, col: usize, frac: f64) -> f64 {
        BranchPseudocost::pseudocost_up(&*self.pc, col, frac)
    }
    fn pseudocost_down(&self, col: usize, frac: f64) -> f64 {
        BranchPseudocost::pseudocost_down(&*self.pc, col, frac)
    }
    fn pseudocost_up_offset(&self, col: usize, frac: f64, offset: f64) -> f64 {
        BranchPseudocost::pseudocost_up_offset(&*self.pc, col, frac, offset)
    }
    fn pseudocost_down_offset(&self, col: usize, frac: f64, offset: f64) -> f64 {
        BranchPseudocost::pseudocost_down_offset(&*self.pc, col, frac, offset)
    }
    fn score_costs(&self, col: usize, up: f64, down: f64) -> f64 {
        BranchPseudocost::score_costs(&*self.pc, col, up, down)
    }
    fn score_frac(&self, col: usize, frac: f64) -> f64 {
        BranchPseudocost::score_frac(&*self.pc, col, frac)
    }
    fn add_observation(&mut self, col: usize, delta: f64, objdelta: f64) {
        BranchPseudocost::add_observation(&mut *self.pc, col, delta, objdelta)
    }
    fn add_inference_observation(&mut self, col: usize, inferences: i64, upbranch: bool) {
        BranchPseudocost::add_inference_observation(&mut *self.pc, col, inferences, upbranch)
    }
    fn add_cutoff_observation(&mut self, col: usize, upbranch: bool) {
        BranchPseudocost::add_cutoff_observation(&mut *self.pc, col, upbranch)
    }
    fn score_up(&self, col: usize, frac: f64) -> f64 {
        BranchPseudocost::score_up(&*self.pc, col, frac)
    }
    fn score_down(&self, col: usize, frac: f64) -> f64 {
        BranchPseudocost::score_down(&*self.pc, col, frac)
    }
    fn avg_inferences_up(&self, col: usize) -> f64 {
        BranchPseudocost::avg_inferences_up(&*self.pc, col)
    }
    fn avg_inferences_down(&self, col: usize) -> f64 {
        BranchPseudocost::avg_inferences_down(&*self.pc, col)
    }
    fn conflict(&mut self, ctx: &NodeCtx<'_>, dom: &mut Domain, ev: BranchConflict<'_>) {
        if let Some(cx) = self.cx.as_mut() {
            cx.branch_event(ctx, dom, &mut *self.pc, ev);
        }
    }
    fn child_symmetry(&mut self, dom: &mut Domain, col: usize, upper: bool, val: f64) {
        if let Some(sh) = self.sym.as_deref_mut() {
            sh.reduce_child(dom, self.ns, col, upper, val);
        }
    }
    fn committed(&mut self, col: usize, upper: bool, val: f64) {
        if let Some(sh) = self.sym.as_deref_mut() {
            sh.commit(col, upper, val);
        }
    }
}

/// The working rows `A [x; s] = b` split into their structural part and their
/// singleton slack, to rewrite a cut over working columns (slacks included) as a row
/// over the structurals the domains propagate.
#[derive(Clone)]
struct StructRows {
    ns: usize,
    rows: Vec<(Vec<usize>, Vec<f64>)>,
    /// The row holds a non-structural column other than its singleton slack.
    other: Vec<bool>,
    /// Slack column -> (its row, its coefficient).
    slack_row: std::collections::HashMap<usize, (usize, f64)>,
    b: Vec<f64>,
    /// Each row's acceptance tolerance ([`row_tolerances`] over the global box).
    eps: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
}

impl StructRows {
    fn new(ctx: &NodeCtx<'_>, slacks: &[Option<(usize, f64)>]) -> Self {
        let (m, n, ns) = (ctx.m_w, ctx.n_w, ctx.ns);
        let mut rows: Vec<(Vec<usize>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); m];
        let mut nonstruct: Vec<Vec<usize>> = vec![Vec::new(); m];
        for j in 0..n {
            let (ri, rv) = ctx.csc_rc.col(j);
            for (&i, &a) in ri.iter().zip(rv) {
                if i >= m || a == 0.0 {
                    continue;
                }
                if j < ns {
                    rows[i].0.push(j);
                    rows[i].1.push(a);
                } else {
                    nonstruct[i].push(j);
                }
            }
        }
        let mut slack_row = std::collections::HashMap::new();
        let mut other = vec![false; m];
        for i in 0..m {
            let sl = slacks.get(i).copied().flatten();
            if let Some((c, coef)) = sl {
                slack_row.insert(c, (i, coef));
            }
            other[i] = nonstruct[i].iter().any(|&j| sl.is_none_or(|(c, _)| c != j));
        }
        StructRows {
            ns,
            rows,
            other,
            slack_row,
            b: ctx.b_w[..m].to_vec(),
            eps: row_tolerances(ctx.csc_rc, m, n, ctx.b_w, ctx.l_w, ctx.u_w),
            l: ctx.l_w[..ns].to_vec(),
            u: ctx.u_w[..ns].to_vec(),
        }
    }

    /// The working-LP cut `cut.coeffs . [x; s] >= cut.rhs` as `vals . x[inds] <= rhs`
    /// over the structurals, valid for every point the incumbent check accepts: each
    /// slack is replaced through its row (`s = (b_r - A_r x) / c`), the rhs widened by
    /// the row's acceptance tolerance times the multiplier, plus a relative margin as
    /// in [`farkas_proof_row`]. `None` when a slack has no singleton row, a used row
    /// holds another non-structural column, or nothing structural remains.
    fn to_struct(&self, cut: &GomoryCut) -> Option<(Vec<i32>, Vec<f64>, f64)> {
        let ns = self.ns;
        let mut w = vec![0.0f64; ns];
        let mut r = cut.rhs;
        let mut widen = 0.0f64;
        let mut scale = 1.0 + cut.rhs.abs();
        for (j, &a) in cut.coeffs.iter().enumerate() {
            if a == 0.0 {
                continue;
            }
            if j < ns {
                w[j] += a;
                continue;
            }
            let &(i, c) = self.slack_row.get(&j)?;
            if self.other[i] || c == 0.0 {
                return None;
            }
            let f = a / c;
            r -= f * self.b[i];
            scale += (f * self.b[i]).abs();
            widen += f.abs() * self.eps[i];
            let (ri, rv) = &self.rows[i];
            for (&k, &v) in ri.iter().zip(rv) {
                w[k] -= f * v;
            }
        }
        // `w . x >= r - widen`, i.e. `-w . x <= widen - r`.
        let wmax = w.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        if wmax == 0.0 || !r.is_finite() {
            return None;
        }
        let mut rhs = widen - r;
        let (mut inds, mut vals) = (Vec::new(), Vec::new());
        for (j, &wj) in w.iter().enumerate() {
            let a = -wj;
            if a == 0.0 {
                continue;
            }
            let (lj, uj) = (self.l[j], self.u[j]);
            let mag = [lj, uj]
                .iter()
                .filter(|v| v.abs() < INF)
                .fold(0.0f64, |acc, v| acc.max(v.abs()));
            scale += a.abs() * mag;
            if a.abs() <= 1e-12 * wmax {
                let lo = if a > 0.0 { lj } else { uj };
                if lo.abs() < INF {
                    rhs -= a * lo;
                    continue;
                }
            }
            inds.push(j as i32);
            vals.push(a);
        }
        if inds.is_empty() || !rhs.is_finite() {
            return None;
        }
        rhs += 1e-9 * scale;
        Some((inds, vals, rhs))
    }
}

/// `HighsLpRelaxation::computeDualInfProof` in discopt's working form: the verified
/// Farkas ray `ray` (solve coordinates) of an infeasible node LP, times `sgn`, as a
/// proof row `vals . x[inds] <= rhs` over the structurals that every point the
/// incumbent check accepts satisfies (so it is valid globally, not just at the node).
///
/// With `y` the ray in original units and `w = A^T y` over all `n_w` columns, every
/// `x` with `A [x; s] = b` has `sum_{j<ns} w_j x_j = y.b - sum_{j>=ns} w_j s_j`, so over
/// the GLOBAL slack box `-sum_{j<ns} w_j x_j <= -(y.b - sum_{j>=ns} max(w_j l_j, w_j
/// u_j))`. The rhs is widened by `sum_i |y_i| eps_i` (each row's acceptance tolerance,
/// [`row_tolerances`] over the global box) and a relative margin, and a structural with
/// a negligible coefficient is moved to the rhs at its worst global bound. `None` when
/// a slack (or such a structural) the proof needs is unbounded.
fn farkas_proof_row(
    ctx: &NodeCtx<'_>,
    ray: &[f64],
    sgn: f64,
) -> Option<(Vec<usize>, Vec<f64>, f64)> {
    let (m, n, ns) = (ctx.m_w, ctx.n_w, ctx.ns);
    let mut y: Vec<f64> = ray.iter().take(m).map(|v| sgn * v).collect();
    if y.len() < m {
        return None;
    }
    if let Some(sc) = ctx.scaling {
        sc.unscale_dual(&mut y);
    }
    proof_row_from_dual(ctx.csc_rc, m, n, ns, ctx.b_w, ctx.l_w, ctx.u_w, y, None)
}

/// Stored node bases kept at once (`DISCOPT_HIGHS_NODE_BASIS`); the oldest node ids
/// go first. HiGHS shares one basis among a node's descendants and frees it with them;
/// a cap bounds the memory without tracking that.
const NODE_BASIS_CAP: usize = 4096;

/// `DISCOPT_HIGHS_NODE_BASIS`: HiGHS's node basis storage in the HiGHS-design search
/// (`NodeData::nodeBasis`): a node reached by a backtrack or a queue pick starts its LP
/// from its parent's optimal basis, not from the last LP solved. Changes the pivot path
/// only (every node LP is still solved to its own optimum). Default ON since 2026-12-21
/// (graduated with the #2674 bundle, performance-plan section 193); `=0` opts out.
fn node_basis_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_NODE_BASIS") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_HIGHS_NODE_BASIS={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// `DISCOPT_HIGHS_LP_OBJ_BOUND`: HiGHS's LP objective limit on the search's node LPs
/// (`HighsLpRelaxation::setObjectiveLimit(upper_limit)` before `evaluateNode`): the
/// dual simplex stops once its dual objective passes the cutoff plus HiGHS's offset
/// (`max(1000 feastol, |limit| 1e-14)`), and the node is pruned on the safe bound from
/// the exported duals ([`super::node_lp`]); a bound that does not clear the cutoff
/// re-solves the LP without the limit. Changes the pivot work and what a pruned node
/// leaves behind (no LP objective, point or basis), never which nodes the cutoff
/// prunes. Default ON since 2026-12-21 (graduated with the #2674 bundle, performance-plan section 193); `=0` opts out.
fn lp_obj_bound_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE_LP_OBJ_BOUND.with(|f| f.get()) {
        return v;
    }
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_HIGHS_LP_OBJ_BOUND") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => {
                panic!("DISCOPT_HIGHS_LP_OBJ_BOUND={other:?} is not recognized (expected 1 or 0)")
            }
        },
    })
}

/// HiGHS's `setObjectiveLimit` offset for a non-integral objective, over the solve-space
/// cutoff `lim`: the dual loop stops above `lim + offset`.
fn lp_obj_bound_offset(lim: f64) -> f64 {
    (1000.0 * 1e-6f64).max(lim.abs() * 1e-14)
}

/// `DISCOPT_HIGHS_SYM_SB_CHILDREN`: symmetry reductions (orbital reduction,
/// orbitopal and dynamic lex fixing, whichever are on) in each strong-branching child,
/// over the node's path plus the child's branching, as HiGHS's `strongBranch` calls
/// `orbitalFixing` / `propagateOrbitopes`. Bound-changing: the child LP, its score and
/// what it proves change.
/// Default ON since 2026-12-21 (graduated with the #2674 bundle, performance-plan section 193); `=0` opts out.
fn sym_sb_children_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_SYM_SB_CHILDREN") {
        Err(_) => true,
        Ok(v) => {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => true,
                "0" | "false" | "no" | "off" | "" => false,
                other => {
                    panic!("DISCOPT_HIGHS_SYM_SB_CHILDREN={other:?} is not recognized (expected 1 or 0)")
                }
            }
        }
    }
}

/// `DISCOPT_HIGHS_BOUND_CONFLICT`: HiGHS's `addBoundExceedingConflict` in the
/// HiGHS-design search (a node pruned by its LP bound yields a dual proof row for
/// conflict analysis), plus the conflict calls HiGHS makes inside branching. Default
/// ON (graduated 2026-12-06: MIPLIB-38 x 3 at 20 s, 87 -> 102 certified, 0
/// incorrect, no row lost); `=0` opts out.
fn bound_conflict_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_BOUND_CONFLICT") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => {
                panic!("DISCOPT_HIGHS_BOUND_CONFLICT={other:?} is not recognized (expected 1 or 0)")
            }
        },
    }
}

/// HiGHS `computeDualProof` (`HighsLpRelaxation.cpp:839-930`): the row duals `y` of a
/// node LP whose objective passed the upper limit `upper` (objective units without the
/// constant), aggregated with the objective row `c·x <= upper` into one globally valid
/// row over the structurals that no improving solution in the conflict's box
/// satisfies. `y` is the unscaled dual over `ctx.csc_rc` (`NodeLp::rc_dual`). Any `y`
/// gives a valid row (`c·x = (c - Aᵀy)·x + yᵀb`), so the proof needs no optimality.
fn bound_proof_row(
    ctx: &NodeCtx<'_>,
    y: &[f64],
    upper: f64,
) -> Option<(Vec<usize>, Vec<f64>, f64)> {
    let (m, n, ns) = (ctx.m_w, ctx.n_w, ctx.ns);
    if y.len() < m || !upper.is_finite() || ctx.c_w.len() < n {
        return None;
    }
    proof_row_from_dual(
        ctx.csc_rc,
        m,
        n,
        ns,
        ctx.b_w,
        ctx.l_w,
        ctx.u_w,
        y[..m].to_vec(),
        Some((ctx.c_w, upper)),
    )
}

/// The body of [`farkas_proof_row`] once the ray `y` is in original units, over the
/// unscaled working matrix `csc` (`m` rows, `n` columns, the first `ns` structural)
/// with rhs `b` and the global box `l`/`u`. With `obj = Some((c, upper))` the row
/// `c·x <= upper` joins the aggregation (the bound-exceeding proof, [`bound_proof_row`]):
/// every column's weight becomes `(Aᵀy)_j - c_j` and `upper` adds to the rhs.
#[allow(clippy::too_many_arguments)]
fn proof_row_from_dual(
    csc: &SparseCols,
    m: usize,
    n: usize,
    ns: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
    mut y: Vec<f64>,
    obj: Option<(&[f64], f64)>,
) -> Option<(Vec<usize>, Vec<f64>, f64)> {
    let eps = row_tolerances(csc, m, n, b, l, u);
    let cost = |j: usize| obj.map_or(0.0, |(c, _)| c[j]);
    let col_w = |j: usize, y: &[f64]| -> f64 {
        let (rows, vals) = csc.col(j);
        rows.iter()
            .zip(vals)
            .filter(|(i, _)| **i < m)
            .map(|(&i, &a)| a * y[i])
            .sum::<f64>()
            - cost(j)
    };
    // HiGHS `storeDualInfProof` aggregates only the rows whose ray weight points at a
    // finite side (`if (lp.row_upper_[iRow] == kHighsInf) continue;` and the lower
    // mirror): a row whose weight would need its infinite side is left out of the
    // aggregation instead of failing the proof. Any subset of the rows, each with a
    // weight of the sign its finite side allows, aggregates to a valid inequality, so
    // dropping a row is sound (the proof can only get weaker, and conflict analysis
    // then simply finds nothing). In this working form a row's sides are its singleton
    // slack's bounds: the weight `w_s = sigma * y_i` needs `u_s` when positive and `l_s`
    // when negative. A slack shared by several rows is not dropped (`None` below).
    for j in ns..n {
        let (rows, vals) = csc.col(j);
        let mut it = rows.iter().zip(vals).filter(|(i, a)| **i < m && **a != 0.0);
        let (Some((&i, &sigma)), None) = (it.next(), it.next()) else {
            continue;
        };
        let wj = sigma * y[i] - cost(j);
        if wj == 0.0 {
            continue;
        }
        let side = if wj > 0.0 { u[j] } else { l[j] };
        if side.abs() >= INF && cost(j) == 0.0 {
            y[i] = 0.0;
        }
    }
    let w: Vec<f64> = (0..n).map(|j| col_w(j, &y)).collect();
    let yb: f64 = (0..m).map(|i| y[i] * b[i]).sum();
    let mut scale = 1.0 + (0..m).map(|i| (y[i] * b[i]).abs()).sum::<f64>();
    let mut beta = yb;
    for j in ns..n {
        let wj = w[j];
        if wj == 0.0 {
            continue;
        }
        let hi = if wj > 0.0 { u[j] } else { l[j] };
        if hi.abs() >= INF {
            return None;
        }
        beta -= wj * hi;
        scale += (wj * hi).abs();
    }
    let wmax = w[..ns].iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if wmax == 0.0 {
        return None;
    }
    let upper = obj.map_or(0.0, |(_, up)| up);
    scale += upper.abs();
    let mut rhs = upper - beta + (0..m).map(|i| y[i].abs() * eps[i]).sum::<f64>();
    let (mut inds, mut vals) = (Vec::new(), Vec::new());
    for j in 0..ns {
        let a = -w[j];
        if a == 0.0 {
            continue;
        }
        let mag = [l[j], u[j]]
            .iter()
            .filter(|v| v.abs() < INF)
            .fold(0.0f64, |acc, v| acc.max(v.abs()));
        scale += a.abs() * mag;
        if a.abs() <= 1e-12 * wmax {
            // Drop `a x_j`: the rest is `<= rhs - a x_j <= rhs - min(a l_j, a u_j)`
            // over the global box.
            let lo = if a > 0.0 { l[j] } else { u[j] };
            if lo.abs() >= INF {
                inds.push(j);
                vals.push(a);
                continue;
            }
            rhs -= a * lo;
            continue;
        }
        inds.push(j);
        vals.push(a);
    }
    if inds.is_empty() || !rhs.is_finite() {
        return None;
    }
    rhs += 1e-9 * scale;
    // The sums' rounding, on the columns where no right-hand side pays for it (#3054).
    for (&j, a) in inds.iter().zip(&mut vals) {
        if finite_reach(l[j], u[j]).is_none() {
            let (rows, entries) = csc.col(j);
            let (mut sum, mut err) = (0.0, 0.0);
            for (&i, &v) in rows.iter().zip(entries).filter(|(i, _)| **i < m) {
                err += add_prod_err(&mut sum, v, y[i]);
            }
            err += add_prod_err(&mut sum, -1.0, cost(j));
            *a = within_err(*a, err, (l[j], u[j]), &mut rhs)?;
        }
    }
    Some((inds, vals, rhs))
}

/// Cut rows the search's LP may carry at once, beyond the root's: bounds the per-LP
/// cost of discopt's per-node GMI (the falsified 1d-5 fold doubled it with unmanaged
/// rows). Under `DISCOPT_HIGHS_SEARCH_SEPA` (`hsep_separation`) there is no cap: HiGHS's
/// `separationRound` bounds the LP by ageing alone (`performAging(true)` after each
/// `resolveLp`), and with the cap the search LP sat at it and later rounds added
/// nothing (#2674, enlight_hard: 1,270 nodes uncapped vs 4,036 capped; HiGHS 1,023).
fn search_cut_cap(base_rows: usize, hsep_separation: bool) -> usize {
    if hsep_separation {
        usize::MAX
    } else {
        base_rows.max(100)
    }
}

/// #2895: waiting points repaired before one node, and tangent rounds per point or node.
const TERM_POINTS_PER_NODE: usize = 4;
const TERM_ROUNDS: usize = 100;

/// The row update of HiGHS `performAging(deleteRows)` (`HighsLpRelaxation.cpp:
/// 629-677`): a row whose slack is basic ages (without `delete_rows` only once it
/// has started to), a nonbasic row with a nonzero dual is reset. With `delete_rows`
/// an epoch passes; every `max(agelimit/2, 2)`-th epoch the limit `min(epochs,
/// agelimit)` is returned, and the basic rows older than it are due for deletion.
fn highs_age_rows(
    rows: &mut [CutLpRow],
    basic: impl Fn(usize) -> bool,
    y: &[f64],
    delete_rows: bool,
    epochs: &mut u32,
) -> Option<u32> {
    let mut due = None;
    if delete_rows {
        *epochs += 1;
        if (*epochs).is_multiple_of((CUT_LP_AGE_LIMIT >> 1).max(2)) {
            due = Some(CUT_LP_AGE_LIMIT.min(*epochs));
        }
    }
    for r in rows.iter_mut() {
        if basic(r.col) {
            if delete_rows || r.age != 0 {
                r.age = r.age.saturating_add(1);
            }
        } else if y[r.row].abs() > CUT_LP_DUAL_TOL {
            r.age = 0;
        }
    }
    due
}

/// `DISCOPT_HIGHS_NODE_SEPA_BACKOFF` (#2895, default ON, `=0` opts out): node separation
/// runs less often while it closes little of the node's gap ([`SepaBackoff`]).
fn node_sepa_backoff_enabled() -> bool {
    match std::env::var("DISCOPT_HIGHS_NODE_SEPA_BACKOFF") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "" => true,
            "0" | "false" | "no" | "off" => false,
            other => panic!(
                "DISCOPT_HIGHS_NODE_SEPA_BACKOFF={other:?} is not recognized (expected 1 or 0)"
            ),
        },
    }
}

/// When to separate at a node (#2895). HiGHS does it at every node a plunge starts from.
/// That is what solves `mik-250-20-75-*`, where a call closes about 65 % of the gap
/// between the node's LP and the cutoff. On the big-M layout masters (`fo7_ar25_1`) a
/// call closes 8 % and costs, with the rows it leaves in the LP, half the node rate.
///
/// So the mean closure is tracked, and while it is below [`Self::MIN_CLOSURE`] the calls
/// thin out: 1, 3, 7, ... up to [`Self::MAX_SKIP`] are skipped between two of them. A
/// call that lifts the mean back restores every node. Nothing here reads a clock, and
/// a skipped call only leaves the relaxation as it is.
#[derive(Clone, Debug)]
struct SepaBackoff {
    enabled: bool,
    mean: f64,
    skip: u32,
    left: u32,
}

impl SepaBackoff {
    const MIN_CLOSURE: f64 = 0.25;
    /// Weight of the newest call in the mean.
    const WEIGHT: f64 = 0.1;
    const MAX_SKIP: u32 = 63;

    fn new(enabled: bool) -> Self {
        SepaBackoff {
            enabled,
            mean: 1.0,
            skip: 0,
            left: 0,
        }
    }

    /// Is this node's separation due? Counts the node down when not.
    fn due(&mut self) -> bool {
        if self.left == 0 {
            return true;
        }
        self.left -= 1;
        false
    }

    /// A call took the node's LP from `before` to `after` under cutoff `limit`. Without a
    /// finite cutoff there is no gap to measure against and nothing changes.
    fn record(&mut self, before: f64, after: f64, limit: f64) {
        let gap = limit - before;
        if !self.enabled || !(gap > 0.0 && gap < 1e15) {
            return;
        }
        let closed = ((after - before) / gap).clamp(0.0, 1.0);
        self.mean += Self::WEIGHT * (closed - self.mean);
        self.skip = if self.mean < Self::MIN_CLOSURE {
            (2 * self.skip + 1).min(Self::MAX_SKIP)
        } else {
            0
        };
        self.left = self.skip;
    }
}

/// New cut rows one node's separation may add.
const SEARCH_CUTS_PER_NODE: usize = 20;

/// The search's own copy of the working LP once it carries cut rows (step 2.1): the
/// driver's root working LP plus managed cut rows `a·x - s = rhs`, `s >= 0`. Every
/// cut row's coefficients are over the base columns (the driver's working columns):
/// a cut found at a node, which may use cut slacks, is rewritten by substituting
/// `s_r = a_r·x - rhs_r` (an identity on the LP) before it is stored, so deleting a
/// row never touches another.
#[derive(Clone)]
pub(super) struct SearchLp {
    csc: SparseCols,
    b: Vec<f64>,
    c: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    is_int_full: Vec<bool>,
    m: usize,
    n: usize,
    problem: ScaledProblem,
    slack_l: Vec<f64>,
    slack_u: Vec<f64>,
    rows: Vec<CutLpRow>,
    /// HiGHS `HighsLpRelaxation::epochs`: `performAging(true)` calls so far.
    epochs: u32,
    /// HiGHS `lastAgeCall`: the LP iteration count at the last ageing.
    last_age_iters: i64,
    /// Separation appended rows; the next dual-feasible solve is the resolve after
    /// which HiGHS's `separationRound` calls `performAging(true)`.
    epoch_due: bool,
    /// An epoch fell due for deletion (`min(epochs, agelimit)`); `after_round`
    /// deletes the rows above it whose slack is still basic.
    delete_limit: Option<u32>,
}

impl SearchLp {
    fn from_base(base: &NodeCtx<'_>) -> Self {
        let csc = base.csc_rc.clone();
        let problem = ScaledProblem::new(csc.clone(), base.m_w, base.n_w, base.c_w, base.b_w);
        SearchLp {
            csc,
            b: base.b_w.to_vec(),
            c: base.c_w.to_vec(),
            l: base.l_w.to_vec(),
            u: base.u_w.to_vec(),
            is_int_full: base.is_int_full.to_vec(),
            m: base.m_w,
            n: base.n_w,
            problem,
            slack_l: base.slack_l.to_vec(),
            slack_u: base.slack_u.to_vec(),
            rows: Vec::new(),
            epochs: 0,
            last_age_iters: -1,
            epoch_due: false,
            delete_limit: None,
        }
    }

    fn rebuild(&mut self, ns: usize) {
        self.problem = ScaledProblem::new(self.csc.clone(), self.m, self.n, &self.c, &self.b);
        self.slack_l = self.l[ns..].to_vec();
        self.slack_u = self.u[ns..].to_vec();
    }

    /// `cut` (over the current columns) over the base columns `0..n0`.
    fn to_base(&self, cut: &GomoryCut, n0: usize) -> GomoryCut {
        let mut out = GomoryCut {
            coeffs: cut.coeffs[..cut.coeffs.len().min(n0)].to_vec(),
            rhs: cut.rhs,
        };
        out.coeffs.resize(n0, 0.0);
        for r in &self.rows {
            let g = cut.coeffs.get(r.col).copied().unwrap_or(0.0);
            if g == 0.0 {
                continue;
            }
            for (j, &v) in r.cut.coeffs.iter().enumerate() {
                if v != 0.0 {
                    out.coeffs[j] += g * v;
                }
            }
            out.rhs += g * r.cut.rhs;
        }
        out
    }
}

/// The working LP the search's components see: the driver's, or the search's own once
/// it carries cut rows.
fn make_ctx<'x>(
    base: &NodeCtx<'x>,
    lp: &'x Option<SearchLp>,
    simplex: &'x Option<SimplexOptions>,
) -> NodeCtx<'x> {
    let base = &NodeCtx {
        simplex: simplex.as_ref().unwrap_or(base.simplex),
        ..*base
    };
    let Some(lp) = lp else { return *base };
    NodeCtx {
        b_w: &lp.b,
        c_w: &lp.c,
        l_w: &lp.l,
        u_w: &lp.u,
        scaling: lp.problem.scaling(),
        sc: lp.problem.solve_c(),
        sb: lp.problem.solve_b(),
        csc: lp.problem.solve_matrix(),
        csc_rc: lp.problem.original_matrix(),
        problem: &lp.problem,
        slack_l: &lp.slack_l,
        slack_u: &lp.slack_u,
        is_int_full: &lp.is_int_full,
        m_w: lp.m,
        n_w: lp.n,
        ..*base
    }
}

/// One node's box and id, as a debugger batch: `(lower, upper, ids)`.
type DbgBatch<'x> = (&'x [Vec<f64>], &'x [Vec<f64>], &'x [NodeId]);

/// The production search environment.
pub(super) struct HighsEnv<'a, 'b> {
    ctx: &'a NodeCtx<'b>,
    lim: &'a Limits,
    sub_mip: Option<SubMip<'a>>,
    pub eval: HighsEval,
    pub pc: Pseudocost,
    pub q: NodeQueue,
    pub best: Option<(Vec<f64>, f64)>,
    nseen: usize,
    pub nodes: i64,
    pub commits: usize,
    pub branched: usize,
    pub heuristic_hits: usize,
    pub stop: Option<Stop>,
    gap_stop: bool,
    stall_redive_done: bool,
    /// This is one worker of a parallel tree.
    shares_tree: bool,
    /// Open subtrees on the search's node stack at the last limit check.
    open_on_stack: usize,
    /// Open nodes evaluated so far that had no lower bound.
    boundless: usize,
    /// Node separation's cuts (globally valid Gomory cuts found at nodes), offered to
    /// later nodes' separation; with signatures for deduplication.
    pool: Vec<GomoryCut>,
    pool_sigs: std::collections::HashSet<Vec<(u32, i64)>>,
    pub sep_calls: usize,
    pub sep_lifts: usize,
    pub sub_mip_hits: usize,
    /// The queue slot of the node emplaced last (for [`SearchEnv::queue_tag`]).
    last_slot: i64,
    pub dbg: Option<Debugger<'a>>,
    /// The external node bound (`MilpBoundHook`): distinct nodes offered so far, the
    /// last node's value (a node is re-evaluated within a round; the hook is asked
    /// once), and the call/raise counts.
    hook_nodes: usize,
    hook_last: Option<(u64, Option<f64>)>,
    pub bound_hook_calls: usize,
    pub bound_hook_raised: usize,
    /// Step 2.1 (`DISCOPT_HIGHS_SEARCH_CUT_LP`): the search's own LP once it carries
    /// cut rows, and the signatures of the cuts currently in it.
    cut_lp: bool,
    lp: Option<SearchLp>,
    /// The last evaluation stored duals of the current LP (`last_dual`).
    dual_fresh: bool,
    in_lp: std::collections::HashSet<Vec<(u32, i64)>>,
    /// LP cut rows selected from the conflict `cutpool` (signature -> pool index):
    /// HiGHS `lpCutRemoved` when the row leaves the LP, so the cut ages again.
    pool_lp: std::collections::HashMap<Vec<(u32, i64)>, i32>,
    pub cut_rows_added: usize,
    sepa_backoff: SepaBackoff,
    pub cut_rows_deleted: usize,
    /// Root cuts the pool started with (step 2.1).
    pub seeded_pool: usize,
    /// `DISCOPT_HIGHS_SEARCH_CHECK_POINT` (debug instrument, [`refcheck`]).
    refp: Option<refcheck::RefCheck>,
    /// Tree weight the queue pruned (`emplaceNode`, `performBounding`): with the
    /// search's own `treeweight`, HiGHS's `pruned_treeweight`.
    queue_pruned: f64,
    /// The search's `(treeweight, nleaves, nodes)` at the last node processed.
    progress: (f64, i64, i64),
    /// When the search started, and this depth's heuristic seconds then
    /// (`DISCOPT_HIGHS_HEUR_TIME_CHARGE`).
    search_t0: (crate::clock::Instant, f64),
    /// Consecutive stall installs (`numStallNodes`).
    stall_nodes: usize,
    /// Strict improvements adopted (`numImprovingSols`).
    improving_sols: usize,
    /// `DISCOPT_MILP_CONFLICT`.
    conf: Option<Conflicts>,
    /// `DISCOPT_HIGHS_LURKING_REDCOST`: the top-level root's lurking store.
    lurking: Option<super::lurking::Lurking>,
    /// The id of the node evaluated last (profile split of node-LP iterations).
    last_eval: Option<u64>,
    /// The box [`Self::node_selected`] reports instead of the live domain: set by
    /// `committed_selected` to what strong branching recorded for that commit (#2664).
    selected_box: Option<(Vec<f64>, Vec<f64>)>,
    /// `NodeData::nodeBasis` (`DISCOPT_HIGHS_NODE_BASIS`): each evaluated node's
    /// optimal LP basis and reduced costs, keyed by node id, for its children to start
    /// from when the search reaches them by a backtrack or a queue pick. Cleared when
    /// cut rows are deleted (HiGHS drops a stored basis whose row count no longer
    /// matches); the oldest ids are evicted past [`NODE_BASIS_CAP`]. Each entry also
    /// records `cut_rows_deleted` when it was stored, and is used only while that count
    /// is unchanged: a basis is extended with basic slacks for rows appended since, which
    /// is right only if no row before them was deleted (the delete path clears the map
    /// too; the count guards any path that does not).
    #[allow(clippy::type_complexity)]
    node_bases: std::collections::BTreeMap<u64, (Basis, Option<Vec<f64>>, usize)>,
    /// `DISCOPT_HIGHS_SEARCH_SEPA`: the root's separation subsystem (separators,
    /// clique table, variable bounds and cut pool), carried into the search as HiGHS
    /// carries `mipdata.cutpool` and the `HighsSeparation` separators; node separation
    /// then runs [`RootSeparation::round_node`] on the search's LP. `None` runs
    /// discopt's node GMI.
    hsep: Option<&'a mut crate::lp::highs_cutgen::bridge::RootSeparation>,
    /// [`node_iter_limit_enabled`]: the simplex options of the search's LP solves,
    /// `max_iter` the node iteration limit; `None` uses the driver's.
    node_simplex: Option<SimplexOptions>,
    /// `mipdata_->avgrootlpiters` and `firstrootlpiters`.
    avg_root_iters: f64,
    first_root_iters: i64,
    /// Pool index of each search-LP cut row that came from [`Self::hsep`] (by the
    /// base-form cut's signature), reported back when the row leaves the LP.
    hsep_ids: std::collections::HashMap<Vec<(u32, i64)>, i32>,
    /// LP iterations already reported to [`Self::hsep`] (its separators' seed).
    hsep_iters: i64,
    /// The root LP's objective (`rootlpsolobj`), the reference of
    /// [`Self::separate_highs`]'s progress test.
    root_obj: f64,
    /// The node LP's objective at its last evaluation or separation resolve.
    last_lp_obj: f64,
    /// The last separation resolve was not trusted (`!scaledOptimal`).
    resolved_untrusted: bool,
    /// `DISCOPT_MILP_SYM_DYNAMIC` / `DISCOPT_MILP_SYM_ORBITAL` (top-level search
    /// only).
    shadow: Option<SymShadow>,
    /// `Limits::max_nodes`, or a parallel worker's share of it ([`tree_par`]).
    node_cap: usize,
    /// #2895: the integer assignments [`Self::polish_term_points`] has repaired or
    /// given up on.
    term_done: std::collections::HashSet<Vec<i64>>,
}

/// `DISCOPT_MILP_SYM_DYNAMIC` / `DISCOPT_MILP_SYM_ORBITAL`: the model's verified
/// automorphisms and the shadow of the search tree they are applied over (see
/// [`crate::lp::highs_cutgen::sym_dynamic`] and
/// [`crate::lp::highs_cutgen::sym_orbital`]).
#[derive(Clone)]
struct SymShadow {
    lex: Option<std::sync::Arc<crate::lp::highs_cutgen::sym_dynamic::DynamicLex>>,
    orb: Option<std::sync::Arc<crate::lp::highs_cutgen::sym_orbital::OrbitalReduction>>,
    otl: Option<std::sync::Arc<crate::lp::highs_cutgen::sym_orbitopal::DynamicOrbitopes>>,
    /// Every created node: its parent and the branching change that created it.
    tree: std::collections::HashMap<u64, (Option<u64>, Option<QDomainChange>)>,
    /// The structural box the search started from (set at the root), and the columns
    /// whose orbit it treats unequally (orbital reduction never uses their
    /// generators).
    root_lo: Vec<f64>,
    root_hi: Vec<f64>,
    broken: Vec<bool>,
    /// The node's branchings, root to node: `(column, is_upper, value)`.
    path: Vec<(usize, bool, f64)>,
    order: Vec<usize>,
    out: Vec<(usize, bool, f64)>,
}

impl SymShadow {
    /// Dynamic lex reduction, orbital reduction and orbitopal fixing over the branchings
    /// in `self.path` / `self.order`, then domain propagation, to a fixpoint (capped;
    /// stopping early only forgoes reductions).
    fn reduce(&mut self, dom: &mut Domain, ns: usize) {
        use crate::profile::{incr_by, Ctr};
        for _ in 0..5 {
            self.out.clear();
            let mut k = 0;
            if let Some(otl) = self.otl.as_ref() {
                let kt = otl.propagate(
                    &self.order,
                    &dom.col_lower[..ns],
                    &dom.col_upper[..ns],
                    dom.feastol(),
                    &mut self.out,
                );
                incr_by(Ctr::MilpOrbitopalFixings, kt as u64);
                k += kt;
            }
            if let Some(orb) = self.orb.as_ref() {
                let ko = orb.propagate(
                    &self.path,
                    &self.root_lo,
                    &self.root_hi,
                    &self.broken,
                    &dom.col_lower[..ns],
                    &dom.col_upper[..ns],
                    dom.feastol(),
                    &mut self.out,
                );
                incr_by(Ctr::MilpSymOrbFixings, ko as u64);
                k += ko;
            }
            if let Some(lex) = self.lex.as_ref() {
                // Over the bounds before the orbital changes: each propagator's
                // consequences hold for the same box, and the next round sees both.
                let kl = lex.propagate(
                    &self.order,
                    &dom.col_lower[..ns],
                    &dom.col_upper[..ns],
                    dom.feastol(),
                    &mut self.out,
                );
                incr_by(Ctr::MilpSymDynFixings, kl as u64);
                k += kl;
            }
            if k == 0 {
                break;
            }
            dom.apply_symmetry_tightenings(&self.out);
            if dom.infeasible() {
                break;
            }
            dom.propagate();
            if dom.infeasible() {
                break;
            }
        }
    }

    /// Strong branching committed the node to a child: append that branching to the
    /// path. Its domain already holds it, and the stabilizer may keep only the
    /// automorphisms that respect it. Left out, orbital fixing took the committed
    /// bound for one that every column of the orbit shares, closed later probes that
    /// held the optimum, and certified a wrong value. The node's own evaluation
    /// rebuilds the path from the shadow tree ([`HighsEnv::sym_dynamic`]).
    fn commit(&mut self, col: usize, upper: bool, val: f64) {
        self.path.push((col, upper, val));
        if !self.order.contains(&col) {
            self.order.push(col);
        }
    }

    /// [`Self::reduce`] in a strong-branching child of the node `self.path` was last
    /// set for: the node's path with the child's branching `(col, is_upper, val)`
    /// appended, which is the path the child would have as a node of its own
    /// (HiGHS's `orbitalFixing` / `propagateOrbitopes` in `strongBranch`).
    fn reduce_child(&mut self, dom: &mut Domain, ns: usize, col: usize, upper: bool, val: f64) {
        if dom.infeasible() {
            return;
        }
        let new_col = !self.order.contains(&col);
        self.path.push((col, upper, val));
        if new_col {
            self.order.push(col);
        }
        crate::profile::incr(crate::profile::Ctr::MilpSymSbChildren);
        self.reduce(dom, ns);
        self.path.pop();
        if new_col {
            self.order.pop();
        }
    }
}

impl<'a, 'b> HighsEnv<'a, 'b> {
    /// Fire a debugger checkpoint; a `Stop` ends the search (uncertified).
    #[allow(clippy::too_many_arguments)]
    fn fire(
        &mut self,
        cp: MilpCheckpoint,
        batch: Option<DbgBatch<'_>>,
        lineage: Option<&[NodeLineage]>,
        created: Option<&[NodeLineage]>,
        best: Option<(f64, &[f64])>,
    ) {
        let Some(d) = self.dbg.as_ref() else { return };
        let inc = self.best.as_ref().map(|b| b.1);
        let gap = match inc {
            Some(v) if d.bound.is_finite() => ((v - d.bound) / v.abs().max(1.0)).max(0.0),
            _ => f64::INFINITY,
        };
        let state = MilpDebugState {
            checkpoint: cp,
            iteration: d.iter,
            // The count the result reports (`Outcome::nodes`).
            total_nodes: self.nodes.max(0) as usize,
            open_nodes: self.q.num_nodes() as usize + self.open_on_stack,
            incumbent: inc,
            bound: d.bound,
            gap,
            elapsed: d.t_start.elapsed().as_secs_f64(),
            n_vars: self.ctx.ns,
            batch_lb: batch.map(|b| b.0),
            batch_ub: batch.map(|b| b.1),
            batch_ids: batch.map(|b| b.2),
            batch_lineage: lineage,
            created,
            batch_best_bound: best.map(|b| b.0),
            batch_best_x: best.map(|b| b.1),
            incumbent_x: self
                .best
                .as_ref()
                .filter(|_| cp == MilpCheckpoint::IncumbentFound)
                .map(|(x, _)| &x[..self.ctx.ns.min(x.len())]),
        };
        if matches!(d.hook.checkpoint(&state), MilpDebugControl::Stop) && self.stop.is_none() {
            self.stop = Some(Stop::Debugger);
        }
    }

    /// Tell the debugger of the relaxation of `node`, solved in `iterations`.
    fn tell_relaxed(&self, node: &NodeData, r: SearchResult, iterations: i64) {
        let Some(d) = self.dbg.as_ref() else { return };
        let ns = self.ctx.ns;
        let dom = &self.eval.dom;
        let empty = matches!(
            r,
            SearchResult::DomainInfeasible | SearchResult::LpInfeasible
        );
        let own = d.best.as_ref().filter(|b| b.0 == node.ident.id);
        let relaxed = NodeRelaxation {
            status: match r {
                _ if empty => "infeasible",
                SearchResult::BoundExceeding => "past the best value",
                _ if own.is_some() => "optimal",
                _ => "no answer",
            },
            bound: if empty {
                f64::INFINITY
            } else {
                node.lower_bound
            },
            value: if empty {
                f64::INFINITY
            } else {
                node.lp_objective
            },
            iterations: iterations.max(0) as usize,
            domain: (&dom.col_lower[..ns], &dom.col_upper[..ns]),
            x: own.map(|b| &b.2[..]),
        };
        let lineage = [d.lineage[&node.ident.id]];
        let state = MilpDebugState {
            checkpoint: MilpCheckpoint::AfterSelect,
            iteration: d.iter,
            total_nodes: self.nodes.max(0) as usize,
            open_nodes: self.q.num_nodes() as usize + self.open_on_stack,
            incumbent: self.best.as_ref().map(|b| b.1),
            bound: d.bound,
            gap: f64::INFINITY,
            elapsed: d.t_start.elapsed().as_secs_f64(),
            n_vars: ns,
            batch_lb: None,
            batch_ub: None,
            batch_ids: None,
            batch_lineage: Some(&lineage),
            created: None,
            batch_best_bound: None,
            batch_best_x: None,
            incumbent_x: None,
        };
        d.hook.relaxed(&state, &[relaxed]);
    }

    /// `DISCOPT_HIGHS_SEARCH_CHECK_POINT`: whether the local domain holds the point.
    fn ref_in_domain(&self) -> Option<bool> {
        let rc = self.refp.as_ref()?;
        let ns = self.ctx.ns;
        Some(
            !self.eval.dom.infeasible()
                && rc.contains(
                    &self.eval.dom.col_lower[..ns],
                    &self.eval.dom.col_upper[..ns],
                ),
        )
    }

    /// A popped queue slot: forget it if it held the point.
    fn ref_popped(&mut self, how: &str, slot: i64) {
        if let Some(rc) = self.refp.as_mut() {
            if rc.slots.remove(&slot) {
                eprintln!(
                    "HIGHS_SEARCH_TRACE popped {how} slot={slot} n={}",
                    self.nodes
                );
            }
        }
    }

    /// Every tracked queue slot holding the point must still be queued.
    fn ref_slots_kept(&mut self, kind: &str) {
        let Some(rc) = self.refp.as_mut() else { return };
        let gone: Vec<i64> = rc
            .slots
            .iter()
            .copied()
            .filter(|&s| !self.q.is_linked(s))
            .collect();
        for s in gone {
            rc.slots.remove(&s);
            let lb = self.q.node(s).lower_bound;
            rc.bound(
                kind,
                self.nodes,
                f64::INFINITY,
                self.eval.cutoff,
                &format!(
                    "slot={s} lb={lb:.12} optlim={:.12}",
                    self.q.optimality_limit()
                ),
            );
        }
    }

    /// The domain held the point before a reduction (`was_in`): it must still.
    fn ref_box_kept(&mut self, kind: &str, was_in: Option<bool>) {
        if was_in != Some(true) {
            return;
        }
        let still = self.ref_in_domain() == Some(true);
        let (nodes, cutoff) = (self.nodes, self.eval.cutoff);
        let infeasible = self.eval.dom.infeasible();
        let Some(rc) = self.refp.as_mut() else { return };
        if !still && rc.active(cutoff) {
            rc.bound(
                kind,
                nodes,
                f64::INFINITY,
                cutoff,
                &format!("infeasible={infeasible}"),
            );
        }
    }

    /// Append `cuts` (over the current columns) to the search's LP as persistent rows.
    ///
    /// `idx[k]` is `cuts[k]`'s conflict-`cutpool` index when it was selected from it;
    /// a selected cut that does not enter (no room, already a row) is released at once.
    fn append_cut_rows(&mut self, cuts: &[GomoryCut], idx: &[Option<i32>]) {
        self.append_cut_rows_tagged(cuts, idx, &[]);
    }

    /// [`Self::append_cut_rows`], with also the [`Self::hsep`] pool index of each cut
    /// (`ids[k]` for `cuts[k]`; empty when the cuts are not that pool's). A cut from
    /// either pool that does not enter the LP (no room, already in it) is reported
    /// back to its pool at once, so the pool offers it again.
    fn append_cut_rows_tagged(&mut self, cuts: &[GomoryCut], idx: &[Option<i32>], ids: &[i32]) {
        let cap = search_cut_cap(self.ctx.m_w, self.hsep.is_some());
        self.append_rows_up_to(cap, cuts, idx, ids);
    }

    /// Tangents of the convex terms (#2895) as LP rows, whatever the cut cap: without them
    /// the node cannot be closed. Whether any of them was new.
    fn append_tangents(&mut self, cuts: &[GomoryCut]) -> bool {
        let before = self.cut_rows_added;
        self.append_rows_up_to(usize::MAX, cuts, &vec![None; cuts.len()], &[]);
        crate::profile::incr_by(
            crate::profile::Ctr::ConvexTermRows,
            (self.cut_rows_added - before) as u64,
        );
        self.cut_rows_added > before
    }

    fn append_rows_up_to(
        &mut self,
        cap: usize,
        cuts: &[GomoryCut],
        idx: &[Option<i32>],
        ids: &[i32],
    ) {
        debug_assert_eq!(cuts.len(), idx.len());
        if cuts.is_empty() {
            return;
        }
        let base = self.ctx;
        let n0 = base.n_w;
        let lp = self.lp.get_or_insert_with(|| SearchLp::from_base(base));
        let room = cap.saturating_sub(lp.rows.len());
        let mut add: Vec<GomoryCut> = Vec::new();
        let mut released: Vec<i32> = Vec::new();
        let mut refused: Vec<i32> = Vec::new();
        for (j, (cut, &k)) in cuts.iter().zip(idx).enumerate() {
            let id = ids.get(j).copied();
            if add.len() >= room {
                released.extend(k);
                refused.extend(id);
                continue;
            }
            let c = lp.to_base(cut, n0);
            if let Some(rc) = self.refp.as_mut() {
                rc.cut("lp-row", self.nodes, &c, &rc.x.clone());
            }
            let sig = cut_signature(&c);
            if self.in_lp.insert(sig.clone()) {
                if let Some(k) = k {
                    self.pool_lp.insert(sig.clone(), k);
                }
                if let Some(id) = id {
                    self.hsep_ids.insert(sig, id);
                }
                add.push(c);
            } else {
                released.extend(k);
                refused.extend(id);
            }
        }
        if let Some(cf) = self.conf.as_mut() {
            for k in released {
                cf.cutpool.lp_cut_removed(k);
            }
        }
        if let Some(hs) = self.hsep.as_deref_mut() {
            for id in refused {
                hs.lp_cut_removed(id);
            }
        }
        if add.is_empty() {
            return;
        }
        let (m0, n0w) = (lp.m, lp.n);
        let (csc, m, n) = augment_csc_with_cuts(
            &lp.csc,
            &mut lp.b,
            &mut lp.c,
            &mut lp.l,
            &mut lp.u,
            &mut lp.is_int_full,
            lp.m,
            lp.n,
            &add,
        );
        lp.csc = csc;
        lp.m = m;
        lp.n = n;
        for (i, cut) in add.into_iter().enumerate() {
            lp.rows.push(CutLpRow {
                row: m0 + i,
                col: n0w + i,
                age: 0,
                cut,
                relaxed: false,
            });
        }
        lp.rebuild(base.ns);
        if let Some(rc) = self.refp.as_mut() {
            rc.lp("append", self.nodes, lp);
        }
        self.cut_rows_added += m - m0;
        // The basis takes the new slacks as basic (block-triangular, nonsingular);
        // reduced costs of basic columns are zero. The other caches describe the
        // old LP: the next evaluation (the dive's, right after separation) rebuilds
        // them.
        self.eval.basis = self.eval.basis.take().map(|b| extend_basis(b, n));
        if let Some(d) = self.eval.basis_d.as_mut() {
            d.resize(n, 0.0);
        }
        self.clear_lp_caches();
    }

    /// `HighsSeparation::separate` at a node (`DISCOPT_HIGHS_SEARCH_SEPA`): rounds of
    /// `separationRound` -- the clique, tableau, path and mod-k separators of the
    /// root's subsystem on the search LP's point, the persistent pool's selection
    /// over the node's box, the selected cuts appended to the search LP as rows
    /// (`lp->addCuts`), the LP resolved over the node's box and aged with deletion --
    /// while a round adds cuts, the LP stays optimal and fractional, and the objective
    /// keeps improving by more than 1 % of the last round's gain over the root's.
    /// Every cut is a globally valid inequality of the pool, so the LP bound it gives
    /// holds on the node's box; the dive's next evaluation of the node takes it.
    /// Returns whether the global domain became infeasible (never here).
    fn separate_highs(&mut self) -> bool {
        if !self.sepa_backoff.due() {
            crate::profile::incr(crate::profile::Ctr::HighsMipSearchSepaSkipped);
            self.age_cut_rows(true);
            return false;
        }
        let (before, limit, calls) = (self.last_lp_obj, self.optlim(), self.sep_calls);
        let pruned = self.separate_highs_rounds();
        if self.sep_calls > calls {
            self.sepa_backoff.record(before, self.last_lp_obj, limit);
        }
        pruned
    }

    /// `HighsSeparation::separate`: rounds at the current node while they pay.
    fn separate_highs_rounds(&mut self) -> bool {
        let ns = self.ctx.ns;
        let fractional = |x: &[f64]| (0..ns).any(|j| self.ctx.is_int[j] && frac(x[j]) > INT_TOL);
        let ok = self.eval.last_dual_raw.is_some()
            && self.eval.basis.is_some()
            && self.eval.last_box.is_some()
            && self.eval.point_full.as_deref().is_some_and(fractional);
        if !ok {
            // `separate`'s else branch: no optimal LP or no fractional integer, just
            // ageing.
            self.age_cut_rows(true);
            return false;
        }
        let first = self.root_obj;
        loop {
            if self.last_lp_obj >= self.optlim() || crate::clock::over(self.lim.deadline) {
                break;
            }
            let last = self.last_lp_obj;
            if !self.separation_round() {
                break;
            }
            let still = self.eval.point_full.as_deref().is_some_and(fractional);
            if !still || self.resolved_untrusted {
                break;
            }
            if self.last_lp_obj - first <= f64::max(last - first, FEASTOL_SEPA) * 1.01 {
                break;
            }
        }
        false
    }

    /// One `separationRound` on the node's current LP point; whether it added cuts
    /// and the resolve over the node's box was trusted (`scaledOptimal`).
    fn separation_round(&mut self) -> bool {
        let ns = self.ctx.ns;
        let (Some(x), Some(y), Some(basis), Some((fl, fu))) = (
            self.eval.point_full.clone(),
            self.eval.last_dual_raw.clone(),
            self.eval.basis.clone(),
            self.eval.last_box.clone(),
        ) else {
            return false;
        };
        let iters = self.eval.lp_iters + self.eval.sb_iters;
        let rc = {
            let ctx = make_ctx(self.ctx, &self.lp, &self.node_simplex);
            if x.len() != ctx.n_w || y.len() != ctx.m_w {
                return false;
            }
            let Some(hs) = self.hsep.as_deref_mut() else {
                return false;
            };
            hs.add_lp_iterations(iters - self.hsep_iters);
            hs.round_node(
                &crate::lp::highs_cutgen::bridge::StdFormRound {
                    csc: ctx.csc_rc,
                    m: ctx.m_w,
                    n: ctx.n_w,
                    ns,
                    b: ctx.b_w,
                    l: ctx.l_w,
                    u: ctx.u_w,
                    is_int: ctx.is_int_full,
                    x: &x,
                    y: &y,
                    basic_vars: &basis.basic_vars,
                    deadline: self.lim.deadline,
                    open_nodes: Some(&self.q),
                    col_dual: self.eval.redcost.as_deref(),
                    dse: basis.dse.as_deref(),
                },
                &fl[..ns],
                &fu[..ns],
            )
        };
        self.hsep_iters = iters;
        self.sep_calls += 1;
        crate::profile::incr_by(crate::profile::Ctr::SepCmirCuts, rc.generated as u64);
        let (ids, mut cuts): (Vec<i32>, Vec<GomoryCut>) = rc.cuts.into_iter().unzip();
        let mut idx: Vec<Option<i32>> = vec![None; cuts.len()];
        // `separationRound`'s `mipdata.cutpool.separate`: discopt keeps the search's
        // conflict / dual-proof cuts in their own cutpool (#2350), so it is separated
        // here too, as `separate` does on the default path.
        if let Some(cf) = self.conf.as_mut() {
            let n_w = make_ctx(self.ctx, &self.lp, &self.node_simplex).n_w;
            let mut cutset = Vec::new();
            let mut obs =
                DomainObservers(vec![(&mut cf.gdom, cf.cpi), (&mut self.eval.dom, cf.cpi)]);
            let sel =
                cf.cutpool
                    .separate(&mut obs, &x[..ns], &fl[..ns], &fu[..ns], 1e-6, &mut cutset);
            for c in sel {
                // `vals . x <= rhs` as `coeffs . x >= rhs` over the working columns.
                let mut coeffs = vec![0.0; n_w];
                for (&j, &v) in c.inds.iter().zip(&c.vals) {
                    coeffs[j as usize] = -v;
                }
                cuts.push(GomoryCut {
                    coeffs,
                    rhs: -c.rhs,
                });
                idx.push(Some(c.index));
            }
        }
        let rows0 = self.cut_rows_added;
        self.append_cut_rows_tagged(&cuts, &idx, &ids);
        crate::profile::incr(crate::profile::Ctr::HighsMipSearchSepaRounds);
        crate::profile::incr_by(
            crate::profile::Ctr::HighsMipSearchSepaRows,
            (self.cut_rows_added - rows0) as u64,
        );
        if self.cut_rows_added == rows0 {
            return false;
        }
        // `lp->resolveLp(&propdomain)` over the node's box, then `performAging(true)`.
        let ctx = make_ctx(self.ctx, &self.lp, &self.node_simplex);
        let (fl, fu) = self.eval.lp_box(&ctx);
        let start = super::highs_eval::fit_basis_to_box(
            self.eval.basis.clone(),
            self.eval.basis_d.as_deref(),
            &fl,
            &fu,
            self.eval.last_box.as_ref(),
        );
        let nl = node_lp(&self.eval.proving(&ctx), start, &fl, &fu);
        self.eval.lp_iters += nl.sol.iters as i64;
        if !in_sub_mip() {
            crate::profile::incr_by(crate::profile::Ctr::HighsTopSepIters, nl.sol.iters as u64);
        }
        self.eval.note_solve(&nl.sol);
        self.resolved_untrusted = true;
        if let NodeLpVerdict::Bound { .. } = nl.verdict {
            self.resolved_untrusted = false;
            // The duals below are the resolve's, on the LP with this round's rows:
            // HiGHS's `performAging(true)` after `resolveLp` (`HighsSeparation.cpp`,
            // `separationRound`) ages on them. Appending the rows cleared the flag
            // (`clear_lp_caches`), and nothing set it again, so the ageing below
            // returned at once: no row was ever deleted, and once the search LP
            // reached `search_cut_cap` every later round added nothing (#2674,
            // enlight_hard: 357 of 380 rounds).
            self.dual_fresh = true;
            self.eval.basis = Some(nl.sol.basis.clone());
            self.eval.redcost = Some(super::highs_eval::structural_redcost(&ctx, &nl));
            self.eval.last_dual = Some(nl.rc_dual().to_vec());
            self.eval.dual_epoch += 1;
            self.eval.basis_d = Some(super::highs_eval::full_redcost(&ctx, &nl));
            self.eval.last_dual_raw = Some(nl.sol.dual.clone());
            self.eval.last_box = Some((fl, fu));
            self.eval.point = Some(nl.sol.x[..ns].to_vec());
            self.eval.point_full = Some(nl.sol.x.clone());
            self.last_lp_obj = nl.sol.obj + ctx.obj_const;
        }
        self.age_cut_rows(true);
        !self.resolved_untrusted
    }

    fn clear_lp_caches(&mut self) {
        self.eval.point_full = None;
        self.eval.last_dual = None;
        self.dual_fresh = false;
        self.eval.last_dual_raw = None;
        self.eval.last_box = None;
    }

    /// HiGHS `HighsLpRelaxation::performAging(deleteRows)` (`HighsLpRelaxation.cpp:
    /// 629-677`) on the last solve: only with valid duals (`dual_fresh`); a row whose
    /// slack is basic ages (without `delete_rows`, only once it has started to), a
    /// nonbasic row with a nonzero dual is reset. With `delete_rows` an epoch passes,
    /// and every `max(agelimit/2, 2)`-th epoch the rows older than
    /// `min(epochs, agelimit)` are due for deletion. Without `delete_rows` the call is
    /// skipped when no LP iteration happened since the last one (`lastAgeCall`).
    fn age_cut_rows(&mut self, delete_rows: bool) {
        if !self.dual_fresh {
            return;
        }
        let iters = self.eval.lp_iters;
        let (Some(lp), Some(y), Some(basis)) = (
            self.lp.as_mut(),
            self.eval.last_dual.as_ref(),
            self.eval.basis.as_ref(),
        ) else {
            return;
        };
        if y.len() != lp.m {
            return;
        }
        if !delete_rows && lp.last_age_iters == iters {
            return;
        }
        lp.last_age_iters = iters;
        let due = highs_age_rows(
            &mut lp.rows,
            |col| basis.col_status.get(col).is_some_and(|&st| st == BASIC),
            y,
            delete_rows,
            &mut lp.epochs,
        );
        if let Some(limit) = due {
            lp.delete_limit = Some(lp.delete_limit.map_or(limit, |d| d.min(limit)));
        }
    }

    /// Delete the cut rows an ageing epoch found due (`delete_limit`): older than the
    /// limit and with the slack basic in the LP's basis (dropping a basic slack with
    /// its row keeps the basis a basis). HiGHS deletes inside `performAging`; here it
    /// waits for the round's end, because the node's point and duals are still in use
    /// after its evaluation, and the conditions are re-checked on the current basis.
    /// The cuts stay in the pool and are re-added when violated again.
    fn delete_aged_cut_rows(&mut self) {
        let Some(lp) = self.lp.as_mut() else { return };
        let Some(limit) = lp.delete_limit.take() else {
            return;
        };
        let Some(basis) = self.eval.basis.as_ref() else {
            return;
        };
        let (mut gone, mut kept): (Vec<CutLpRow>, Vec<CutLpRow>) =
            lp.rows.drain(..).partition(|r| {
                r.age > limit && basis.col_status.get(r.col).is_some_and(|&s| s == BASIC)
            });
        if gone.is_empty() {
            lp.rows = kept;
            return;
        }
        for r in &gone {
            let sig = cut_signature(&r.cut);
            if let (Some(k), Some(cf)) = (self.pool_lp.remove(&sig), self.conf.as_mut()) {
                cf.cutpool.lp_cut_removed(k);
            }
            if let Some(id) = self.hsep_ids.remove(&sig) {
                if let Some(hs) = self.hsep.as_deref_mut() {
                    // `HighsLpRelaxation::removeCuts` -> `cutpool.lpCutRemoved`.
                    hs.lp_cut_removed(id);
                }
            }
            self.in_lp.remove(&sig);
        }
        let d = delete_cut_rows(&lp.csc, lp.m, lp.n, &lp.b, &mut gone, &mut kept);
        let col_map = d.col_map.clone();
        let keep = |j: usize| col_map[j] != usize::MAX;
        lp.c =
            lp.c.iter()
                .enumerate()
                .filter(|(j, _)| keep(*j))
                .map(|(_, &x)| x)
                .collect();
        lp.l =
            lp.l.iter()
                .enumerate()
                .filter(|(j, _)| keep(*j))
                .map(|(_, &x)| x)
                .collect();
        lp.u =
            lp.u.iter()
                .enumerate()
                .filter(|(j, _)| keep(*j))
                .map(|(_, &x)| x)
                .collect();
        lp.is_int_full = lp
            .is_int_full
            .iter()
            .enumerate()
            .filter(|(j, _)| keep(*j))
            .map(|(_, &x)| x)
            .collect();
        lp.csc = d.csc;
        lp.b = d.b;
        lp.m -= gone.len();
        lp.n -= gone.len();
        lp.rows = kept;
        lp.rebuild(self.ctx.ns);
        if let Some(rc) = self.refp.as_mut() {
            rc.lp("delete", self.nodes, lp);
        }
        self.cut_rows_deleted += gone.len();
        self.node_bases.clear();
        self.eval.basis = self
            .eval
            .basis
            .take()
            .and_then(|b| remap_basis_after_delete(&b, &col_map));
        self.eval.basis_d = self.eval.basis_d.take().map(|v| {
            v.iter()
                .enumerate()
                .filter(|(j, _)| keep(*j))
                .map(|(_, &x)| x)
                .collect()
        });
        self.clear_lp_caches();
    }

    /// The external node bound (`MilpBoundHook`, `Model.solve(lagrangian_bound=True)`),
    /// as the batched search applies it: on a node whose LP bound is real and whose
    /// point is fractional (`Open`), every `bound_hook_every`-th node, over the node's
    /// structural box (its local domain); the node keeps `max(LP bound, hook bound)`.
    /// A raised bound past the cutoff prunes the node (`BoundExceeding`); one past the
    /// optimality limit makes the control queue it as suboptimal. The hook must return
    /// a valid bound over the box, so a valid hook can only tighten.
    fn apply_bound_hook(&mut self, node: &mut NodeData, r: SearchResult) -> SearchResult {
        let Some(h) = self.ctx.opts.bound_hook.as_ref() else {
            return r;
        };
        let lb0 = node.lower_bound;
        if r != SearchResult::Open || !lb0.is_finite() || lb0 >= INFEAS_SENTINEL {
            return r;
        }
        let id = node.ident.id;
        let v = match self.hook_last {
            Some((k, v)) if k == id => v,
            _ => {
                let due = self
                    .hook_nodes
                    .is_multiple_of(self.ctx.opts.bound_hook_every.max(1));
                self.hook_nodes += 1;
                let v = if due {
                    self.bound_hook_calls += 1;
                    let ns = self.ctx.ns;
                    h.node_bound(
                        &self.eval.dom.col_lower[..ns],
                        &self.eval.dom.col_upper[..ns],
                    )
                    .filter(|v| v.is_finite() && *v < INFEAS_SENTINEL)
                } else {
                    None
                };
                self.hook_last = Some((id, v));
                if v.is_some_and(|v| v > lb0) {
                    self.bound_hook_raised += 1;
                }
                v
            }
        };
        match v {
            Some(v) if v > lb0 => {
                node.lower_bound = v;
                if v > self.eval.cutoff {
                    SearchResult::BoundExceeding
                } else {
                    r
                }
            }
            _ => r,
        }
    }

    /// `AfterProcess` for a selected node: its lineage (with how it closed), the nodes
    /// created since the last report, and its LP bound and point.
    fn dbg_processed(&mut self, id: u64) {
        let Some(d) = self.dbg.as_mut() else { return };
        if !d.open.remove(&id) {
            return;
        }
        let lin = [d.lineage[&id]];
        let created: Vec<NodeLineage> = std::mem::take(&mut d.created)
            .iter()
            .map(|c| d.lineage[c])
            .collect();
        let best = d.best.take().filter(|b| b.0 == id);
        let best_ref = best.as_ref().map(|b| (b.1, b.2.as_slice()));
        self.fire(
            MilpCheckpoint::AfterProcess,
            None,
            Some(&lin),
            Some(&created),
            best_ref,
        );
        if let Some(d) = self.dbg.as_mut() {
            d.iter += 1;
        }
    }

    /// Take up incumbents the components found, and set the cutoff to the best value.
    fn sync(&mut self) {
        while self.nseen < self.eval.found.len() {
            let (x, v) = self.eval.found[self.nseen].clone();
            self.nseen += 1;
            self.accept(x, v);
        }
    }

    /// A heuristic's point: an incumbent if it satisfies the convex terms, else one to
    /// repair (#2895).
    fn accept_candidate(&mut self, x: Vec<f64>, v: f64) {
        if self.eval.terms_hold(&x) {
            self.accept(x, v);
        } else {
            self.eval.term_points.push((x, v));
        }
    }

    /// Repair the points waiting in [`HighsEval::term_points`] (#2895): fix the integer
    /// columns, and solve the LP with the tangents its point violates added until it
    /// satisfies the convex terms (Kelley's method on the assignment's convex program).
    /// The result is an incumbent; the tangents stay in the search's LP. Without this the
    /// first true incumbent waits for a node whose own vertex is integral, and the tree
    /// is searched without a cutoff until then (`p_ball_20b_5p_3d_m`: 18,799 nodes
    /// against 4,561 with the optimum's).
    fn polish_term_points(&mut self) {
        if self.eval.term_points.is_empty() {
            return;
        }
        let Some(terms) = self.eval.terms.clone() else {
            return;
        };
        let mut pts = std::mem::take(&mut self.eval.term_points);
        pts.sort_by(|a, b| a.1.total_cmp(&b.1));
        pts.truncate(TERM_POINTS_PER_NODE);
        let ns = self.ctx.ns;
        for (x, v) in pts {
            if v >= self.eval.cutoff {
                break;
            }
            let ints: Vec<usize> = (0..ns).filter(|&j| self.ctx.is_int[j]).collect();
            let key: Vec<i64> = ints.iter().map(|&j| x[j].round() as i64).collect();
            if !self.term_done.insert(key.clone()) {
                continue;
            }
            crate::profile::incr(crate::profile::Ctr::ConvexTermPolish);
            let mut start = self.eval.basis.clone();
            for _ in 0..TERM_ROUNDS {
                if crate::clock::over(self.lim.deadline) {
                    return;
                }
                let (nl, w) = {
                    let ctx = make_ctx(self.ctx, &self.lp, &self.node_simplex);
                    let (mut fl, mut fu) =
                        (ctx.l_w[..ctx.n_w].to_vec(), ctx.u_w[..ctx.n_w].to_vec());
                    for (&j, &k) in ints.iter().zip(&key) {
                        (fl[j], fu[j]) = (k as f64, k as f64);
                    }
                    let b = super::highs_eval::fit_basis_to_box(start.take(), None, &fl, &fu, None);
                    (node_lp(&ctx, b, &fl, &fu), ctx.n_w)
                };
                self.eval.lp_iters += nl.sol.iters as i64;
                self.eval.heur_iters += nl.sol.iters as i64;
                let bound = match nl.verdict {
                    NodeLpVerdict::Bound {
                        bound,
                        integral: true,
                    } => bound + self.ctx.obj_const,
                    _ => break,
                };
                if bound >= self.eval.cutoff {
                    break;
                }
                let cuts = terms.separate(&nl.sol.x[..ns], w);
                if !self.append_tangents(&cuts) {
                    let ctx = make_ctx(self.ctx, &self.lp, &self.node_simplex);
                    let (px, pv) = super::highs_eval::integral_incumbent(&ctx, &nl.sol.x);
                    if self.eval.terms_hold(&px) {
                        crate::profile::incr(crate::profile::Ctr::ConvexTermPolished);
                        self.accept(px, pv);
                    }
                    break;
                }
                start = Some(nl.sol.basis);
            }
        }
    }

    /// Finish the evaluation of a node whose vertex is integral but violates the convex
    /// terms ([`HighsEval::held`], #2895): add the tangents it violates and evaluate the
    /// node again, until its vertex is fractional, the node is closed, or the vertex
    /// satisfies the terms and is an incumbent. A vertex that violates them and that no
    /// new tangent cuts off (within the LP's tolerance of its rows, or a slope past what a
    /// row can carry) ends the node too, recorded like an incumbent: its value bounds the
    /// node, and a closed node with nothing recorded would read as infeasible. The solve is
    /// not optimal if it ends on such a point ([`super::settle_terms`]). At the deadline
    /// the node stays open on its bound.
    fn separate_terms(&mut self, node: &mut NodeData, limit: f64, r: SearchResult) -> SearchResult {
        let Some(terms) = self.eval.terms.clone().filter(|_| self.eval.held) else {
            return r;
        };
        let mut r = r;
        let mut first = true;
        for round in 0.. {
            if !(r == SearchResult::Open && self.eval.held) {
                break;
            }
            let Some(x) = self.eval.point_full.clone() else {
                break;
            };
            let (cuts, (xi, v)) = {
                let ctx = make_ctx(self.ctx, &self.lp, &self.node_simplex);
                (
                    terms.separate(&x[..ctx.ns], ctx.n_w),
                    super::highs_eval::integral_incumbent(&ctx, &x),
                )
            };
            if std::mem::take(&mut first) {
                self.eval.term_points.push((xi.clone(), v));
            }
            if crate::clock::over(self.lim.deadline) {
                break;
            }
            if round >= TERM_ROUNDS || !self.append_tangents(&cuts) {
                self.eval.take_found(xi, v);
                r = SearchResult::BoundExceeding;
                break;
            }
            crate::profile::incr(crate::profile::Ctr::ConvexTermRounds);
            let ctx = make_ctx(self.ctx, &self.lp, &self.node_simplex);
            r = self
                .eval
                .evaluate(&ctx, node, None, &mut self.pc, false, limit);
        }
        self.eval.held = false;
        r
    }

    /// The driver's incumbent at the search's start: taken up without the restart's
    /// upper-bound refusal, which is for points this search finds (a restarted search's
    /// seed is the earlier incumbent, at exactly that value).
    fn accept_initial(&mut self, x: Vec<f64>, v: f64) {
        // A seed strictly above the caller's cutoff is not a point this solve may
        // return (see `accept`). A seed AT the cutoff is kept: a restarted search's
        // cutoff is the earlier incumbent's value and its seed is that incumbent.
        if let Some(c) = self.ctx.opts.objective_cutoff.filter(|c| c.is_finite()) {
            if v > c + 1e-9 * (1.0 + c.abs()) {
                crate::profile::incr(crate::profile::Ctr::HighsIncumbentAboveCutoff);
                return;
            }
        }
        let held = super::RESTART_UB_SUSPEND.with(|c| c.replace(true));
        self.accept_point(x, v);
        super::RESTART_UB_SUSPEND.with(|c| c.set(held));
    }

    /// A point this search found. Under an `objective_cutoff` the solve's contract is
    /// "a point below the cutoff, or `Infeasible`": a caller reads `Infeasible` under
    /// its cutoff as "nothing beats it" (an optimality proof, or a sub-MIP's "no
    /// improvement"). HiGHS's `addIncumbent` tests `solobj < upper_bound` only, and
    /// `upper_bound` starts at infinity whatever `objective_bound` says, so a point
    /// at or above the cutoff became the incumbent and the search returned it as
    /// `Optimal` (#2722's test, trial 17: presolve reduced the program to its
    /// objective offset -28, correctly infeasible under a cutoff of -28.5; the search
    /// on the original then returned `Optimal -28`). The batched search never had
    /// this: it prunes against the cutoff before a node can become its incumbent.
    fn accept(&mut self, x: Vec<f64>, v: f64) {
        if let Some(c) = self.ctx.opts.objective_cutoff.filter(|c| c.is_finite()) {
            if v >= c - 1e-9 * (1.0 + c.abs()) {
                crate::profile::incr(crate::profile::Ctr::HighsIncumbentAboveCutoff);
                return;
            }
        }
        self.accept_point(x, v);
    }

    fn accept_point(&mut self, x: Vec<f64>, v: f64) {
        // `addIncumbent` after `performRestart`: `upper_bound` is the earlier
        // incumbent's. A point this search finds must be strictly better while it
        // holds none; once it holds one (the seed), `best` demands that already.
        if self.best.is_none()
            && super::restart_ub_in_search()
                .is_some_and(|ub| v.partial_cmp(&ub) != Some(std::cmp::Ordering::Less))
        {
            crate::profile::incr(crate::profile::Ctr::RestartUbRefused);
            return;
        }
        if self.best.as_ref().is_none_or(|b| v < b.1) {
            // #2770: the top-level search's adopted incumbents (no-op unless armed).
            super::incumbent_pool::record(&x, v);
            self.best = Some((x, v));
            // `HighsMipSolverData::addIncumbent`: `numImprovingSols` against
            // `mip_max_improving_sols`; the search stops at its next limit check.
            self.improving_sols += 1;
            if self.lim.max_improving_sols > 0
                && self.improving_sols >= self.lim.max_improving_sols
                && self.stop.is_none()
            {
                self.stop = Some(Stop::ImprovingSols);
            }
            // The driver's objective lattice (HiGHS: `isIntegral` and the floored
            // upper limit): with lattice spacing g a better point is at least g
            // below the incumbent.
            self.eval.cutoff = self.ctx.tm.cutoff_for(v);
            // HiGHS's `upper_limit` stays at `objective_bound` when that is tighter.
            if let Some(c) = self.ctx.opts.objective_cutoff {
                self.eval.cutoff = self.eval.cutoff.min(self.ctx.tm.cutoff_for(c));
            }
            // `addIncumbent`: `getDomain().propagate()` then `propagateRootRedcost`.
            if self.lurking.is_some() {
                let k = self.propagate_lurking();
                lurk_count(3, k);
            }
            if self.dbg.as_ref().is_some_and(|d| v < d.last_inc - 1e-9) {
                self.dbg.as_mut().unwrap().last_inc = v;
                self.fire(MilpCheckpoint::IncumbentFound, None, None, None, None);
            }
        }
    }

    /// A valid bound lifted to the objective lattice (`round_bound_up`).
    fn lift(&self, v: f64) -> f64 {
        self.ctx.tm.round_bound_up(v)
    }

    /// The search's dual bound: `min(incumbent, best queued bound, unresolved floor)`,
    /// HiGHS's `min(upper_bound, nodequeue.getBestLowerBound())`. The queued bound
    /// covers the suboptimal nodes too (bound above the optimality limit, below the
    /// cutoff): they are not searched, but the optimum may lie in one of them, so the
    /// bound must not exceed theirs. `NodeQueue::is_empty` counts active nodes only and
    /// is no test for this: with only suboptimal nodes left it is true, and gating the
    /// queued bound on it reported the incumbent itself as the bound (neos17 under
    /// `DISCOPT_HIGHS_SEARCH_CUT_LP=1 DISCOPT_HIGHS_SEPA_NODE=1`: bound 0.150069 above
    /// the optimum 0.1500026). `best_lower_bound` is `+inf` on an empty queue.
    fn dual_bound(&self, inc: f64) -> f64 {
        inc.min(self.lift(self.q.best_lower_bound()))
            .min(self.lift(self.eval.unresolved_floor))
    }

    /// `setIterationLimit(limit)` on the search's LP (see
    /// [`node_iter_limit_enabled`]); a no-op when the flag is off.
    fn set_iteration_limit(&mut self, limit: usize) {
        if !self.lim.node_iter_limit {
            self.node_simplex = search_simplex_base(self.ctx.simplex);
            return;
        }
        let mut o =
            search_simplex_base(self.ctx.simplex).unwrap_or_else(|| self.ctx.simplex.clone());
        o.max_iter = o.max_iter.min(limit);
        crate::profile::incr(crate::profile::Ctr::HighsMipSearchIterLimitSet);
        self.node_simplex = Some(o);
    }

    fn optlim(&self) -> f64 {
        optimality_limit(self.lim, self.best.as_ref().map_or(f64::INFINITY, |b| b.1))
            .min(self.eval.cutoff)
    }

    fn check_limits(&mut self) -> bool {
        if self.stop.is_some() {
            return true;
        }
        if self.nodes as usize >= self.node_cap {
            self.stop = Some(Stop::Nodes);
        } else if super::no_exact_point() {
            // Before the next one, whose caller may search again: that search is not to find
            // this answer, which can be one on presolved rows.
            self.stop = Some(Stop::NoExactPoint);
        } else if self.boundless >= self.lim.boundless_nodes {
            // A worker's stop ends its round, and the coordinator looks at the whole tree.
            self.boundless = 0;
            self.stop = Some(Stop::NoBound);
        } else if super::reduced_abort_now(
            // #2720: a claim-mode reduced search that can no longer prove infeasibility.
            self.best.is_some(),
            self.eval.unresolved_floor < f64::INFINITY,
        ) || self.lim.max_work.is_some_and(|k| {
            let it = self.lim.iters_before + self.eval.lp_iters + self.eval.sb_iters;
            let nodes = self.lim.nodes_before + self.nodes.max(0) as usize;
            super::sub_mip_work(it.max(0) as usize, nodes, self.lim.work_size) >= k
        }) {
            self.stop = Some(Stop::Work);
        } else if self
            .lim
            .max_open_nodes
            .is_some_and(|k| self.q.num_nodes() as usize + self.open_on_stack > k)
        {
            self.stop = Some(Stop::OpenNodes);
        } else if crate::clock::over(self.lim.deadline) {
            self.stop = Some(Stop::Time);
        }
        self.stop.is_some()
    }
}

/// `DISCOPT_HIGHS_DIVE_RELIABILITY_RESET` (#2445; default OFF since #2448, `=1` opts in): clear the
/// strong-branching "reliable at node" marks when a dive starts, as HiGHS does
/// (`reliableatnode.clear()` in `HighsSearch::dive`, 1.15.1 and 1.16). The port never
/// cleared them, so a column strong-branched once was treated as reliable for the rest
/// of the search: on the `m7_ar4_1` LP/NLP-BB master the search ran 60 strong-branching
/// probes in 1,867 nodes, against HiGHS's 6,684 strong-branching LP iterations in 130
/// nodes. The opt-out is the legacy path, kept so the fix can be A/B'd
/// (`docs/dev/performance-plan.md` §133). Read per call, refusing garbage.
///
/// Graduated default ON by #2445 (neutral on main's stack); default OFF again since
/// #2448, measured harmful on the stack that PR adds. MIPLIB-38 on the Rust engine (3
/// rounds, 20 s): with it ON, mik-250-20-75-5, neos-911970 and gsvm2rl3 end
/// feasible-only at 20 s, all three certified with it OFF at the pre-merge node counts
/// (4,416 / 3,613 / 2,050); with `DISCOPT_MILP_DIVE_BACKTRACK` also OFF the panel
/// certifies 110/114 against 96/114 with both ON. Follow-up: #2454 (root-cause the
/// interaction, then re-graduate).
///
/// Re-measured on `main` (2026-12-22, #2700; MIPLIB-38, 3 row orders x 38, Rust engine,
/// 20 s, 456 solves over four arms, 0 incorrect): ON is harmful here, wall OFF/ON 0.923
/// (bootstrap 95% CI 0.867-0.975, 77 timed rows), certified 101 OFF vs 102 ON (one
/// mik-250-20-75-2 order). An earlier branch measured it neutral (0.999) with a
/// strong-branching iterate restore keeping the extra probes cheap; `main` has no such
/// restore. Stays OFF: what would change that is a cheaper strong-branching probe.
fn dive_reliability_reset() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE_DIVE_RELIABILITY_RESET.with(|f| f.get()) {
        return v;
    }
    match std::env::var("DISCOPT_HIGHS_DIVE_RELIABILITY_RESET") {
        Err(_) => false,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" | "" => false,
            other => panic!(
                "DISCOPT_HIGHS_DIVE_RELIABILITY_RESET={other:?} is not recognized (expected 1 or 0)"
            ),
        },
    }
}

impl SearchEnv for HighsEnv<'_, '_> {
    fn queue_emplace(
        &mut self,
        d: Vec<QDomainChange>,
        b: Vec<i32>,
        lb: f64,
        est: f64,
        depth: i32,
    ) -> f64 {
        let ns = self.ctx.ns;
        let mut ref_q = false;
        if let Some(rc) = self.refp.as_mut() {
            let (lo, hi) = refcheck::stack_box(&self.ctx.l_w[..ns], &self.ctx.u_w[..ns], &d);
            rc.queue_checked += 1;
            ref_q = rc.contains(&lo, &hi);
            if ref_q {
                rc.queue_containing += 1;
                eprintln!(
                    "HIGHS_SEARCH_TRACE queue n={} lb={lb:.12} est={est:.12} depth={depth} \
                     domchg={}",
                    self.nodes,
                    d.len()
                );
                let cutoff = self.eval.cutoff;
                if rc.active(cutoff) {
                    rc.bound("queue", self.nodes, lb, cutoff, &format!("depth={depth}"));
                }
            }
        }
        let (slot, w) = self.q.emplace_node(d, b, lb, est, depth);
        self.queue_pruned += w;
        if ref_q {
            eprintln!(
                "HIGHS_SEARCH_TRACE queued slot={slot} linked={} optlim={:.12}",
                self.q.is_linked(slot),
                self.q.optimality_limit()
            );
            if let Some(rc) = self.refp.as_mut() {
                rc.slots.insert(slot);
            }
        }
        self.last_slot = slot;
        w
    }
    fn queue_tag(&mut self, ident: NodeIdent) {
        self.q.set_ident(self.last_slot, ident);
    }
    fn node_created(&mut self, ident: NodeIdent) {
        if let Some(sh) = self.shadow.as_mut() {
            sh.tree.insert(ident.id, (ident.parent, ident.branch));
        }
        let Some(d) = self.dbg.as_mut() else { return };
        let depth = ident
            .parent
            .and_then(|p| d.lineage.get(&p))
            .map_or(0, |p| p.depth + 1);
        let branch = ident.branch.map(|c| BranchRecord {
            var: c.col as usize,
            // An upper-bound change (`x <= v`) makes the down child.
            up: !c.upper,
            value: c.val,
        });
        d.lineage.insert(
            ident.id,
            NodeLineage {
                id: NodeId(ident.id as usize),
                parent: ident.parent.map(|p| NodeId(p as usize)),
                depth,
                branch,
                status: NodeStatus::Pending,
            },
        );
        d.created.push(ident.id);
    }
    fn node_selected(&mut self, node: &NodeData) {
        let id = node.ident.id;
        let Some(d) = self.dbg.as_mut() else { return };
        // The node's relaxation as known now: a child committed by strong branching
        // was evaluated inside `branch` (its bound and the LP point are current); a
        // node about to be evaluated gets the fresh one from `evaluate`.
        if let Some(x) = self.eval.point.as_ref() {
            if node.lower_bound.is_finite() && x.len() >= self.ctx.ns {
                d.best = Some((id, node.lower_bound, x[..self.ctx.ns].to_vec()));
            }
        }
        if !d.selected.insert(id) {
            return;
        }
        d.open.insert(id);
        let ns = self.ctx.ns;
        // A child committed by strong branching is reported after `branch` returned,
        // when the domain holds the last commit's box (and the final branching
        // change): its own box is the one recorded at its commit (#2664).
        let (mut lo, mut hi) = match self.selected_box.take() {
            Some((l, h)) => (l[..ns].to_vec(), h[..ns].to_vec()),
            None => (
                self.eval.dom.col_lower[..ns].to_vec(),
                self.eval.dom.col_upper[..ns].to_vec(),
            ),
        };
        if let Some(p) = node.ident.parent {
            if let Some((plo, phi, settled)) = d.boxes.get_mut(&p) {
                for j in 0..ns {
                    lo[j] = lo[j].max(plo[j]);
                    hi[j] = hi[j].min(phi[j]);
                }
                *settled += 1;
                if *settled >= 2 {
                    d.boxes.remove(&p);
                }
            }
        }
        // The branch bound itself: a node's box is its parent's, cut by the branch,
        // then propagated. The domain carries the cut on every node propagation left
        // consistent, but on one it proved infeasible the domain stopped at the
        // conflict and can miss it (#2043 lineage). The defect is the reporting, not a
        // pricing: any pivot path whose tree has such a node reaches it. It surfaced on
        // the market-split case when DSE pricing changed the tree: an `x8 <= 0` child
        // reported `x8` in [1, 1], on both nodes whose domain was infeasible and on no
        // other. Applying the record keeps the reported box what it claims to be; an
        // infeasible node's box then comes out empty, which it is.
        if let Some(b) = d.lineage[&id].branch {
            if b.up {
                lo[b.var] = lo[b.var].max(b.value);
            } else {
                hi[b.var] = hi[b.var].min(b.value);
            }
        }
        d.boxes.insert(id, (lo.clone(), hi.clone(), 0));
        let lin = [d.lineage[&id]];
        self.fire(MilpCheckpoint::IterStart, None, None, None, None);
        let lb = [lo];
        let ub = [hi];
        let ids = [NodeId(id as usize)];
        self.fire(
            MilpCheckpoint::AfterSelect,
            Some((&lb, &ub, &ids)),
            Some(&lin),
            None,
            None,
        );
    }
    fn committed_selected(&mut self, node: &NodeData, k: usize) {
        if self.dbg.is_some() {
            let b = self.eval.commit_boxes.as_ref().and_then(|b| b.get(k));
            debug_assert!(
                b.is_some(),
                "no box recorded for strong-branching commit {k}"
            );
            self.selected_box = b.cloned();
        }
        self.node_selected(node);
        self.selected_box = None;
    }
    fn node_closed(&mut self, id: u64, fate: NodeFate) {
        let Some(d) = self.dbg.as_mut() else { return };
        let status = match fate {
            NodeFate::Branched => NodeStatus::Branched,
            NodeFate::Pruned if d.fathomed.contains(&id) => NodeStatus::Fathomed,
            NodeFate::Pruned => NodeStatus::Pruned,
        };
        if let Some(l) = d.lineage.get_mut(&id) {
            l.status = status;
        }
        if status != NodeStatus::Branched {
            d.boxes.remove(&id);
        }
        // A child pruned at creation (never selected) settles too.
        if !d.selected.contains(&id) {
            if let Some(p) = d.lineage.get(&id).and_then(|l| l.parent) {
                let p = p.0 as u64;
                if let Some(b) = d.boxes.get_mut(&p) {
                    b.2 += 1;
                    if b.2 >= 2 {
                        d.boxes.remove(&p);
                    }
                }
            }
        }
        self.dbg_processed(id);
    }
    fn queue_pop_best(&mut self) -> OpenNode {
        let (slot, n) = self.q.pop_best_node();
        self.ref_popped("best", slot);
        n
    }
    fn queue_pop_best_bound(&mut self) -> OpenNode {
        let (slot, n) = self.q.pop_best_bound_node();
        self.ref_popped("best-bound", slot);
        n
    }
    fn queue_is_empty(&self) -> bool {
        self.q.is_empty()
    }
    fn queue_best_lower_bound(&self) -> f64 {
        self.q.best_lower_bound()
    }
    fn queue_best_bound_stack_size(&self) -> i32 {
        self.q.best_bound_domchg_stack_size()
    }
    fn cutoff_bound(&self) -> f64 {
        self.eval.cutoff
    }
    fn optimality_limit(&self) -> f64 {
        self.optlim()
    }
    fn feastol(&self) -> f64 {
        1e-6
    }
    fn search_check_limits(&mut self, _nnodes: i64, open_on_stack: usize) -> bool {
        self.open_on_stack = open_on_stack;
        self.check_limits()
    }
    fn mip_check_limits(&mut self) -> bool {
        self.check_limits()
    }
    fn domain_install(&mut self, node: &OpenNode) {
        self.eval.dom.backtrack_to_global();
        self.sync_global();
        let stack: Vec<DomainChange> = node.domchgstack.iter().map(from_q).collect();
        let br: Vec<usize> = node.branchings.iter().map(|&p| p as usize).collect();
        self.eval.dom.set_domain_change_stack(&stack, &br);
        if let Some(rc) = self.refp.as_ref() {
            let ns = self.ctx.ns;
            let (lo, hi) =
                refcheck::stack_box(&self.ctx.l_w[..ns], &self.ctx.u_w[..ns], &node.domchgstack);
            let queued_in = rc.contains(&lo, &hi);
            let dom_in = self.ref_in_domain() == Some(true);
            if queued_in || dom_in {
                eprintln!(
                    "HIGHS_SEARCH_TRACE install n={} id={} lb={:.12} depth={} queued_in={queued_in} \
                     dom_in={dom_in} infeasible={}",
                    self.nodes,
                    node.ident.id,
                    node.lower_bound,
                    node.depth,
                    self.eval.dom.infeasible()
                );
                if queued_in && !dom_in {
                    let bad: Vec<String> = (0..ns)
                        .filter(|&j| {
                            let v = rc.x[j];
                            v < self.eval.dom.col_lower[j] - 1e-9
                                || v > self.eval.dom.col_upper[j] + 1e-9
                        })
                        .take(8)
                        .map(|j| {
                            format!(
                                "col {j} x={} dom=[{}, {}] queued=[{}, {}] global=[{}, {}]",
                                rc.x[j],
                                self.eval.dom.col_lower[j],
                                self.eval.dom.col_upper[j],
                                lo[j],
                                hi[j],
                                self.ctx.l_w[j],
                                self.ctx.u_w[j]
                            )
                        })
                        .collect();
                    eprintln!("HIGHS_SEARCH_INVALID kind=install-box {bad:?}");
                }
            }
        }
        self.eval.subrootsol.clear();
    }
    fn domain_stack_len(&self) -> i32 {
        self.eval.dom.domain_change_stack().len() as i32
    }
    fn domain_backtrack(&mut self) {
        self.eval.dom.backtrack();
    }
    fn domain_backtrack_to_global(&mut self) {
        self.eval.dom.backtrack_to_global();
        self.sync_global();
    }
    fn domain_propagate_after_backtrack(&mut self, _depth: i32) -> bool {
        let was_in = self.ref_in_domain();
        self.eval.dom.propagate();
        self.ref_box_kept("prop-backtrack", was_in);
        self.analyse_conflict();
        self.eval.dom.infeasible()
    }
    fn domain_try_sibling(&mut self, d: QDomainChange, skip_propagate: bool) -> bool {
        self.eval.dom.change_bound(from_q(&d), Reason::Branching);
        let was_in = self.ref_in_domain();
        if was_in == Some(true) {
            eprintln!(
                "HIGHS_SEARCH_TRACE sibling n={} {d:?} skip_propagate={skip_propagate}",
                self.nodes
            );
        }
        if !skip_propagate && !self.eval.dom.infeasible() {
            self.eval.dom.propagate();
        }
        self.ref_box_kept("prop-sibling", was_in);
        self.analyse_conflict();
        self.eval.dom.infeasible()
    }
    fn domain_undo_sibling(&mut self) {
        self.eval.dom.backtrack();
        self.eval.dom.clear_changed_cols();
    }
    fn domain_propagate_for_queue(&mut self) -> bool {
        let n = self.eval.dom.changed_cols().len();
        let was_in = self.ref_in_domain();
        self.eval.dom.propagate();
        self.ref_box_kept("prop-queue", was_in);
        self.eval.dom.clear_changed_cols_from(n);
        self.analyse_conflict();
        self.eval.dom.infeasible()
    }
    fn domain_reduced_stack(&mut self) -> (Vec<QDomainChange>, Vec<i32>) {
        let (s, p) = self.eval.dom.reduced_domain_change_stack();
        (
            s.iter().map(to_q).collect(),
            p.iter().map(|&x| x as i32).collect(),
        )
    }
    fn domain_objective_lower_bound(&mut self) -> f64 {
        match self.eval.dom.objective_lower() {
            Some((v, 0)) => v + self.ctx.obj_const,
            _ => f64::NEG_INFINITY,
        }
    }
    fn global_propagate(&mut self) {
        let lim = self.eval.cutoff - self.ctx.obj_const;
        if let Some(cf) = self.conf.as_mut() {
            cf.gdom.set_upper_limit(lim);
            cf.gdom.propagate();
        }
    }
    fn global_infeasible(&self) -> bool {
        self.conf.as_ref().is_some_and(|cf| cf.gdom.infeasible())
    }
    fn evaluate(
        &mut self,
        node: &mut NodeData,
        parent: Option<&NodeData>,
        _depth: i32,
    ) -> SearchResult {
        self.nodes += 1;
        self.polish_term_points();
        let limit = self.optlim();
        let found0 = self.eval.found.len();
        // Only this evaluation's own LP point describes this node (none when it is
        // infeasible).
        if let Some(d) = self.dbg.as_mut() {
            d.best = None;
        }
        // Before the reference-point check: a symmetric copy of the point may be
        // what this node keeps.
        self.sym_dynamic(node);
        #[cfg(test)]
        let stalled = NODE_LP_STOPS.with(|f| f.get()).then(|| {
            let mut o = self.ctx.simplex.clone();
            o.max_iter = 0;
            o
        });
        #[cfg(test)]
        macro_rules! node_ctx {
            () => {
                make_ctx(
                    self.ctx,
                    &self.lp,
                    if stalled.is_some() {
                        &stalled
                    } else {
                        &self.node_simplex
                    },
                )
            };
        }
        #[cfg(not(test))]
        macro_rules! node_ctx {
            () => {
                make_ctx(self.ctx, &self.lp, &self.node_simplex)
            };
        }
        let ns = self.ctx.ns;
        let ref_in = self.refp.as_ref().map(|rc| {
            rc.contains(
                &self.eval.dom.col_lower[..ns],
                &self.eval.dom.col_upper[..ns],
            )
        });
        let lb_in = node.lower_bound;
        let dual_epoch0 = self.eval.dual_epoch;
        let iters0 = self.eval.lp_iters;
        // HiGHS installs a node reached by a backtrack or from the queue with its
        // parent's stored basis (`lp->setStoredBasis(nodeBasis); lp->recoverBasis()`)
        // instead of the basis the LP last ended on, which belongs to another subtree.
        // A re-evaluation of the node last evaluated (`processNode` evaluates the node,
        // separates, then evaluates it again before the heuristics) keeps the LP's own
        // basis, as HiGHS's LP does: only a node reached from elsewhere gets the stored one.
        let reeval = self.last_eval == Some(node.ident.id);
        if node_basis_enabled() && !reeval && node.ident.parent != self.last_eval {
            let n_w = node_ctx!().n_w;
            let deleted = self.cut_rows_deleted;
            if let Some((b, d, _)) = node
                .ident
                .parent
                .and_then(|p| self.node_bases.get(&p))
                .filter(|e| e.2 == deleted)
            {
                if b.col_status.len() <= n_w {
                    self.eval.basis = Some(super::extend_basis(b.clone(), n_w));
                    self.eval.basis_d = d.as_ref().map(|d| {
                        let mut d = d.clone();
                        d.resize(n_w, 0.0);
                        d
                    });
                    crate::profile::incr(crate::profile::Ctr::HighsNodeBasisRecovered);
                }
            }
        }
        let r = {
            let ctx = node_ctx!();
            // `DISCOPT_HIGHS_LP_OBJ_BOUND`: the cutoff as the node LP's objective limit.
            let lim = self.eval.cutoff - self.ctx.obj_const;
            let ob_opts = (lp_obj_bound_enabled() && lim.is_finite() && lim < INF).then(|| {
                let mut o = ctx.simplex.clone();
                o.objective_bound = Some(lim + lp_obj_bound_offset(lim));
                o
            });
            let ctx = match &ob_opts {
                Some(o) => NodeCtx {
                    simplex: o,
                    prune_above: Some(lim),
                    ..ctx
                },
                None => ctx,
            };
            #[cfg(test)]
            NODE_MAX_ITER.with(|v| v.borrow_mut().push(ctx.simplex.max_iter));
            self.eval
                .evaluate(&ctx, node, parent, &mut self.pc, false, limit)
        };
        let r = self.separate_terms(node, limit, r);
        if !in_sub_mip() {
            // Node-LP iterations split by whether the LP started from this node's
            // parent's basis (the previous evaluation was the parent: a plunge) or
            // from an unrelated node's (a backtrack or a queue pick).
            use crate::profile::{incr, incr_by, Ctr};
            let it = (self.eval.lp_iters - iters0).max(0) as u64;
            let plunge = node.ident.parent.is_some() && node.ident.parent == self.last_eval;
            if reeval {
                incr(Ctr::HighsTopEvalReeval);
                incr_by(Ctr::HighsTopEvalReevalIters, it);
            } else if plunge {
                incr(Ctr::HighsTopEvalPlunge);
                incr_by(Ctr::HighsTopEvalPlungeIters, it);
            } else {
                incr(Ctr::HighsTopEvalJump);
                incr_by(Ctr::HighsTopEvalJumpIters, it);
            }
        }
        self.last_eval = Some(node.ident.id);
        let ctx = node_ctx!();
        self.dual_fresh = self.eval.dual_epoch != dual_epoch0;
        if node_basis_enabled() && self.dual_fresh {
            // `lp->storeBasis(); currnode.nodeBasis = lp->getStoredBasis()` after an
            // optimal node LP. The stored basis drops its carried factorization
            // (`DISCOPT_HIGHS_LP_LU_CARRY`): HiGHS stores the basis only, and a factor
            // on each of up to `NODE_BASIS_CAP` entries would stay alive all search.
            if let Some(b) = self.eval.basis.as_ref() {
                self.node_bases.insert(
                    node.ident.id,
                    (
                        b.without_lu(),
                        self.eval.basis_d.clone(),
                        self.cut_rows_deleted,
                    ),
                );
                while self.node_bases.len() > NODE_BASIS_CAP {
                    self.node_bases.pop_first();
                }
            }
        }
        self.last_lp_obj = node.lp_objective;
        match r {
            SearchResult::DomainInfeasible => self.analyse_conflict(),
            SearchResult::LpInfeasible => {
                use crate::profile::{incr, Ctr};
                let ray = self.eval.ray.take();
                if self.conf.is_some() {
                    incr(Ctr::HighsMipSearchProofCalls);
                    if ray.is_none() {
                        incr(Ctr::HighsMipSearchProofNoRay);
                    }
                }
                let proofs: Vec<_> = match (self.conf.is_some(), ray) {
                    (true, Some(ray)) => [1.0, -1.0]
                        .iter()
                        .filter_map(|&sgn| farkas_proof_row(&ctx, &ray, sgn))
                        .collect(),
                    _ => Vec::new(),
                };
                if self.conf.is_some() && proofs.is_empty() {
                    incr(Ctr::HighsMipSearchProofNoRow);
                }
                self.analyse_infeasible_lp(proofs)
            }
            SearchResult::BoundExceeding if self.dual_fresh && bound_conflict_enabled() => {
                let lim = self.eval.cutoff - self.ctx.obj_const;
                let proof = match (self.conf.is_some() && lim.is_finite(), &self.eval.last_dual) {
                    (true, Some(y)) => {
                        crate::profile::incr(crate::profile::Ctr::HighsMipSearchBoundProofCalls);
                        let p = bound_proof_row(&ctx, y, lim);
                        if p.is_none() {
                            crate::profile::incr(
                                crate::profile::Ctr::HighsMipSearchBoundProofNoRow,
                            );
                        }
                        p
                    }
                    _ => None,
                };
                self.analyse_bound_exceeding(proof)
            }
            _ => {}
        }
        if !matches!(
            r,
            SearchResult::DomainInfeasible | SearchResult::LpInfeasible
        ) {
            self.ref_box_kept("eval-box", ref_in);
        }
        if let (Some(rc), Some(inside)) = (self.refp.as_mut(), ref_in) {
            rc.nodes_checked += 1;
            if inside {
                rc.nodes_containing += 1;
                let cutoff = self.eval.cutoff;
                eprintln!(
                    "HIGHS_SEARCH_TRACE eval n={} id={} lb_in={lb_in:.12} r={r:?} lb={:.12} \
                     cutoff={cutoff:.12} rows={}",
                    self.nodes,
                    node.ident.id,
                    node.lower_bound,
                    self.lp.as_ref().map_or(0, |l| l.rows.len())
                );
                if rc.active(cutoff) {
                    let what = format!(
                        "result={r:?} lb_in={lb_in:.12} rows={}",
                        self.lp.as_ref().map_or(0, |l| l.rows.len())
                    );
                    let b = match r {
                        SearchResult::DomainInfeasible | SearchResult::LpInfeasible => {
                            f64::INFINITY
                        }
                        _ => node.lower_bound,
                    };
                    rc.bound("node", self.nodes, b, cutoff, &what);
                }
            }
        }
        // HiGHS ages after every node LP (`HighsSearch.cpp:955-958`); the first solve
        // after a separation round is that round's resolve, which ages with deletion
        // (`HighsSeparation.cpp:122-124`). A solve without valid duals ends the round
        // without an epoch, as `performAging` returns early there.
        let epoch = self
            .lp
            .as_mut()
            .is_some_and(|lp| std::mem::take(&mut lp.epoch_due));
        self.age_cut_rows(epoch);
        if let Some(d) = self.dbg.as_mut() {
            let id = node.ident.id;
            if self.eval.found.len() > found0 {
                d.fathomed.insert(id);
            }
            if let Some(x) = self.eval.point.as_ref() {
                if node.lower_bound.is_finite() && x.len() >= self.ctx.ns {
                    d.best = Some((id, node.lower_bound, x[..self.ctx.ns].to_vec()));
                }
            }
        }
        let r = self.apply_bound_hook(node, r);
        let boundless = r == SearchResult::Open && node.lower_bound == f64::NEG_INFINITY;
        self.boundless += usize::from(boundless);
        self.tell_relaxed(node, r, self.eval.lp_iters - iters0);
        self.sync();
        r
    }
    fn dive_started(&mut self) {
        // #2445: HiGHS clears `reliableatnode` here (`HighsSearch::dive`). Without the
        // clear a column strong-branched once stayed "reliable at node" for the rest of
        // the search, and strong branching stopped after the first few dives.
        if dive_reliability_reset() && !self.eval.reliable_at_node.is_empty() {
            self.eval.reliable_at_node.clear();
            crate::profile::incr(crate::profile::Ctr::HighsMipSearchDiveReliabilityResets);
        }
    }
    fn branch(&mut self, top: &NodeData, parent: Option<&NodeData>, _depth: i32) -> BranchOutcome {
        let optlim = self.optlim();
        let q = &self.q;
        let nodes = |c: usize| (q.num_nodes_up(c), q.num_nodes_down(c));
        let deadline = self.lim.deadline;
        let limits = || crate::clock::over(deadline);
        let bc = BranchCtx {
            optimality_limit: optlim,
            upper_limit: self.eval.cutoff,
            feastol: 1e-6,
            epsilon: 1e-9,
            nodes_up_down: &nodes,
            check_limits: &limits,
            child_rule: ChildSelectionRule::RootSol,
            inheuristic: false,
        };
        let ctx = make_ctx(self.ctx, &self.lp, &self.node_simplex);
        // `DISCOPT_HIGHS_LP_OBJ_BOUND`: HiGHS's strong branching solves its probes
        // under the same objective limit (`HighsSearch.cpp`, `setObjectiveLimit`).
        // A cutoff found during the probes only leaves this one looser.
        let sb_lim = self.eval.cutoff - self.ctx.obj_const;
        let sb_opts = (lp_obj_bound_enabled() && sb_lim.is_finite() && sb_lim < INF).then(|| {
            let mut o = ctx.simplex.clone();
            o.objective_bound = Some(sb_lim + lp_obj_bound_offset(sb_lim));
            o
        });
        let ctx = match &sb_opts {
            Some(o) => NodeCtx {
                simplex: o,
                prune_above: Some(sb_lim),
                ..ctx
            },
            None => ctx,
        };
        let ns = self.ctx.ns;
        let ref_box = self.refp.as_ref().map(|_| {
            (
                self.eval.dom.col_lower[..ns].to_vec(),
                self.eval.dom.col_upper[..ns].to_vec(),
            )
        });
        let lim = self.eval.cutoff - self.ctx.obj_const;
        let lp_iters = self.eval.lp_iters;
        let cx = match self.conf.as_mut() {
            Some(cf) if bound_conflict_enabled() => Some(ConflictCtx {
                cf,
                q: &self.q,
                lim,
                ns: self.ctx.ns,
                is_int: self.ctx.is_int_full,
                lp_iters,
            }),
            _ => None,
        };
        let ns = self.ctx.ns;
        let sym = match self.shadow.as_mut() {
            Some(sh) if sym_sb_children_enabled() && !sh.path.is_empty() => Some(sh),
            _ => None,
        };
        let mut pcw = ConflictingPc {
            pc: &mut self.pc,
            cx,
            sym,
            ns,
        };
        let out = self.eval.branch(&ctx, &mut pcw, top, parent, &bc);
        if let (Some(rc), Some((mut lo, mut hi))) = (self.refp.as_mut(), ref_box) {
            if rc.contains(&lo, &hi) && rc.active(self.eval.cutoff) {
                let cutoff = self.eval.cutoff;
                let side = |d: &QDomainChange, x: &[f64]| {
                    let v = x[d.col as usize];
                    if d.upper {
                        v <= d.val + 1e-9
                    } else {
                        v >= d.val - 1e-9
                    }
                };
                eprintln!(
                    "HIGHS_SEARCH_TRACE branch n={} top={} r={:?} steps={:?} branched={:?} \
                     closed={:?}",
                    self.nodes, top.ident.id, out.result, out.steps, out.branched, out.closed
                );
                let mut inside = true;
                for s in &out.steps {
                    match s {
                        BranchStep::Commit { decision, .. } => {
                            if !side(decision, &rc.x) {
                                rc.bound(
                                    "sb-commit",
                                    self.nodes,
                                    f64::INFINITY,
                                    cutoff,
                                    &format!("{decision:?}"),
                                );
                                inside = false;
                                break;
                            }
                            let j = decision.col as usize;
                            if decision.upper {
                                hi[j] = hi[j].min(decision.val);
                            } else {
                                lo[j] = lo[j].max(decision.val);
                            }
                        }
                        BranchStep::Update { lower_bound, .. } => {
                            rc.bound("sb-update", self.nodes, *lower_bound, cutoff, "");
                        }
                    }
                }
                if inside {
                    if let Some((d, _, other_lb, lb, _, child_lb, _)) = out.branched.as_ref() {
                        rc.bound("branch-node", self.nodes, *lb, cutoff, "");
                        let (b, which) = if side(d, &rc.x) {
                            (*child_lb, "branch-child")
                        } else {
                            (*other_lb, "branch-other")
                        };
                        rc.bound(which, self.nodes, b, cutoff, &format!("{d:?}"));
                    } else if let Some((lb, ..)) = out.closed.as_ref() {
                        let b = match out.result {
                            SearchResult::DomainInfeasible | SearchResult::LpInfeasible => {
                                f64::INFINITY
                            }
                            _ => *lb,
                        };
                        rc.bound(
                            "branch-closed",
                            self.nodes,
                            b,
                            cutoff,
                            &format!("{:?}", out.result),
                        );
                    }
                }
            }
        }
        self.commits += out
            .steps
            .iter()
            .filter(|s| matches!(s, BranchStep::Commit { .. }))
            .count();
        if out.branched.is_some() {
            self.branched += 1;
        }
        self.sync();
        out
    }
    fn plunge_scores(
        &mut self,
        node: (i32, f64, bool),
        ancestor: Option<(i32, f64, bool)>,
    ) -> (f64, Option<(f64, f64)>) {
        let (c, p, up) = node;
        let s = if up {
            self.pc.score_up(c as usize, p)
        } else {
            self.pc.score_down(c as usize, p)
        };
        let a = ancestor.map(|(ac, ap, lower)| {
            let (d, u) = (
                self.pc.score_down(ac as usize, ap),
                self.pc.score_up(ac as usize, ap),
            );
            if lower {
                (d, u)
            } else {
                (u, d)
            }
        });
        (s, a)
    }
    fn avg_solve_iters(&self) -> f64 {
        self.eval.avg_solve_iters
    }
    fn set_node_iteration_limit(&mut self, avgiter: f64) {
        let limit = node_iteration_limit(avgiter, self.avg_root_iters, self.first_root_iters);
        self.set_iteration_limit(limit);
    }
    fn separate(&mut self) -> bool {
        // `separateAndStoreBasis` with discopt's node separation: node-local Gomory
        // rounds plus the pool cuts this node violates, on a copy of the node LP; the
        // bound they prove holds on the node's box and lifts the node when the dive
        // re-evaluates it. Under `DISCOPT_HIGHS_SEARCH_CUT_LP` (step 2.1) the cuts also
        // join the search's LP as persistent rows, as HiGHS adds its cuts to the shared
        // LP; otherwise they stay node-local and in the pool.
        if self.hsep.is_some() && self.cut_lp {
            return self.separate_highs();
        }
        let ctx = make_ctx(self.ctx, &self.lp, &self.node_simplex);
        let ctx = &ctx;
        if !ctx.node_gmi {
            return false;
        }
        let (Some(x), Some(y), Some(basis), Some((fl, fu))) = (
            self.eval.point_full.clone(),
            self.eval.last_dual_raw.clone(),
            self.eval.basis.clone(),
            self.eval.last_box.clone(),
        ) else {
            // HiGHS `separate`'s else branch: no optimal LP, just ageing (a no-op
            // without valid duals).
            self.age_cut_rows(true);
            return false;
        };
        let integral = (0..ctx.ns).all(|j| !ctx.is_int[j] || frac(x[j]) <= INT_TOL);
        if integral {
            // The else branch again: no fractional integers, just ageing.
            self.age_cut_rows(true);
            return false;
        }
        if crate::clock::over(self.lim.deadline) {
            return false;
        }
        // `separationRound` starts with `implications.separateImpliedBounds` on the
        // global domain: probe the LP's unprobed fractional binaries, then the
        // implied-bound cuts the LP point violates, into the cut pool.
        let mut implied: Vec<GomoryCut> = Vec::new();
        if clique_domain_enabled() {
            if let Some(cf) = self.conf.as_mut() {
                let feastol = self.eval.dom.feastol();
                let fr: Vec<usize> = (0..ctx.ns)
                    .filter(|&j| ctx.is_int[j] && frac(x[j]) > feastol)
                    .collect();
                let (st, cuts) = crate::lp::highs_cutgen::probing::separate_implied_bounds(
                    &mut cf.gdom,
                    &mut self.eval.dom,
                    &x,
                    &fr,
                );
                // Probing committed its reductions to the global baseline: the next
                // `sync_global` copies the global bounds into the local baseline.
                cf.synced = usize::MAX;
                crate::profile::incr_by(crate::profile::Ctr::MilpProbeNode, st.probed as u64);
                crate::profile::incr_by(
                    crate::profile::Ctr::MilpImpliedBoundCuts,
                    cuts.len() as u64,
                );
                for (inds, vals, rhs, _) in cuts {
                    // `vals . x <= rhs` as `coeffs . x >= rhs`.
                    let mut coeffs = vec![0.0; self.ctx.n_w];
                    coeffs[inds[0]] -= vals[0];
                    coeffs[inds[1]] -= vals[1];
                    implied.push(GomoryCut { coeffs, rhs: -rhs });
                }
            }
            if self.conf.as_ref().is_some_and(|cf| cf.gdom.infeasible()) {
                return false;
            }
        }
        let mut pick: Vec<(f64, usize)> = Vec::new();
        for (k, cut) in self.pool.iter().enumerate() {
            if self.cut_lp && self.in_lp.contains(&cut_signature(cut)) {
                continue;
            }
            let (mut act, mut nrm) = (0.0, 0.0);
            for (j, &a) in cut.coeffs.iter().enumerate() {
                if a != 0.0 {
                    act += a * x[j];
                    nrm += a * a;
                }
            }
            let viol = cut.rhs - act;
            if nrm > 0.0 && viol > 0.0 && viol / f64::sqrt(nrm) >= CUT_MIN_EFFICACY {
                pick.push((viol / f64::sqrt(nrm), k));
            }
        }
        pick.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        pick.truncate(NODE_GMI_POOL_PER_NODE);
        let mut rows: Vec<GomoryCut> = pick
            .iter()
            .map(|&(_, k)| {
                let mut coeffs = self.pool[k].coeffs.clone();
                coeffs.resize(ctx.n_w, 0.0);
                GomoryCut {
                    coeffs,
                    rhs: self.pool[k].rhs,
                }
            })
            .collect();
        for cut in &implied {
            let mut coeffs = cut.coeffs.clone();
            coeffs.resize(ctx.n_w, 0.0);
            rows.push(GomoryCut {
                coeffs,
                rhs: cut.rhs,
            });
        }
        // `separationRound` ends with `cutpool.separate`: the conflict cuts this LP
        // point violates, scored and filtered for parallelism; a cut it passes over
        // ages, and is deleted past the age limit.
        let mut from_pool: Vec<(i32, GomoryCut)> = Vec::new();
        if let Some(cf) = self.conf.as_mut() {
            let ns = ctx.ns;
            let mut cutset = Vec::new();
            let mut obs =
                DomainObservers(vec![(&mut cf.gdom, cf.cpi), (&mut self.eval.dom, cf.cpi)]);
            let sel =
                cf.cutpool
                    .separate(&mut obs, &x[..ns], &fl[..ns], &fu[..ns], 1e-6, &mut cutset);
            for c in sel {
                // `vals . x <= rhs` as `coeffs . x >= rhs` over the working columns.
                let mut coeffs = vec![0.0; ctx.n_w];
                for (&j, &v) in c.inds.iter().zip(&c.vals) {
                    coeffs[j as usize] = -v;
                }
                from_pool.push((
                    c.index,
                    GomoryCut {
                        coeffs,
                        rhs: -c.rhs,
                    },
                ));
            }
        }
        rows.extend(from_pool.iter().map(|(_, c)| c.clone()));
        self.sep_calls += 1;
        let ref_cur = self.refp.as_ref().map(|rc| rc.current(self.lp.as_ref()));
        if let (Some(rc), Some(xc)) = (self.refp.as_mut(), ref_cur.as_ref()) {
            for r in &rows {
                rc.cut("pool-pick", self.nodes, r, xc);
            }
        }
        let lg = node_local_gmi_bound(
            ctx,
            &fl,
            &fu,
            &x,
            &y,
            &basis,
            &rows,
            NODE_GMI_ROUNDS,
            self.nodes,
            self.best.as_ref().map(|b| b.1),
        );
        self.eval.lp_iters += lg.pivots as i64;
        if !in_sub_mip() {
            crate::profile::incr_by(crate::profile::Ctr::HighsTopSepIters, lg.pivots as u64);
        }
        if let (Some(rc), Some(xc)) = (self.refp.as_mut(), ref_cur.as_ref()) {
            for c in &lg.new_cuts {
                rc.cut("node-new", self.nodes, c, xc);
            }
            if let Some(g) = lg.bound {
                if rc.contains(&fl[..ctx.ns], &fu[..ctx.ns]) {
                    rc.bound(
                        "sep-lift",
                        self.nodes,
                        g + ctx.obj_const,
                        self.eval.cutoff,
                        &format!("pool_rows={} new_cuts={}", rows.len(), lg.new_cuts.len()),
                    );
                }
            }
        }
        if let Some(g) = lg.bound {
            self.sep_lifts += 1;
            self.eval.pending_lift = Some(g + ctx.obj_const);
        }
        if !self.cut_lp {
            for cut in implied.into_iter().chain(lg.new_cuts) {
                self.pool_add(cut);
            }
            // The selected pool cuts served this node's lift only: out of the LP.
            if let Some(cf) = self.conf.as_mut() {
                for (k, _) in &from_pool {
                    cf.cutpool.lp_cut_removed(*k);
                }
            }
            return false;
        }
        // Step 2.1: the pool holds cuts over the base columns; the LP gets the pool
        // cuts this node violates and its new cuts, as persistent rows.
        let n0 = self.ctx.n_w;
        let new_base: Vec<GomoryCut> = match self.lp.as_ref() {
            Some(lp) => lg.new_cuts.iter().map(|c| lp.to_base(c, n0)).collect(),
            None => lg.new_cuts,
        };
        if let Some(rc) = self.refp.as_mut() {
            let xb = rc.x.clone();
            for c in &new_base {
                rc.cut("node-new-base", self.nodes, c, &xb);
            }
        }
        let mut add: Vec<(GomoryCut, Option<i32>)> = pick
            .iter()
            .map(|&(_, k)| (self.pool[k].clone(), None))
            .collect();
        add.extend(from_pool.into_iter().map(|(k, c)| (c, Some(k))));
        for cut in implied.into_iter().chain(new_base) {
            self.pool_add(cut.clone());
            add.push((cut, None));
        }
        if add.len() > SEARCH_CUTS_PER_NODE {
            let over: Vec<i32> = add
                .drain(SEARCH_CUTS_PER_NODE..)
                .filter_map(|(_, k)| k)
                .collect();
            if let Some(cf) = self.conf.as_mut() {
                for k in over {
                    cf.cutpool.lp_cut_removed(k);
                }
            }
        }
        let (add, idx): (Vec<GomoryCut>, Vec<Option<i32>>) = add.into_iter().unzip();
        let rows0 = self.cut_rows_added;
        self.append_cut_rows(&add, &idx);
        if self.cut_rows_added > rows0 {
            // `separationRound`: cuts went into the LP, so its resolve ages with
            // deletion (`HighsSeparation.cpp:122-124`).
            if let Some(lp) = self.lp.as_mut() {
                lp.epoch_due = true;
            }
        }
        false
    }
    fn heuristics_allowed(&mut self) -> bool {
        if !self.lim.heuristics {
            return false;
        }
        if !self.lim.heur_effort {
            return true;
        }
        let mut heur = super::heur_lp_iters_here();
        if super::heur_time_charge_enabled() {
            // The heuristics' wall time in this search's own LP iterations: the search
            // spent `nonheur_s` on `iters` node and strong-branching LP iterations, so
            // a heuristic second is `iters / nonheur_s` of them.
            let (t0, h0) = self.search_t0;
            let hs = super::heur_secs_here();
            let nonheur_s = t0.elapsed().as_secs_f64() - (hs - h0);
            let iters = (self.eval.lp_iters + self.eval.sb_iters) as f64;
            if let Some(eq) = super::heur_time_equivalent(hs, nonheur_s, iters) {
                if eq > heur {
                    crate::profile::incr(crate::profile::Ctr::HeurTimeChargeRaised);
                    heur = eq;
                }
            }
        }
        let st = crate::bnb::highs_search::heur_effort::EffortState {
            submip: self.lim.submip,
            heuristic_lp_iterations: heur,
            total_lp_iterations: self.lim.iters_before
                + self.eval.lp_iters
                + self.eval.sb_iters
                + heur,
            sb_lp_iterations: self.eval.sb_iters,
            pruned_treeweight: self.progress.0 + self.queue_pruned,
            num_leaves: self.progress.1,
            num_nodes: self.progress.2,
        };
        let ok = crate::bnb::highs_search::heur_effort::more_heuristics_allowed(
            &st,
            crate::bnb::highs_search::heur_effort::heuristic_effort(self.lim.submip),
        );
        crate::profile::incr(if ok {
            crate::profile::Ctr::HeurEffortAllowed
        } else {
            crate::profile::Ctr::HeurEffortRefused
        });
        ok
    }
    fn note_search_progress(&mut self, treeweight: f64, nleaves: i64, nnodes: i64) {
        self.progress = (treeweight, nleaves, nnodes);
        if self.lim.max_leaves > 0 && nleaves >= self.lim.max_leaves as i64 && self.stop.is_none() {
            self.stop = Some(Stop::Leaves);
        }
    }
    fn note_installed_estimate(&mut self, estimate: f64) -> bool {
        if self.lim.max_stall_nodes == 0 {
            return false;
        }
        // `HighsMipSolver.cpp:641-650`: an installed node whose estimate cannot beat the
        // incumbent is a stall node; the counter resets on any other.
        if estimate >= self.eval.cutoff {
            self.stall_nodes += 1;
            if self.stall_nodes >= self.lim.max_stall_nodes && self.stop.is_none() {
                crate::profile::incr(crate::profile::Ctr::SearchStallNodeStops);
                self.stop = Some(Stop::StallNodes);
                return true;
            }
        } else {
            self.stall_nodes = 0;
        }
        false
    }
    fn run_heuristics(&mut self) {
        // discopt's rounding of the node LP point (HiGHS: randomized rounding, RENS,
        // RINS -- stage 6).
        let Some(x) = self.eval.point_full.clone() else {
            return;
        };
        // The driver's working LP (cut rows are implied by it); the point's prefix over
        // its columns (cut slacks come after them).
        let ctx = self.ctx;
        let x = &x[..ctx.n_w.min(x.len())];
        if let Some((cand, v)) = try_rounding_csc(
            x,
            ctx.ns,
            ctx.heur_is_int,
            ctx.csc_rc,
            ctx.b_w,
            ctx.c_w,
            ctx.l_w,
            ctx.u_w,
            ctx.n_orig_rows,
            ctx.n_w,
            ctx.obj_const,
        ) {
            self.heuristic_hits += 1;
            self.accept_candidate(cand, v);
        }
        // RENS / RINS (HiGHS's `runHeuristics`: RENS without an incumbent, RINS
        // with one), on the driver's schedule.
        if let (Some(sm), Some(xs)) = (self.sub_mip.as_mut(), self.eval.point.clone()) {
            let inc = self.best.as_ref().map(|(bx, bv)| (bx.as_slice(), *bv));
            let call = HeurCall::SubMip {
                x: &xs,
                inc,
                nodes: self.nodes.max(0) as usize,
            };
            let found = sm(call);
            // HiGHS's `solveSubMip` adds a nested sub-MIP's nodes to a sub-MIP's
            // `num_nodes` (`super::charge_sub_mip`).
            self.nodes += super::take_sub_node_charge_here();
            if let Some((cand, v)) = found {
                self.sub_mip_hits += 1;
                self.accept_candidate(cand, v);
            }
        }
    }
    fn after_round(&mut self) -> bool {
        // The stall guard (the batched loop's `stall_time_s`, gap plan P1): past the
        // slice, stop without an incumbent; with one, run the stall re-solve once.
        if crate::clock::over(self.lim.stall_at) {
            match self.best.clone() {
                None if self.lim.stall_keeps_searching => {}
                None => {
                    crate::profile::incr(crate::profile::Ctr::MilpStallGuardStop);
                    self.stop = Some(Stop::Stall);
                    return true;
                }
                Some((bx, bv)) if !self.stall_redive_done => {
                    self.stall_redive_done = true;
                    if let Some(sm) = self.sub_mip.as_mut() {
                        if let Some((cand, v)) = sm(HeurCall::StallRedive { inc: (&bx, bv) }) {
                            self.accept_candidate(cand, v);
                        }
                    }
                }
                _ => {}
            }
        }
        self.delete_aged_cut_rows();
        self.ref_slots_kept("queue-lost-before-bounding");
        self.queue_pruned += self.q.perform_bounding(self.eval.cutoff);
        self.ref_slots_kept("queue-bounding");
        let optlim = self.optlim();
        self.q.set_optimality_limit(optlim);
        let inc = self.best.as_ref().map_or(f64::INFINITY, |b| b.1);
        let lb = self.dual_bound(inc);
        if let Some(d) = self.dbg.as_mut() {
            d.bound = d.bound.max(lb);
        }
        // One worker of a parallel tree sees a share of it; the coordinator reports.
        if !self.shares_tree && !super::in_sub_mip() {
            let nodes = self.nodes.max(0) as usize;
            let open = self.q.num_nodes() as usize + self.open_on_stack;
            crate::clock::report(nodes, open, lb, inc.is_finite().then_some(inc));
        }
        if gap_closed(self.lim, inc, lb) {
            self.gap_stop = true;
            return true;
        }
        self.check_limits()
    }
}

impl<'a, 'b> HighsEnv<'a, 'b> {
    /// A search environment over the driver's root working LP, before any node.
    fn new(
        ctx: &'a NodeCtx<'b>,
        lim: &'a Limits,
        sub_mip: Option<SubMip<'a>>,
        dbg: Option<Debugger<'a>>,
        refp: Option<refcheck::RefCheck>,
    ) -> Option<Self> {
        let mut eval = HighsEval::new(ctx)?;
        eval.tighten_cutoff = false;
        // Only the debugger reports a committed child's box (#2664).
        eval.commit_boxes = dbg.is_some().then(Vec::new);
        let pc = Pseudocost::new(
            ctx.ns,
            if lim.strong_branch {
                DEFAULT_MIN_RELIABLE
            } else {
                0
            },
        );
        Some(HighsEnv {
            ctx,
            lim,
            sub_mip,
            eval,
            pc,
            q: NodeQueue::new(ctx.ns),
            best: None,
            nseen: 0,
            nodes: 0,
            commits: 0,
            branched: 0,
            heuristic_hits: 0,
            stop: None,
            gap_stop: false,
            stall_redive_done: false,
            shares_tree: false,
            open_on_stack: 0,
            boundless: 0,
            pool: Vec::new(),
            pool_sigs: std::collections::HashSet::new(),
            sep_calls: 0,
            sep_lifts: 0,
            sub_mip_hits: 0,
            last_slot: -1,
            dbg,
            hook_nodes: 0,
            hook_last: None,
            bound_hook_calls: 0,
            bound_hook_raised: 0,
            cut_lp: search_cut_lp_enabled(),
            dual_fresh: false,
            lp: None,
            in_lp: std::collections::HashSet::new(),
            pool_lp: std::collections::HashMap::new(),
            cut_rows_added: 0,
            sepa_backoff: SepaBackoff::new(node_sepa_backoff_enabled()),
            cut_rows_deleted: 0,
            seeded_pool: 0,
            refp,
            queue_pruned: 0.0,
            progress: (0.0, 0, 0),
            search_t0: (crate::clock::Instant::now(), super::heur_secs_here()),
            stall_nodes: 0,
            improving_sols: 0,
            conf: None,
            lurking: None,
            last_eval: None,
            selected_box: None,
            node_bases: std::collections::BTreeMap::new(),
            hsep: None,
            node_simplex: search_simplex_base(ctx.simplex),
            avg_root_iters: if lim.root_solves > 0 {
                lim.iters_before as f64 / lim.root_solves as f64
            } else {
                0.0
            },
            first_root_iters: lim.iters_before,
            hsep_ids: std::collections::HashMap::new(),
            hsep_iters: 0,
            root_obj: f64::NEG_INFINITY,
            last_lp_obj: f64::NEG_INFINITY,
            resolved_untrusted: false,
            shadow: None, // `attach_symmetry`, for the top-level search
            node_cap: lim.max_nodes,
            term_done: std::collections::HashSet::new(),
        })
    }

    /// Detect (on first use, [`crate::bnb::milp_symmetry::SymSource`]) and attach the
    /// in-tree symmetry methods. Only for the top-level search, on the model they were
    /// verified on, never a sub-MIP's.
    fn attach_symmetry(&mut self) {
        let Some(src) = self.ctx.opts.symmetry.as_ref() else {
            return;
        };
        let sm = src.methods();
        if sm.is_empty() {
            return;
        }
        assert!(
            sm.matches(self.ctx.ns, self.ctx.c_w),
            "symmetries attached to a model they were not verified on"
        );
        self.shadow = Some(SymShadow {
            lex: sm.dynamic.clone(),
            orb: sm.orbital.clone(),
            otl: sm.orbitopal.clone(),
            tree: std::collections::HashMap::new(),
            root_lo: Vec::new(),
            root_hi: Vec::new(),
            broken: Vec::new(),
            path: Vec::new(),
            order: Vec::new(),
            out: Vec::new(),
        });
    }

    /// `DISCOPT_MILP_SYM_DYNAMIC` / `DISCOPT_MILP_SYM_ORBITAL` / `DISCOPT_MILP_ORBITOPAL`:
    /// dynamic lex reduction, orbital reduction and orbitopal fixing at `node`, in the order its path from the root
    /// first branched on each column, then domain propagation, to a fixpoint (capped;
    /// stopping early only forgoes reductions). Only here, at a node's own
    /// evaluation: strong-branching probes and the global domain never see these
    /// reductions, so the inferences they record stay valid.
    fn sym_dynamic(&mut self, node: &NodeData) {
        let Some(sh) = self.shadow.as_mut() else {
            return;
        };
        let dom = &mut self.eval.dom;
        if dom.infeasible() {
            return;
        }
        sh.order.clear();
        sh.path.clear();
        let mut id = node.ident.id;
        loop {
            let &(parent, branch) = sh.tree.get(&id).unwrap_or_else(|| {
                panic!("DISCOPT_MILP_SYM_DYNAMIC: node {id} is missing from the shadow tree")
            });
            if let Some(b) = branch {
                let j = b.col as usize;
                // The region the argument relies on: every branching on the path
                // holds in this node's domain.
                let held = if b.upper {
                    dom.col_upper[j] <= b.val + 1e-9
                } else {
                    dom.col_lower[j] >= b.val - 1e-9
                };
                assert!(
                    held,
                    "DISCOPT_MILP_SYM_DYNAMIC: branching {b:?} of node {id} does not hold at \
                     node {}",
                    node.ident.id
                );
                sh.order.push(j);
                sh.path.push((j, b.upper, b.val));
            }
            match parent {
                Some(p) => id = p,
                None => break,
            }
        }
        sh.order.reverse();
        sh.path.reverse();
        // First occurrence of each column, in root-to-leaf order.
        let mut seen = std::collections::HashSet::new();
        sh.order.retain(|&j| seen.insert(j));
        if sh.order.is_empty() {
            return;
        }
        use crate::profile::{incr, Ctr};
        if sh.lex.is_some() {
            incr(Ctr::MilpSymDynNodes);
        }
        if sh.orb.is_some() {
            incr(Ctr::MilpSymOrbNodes);
        }
        if sh.otl.is_some() {
            incr(Ctr::MilpOrbitopalNodes);
        }
        sh.reduce(dom, self.ctx.ns);
    }

    /// Orbital fixing on the (root, still global) domain over the full generator set,
    /// then propagation, to a fixpoint (capped).
    fn global_orbital_fixing(&mut self) {
        let Some(sh) = self.shadow.as_mut() else {
            return;
        };
        let Some(orb) = sh.orb.as_ref() else {
            return;
        };
        let ns = self.ctx.ns;
        let dom = &mut self.eval.dom;
        for _ in 0..5 {
            if dom.infeasible() {
                return;
            }
            sh.out.clear();
            let k = orb.global_fixing(
                &dom.col_lower[..ns],
                &dom.col_upper[..ns],
                dom.feastol(),
                &mut sh.out,
            );
            crate::profile::incr_by(crate::profile::Ctr::MilpSymOrbGlobalFixings, k as u64);
            if k == 0 {
                return;
            }
            dom.apply_symmetry_tightenings(&sh.out);
            if dom.infeasible() {
                return;
            }
            dom.propagate();
        }
    }

    /// #2225: the global box made exactly invariant under the generators just before
    /// the shadow tree takes it as its root box. Propagation can leave an orbit's
    /// bounds a few ulps apart, and [`OrbitalReduction::broken`] compares them exactly,
    /// so roundoff alone dropped every generator (MIPcc27 `hole10`, presolve off: 0
    /// orbital fixings in 12,432 nodes, against 94 in 159 with presolve on). One pass
    /// of the exact orbit intersection, applied without propagating after it, so the
    /// box the shadow tree records is the box the tightenings leave. Sound as
    /// [`Self::global_orbital_fixing`]. `DISCOPT_MILP_SYM_ROOT_SYMMETRIZE=0` opts out.
    fn symmetrize_root_box(&mut self) {
        if !sym_root_symmetrize_enabled() {
            return;
        }
        let Some(sh) = self.shadow.as_mut() else {
            return;
        };
        let Some(orb) = sh.orb.as_ref() else {
            return;
        };
        let ns = self.ctx.ns;
        let dom = &mut self.eval.dom;
        if dom.infeasible() {
            return;
        }
        sh.out.clear();
        let k = orb.global_fixing_at(
            &dom.col_lower[..ns],
            &dom.col_upper[..ns],
            dom.feastol(),
            0.0,
            &mut sh.out,
        );
        crate::profile::incr_by(crate::profile::Ctr::MilpSymOrbRootSymmetrized, k as u64);
        if k > 0 {
            dom.apply_symmetry_tightenings(&sh.out);
        }
    }

    /// Turn on conflict analysis: register the pool on the local domain and take the
    /// global domain as a copy of its committed baseline.
    fn enable_conflicts(&mut self) {
        let cp = self.eval.dom.add_conflict_pool();
        let cpi = self.eval.dom.add_cutpool();
        let (model_nnz, model_rows) = {
            let m0 = self.ctx.n_orig_rows.min(self.ctx.m_w);
            let nnz: usize = (0..self.ctx.ns)
                .map(|j| self.ctx.csc_rc.col(j).0.iter().filter(|&&i| i < m0).count())
                .sum();
            (nnz.max(1) as i64, m0.max(1) as i64)
        };
        // HiGHS `cutpool(numCol, mip_pool_age_limit = 30, mip_pool_soft_limit = 10000)`.
        let cutpool = CutPool::new(self.ctx.ns, 30, 10000, model_nnz, model_rows);
        let srows = StructRows::new(self.ctx, &self.eval.slacks);
        let mut gdom = self.eval.dom.clone();
        gdom.backtrack_to_global();
        gdom.set_global(true);
        self.eval.keep_ray = true;
        let synced = gdom.domain_change_stack().len();
        self.conf = Some(Conflicts {
            pool: ConflictPool::new(150, 10000),
            gdom,
            cp,
            synced,
            added: 0,
            proof_added: 0,
            global_fixings: 0,
            cutpool,
            cpi,
            srows,
            conflict_cuts: 0,
            pool_cuts: 0,
        });
    }

    /// A pool cut over the working columns into the propagated cut pool (HiGHS adds
    /// every separated cut to `mipdata_->cutpool`, which both domains propagate).
    fn propagate_pool_cut(&mut self, cut: &GomoryCut) {
        let Some(cf) = self.conf.as_mut() else {
            return;
        };
        if cf.gdom.infeasible() || self.eval.dom.infeasible() {
            return;
        }
        let Some((inds, vals, rhs)) = cf.srows.to_struct(cut) else {
            return;
        };
        let is_int = self.ctx.is_int_full;
        let integral = inds.iter().all(|&c| is_int[c as usize]);
        let mut obs = DomainObservers(vec![(&mut cf.gdom, cf.cpi), (&mut self.eval.dom, cf.cpi)]);
        if cf
            .cutpool
            .add_cut(&mut obs, &inds, &vals, rhs, integral, true, false)
            != -1
        {
            cf.pool_cuts += 1;
        }
    }

    /// A cut for the node-separation pool, deduplicated, and into the propagated
    /// cut pool under conflict analysis.
    fn pool_add(&mut self, cut: GomoryCut) {
        if self.pool_sigs.insert(cut_signature(&cut)) {
            self.propagate_pool_cut(&cut);
            self.pool.push(cut);
        }
    }

    /// `propagateRootRedcost` into the global domain against the current cutoff
    /// (`DISCOPT_HIGHS_LURKING_REDCOST`): the conflict machinery's global domain when it
    /// runs (the local one takes the bounds at its next `sync_global`), else nothing
    /// (without a separate global domain the local one may hold a node's bounds).
    /// Returns the bounds applied.
    fn propagate_lurking(&mut self) -> usize {
        let oc = self.ctx.obj_const;
        let lim = self.eval.cutoff;
        let lower = self.root_obj;
        let (Some(lk), Some(cf)) = (self.lurking.as_mut(), self.conf.as_mut()) else {
            return 0;
        };
        if !lim.is_finite() || cf.gdom.infeasible() {
            return 0;
        }
        cf.gdom.set_upper_limit(lim - oc);
        cf.gdom.propagate();
        if cf.gdom.infeasible() {
            return 0;
        }
        let ns = self.ctx.ns;
        let cl = cf.gdom.col_lower[..ns].to_vec();
        let cu = cf.gdom.col_upper[..ns].to_vec();
        let gdom = &mut cf.gdom;
        let mut k = 0usize;
        lk.propagate(lower, lim, &cl, &cu, |col, up, v| {
            let tighter = if up {
                v < gdom.col_upper[col]
            } else {
                v > gdom.col_lower[col]
            };
            if !tighter {
                return true;
            }
            k += 1;
            gdom.change_bound(
                DomainChange {
                    boundval: v,
                    column: col,
                    boundtype: if up {
                        BoundType::Upper
                    } else {
                        BoundType::Lower
                    },
                },
                Reason::Unspecified,
            );
            !gdom.infeasible()
        });
        if k > 0 && !cf.gdom.infeasible() {
            cf.gdom.propagate();
        }
        k
    }

    /// The clique table's substitutions over the structurals, each with whether the
    /// searched model already holds it (empty unless [`restart_clique_subst_enabled`]).
    fn clique_substs(&self) -> Vec<(crate::lp::highs_cutgen::clique::Substitution, bool)> {
        let ns = self.ctx.ns;
        if !restart_clique_subst_enabled() {
            return Vec::new();
        }
        let subs: Vec<_> = self
            .eval
            .dom
            .clique_table()
            .map_or(&[][..], |t| t.substitutions())
            .iter()
            .filter(|s| {
                let r = s.replace.c();
                s.substcol < ns && r < ns && r != s.substcol
            })
            .copied()
            .collect();
        if subs.is_empty() {
            return Vec::new();
        }
        // The model's rows only: a cut row is not part of the restarted model's rows.
        // The context's bounds are the root working LP's, fixed for the whole search.
        debug_assert!(self.ctx.n_orig_rows <= self.ctx.m_w);
        let mut eq = PairEquations::from_rows(
            self.ctx.csc_rc,
            self.ctx.n_orig_rows,
            ns,
            self.ctx.b_w,
            self.ctx.l_w,
            self.ctx.u_w,
        );
        subs.into_iter()
            .map(|s| {
                let held = eq.implies(s.substcol, s.replace.c(), s.replace.val == 0);
                (s, held)
            })
            .collect()
    }

    /// The columns the clique table substituted out, over the structurals (empty when it
    /// has none, or unless [`restart_clique_subst_enabled`]).
    fn clique_subst_mask(&self) -> Vec<SubstState> {
        let subs = self.clique_substs();
        if subs.is_empty() {
            return Vec::new();
        }
        let mut mask = vec![SubstState::Free; self.ctx.ns];
        for (s, held) in subs {
            mask[s.substcol] = if held {
                SubstState::InModel
            } else {
                SubstState::New
            };
        }
        mask
    }

    /// The clique table's substitutions as equations for the restarted model:
    /// `x_c - x_r = 0` (`x_c = x_r`) or `x_c + x_r = 1` (`x_c = 1 - x_r`). One the
    /// searched model already holds is left out: the restarted model keeps its rows.
    fn clique_subst_rows(&self) -> Vec<RestartCut> {
        self.clique_substs()
            .into_iter()
            .filter(|&(_, held)| !held)
            .map(|(s, _)| {
                let (w, rhs) = if s.replace.val == 1 {
                    (-1.0, 0.0)
                } else {
                    (1.0, 1.0)
                };
                RestartCut {
                    g: vec![(s.substcol, 1.0), (s.replace.c(), w)],
                    lo: rhs,
                    hi: rhs,
                }
            })
            .collect()
    }

    /// HiGHS `conflictPool.performAging()` (before each dive).
    fn age_conflicts(&mut self) {
        let Some(cf) = self.conf.as_mut() else {
            return;
        };
        let mut obs =
            ConflictDomainObservers(vec![(&mut self.eval.dom, cf.cp), (&mut cf.gdom, cf.cp)]);
        cf.pool.perform_aging(false, &mut obs);
        let mut obs = DomainObservers(vec![(&mut cf.gdom, cf.cpi), (&mut self.eval.dom, cf.cpi)]);
        cf.cutpool.perform_aging(&mut obs);
    }

    /// The conflict context over this environment's fields: the pool, the queue's open
    /// node counts and the cutoff (`None` without conflicts).
    fn conflict_ctx(&mut self) -> Option<(ConflictCtx<'_>, &mut Domain, &mut Pseudocost)> {
        let lim = self.eval.cutoff - self.ctx.obj_const;
        let cf = self.conf.as_mut()?;
        Some((
            ConflictCtx {
                cf,
                q: &self.q,
                lim,
                ns: self.ctx.ns,
                is_int: self.ctx.is_int_full,
                lp_iters: self.eval.lp_iters,
            },
            &mut self.eval.dom,
            &mut self.pc,
        ))
    }

    /// `localdom.conflictAnalysis(conflictPool)` on an infeasible local domain.
    fn analyse_conflict(&mut self) {
        if let Some((mut cx, dom, pc)) = self.conflict_ctx() {
            cx.domain(dom, pc);
        }
    }

    /// `addInfeasibleConflict`: the verified Farkas ray of the infeasible node LP as
    /// a globally valid proof row over the structurals ([`farkas_proof_row`]),
    /// explained by conflict analysis.
    fn analyse_infeasible_lp(&mut self, proofs: Vec<(Vec<usize>, Vec<f64>, f64)>) {
        if let Some((mut cx, dom, pc)) = self.conflict_ctx() {
            cx.proofs(dom, pc, proofs);
        }
    }

    /// HiGHS `addBoundExceedingConflict` (`HighsSearch.cpp:188-205`): the node LP's
    /// objective passed the cutoff, so its duals aggregated with the objective row
    /// ([`bound_proof_row`], built by the caller) give a globally valid proof row,
    /// explained by conflict analysis and offered to conflict cut generation, as for
    /// an infeasible LP.
    fn analyse_bound_exceeding(&mut self, proof: Option<(Vec<usize>, Vec<f64>, f64)>) {
        let Some(proof) = proof else {
            return;
        };
        if let Some((mut cx, dom, pc)) = self.conflict_ctx() {
            if cx.proofs(dom, pc, vec![proof]) {
                crate::profile::incr(crate::profile::Ctr::HighsMipSearchBoundProofHits);
            }
        }
    }

    /// Carry the global domain's bounds into the local domain's baseline (just after
    /// `backtrack_to_global`), as HiGHS's local domain starts from the global one.
    /// The baseline then equals the global domain's bounds, the condition conflict
    /// analysis rests on: a baseline bound has no stack position, so explanations
    /// treat it as globally valid.
    /// The global box over the structurals: the conflict machinery's global domain
    /// when it runs, else the local domain's global baseline.
    fn global_box(&mut self) -> (Vec<f64>, Vec<f64>) {
        let ns = self.ctx.ns;
        if let Some(cf) = self.conf.as_ref() {
            return (
                cf.gdom.col_lower[..ns].to_vec(),
                cf.gdom.col_upper[..ns].to_vec(),
            );
        }
        self.eval.dom.backtrack_to_global();
        (
            self.eval.dom.col_lower[..ns].to_vec(),
            self.eval.dom.col_upper[..ns].to_vec(),
        )
    }

    /// `postSolveStack.appendCutsToModel`: the cut rows of the LP (every row past the
    /// model's: the root cuts and the search's own), each as `g x in [lo, hi]` over the
    /// structural columns. A cut row's slack is substituted out through the rows that
    /// define the slacks it references (the model rows' first), so the row needs no
    /// column of this LP. A row the incumbent violates is left out (counted).
    fn lp_cut_rows(&self) -> (Vec<RestartCut>, usize) {
        let ns = self.ctx.ns;
        let base_n = self.ctx.n_w;
        #[allow(clippy::type_complexity)]
        let (csc, b, m, n, lu): (&SparseCols, &[f64], usize, usize, (&[f64], &[f64])) =
            match self.lp.as_ref() {
                Some(lp) => (&lp.csc, &lp.b, lp.m, lp.n, (&lp.l, &lp.u)),
                None => (
                    self.ctx.csc_rc,
                    self.ctx.b_w,
                    self.ctx.m_w,
                    self.ctx.n_w,
                    (self.ctx.l_w, self.ctx.u_w),
                ),
            };
        let col_bounds = |j: usize| -> (f64, f64) {
            if j < base_n {
                (self.ctx.l_w[j], self.ctx.u_w[j])
            } else {
                (lu.0[j], lu.1[j])
            }
        };
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        for j in 0..n {
            let (ri, rv) = csc.col(j);
            for (&i, &v) in ri.iter().zip(rv) {
                if v != 0.0 && i < m {
                    rows[i].push((j, v));
                }
            }
        }
        // `expr[j - ns]`: slack column `j` as `g x + g0` over the structurals.
        #[allow(clippy::type_complexity)]
        let mut expr: Vec<Option<(Vec<(usize, f64)>, f64)>> = vec![None; n - ns];
        let mut defines: Vec<Option<usize>> = vec![None; m];
        let mut acc = vec![0.0f64; ns];
        let mut touched: Vec<usize> = Vec::new();
        loop {
            let mut progress = false;
            for i in 0..m {
                if defines[i].is_some() {
                    continue;
                }
                let mut unknown = rows[i]
                    .iter()
                    .filter(|&&(j, _)| j >= ns && expr[j - ns].is_none());
                let Some(&(k, a)) = unknown.next() else {
                    continue;
                };
                if unknown.next().is_some() {
                    continue;
                }
                // a s_k = b_i - sum_{j != k} a_ij x_j
                let mut g0 = b[i];
                for &(j, v) in &rows[i] {
                    if j == k {
                        continue;
                    }
                    if j < ns {
                        if acc[j] == 0.0 {
                            touched.push(j);
                        }
                        acc[j] -= v;
                    } else {
                        let (g, c0) = expr[j - ns].as_ref().unwrap();
                        g0 -= v * c0;
                        for &(q, w) in g {
                            if acc[q] == 0.0 {
                                touched.push(q);
                            }
                            acc[q] -= v * w;
                        }
                    }
                }
                touched.sort_unstable();
                touched.dedup();
                let g: Vec<(usize, f64)> = touched
                    .iter()
                    .filter_map(|&q| {
                        let w = std::mem::take(&mut acc[q]) / a;
                        (w != 0.0).then_some((q, w))
                    })
                    .collect();
                touched.clear();
                expr[k - ns] = Some((g, g0 / a));
                defines[i] = Some(k);
                progress = true;
            }
            if !progress {
                break;
            }
        }
        let inc = self.best.as_ref().map(|b| &b.0);
        let mut out = Vec::new();
        let mut dropped = 0usize;
        for def_i in defines.iter().take(m).skip(self.ctx.n_orig_rows.min(m)) {
            let Some(k) = *def_i else { continue };
            let (g, g0) = expr[k - ns].as_ref().unwrap();
            let (sl, su) = col_bounds(k);
            let lo = if sl > -INF {
                sl - g0
            } else {
                f64::NEG_INFINITY
            };
            let hi = if su < INF { su - g0 } else { f64::INFINITY };
            if g.is_empty() || (lo.is_infinite() && hi.is_infinite()) {
                continue;
            }
            if let Some(x) = inc {
                let act: f64 = g.iter().map(|&(q, w)| w * x[q]).sum();
                let tol = 1e-6 * (1.0 + act.abs());
                if act < lo - tol || act > hi + tol {
                    dropped += 1;
                    continue;
                }
            }
            out.push(RestartCut {
                g: g.clone(),
                lo,
                hi,
            });
        }
        (out, dropped)
    }

    /// `HighsMipSolver.cpp` `checkRestart` with one worker (its vote counts 1), and the
    /// bookkeeping of `checkWorkerRestartVotes`. `true`: restart now.
    fn check_tree_restart(&mut self, a: &RestartArm, tr: &mut TreeRestart) -> bool {
        let nnodes = self.nodes.max(0);
        if nnodes < tr.next_check {
            return false;
        }
        let (_, ntree) = restarts();
        let tree_weight = self.progress.0 + self.queue_pruned;
        let pruned = tree_weight;
        let eps = 1e-9;
        let curr_node_estim = tr.nodes_last_check as f64
            + (nnodes - tr.nodes_last_check) as f64 * (1.0 - tree_weight)
                / (tree_weight - tr.treeweight_last_check).max(eps);
        let (gl, gu) = self.global_box();
        let subst = self.clique_subst_mask();
        let mut ratio = 1.0 - inactive_integer_pct(a, self.ctx.is_int, &gl, &gu, &subst) / 100.0;
        ratio *= ratio;
        let upper_limit = self.eval.cutoff;
        let inc = self.best.as_ref().map_or(f64::INFINITY, |b| b.1);
        let lower_bound = self.dual_bound(inc);
        let gap_reduction = if upper_limit.is_finite() {
            (tr.upper_lim_last_check - tr.lower_bound_last_check) / (upper_limit - lower_bound)
        } else {
            1.0
        };
        let mut votes: i64 = 1;
        let huge =
            gap_reduction < 1.0 + 0.05 / ratio && curr_node_estim >= ratio * 20.0 * nnodes as f64;
        if !huge {
            votes = i64::MIN / 2;
        }
        let leaves = self.progress.1.max(0);
        let offset = leaves / 1000;
        let min_estim = (ratio * (10 + offset) as f64 * 1.5f64.powi(ntree as i32)).round() as i64;
        if tr.huge_tree_estim + votes >= min_estim {
            return true;
        }
        if huge {
            tr.next_check = nnodes + 100;
            tr.huge_tree_estim += 1;
        } else {
            tr.huge_tree_estim = 0;
            tr.treeweight_last_check = pruned;
            tr.nodes_last_check = nnodes;
            tr.upper_lim_last_check = upper_limit;
            tr.lower_bound_last_check = lower_bound;
        }
        false
    }

    fn sync_global(&mut self) {
        let lim = self.eval.cutoff - self.ctx.obj_const;
        let Some(cf) = self.conf.as_mut() else {
            return;
        };
        cf.gdom.set_upper_limit(lim);
        cf.gdom.propagate();
        let len = cf.gdom.domain_change_stack().len();
        if cf.gdom.infeasible() || len == cf.synced {
            return;
        }
        let dom = &mut self.eval.dom;
        if dom.infeasible() {
            return;
        }
        assert!(
            dom.domain_change_stack().is_empty(),
            "sync_global needs the local domain at its global baseline"
        );
        cf.synced = len;
        let mut k = 0u64;
        for j in 0..dom.col_lower.len().min(cf.gdom.col_lower.len()) {
            let (gl, gu) = (cf.gdom.col_lower[j], cf.gdom.col_upper[j]);
            if gl > dom.col_lower[j] {
                dom.change_bound(
                    DomainChange {
                        boundval: gl,
                        column: j,
                        boundtype: BoundType::Lower,
                    },
                    Reason::Unspecified,
                );
                k += 1;
            }
            if gu < dom.col_upper[j] {
                dom.change_bound(
                    DomainChange {
                        boundval: gu,
                        column: j,
                        boundtype: BoundType::Upper,
                    },
                    Reason::Unspecified,
                );
                k += 1;
            }
        }
        if k > 0 {
            assert!(
                !dom.infeasible(),
                "the global domain's bounds are consistent"
            );
            dom.commit_as_global();
            cf.global_fixings += k;
        }
    }

    /// Step 2.1: HiGHS's search starts with the root's whole cut pool (every separated
    /// cut, and the ones root cleanup dropped from the LP); with persistent cuts on,
    /// so does this one (the pool feeds the LP when a node violates a cut).
    fn seed_pool(&mut self, seed_pool: Vec<GomoryCut>) {
        if self.conf.is_some() {
            // HiGHS's search domains propagate the root's whole cut pool.
            let root: Vec<GomoryCut> = self
                .ctx
                .gmi_pool
                .iter()
                .chain(seed_pool.iter())
                .cloned()
                .collect();
            for cut in &root {
                self.propagate_pool_cut(cut);
            }
        }
        if self.cut_lp {
            for cut in self.ctx.gmi_pool.iter().cloned().chain(seed_pool) {
                if self.pool_sigs.insert(cut_signature(&cut)) {
                    self.pool.push(cut);
                }
            }
            self.seeded_pool = self.pool.len();
        }
    }

    /// Rows of the LP the search's components see (model rows, root cuts, and the
    /// search's own cut rows).
    fn lp_rows(&self) -> usize {
        self.lp.as_ref().map_or(self.ctx.m_w, |l| l.m)
    }
}

/// Search the whole tree from the driver's root working LP. `initial` is the best
/// verified point the driver already holds; `root_bound` a valid bound on the root box
/// the driver already proved (its root evaluation, node-local cuts included), with
/// `obj_const` (`-inf` for none). `None` when any LP of the search is unbounded or
/// the rows are infeasible over the global box before any search (the driver's own
/// handling then decides).
#[allow(clippy::too_many_arguments)]
pub(super) fn run<'a>(
    ctx: &'a NodeCtx<'_>,
    lim: &'a Limits,
    initial: Option<(Vec<f64>, f64)>,
    root_bound: f64,
    sub_mip: Option<SubMip<'a>>,
    dbg: Option<Debugger<'a>>,
    seed_pool: Vec<GomoryCut>,
    top_level: bool,
    cliques: Option<(
        crate::lp::highs_cutgen::clique::CliqueTable,
        Vec<f64>,
        Option<crate::lp::highs_cutgen::probing::RootProbed>,
    )>,
    mut hsep: Option<&'a mut crate::lp::highs_cutgen::bridge::RootSeparation>,
    make_sub_mip: Option<tree_par::SubMipFactory<'_>>,
    term_points: Vec<(Vec<f64>, f64)>,
) -> Option<Outcome> {
    #[cfg(test)]
    RUNS.with(|r| r.set(r.get() + 1));
    // `DISCOPT_NODEBOX_FILE` (diagnostic, top-level solve only): evaluate external node
    // boxes on environments of their own, built exactly as this search's, before the
    // search starts; the search below is untouched by it.
    if top_level {
        nodebox::harness(
            ctx,
            lim,
            initial.as_ref(),
            &seed_pool,
            hsep.as_deref_mut(),
            root_bound,
        );
    }
    let mut env = HighsEnv::new(ctx, lim, sub_mip, dbg, refcheck::RefCheck::load(ctx))?;
    env.eval.sb_budget = sb_budget_base(top_level, lim.iters_before);
    if let Some(hs) = hsep.as_deref_mut() {
        hs.begin_search();
    }
    env.hsep = hsep;
    env.root_obj = root_bound;
    // The root's `setIterationLimit(max(10000, 10 * avgrootlpiters))`, in force until
    // the first `processNodes` sets the node limit.
    let root_limit = 10_000usize.max((10.0 * env.avg_root_iters) as usize);
    env.set_iteration_limit(root_limit);
    // `mipsolver.pscostinit` after a restart: the pseudocost starts from the restarted
    // search's statistics, mapped through the driver's presolve.
    if top_level && !in_sub_mip() {
        if let Some((init, map)) = PSCOST_INIT.with(|r| r.borrow_mut().take()) {
            let map = map.unwrap_or_else(|| (0..ctx.ns).collect());
            if map.len() == ctx.ns && map.iter().all(|&o| o < init.pseudocostup.len()) {
                let minreliable = if lim.strong_branch {
                    DEFAULT_MIN_RELIABLE
                } else {
                    0
                };
                env.pc = Pseudocost::with_initialization(ctx.ns, minreliable, &init, &map);
                crate::profile::incr(crate::profile::Ctr::HighsRestartPscostCarried);
            }
        }
    }
    if top_level && !in_sub_mip() {
        env.attach_symmetry();
    }
    if let Some(rc) = env.refp.as_mut() {
        let xb = rc.x.clone();
        for cut in ctx.gmi_pool.iter() {
            rc.cut("seed-gmi", 0, cut, &xb);
        }
        for cut in seed_pool.iter() {
            rc.cut("seed-highs", 0, cut, &xb);
        }
        rc.bound("root", 0, root_bound, f64::INFINITY, "");
    }
    // `DISCOPT_MILP_CLIQUE_DOMAIN`: `mipdata_->cliquetable` and `mipdata_->implications`
    // on the local domain before the global one is cloned from it
    // (`enable_conflicts`), so both domains run `addImplications` and
    // `applyImplications`. The table is the root separation's; probing extends it
    // first (`separateImpliedBounds`' probing loop over the root LP's fractional
    // binaries), on the domain at its global baseline.
    let mut probe_infeasible = false;
    if let Some((t, x, root_probed)) = cliques {
        assert_eq!(
            t.num_cols(),
            ctx.ns,
            "the clique table must index the search's structural columns"
        );
        assert!(
            env.eval.dom.domain_change_stack().is_empty(),
            "probing needs the search's domain at its global baseline"
        );
        let feastol = env.eval.dom.feastol();
        // `separateImpliedBounds` probes the binaries the LP solution leaves
        // fractional; here, those of the final root LP.
        let cands: Vec<usize> = (0..ctx.ns.min(x.len()))
            .filter(|&j| ctx.is_int[j] && (x[j] - x[j].round()).abs() > feastol)
            .collect();
        // HiGHS probes every binary in presolve first (`HPresolve::runProbing`), at
        // its default `random_seed = 0`, once: when the root separation already ran
        // it (`DISCOPT_HIGHS_SEPA_ROOT_PROBE`), the search takes the root's
        // implications and global reductions instead of probing from scratch.
        let pp =
            root_probed
                .is_none()
                .then_some(crate::lp::highs_cutgen::probing::PresolveProbing {
                    submip: lim.submip,
                    random_seed: 0,
                    nrows: ctx.n_orig_rows.min(ctx.m_w),
                });
        let st = crate::lp::highs_cutgen::probing::probe_and_attach_with(
            &mut env.eval.dom,
            t,
            &cands,
            pp,
            root_probed,
        );
        {
            use crate::profile::{incr_by, Ctr};
            incr_by(Ctr::MilpProbeProbed, st.probed as u64);
            incr_by(Ctr::MilpProbeReductions, st.reductions as u64);
            incr_by(Ctr::MilpProbeEntries, st.new_entries.max(0) as u64);
        }
        probe_infeasible = env.eval.dom.infeasible();
    }
    // HiGHS's global orbital fixing: shrink each orbit of the full group to the
    // intersection of its bounds in the global box, before the root box is taken and
    // before the conflict machinery copies it as the global domain.
    if !probe_infeasible {
        env.global_orbital_fixing();
        probe_infeasible = env.eval.dom.infeasible();
    }
    if conflict_enabled() {
        env.enable_conflicts();
    }
    env.seed_pool(seed_pool);
    let root_id = env.dbg.as_ref().map_or(0, |d| d.root_id);
    if let Some(d) = env.dbg.as_mut() {
        d.bound = root_bound;
    }
    env.eval.term_points = term_points;
    if let Some((x, v)) = initial {
        if env.eval.terms_hold(&x) {
            // `IncumbentFound` when it improves on the last one the driver reported.
            env.accept_initial(x, v);
        } else {
            env.eval.term_points.push((x, v));
        }
    }
    // HiGHS's `objective_bound` (a sub-MIP's caller's upper limit): prune as on an
    // incumbent of that value, which this search does not hold.
    if let Some(c) = ctx.opts.objective_cutoff {
        env.eval.cutoff = env.eval.cutoff.min(ctx.tm.cutoff_for(c));
    }
    // `DISCOPT_HIGHS_LURKING_REDCOST`: the root's store, and the bounds an incumbent
    // found after the last root round (or carried as the cutoff) already reaches,
    // into the global domain before the root restart check and the queue start.
    if top_level && !in_sub_mip() {
        env.lurking = LURKING
            .with(|r| r.borrow_mut().take())
            .filter(|l| l.ns == ctx.ns && lurking_redcost_enabled());
        if env.lurking.is_some() && !probe_infeasible {
            let k = env.propagate_lurking();
            lurk_count(2, k);
            if k > 0 && env.conf.is_some() {
                env.eval.dom.backtrack_to_global();
                env.sync_global();
            }
            probe_infeasible = env.global_infeasible();
        }
    }
    // The clique table's substitutions at the top-level search start (diagnostic,
    // `HighsCliqueSubstAtSearchStart`, summed over a solve's restarted searches).
    if top_level && !in_sub_mip() {
        lurk_count(
            5,
            env.eval
                .dom
                .clique_table()
                .map_or(0, |t| t.substitutions().len()),
        );
    }
    // `DISCOPT_HIGHS_RESTART`: armed by the driver for the top-level search only.
    let arm = (top_level && !in_sub_mip() && restart_enabled())
        .then(|| RESTART_ARM.with(|r| r.borrow_mut().take()))
        .flatten()
        .filter(|a| a.ns == ctx.ns && a.base_l.len() == ctx.ns);
    let mut restart_root = false;
    if let Some(a) = arm.as_ref() {
        // `evaluateRootNode`: after the root's fixings, restart when at least 2.5 % of
        // the integer columns are inactive, or any are on the first restart.
        let (gl, gu) = env.global_box();
        let subst = env.clique_subst_mask();
        let pct = inactive_integer_pct(a, ctx.is_int, &gl, &gu, &subst);
        let (nr, nt) = restarts();
        if !probe_infeasible && (pct >= 2.5 || (pct > 0.0 && nr + nt == 0)) {
            restart_root = true;
        }
    }
    // Probing proved the global box holds no (improving) point: the queue starts
    // empty, as when conflict propagation empties the global domain.
    if !probe_infeasible {
        let (slot, _) = env
            .q
            .emplace_node(Vec::new(), Vec::new(), root_bound, root_bound, 1);
        env.q.set_ident(
            slot,
            NodeIdent {
                id: root_id,
                parent: None,
                branch: None,
            },
        );
        // The shadow tree's root box is the global box after probing: generators
        // that do not map it onto itself are marked broken.
        env.symmetrize_root_box();
        if let Some(sh) = env.shadow.as_mut() {
            sh.tree.insert(root_id, (None, None));
            let ns = ctx.ns;
            sh.root_lo = env.eval.dom.col_lower[..ns].to_vec();
            sh.root_hi = env.eval.dom.col_upper[..ns].to_vec();
            if let Some(orb) = sh.orb.as_ref() {
                sh.broken = orb.broken(&sh.root_lo, &sh.root_hi);
                crate::profile::incr_by(
                    crate::profile::Ctr::MilpSymOrbBrokenCols,
                    sh.broken.iter().filter(|&&b| b).count() as u64,
                );
            }
        }
    }
    let mut search = Search {
        count_tree_weight: true,
        next_id: root_id + 1,
        ..Default::default()
    };
    let mut ml = MainLoop::default();
    let mut root = true;
    let mut tr = TreeRestart {
        next_check: 0,
        nodes_last_check: 0,
        treeweight_last_check: 0.0,
        upper_lim_last_check: env.eval.cutoff,
        lower_bound_last_check: env.dual_bound(f64::INFINITY),
        huge_tree_estim: 0,
    };
    let mut restart = restart_root;
    // #2868: `DISCOPT_MILP_THREADS`; the parallel phase's end, once the search forked.
    let forkable = top_level && !in_sub_mip() && tree_par::eligible(&env);
    let mut par: Option<tree_par::End> = None;
    while !restart && !env.queue_is_empty() {
        env.age_conflicts();
        let stop = ml.round(&mut env, &mut search, root, NO_NODE_LIMIT);
        if env.global_infeasible() {
            // Conflict propagation emptied the global domain: every conflict is
            // valid for each improving point, so no open node holds one.
            env.q.clear();
            break;
        }
        // An unbounded LP anywhere: no bound from this search is a certificate.
        // Hand the problem back to the driver (its batched search decides
        // Unbounded), as for an unbounded root.
        if env.eval.unbounded_seen {
            return None;
        }
        root = false;
        if stop {
            break;
        }
        if let Some(a) = arm.as_ref() {
            if !env.queue_is_empty() && env.check_tree_restart(a, &mut tr) {
                restart = true;
            }
        }
        if forkable && !restart && tree_par::due(&env) {
            let end = tree_par::run(&mut env, &mut search, &mut ml, make_sub_mip);
            if end.unbounded {
                return None;
            }
            par = Some(end);
            break;
        }
    }
    if restart {
        let (gl, gu) = env.global_box();
        // Counted into the profile by the driver once the solve ends (each restarted
        // search's `begin_solve` resets the counters).
        count_restart(restart_root);
        let (cuts, dropped) = env.lp_cut_rows();
        // `performRestart`: `HighsPseudocostInitialization pscostinit(getPseudoCost(),
        // mip_pscost_minreliable, postSolveStack)`.
        let pscost = PseudocostInitialization::new(&env.pc, DEFAULT_MIN_RELIABLE);
        RESTART_REQ.with(|r| {
            *r.borrow_mut() = Some(RestartRequest {
                gl,
                gu,
                cuts,
                dropped,
                subst: env.clique_subst_rows(),
                root: restart_root,
                pscost,
            })
        });
        env.stop = Some(Stop::Restart);
    }
    let inc = env.best.as_ref().map_or(f64::INFINITY, |b| b.1);
    let bound = match par.as_ref() {
        Some(e) => inc.min(e.lower),
        None => env.dual_bound(inc),
    };
    if let Some(rc) = env.refp.as_ref() {
        rc.summary(bound);
    }
    if let Some(d) = env.dbg.as_mut() {
        d.bound = d.bound.max(bound);
    }
    // The root the driver selected and the search closed without evaluating (already
    // within the gap): its `AfterProcess` is still owed.
    if env.dbg.as_ref().is_some_and(|d| d.open.contains(&root_id)) {
        env.node_closed(root_id, NodeFate::Pruned);
    }
    env.fire(MilpCheckpoint::Terminated, None, None, None, None);
    if !in_sub_mip() {
        use crate::profile::{incr_by, Ctr};
        incr_by(Ctr::HighsTopLpIters, env.eval.lp_iters.max(0) as u64);
        incr_by(Ctr::HighsTopSbIters, env.eval.sb_iters.max(0) as u64);
        incr_by(Ctr::HighsTopNodes, env.nodes as u64);
    }
    #[cfg(test)]
    SB_ITERS.with(|c| c.set(c.get() + env.eval.sb_iters));
    if top_level && !in_sub_mip() {
        // `mipdata_`'s totals carry into a restarted run (#2454); zeroed by
        // [`reset_restarts`] when the next top-level solve starts.
        let (lp, sb) = (lim.iters_before + env.eval.lp_iters, env.eval.sb_iters);
        RUN_ITERS.with(|c| {
            let (a, b) = c.get();
            c.set((a + lp, b + sb));
        });
    }
    Some(Outcome {
        best: env.best.clone(),
        bound,
        complete: env.stop.is_none()
            && par
                .as_ref()
                .map_or(env.q.is_empty() || env.gap_stop, |e| e.closed),
        unresolved: par.as_ref().map_or(env.eval.unresolved_floor, |e| e.floor) < inc,
        stop: env.stop,
        nodes: env.nodes,
        lp_iters: env.eval.lp_iters,
        sb_iters: env.eval.sb_iters,
        commits: env.commits,
        branched: env.branched,
        heuristic_hits: env.heuristic_hits,
        sep_calls: env.sep_calls,
        sep_lifts: env.sep_lifts,
        sub_mip_hits: env.sub_mip_hits,
        bound_hook_calls: env.bound_hook_calls,
        bound_hook_raised: env.bound_hook_raised,
        cut_rows_added: env.cut_rows_added,
        cut_rows_deleted: env.cut_rows_deleted,
        cut_epochs: env.lp.as_ref().map_or(0, |l| l.epochs),
        seeded_pool: env.seeded_pool,
        eval: env.eval.stats.clone(),
        conflicts: env
            .conf
            .as_ref()
            .map_or((0, 0, 0), |c| (c.added, c.proof_added, c.global_fixings)),
        conflict_cuts: env
            .conf
            .as_ref()
            .map_or((0, 0), |c| (c.conflict_cuts, c.pool_cuts)),
    })
}

#[cfg(test)]
mod proof_tests {
    use super::*;

    /// HiGHS `storeDualInfProof` skips a row whose ray weight needs its infinite side
    /// instead of giving up on the proof. Working form `A [x; s] = b`, `x in [0,1]^2`:
    /// row 0 `x0 + x1 - s0 = 0`, `s0 >= 3` (the infeasible row); row 1 `x0 - s1 = 0`,
    /// `s1 <= 5` (a row with only an upper side). The ray `y = (1, 0.5)` gives row 1's
    /// slack the weight `-0.5`, which needs `s1`'s missing lower side. Before the fix
    /// the whole proof was `None`; now row 1 is left out and the proof is row 0,
    /// `-(x0 + x1) <= -3`, which separates the box. Soundness: every point satisfying
    /// the rows (structurals sampled in `[-6, 6]^2`, far past their box, since the
    /// proof must not rely on them) satisfies the proof.
    #[test]
    fn proof_row_drops_a_row_whose_needed_side_is_infinite() {
        let (m, n, ns) = (2, 4, 2);
        // columns x0 x1 s0 s1
        let a = [1.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0, -1.0];
        let csc = SparseCols::from_dense(&a, m, n);
        let b = [0.0, 0.0];
        let l = [0.0, 0.0, 3.0, -INF];
        let u = [1.0, 1.0, INF, 5.0];
        let (inds, vals, rhs) =
            proof_row_from_dual(&csc, m, n, ns, &b, &l, &u, vec![1.0, 0.5], None).expect("a proof");
        // The proof row is violated by every point of the structural box.
        let max_act = inds
            .iter()
            .zip(&vals)
            .map(|(&j, &v)| if v > 0.0 { v * u[j] } else { v * l[j] })
            .sum::<f64>();
        let min_act = inds
            .iter()
            .zip(&vals)
            .map(|(&j, &v)| if v > 0.0 { v * l[j] } else { v * u[j] })
            .sum::<f64>();
        assert!(max_act >= min_act);
        assert!(
            min_act > rhs,
            "proof {vals:?} <= {rhs} does not separate the box"
        );
        let mut checked = 0;
        for i0 in -24..=24 {
            for i1 in -24..=24 {
                let x = [i0 as f64 * 0.25, i1 as f64 * 0.25];
                let s0 = x[0] + x[1];
                let s1 = x[0];
                if s0 < l[2] || s1 > u[3] {
                    continue;
                }
                let act: f64 = inds.iter().zip(&vals).map(|(&j, &v)| v * x[j]).sum();
                assert!(act <= rhs + 1e-12, "row-feasible {x:?} violates the proof");
                checked += 1;
            }
        }
        assert!(checked > 100, "only {checked} row-feasible points checked");
    }

    /// HiGHS `computeDualProof` (`addBoundExceedingConflict`): any row multipliers `y`
    /// aggregated with the objective row `c·x <= upper` give a row that every feasible
    /// point with objective at most `upper` satisfies. Working form `A [x; s] = b`,
    /// `x in {0..3}^3`: row 0 `x0 + x1 + x2 - s0 = 0`, `s0 >= 2`; row 1 `x0 - x1 - s1 =
    /// 0`, `s1 <= 1`; cost `(-3, -2, -4)` on `x` and `0.5` on `s1` (a slack with a
    /// cost), negative limits so the objective row binds.
    /// Over a grid of multipliers and limits, every proof holds at every feasible
    /// integer point within the limit, and some proof cuts off a box point.
    #[test]
    fn bound_proof_row_is_valid_for_every_improving_point() {
        let (m, n, ns) = (2, 5, 3);
        // columns x0 x1 x2 s0 s1
        let a = [
            1.0, 1.0, 1.0, -1.0, 0.0, //
            1.0, -1.0, 0.0, 0.0, -1.0,
        ];
        let csc = SparseCols::from_dense(&a, m, n);
        let b = [0.0, 0.0];
        let l = [0.0, 0.0, 0.0, 2.0, -INF];
        let u = [3.0, 3.0, 3.0, INF, 1.0];
        let c = [-3.0, -2.0, -4.0, 0.0, 0.5];
        let (mut checked, mut cutting) = (0, 0);
        for y0 in [-1.0, 0.0, 1.5, 3.0] {
            for y1 in [-2.0, 0.0, 0.5, 1.0] {
                for upper in [-4.0, -10.0, -16.0] {
                    let Some((inds, vals, rhs)) = proof_row_from_dual(
                        &csc,
                        m,
                        n,
                        ns,
                        &b,
                        &l,
                        &u,
                        vec![y0, y1],
                        Some((&c, upper)),
                    ) else {
                        continue;
                    };
                    let mut cuts = false;
                    for p in 0..64 {
                        let x = [(p % 4) as f64, ((p / 4) % 4) as f64, (p / 16) as f64];
                        let act: f64 = inds.iter().zip(&vals).map(|(&j, &v)| v * x[j]).sum();
                        let (s0, s1) = (x[0] + x[1] + x[2], x[0] - x[1]);
                        let obj = -3.0 * x[0] - 2.0 * x[1] - 4.0 * x[2] + 0.5 * s1;
                        if s0 >= l[3] && s1 <= u[4] && obj <= upper {
                            assert!(
                                act <= rhs + 1e-9,
                                "y=({y0},{y1}) upper={upper}: improving {x:?} violates the proof"
                            );
                            checked += 1;
                        } else if act > rhs + 1e-9 {
                            cuts = true;
                        }
                    }
                    cutting += cuts as usize;
                }
            }
        }
        assert!(checked > 50, "only {checked} improving points checked");
        assert!(cutting > 0, "no proof cut off any box point");
    }
}

#[cfg(test)]
mod ageing_tests {
    use super::*;

    fn row(i: usize, age: u32) -> CutLpRow {
        CutLpRow {
            row: i,
            col: 10 + i,
            age,
            cut: GomoryCut {
                coeffs: vec![1.0],
                rhs: 0.0,
            },
            relaxed: false,
        }
    }

    /// HiGHS `performAging`: per-node ageing advances only rows already ageing whose
    /// slack is basic; a nonbasic row with a nonzero dual is reset, one with a zero
    /// dual keeps its age; separation epochs age every basic row and make deletion
    /// due every 5th epoch at `min(epochs, 10)`.
    #[test]
    fn search_lp_rows_age_as_highs_performaging() {
        // rows: 0 basic fresh, 1 basic ageing, 2 nonbasic binding, 3 nonbasic dual 0.
        let mut rows = vec![row(0, 0), row(1, 3), row(2, 7), row(3, 4)];
        let basic = |c: usize| c == 10 || c == 11;
        let y = [0.0, 0.0, -2.0, 0.0];
        let mut epochs = 0u32;

        assert_eq!(
            highs_age_rows(&mut rows, basic, &y, false, &mut epochs),
            None
        );
        let ages: Vec<u32> = rows.iter().map(|r| r.age).collect();
        assert_eq!(ages, vec![0, 4, 0, 4]);
        assert_eq!(epochs, 0);

        let mut due = Vec::new();
        for _ in 0..10 {
            due.push(highs_age_rows(&mut rows, basic, &y, true, &mut epochs));
        }
        assert_eq!(epochs, 10);
        let expect: Vec<Option<u32>> = (1..=10u32)
            .map(|e| (e % 5 == 0).then_some(e.min(CUT_LP_AGE_LIMIT)))
            .collect();
        assert_eq!(due, expect);
        let ages: Vec<u32> = rows.iter().map(|r| r.age).collect();
        assert_eq!(ages, vec![10, 14, 0, 4]);
    }
}

/// `DISCOPT_MILP_SYM_ROOT_SYMMETRIZE` (default ON, `=0` opts out, garbage refused):
/// [`HighsEnv::symmetrize_root_box`]. Bound-changing (it lets orbital reduction use
/// generators roundoff used to drop); measured in `docs/dev/highs-parity-plan.md`.
fn sym_root_symmetrize_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_MILP_SYM_ROOT_SYMMETRIZE") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" | "on" | "true" => true,
            "0" | "off" | "false" => false,
            other => panic!("DISCOPT_MILP_SYM_ROOT_SYMMETRIZE={other:?} is not 1 or 0"),
        },
    })
}

#[cfg(test)]
mod bundle_2674_tests {
    use super::*;

    /// #2674: the HiGHS search components of the graduated bundle default ON (an
    /// unset variable), each with its `=0` opt-out still parsed.
    #[test]
    fn highs_search_bundle_defaults_on_2674() {
        let gates: [(&str, fn() -> bool); 4] = [
            ("DISCOPT_HIGHS_LP_OBJ_BOUND", lp_obj_bound_enabled),
            ("DISCOPT_HIGHS_SEARCH_SEPA", search_sepa_enabled),
            ("DISCOPT_HIGHS_NODE_BASIS", node_basis_enabled),
            ("DISCOPT_HIGHS_SYM_SB_CHILDREN", sym_sb_children_enabled),
        ];
        let mut checked = 0;
        for (name, gate) in gates {
            if std::env::var_os(name).is_none() {
                assert!(gate(), "{name} must default ON");
                checked += 1;
            }
        }
        // CI and a plain `cargo test` set none of them.
        assert!(checked > 0, "every gate was overridden by the environment");
    }
}

#[cfg(test)]
mod sb_commit_symmetry_tests {
    use super::*;
    use crate::lp::highs_cutgen::domain::DomainModel;
    use crate::lp::highs_cutgen::sym_orbital::OrbitalReduction;

    /// Columns 0 and 1 are interchangeable; the node branched on column 2, then strong
    /// branching committed it to `x0 >= 1`. In a later probe (`x3 <= 0`) `x1` must stay
    /// free: `x0 = 1, x1 = 0` is a point of that child, and its mirror image was
    /// closed with the other side of `x0`.
    #[test]
    fn a_committed_branching_leaves_the_stabilizer() {
        let ns = 4;
        let rows = vec![(vec![0usize, 1, 2, 3], vec![1.0; 4])];
        let model = std::sync::Arc::new(DomainModel::from_rows(
            ns,
            &rows,
            vec![-INF],
            vec![4.0],
            vec![true; ns],
        ));
        let (lo, hi) = (vec![0.0; ns], vec![1.0; ns]);
        let probe = |commit: bool| {
            let orb = OrbitalReduction::new(&[vec![1, 0, 2, 3]], ns, &[0.0; 4]);
            let mut sh = SymShadow {
                lex: None,
                broken: orb.broken(&lo, &hi),
                orb: Some(orb),
                otl: None,
                tree: std::collections::HashMap::new(),
                root_lo: lo.clone(),
                root_hi: hi.clone(),
                path: vec![(2, true, 0.0)],
                order: vec![2],
                out: Vec::new(),
            };
            let dlo = [1.0, 0.0, 0.0, 0.0];
            let dhi = [1.0, 1.0, 0.0, 0.0];
            let mut dom = Domain::new(model.clone(), &dlo, &dhi, 1e-6, 1e-9);
            if commit {
                sh.commit(0, false, 1.0);
                assert_eq!((sh.path.len(), sh.order.as_slice()), (2, &[2, 0][..]));
            }
            sh.reduce_child(&mut dom, ns, 3, true, 0.0);
            assert!(!dom.infeasible());
            dom.col_lower[1]
        };
        // The control shows the probe fires: without the commit on the path, orbital
        // fixing copies x0's bound to x1.
        assert_eq!(probe(false), 1.0);
        assert_eq!(probe(true), 0.0);
    }
}

#[cfg(test)]
mod restart_subst_2853_tests {
    use super::*;

    /// Rows over `x0..x5` with one slack each (columns 6..11):
    /// `x0 - x1 = 0`, `2 x1 + 2 x2 = 2`, `x3 - x4 <= 0` (open slack), `x3 + x4 + x5 = 1`,
    /// `x4 + x5 - t = 0` with `t = 1` (a restart's carried row).
    fn model() -> (SparseCols, Vec<f64>, Vec<f64>, Vec<f64>) {
        let rows: [&[(usize, f64)]; 5] = [
            &[(0, 1.0), (1, -1.0), (6, 1.0)],
            &[(1, 2.0), (2, 2.0), (7, 1.0)],
            &[(3, 1.0), (4, -1.0), (8, 1.0)],
            &[(3, 1.0), (4, 1.0), (5, 1.0), (9, 1.0)],
            &[(4, 1.0), (5, 1.0), (10, -1.0)],
        ];
        let n = 11;
        let (mut cp, mut ri, mut rv) = (vec![0], Vec::new(), Vec::new());
        for j in 0..n {
            for (i, r) in rows.iter().enumerate() {
                for &(k, v) in r.iter().filter(|e| e.0 == j) {
                    debug_assert_eq!(k, j);
                    ri.push(i);
                    rv.push(v);
                }
            }
            cp.push(ri.len());
        }
        let mut l = vec![0.0; n];
        let mut u = vec![1.0; 6];
        u.extend([0.0, 0.0, INF, 0.0, 1.0]);
        l[10] = 1.0;
        let b = vec![0.0, 2.0, 0.0, 1.0, 0.0];
        (SparseCols::from_csc(cp, ri, rv), b, l, u)
    }

    #[test]
    fn pair_equations_reads_the_models_equations_and_composes_them() {
        let (csc, b, l, u) = model();
        let mut eq = PairEquations::from_rows(&csc, 5, 6, &b, &l, &u);
        assert!(eq.implies(0, 1, false) && !eq.implies(0, 1, true));
        assert!(eq.implies(1, 2, true) && !eq.implies(1, 2, false));
        // Through x1: the table may pick another representative after a restart.
        assert!(eq.implies(0, 2, true) && eq.implies(2, 0, true));
        // An inequality, and a row of three columns, are no substitution.
        assert!(!eq.implies(3, 4, false) && !eq.implies(3, 4, true));
        assert!(!eq.implies(3, 5, false) && !eq.implies(3, 5, true));
        assert!(eq.implies(4, 5, true));
        // Rows past `m` (cut rows) are not read.
        let mut eq = PairEquations::from_rows(&csc, 4, 6, &b, &l, &u);
        assert!(!eq.implies(4, 5, true));
    }

    /// Path halving keeps each column's parity: a chain of complements `x_j = 1 - x_{j+1}`.
    #[test]
    fn pair_equations_keeps_parity_over_a_long_chain() {
        let n = 41;
        let mut eq = PairEquations {
            parent: (0..n).collect(),
            flip: vec![false; n],
        };
        for j in 0..n - 1 {
            eq.link(j, j + 1, true);
        }
        for a in 0..n {
            for b in 0..n {
                assert!(eq.implies(a, b, (a + b) % 2 == 1), "{a} {b}");
                assert!(!eq.implies(a, b, (a + b) % 2 == 0), "{a} {b}");
            }
        }
    }

    /// A substitution counts toward a restart once: not again when the searched model
    /// already holds it, so a restart that fixed nothing does not earn another.
    #[test]
    fn a_substitution_the_model_holds_earns_no_restart() {
        let a = RestartArm {
            ns: 6,
            base_l: vec![0.0; 6],
            base_u: vec![1.0; 6],
        };
        let (gl, mut gu) = (vec![0.0; 6], vec![1.0; 6]);
        let int = [true; 6];
        let mut sub = vec![SubstState::Free; 6];
        sub[0] = SubstState::New;
        let pct = inactive_integer_pct(&a, &int, &gl, &gu, &sub);
        assert!((pct - 100.0 / 6.0).abs() < 1e-12, "{pct}");
        sub[0] = SubstState::InModel;
        assert_eq!(inactive_integer_pct(&a, &int, &gl, &gu, &sub), 0.0);
        // New fixings still count, over the columns that are left.
        gu[3] = 0.0;
        let pct = inactive_integer_pct(&a, &int, &gl, &gu, &sub);
        assert!((pct - 20.0).abs() < 1e-12, "{pct}");
    }
}

#[cfg(test)]
mod sepa_backoff_2895 {
    use super::SepaBackoff;

    /// Calls run over `nodes` nodes when each closes `closed` of a gap of 10.
    fn calls(b: &mut SepaBackoff, nodes: usize, closed: f64) -> usize {
        let mut ran = 0;
        for _ in 0..nodes {
            if b.due() {
                ran += 1;
                b.record(5.0, 5.0 + 10.0 * closed, 15.0);
            }
        }
        ran
    }

    #[test]
    fn a_paying_separation_runs_at_every_node() {
        let mut b = SepaBackoff::new(true);
        assert_eq!(calls(&mut b, 500, 0.6), 500);
    }

    #[test]
    fn an_idle_separation_thins_out_and_comes_back() {
        let mut b = SepaBackoff::new(true);
        let ran = calls(&mut b, 2000, 0.05);
        assert!(ran < 60, "{ran} of 2000 calls ran");
        // Calls that close the gap again restore every node.
        calls(&mut b, 1000, 1.0);
        assert_eq!(calls(&mut b, 100, 1.0), 100);
    }

    #[test]
    fn no_cutoff_and_the_opt_out_change_nothing() {
        let mut b = SepaBackoff::new(true);
        for _ in 0..200 {
            assert!(b.due());
            b.record(5.0, 5.0, 1e20);
        }
        let mut off = SepaBackoff::new(false);
        assert_eq!(calls(&mut off, 500, 0.0), 500);
    }
}
