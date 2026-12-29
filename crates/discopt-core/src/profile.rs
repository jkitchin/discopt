//! Env-gated phase/pivot profiling for the MILP driver and simplex.
//!
//! A permanent, near-zero-overhead instrumentation facility for engine
//! performance work (issue #332). When `DISCOPT_PROFILE` is **unset**, every hook
//! is a single relaxed atomic-bool load plus a no-op (the timers never call
//! `Instant::now`, the counters never touch their atomics) — so the production
//! hot path is unaffected. When it is set, [`init_from_env`] flips a global flag
//! and the hooks accumulate per-phase wall time and per-category pivot counts that
//! [`dump`] prints (and resets) at the end of a solve.
//!
//! Thread-safe (relaxed atomics) so the rayon-parallel node loop is safe to
//! instrument. Call [`init_from_env`] once at the start of a solve, [`reset`] to
//! clear between solves, and [`dump`] to print.
#![allow(missing_docs)]

use crate::clock::Instant;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Enable profiling iff `DISCOPT_PROFILE` is set to something other than an
/// off-word (`0`, `false`, `no`, or empty). Cheap to call repeatedly.
///
/// This used to arm on mere *presence*, which made `DISCOPT_PROFILE=0` turn
/// profiling **on** — the opposite of what it reads as, and the opposite of the
/// convention every other discopt env flag follows (`DISCOPT_MILP_ROOT_CUTS`,
/// `DISCOPT_OBJ_INTEGRALITY`, …). That is not a cosmetic inconsistency: the
/// instrument adds an `Instant::now()` per phase and an atomic increment per
/// counter, so a timing panel that defensively exported `DISCOPT_PROFILE=0`
/// measured the instrument along with the solver, and its numbers were not the
/// numbers it reported (CLAUDE.md §9). Caught doing exactly that to a root-cut
/// graduation panel on 2026-09-05.
///
/// In a **test** build this yields to an explicit [`set_enabled(true)`] override
/// (see [`TEST_OVERRIDE`]). Every MILP solve calls this on entry, and `cargo test`
/// runs the suite on a thread pool, so without that yield a driver test on a
/// sibling thread disarms a counter-based probe mid-measurement and it reads 0 —
/// the CLAUDE.md §6 failure mode of an instrument that silently measures nothing.
/// `TEST_LOCK` cannot cover this: the clobbering test never touches the profile
/// API, it just runs a solve.
pub fn init_from_env() {
    #[cfg(test)]
    if TEST_OVERRIDE.load(Ordering::Relaxed) {
        return;
    }
    ENABLED.store(env_arms_profiling(), Ordering::Relaxed);
}

/// Whether `DISCOPT_PROFILE`'s current value means "on". Unset is off; set to an
/// off-word is off; anything else (`1`, `true`, `yes`, a stray value) is on, so
/// the historical `DISCOPT_PROFILE=1` keeps working unchanged.
fn env_arms_profiling() -> bool {
    match std::env::var("DISCOPT_PROFILE") {
        Err(_) => false, // unset, or not valid UTF-8 -- treat as off
        Ok(v) => arms_profiling(&v),
    }
}

/// The parse of a set `DISCOPT_PROFILE` value, kept pure so a test can check the
/// value table without writing the process-wide variable (see
/// `no_lib_test_writes_discopt_profile` for why a test must never do that).
fn arms_profiling(value: &str) -> bool {
    !matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "" | "0" | "false" | "no"
    )
}

/// The profiling side of entering a MILP solve: arm from the environment, then
/// clear the per-run counters so the numbers belong to this solve.
///
/// Both halves yield to [`TEST_OVERRIDE`]. The reset half matters as much as the
/// arm half: `cargo test` runs the suite on a thread pool and *every* MILP solve
/// passes through here, so a sibling test that merely calls the driver used to
/// zero the counters of a test that had already armed them and started measuring —
/// which reads as "this path never executed" rather than as interference
/// (CLAUDE.md §6). A test that owns the measurement calls [`reset`] itself; that
/// entry point stays unconditional.
pub fn begin_solve() {
    init_from_env();
    #[cfg(test)]
    if TEST_OVERRIDE.load(Ordering::Relaxed) {
        return;
    }
    reset();
}

/// Whether profiling is currently active.
///
/// Under a [`set_enabled(true)`] test override this is **thread-scoped**: only the
/// thread that raised the override sees profiling as on. `TEST_OVERRIDE` alone was
/// not enough. It stops a sibling test from *disarming* the owner's measurement,
/// but the owner leaves `ENABLED` globally true, so every concurrent solve on the
/// pool kept incrementing the same global counters — the owner then read its own
/// events plus theirs. That is not a hypothetical: CI's
/// `root_cut_rounds_reoptimize_warm_instead_of_cold_solving` asked for
/// `cut_rounds = 12` and read `RootCutRounds = 20`, i.e. 8 rounds belonging to
/// other tests, and failed on the derived `warm_reopt == rounds - 1` identity.
/// An instrument that over-counts is as broken as one that counts nothing.
///
/// The scope this buys is the *owning thread*, so a counter incremented on a rayon
/// worker inside the measured solve is not visible to the owner. No counter test
/// reads one: every reader measures either a direct simplex/separator call or the
/// driver's root loop, all of which run on the caller's thread. A test that ever
/// does want a worker-thread counter will read 0, which its
/// `assert!(n >= …)` floor must catch loudly rather than pass vacuously.
#[inline(always)]
pub fn enabled() -> bool {
    #[cfg(test)]
    if TEST_OVERRIDE.load(Ordering::Relaxed) {
        return TEST_OWNS_MEASUREMENT.with(|owns| owns.get());
    }
    ENABLED.load(Ordering::Relaxed)
}

macro_rules! timed_phases {
    ($($name:ident),* $(,)?) => {
        #[derive(Clone, Copy)]
        pub enum Phase { $($name),* }
        const NP: usize = { let mut c = 0; $( let _ = stringify!($name); c += 1; )* c };
        static PNAMES: &[&str] = &[$(stringify!($name)),*];
        static PCOUNT: [AtomicU64; NP] = [$( { let _ = stringify!($name); AtomicU64::new(0) }),*];
        static PNANOS: [AtomicU64; NP] = [$( { let _ = stringify!($name); AtomicU64::new(0) }),*];
    };
}

macro_rules! counters {
    ($($name:ident),* $(,)?) => {
        #[derive(Clone, Copy)]
        pub enum Ctr { $($name),* }
        const NC: usize = { let mut c = 0; $( let _ = stringify!($name); c += 1; )* c };
        static CNAMES: &[&str] = &[$(stringify!($name)),*];
        static CVALS: [AtomicU64; NC] = [$( { let _ = stringify!($name); AtomicU64::new(0) }),*];
        /// Monotonic totals. [`dump`] zeroes `CVALS` (it is a "print since last
        /// dump" view) and is called from per-solve binding sites, so a caller
        /// measuring a whole run cannot read `CVALS` — on the Python spatial path
        /// every node LP wipes them. These accumulate in parallel and are cleared
        /// only by an explicit [`reset`].
        static CTOTALS: [AtomicU64; NC] = [$( { let _ = stringify!($name); AtomicU64::new(0) }),*];
    };
}

// Coarse MILP-driver phases and fine simplex-internal phases.
timed_phases!(
    RootCutLoop,
    RootSolve,
    SepCover,
    // #2107: the aggregated c-MIR separator in the root cut loop.
    SepCmir,
    SepGomory,
    // #2674: the HiGHS separation round's separators, inside `SepCmir`.
    SepHsClique,
    SepHsTableau,
    SepHsPath,
    SepHsModk,
    Augment,
    DiveRepair,
    // D2 sub-MIP heuristic (`DISCOPT_MILP_SUBMIP`).
    SubMip,
    // D2 W2 randomized rounding (`DISCOPT_MILP_RAND_ROUND`).
    RandRound,
    // Pre-root trivial points + feasibility jump (`bnb::feas_jump`).
    PreRootHeur,
    // HiGHS central rounding at the root (`bnb::milp_driver::try_central_rounding`).
    CentralRounding,
    // The MILP presolve (`milp_presolve::presolve_opts`), top level and sub-MIPs.
    MilpPresolve,
    // W1 (D2 plan): the node-GMI step's parts.
    NodeGmiScan,
    NodeGmiAugment,
    NodeGmiLp,
    NodeGmiNs,
    NodeGmiSep,
    NodeLpSolve,
    StrongBranch,
    SearchLoop,
    // Bound-reduction phases (cert:T0.3): FBBT/constraint-propagation at the
    // node (`Fbbt`) and at the root presolve (`NodeReduce`).
    Fbbt,
    NodeReduce,
    PriceBtran,
    PriceSweep,
    // Pivot-row reduced-cost update of the primal incremental pricing (engine step 2).
    PivotRowPrice,
    AlphaFtran,
    FtUpdate,
    Refactorize,
    // Warm dual-simplex node-LP phases (THRU-5): split the pure-LP node re-solve
    // (`solve_lp_warm_csc`) into the one-time basis factorize + dual-feasibility
    // verify (`DualPrepare`), the exact basic-value / reduced-cost recompute the
    // loop seeds and periodically refreshes from (`DualRecompute`), and the dual
    // pivot loop itself (`DualPivotLoop`). Instrumentation only; the existing
    // simplex phases above cover the cold/primal path but not this warm dual one,
    // which is the dominant per-node cost on the pure-LP node-bound path.
    DualPrepare,
    DualRecompute,
    DualPivotLoop,
    // Sections of one dual pivot (`run_dual`), for the S3 root-LP breakdown: leaving
    // row choice, the row btran, PRICE, the bound-flipping ratio test, the column
    // ftran, the reduced-cost / x_B / Devex updates, the LU update, refactorizations,
    // and the exact x_B / d refreshes (periodic and after each refactor).
    DualChuzr,
    DualBtran,
    // `DISCOPT_LP_DUAL_DSE_EXACT_START`: the initial exact DSE weights (m BTRANs).
    DualDseExactWeights,
    // The dual loop's steepest-edge weight update (its FTRAN of rho and the weights), and
    // the work after the last pivot: exact basic values and reduced costs, the clean-up on
    // the true costs, the exported duals. Both were inside `DualPivotLoop` alone.
    DualDseUpdate,
    DualFinish,
    DualPrice,
    DualRatio,
    // #2225: the exact open-column Farkas check (`farkas_exact::farkas_exact_open`).
    FarkasExactOpen,
    FarkasExactSolve,
    FarkasExactReduced,
    FarkasExactFinal,
    // #2720: the fraction-free solve's back-substitution, and its basis solves.
    FarkasFfBacksub,
    FarkasFfBasisSolve,
    // #2720: exact attempts on the reference route because a work sink is metering.
    FarkasExactMetered,
    DualFtran,
    DualUpdate,
    DualLuUpdate,
    DualRefactor,
    DualRefresh,
    // #1008: the two halves of a SPARSE basis refactorization. `LuSymbolic` is
    // `SparseLuSymbolic::analyze` (AMD on the AᵀA pattern — a fill-reducing
    // ordering recomputed from scratch on every refactorization even though an
    // LP basis changes by one column per pivot); `LuNumeric` is `SparseLu::factor`
    // (the actual elimination). "Refactorization is 59.5% of wall" does not say
    // which half, and the two have completely different fixes.
    // #1066: reduced-cost (objective) fixing at a node. It runs *outside* the
    // `NodeLpSolve` timer, so a per-node cost hidden here reads as "unaccounted"
    // wall in every previous phase split. Measured because the pass used to
    // rebuild the node basis' sparse LU from scratch purely to recover duals the
    // solve had already returned.
    RedCostFix,
    LuSymbolic,
    LuNumeric,
    // The two halves of an `HFactor` refactorization inside `LuNumeric`: buffer
    // setup (`HFactor::setup`, sized from the matrix) and the build proper.
    LuHfSetup,
    LuHfBuild,
);

// Pivot categorization for the cold-primal simplex (degeneracy analysis).
counters!(
    // #1060 continuous-repair dive schedule. `DiveOffRoot` counts dives run away
    // from the root (the no-incumbent schedule; always 0 at the default stride 0),
    // `DiveOffRootHits` how many of those returned a repaired incumbent. The pair
    // is the audit: a schedule that fires and never repairs is pure overhead and
    // must not graduate, and without a counter that case reads exactly like a
    // schedule that never fired (CLAUDE.md §6).
    DiveOffRoot,
    DiveOffRootHits,
    // #1236 dive outcome funnel. `DiveRuns` counts every `try_dive_repair` call
    // (root and scheduled alike), `DiveSteps` the integer fixes those calls made,
    // and the three terminal counters say how each run ENDED:
    // `DiveHitIntegral` (every integer integral -> an incumbent candidate),
    // `DiveAbandonedInfeasible` (both roundings of the picked integer made the LP
    // infeasible) and `DiveExhaustedSteps` (the step budget ran out with integers
    // still fractional). `DiveRuns == hit + abandoned + exhausted + capped` is the
    // audit identity (`DiveCapped`, below, is 0 unless `DISCOPT_MILP_ROOT_CMIR` is on). Without these, "the dive fired and repaired nothing" (measured on
    // nvs02/nvs14: 5-6 off-root firings, 0 hits) is indistinguishable from "the
    // dive never reached the interesting decision", and a fix aimed at the wrong
    // arm would read as a plausible tuning change (CLAUDE.md §6).
    DiveRuns,
    // Gap plan P3: a dive stopped at its wall cap (`DISCOPT_MILP_ROOT_CMIR`).
    DiveCapped,
    // Strong branching stopped probing because the solve's deadline had passed.
    StrongBranchDeadlineStop,
    // #2225: root strong branching skipped because the HiGHS search takes over.
    HighsRouteRootSbSkipped,
    // #2720: the root node's LP was proved infeasible, so the HiGHS search did not run.
    HighsRouteRootInfeasible,
    // #2720: a zero-objective model went to the search without the root pump and dive.
    FeasibilitySearchFirst,
    // #2720: LU-policy re-solves not run after an uncertifiable phase-1 infeasibility.
    LpUncertifiedRetrySkipped,
    // #2720: a repair LP solved by the dual simplex from its logical basis.
    MilpPresolveRepairWarm,
    // Gap plan P3: the root loop's c-MIR phase handed over to GMI.
    RootCmirGmiHandover,
    // #2674: HiGHS's first-root separation cap (`DISCOPT_MILP_ROOT_SEPA_CAP`) lowered
    // the root loop's round budget below the caller's `cut_rounds`.
    RootSepaCapApplied,
    // #2795: the adaptive cap stopped the root loop past HiGHS's cap, its rounds having
    // become dearer than the ones before it.
    RootSepaExtraStop,
    // #2722: the cap applied on the root of a search re-deciding a reduced problem's
    // `Infeasible` verdict (`DISCOPT_MILP_REDECIDE_SEPA_CAP`).
    RootSepaCapReDecide,
    // Gap plan P3 option A (`DISCOPT_MILP_ROOT_CMIR=highs`): a root round's reduced-cost
    // fixing / FBBT over the LP rows (cuts included) tightened the root box.
    RootHighsPropagated,
    // Gap plan P3 option A: variable bounds held by the ported separation (model rows
    // + pool cuts), recorded per round (max).
    HighsSepaVarBounds,
    // #2225: clique cuts the ported `separateCliques` added to the root pool, and the
    // cliques its table holds (max over rounds).
    HighsSepaCliqueCuts,
    HighsSepaCliques,
    HighsSepaCliqueMerged,
    // `DISCOPT_MILP_CLIQUE_DOMAIN`: `addImplications` calls from a search domain's
    // `changeBound` (a binary fixed), and the bound changes they made.
    MilpCliqueDomainCalls,
    MilpCliqueDomainFixings,
    // Probing at search start (`DISCOPT_MILP_CLIQUE_DOMAIN`): columns probed, global
    // reductions, clique entries added.
    MilpProbeProbed,
    MilpProbeReductions,
    MilpProbeEntries,
    // Cliques and entries of the table handed to the search, before / after probing.
    MilpCliqueTableCliques0,
    MilpCliqueTableEntries0,
    MilpCliqueTableCliques1,
    MilpCliqueTableEntries1,
    // Bound changes applyImplications made in the search.
    MilpImplApplyFixings,
    // Columns presolve probing (`HPresolve::runProbing`) and node separation's
    // `separateImpliedBounds` probed; implied-bound cuts the latter added.
    MilpProbePresolve,
    MilpProbeNode,
    MilpImpliedBoundCuts,
    // `DISCOPT_HIGHS_SEPA_ROOT_PROBE`: probing at the root's separation rounds. The
    // presolve-probing pass (first probed round): binaries probed, global reductions,
    // clique entries, global bounds added to the root pool. The per-round
    // `separateImpliedBounds` pass: fractional binaries probed, global reductions,
    // clique entries, global bounds and implied-bound cuts added to the pool. Root
    // domains probing proved infeasible. Top-level solve only; heuristic sub-MIPs
    // run the pass uncounted.
    MilpRootProbePresolve,
    MilpRootProbePresolveReductions,
    MilpRootProbePresolveEntries,
    MilpRootProbePresolveBoundCuts,
    MilpRootProbeProbed,
    MilpRootProbeReductions,
    MilpRootProbeEntries,
    MilpRootProbeBoundCuts,
    MilpRootProbeImpliedCuts,
    MilpRootProbeInfeasible,
    // #2225: path separator paths abandoned by the substitution progress guard.
    HighsSepaPathSubstCap,
    // `DISCOPT_HIGHS_SEPA_CUTOFF_BOX`: a separation round (root or node) read the global
    // box tightened by the incumbent's objective cutoff.
    HighsSepaCutoffBox,
    // `DISCOPT_HIGHS_SEPA_TABLEAU_WEIGHTS` (#2814): tableau rounds with more candidate rows
    // than tries, ranked by the simplex's edge weights / with none to rank by.
    HighsSepaTableauByWeight,
    HighsSepaTableauNoWeight,
    DiveSteps,
    DiveHitIntegral,
    DiveAbandonedInfeasible,
    DiveExhaustedSteps,
    // A solve whose objective lattice was found ONLY by resolving a costed
    // continuous column through its defining equality row -- the base detector
    // refused and the substitution did not. This is the exact population the A13
    // flag exists for; a zero here means the lever never engaged and any timing
    // read off that run is measuring nothing (CLAUDE.md §6).
    ObjLatticeSubst,
    // #1953 node NS bound (`DISCOPT_MILP_NS_NODE_BOUND`). `NodeNsBound` counts node
    // LPs whose bound came from the NS safe bound, `NodeNsFbbt` the subset that
    // needed the FBBT-implied box after abstaining on the node box, and
    // `NodeNsCutoff` the subset that needed the incumbent cutoff row on top, and
    // `NodeNsAbstain` those where all abstained and the node was handed back
    // untrusted (parent-floored, -inf). A panel that reports `NodeNsBound` and
    // `NodeNsAbstain` both zero did not run the gate (CLAUDE.md §6).
    NodeNsBound,
    NodeNsFbbt,
    NodeNsCutoff,
    NodeNsAbstain,
    // #2115 (`DISCOPT_NS_PROJECT`): the node NS ladder's last rung, the exact dual
    // projection. `Try` counts attempts (open columns rode an open side by noise
    // after every other rung abstained), `Rescue` those that produced a finite
    // bound, `Singular` those refused because the projected block was
    // rank-deficient or its enclosure did not verify.
    NodeNsProjectTry,
    NodeNsProjectRescue,
    NodeNsProjectBasisTry,
    NodeNsProjectBasisRescue,
    NodeNsProjectSingular,
    Phase1Pivots,
    // highs-parity P3.2: exact open-column Farkas checks run / that certified.
    FarkasExactAttempt,
    FarkasExactRescue,
    Phase2Pivots,
    DegeneratePivots,
    BoundFlips,
    BlandActivations,
    Refactorizations,
    // Numeric-focus iterative-refinement recovery (discopt#364), split by path so
    // the two very different triggers can be told apart when measuring.
    //
    // Primal (audit-failure driven): a drifted "Optimal" failed the feasibility
    // audit and triggered a fresh refined refactorization (Attempts); Rescues =
    // how many the refined point pulled back to a sound Optimal (the rest stayed
    // Numerical and fell back to cold, as before).
    RefinedRecoveryAttemptsPrimal,
    RefinedRecoveryRescuesPrimal,
    // Dual (growth-gated): the working factor's growth signal flagged possible
    // digit loss at the optimality gate, triggering a fresh refined recompute
    // (Attempts); Rescues = how many revealed a hidden infeasibility and so
    // *prevented* a wrong "Optimal" (returning None → cold solve). A non-rescue
    // Attempt still certified Optimal, but with the sharper x_B values.
    RefinedRecoveryAttemptsDual,
    RefinedRecoveryRescuesDual,
    // #2708: of the dual Attempts, those whose fresh factorization of the final
    // basis was refused (a numerically singular basis cannot certify optimality),
    // and those whose reduced costs on the fresh refined factor were dual
    // infeasible though the working factor's were not. Both return None -> cold
    // solve instead of certifying "Optimal" from the flagged working factor.
    RefinedRecoveryFactorFailDual,
    RefinedRecoveryDualInfeasDual,
    // Dual-simplex anti-cycling (discopt#364): degenerate dual pivots (entering
    // reduced cost ≈ 0 → no dual-objective progress) that accumulate the stall
    // count, and how often that stall crossed the threshold and switched the dual
    // to Bland's smallest-index rule to break a potential cycle.
    DualDegeneratePivots,
    // Dual simplex pivots taken (every pivot of `run_dual`), and those whose pivot
    // row was computed row-wise over the nonzeros of rho (`DualRowwisePrice`).
    DualPivots,
    DualRowwisePrice,
    // Row-wise PRICE calls that passed `HYPER_PRICE_DENSITY` and finished dense.
    DualRowwisePriceDense,
    // Dual ratio test: eligible candidates, and breakpoints the bound-flip walk visited.
    DualRatioCands,
    DualRatioWalked,
    // Dual pivots whose pivot-row and entering-column solves went through the
    // sparse-in/sparse-out route (`SimplexOptions::dual_sparse_solves`).
    DualSparseSolvePivots,
    DualBlandActivations,
    // Primal EXPAND anti-degeneracy (discopt#364): degenerate blocking steps that
    // were bumped up to the guaranteed EXPAND minimum step (breaking the stall in
    // place instead of accumulating toward the Bland switch).
    ExpandMinSteps,
    // Warm dual-simplex reoptimizations (DualWarmSolves) and how many of them the
    // dual could not solve and fell back to a cold primal re-solve (DualColdFallbacks
    // — numerical breakdown / iteration cap on a *valid* warm start, i.e. the
    // "engine swap" the framework-LP-error-handling policy of #376 would try to
    // pre-empt by escalating in place). The ratio is the escalation headroom.
    // #1066 reduced-cost fixing: how the node duals `y = B⁻ᵀc_B` were obtained.
    // `RcFixDualReuse` = taken from the LP solve's own certificate (the basis was
    // already factorized to produce it); `RcFixRefactor` = the fallback that
    // rebuilds the sparse LU and btrans, taken only when the solve exported no
    // usable dual (btran failure) or the opt-out env forces it. The pair is the
    // audit that the reuse is actually happening (CLAUDE.md §6) — without it a
    // silently-always-refactoring path reads exactly like a working one.
    RcFixDualReuse,
    // highs-parity P4.5 entry: free integer columns at the root node, and how many
    // its FBBT + reduced-cost fixing pinned.
    RootIntFree,
    RootIntFixed,
    // highs-parity P4.7 entry: verified-infeasible nodes, the local bound changes
    // their Farkas proofs use (sum), and how many use <= 10.
    ConflictInfeasNodes,
    ConflictLocalBoundsSum,
    ConflictSmall,
    // D2 R1 entry (objective cutoff): warm/cold node-LP pivots on `Optimal` nodes,
    // and the share spent on nodes whose bound reached the dispatch-time incumbent
    // (pruned anyway; the pivots an objective limit in the dual simplex could save).
    NodeLpOptimal,
    NodeLpIters,
    NodeLpOverInc,
    NodeLpItersOverInc,
    // D2 R1 prototype (`DISCOPT_MILP_IMPROVE_DIVE`): improving dives run, dives that
    // returned a point, dives ended by the incumbent cutoff, fixings refused by FBBT.
    ImproveDiveRuns,
    ImproveDiveHits,
    ImproveDiveCutoff,
    ImproveDivePropInfeas,
    // Node cuts (any separator) that passed dedup and the pool cap and were folded
    // into the shared matrix.
    NodeCutsFolded,
    // D2 B1' (`DISCOPT_MILP_NODE_GMI`): nodes that ran local Gomory rounds, raw and kept
    // cuts, rounds whose LP failed or whose NS check abstained, and nodes whose bound
    // the rounds lifted.
    NodeGmiNodes,
    NodeGmiRaw,
    NodeGmiCuts,
    NodeGmiLpFail,
    NodeGmiNsAbstain,
    // ...of which the HiGHS node-separation arm kept the (optimal, unverified) LP point
    // for separation instead of abandoning the node's rounds.
    NodeGmiNsAbstainKept,
    NodeGmiLifted,
    // Nodes that re-solved with rows inherited from an ancestor.
    NodeGmiInheritSolves,
    // Global GMI rows refused: a nonzero tableau entry on a node-local column or at an
    // infinite complementing global bound.
    SepGomoryGlobalRefused,
    // Globally complemented GMI rows refused because `Σ|ᾱ_j x̃_j|` exceeded
    // `GLOBAL_BETA_MAG_MAX`, so f0 was not resolved (PR #2196 review, item 3).
    SepGomoryGlobalBetaUnresolved,
    // The global GMI pool: cuts admitted, dropped (age/cap), and appended at nodes.
    NodeGmiPoolAdded,
    NodeGmiPoolDropped,
    NodeGmiPoolUsed,
    NodeGmiFoldNnz,
    NodeGmiFoldNnz0,
    NodeGmiFoldRowsSeen,
    NodeGmiFoldRowsBasic,
    CutLpFolded,
    CutLpDeleted,
    CutLpDeleteBlocked,
    CutLpDeleteBlockedRow,
    CutLpLenRejected,
    CutLpRelaxed,
    // D2 review R1 entry (instrument only): lazily relaxed cut rows checked against a
    // later node LP point, how many of those checks found the cut violated, and the
    // nodes with at least one violated relaxed cut. A relaxed row neither binds nor
    // returns to the pool, so a violated one is a lost cut.
    CutLpRelaxedChecked,
    CutLpRelaxedViolated,
    CutLpRelaxedViolatedNodes,
    // DISCOPT_MILP_CUT_LP_READMIT: relaxed folded rows re-admitted in place.
    CutLpReadmitted,
    // A cut-row deletion left a stored basis that no longer spans the LP (dropped).
    // Deletion requires the row basic in every frontier basis, so this stays 0.
    CutLpBasisDropped,
    // D2 review R0: the driver's stall guard stopped a run with no incumbent.
    MilpStallGuardStop,
    // DISCOPT_MILP_NO_STALL_TREE: the deadline moved because there was no incumbent.
    MilpNoIncumbentExtend,
    // Gap plan P1 (DISCOPT_MILP_RUN1_CONTINUE): the stall-point root re-solve ran / its
    // root heuristics returned a strictly better, re-validated incumbent / a point the
    // driver could not re-validate (must stay 0).
    StallRediveRun,
    StallRediveImproved,
    StallRediveRejected,
    // A node evaluated with no stored basis below the root (was taken for the root).
    NodeNoBasisOffRoot,
    // #2212 DISCOPT_LP_LOGICAL_DUAL_RESCUE: engine entries' Numerical solves re-tried
    // from the all-logical basis, and how many of those it decided (certified).
    LpLogicalRescueAttempts,
    LpLogicalRescueDecided,
    // DISCOPT_LP_PRESOLVE: pure-LP cold solves finished through presolve, ones it
    // declined (too little reduction, or no optimal reduced basis), and the pivots of
    // the warm cleanup on the original LP.
    LpPresolveTaken,
    LpPresolveDeclined,
    LpPresolveCleanupPivots,
    // #2722 DISCOPT_LP_PRESOLVE_FARKAS: a reduced LP's Farkas ray mapped back to the
    // given LP that certified there (the from-scratch solve skipped), and one that did not.
    LpPresolveFarkasCertified,
    LpPresolveFarkasRefused,
    // A mapped ray too far from a certificate in floating point to try exactly.
    LpPresolveFarkasFar,
    // #2722: a dual breakdown inside `NoColdFallback` returned no answer instead of
    // cold-solving the LP; the LP presolve's scoped reduced attempt that broke down and
    // re-solved the reduced LP unscoped.
    DualColdFallbackSkipped,
    LpPresolveReducedResolved,
    LazyNearIntegralBranch,
    // #2481 DISCOPT_MILP_LAZY_HEUR: heuristic points handed to a lazy separator, and
    // the ones it accepted that became the incumbent.
    LazyHeurSeparated,
    LazyHeurAccepted,
    // #2895: tangents of `MilpOptions::convex_terms` added to the search's LP, node
    // re-evaluations with them, integer assignments repaired with them (tried, and the
    // ones that gave a point), and solves that ended on a point that misses the terms.
    ConvexTermRows,
    ConvexTermRounds,
    ConvexTermPolish,
    ConvexTermPolished,
    ConvexTermUnmet,
    // #2481: points not handed to the lazy separator because they violate a row it
    // already returned that waits for the next fold.
    LazyStagedRowScreened,
    // #2494: separator Accepts overruled because the point violates a lazy row
    // already folded into the LP (beyond the row-verification scale).
    LazyFoldedRowScreened,
    // #2494: node re-queues after a lazy veto, and nodes fathomed uncertified when a
    // node's re-queues reach `LAZY_REQUEUE_CAP`.
    LazyRequeue,
    LazyRequeueCapHit,
    // #2481: improving heuristic points a lazy driver could not separate because
    // they were not structural-length (dropped; expected 0).
    LazyHeurWrongLength,
    // Primal incremental pricing: exact re-price before an optimality claim.
    PrimalIncrExactRecheck,
    PrimalIncrDriftReprice,
    // Row-wise (hyper-sparse) pivot row of the incremental pricing, its column-wise
    // fallback, and the pivot row/column disagreement that forces a refactorization.
    PrimalRowPriceSparse,
    PrimalRowPriceDense,
    PrimalRowPriceVerifyFail,
    // highs-parity D3 `DISCOPT_MILP_TOL_ROBUST`: node LPs infeasible but not robustly
    // so, re-solved over the tolerance-relaxed rows; how many of those were optimal;
    // and Farkas rays refused as a fathom because they do not survive the tolerance.
    TolRobustRelaxedSolves,
    TolRobustRelaxedOptimal,
    // #2225 DISCOPT_MILP_TOL_ROBUST_SIDED: rays proved over the full sided box, and
    // refused there.
    TolRobustSidedProved,
    TolRobustSidedRefused,
    // #2868 DISCOPT_MILP_TOL_ROBUST_ABS: nodes proved empty at the absolute tolerance, and
    // those the check could not prove.
    TolRobustAbsProved,
    TolRobustAbsRefused,
    // #2225: correction rounds of the exact Farkas check, and columns held exact.
    FarkasExactRounds,
    FarkasExactHeld,
    FarkasExactSeeded,
    // #2225: exact checks skipped under `ExactFarkasNotNeeded` (a heuristic LP).
    FarkasExactSkipped,
    // #2225: exact checks skipped by the consecutive-refusal work limit.
    FarkasExactBackoff,
    // #2676: exact checks given up because the solve's deadline passed.
    FarkasExactDeadline,
    FarkasExactFloatCertified,
    FixCompleteDirect,
    FixCompleteWarm,
    HeurDriveOutSkipped,
    HeurDualUncertifiedKept,
    FloatCertNoFloats,
    FloatCertOpenUndecided,
    FloatCertOpenSide,
    FloatCertMargin,
    FarkasRowFormCertified,
    FarkasRowFormRefused,
    FarkasRowFormUndecided,
    FarkasExactSeedCols,
    // #2225: why a `certify_one` attempt failed (seeded or not).
    FarkasFailSeedSolve,
    FarkasFailRoundSolve,
    FarkasFailTooMany,
    FarkasFailRoundsOut,
    FarkasFailFinal,
    FarkasRescueNeg,
    FarkasBasisTried,
    FarkasBasisCertified,
    FarkasBasisSolveFail,
    FarkasExactRayExported,
    FarkasExactProvedAgain,
    FarkasExactFloatRefuted,
    // #2720: fraction-free solves whose work bound passed a reference cap, and the
    // exact attempts redone the reference way because of one.
    FarkasFfOverCap,
    FarkasFfRerun,
    // #2720: exact attempts on the fraction-free route, and those left on the
    // reference route because a work sink (a heuristic sub-MIP's budget) is metering.
    FarkasFfAttempt,
    FarkasFfMetered,
    // #2720/#2722: `solve_rect` calls that ran the fraction-free elimination (only
    // the legacy pivots have that form; #2722's Markowitz pivots stay rational).
    FarkasFfSolve,
    TolRobustFarkasRefused,
    // ...and FBBT emptiness verdicts confirmed over the relaxed rows / refused there.
    TolRobustFbbtConfirm,
    TolRobustFbbtRefused,
    // The phase-1 zero-artificial expulsion pass ran (`expel_zero_artificials`).
    P1ExpelPasses,
    // Cut terms on a fixed slack column moved to the rhs (route aligned slacks, D2).
    SubstFixedSlack,
    // D2 sub-MIP heuristic (`DISCOPT_MILP_SUBMIP`): attempts considered, propagation
    // refusals, RENS/RINS solves run, sub-solve nodes, improvements, and rejected
    // points (must stay 0).
    SubMipConsidered,
    SubMipPropInfeas,
    SubMipRensRun,
    SubMipRensRetries,
    // RENS sub-MIPs that finished `Optimal` at or above the caller's upper limit, read as
    // HiGHS's infeasible-below-the-limit (#2674).
    SubMipRensLimitInfeasible,
    // Heuristic sub-MIPs whose root LP reached their objective cutoff and stopped there
    // (`DISCOPT_HIGHS_SUBMIP_ROOT_CUTOFF`, #2674).
    SubMipRootCutoff,
    // RENS/RINS dive LPs that stopped at the objective limit and were backtracked
    // (`DISCOPT_HIGHS_DIVE_OBJ_LIMIT`, #2674).
    SubMipDiveObjLimit,
    // Sub-MIP root bases transferred through presolve, refused (could not be completed),
    // and taken up by the root LP (`DISCOPT_HIGHS_SUBMIP_BASIS_TRANSFER`, #2674).
    SubMipBasisTransfer,
    SubMipBasisTransferRefused,
    SubMipBasisTransferUsed,
    // Sub-MIP roots that skipped the legacy repair dive
    // (`DISCOPT_HIGHS_SUBMIP_NO_REPAIR_DIVE`, #2674).
    SubMipRepairDiveSkipped,
    // Effort-gate checks whose heuristic count was raised to the heuristics' wall time
    // in search LP iterations (`DISCOPT_HIGHS_HEUR_TIME_CHARGE`, #2674).
    HeurTimeChargeRaised,
    // Heuristic sub-MIPs whose presolve/reduced infeasible verdict was taken as the
    // sub-MIP's answer instead of re-decided on the original
    // (`DISCOPT_SUBMIP_TRUST_INFEASIBLE`, #2454).
    SubMipInfeasibleTrusted,
    // #2720: a sub-MIP LP's refused Farkas ray taken as is (`TrustFloatInfeasible`),
    // and the node LPs pruned on it.
    FarkasSubMipTrusted,
    NodeLpSubMipTrusted,
    // #2720: a claim-mode reduced search stopped once it could no longer prove
    // infeasibility; the original is solved instead.
    ClaimReducedUndecided,
    // Top-level solves whose presolve/reduced infeasible verdict was returned as a
    // claim (`MilpOptions::presolve_infeasible_claim`, the IIS probes; #2225).
    PresolveInfeasibleClaimed,
    // Backtracks taken by the RENS/RINS dive (`DISCOPT_MILP_DIVE_BACKTRACK`).
    SubMipDiveBacktracks,
    SubMipRinsRun,
    SubMipSubNodes,
    SubMipImproved,
    SubMipRejected,
    RandRoundRuns,
    RandRoundPropInfeas,
    RandRoundLpFail,
    RandRoundFound,
    RandRoundRejected,
    // Pre-root heuristics (`bnb::feas_jump`): runs; trivial candidates found /
    // accepted after validation; feasibility-jump runs, points found, accepted.
    PreRootHeurRuns,
    PreRootSkipNoRowForm,
    TrivialFound,
    TrivialAccepted,
    FeasJumpRuns,
    FeasJumpFound,
    FeasJumpAccepted,
    // Central rounding: runs; analytic centres found / not found; rounded points
    // tried; incumbents found.
    CentralRoundingRuns,
    CentralRoundingCenters,
    CentralRoundingNoCenter,
    CentralRoundingTries,
    CentralRoundingFound,
    // HiGHS root feasibility pump (`DISCOPT_MILP_FEASIBILITY_PUMP`, #2231): runs,
    // rounding rounds, cycles that ended it, LP iterations, incumbents found.
    FeasPumpRuns,
    FeasPumpRounds,
    FeasPumpCycles,
    FeasPumpLpIters,
    FeasPumpFound,
    RcFixRefactor,
    // Node reduced-cost fixing (gap plan §12.25): calls, nodes where it tightened
    // at least one integer column, and integer bounds tightened.
    // Root RENS between root passes (gap plan §12.27): runs, and runs that improved
    // the incumbent (each earns a second pass of root rounds).
    // Plunging (gap plan §12.28): batch slots continuing a plunge, and plunge starts.
    // Root cuts dropped by cleanup that seeded the node pool (gap plan §12.28).
    RootPoolSeeded,
    // Sequential search domain (gap plan §12.31): model rebuilds, jumps back to the
    // global box, nodes proven infeasible by it.
    HsDomainRebuilds,
    HsDomainJumps,
    HsDomainInfeasible,
    // MILP presolve (gap plan §12.34): runs, columns/rows removed, and fallbacks to the
    // original problem (presolve claimed infeasible; postsolved point failed).
    MilpPresolveRuns,
    // Reduced slack boxes empty within rounding, widened to their ends.
    MilpPresolveEmptyBoxWidened,
    // Rows presolve rewrote past their shift whose original slack bounds were tighter
    // than the reduced range (the rebuild no longer imposes them; `row_rewritten`).
    MilpPresolveRewrittenRowKept,
    MilpPresolveColsRemoved,
    MilpPresolveRowsRemoved,
    // Sizes into and out of the top-level pure-MILP presolve (structural columns, rows,
    // nonzeros), to compare its reductions with HiGHS's presolve on the same instance.
    MilpPresolveTopRuns,
    MilpPresolveColsIn,
    MilpPresolveColsOut,
    MilpPresolveRowsIn,
    MilpPresolveRowsOut,
    MilpPresolveNnzIn,
    MilpPresolveNnzOut,
    // Binaries presolve probing probed (`DISCOPT_MILP_PRESOLVE_PROBING`).
    MilpPresolveProbed,
    // Dual fixings and two-probe conclusions of dual-fix probing in presolve.
    MilpPresolveDualFixings,
    MilpPresolveDualConcluded,
    MilpPresolveInfeasibleFallback,
    MilpPresolveVerifyFallback,
    // #2354: postsolved points that failed verification and went to the fixed-integer
    // repair LP (HiGHS `transformNewIntegerFeasibleSolution`), the repairs that
    // verified and were returned, and the ones that verified but did not close the
    // reduced search's gap (the original is then solved seeded with the repair).
    MilpPresolveRepairAttempts,
    MilpPresolveRepaired,
    MilpPresolveRepairSeeded,
    // `DISCOPT_MILP_PRESOLVE_ABS_CHECK`: postsolved points the relative check accepted
    // that miss an original row or bound by more than HiGHS's absolute
    // `mip_feasibility_tolerance`, and those the fixed-integer repair replaced.
    MilpPresolveAbsCheckFailed,
    MilpPresolveAbsPolished,
    // Unbounded relaxations re-checked by a zero-objective feasibility solve, and the
    // verdicts that check overturned (`settle_unbounded`).
    MilpUnboundedSettle,
    // Root rounds whose NS bound seeded the root node / abstained (`DISCOPT_MILP_ROOT_ROUND_BOUND`).
    RootRoundBoundSeeded,
    RootRoundBoundAbstain,
    MilpUnboundedDemoted,
    PlungeContinued,
    PlungeStarts,
    RootRensRuns,
    RootRensImproved,
    // A HiGHS-search point (or seed) refused for sitting at or above the caller's
    // `objective_cutoff` (`HighsEnv::accept`).
    HighsIncumbentAboveCutoff,
    // Root rounds the post-RENS pass skipped under `DISCOPT_HIGHS_ROOT_RENS_ONE_ROUND`
    // (one per pass that would have run more than one round).
    RootRensOneRound,
    // Branchings whose LP degeneracy factor turned strong branching off (`minrel = 0`).
    HighsSbDegenerateOff,
    // Degeneracy factors measured with HiGHS's KKT dual tolerance
    // (`DISCOPT_HIGHS_SB_DEGENERACY_KKT`).
    HighsSbDegeneracyKkt,
    // HiGHS `rootReducedCost` (`DISCOPT_HIGHS_ROOT_REDCOST`): calls, calls the store
    // was too small for, dives that reached the sub-MIP's fixing rate, improvements.
    RootRcRuns,
    RootRcTooFew,
    RootRcLowRate,
    RootRcSubMip,
    RootRcImproved,
    RootPassByRc,
    RootRcEffortRefused,
    RootRcAboveCutoff,
    RestartUbRefused,
    RestartIncumbentSeeded,
    RestartIncumbentShort,
    RestartIncumbentKept,
    RestartIncumbentDropped,
    // #2531 (`DISCOPT_MILP_SYM_SEEDED`): seeded searches that kept symmetry handling.
    MilpSymSeededKept,
    RcFixCalls,
    RcFixNodesHit,
    RcFixCols,
    DualWarmSolves,
    DualColdFallbacks,
    // Warm dual-simplex stall-guard trips (discopt F2): a warm re-solve that hit
    // the size-derived stall cap (K·(m+n)+C ≤ max_iter) and abandoned the warm
    // basis for a cold re-solve of the *same* LP. A subset of DualColdFallbacks
    // (those caused specifically by the stall guard, not a numerical breakdown).
    // > 0 on the pathological append-and-re-solve class (nvs01), = 0 on the
    // healthy majority — so the guard's action is auditable and its
    // bound-neutrality (same optimum, cold path) is measurable.
    DualStallTrips,
    // #2142 learned dual-proof rows (`SpatialTreeConfig::dual_proof_propagation`):
    // certified-empty node LPs examined, global-rows fallback LPs solved, rows
    // stored, and proof-row bound changes / fathoms during node propagation.
    DualProofRays,
    DualProofGlobalLps,
    DualProofLearned,
    DualProofTightenings,
    DualProofFathoms,
    // #2858: empty dual ratio tests answered by a column with a box narrower than `tol`
    // (`dual::sliver_candidates`): bound flips, and pivots.
    DualSliverFlips,
    // Empty ratio tests that stopped flipping a sliver column: it had been flipped too
    // often (#2610).
    DualSliverCycles,
    DualSliverPivots,
    // #2858: node LPs decided by the dual routes (`solve_lp_dual_routes_csc`).
    NodeLpDualRoutesDecided,
    // #2202: spatial-kernel node LPs re-solved from the cold-dual slack basis
    // because the first solve (inherited warm start or cold primal) ended
    // `Numerical`/`IterLimit`, and how many of those the re-solve decided.
    NodeLpSlackRetry,
    NodeLpSlackRetryDecided,
    // Spatial-kernel node LPs whose warm-started optimum's safe bound trailed the LP
    // objective (`DISCOPT_NODE_LP_DUAL_RETRY`), re-solved cold, and how many of those
    // the cold solve's bound improved.
    NodeLpDualRetry,
    NodeLpDualRetryImproved,
    // #2894: negligible coefficients the node-LP assembly moved to the right-hand side
    // (`spatial_kernel::drop_tiny_coeffs`, `DISCOPT_KERNEL_DROP_TINY_COEFFS`).
    NodeLpTinyCoeffsDropped,
    // #2894: node LPs whose fallback ran out of its work budget
    // (`DISCOPT_KERNEL_LP_FALLBACK_BUDGET`).
    NodeLpFallbackBudgetHit,
    // #2430: spatial-kernel node LPs whose Neumaier-Shcherbina bound abstained on an
    // open column and was recovered from the open-column dual repair
    // (`DISCOPT_KERNEL_NS_REPAIR`).
    NodeLpNsRepair,
    // #2649: spatial-kernel node LPs that ended `Infeasible`, by what the robust
    // check (`DISCOPT_FARKAS_ROBUST_MARGIN`) made of the ray: it proved the box
    // widened by the feasibility tolerance empty; it proved only the exact box
    // empty, and the node was re-solved over the widened box, which then bounded
    // it / proved it robustly empty / decided nothing.
    NodeLpFarkasRobust,
    NodeLpFarkasWithinTol,
    NodeLpTolWidenBounded,
    NodeLpTolWidenInfeasible,
    NodeLpTolWidenInconclusive,
    // Degeneracy-stall detection in the warm dual loop (#1013). `DualStallTrips`
    // above fires only when the F2 *cap* is reached, so an LP that grinds below
    // the cap reads 0 there while 43% of its pivots take a zero-length step —
    // a detector that cannot see the stall it is named for (CLAUDE.md §6).
    // These measure the degeneracy directly:
    //   `DualDegenerateRunArms` — episodes where the run of consecutive
    //     degenerate pivots crossed the arming threshold (the stall signal);
    //   `DualDegenerateRunMax` — the longest such run in the process (a MAX, not
    //     a sum: written with `record_max`);
    //   `DualDegenerateStallBails` — warm solves abandoned for the trusted cold
    //     solve because a run reached `SimplexOptions::dual_stall_patience`.
    DualDegenerateRunArms,
    DualDegenerateRunMax,
    DualDegenerateStallBails,
    // Cost perturbation of the warm dual start (#1013). The degeneracy the three
    // counters above measure is *dual* (`d_q ≈ 0`), so the remedy aimed at it is a
    // perturbed cost vector, not a tie-break on pivot magnitude (falsified twice).
    //   `DualCostPerturbAttempts` — warm solves that built a perturbed start;
    //   `DualCostPerturbAccepted` — attempts whose true-cost clean-up returned
    //     `Optimal`, i.e. the answer the caller got came off the perturbed basis;
    //   `DualCostPerturbRejected` — attempts discarded (perturbed or clean-up
    //     solve not `Optimal`), which fall through to the unperturbed path.
    DualCostPerturbAttempts,
    DualCostPerturbAccepted,
    // A perturbed attempt's primal clean-up that the warm primal could not finish:
    // rejected instead of re-solved cold (`perturb_cleanup_primal`).
    DualCostPerturbCleanupRefused,
    DualCostPerturbRejected,
    // Perturbed attempts whose certified Farkas ray settled the true LP infeasible.
    DualCostPerturbInfeasible,
    //   `DualCostPerturbCleanInLoop` — perturb-first attempts whose optimum was
    //   re-priced on the true costs with the dual loop's own factor (no second LU).
    DualCostPerturbCleanInLoop,
    // Clean-ups of a perturbed optimum done by the warm primal phase 2
    // (`DISCOPT_LP_PERTURB_PRIMAL_CLEANUP`).
    DualCostPerturbPrimalCleanup,
    // Cold LP solves by the dual from the slack/logical basis (`cold_dual_csc`), and
    // those it decided (`DISCOPT_LP_STD_COLD_DUAL`).
    ColdDualAttempts,
    ColdDualDecided,
    // Dual loops priced by steepest edge (`DISCOPT_LP_DUAL_DSE`).
    DualDseSolves,
    // DSE rows re-chosen because their updated weight was < 1/4 of the exact one.
    DualDseWeightRejects,
    // `DISCOPT_LP_DUAL_DSE=choose`: DSE loops switched to Devex on cost (DSE FTRAN far
    // denser than the loop's other solves) or on weight accuracy (`dse_switch.rs`).
    DualDseDevexSwitchCost,
    DualDseDevexSwitchAccuracy,
    // `DISCOPT_LP_DUAL_DSE_EXACT_START`: non-logical DSE starts priced by exact
    // weights, and those left to Devex as near optimal.
    DualDseExactWeightStarts,
    // `DISCOPT_LU_ENGINE` (default `hfactor`): factorizations built by the `HFactor` port.
    LuHFactorFactorizations,
    // `HFactor`-route solves that failed and were re-solved on feral, and those the
    // retry decided (`primal::engine_retry`).
    LuHFactorFeralRetries,
    LuHFactorFeralRescues,
    // Updates that had to re-solve (no matching cached solve), updates refused for
    // numerical trouble, and pivot-threshold raises on the `HFactor` route.
    LuHFactorUpdateResolves,
    LuHFactorNumericalTrouble,
    LuHFactorThresholdRaised,
    // Pivots refused before being taken for numerical trouble (`HFactor` route).
    PrimalPivotTroubleRefactors,
    DualPivotTroubleRefactors,
    DualDseNearOptimalDevex,
    // `DISCOPT_LP_DUAL_DSE_CARRY`: exact-weight starts that reused a previous solve's
    // final weights (same basis matrix), starts that found none, and weight sets stored.
    DualDseCarryHits,
    DualDseCarryMisses,
    DualDseCarryStores,
    // `SimplexOptions::dual_lu_carry` (`DISCOPT_HIGHS_LP_LU_CARRY`): starts that reused the
    // factorization carried on their basis instead of factorizing.
    DualLuCarryHits,
    // Prepared warm starts re-priced on new costs without a new LU (perturb-first).
    DualPrepRepriced,
    // Node-heuristic slots the HiGHS effort budget (DISCOPT_HIGHS_HEUR_EFFORT) allowed / refused.
    HeurEffortAllowed,
    // HiGHS searches stopped by `mip_max_stall_nodes` (DISCOPT_HIGHS_SUBMIP_LIMITS).
    SearchStallNodeStops,
    HeurEffortRefused,
    // Leaving rows tolerated at the noise level (DISCOPT_LP_DUAL_NOISE_ROWS).
    DualNoiseRowTolerated,
    // Runs of noise rows after which the rest were left out together (`noise_row_run`).
    DualNoiseRowsLeftOut,
    // Objective lattices that needed the interval (inequality) rule.
    ObjLatticeInterval,
    // DISCOPT_LP_SUBTOL_LADDER: extra rungs tried / vertex certified by them.
    SubtolLadderTried,
    SubtolLadderCertified,
    // THRU-5: split the primal refactorization trigger into its three causes so the
    // wide-McCormick refactor thrash can be attributed. RefacFtFail = the FT
    // (product-form) update returned Err (numerical bump breakdown → forced
    // refactor); RefacCap = the fixed refactorization interval (DISCOPT_LP_REFAC_INTERVAL); RefacWorkGate = the adaptive
    // work gate (accumulated update work exceeded factor nnz × mult).
    RefacFtFail,
    RefacCap,
    RefacWorkGate,
    // ENGINE-1 (#557): split the `RefacFtFail` (feral `update` returned Err) trigger
    // by its feral `RefactorCause`, so the decision fork "is the refactor
    // accuracy-necessary or is the bail over-conservative?" is measured, not
    // assumed. `Growth` = element-growth high-water exceeded `max_growth` (1e8) —
    // the candidate over-conservative bail (a large but bounded growth may still
    // give an accurate updated factor); `TinyPivot` = a bump/final diagonal pivot
    // at/below `zero_pivot_tol·‖U₀‖∞` — genuine numerical breakdown, refactor
    // necessary; `Singular` = the replacement column is rank-order dependent — a
    // structural (not tunable) breakdown. Instrumentation only; read off
    // `FeralLU::last_refactor()` at the same trigger site.
    RefacFtGrowth,
    RefacFtTinyPivot,
    RefacFtSingular,
    // #85 failure-triggered dense retry (density-aware LU route, #557): a node LP
    // that failed (Numerical/IterLimit) on the sparse route was re-solved once,
    // cold, with the route suppressed (Retries), and how many of those retries
    // reached a terminal certificate — Optimal/Infeasible/Unbounded — instead of
    // failing again (Rescues). The gap Retries − Rescues falls through to the
    // existing fallback chain exactly as before the retry existed.
    LpDenseRetries,
    LpDenseRetryRescues,
    // #956 follow-through: the TERMINAL verdict histogram of the cold primal
    // simplex, counted once per solve at its single exit point (`assemble`, after
    // the feasibility audit has had its say). This is the instrument that decides
    // whether an undecided node LP is an uncertified infeasibility, a drifted
    // optimum, or a factorization breakdown — the three have completely different
    // fixes and were previously indistinguishable from outside.
    LpVerdictOptimal,
    LpVerdictInfeasible,
    LpVerdictNumerical,
    LpVerdictIterLimit,
    LpVerdictUnbounded,
    // The load-bearing bucket: phase 1 left a real residual (so the LP looks
    // infeasible) but the Farkas ray did NOT certify, so the honest — and
    // useless — `Numerical` is returned instead of a proof. Since #927 the spatial
    // tree branches on that verdict, and `lp_spatial_bb` folds it into
    // `unresolved_lb`, which is why such a tree can never conclude `infeasible`.
    LpInfeasUncertified,
    // Why `assemble`'s audit downgraded an `Optimal`: a column outside its bounds
    // (refinement cannot help) vs a row residual (refinement can, and Rescues
    // above counts when it did).
    LpAuditBoundsFail,
    LpAuditRowsFail,
    // Why `farkas_ray_certifies_cols` rejected a ray: it needed a finite bound on a
    // column the ray selected and had none (`Open` — it recovers such bounds for
    // SLACK columns only, so a ray touching an unbounded structural/auxiliary
    // column is rejected outright), or the Neumaier-Shcherbina margin was not met
    // (`Margin`). Splitting these is what separates "the certificate is incomplete"
    // from "the LP is not actually infeasible".
    FarkasRejectOpen,
    FarkasRejectMargin,
    // The subset of `Margin` rejections that the pre-#1017 margin would have
    // ACCEPTED: `bᵀy − contrib` cleared the `1e-9·(1 + |by| + Σ|boxmax|)` floor but not
    // the rigorous bound on the rounding of the accumulations that produced it. Each
    // one is a certificate #1017 removed — the whole cost side of that change, and the
    // only way to see it in a corpus run without an A/B rebuild.
    FarkasRejectCancellation,
    // #1355: a ray `farkas_ray_certifies_cols` rejected as computed, then certified
    // after its rounding-noise entries (`|y_i| ≤ 1e-12·‖y‖∞`) were zeroed and it was
    // re-verified (`DISCOPT_FARKAS_RAY_CLEANUP`). Each one is a node the flag fathoms
    // that the raw ray could not.
    FarkasCleanupRescue,
    // #1941 (ex1252a): the phase-1 artificial drive-out. `Calls` counts passes that
    // had a basic artificial to expel, `Pivots` the ratio-test steps they took,
    // `BudgetExhausted` passes that ran to their `8(m+n)+200` pivot cap.
    // `RateRejects` counts entering candidates refused because their phase-1
    // reduced cost would RAISE the artificial sum, `StallStops` passes ended by the
    // no-progress cap (`DISCOPT_DRIVE_OUT_MONOTONE`).
    DriveOutCalls,
    DriveOutPivots,
    DriveOutBudgetExhausted,
    DriveOutRateRejects,
    DriveOutStallStops,
    // #1008: the same treatment for the PRIMAL unbounded ray, which had none. An
    // `Infeasible` verdict must clear `farkas_ray_certifies_cols`; an `Unbounded`
    // verdict was taken on faith from "the ratio test found no blocking row",
    // which is also what a silently broken ftran looks like. `Certified` counts
    // rays that pass; the three `Reject` counters say which condition failed —
    // `A d = 0` (the ray is not a recession direction at all), `cᵀd < 0` (the
    // objective does not improve along it), or box recession (it leaves the box).
    // On the captured QPLIB_2170 relaxation the ray had ONE nonzero, |A d| = 1.0
    // and cᵀd = 0: every basic α came back zero for a column that is not zero.
    UnboundedRayCertified,
    UnboundedRejectRowResidual,
    UnboundedRejectObjective,
    UnboundedRejectBox,
    // #2747: ray entries at or below the ray's roundoff floor (`ε·max|d|`) zeroed
    // before the `A d = 0` check (`ray_certifies_unbounded`).
    UnboundedRayRoundoffZeroed,
    // #2747: `cold_dual_csc` kept an `Unbounded` verdict whose ray certified on the
    // original data, instead of handing the LP back for a cold primal re-solve.
    ColdDualUnboundedKept,
    // #1597: an uncertified ray resolved by the exact ratio test — a basic column
    // moving toward a finite bound at a sub-`tol` rate is taken as the blocker and
    // pivoted on, instead of refusing the LP as `Numerical`.
    RayRescuePivots,
    // #1595: a phase-2 vertex the absolute `tol` pricing called optimal, but at
    // which a nonbasic column's wrong-signed, sub-`tol` reduced cost could still
    // decrease the objective by more than `subtol_impact_floor` in one pivot.
    // `SubtolStepTests` counts the ratio tests run to measure that decrease (one
    // FTRAN each — the check's cost); `SubtolPivots` the pivots taken on such a
    // column instead of returning `Optimal`; `SubtolCapNumerical` the loops that
    // ran out of the budget for them and refused (`Numerical`) rather than claim
    // optimality. `WarmSubtolRepair` counts warm DUAL optima with a candidate
    // handed to the primal; `WarmSubtolRepairNoop` the hand-offs whose primal
    // made no pivot (the dual's own result is returned untouched);
    // `WarmSubtolRepairFailed` the ones that hand-off could not finish.
    SubtolStepTests,
    SubtolPivots,
    SubtolCapNumerical,
    WarmSubtolRepair,
    WarmSubtolRepairNoop,
    WarmSubtolRepairFailed,
    // #1953: a column the `SUBTOL_NOISE_REL` test set aside as rounding whose
    // reduced cost survived one dual-refinement step with margin over its measured
    // error, and so was admitted to the sub-tolerance ratio test.
    SubtolSuspectConfirmed,
    // Fixed columns (`lb == ub`) left out of primal pricing, once per primal loop
    // (`DISCOPT_LP_PRIMAL_SKIP_FIXED`); 0 with the flag off.
    PrimalFixedNotPriced,
    // #2894 (`DISCOPT_LP_PRIMAL_PIVOT_REFUSAL`): entering columns set aside for a pivot
    // negligible against their own column, and primal loops that ended optimal because
    // the refused columns together could not move the objective.
    PrimalPivotRefusals,
    PrimalRefusedOptimal,
    // `DISCOPT_LP_PRIMAL_CYCLE_STOP`: primal loops ended because they came back to one
    // vertex again and again.
    PrimalCycleStops,
    // #1008 R1: the warm dual's unstable- (near-zero-) pivot exit, split by which
    // way it went. `Recoveries` counts in-place refactorize+recompute+re-select,
    // which keeps the monotone dual loop alive; `Bails` counts the hand-off to the
    // cold primal. The recovery is gated on `bank_deadline_duals`, which
    // `lp_bindings` sets to `deadline.is_some()` — so a caller passing no
    // `time_limit` gets the bail on the same LP and the same starting basis. These
    // two counters are what makes that a measurement rather than a reading of the
    // control flow.
    DualUnstablePivotRecoveries,
    DualUnstablePivotBails,
    // #2142 B0: every remaining `None` exit of `run_dual` (each one becomes a
    // `DualColdFallbacks` on the `reoptimize` route). Before these, 493 of 534
    // cold fallbacks on GDPlib cstr big-M left the warm dual through an exit with
    // no counter, so "which breakdown fires" could only be guessed. Split by site:
    // the wall-clock deadline without banking; the exact x_B / reduced-cost
    // recompute's solve failing (`?` exits); the optimality confirmation finding
    // the exact reduced costs dual-INfeasible (a drifted pivot); the pivot-row
    // btran; an uncertified Farkas ray on an empty ratio test; the entering
    // column's ftran; the bound-flip RHS ftran; the refactorization after an FT
    // failure or the interval cap; and the pivot-budget (stall/iteration) cap.
    DualExitDeadline,
    DualExitXbSolveFail,
    DualExitRcSolveFail,
    DualExitDualInfeasAtOptimum,
    DualExitRhoBtranFail,
    DualExitFarkasUncertified,
    DualExitAlphaFtranFail,
    DualExitFlipFtranFail,
    DualExitRefacFail,
    DualExitPivotCap,
    // #2142 B0: the cold primal's `Err(Numerical)` exits that had no counter.
    // `assemble`'s audit refusals are already split (`LpAudit*`), as is the
    // subtol budget (`SubtolCapNumerical`); these are the linear-algebra and
    // ratio-test failures that end the loop before `assemble` is reached.
    PrimalExitSubtolFtranFail,
    PrimalExitConfirmBtranFail,
    PrimalExitXbInitFail,
    PrimalExitPriceBtranFail,
    PrimalExitAlphaFtranFail,
    PrimalExitRayNoRescue,
    PrimalExitRefacFail,
    PrimalExitXbAfterRefacFail,
    PrimalExitXbRefreshFail,
    // The WARM path's own terminal histogram. `solve_lp_warm_csc` is the entry the
    // Python spatial engine's per-node LPs come through, and it can return without
    // ever reaching the cold primal's `assemble`, so the `LpVerdict*` counters above
    // do not see it (measured: witness W1 runs 2495 nodes and registers ONE cold
    // verdict). Counted separately so the two engines can be told apart.
    WarmVerdictOptimal,
    WarmVerdictInfeasible,
    WarmVerdictNumerical,
    WarmVerdictIterLimit,
    WarmVerdictUnbounded,
    // How FAR outside its box the audit found the offending column, as a multiple
    // of the audit's own relative tolerance `1e-6·(1+|bound|)`. A near-miss (a few
    // ×) is a drift the basis could be cleaned up from; a gross one means the basis
    // is simply wrong and no tolerance change is admissible. Decides whether the
    // dominant `LpAuditBoundsFail` bucket is repairable at all.
    AuditExcursionLt10x,
    AuditExcursionLt1e3x,
    AuditExcursionLt1e6x,
    AuditExcursionGe1e6x,
    // #956 T2': is the column the audit rejected BASIC (so `x_B` is wrong — either
    // drift or a genuinely primal-infeasible basis) or nonbasic (which should be
    // impossible, since a nonbasic sits exactly at a bound by construction)? And
    // does recomputing `x_B` from a refinement-polished factorization pull it back
    // inside? `assemble` currently asserts it cannot ("a Harris ratio-test artefact,
    // not a solve-accuracy problem", measured for #364 on a different corpus) — these
    // counters re-test that claim on the spatial McCormick LPs.
    AuditBoundsOnBasic,
    AuditBoundsOnNonbasic,
    AuditBoundsRefineFixes,
    AuditBoundsRefinePersists,
    // Does the LP handed to the simplex have a CROSSED box (`l[j] > u[j]`)? Such an
    // LP is empty by inspection — no basis can satisfy it, phase 1 cannot repair it,
    // and no amount of refinement will pull the basic variable back inside a box
    // that has no inside. `assemble_node_lp` can produce one: it intersects each
    // auxiliary column's incoming bounds with the box-derived envelope range
    // (`l[a].max(alo)` / `u[a].min(ahi)`) with nothing checking that the result is
    // non-empty. Counted per solve, split by whether the solve then failed.
    LpCrossedBox,
    LpCrossedBoxAndFailed,
    // Is the basis primal-feasible when phase 1 hands off to phase 2? `assemble`'s
    // sibling comment asserts it is ("the LP is FEASIBLE and, because the cleanup
    // used only phase-1-feasible ratio-test pivots, the basis is primal-feasible"),
    // but phase 1 measures feasibility as `sum|artificials| <= 1e-6` — an ABSOLUTE
    // test on artificials, which says nothing about whether the structural basics
    // are inside their boxes. These counters test the claim.
    Phase1EndBoxOk,
    Phase1EndBoxViolated,
    // ... and how big the violation is, measured against EXPAND's own per-pivot
    // ceiling (1e-7). At-or-below that scale it is one pivot's sanctioned Harris
    // excursion; far above it, an accumulation across pivots or update drift.
    // #956 T3': nodes fathomed on a rigorous emptiness certificate rather than by
    // bound. Zero on an instance means the T3' arm never fired there, which is the
    // difference between "the change is neutral" and "the experiment measured
    // nothing" (CLAUDE.md §6).
    TreeCertInfeasPrunes,
    // Pseudocost observations offered to `Pseudocosts::update`, and those it
    // refused because a bound was not a bound: non-finite, or at/above the LP
    // layer's INF (1e20) -- in practice the 1e30 infeasibility/exclusion sentinel
    // an LP-infeasible MILP child carries. Before the guard each such child added
    // ~1e30/frac to its variable's pseudocost sum for the rest of the search.
    // `PseudocostUntrustedChild`: observations from a child whose own relaxation
    // produced no bound (failed LP; the tree floors it at the parent bound, so it
    // reads as a zero gain) -- counted, not filtered, for the same audit.
    PseudocostUpdates,
    PseudocostSentinelSkipped,
    // ... of those, the ones recorded as cutoff (infeasible-child) observations.
    PseudocostCutoffObservations,
    // #2156: a column narrower than `small_matrix_value` with a negative coefficient,
    // substituted at its UPPER bound by `TransformedLp::transform` (HiGHS substitutes
    // `min(lb, ub)`, which tightened the row and cut feasible points).
    TlNarrowColUpperSubst,
    PseudocostUntrustedChild,
    // #1296: MILP solves whose certificate was withdrawn because an entry sits
    // below the equilibration noise floor of its line while still able to move
    // its row past the feasibility tolerance, or because an integral node
    // contradicted an ancestor's bound.
    MilpTinyEntryDecert,
    // #2591 (`DISCOPT_MILP_NOISE_RELAX_CUTOFF`): top-level solves whose noise
    // entries were relaxed over the seeded incumbent's cutoff box, clearing a #1296
    // gate the plain box left standing.
    MilpNoiseRelaxCutoff,
    // ... and of those, solves whose certificate was then withdrawn because the
    // search ended without an incumbent at or below the cutoff (#2598 review).
    MilpNoiseRelaxCutoffWithdrawn,
    // ... and of those, solves re-run without the cutoff box after a search that ran
    // to completion (#2749 follow-up): the optimum may lie above the cutoff.
    MilpNoiseRelaxCutoffRetry,
    MilpBoundContradictedDecert,
    // `DISCOPT_MILP_ROW_SIDE_ROUND` (default ON): row sides tightened to an integer at the root
    // because every column of the row is integer with an integral coefficient
    // (HiGHS `runSetup`, `HighsMipSolverData.cpp:964-971`).
    MilpRowSidesRounded,
    // `DISCOPT_MILP_ROOT_ROUND_LADDER`: root separation rounds whose bound the node NS
    // ladder certified after the bare NS bound abstained.
    RootRoundBoundLadder,
    // `DISCOPT_MILP_ROOT_GAP_EXIT`: root separation loops ended because the certified
    // root bound closed the gap to the incumbent.
    RootGapExit,
    // highs-mip-replacement-plan 8.36: root loops ended by `root_cut_noinc_time_s`.
    RootNoIncumbentStop,
    // #2136: MILP solves whose certificate was withdrawn because the returned
    // point's recomputed objective disagreed with the tree's incumbent value
    // (the value every gap test and cutoff used) beyond LP noise.
    MilpIncumbentMisvaluedDecert,
    // Stage 1d-5: MILP solves whose tree was searched by the HiGHS-design search
    // (`DISCOPT_HIGHS_MIP_SEARCH`).
    HighsMipSearchRuns,
    // Step 2.1: cut rows added to / deleted from the HiGHS search's own LP.
    HighsSearchCutRowsAdded,
    HighsSearchCutRowsDeleted,
    // `performAging(true)` epochs on the search's LP.
    HighsSearchCutEpochs,
    // Continuous columns MILP presolve marked implied integer.
    PresolveImpliedInt,
    // Presolved MILP results accepted (after the original-problem verification) with
    // at least one implied-integer column off integral: the heuristics' `integer_cols`
    // view (`MilpOptions::implied_int_cols`) at work.
    PresolveImpliedFracResult,
    HighsSearchPoolSeeded,
    HighsMipSearchNodes,
    HighsMipSearchBranched,
    HighsMipSearchSbIters,
    HighsMipSearchCommits,
    HighsMipSearchHeuristicHits,
    HighsMipSearchSepCalls,
    HighsMipSearchSepLifts,
    HighsMipSearchBasisFits,
    HighsMipSearchSubMipHits,
    // Node evaluations of the HiGHS-design search by verdict (conflict-analysis entry
    // experiment: how often an LP-infeasible or propagation-infeasible node occurs).
    HighsMipSearchEvaluations,
    HighsMipSearchLpInfeasible,
    HighsMipSearchDomainInfeasible,
    HighsMipSearchBoundExceeding,
    // `DISCOPT_MILP_CONFLICT`: conflicts the search's conflict analysis added to its
    // pool (propagation-infeasible nodes, and LP-infeasible nodes from the Farkas
    // proof row), and the global bound changes the pool's propagation made.
    HighsMipSearchConflicts,
    HighsMipSearchProofConflicts,
    HighsMipSearchGlobalConflictFixings,
    // `DISCOPT_MILP_CONFLICT`: cuts `generateConflict` added to the search's cut
    // pool from LP dual proofs, and pool cuts (root and node cuts) the search's
    // domains propagate.
    HighsMipSearchConflictCuts,
    HighsMipSearchPropagatedPoolCuts,
    // Conflict-path fidelity (c513 differential vs HiGHS `HighsDomain::conflictAnalysis`):
    // LP-infeasible nodes reaching the dual-proof step, those without a verified ray,
    // those whose ray gave no proof row, and analyses that added at least one conflict;
    // propagation-infeasible analyses and those that added one.
    HighsMipSearchProofCalls,
    HighsMipSearchProofNoRay,
    HighsMipSearchProofNoRow,
    HighsMipSearchProofHits,
    HighsMipSearchDomConflictCalls,
    HighsMipSearchDomConflictHits,
    // `DISCOPT_HIGHS_BOUND_CONFLICT`: bound-exceeding nodes reaching the dual proof
    // (`addBoundExceedingConflict`), those with no proof row, and those that added a
    // conflict.
    HighsMipSearchBoundProofCalls,
    HighsMipSearchBoundProofNoRow,
    HighsMipSearchBoundProofHits,
    // Farkas-proof conflicts run inside branching (strong-branching probes and the
    // node evaluated after a commitment), `DISCOPT_HIGHS_BOUND_CONFLICT`.
    HighsMipBranchConflictFarkas,
    // The top-level HiGHS-design search only (sub-MIPs excluded): its LP iterations
    // (everything `lp_iters` counts), the strong-branching share, the separation
    // re-solves' share, and its nodes. HiGHS reports the same split.
    HighsTopLpIters,
    HighsTopSbIters,
    HighsTopSepIters,
    HighsTopNodes,
    // Top-level node evaluations whose parent was the previous evaluation (a plunge)
    // and the others (backtracks, queue picks), with their node-LP iterations.
    HighsTopEvalPlunge,
    HighsTopEvalPlungeIters,
    HighsTopEvalJump,
    HighsTopEvalJumpIters,
    // Node evaluations that re-evaluate the node evaluated last (`processNode`'s
    // second `evaluateNode`), and their LP iterations.
    HighsTopEvalReeval,
    HighsTopEvalReevalIters,
    // `DISCOPT_HIGHS_NODE_BASIS`: node LPs started from the parent's stored basis.
    HighsNodeBasisRecovered,
    // `DISCOPT_HIGHS_SEARCH_SEPA`: `separationRound`s the search ran on the root's
    // separation subsystem, and the cut rows they added to the search LP.
    HighsMipSearchSepaRounds,
    HighsMipSearchSepaRows,
    // `DISCOPT_HIGHS_NODE_SEPA_BACKOFF` (#2895): nodes whose separation was skipped.
    HighsMipSearchSepaSkipped,
    // `DISCOPT_HIGHS_DIVE_RELIABILITY_RESET` (#2445): dives that started with a
    // non-empty `reliable_at_node` and cleared it, as `HighsSearch::dive` does.
    HighsMipSearchDiveReliabilityResets,
    // `DISCOPT_HIGHS_NODE_ITER_LIMIT`: node iteration limits set, and search LP
    // solves that ended at an iteration limit.
    HighsMipSearchIterLimitSet,
    HighsMipSearchIterLimitHits,
    // `DISCOPT_HIGHS_RESTART`: HiGHS's `performRestart` at the root (after the root's
    // fixings) and in the tree (the huge-tree estimate), and restarted solves that
    // improved on the incumbent.
    HighsRestartsRoot,
    HighsRestartsTree,
    HighsRestartImproved,
    // `DISCOPT_HIGHS_RESTART`: LP cut rows carried across restarts as model rows, and
    // those left out because the incumbent violates them.
    HighsRestartCutsCarried,
    HighsRestartCutsDropped,
    // `DISCOPT_HIGHS_RESTART`: restarted searches seeded with the earlier search's
    // pseudocosts, and restarted roots whose separation rounds were capped.
    HighsRestartPscostCarried,
    // #2868: searches forked onto several threads (`highs_env::tree_par`), and the
    // lockstep epochs they ran.
    HighsTreeForks,
    HighsTreeEpochs,
    HighsRestartRoundsCapped,
    // `DISCOPT_HIGHS_RESTART_ROUND_EXTEND`: restarted roots that separated past the cap
    // because the rounds it allows left their bound unmoved.
    HighsRestartRoundsExtended,
    // `DISCOPT_HIGHS_RESTART`: carried cuts that survived the restart's presolve and
    // entered the root's cut pool (`moveCutsToPool`).
    HighsRestartCutsPooled,
    // `DISCOPT_HIGHS_RESTART`: the most model rows a restarted search started from
    // (a maximum, not a sum; carried cuts belong in the cut pool, not the model).
    HighsRestartModelRowsMax,
    // `DISCOPT_HIGHS_RESTART_CLIQUE_SUBST` (#2452): clique-table substitutions handed
    // to restarts' re-presolves as equations.
    HighsRestartCliqueSubst,
    // Diagnostic: clique-table substitutions at the top-level search starts (summed).
    HighsCliqueSubstAtSearchStart,
    // Top-level root reduced-cost fixings made against `objective_cutoff` (a restart's
    // carried incumbent value) where no incumbent was as good.
    RootRcFixedByCutoff,
    // `DISCOPT_HIGHS_LURKING_REDCOST` (#2452): lurking root reduced-cost bounds stored
    // (entries at the end of the root), and bounds applied from the store at the root
    // rounds, at the search start, and on tree incumbents.
    HighsLurkingStored,
    HighsLurkingAppliedRoot,
    HighsLurkingAppliedStart,
    HighsLurkingAppliedTree,
    // `DISCOPT_MILP_SYM_LEX`: verified formulation automorphisms, candidates
    // checked, and the lexicographic-leader rows appended.
    MilpSymLexGenerators,
    MilpSymLexTried,
    MilpSymLexRows,
    // `DISCOPT_MILP_ORBITOPE`: verified full integer orbitopes, their columns, and
    // the bound changes their column-lex propagation made.
    MilpOrbitopes,
    MilpOrbitopeColumns,
    MilpOrbitopeFixings,
    // Orbitopes whose column indices do not ascend: only `DISCOPT_MILP_ORBITOPE_ANY_ORDER`
    // finds them (#2795).
    MilpOrbitopesReordered,
    MilpSymDynGenerators,
    MilpSymDynFixings,
    MilpSymDynNodes,
    // `DISCOPT_MILP_SYM_ORBITAL`: verified generators handed to orbital reduction,
    // nodes it ran at, and the bound changes it made.
    MilpSymOrbGenerators,
    MilpSymOrbNodes,
    MilpSymOrbFixings,
    // `DISCOPT_MILP_SYM_ORBITAL_CLOSURE` (#2674): group elements the orbital reduction
    // took in place of its generators, and groups over the cap (generators kept).
    MilpSymOrbClosureElements,
    MilpSymOrbClosureTooLarge,
    // Structural columns marked symmetry-broken by the search's root box (their
    // generators are not used by orbital reduction).
    MilpSymOrbBrokenCols,
    // Bound changes of orbital fixing on the global domain at the search's root.
    MilpSymOrbGlobalFixings,
    MilpSymOrbRootSymmetrized,
    MilpSymDeepSteps,
    MilpSymDeepFound,
    // Formulation-symmetry detections run by a node search (#2720: deferred to it, so 0
    // for a solve the root closes).
    MilpSymDetections,
    // Strong-branching children that got symmetry reductions
    // (`DISCOPT_HIGHS_SYM_SB_CHILDREN`).
    MilpSymSbChildren,
    // `DISCOPT_MILP_ORBITOPAL`: nodes dynamic orbitopal fixing ran at, and the bound
    // changes it made (orbitopes found are `MilpOrbitopes`).
    MilpOrbitopalNodes,
    MilpOrbitopalFixings,
    // #2107: noise-floor entries relaxed into their row's slack instead of
    // withdrawing the certificate.
    MilpNoiseEntriesRelaxed,
    // #2897 (`DISCOPT_MILP_NOISE_PROBE`): binary coefficients tightened over the probed
    // box, in solves the tiny-entry gate would otherwise have decertified.
    MilpNoiseProbeCoefs,
    // Big-M rows whose side was relaxed by its own rounding (`widen_cancelling_rows`).
    MilpCancellingRowsWidened,
    // `settle_assignments`: solves whose incumbent missed a row once its integers were
    // moved to the right-hand side, and integer assignments then excluded.
    MilpExitAssignmentsChecked,
    MilpExitAssignmentsExcluded,
    // #2223: the subset of those relaxed only because the caller marked the row
    // relaxable (`MilpOptions::relaxable_rows`): their row total exceeded the
    // unmasked absolute cap.
    MilpNoiseEntriesRelaxedMasked,
    // #2107: c-MIR candidates the root separator returned (before selection).
    SepCmirCuts,
    Phase1ViolLe1Expand,
    Phase1ViolLe100Expand,
    Phase1ViolGt100Expand,
    // ... and, for a violating solve, whether the ratio test's OWN (incrementally
    // maintained) x_B was already outside the box, or was clean and had merely
    // drifted away from what the basis actually holds. Different repairs.
    // #956 T2': mid-window exact re-derivations of x_B (DISCOPT_PRIMAL_XB_REFRESH).
    XbMidRefresh,
    Phase1IncrAlsoViolates,
    Phase1DriftDominates,
    Phase1ViolUnexplained,
    Phase1NoIncrXb,
    // #956 T2': the EXPAND-free re-solve of a cold primal that failed to decide,
    // and how many of those reached a terminal certificate instead of failing again.
    EntryDense,
    EntryCols,
    EntryColsWarm,
    // Bounds-audit refusals (`LpAuditBoundsFail`) split by the primal entry point
    // the solve came through (`solve_lp_scaled`, `solve_lp_cols`,
    // `solve_lp_cols_warm`, anything else).
    LpAuditBoundsFailDense,
    LpAuditBoundsFailCols,
    LpAuditBoundsFailColsWarm,
    LpAuditBoundsFailOther,
    // Root cut-loop accounting: rounds executed, and how many of them re-optimized
    // from the previous round's optimal basis instead of cold-solving the augmented
    // LP. Every round after the first must be warm; a gap between the two means the
    // loop is paying a fresh primal phase-1 per cut round (measured on the
    // `rsyn0840m` OA master: 14 cold root solves = 23.1 s of a 24.2 s cut loop).
    RootCutRounds,
    RootCutWarmReopt,
    // Root cut cleanup: cuts separated at the root vs. cuts still in the LP after
    // the slack ones are dropped. `Kept == Generated` means the cleanup found
    // nothing to remove -- either every cut is tight at the final root solution or
    // the dependency closure held them all -- and the per-node row count is the
    // full separation output.
    RootCutsGenerated,
    RootCutsKept,
    RootCutsSubstDropped,
    SubstDropNoSlack,
    SubstDropNoPrior,
    SubstDropDegenerate,
    SubstDropTooLong,
    SubstDropDynamism,
    SubstDropUnbounded,
    SubstDropNonFinite,
    // Why a warm DUAL re-optimize was refused, forcing the primal fallback. On the
    // `rsyn0840m` OA master with a real root cut pool, 588 of 589 node LPs took the
    // primal path at 556 pivots each -- these separate "the shape is wrong" from
    // "the basis is singular" from "the basis is dual-infeasible".
    DualPrepRejectShape,
    DualPrepRejectSingular,
    // #2796: a warm start the LP dive's solver completed to a basis with logicals (its columns
    // were dependent, or not one per row).
    WarmBasisCompletions,
    // Kernel node LPs whose scaled optimum missed the audit on the original data and were
    // finished on the original LP (`dual::cleanup_unscaled`), and those that decided the LP.
    UnscaledCleanups,
    UnscaledCleanupsDecided,
    DualPrepRejectDualInf,
    // #1510: a nonbasic column parked at an INFINITE bound (no vertex value).
    DualPrepRejectInfBound,
    // `SimplexOptions::dual_phase1`: what happened to a warm start refused as dual
    // infeasible (HiGHS `HEkkDual::solve`'s phase choice). `Phase1` runs dual phase 1
    // on the artificial-bound LP and `Phase1Ok` reached a basis the true LP accepts;
    // `Shift` re-solved with shifted costs (`correctDualInfeasibilities`) and
    // `ShiftOk` cleaned that up to a true optimum; `Legacy` fell to the primal warm
    // solve the start used to take. `Free`: a nonbasic free column was infeasible.
    DualInfStart,
    DualInfStartPhase1,
    DualInfStartPhase1Ok,
    DualInfStartShift,
    DualInfStartShiftOk,
    DualInfStartFree,
    DualInfStartLegacy,
    // `SimplexOptions::dual_iter_limit_exit`: a warm dual run that spent the solve's
    // whole `max_iter` returned `IterLimit` instead of a cold re-solve.
    DualIterLimitExit,
    // `SimplexOptions::objective_bound`: exact dual-objective checks run (the loop's
    // objective had passed the bound), and the dual runs they stopped.
    DualObjBoundChecks,
    DualObjBoundExit,
    // A node LP stopped at the objective bound: proved above the cutoff by the safe
    // bound (pruned), or not (re-solved without the bound).
    NodeLpObjBoundProved,
    NodeLpObjBoundRefused,
    // #2212: a start whose `col_status` and `basic_vars` disagree (a column marked
    // BASIC but unlisted, listed twice, or listed but not marked BASIC). Counted
    // apart from `DualPrepRejectShape` (which it also bumps) so a panel can show the
    // check never fires on a real caller.
    DualPrepRejectInconsistent,
    // #1510: the primal warm entry (`run_warm`) refusing the same malformed start.
    PrimalWarmRejectInfBound,
    DualPrepAccept,
    // #1935 `SimplexOptions::warm_flip_boxed`: nonbasic boxed columns moved to their
    // other bound to make a dual-infeasible warm start dual-feasible, and the starts
    // accepted only because of such a move (a subset of `DualPrepAccept`). Zero with
    // the option off; the pair says whether the repair engaged (CLAUDE.md §6).
    DualPrepFlipColumns,
    DualPrepFlipAccepts,
    // #1935: `Optimal` solves of an equilibrated LP whose unscaled point fails the
    // audit against the ORIGINAL LP, and how many of those the unscaled retry then
    // decided. The rest return `Numerical`. A false `Optimal` the scaled audit
    // let through is exactly what the first counter counts (CLAUDE.md §6).
    ScaledOptimalOriginalAuditFail,
    ScaledOptimalUnscaledRetryDecided,
    // #2125: cold CSC solves carrying a finite bound >= 1e10 that took the
    // huge-box relaxation, how many it decided, and how many fell back to the
    // ordinary solve of the original LP. Armed = Decided + FellBack (CLAUDE.md §6).
    HugeBoxRelaxArmed,
    HugeBoxRelaxDecided,
    HugeBoxRelaxFellBack,
    // #2125: on those LPs, cold `Numerical` exits re-optimized warm by the dual
    // simplex from their own (dual-feasible) basis, and how many that decided.
    HugeBoxDualCleanupAttempts,
    HugeBoxDualCleanupRescues,
    // #2236 (`DISCOPT_LP_PRIMAL_DUAL_CLEANUP`): cold primal solves the final audit
    // refused on a BOUNDS excursion, re-optimized warm by the dual simplex from
    // the refused basis. Attempts = PrepRefused + (warm solves run); Rescues counts
    // the warm solves that returned an audited `Optimal` (CLAUDE.md §6).
    PrimalDualCleanupAttempts,
    PrimalDualCleanupPrepRefused,
    PrimalDualCleanupRescues,
    // ...and the warm `Optimal`s whose point passed the audit but whose value the
    // weak-duality check (`dual_value_certifies_cols`) did not certify (PR #2256).
    PrimalDualCleanupValueRejected,
    // ...and the accepted ones whose value only the projected dual (`project.rs`,
    // free-column reduced costs made exactly zero) certified (#2236).
    PrimalDualCleanupProjectedAccepts,
    // #2125: active-huge-bound solves by fixing the column and removing the rows
    // it makes slack (`solve_huge_active_fixed`), and how many it certified.
    HugeBoxFixActiveAttempts,
    HugeBoxFixActiveDecided,
    // #2125: `Rows` audit residuals forgiven because a singleton column (a row
    // slack) absorbs them within its own representability (`singleton_absorbs`).
    AuditRowsSingletonAbsorbed,
    // #2163: `ScaledProblem` solves that ended `Numerical` on the equilibrated
    // matrix and were re-solved on the original one (the #649 recovery), and how
    // many of those retries decided the LP. Zero retries on a run means the path
    // never fired (CLAUDE.md §6).
    ScaledNumericalUnscaledRetry,
    ScaledNumericalUnscaledRetryDecided,
    // #2163: `ScaledProblem` solves still `Numerical` after the unscaled retry that
    // were re-solved by the dual simplex from an all-logical basis, and how many of
    // those it decided with a certificate checked on the original LP (CLAUDE.md §6).
    LogicalBasisDualAttempts,
    LogicalBasisDualDecided,
    // #1945: integral MILP-driver vertices (node LP or dive) whose original rows
    // verify but whose original columns miss their bounds, refused as incumbents
    // by `incumbent_verified` (defense in depth behind `ScaledProblem::verify`).
    DriverIncumbentBoundsRefused,
    // #2163: integral vertices whose rows/bounds hold as computed but not at their
    // integral realisation (integers rounded), refused by `incumbent_verified`;
    // the fixed-integer polish re-solves those, and how many it turned into a
    // verified incumbent (CLAUDE.md §6: Attempts > 0 shows the path fired).
    DriverIncumbentSnapRefused,
    DriverPolishAttempts,
    DriverPolishVerified,
    // #2774: integral vertices whose verified rounding costs more than the node's LP
    // bound by more than the gap tolerance, handed back open with a branch hint
    // instead of closing the node on the rounded incumbent.
    DriverIncumbentRoundedGapOpen,
    // #2773: undecided spatial nodes with every integer column fixed handed to the
    // caller's exact box-emptiness proof, and how many it proved empty (fathomed).
    SpatialBoxProofCalls,
    SpatialBoxProofEmpty,
    // #1008 LU fill-in. Accumulated over every SPARSE `factorize_sparse` call:
    // the nonzero count of the basis handed in (`LuBasisNnz`), the nonzero count
    // of the `L`+`U` that came out (`LuFactorNnz`), and the call count
    // (`LuSparseFactorizations`). `LuFactorNnz / LuBasisNnz` is the fill ratio —
    // the quantity that sets the cost of ALL THREE of the LU hot spots at once
    // (refactorize, each FT update, and every ftran/btran), so it separates "we
    // refactorize too often" from "each factor is far denser than it should be".
    // Sparse factorizations done in place on the held factor (feral 0.23
    // `refactor_markowitz`); a subset of `LuSparseFactorizations`.
    LuInPlaceRefactors,
    LuSparseFactorizations,
    LuBasisNnz,
    LuFactorNnz,
    // #1008 D3: the DUAL loop's refactorizations. Previously invisible — the
    // `Refactorizations`/`Refac*` counters above are incremented only by the
    // primal loop, so on an LP the dual solved outright the profile showed 100+
    // `LuSparseFactorizations` against zero refactorization events and the cost
    // could not be attributed to a trigger. `DualRefacCap` is the fixed-interval
    // cap (`DISCOPT_LP_REFAC_INTERVAL`), `DualRefacFtFail` a failed FT update.
    DualRefactorizations,
    DualRefacCap,
    DualRefacFtFail,
    // #2705: refactorizations due to HiGHS's synthetic clock (the solve ticks since
    // the build reached the build's own; `DISCOPT_LP_REFAC_SYNTHETIC_CLOCK`) and to its
    // update limit (5000 updates), in the dual loop and in the primal loops.
    DualRefacClock,
    DualRefacUpdateLimit,
    RefacClock,
    RefacUpdateLimit,
    // Why GMI separation produced nothing. `separate_gomory_cols` had FIVE
    // uncounted early returns, so a panel that never once looked at a tableau row
    // reported "0 cuts" — indistinguishable from "looked and found none". That is
    // exactly the CLAUDE.md §6 failure mode, and it hid the short-basis export
    // defect (A0'.1) for weeks: on `neos-2624317-amur` every call bailed at
    // `basic_vars.len() != m` and the instrument said nothing. `SepGomoryCalls` is
    // the denominator; a healthy run has calls > 0 and the four refusal counters
    // small against it.
    SepGomoryCalls,
    SepGomoryShortBasis,
    // highs-parity P4.4: a short basis completed with unit columns of its
    // structurally unmatched rows (`DISCOPT_MILP_ROOT_GMI_REPAIR`), then separated.
    SepGomoryBasisCompleted,
    // highs-parity P4.3 entry: GMI cuts refused by the separator's numerical gates.
    SepGomoryRejectNonFinite,
    SepGomoryRejectTiny,
    SepGomoryRejectMagnitude,
    SepGomoryRejectDynamism,
    // #2788: the rounding of the tableau row is as large as the cut itself.
    SepGomoryRejectRounding,
    // #2788: cuts whose side was relaxed for the rounding of large cancelling terms, by
    // site (convex kernel rewrite, native MILP rewrite, MIR), and cuts dropped because
    // that rounding sat on a column with no finite bound, which no relaxation covers.
    KernelSubstRoundingRelaxed,
    SubstRoundingRelaxed,
    SepMirRoundingRelaxed,
    KernelSubstRoundingDropped,
    SubstRoundingDropped,
    // highs-parity P4.4: a cut's slack coefficient rewritten through the row its
    // slack column actually sits in, where `ns + r` is not row `r`'s own slack.
    SubstSlackByColumn,
    SepGomorySingular,
    SepGomoryFtranFail,
    SepGomoryBtranFail,
    // #1236 (review finding 4): the density of what the separator actually emits.
    // Keeping a tiny coefficient whose range is unbounded -- which soundness
    // requires, since it cannot be charged to the rhs -- makes a cut denser than
    // the old (unsound) skip did. `SepGomoryCutNnz / SepGomoryCutsEmitted` is the
    // mean nonzeros per emitted cut, so that cost is a measurement rather than an
    // argument. Both are needed: the ratio is meaningless without its denominator.
    SepGomoryCutsEmitted,
    SepGomoryCutNnz,
);

/// Add `n` to a counter (for accumulated quantities such as nonzero counts,
/// where [`incr`]'s +1 is not the datum). Same enable-gating as [`incr`].
#[inline(always)]
pub fn incr_by(c: Ctr, n: u64) {
    if enabled() {
        CVALS[c as usize].fetch_add(n, Ordering::Relaxed);
        CTOTALS[c as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// Keep the **maximum** `v` ever recorded on a counter, rather than a sum. For
/// extremal quantities (the longest degenerate pivot run, #1013) a total is
/// meaningless — summing run lengths across solves says nothing about whether any
/// single solve stalled. Same enable-gating as [`incr`].
#[inline(always)]
pub fn record_max(c: Ctr, v: u64) {
    if enabled() {
        CVALS[c as usize].fetch_max(v, Ordering::Relaxed);
        CTOTALS[c as usize].fetch_max(v, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn incr(c: Ctr) {
    if enabled() {
        CVALS[c as usize].fetch_add(1, Ordering::Relaxed);
        CTOTALS[c as usize].fetch_add(1, Ordering::Relaxed);
    }
}

#[inline(always)]
fn record(p: Phase, nanos: u64) {
    let i = p as usize;
    PCOUNT[i].fetch_add(1, Ordering::Relaxed);
    PNANOS[i].fetch_add(nanos, Ordering::Relaxed);
}

/// Add `d` to `phase` when profiling is on: for a span measured before a
/// [`begin_solve`] that would reset an RAII [`Timer`]'s record.
pub fn record_phase(phase: Phase, d: std::time::Duration) {
    if enabled() {
        record(phase, d.as_nanos() as u64);
    }
}

/// RAII timer that accumulates elapsed time to `phase` on drop. A no-op (no
/// `Instant::now`) when profiling is disabled.
pub struct Timer {
    phase: Phase,
    start: Option<Instant>,
}

impl Timer {
    #[inline(always)]
    pub fn new(phase: Phase) -> Self {
        Self {
            phase,
            start: if enabled() {
                Some(Instant::now())
            } else {
                None
            },
        }
    }
}

impl Drop for Timer {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(s) = self.start {
            record(self.phase, s.elapsed().as_nanos() as u64);
        }
    }
}

/// Reset the per-`dump` accumulators (e.g. between solves).
///
/// Deliberately leaves `CTOTALS` alone. `milp_driver` calls this at the start of
/// every MILP sub-solve, so clearing the run totals here silently zeroed them
/// mid-run: a counter incremented before the last sub-solve read back as 0, and
/// "0" reads as "this path never executed". That cost a wrong conclusion twice
/// (#956 T1 and again in the T6 fired-check), which is why the totals now survive
/// both [`dump`] and this. Use [`reset_totals`] to clear them on purpose.
pub fn reset() {
    for a in PCOUNT.iter().chain(PNANOS.iter()).chain(CVALS.iter()) {
        a.store(0, Ordering::Relaxed);
    }
}

/// Clear the run totals as well — the deliberate "start a new measurement" reset,
/// called only by an instrument that owns the whole process.
pub fn reset_totals() {
    reset();
    for a in CTOTALS.iter() {
        a.store(0, Ordering::Relaxed);
    }
}

/// Current value of a counter. Mainly for tests/observability: lets a caller
/// read a counter (e.g. [`Ctr::DualStallTrips`]) without going through [`dump`]
/// (which prints to stderr and resets). Reads 0 when profiling was never enabled,
/// since [`incr`] only accumulates while [`enabled`] holds.
#[inline]
pub fn counter(c: Ctr) -> u64 {
    CVALS[c as usize].load(Ordering::Relaxed)
}

/// Every counter as `(name, value)`, without printing or resetting.
///
/// [`dump`] writes to stderr and zeroes the accumulators, which makes it unusable
/// as a measurement instrument for a caller that wants the numbers back (the #956
/// follow-through needs the verdict histogram in Python). This returns them.
pub fn counter_snapshot() -> Vec<(&'static str, u64)> {
    (0..NC)
        .map(|i| (CNAMES[i], CTOTALS[i].load(Ordering::Relaxed)))
        .collect()
}

/// Set while a test holds profiling on via [`set_enabled`]. While it is set,
/// [`init_from_env`] leaves `ENABLED` alone, so a solve running on a sibling test
/// thread cannot switch the measurement off underneath the test that armed it.
///
/// Deliberately one-directional: `set_enabled(true)` raises it, `set_enabled(false)`
/// clears it. A test that arms the counters through the env var instead (the
/// `DISCOPT_PROFILE` route, which some driver tests need because they measure the
/// driver's own `init_from_env` path) is therefore unaffected. Such a test lives in
/// `tests/`, its own process; a lib test must not write the variable
/// (`no_lib_test_writes_discopt_profile`).
#[cfg(test)]
static TEST_OVERRIDE: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// Raised on the one thread that called `set_enabled(true)`. While
    /// `TEST_OVERRIDE` is up, [`enabled`] consults this instead of `ENABLED`, so
    /// the override arms the owner's thread and nobody else's. See [`enabled`] for
    /// why the global flag alone let sibling tests inflate a measurement.
    static TEST_OWNS_MEASUREMENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Force the profiling flag on/off. Test-only: production toggles it exactly once
/// via [`init_from_env`]. Exposed so a Rust test can deterministically observe a
/// [`counter`] without setting the `DISCOPT_PROFILE` env var process-wide.
///
/// `true` also raises [`TEST_OVERRIDE`], which keeps a concurrent solve's
/// `init_from_env` from disarming the measurement; `false` clears it and restores
/// the ordinary env-driven behaviour.
#[cfg(test)]
pub fn set_enabled(on: bool) {
    TEST_OWNS_MEASUREMENT.with(|owns| owns.set(on));
    TEST_OVERRIDE.store(on, Ordering::Relaxed);
    ENABLED.store(on, Ordering::Relaxed);
}

/// Process-wide lock every test that calls [`set_enabled`] or reads a [`counter`]
/// must hold.
///
/// `ENABLED` and the counter arrays are global, and `cargo test` runs the suite
/// on a thread pool: without this, one test's closing `set_enabled(false)` lands
/// in the middle of another's measurement and the second reads 0. That is exactly
/// the CLAUDE.md #6 failure mode — an instrument that silently measures nothing —
/// and it is why it is a lock rather than a retry.
#[cfg(test)]
pub static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Acquire [`TEST_LOCK`], ignoring poisoning (a failed test elsewhere must not
/// cascade into unrelated failures here).
#[cfg(test)]
pub fn test_guard() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Print the accumulated table to stderr when profiling is enabled, then reset.
pub fn dump() {
    if !enabled() {
        return;
    }
    eprintln!("--- MILP phase profile (count, total ms) ---");
    for i in 0..NP {
        let c = PCOUNT[i].swap(0, Ordering::Relaxed);
        let ns = PNANOS[i].swap(0, Ordering::Relaxed);
        if c == 0 {
            continue;
        }
        eprintln!(
            "  {:<14} {:>9} calls {:>10.2} ms",
            PNAMES[i],
            c,
            ns as f64 / 1e6
        );
    }
    eprintln!("--- simplex pivot categorization ---");
    for i in 0..NC {
        let v = CVALS[i].swap(0, Ordering::Relaxed);
        eprintln!("  {:<18} {:>10}", CNAMES[i], v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `DISCOPT_PROFILE=0` must mean OFF.
    ///
    /// The flag armed on mere *presence*, so the one value a careful caller would
    /// export to suppress the instrument turned it on. The cost is not cosmetic:
    /// the instrument adds an `Instant::now()` per phase and an atomic per
    /// counter, so a timing panel that set `DISCOPT_PROFILE=0` for hygiene was
    /// timing the instrument too, and its numbers were not the numbers it
    /// reported (CLAUDE.md §9). Caught doing that to a root-cut graduation panel
    /// on 2026-09-05.
    ///
    /// Calls the real predicate against the real variable -- asserting a
    /// re-typed copy of the rule would pass even if the shipped rule were
    /// deleted. Holds [`TEST_LOCK`] because it mutates process-global state that
    /// every sibling solve's `init_from_env` reads, and restores the prior value
    /// on the way out so it cannot leak into the rest of the suite.
    /// A sibling thread's work must not land in the measuring thread's counters.
    ///
    /// Before the thread-scoped override, `set_enabled(true)` left `ENABLED` true
    /// process-wide, so every concurrent solve on `cargo test`'s pool incremented
    /// the same globals and the owner read its own events *plus* theirs. This is
    /// the exact shape that made CI's root-cut-round test see 20 rounds when it
    /// asked for 12. Fails before the fix, passes after.
    #[test]
    fn a_sibling_threads_counters_do_not_land_in_this_threads_measurement() {
        let _guard = test_guard();
        set_enabled(true);
        reset();

        let sibling = std::thread::spawn(|| {
            // No `set_enabled` here: this thread is a bystander, exactly like a
            // test that merely runs a solve while another test is measuring.
            let mut n = 0;
            for _ in 0..1000 {
                incr(Ctr::RootCutRounds);
                n += 1;
            }
            n
        });
        let emitted: u32 = sibling.join().expect("sibling panicked");

        let mine = counter(Ctr::RootCutRounds);
        set_enabled(false);

        // §6: prove the sibling actually ran, or "0 stray counts" is vacuous.
        assert_eq!(emitted, 1000, "the sibling never emitted anything");
        assert_eq!(
            mine, 0,
            "{mine} of the sibling's 1000 increments leaked into this thread's \
             measurement; a counter test would read its own events plus theirs"
        );
    }

    #[test]
    fn discopt_profile_zero_means_off_not_on() {
        let mut checked = 0;
        for (v, want) in [
            ("", false),
            ("0", false),
            ("false", false),
            ("FALSE", false),
            ("no", false),
            (" 0 ", false),
            ("1", true),
            ("true", true),
            ("yes", true),
            ("2", true),
        ] {
            assert_eq!(
                arms_profiling(v),
                want,
                "DISCOPT_PROFILE={v:?} should arm profiling = {want}"
            );
            checked += 1;
        }
        // Unset is the `Err(_) => false` arm of `env_arms_profiling`; the flag audit
        // (`test_1345_flag_retirement_audit.py`) pins that default to off, and
        // `init_from_env_does_not_disarm_an_explicit_test_override` exercises it.
        // §6: the probe must prove it fired rather than report a silent pass.
        assert_eq!(checked, 10, "the value table was not walked");
    }

    /// No test in this crate may write `DISCOPT_PROFILE` into the process
    /// environment.
    ///
    /// The lib tests share one process. Every MILP solve enters through
    /// `begin_solve` -> `init_from_env`, which stores the env var's verdict in the
    /// global `ENABLED`. The value-table test above used to `set_var` it to `1`, so a
    /// solve on a sibling thread inside that window armed `ENABLED` with no
    /// `TEST_OVERRIDE` up, and the flag stayed on after the test ended. The next
    /// counter test then calls `reset()` before `set_enabled(true)` (the order ~34
    /// tests use), and any sibling solve's increment in that gap landed in its
    /// measurement. Observed as `dual_steepest_edge_matches_devex_from_a_slack_basis`
    /// reading `DualDseSolves = 1` on its Devex arm (2 failures in 60 stressed runs,
    /// the same leak also hitting `sparse_dual_solves_agree_with_the_dense_solves_on_every_captured_lp`).
    /// `TEST_LOCK` cannot cover it: the solve that reads the env var never takes it.
    ///
    /// A test that needs the env-armed route belongs in `tests/`, which Cargo runs
    /// as a separate process per file (`tests/row_side_round_root.rs` does this).
    #[test]
    fn no_lib_test_writes_discopt_profile() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        // Built from parts so this test's own source does not match.
        let needles = [
            ["set_var(\"", "DISCOPT_PROFILE"].concat(),
            ["remove_var(\"", "DISCOPT_PROFILE"].concat(),
        ];
        let mut stack = vec![root];
        let mut scanned = 0usize;
        let mut hits = Vec::new();
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("read src dir") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text = std::fs::read_to_string(&path).expect("read source file");
                    scanned += 1;
                    for (k, line) in text.lines().enumerate() {
                        if needles.iter().any(|n| line.contains(n.as_str())) {
                            hits.push(format!("{}:{}", path.display(), k + 1));
                        }
                    }
                }
            }
        }
        // §6: an empty walk would pass vacuously.
        assert!(scanned > 50, "scanned only {scanned} source files");
        assert!(
            hits.is_empty(),
            "a lib test writes DISCOPT_PROFILE process-wide; a sibling solve then \
             arms the global profiler and leaks counts into other tests: {hits:?}"
        );
    }

    /// `init_from_env` must not disarm a measurement a test explicitly armed.
    ///
    /// Every MILP solve calls `init_from_env` on entry and `cargo test` runs the
    /// suite on a thread pool, so before the `TEST_OVERRIDE` yield an unrelated
    /// driver test on a sibling thread would switch `ENABLED` back off in the
    /// middle of a counter-based probe, which then read 0 and failed as "this
    /// path never executed" (CLAUDE.md §6). `TEST_LOCK` cannot cover that: the
    /// clobbering test never touches the profile API, it just runs a solve.
    ///
    /// Asserted deterministically rather than by racing threads: the clobber is a
    /// plain `init_from_env` call, so calling it directly is the same event.
    #[test]
    fn init_from_env_does_not_disarm_an_explicit_test_override() {
        let _guard = test_guard();
        // Precondition, or the test proves nothing: with the override cleared,
        // `init_from_env` really does drive the flag from the (unset) env var.
        set_enabled(false);
        assert!(
            std::env::var_os("DISCOPT_PROFILE").is_none(),
            "this test reads the unset-env behaviour; DISCOPT_PROFILE is set"
        );
        ENABLED.store(true, Ordering::Relaxed);
        init_from_env();
        assert!(
            !enabled(),
            "without an override, init_from_env must follow the env var"
        );

        set_enabled(true);
        init_from_env();
        assert!(
            enabled(),
            "init_from_env disarmed an explicit set_enabled(true) -- a concurrent \
             solve would silently zero a counter-based probe"
        );
        set_enabled(false);
        assert!(!enabled(), "set_enabled(false) must clear the override");
    }

    /// The other half of the same hazard: `begin_solve` must not CLEAR the
    /// counters of a measurement a test armed.
    ///
    /// The driver resets the per-run counters on entry to every solve. Under the
    /// test thread pool that meant a sibling test's solve zeroed an armed probe
    /// mid-measurement, and the probe read 0 -- indistinguishable from "the code
    /// under test never ran". Observed as a ~2-in-3 flake on the root-cut cleanup
    /// test, whose `RootCutsGenerated` came back 0 while `RootCutRounds` was
    /// non-zero.
    #[test]
    fn begin_solve_does_not_clear_counters_under_a_test_override() {
        let _guard = test_guard();
        assert!(
            std::env::var_os("DISCOPT_PROFILE").is_none(),
            "this test reads the unset-env behaviour; DISCOPT_PROFILE is set"
        );

        // Precondition: with no override, `begin_solve` really does clear.
        set_enabled(false);
        set_enabled(true);
        incr_by(Ctr::RootCutRounds, 7);
        assert_eq!(counter(Ctr::RootCutRounds), 7, "counter did not record");
        set_enabled(false);
        // `set_enabled(false)` dropped the override but also `ENABLED`; the value
        // stays in CVALS, which is what `begin_solve` clears.
        begin_solve();
        assert_eq!(
            counter(Ctr::RootCutRounds),
            0,
            "without an override, begin_solve must clear the run counters"
        );

        set_enabled(true);
        incr_by(Ctr::RootCutRounds, 5);
        assert_eq!(counter(Ctr::RootCutRounds), 5);
        begin_solve();
        assert_eq!(
            counter(Ctr::RootCutRounds),
            5,
            "begin_solve cleared an armed test's counters -- a concurrent solve \
             would make the probe read 0 and look like dead code"
        );
        set_enabled(false);
        reset();
    }
}
