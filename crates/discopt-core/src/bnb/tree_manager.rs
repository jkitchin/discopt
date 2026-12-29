//! TreeManager — orchestrates the B&B search loop.

use std::collections::HashMap;

use crate::bnb::branching::{
    create_children, create_children_complementarity, create_children_spatial,
    create_children_spatial_int, is_integer_feasible, select_branch_variable,
    select_branch_variable_pseudocost, select_spatial_branch_variable,
    select_spatial_integer_branch_variable, select_spatial_score_variable, select_unbounded_branch,
    spatial_box_is_tight, BranchDecision, Pseudocosts, ScoreTerm, VarBranchInfo,
};
use crate::bnb::node::{Node, NodeId, NodeLineage, NodeStatus};
use crate::bnb::pool::{NodePool, SelectionStrategy};

/// Any imported bound at or above this is the orchestrator's *failure/exclusion
/// sentinel* (`INFEASIBILITY_SENTINEL = 1e30` in `python/discopt/constants.py`),
/// not a bound the relaxation proved. Mirrors `SENTINEL_THRESHOLD` there; keep
/// the two in sync.
pub(crate) const SENTINEL_THRESHOLD: f64 = 1e29;

/// Refuse to let a *failure* sentinel become a node's `local_lower_bound`
/// (see `TreeManager::import_results`). Bound-changing — a node that used to
/// prune as "dominated" on the sentinel is now branched or floored — so it
/// shipped behind a flag per CLAUDE.md §5 and **graduated to default ON** on the
/// differential panel below. `DISCOPT_TREE_SENTINEL_PRUNE_GUARD=0` is the
/// opt-out, kept so the legacy path stays A/B-able.
///
/// Graduation panel (2026-09-20, 63 MINLPLib instances, 20 s each, interleaved
/// OFF/ON, 340 executed checks):
/// * *cert-clean* — 0 violations: no bound above its reference optimum, no
///   certified objective below a proven optimum, no solution on a proven
///   infeasible instance, no objective drift > 1e-4. Certified 49/63 in **both**
///   arms; `CERT_GAINED=[] CERT_LOST=[]`.
/// * *cost* — 5/63 instances changed node count, +570 nodes total (11284 →
///   11854) for +0.6 s total wall (349.7 s → 350.3 s). Four of the five sit at
///   the 20 s limit, where node count measures throughput rather than work, and
///   two of those improved their dual bound (`casctanks` 6.041 → 6.250,
///   `tanksize` 1.26600 → 1.26629). Among the instances that *terminate*,
///   exactly one moved: `ex14_1_9`, 5 → 11 nodes, same objective, same
///   certificate, 0.2 s in both arms.
///
/// §5's *net-positive* bar does not gate this one: it exists for bound-tightening
/// features (the `DISCOPT_CUT_INHERIT` lesson), and this is a soundness guard,
/// which §1 governs. The measured price of refusing to certify a subtree that was
/// never bounded is 6 nodes across the corpus.
fn sentinel_prune_guard() -> bool {
    // The env read latches in a `OnceLock`, so a test process could otherwise
    // only ever observe one arm — and the regression IS the difference between
    // the arms, so both must run in the same binary. Hence a test-only
    // thread-local override, compiled out of release builds.
    #[cfg(test)]
    if let Some(v) = test_guard_override::get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // Default ON: only an explicit `=0` takes the legacy path.
        !std::env::var("DISCOPT_TREE_SENTINEL_PRUNE_GUARD").is_ok_and(|v| v.trim() == "0")
    })
}

#[cfg(test)]
mod test_guard_override {
    use std::cell::Cell;
    thread_local! {
        static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    }
    pub(super) fn get() -> Option<bool> {
        OVERRIDE.with(|c| c.get())
    }
    /// Forces `sentinel_prune_guard()` on the current thread until dropped.
    pub(super) struct Scoped(Option<bool>);
    impl Scoped {
        pub(super) fn new(v: bool) -> Self {
            Scoped(OVERRIDE.with(|c| c.replace(Some(v))))
        }
    }
    impl Drop for Scoped {
        fn drop(&mut self) {
            OVERRIDE.with(|c| c.set(self.0));
        }
    }
}

/// A batch of nodes exported for relaxation evaluation.
#[derive(Debug)]
pub struct ExportBatch {
    /// Lower bounds for each node: `[N][n_vars]`.
    pub lb: Vec<Vec<f64>>,
    /// Upper bounds for each node: `[N][n_vars]`.
    pub ub: Vec<Vec<f64>>,
    /// Node IDs corresponding to each row.
    pub node_ids: Vec<NodeId>,
    /// Parent NLP solutions for warm-starting: `[N][n_vars]` (None if root).
    pub parent_solutions: Vec<Option<Vec<f64>>>,
}

/// Result of evaluating a single node's relaxation.
#[derive(Debug)]
pub struct NodeResult {
    /// Which node this result belongs to.
    pub node_id: NodeId,
    /// Relaxation objective lower bound.
    pub lower_bound: f64,
    /// Relaxation solution vector.
    pub solution: Vec<f64>,
    /// Whether the relaxation solution is integer-feasible.
    pub is_feasible: bool,
    /// The node's region was proven EMPTY by a rigorous certificate (a
    /// Farkas-verified infeasible relaxation, or an empty box) — not merely a
    /// failure sentinel (#956 T3').
    ///
    /// This has to be carried explicitly rather than inferred from
    /// `lower_bound`. The caller encodes an infeasible node as a large finite
    /// sentinel bound, and the prune test is `lower_bound >= incumbent_value`
    /// with `incumbent_value` starting at `+inf` — so `1e30 >= inf` is FALSE and
    /// a rigorously empty node was branched instead of pruned on every model that
    /// never finds an incumbent, i.e. on exactly the infeasible ones. Inferring it
    /// from the sentinel instead would be unsound: the same sentinel also encodes
    /// *soft* failures, and fathoming those is the #927 false-certificate mode.
    pub certified_infeasible: bool,
    /// The node's `1e30` sentinel is a **justified exclusion** of its region —
    /// not a failure to bound it.
    ///
    /// Two kinds of caller set this. A user callback that vetoes the region (a
    /// `lazy_constraints` rejection past the requeue cap, or an
    /// `incumbent_callback` veto — #1038/#748): the caller really did remove it.
    /// And an in-tree driver that encodes a *rigorous emptiness proof* as the
    /// sentinel (an FBBT-empty box, or a Farkas-verified infeasible LP, in
    /// `milp_driver.rs`): the region is genuinely empty. Pruning on the sentinel
    /// is correct in both.
    ///
    /// The `1e30` sentinel is overloaded: it means BOTH "this region is excluded"
    /// and "this node could not be bounded". Pruning is correct
    /// for the first and unsound for the second, and the two are
    /// indistinguishable from the value alone — so, exactly as with
    /// `certified_infeasible` above, the meaning has to be carried rather than
    /// inferred. The orchestrator already draws this distinction internally
    /// (#748 records a callback rejection WITHOUT flooring
    /// `_taint_floor_internal`, precisely because a veto excludes a region while
    /// a failed relaxation does not); this field is how that existing
    /// distinction crosses the boundary.
    ///
    /// `false` (the default for callers that do not set it) is the conservative
    /// arm: the node is treated as unbounded rather than excluded.
    pub sentinel_is_exclusion: bool,
}

/// Statistics from processing a batch of evaluated nodes.
#[derive(Debug, Default)]
pub struct ProcessingStats {
    /// Number of nodes pruned (LB >= incumbent).
    pub pruned: usize,
    /// Number of nodes fathomed (integer-feasible solution).
    pub fathomed: usize,
    /// Number of nodes branched (children created).
    pub branched: usize,
    /// Number of incumbent updates.
    pub incumbent_updates: usize,
    /// Flat variable indices with unreliable pseudocost estimates.
    /// These are candidates for strong branching (LP/NLP re-solves).
    pub unreliable_candidates: Vec<usize>,
}

/// Aggregate tree statistics.
#[derive(Debug)]
pub struct TreeStats {
    /// Total number of nodes created.
    pub total_nodes: usize,
    /// Number of open (pending) nodes.
    pub open_nodes: usize,
    /// Best known feasible objective value.
    pub incumbent_value: f64,
    /// Global lower bound (min over open node bounds).
    pub global_lower_bound: f64,
    /// Current optimality gap (relative).
    pub gap: f64,
    /// True when a node was fathomed with no branching direction and no valid
    /// finite dual bound (an unbounded-below / spatially-unbranchable root). The
    /// tree bound is pinned at -inf and the search must NOT be certified optimal
    /// even though `open_nodes == 0` (issue #467).
    pub bound_unresolved: bool,
    /// Minimum valid inherited bound over subtrees removed without proof (a
    /// failed-relaxation node with no branch direction left; #598). `+inf` when
    /// none. Already folded into `global_lower_bound`; exposed so drivers can
    /// tell "tree drained rigorously" (may certify `Infeasible` on an empty
    /// tree) from "tree drained with unproven removals" (may not).
    pub unresolved_floor: f64,
    /// Minimum over the proved bounds of convex integral nodes fathomed at a
    /// point whose objective exceeds that bound (#2067); `+inf` when none.
    /// Already folded into `global_lower_bound`. Unlike `unresolved_floor` it
    /// marks no unproven removal: each such subtree WAS bounded, just by a value
    /// below the objective of the point that closed it.
    pub safe_fathom_floor: f64,
    /// True when an integral node's own relaxation value came in BELOW the
    /// bound it inherited from its ancestors (#1296). The node's box is a subset
    /// of every ancestor's, so a feasible point there proves some ancestor bound
    /// was not a valid lower bound — the tree's dual bound cannot be trusted,
    /// and a driver must not certify from it.
    pub bound_contradicted: bool,
    /// The dual bound PROVED by the search, before `global_lower_bound`'s cap at
    /// the incumbent value: the minimum over the open frontier, every floor
    /// above, and the proved bounds of the leaves the search closed (nodes pruned
    /// by bound, trusted integral fathoms, trusted no-branch fathoms), lifted by
    /// the root seed. `-inf` while `bound_unresolved` (then the root seed).
    ///
    /// `global_lower_bound` caps the frontier at the incumbent value and, on an
    /// exhausted tree, IS the incumbent value. That is a valid bound only as far
    /// as the incumbent's value is: a driver whose incumbent value is the
    /// objective of a point feasible only to a solver tolerance (convex NLP-BB)
    /// publishes that tolerance as its gap, even where every closed region was
    /// proved tighter. A driver that re-values the incumbent exactly may report
    /// `min(proved_lower_bound, exact value)` instead. Read by nothing in the
    /// tree itself.
    pub proved_lower_bound: f64,
}

/// Internal buffer for results waiting to be processed.
#[derive(Debug, Clone)]
struct PendingResult {
    node_id: NodeId,
    solution: Vec<f64>,
    is_feasible: bool,
    /// Whether the imported result carried its **own** finite relaxation bound
    /// (recorded from the RAW `NodeResult::lower_bound`, before
    /// [`TreeManager::import_results`] floors it at the parent-inherited bound).
    /// `false` means the node's relaxation FAILED (LP iter-limit / numerical
    /// breakdown, or the orchestrator could not bound it and imported `-inf`):
    /// the node's `local_lower_bound` is then only the parent's floor — still a
    /// valid bound for pruning and for the global frontier minimum, but the
    /// attached `solution` is an untrusted placeholder (e.g. the bound-box
    /// midpoint) that must never fathom the node as integer-feasible or become
    /// the incumbent (#598).
    bound_trusted: bool,
    /// Carried through from [`NodeResult::certified_infeasible`] — the node's
    /// region was PROVEN empty, so it prunes regardless of the incumbent (#956 T3').
    certified_infeasible: bool,
    /// The RAW imported `NodeResult::lower_bound`, before the parent floor. For a
    /// trusted integral node this is the relaxation's value AT the returned
    /// point, which is what the incumbent must record (#1296): the floored value
    /// is a bound on the box, not the objective of the point.
    raw_lower_bound: f64,
    /// The node's `local_lower_bound` BEFORE this import floored it: the bound
    /// inherited from its ancestors. The #1296 test reads it when the node's own
    /// imported bound is a proved bound above its point value.
    inherited_lower_bound: f64,
}

/// Record of a branching decision at a node, used for retroactive
/// pseudocost updates when child results arrive.
#[derive(Debug, Clone)]
struct BranchRecord {
    /// Which variable was branched on.
    var_index: usize,
    /// Fractional part of the variable at the parent.
    frac_part: f64,
    /// Parent node's relaxation lower bound.
    parent_lb: f64,
}

/// Relative slack applied at both objective-lattice comparisons, so neither one
/// turns floating-point noise in an LP dual bound into a wrong answer. It is
/// deliberately much larger than the LP's own tolerance and much smaller than any
/// admissible lattice spacing (>= 1e-3, see `obj_integral::MAX_DENOM`), which is
/// the gap that makes a single constant workable for both directions.
const LATTICE_EPS: f64 = 1e-9;

/// A complementarity pair is split only when `min(y, s)` at the node's
/// relaxation point exceeds this (#2167). Below it the pair is treated as
/// satisfied at that point and the standard branching rules decide; that is a
/// choice of *order* only, never of validity, since the standard rules are
/// complete on their own.
const COMPL_BRANCH_TOL: f64 = 1e-6;

/// A proven objective lattice: every attainable objective value lies within
/// `drift` of `k * spacing + offset` for some integer `k` (#1953: zero only when
/// the stored coefficients are exactly the rationals the lattice was built from).
#[derive(Debug, Clone, Copy)]
struct ObjLattice {
    spacing: f64,
    offset: f64,
    drift: f64,
}

/// Orchestrates the Branch-and-Bound search.
pub struct TreeManager {
    pool: NodePool,
    incumbent_value: f64,
    incumbent_solution: Option<Vec<f64>>,
    global_lb: Vec<f64>,
    global_ub: Vec<f64>,
    integer_vars: Vec<VarBranchInfo>,
    node_counter: usize,
    global_lower_bound: f64,
    pending_results: Vec<PendingResult>,
    /// Per-node branch hints from Python (e.g. GNN branching).
    /// Maps node ID → variable index to branch on. Consumed after use.
    branch_hints: HashMap<NodeId, usize>,
    /// Pseudocost tracker for reliability branching.
    pseudocosts: Pseudocosts,
    /// Whether pseudocost-based branching is enabled (default: true).
    use_pseudocosts: bool,
    /// Branching rule (`BranchRule::Reliability` = the historical selection below).
    branch_rule: crate::bnb::branching::BranchRule,
    /// Minimum observations before a variable's pseudocost is considered reliable.
    reliability_threshold: u32,
    /// Records of branching decisions: maps child NodeId → parent's BranchRecord.
    /// Used to retroactively update pseudocosts when child results arrive.
    branch_records: HashMap<NodeId, BranchRecord>,
    /// When true, integer-feasible nodes are NOT fathomed; instead, spatial
    /// branching on continuous variables continues.  Required for nonconvex
    /// MINLPs where the NLP local optimum at an integer-feasible node may
    /// not be the global optimum of the continuous subproblem.
    nonconvex: bool,
    /// Flat columns of integer variables in a nonlinear term, eligible for
    /// spatial (domain-partition) branching when no continuous variable remains
    /// to bisect (issue #194). Length `n_vars`; all-false unless registered via
    /// [`Self::set_spatial_integer_cols`].
    spatial_integer_cols: Vec<bool>,
    /// Flat columns of *functionally-dependent* continuous variables — each
    /// pinned by a single equality `x_i = f(others)` — that spatial branching
    /// should deprioritize. Branching on a dependent output makes no progress;
    /// the McCormick gap is driven by the independent inputs. Length `n_vars`;
    /// all-false unless registered via [`Self::set_branch_deprioritized`].
    /// Fallback in [`select_spatial_branch_variable`] preserves completeness.
    branch_deprioritized: Vec<bool>,
    /// #1978: nonlinear terms of original columns the spatial branch scores its
    /// continuous column on ([`select_spatial_score_variable`]). Empty (the
    /// default here; the Python driver registers terms unless
    /// `DISCOPT_PY_TREE_SPATIAL_SCORE=0`) keeps the legacy longest-edge rule.
    spatial_score_terms: Vec<ScoreTerm>,
    /// #1978 probe: spatial branches the score rule chose (not the fallback).
    spatial_score_picks: u64,
    /// #1978: per-node point the score rule measures term gaps at (the node's
    /// relaxation LP point, which the driver may hold apart from the solution it
    /// imports). Consumed when the node is processed; absent = `result.solution`.
    spatial_score_points: HashMap<NodeId, Vec<f64>>,
    /// The objective lattice `{ k*spacing + offset : k integer }`, when every
    /// attainable objective value lies on one. `None` = not proven, and both the
    /// cutoff and the bound rounding below degrade to their plain forms. Set by
    /// the driver from [`crate::bnb::obj_integral::objective_granularity`];
    /// never inferred here.
    obj_lattice: Option<ObjLattice>,
    /// Set true (and never cleared within a solve) when a node is fathomed with
    /// no branching direction AND no validly-established finite dual bound (its
    /// `local_lower_bound` is still `-inf`/sentinel — e.g. an unbounded-below,
    /// spatially-unbranchable root). Such a subtree is genuinely UNRESOLVED: no
    /// relaxation proved a lower bound and there is no finite dimension to branch
    /// on, so the tree must NOT declare `global_lower_bound := incumbent` and
    /// certify optimality. When set, [`Self::update_global_lower_bound`] forces
    /// `global_lower_bound = -inf` so `gap() = ∞` and the search reports
    /// feasible/unknown rather than a false optimal (issue #467).
    bound_unresolved: bool,
    /// Running minimum over the *valid inherited bounds* of nodes that were
    /// fathomed with an UNTRUSTED result and no branching direction left (#598):
    /// the node's own relaxation failed (raw import `-inf`, floored at the
    /// parent's bound by [`Self::import_results`]) and its box had no remaining
    /// branchable dimension, so its subtree was removed without a proof. Unlike
    /// the [`Self::bound_unresolved`] case, a finite valid bound for that subtree
    /// *was* established (at an ancestor), so the honest global dual bound is the
    /// frontier minimum floored at this value — not a wholesale `-inf` pin.
    /// `+inf` when no such fathom occurred. Folded into
    /// [`Self::update_global_lower_bound`]; the gap can then only close (and the
    /// search only certify) if every such removed subtree is provably within
    /// tolerance of the incumbent — which is exactly the rigorous criterion.
    unresolved_floor: f64,
    /// Per-node floors of nodes fathomed as TIGHT boxes (#1510): a nonconvex
    /// node with a finite, trusted-or-inherited bound and no branchable
    /// dimension left (every continuous column below `SPATIAL_MIN_WIDTH` of its
    /// root width, every spatial-integer column narrower than 1). Such a node
    /// is not *proved* within tolerance of the incumbent: a relative width of
    /// 1e-6 makes the relaxation gap negligible only for a Lipschitz objective,
    /// and at an infinite-slope edge (`asin`/`acos` at -1, `acosh` at 1, `sqrt`
    /// at 0) the objective still moves by `O(sqrt(1e-6))` over the box. So its
    /// bound — valid for its box — keeps flooring the global dual bound
    /// permanently, exactly like [`Self::unresolved_floor`]. Keyed by node so a
    /// driver can raise one to a tighter valid bound for the same box
    /// ([`Self::raise_tight_fathom_floor`]), e.g. an interval enclosure of the
    /// objective, when the node's relaxation bound is loose.
    tight_floors: HashMap<NodeId, f64>,
    /// Per-node objective of the returned point, when the driver imported it
    /// separately from the node's proved bound
    /// ([`Self::import_results_with_point_values`], #2067). Consumed by
    /// [`Self::process_evaluated`].
    point_values: HashMap<NodeId, f64>,
    /// See [`TreeStats::safe_fathom_floor`] (#2067). Never raised within a solve.
    safe_fathom_floor: f64,
    /// Tight-fathomed node ids not yet handed to the driver by
    /// [`Self::take_tight_fathoms`].
    tight_unread: Vec<NodeId>,
    /// See [`TreeStats::bound_contradicted`] (#1296). Never cleared within a solve.
    bound_contradicted: bool,
    /// Minimum proved bound over the leaves the search closed with a bound of
    /// their own (see [`TreeStats::proved_lower_bound`]); `+inf` when none.
    closed_floor: f64,
    /// R3a measurement counter (temporary, behavior-neutral): per-variable
    /// branch frequency. Incremented once per branching event (integer or
    /// spatial) with the branched flat column index. Length `n_vars`. Read by
    /// the responsiveness-fingerprint experiment to compare actually-branched
    /// variables against the box-shrink responsiveness ranking. Does not affect
    /// any branching or bounding decision.
    branch_var_counts: Vec<usize>,
    /// Flat columns of *continuous SOS1 selectors* (issue #196): variables in a
    /// one-of-N selection row `Σ s_i = 1` with each `s_i ≤` a binary indicator and
    /// each `s_i` in a nonlinear product term. On a multi-line box the selectors
    /// stay spread and pin the McCormick bound near 0; branching one spatially (at
    /// the box midpoint) before the aux-binary MILP is drilled concentrates the
    /// selection and lifts the node bound. Empty unless registered via
    /// [`Self::set_sos1_selector_cols`] (gated by `DISCOPT_SOS1_SELECTOR_BRANCH`),
    /// so this is inert by default and the legacy branch path is byte-identical.
    sos1_selector_cols: Vec<usize>,
    /// Complementarity pairs `(y_col, s_col)` meaning `0 <= y ⊥ s >= 0`
    /// (#2167). When non-empty, a node whose relaxation point has a pair with
    /// `min(y, s)` above [`COMPL_BRANCH_TOL`] is split into `ub(y)=0` /
    /// `ub(s)=0` before any other branching rule. Empty unless registered via
    /// [`Self::set_complementarity_pairs`] (gated by `DISCOPT_COMPL_BRANCH`), so
    /// this is inert by default and the legacy branch path is byte-identical.
    compl_pairs: Vec<(usize, usize)>,
    /// Number of complementarity dichotomies taken (#2167 probe).
    compl_branches: u64,
    /// #1869: split an unbounded dimension at a finite point instead of fathoming
    /// the node unresolved (see `select_unbounded_branch`). Off by default.
    unbounded_branching: bool,
    /// Externally-proved rigorous lower bound for the ROOT box (#933 part (a)),
    /// installed via [`Self::seed_root_bound`]. Every node's box is a subset of
    /// the root box, so this value is a valid lower bound for every subtree —
    /// including subtrees later removed without their own proof — and
    /// [`Self::update_global_lower_bound`] may floor the reported global bound
    /// at it unconditionally. `-inf` (never seeded) keeps every computation
    /// byte-identical to the pre-#933 behavior.
    root_seed: f64,
    /// First node id allocated by the latest `process_evaluated` (#2043): the
    /// children that call created are `created_from..node_counter`. Debugger
    /// bookkeeping only; the search never reads it.
    created_from: usize,
    /// Plunging (gap plan §12.28): when `Some`, every integer branching records
    /// `(parent, preferred child)` in `plunge_children`, the preferred child chosen by
    /// HiGHS's default rule (`ChildSelectionRule::kRootSol`) against this root LP
    /// point. `None` (the default) records nothing.
    plunge_root_sol: Option<Vec<f64>>,
    plunge_children: Vec<(NodeId, NodeId)>,
}

impl TreeManager {
    /// Create a new TreeManager.
    ///
    /// - `n_vars`: number of decision variables.
    /// - `lb`, `ub`: global variable bounds (must have length `n_vars`).
    /// - `integer_vars`: description of integer/binary variables for branching.
    /// - `strategy`: node selection strategy.
    pub fn new(
        n_vars: usize,
        lb: Vec<f64>,
        ub: Vec<f64>,
        integer_vars: Vec<VarBranchInfo>,
        strategy: SelectionStrategy,
    ) -> Self {
        assert_eq!(lb.len(), n_vars);
        assert_eq!(ub.len(), n_vars);
        let pseudocosts = Pseudocosts::new(n_vars);
        let spatial_integer_cols = vec![false; n_vars];
        let branch_deprioritized = vec![false; n_vars];
        Self {
            pool: NodePool::new(strategy),
            incumbent_value: f64::INFINITY,
            incumbent_solution: None,
            global_lb: lb,
            global_ub: ub,
            integer_vars,
            node_counter: 0,
            global_lower_bound: f64::NEG_INFINITY,
            pending_results: Vec::new(),
            branch_hints: HashMap::new(),
            pseudocosts,
            use_pseudocosts: true,
            branch_rule: crate::bnb::branching::BranchRule::Reliability,
            reliability_threshold: 8,
            branch_records: HashMap::new(),
            nonconvex: false,
            spatial_integer_cols,
            branch_deprioritized,
            spatial_score_terms: Vec::new(),
            spatial_score_picks: 0,
            spatial_score_points: HashMap::new(),
            obj_lattice: None,
            bound_unresolved: false,
            unresolved_floor: f64::INFINITY,
            tight_floors: HashMap::new(),
            point_values: HashMap::new(),
            safe_fathom_floor: f64::INFINITY,
            tight_unread: Vec::new(),
            bound_contradicted: false,
            closed_floor: f64::INFINITY,
            branch_var_counts: vec![0; n_vars],
            sos1_selector_cols: Vec::new(),
            compl_pairs: Vec::new(),
            compl_branches: 0,
            unbounded_branching: false,
            root_seed: f64::NEG_INFINITY,
            created_from: 0,
            plunge_root_sol: None,
            plunge_children: Vec::new(),
        }
    }

    /// Turn on plunge bookkeeping (gap plan §12.28) with the root LP point `root_sol`
    /// (one value per variable; an empty vector falls back to "up").
    pub fn enable_plunging(&mut self, root_sol: Vec<f64>) {
        self.plunge_root_sol = Some(root_sol);
    }

    /// The `(parent, preferred child)` pairs recorded since the last call, in
    /// branching order.
    pub fn take_plunge_children(&mut self) -> Vec<(NodeId, NodeId)> {
        std::mem::take(&mut self.plunge_children)
    }

    /// Like [`Self::export_batch`], but first takes the `preferred` nodes that are
    /// still pending (in the given order), then fills the batch from the open set.
    /// Returns the batch and how many of its leading entries came from `preferred`.
    pub fn export_batch_preferring(
        &mut self,
        preferred: &[NodeId],
        batch_size: usize,
    ) -> (ExportBatch, usize) {
        let mut out = ExportBatch {
            lb: Vec::with_capacity(batch_size),
            ub: Vec::with_capacity(batch_size),
            node_ids: Vec::with_capacity(batch_size),
            parent_solutions: Vec::with_capacity(batch_size),
        };
        let mut taken = 0usize;
        for &nid in preferred {
            if out.node_ids.len() >= batch_size {
                break;
            }
            if self.pool.get(nid).status != NodeStatus::Pending {
                continue;
            }
            self.take_into(nid, &mut out);
            taken += 1;
        }
        while out.node_ids.len() < batch_size {
            match self.pool.select_next() {
                Some(nid) => self.take_into(nid, &mut out),
                None => break,
            }
        }
        (out, taken)
    }

    fn take_into(&mut self, nid: NodeId, out: &mut ExportBatch) {
        self.pool.get_mut(nid).materialize_box();
        let node = self.pool.get(nid);
        out.lb.push(node.lb.clone());
        out.ub.push(node.ub.clone());
        out.parent_solutions
            .push(node.parent_solution.as_deref().cloned());
        out.node_ids.push(nid);
        self.pool.get_mut(nid).status = NodeStatus::Evaluated;
    }

    /// Install an externally-proved rigorous lower bound for the root box
    /// (#933 part (a)).
    ///
    /// The caller asserts `bound` is a valid lower bound of the (internally
    /// minimized) objective over the box the tree was created with — e.g. the
    /// root LP/McCormick relaxation bound proved during setup. Soundness: every
    /// node's box is a subset of the root box, so `bound` is a valid lower
    /// bound for every node; flooring a node's `local_lower_bound` at it keeps
    /// the invariant that node bounds are rigorous, and children copy the
    /// floored value at creation. The seed also floors the reported
    /// `global_lower_bound` permanently (see `update_global_lower_bound`), so
    /// the tree reports a finite anytime dual bound from the moment the root
    /// relaxation is proved instead of `-inf` until the first processed batch.
    /// Non-finite bounds are ignored (never weakens or poisons anything).
    pub fn seed_root_bound(&mut self, bound: f64) {
        if !bound.is_finite() {
            return;
        }
        self.root_seed = self.root_seed.max(bound);
        for i in 0..self.pool.total_count() {
            let node = self.pool.get_mut(NodeId(i));
            if matches!(node.status, NodeStatus::Pending | NodeStatus::Evaluated)
                && node.local_lower_bound < bound
            {
                node.local_lower_bound = bound;
            }
        }
        self.update_global_lower_bound();
    }

    /// R3a measurement accessor (temporary): per-variable branch frequency,
    /// length `n_vars`. See [`Self::branch_var_counts`].
    pub fn branch_var_counts(&self) -> &[usize] {
        &self.branch_var_counts
    }

    /// Increment the R3a branch counter for a branched flat column index.
    fn record_branch_var(&mut self, var_index: usize) {
        if let Some(c) = self.branch_var_counts.get_mut(var_index) {
            *c += 1;
        }
    }

    /// Enable nonconvex mode: integer-feasible nodes continue spatial
    /// branching on continuous variables instead of being fathomed.
    pub fn set_nonconvex(&mut self, nonconvex: bool) {
        self.nonconvex = nonconvex;
    }

    /// #1869: enable splitting an unbounded dimension at a finite point (see
    /// [`crate::bnb::branching::select_unbounded_branch`]).
    pub fn set_unbounded_branching(&mut self, on: bool) {
        self.unbounded_branching = on;
    }

    /// Register integer columns (in nonlinear terms) eligible for spatial
    /// domain-partition branching when no continuous variable remains to bisect
    /// (issue #194). Out-of-range indices are ignored.
    pub fn set_spatial_integer_cols(&mut self, cols: &[usize]) {
        for &c in cols {
            if c < self.spatial_integer_cols.len() {
                self.spatial_integer_cols[c] = true;
            }
        }
    }

    /// Register functionally-dependent continuous columns that spatial
    /// branching should deprioritize (branch on them only when no independent
    /// continuous variable still qualifies). Out-of-range indices are ignored.
    pub fn set_branch_deprioritized(&mut self, cols: &[usize]) {
        for &c in cols {
            if c < self.branch_deprioritized.len() {
                self.branch_deprioritized[c] = true;
            }
        }
    }

    /// #1978: register the nonlinear terms the spatial branch scores its
    /// continuous column on. An empty list restores the legacy rule.
    pub fn set_spatial_score_terms(&mut self, terms: Vec<ScoreTerm>) {
        self.spatial_score_terms = terms;
    }

    /// #1978: the point the score rule measures `node_id`'s term gaps at.
    pub fn set_spatial_score_point(&mut self, node_id: NodeId, x: Vec<f64>) {
        self.spatial_score_points.insert(node_id, x);
    }

    /// #1978 probe: spatial branches chosen by the score rule.
    pub fn spatial_score_picks(&self) -> u64 {
        self.spatial_score_picks
    }

    /// Register continuous SOS1-selector columns (issue #196). Out-of-range
    /// indices are ignored. Empty (the default) disables the selector spatial
    /// branch entirely, keeping the legacy branch path byte-identical.
    pub fn set_sos1_selector_cols(&mut self, cols: &[usize]) {
        self.sos1_selector_cols = cols
            .iter()
            .copied()
            .filter(|&c| c < self.global_lb.len())
            .collect();
    }

    /// Register complementarity pairs `(y_col, s_col)`, each meaning
    /// `0 <= y ⊥ s >= 0` (#2167). A pair with an out-of-range column, or with
    /// `y_col == s_col`, is ignored. Empty (the default) disables the
    /// complementarity branch, keeping the legacy branch path byte-identical.
    pub fn set_complementarity_pairs(&mut self, pairs: &[(usize, usize)]) {
        let n = self.global_lb.len();
        self.compl_pairs = pairs
            .iter()
            .copied()
            .filter(|&(y, s)| y < n && s < n && y != s)
            .collect();
    }

    /// Complementarity dichotomies taken so far (#2167 probe).
    pub fn compl_branches(&self) -> u64 {
        self.compl_branches
    }

    /// The registered pair to split at `node_id`, scored at `point`, or `None`.
    ///
    /// A pair is *open* at a node when both sides may still be positive and may
    /// still be zero: `lb <= 0 < ub` on each. (A side with `lb > 0` forces its
    /// partner to 0 -- FBBT on the pair's `y·s <= 0` row does that -- and a side
    /// with `ub <= 0` is already fixed; neither needs a branch.) Among open pairs
    /// the one with the largest `min(y, s)` at the node's relaxation point is
    /// chosen, provided it exceeds [`COMPL_BRANCH_TOL`]; when every open pair is
    /// complementary at the point, `None` lets the standard rules run.
    fn select_complementarity(&self, node_id: NodeId, point: &[f64]) -> Option<(usize, usize)> {
        if self.compl_pairs.is_empty() {
            return None;
        }
        let node = self.pool.get(node_id);
        let (lb, ub) = (&node.lb, &node.ub);
        let mut best: Option<(usize, usize)> = None;
        let mut best_score = COMPL_BRANCH_TOL;
        for &(y, s) in &self.compl_pairs {
            if y >= lb.len() || s >= lb.len() || y >= point.len() || s >= point.len() {
                continue;
            }
            let open = |c: usize| lb[c] <= 0.0 && ub[c] > 0.0;
            if !(open(y) && open(s)) {
                continue;
            }
            let score = point[y].min(point[s]);
            if score.is_finite() && score > best_score {
                best_score = score;
                best = Some((y, s));
            }
        }
        best
    }

    /// Pick a continuous SOS1 selector to branch spatially at this node, or
    /// `None` when none is registered or none is still wide enough to split
    /// (issue #196). Selects the registered selector with the largest relative
    /// remaining width (current / root), skipping any below `SOS1_MIN_REL_WIDTH`
    /// — the same completeness floor the general spatial brancher uses, so the
    /// midpoint split (which halves the selector width each level) disables this
    /// hint after finitely many splits and the standard selector then resumes.
    /// The returned decision branches at the box midpoint, so
    /// [`create_children_spatial`] partitions `[lb, ub]` into `[lb, mid]` and
    /// `[mid, ub]` — a sound cover of the parent regardless of the LP point.
    fn select_sos1_spatial(&self, node_id: NodeId) -> Option<BranchDecision> {
        const SOS1_MIN_REL_WIDTH: f64 = 1e-6;
        if self.sos1_selector_cols.is_empty() {
            return None;
        }
        let node = self.pool.get(node_id);
        let (lb, ub) = (&node.lb, &node.ub);
        let mut best_idx: Option<usize> = None;
        let mut best_width = SOS1_MIN_REL_WIDTH;
        for &idx in &self.sos1_selector_cols {
            if idx >= lb.len() {
                continue;
            }
            let gwidth = self.global_ub[idx] - self.global_lb[idx];
            // A non-positive (or NaN) global width is not branchable; a NaN falls
            // through here and is filtered by the ``rel_width.is_finite()`` check
            // below. (Written as ``<=`` rather than ``!(.. > ..)`` for clippy's
            // ``neg_cmp_op_on_partial_ord``.)
            if gwidth <= 1e-15 {
                continue;
            }
            let rel_width = (ub[idx] - lb[idx]) / gwidth;
            if rel_width.is_finite() && rel_width > best_width {
                best_width = rel_width;
                best_idx = Some(idx);
            }
        }
        best_idx.map(|idx| BranchDecision {
            var_index: idx,
            branch_point: 0.5 * (lb[idx] + ub[idx]),
        })
    }

    /// Allocate a fresh NodeId.
    fn next_id(&mut self) -> NodeId {
        let id = NodeId(self.node_counter);
        self.node_counter += 1;
        id
    }

    /// Initialize the tree with the root node.
    pub fn initialize(&mut self) {
        let id = self.next_id();
        let root = Node::new(id, None, 0, self.global_lb.clone(), self.global_ub.clone());
        self.pool.add(root);
    }

    /// Intersect the root node's box with `lb`/`ub` (structural columns), while the
    /// root is still the only node and has not been exported. For bounds derived
    /// before the search starts (root-loop propagation over globally valid rows and
    /// cuts, root reduced-cost fixing against the incumbent). Returns whether the
    /// root was tightened; a no-op once the search has begun.
    pub fn tighten_root_box(&mut self, lb: &[f64], ub: &[f64]) -> bool {
        if self.node_counter != 1 {
            return false;
        }
        let root = self.pool.get_mut(NodeId(0));
        if !matches!(root.status, NodeStatus::Pending) {
            return false;
        }
        root.materialize_box();
        if lb.len() != root.lb.len() || ub.len() != root.ub.len() {
            return false;
        }
        let mut changed = false;
        for j in 0..lb.len() {
            if lb[j] > root.lb[j] {
                root.lb[j] = lb[j];
                changed = true;
            }
            if ub[j] < root.ub[j] {
                root.ub[j] = ub[j];
                changed = true;
            }
        }
        changed
    }

    /// Export a batch of up to `batch_size` pending nodes for relaxation evaluation.
    ///
    /// Selected nodes are moved to `Evaluated` status (so they won't be
    /// re-selected). Returns an empty batch if no open nodes remain.
    pub fn export_batch(&mut self, batch_size: usize) -> ExportBatch {
        let mut lb = Vec::with_capacity(batch_size);
        let mut ub = Vec::with_capacity(batch_size);
        let mut node_ids = Vec::with_capacity(batch_size);
        let mut parent_solutions = Vec::with_capacity(batch_size);

        for _ in 0..batch_size {
            match self.pool.select_next() {
                Some(nid) => {
                    // #2092: the node leaves the frontier, so its shared box
                    // becomes its own (every later reader sees `lb`/`ub`).
                    self.pool.get_mut(nid).materialize_box();
                    let node = self.pool.get(nid);
                    lb.push(node.lb.clone());
                    ub.push(node.ub.clone());
                    parent_solutions.push(node.parent_solution.as_deref().cloned());
                    node_ids.push(nid);
                    // Mark as evaluated so it won't be selected again.
                    self.pool.get_mut(nid).status = NodeStatus::Evaluated;
                }
                None => break,
            }
        }

        ExportBatch {
            lb,
            ub,
            node_ids,
            parent_solutions,
        }
    }

    /// Import relaxation results for a batch of nodes.
    ///
    /// Updates each node's lower bound and buffers solution data for processing.
    pub fn import_results(&mut self, results: &[NodeResult]) {
        let mut inherited = Vec::with_capacity(results.len());
        for result in results {
            let node = self.pool.get_mut(result.node_id);
            // Hard asserts, not `debug_assert!` (#2092 review): `process_evaluated`
            // reads this node's `lb`/`ub` directly (SOS1 selection, the pseudocost
            // direction, the spatial and unbounded branch picks), and a pending
            // child's are EMPTY until `export_batch` materializes them. A result
            // for a node that was never exported would therefore not crash in a
            // release build: it would silently skip SOS1 branching and misattribute
            // pseudocosts. Only `export_batch` moves a node to `Evaluated`, after
            // materializing its box, so both checks hold for every legal import.
            assert_eq!(
                node.status,
                NodeStatus::Evaluated,
                "import_results: node {:?} not in Evaluated status (was it exported?)",
                result.node_id
            );
            assert!(
                node.pending_box.is_none(),
                "import_results: node {:?} has an unmaterialized box",
                result.node_id
            );
            // Floor the imported bound at the node's inherited (parent) lower
            // bound rather than overwriting it. A child's box is a subset of its
            // parent's, so the parent's lower bound is itself a valid lower bound
            // for the child (parent_lb <= min over parent box <= min over child
            // box). Both `result.lower_bound` and the inherited value are therefore
            // valid lower bounds, and the tighter (larger) one is the sound choice.
            // This is what keeps the tree's `global_lower_bound` a usable dual
            // bound: when the Python orchestrator cannot bound a node (the NLP
            // objective is not a valid bound on a nonconvex node, or the per-node
            // relaxation hit the deadline) it imports `-inf`; without this floor a
            // single such open node would drag `global_lower_bound` to `-inf` and
            // discard the bound the parent already proved.
            //
            // The `max()` is sound only because BOTH operands are valid bounds —
            // "the tighter one wins" is a statement about bounds. The `1e30`
            // failure sentinel is not a bound: nothing proved it, and taking it
            // here installs a non-bound AS the node's bound, after which step 1
            // of `process_evaluated` prunes the node as "dominated" and
            // `update_global_lower_bound` can collapse the tree bound onto the
            // incumbent — certifying a subtree that was never bounded. (One line
            // below, `bound_trusted` already refuses to trust this same value for
            // promotion to the incumbent; it must not be trusted as a bound
            // either.) A *callback exclusion* is different — the caller really did
            // remove the region — so it keeps the sentinel and still prunes.
            let effective_lb = if sentinel_prune_guard()
                && result.lower_bound >= SENTINEL_THRESHOLD
                && !result.sentinel_is_exclusion
            {
                // "No bound proved" — the same value the orchestrator imports for
                // a node it could not bound, and a path this code already handles
                // soundly: floored at the parent bound, untrusted, branched.
                f64::NEG_INFINITY
            } else {
                result.lower_bound
            };
            inherited.push(node.local_lower_bound);
            node.local_lower_bound = effective_lb.max(node.local_lower_bound);
            // Store solution for warm-starting children.
            node.parent_solution = Some(std::sync::Arc::new(result.solution.clone()));
        }
        self.pending_results
            .extend(results.iter().zip(inherited).map(|(r, inh)| PendingResult {
                node_id: r.node_id,
                solution: r.solution.clone(),
                is_feasible: r.is_feasible,
                // Recorded from the RAW imported bound, before the floor above:
                // a non-finite raw bound means the node's own relaxation failed
                // and the floored `local_lower_bound` is only the inherited
                // parent bound (valid for pruning, but the solution is an
                // untrusted placeholder). See `PendingResult::bound_trusted`.
                // The `1e30` failure/exclusion sentinel is finite but is equally
                // not a proved bound (#1038) — a point carrying it must never be
                // promoted to the incumbent, so it is untrusted here too.
                bound_trusted: r.lower_bound.is_finite() && r.lower_bound < SENTINEL_THRESHOLD,
                certified_infeasible: r.certified_infeasible,
                raw_lower_bound: r.lower_bound,
                inherited_lower_bound: inh,
            }));
    }

    /// [`Self::import_results`] for a driver whose node **bound** and the
    /// objective of the node's **point** are different numbers (#2067).
    ///
    /// A convex node NLP's objective is the objective of an approximate
    /// minimiser, not a bound: it sits above the relaxation's minimum by the
    /// solver's terminal residuals (QPLIB_8153's root measured 1.49e-7 past a
    /// feasible point). Such a driver imports a proved bound as
    /// `NodeResult::lower_bound` -- that is what prunes and floors -- and the
    /// point's objective here, which is what an integral node records as the
    /// incumbent value. A trusted integral node whose bound is below its point
    /// value then leaves its bound as a floor on the global dual bound
    /// ([`TreeStats::safe_fathom_floor`]): the subtree it closes was proved only
    /// down to that bound.
    ///
    /// `point_values[i]` is ignored when not finite, and then the node behaves
    /// exactly as under [`Self::import_results`].
    pub fn import_results_with_point_values(
        &mut self,
        results: &[NodeResult],
        point_values: &[f64],
    ) -> Result<(), String> {
        if point_values.len() != results.len() {
            return Err(format!(
                "import_results_with_point_values: {} point values for {} results",
                point_values.len(),
                results.len()
            ));
        }
        for (r, &v) in results.iter().zip(point_values) {
            if v.is_finite() {
                self.point_values.insert(r.node_id, v);
            }
        }
        self.import_results(results);
        Ok(())
    }

    /// Process all evaluated nodes: prune, check integrality, branch.
    ///
    /// Uses pseudocost-based branching when enabled and sufficient observations
    /// exist. Returns stats including indices of unreliable candidates for
    /// potential strong branching by the Python orchestrator.
    pub fn process_evaluated(&mut self) -> ProcessingStats {
        let mut stats = ProcessingStats::default();
        self.created_from = self.node_counter;

        let pending: Vec<PendingResult> = std::mem::take(&mut self.pending_results);

        for result in &pending {
            let node_lb = self.pool.get(result.node_id).local_lower_bound;
            let score_point = self.spatial_score_points.remove(&result.node_id);
            // #2067: taken for every pending node, whichever arm it reaches, so
            // no entry outlives its node.
            let point_value = self.point_values.remove(&result.node_id);

            // 0. Retroactively update pseudocosts from this child's result.
            if let Some(record) = self.branch_records.remove(&result.node_id) {
                // Down branch has tightened ub (ub < global_ub for the branched var).
                // Up branch has tightened lb (lb > global_lb for the branched var).
                let node = self.pool.get(result.node_id);
                let is_down = record.var_index < node.ub.len()
                    && node.ub[record.var_index]
                        < self
                            .global_ub
                            .get(record.var_index)
                            .copied()
                            .unwrap_or(f64::INFINITY);
                if !result.bound_trusted {
                    crate::profile::incr(crate::profile::Ctr::PseudocostUntrustedChild);
                }
                self.pseudocosts.update(
                    record.var_index,
                    record.parent_lb,
                    node_lb,
                    record.frac_part,
                    is_down,
                );
            }

            // 0. Prune a region PROVEN empty, regardless of the incumbent (#956
            //    T3'). Pruning by bound cannot do this job before the first
            //    incumbent exists — `lb >= +inf` is never true — so without this an
            //    infeasible model branches its certified-empty nodes until the time
            //    limit. Sound: the flag is set only from a rigorous emptiness
            //    certificate, never from a failure sentinel.
            if result.certified_infeasible {
                // Counted so a panel can tell "this arm changed nothing" from
                // "this arm never fired" (CLAUDE.md §6) — profiling-gated.
                crate::profile::incr(crate::profile::Ctr::TreeCertInfeasPrunes);
                self.pool.prune(result.node_id);
                stats.pruned += 1;
                continue;
            }

            // 1. Prune if lower bound >= cutoff (node can't improve).
            if node_lb >= self.cutoff_value() {
                // Closed with a proved bound of its own (a sentinel proved none).
                if node_lb < SENTINEL_THRESHOLD {
                    self.closed_floor = self.closed_floor.min(node_lb);
                }
                self.pool.prune(result.node_id);
                stats.pruned += 1;
                continue;
            }

            // 2. Check if solution is integer-feasible. A node whose LP failed
            // (iteration limit / numerical) carries an untrusted solution (the
            // bound-box midpoint); it must never be fathomed or promoted to the
            // incumbent off that point — only branched, so its subtree is still
            // explored. is_integer_feasible(midpoint) can spuriously be true
            // when bounds are integral, so the fathom/promote arm below gates on
            // `bound_trusted` — the RAW imported bound was finite, i.e. the
            // node's own relaxation actually produced this bound and solution.
            // (`node_lb` alone cannot detect a failed node: import_results
            // floors the raw `-inf` at the parent-inherited bound, so a failed
            // node below a solved ancestor carries a finite — valid, but
            // inherited — bound. Fathoming on it would remove an unexplored
            // subtree, and promoting it would inject a FALSE incumbent whose
            // "objective" is the parent's lower bound at an unverified point;
            // #598.)
            // A node the orchestrator SENTINELLED (`INFEASIBILITY_SENTINEL` =
            // 1e30) carries no bound its relaxation proved — it is how the Python
            // side says "this node is excluded": the relaxation failed, or a user
            // callback (`lazy_constraints` cut / `incumbent_callback` returning
            // False) rejected the integer point it found. That exclusion is
            // handled through `bound_trusted` (see `import_results`), NOT here:
            // `trusted` governs ROUTING (branch vs fathom-as-unresolved), and a
            // sentinelled node must keep routing exactly as before — it still
            // spatially branches, and it must not flip `bound_unresolved`, which
            // would discard the whole tree bound where the Python orchestrator
            // deliberately keeps it via `_taint_floor_internal` (solver.py's
            // "instead of discarding the entire tree bound", DECOMP-1). Widening
            // `trusted` was measured to cost `m3` its certificate (bound
            // 37.7999997 → none) for no soundness gain.
            let trusted = node_lb.is_finite();
            // #2163: a node carrying an explicit hint on a column that is NOT exactly
            // integral is one its producer has established must be branched (the
            // #1414 class: integral within tolerance, but its integral realisation
            // leaves a row). It is never integer-feasible here, whatever the
            // tolerance test says, so it falls through to the hint arm of step 3.
            // Branching is always a valid cover; only a fathom is withheld. Before,
            // such a node had to be handed back with an UNTRUSTED bound to avoid
            // this fathom -- which at the root (no parent to floor at) left the
            // whole search with no dual bound.
            // Integer columns only (#2165 review): the hint arm splits as
            // `x <= floor(v)` / `x >= floor(v) + 1`, a valid cover of an INTEGER
            // column alone; on a continuous one it would drop the open interval
            // between the two.
            let hinted_off_integer = self.branch_hints.get(&result.node_id).is_some_and(|&j| {
                self.is_integer_col(j)
                    && result
                        .solution
                        .get(j)
                        .is_some_and(|v| v.is_finite() && *v != v.round())
            });
            let int_feasible = trusted
                && !hinted_off_integer
                && (result.is_feasible
                    || is_integer_feasible(&result.solution, &self.integer_vars));

            if int_feasible {
                if self.nonconvex {
                    // Nonconvex mode: node_lb holds the convex RELAXATION
                    // bound (not the NLP objective).  The Python side has
                    // already injected the NLP objective as an incumbent
                    // candidate via inject_incumbent().  Do NOT update the
                    // incumbent from node_lb here.
                    // Fall through to branching (step 3) to spatially branch
                    // on continuous variables.
                } else if result.bound_trusted {
                    // Convex mode: NLP local optimum = global optimum for the
                    // continuous subproblem.  Fathom the node.
                    self.retire(result.node_id, NodeStatus::Fathomed);
                    stats.fathomed += 1;

                    // #1296: record the point's own value, not `node_lb`. The two
                    // differ only when an ancestor's bound exceeds a value this
                    // box actually attains — i.e. that bound was invalid. The
                    // floored value then paired a point with an objective it does
                    // not have (reported objective != c·x), and the tree's dual
                    // bound is no longer a certificate.
                    let value = point_value.unwrap_or(result.raw_lower_bound);
                    // The test is about ANCESTOR bounds (#1296), and `node_lb` is
                    // `max(own, inherited)`. That equals the inherited bound
                    // whenever the node's own imported bound is at most its point
                    // value, which holds for every driver that imports
                    // `min(proved, value)` (#2067, #2136). A driver that imports a
                    // proved bound ABOVE the point's value (the point is feasible
                    // only to a solver tolerance; `DISCOPT_CONVEX_NODE_KEEP_PROVED_
                    // BOUND`) has an own bound that bounds the box, not a claim
                    // about any ancestor, so only the inherited bound is tested.
                    let ancestors_lb = if point_value.is_some() && result.raw_lower_bound > value {
                        result.inherited_lower_bound
                    } else {
                        node_lb
                    };
                    if ancestors_lb > value + 1e-6 * (1.0 + value.abs()) {
                        self.bound_contradicted = true;
                    }
                    if node_lb < SENTINEL_THRESHOLD {
                        self.closed_floor = self.closed_floor.min(node_lb);
                    }
                    // #2067: the subtree is closed, but proved only down to
                    // `node_lb`; when that is below the point's own value the
                    // difference is not covered by the incumbent cap, so it
                    // stays on the global dual bound.
                    if point_value.is_some() && node_lb < value {
                        self.safe_fathom_floor = self.safe_fathom_floor.min(node_lb);
                    }
                    if value < self.incumbent_value {
                        self.incumbent_value = value;
                        // #2770: the MILP driver's incumbent pool (no-op unless armed).
                        crate::bnb::milp_driver::incumbent_pool::record(&result.solution, value);
                        self.incumbent_solution = Some(result.solution.clone());
                        stats.incumbent_updates += 1;
                    }
                    continue;
                } else {
                    // Failed-relaxation node whose box MIDPOINT happens to be
                    // integral (typically: branching already fixed every integer
                    // variable). `node_lb` is the parent's inherited bound, not
                    // this box's objective, and the midpoint is not verified
                    // feasible — fathoming/promoting here is the false-incumbent
                    // path described above. Fall through to branching; if no
                    // branch direction remains, the no-decision arm below
                    // fathoms it into `unresolved_floor` (#598).
                    //
                    // #1038 routes here too: a node the orchestrator sentinelled
                    // because a user callback VETOED its integer point is
                    // `bound_trusted == false`, so it can neither be fathomed
                    // here nor promoted below. Before that, 1e30 was *finite* and
                    // read as a proved bound, and step 1 above cannot cut it
                    // before the first incumbent exists (`1e30 >= +inf` is
                    // false) — so the vetoed point became the incumbent and was
                    // reported `optimal`.
                }
            }

            // 2b. Continuous SOS1 selector spatial branch (issue #196,
            // `DISCOPT_SOS1_SELECTOR_BRANCH`). A one-of-N selector row
            // `Σ s_i = 1` (each `s_i ≤` a binary indicator, each in a product
            // term) that is still spread across a multi-line box keeps that box's
            // McCormick bound pinned near 0. Branching a selector spatially at the
            // box midpoint concentrates the selection *before* the aux-binary MILP
            // is drilled — measured on ex1252: an ambiguous box's bound
            // 12658 → ~67–83k once one selector is pinned. Taking precedence over
            // integer/pseudocost branching is order-only, so it can never affect a
            // bound's validity; `create_children_spatial` partitions `[lb, ub]`
            // into `[lb, mid]`/`[mid, ub]` (sound cover) and the midpoint halving
            // + `SOS1_MIN_REL_WIDTH` floor bound the extra depth (complete). When
            // no selector is registered (flag off / structure absent) this is a
            // no-op and the legacy branch path below runs unchanged.
            if let Some(sos1_decision) = self.select_sos1_spatial(result.node_id) {
                let parent = self.pool.get(result.node_id).clone();
                self.retire(result.node_id, NodeStatus::Branched);
                let (left, right) =
                    create_children_spatial(&parent, &sos1_decision, || self.next_id());
                self.pool.add(left);
                self.pool.add(right);
                stats.branched += 1;
                self.record_branch_var(sos1_decision.var_index);
                continue;
            }

            // 2c. Complementarity dichotomy (#2167, `DISCOPT_COMPL_BRANCH`). The
            // children `ub(y)=0` / `ub(s)=0` cover the pair's feasible set
            // `{y=0} ∪ {s=0}` exactly, so the split is sound whatever the point;
            // each pair splits at most once per path (a child fixes one side and
            // is no longer open), so it adds finitely many levels and the
            // standard rules below take over when no open pair is violated at
            // the relaxation point. Scored on the node's relaxation point when
            // the orchestrator registered one, else on the result's solution.
            // No pairs registered (the default) makes this a no-op.
            if !self.compl_pairs.is_empty() {
                let point: &[f64] = score_point.as_deref().unwrap_or(&result.solution);
                if let Some((y, s)) = self.select_complementarity(result.node_id, point) {
                    let parent = self.pool.get(result.node_id).clone();
                    self.retire(result.node_id, NodeStatus::Branched);
                    let (off, on) =
                        create_children_complementarity(&parent, y, s, || self.next_id());
                    self.pool.add(off);
                    self.pool.add(on);
                    stats.branched += 1;
                    self.compl_branches += 1;
                    self.record_branch_var(y);
                    continue;
                }
            }

            // 3. Branch: use hint if available, else pseudocost/most-fractional.
            let (decision, unreliable) = self
                .branch_hints
                .remove(&result.node_id)
                .and_then(|hint_idx| {
                    let val = result.solution.get(hint_idx)?;
                    let frac = val - val.floor();
                    // #1414: an explicit hint is honored whenever the value is not
                    // EXACTLY integral, not merely when it is fractional by more
                    // than the 1e-5 integrality tolerance. A hint is never set
                    // spontaneously -- the orchestrator sets one only when it has
                    // established that this column must be branched, and the case
                    // it was added for is precisely a value inside the tolerance:
                    // on #1380's repro (`min -x + 3z` s.t. `x <= 1e7 z`,
                    // `x in [0, 10]`, `z` binary) the root vertex is `z = 1e-6`,
                    // whose integral realisation `z = 0` violates the row by 10.
                    // Under the old window that hint was discarded, most-fractional
                    // selection then found no candidate either, and the node was
                    // dropped with no children: the search ended at `nodes = 1`
                    // with a gap of 10. Branching at `floor(z) = 0` covers
                    // `z <= 0` and `z >= 1` (a sound, exhaustive cover) and each
                    // child fixes the column, so the discrete domain strictly
                    // shrinks and termination is preserved.
                    let actionable = if frac > 1e-5 && frac < 1.0 - 1e-5 {
                        true
                    } else {
                        *val != val.round()
                    };
                    // #2165 review: and only on an INTEGER column. The split
                    // below (`x <= floor(v)` / `x >= floor(v) + 1`) drops the
                    // interval `(floor(v), floor(v) + 1)` of a continuous column,
                    // so a hint naming one (`debug.steer.hint` forwards any column)
                    // is ignored and ordinary selection decides instead, keeping
                    // the "reorders branching only" contract.
                    let actionable = actionable && self.is_integer_col(hint_idx);
                    if actionable {
                        Some((
                            Some(BranchDecision {
                                var_index: hint_idx,
                                branch_point: val.floor(),
                            }),
                            Vec::new(),
                        ))
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| {
                    use crate::bnb::branching::BranchRule;
                    if self.branch_rule == BranchRule::MostFractional {
                        (
                            select_branch_variable(&result.solution, &self.integer_vars),
                            Vec::new(),
                        )
                    } else if self.branch_rule == BranchRule::LeastFractional {
                        (
                            crate::bnb::branching::select_least_fractional_variable(
                                &result.solution,
                                &self.integer_vars,
                            ),
                            Vec::new(),
                        )
                    } else if self.use_pseudocosts {
                        select_branch_variable_pseudocost(
                            &result.solution,
                            &self.integer_vars,
                            &self.pseudocosts,
                            self.reliability_threshold,
                        )
                    } else {
                        (
                            select_branch_variable(&result.solution, &self.integer_vars),
                            Vec::new(),
                        )
                    }
                });

            // Collect unreliable candidates for potential strong branching.
            stats.unreliable_candidates.extend(unreliable);

            if let Some(ref decision) = decision {
                // Record the branching decision for retroactive pseudocost updates.
                let frac_part = {
                    let val = result.solution[decision.var_index];
                    val - val.floor()
                };

                let parent = self.pool.get(result.node_id).clone();
                self.retire(result.node_id, NodeStatus::Branched);

                let (mut left, mut right) = create_children(&parent, decision, || self.next_id());

                // Best-estimate: predict each child's bound from pseudocosts so
                // the BestEstimate strategy can order the open set. The down child
                // (left, x <= floor) is charged the down pseudocost over the
                // rounded-off fraction; the up child (right) the up pseudocost.
                // Harmless for other strategies, which ignore best_estimate.
                left.best_estimate =
                    node_lb + self.pseudocosts.down_cost(decision.var_index) * frac_part;
                right.best_estimate =
                    node_lb + self.pseudocosts.up_cost(decision.var_index) * (1.0 - frac_part);

                // Record branch info for both children.
                let record = BranchRecord {
                    var_index: decision.var_index,
                    frac_part,
                    parent_lb: node_lb,
                };
                self.branch_records.insert(left.id, record.clone());
                self.branch_records.insert(right.id, record);

                if let Some(rs) = self.plunge_root_sol.as_ref() {
                    // HiGHS `ChildSelectionRule::kRootSol` (`HighsSearch.cpp`), with
                    // the inference averages at their neutral value.
                    let bp = result.solution[decision.var_index];
                    let (dn, upv) = (bp.floor(), bp.ceil());
                    let (up_prio, down_prio) = match rs.get(decision.var_index) {
                        Some(&r) => {
                            let r = r.clamp(dn, upv);
                            (1.0 + (bp - r), 1.0 + (r - bp))
                        }
                        None => (1.0, 1.0),
                    };
                    let child = if up_prio + 1e-9 >= down_prio {
                        right.id
                    } else {
                        left.id
                    };
                    self.plunge_children.push((result.node_id, child));
                }
                self.pool.add(left);
                self.pool.add(right);
                stats.branched += 1;
                self.record_branch_var(decision.var_index);
            } else if self.nonconvex && int_feasible {
                // No fractional integer variable, but nonconvex mode: branch
                // spatially. Independent continuous variables and integer
                // variables appearing in a nonlinear term *compete on equal
                // footing*: each candidate reports its relative width (current
                // width / root width) and we branch on whichever has shrunk
                // least relative to its root domain.
                //
                // This relative-width competition is the fix for the welded-beam
                // class (nvs05): the objective gap is driven by an integer
                // product `i1*i2` with `i1,i2 ∈ [1,200]`. If integers were
                // relegated behind continuous bisection (the previous staged
                // ordering), the continuous drivers — infinitely bisectable —
                // would never exhaust, the integer domain-partition would never
                // fire, and the bound would freeze (it stalled at 2.022 vs the
                // true 5.471). Letting the integer partition win whenever its
                // normalized edge is the longest unfreezes the bound.
                //
                // Functionally-dependent continuous outputs (deprioritized) are
                // excluded from the competition and used only as a
                // completeness-preserving last resort: bisecting a pinned output
                // never raises the objective bound, so it must not pre-empt the
                // integer partition. The dependent fallback never refuses to
                // branch when a branchable dimension remains, so the search stays
                // complete; the final fathom is reached only when every dimension
                // is tight.
                let (nlb, nub) = {
                    let node = self.pool.get(result.node_id);
                    (node.lb.clone(), node.ub.clone())
                };
                // #1869: a node whose OWN relaxation proved no bound (an untrusted
                // import -- raw `-inf`, then floored at the parent on import) and
                // that has an unbounded dimension splits THAT dimension first: it
                // is why no relaxation bounds the node, and bisecting the finite
                // ones cannot fix it.
                let unbounded = if self.unbounded_branching {
                    select_unbounded_branch(
                        &nlb,
                        &nub,
                        &self.integer_vars,
                        &self.spatial_integer_cols,
                        &result.solution,
                    )
                } else {
                    None
                };
                let node_bound = self.pool.get(result.node_id).local_lower_bound;
                if let Some((uidx, ubp, uint)) =
                    unbounded.filter(|_| !result.bound_trusted || !node_bound.is_finite())
                {
                    self.branch_unbounded(result.node_id, uidx, ubp, uint);
                    stats.branched += 1;
                    continue;
                }
                // #1869: the selectors normalise a width by the ROOT width, and a
                // column whose root range is infinite reads `finite / inf = 0` --
                // "tight" -- the moment a node bounds it, so it is never branched
                // again and the node is fathomed on its (loose) bound. Measure such a
                // column against the node's own scale `max(1, |lb|, |ub|)` instead.
                let (ref_lb, ref_ub) = if self.unbounded_branching {
                    let mut gl = self.global_lb.clone();
                    let mut gu = self.global_ub.clone();
                    for i in 0..gl.len().min(nlb.len()) {
                        if !(gu[i] - gl[i]).is_finite() && (nub[i] - nlb[i]).is_finite() {
                            let scale = 1f64.max(nlb[i].abs()).max(nub[i].abs());
                            gl[i] = nlb[i];
                            gu[i] = nlb[i] + scale;
                        }
                    }
                    (gl, gu)
                } else {
                    (self.global_lb.clone(), self.global_ub.clone())
                };
                // #1978: the score rule first when terms are registered; the
                // legacy longest-edge rule when it finds no gap on a candidate.
                let scored = if self.spatial_score_terms.is_empty() {
                    None
                } else {
                    select_spatial_score_variable(
                        &nlb,
                        &nub,
                        &ref_lb,
                        &ref_ub,
                        score_point.as_deref().unwrap_or(&result.solution),
                        &self.integer_vars,
                        &self.branch_deprioritized,
                        &self.spatial_score_terms,
                    )
                };
                let score_picked = scored.is_some();
                let cont = scored.or_else(|| {
                    select_spatial_branch_variable(
                        &nlb,
                        &nub,
                        &ref_lb,
                        &ref_ub,
                        &self.integer_vars,
                        &self.branch_deprioritized,
                        false, // independent continuous only
                    )
                });
                let spatial_int = select_spatial_integer_branch_variable(
                    &nlb,
                    &nub,
                    &ref_lb,
                    &ref_ub,
                    &self.spatial_integer_cols,
                );

                // Pick the candidate with the larger relative width. Continuous
                // is `(decision, w)`, integer is `(idx, bp, w)`. On a tie, prefer
                // the integer partition: it strictly shrinks a discrete domain
                // (guaranteed finite progress) whereas continuous bisection can
                // be re-split indefinitely.
                let cont_w = cont.as_ref().map(|(_, w)| *w).unwrap_or(-1.0);
                let int_w = spatial_int.as_ref().map(|(_, _, w)| *w).unwrap_or(-1.0);

                if cont_w < 0.0 && int_w < 0.0 {
                    // No independent continuous or integer-product dimension is
                    // branchable. Try the dependent (deprioritized) continuous
                    // columns as a last resort so the search never refuses to
                    // branch when a dimension still has width.
                    let dependent = select_spatial_branch_variable(
                        &nlb,
                        &nub,
                        &ref_lb,
                        &ref_ub,
                        &self.integer_vars,
                        &self.branch_deprioritized,
                        true,
                    );
                    if let Some((ref dep_decision, _)) = dependent {
                        let parent = self.pool.get(result.node_id).clone();
                        self.retire(result.node_id, NodeStatus::Branched);
                        let (left, right) =
                            create_children_spatial(&parent, dep_decision, || self.next_id());
                        self.pool.add(left);
                        self.pool.add(right);
                        stats.branched += 1;
                        self.record_branch_var(dep_decision.var_index);
                    } else if let Some((uidx, ubp, uint)) = unbounded {
                        // #1869: the only open direction is unbounded; split it at
                        // a finite point instead of fathoming the node unresolved.
                        self.branch_unbounded(result.node_id, uidx, ubp, uint);
                        stats.branched += 1;
                    } else {
                        // No branching direction remains. Whether this fathom is
                        // sound depends on BOTH the node's dual bound and whether
                        // its box is actually tight:
                        //   * finite `local_lower_bound` AND every spatially-relevant
                        //     dimension has finite width: a valid relaxation bound
                        //     WAS established and every domain is tight, so the node
                        //     is genuinely resolved — fathom as before (this is the
                        //     honest root-close case, e.g. `chance`/`st_miqp3`).
                        //   * non-finite bound (`-inf`/sentinel) OR an unbounded
                        //     dimension remains: either no relaxation ever proved a
                        //     lower bound, or a dimension was skipped by
                        //     `select_spatial_branch_variable`/
                        //     `select_spatial_integer_branch_variable` for being
                        //     UNBOUNDED rather than tight (issue #1301: those
                        //     selectors skip a dimension whose relative width is
                        //     non-finite, which also happens for an open, unbounded
                        //     domain — a finite relaxation bound there does not mean
                        //     the box is resolved). Either way the subtree is
                        //     UNRESOLVED; fathoming it and letting the global bound
                        //     collapse to the incumbent would falsely certify a
                        //     local/near-feasible point as the global optimum (issue
                        //     #467, and #1301 for the unbounded-box variant). Mark the
                        //     tree bound unresolved so `update_global_lower_bound`
                        //     pins `global_lower_bound` at -inf (gap = ∞ →
                        //     feasible/unknown, never optimal). Still fathom the node
                        //     so the driver cannot infinite-loop on a node it can
                        //     neither branch nor bound.
                        let bound_established =
                            self.pool.get(result.node_id).local_lower_bound.is_finite();
                        let box_tight = spatial_box_is_tight(
                            &nlb,
                            &nub,
                            &self.integer_vars,
                            &self.spatial_integer_cols,
                        );
                        if !bound_established || !box_tight {
                            self.bound_unresolved = true;
                        } else {
                            // #1510: a TIGHT box is removed without a proof that
                            // its bound is within tolerance of the incumbent —
                            // width 1e-6 bounds the relaxation gap only for a
                            // Lipschitz objective, and at an infinite-slope edge
                            // it does not (`min asin(x) - x/2` was certified
                            // 1.4e-3 above its optimum, #1492). Keep its valid
                            // bound as a permanent floor of the global dual bound;
                            // the gap then closes only when the removed box is
                            // provably within tolerance of the incumbent. A node
                            // carrying the 1e30 sentinel proved no bound (a
                            // callback exclusion, as in the #598 arm below) and
                            // owes no floor.
                            let tight_lb = self.pool.get(result.node_id).local_lower_bound;
                            if tight_lb < SENTINEL_THRESHOLD {
                                self.tight_floors.insert(result.node_id, tight_lb);
                                self.tight_unread.push(result.node_id);
                            }
                        }
                        self.retire(result.node_id, NodeStatus::Fathomed);
                        stats.fathomed += 1;
                    }
                } else if int_w >= cont_w {
                    // Integer domain-partition wins (or ties).
                    let (sidx, sbp, _) = spatial_int.unwrap();
                    let parent = self.pool.get(result.node_id).clone();
                    self.retire(result.node_id, NodeStatus::Branched);
                    let (left, right) =
                        create_children_spatial_int(&parent, sidx, sbp, || self.next_id());
                    self.pool.add(left);
                    self.pool.add(right);
                    stats.branched += 1;
                    self.record_branch_var(sidx);
                } else {
                    // Continuous bisection wins.
                    let (cont_decision, _) = cont.unwrap();
                    let cont_var = cont_decision.var_index;
                    if score_picked {
                        self.spatial_score_picks += 1;
                    }
                    let parent = self.pool.get(result.node_id).clone();
                    self.retire(result.node_id, NodeStatus::Branched);
                    let (left, right) =
                        create_children_spatial(&parent, &cont_decision, || self.next_id());
                    self.pool.add(left);
                    self.pool.add(right);
                    stats.branched += 1;
                    self.record_branch_var(cont_var);
                }
            } else {
                // No fractional variable found — treat as fathomed. This branch
                // is reached when the node produced no integer branch decision AND
                // was not routed into the nonconvex spatial-branch block above —
                // in particular when its bound is UNTRUSTED (`node_lb` non-finite),
                // which forces `int_feasible = false`. An untrusted, unbranched
                // node is not resolved: no relaxation proved a finite lower bound
                // and (here) there was no branch direction, so fathoming it and
                // letting `global_lower_bound` collapse to the incumbent would
                // falsely certify a local/near-feasible incumbent as the global
                // optimum on an unbounded-below / free-variable root (issue #467).
                // Flag the tree bound unresolved so `update_global_lower_bound`
                // pins the global bound at -inf (gap = ∞ → feasible/unknown). A
                // trusted (finite-bound) node here IS resolved and stays certifiable.
                //
                // #1869: an untrusted node with an unbounded dimension is not a
                // dead end -- split that dimension at a finite point instead
                // (`select_unbounded_branch`); the bounded child can be bounded.
                if self.unbounded_branching && (!trusted || !result.bound_trusted) {
                    let (ulb, uub) = {
                        let node = self.pool.get(result.node_id);
                        (node.lb.clone(), node.ub.clone())
                    };
                    if let Some((uidx, ubp, uint)) = select_unbounded_branch(
                        &ulb,
                        &uub,
                        &self.integer_vars,
                        &self.spatial_integer_cols,
                        &result.solution,
                    ) {
                        self.branch_unbounded(result.node_id, uidx, ubp, uint);
                        stats.branched += 1;
                        continue;
                    }
                }
                if !trusted {
                    self.bound_unresolved = true;
                } else if !result.bound_trusted && node_lb < SENTINEL_THRESHOLD {
                    // The node's own relaxation FAILED (raw import -inf) but a
                    // valid finite bound for its box was inherited from an
                    // ancestor (`import_results` floor), and no branch direction
                    // remains — its subtree is removed UNPROVEN. Keep the global
                    // dual bound honest by flooring it permanently at this
                    // node's valid inherited bound (#598): the gap can then only
                    // close if this removed subtree is provably within tolerance
                    // of the incumbent, which keeps a gap-closed exit rigorous
                    // without pinning the whole tree bound at -inf.
                    //
                    // A node still carrying the 1e30 sentinel in `node_lb` is
                    // excluded from this floor: 1e30 is not a bound anything
                    // proved, and `update_global_lower_bound` caps the floor at
                    // the incumbent — so flooring at 1e30 would collapse the
                    // global bound ONTO the incumbent and certify the very
                    // subtree that was removed without proof. The orchestrator
                    // already accounts for these nodes rigorously, flooring the
                    // reported bound at their pop-time bound
                    // (`_taint_floor_internal`, solver.py) and barring an
                    // `infeasible` verdict (`_nonrigorous_fathom`).
                    //
                    // With `sentinel_prune_guard()` ON, a node that reaches here
                    // carrying the sentinel is a CALLBACK EXCLUSION (#1038/#748)
                    // — `import_results` no longer lets a *failure* sentinel
                    // through, so a failed node arrives with its inherited parent
                    // bound and takes the floor above, which is the sound
                    // treatment this branch always wanted to give it. The
                    // exclusion case keeps the pre-existing behaviour: the caller
                    // removed the region deliberately, so no floor is owed.
                    self.unresolved_floor = self.unresolved_floor.min(node_lb);
                } else if node_lb < SENTINEL_THRESHOLD {
                    // Trusted and resolved: closed with its own proved bound.
                    self.closed_floor = self.closed_floor.min(node_lb);
                }
                self.retire(result.node_id, NodeStatus::Fathomed);
                stats.fathomed += 1;
                // Only a node that produced its OWN trusted bound may become the
                // incumbent. A failed relaxation's untrusted bound-box midpoint
                // must not — its floored `node_lb` is the parent's lower bound,
                // not an objective achieved at a verified-feasible point (#598).
                if result.bound_trusted && trusted && node_lb < self.incumbent_value {
                    self.incumbent_value = node_lb;
                    crate::bnb::milp_driver::incumbent_pool::record(&result.solution, node_lb);
                    self.incumbent_solution = Some(result.solution.clone());
                    stats.incumbent_updates += 1;
                }
            }
        }

        self.update_global_lower_bound();

        stats
    }

    /// Recompute the global lower bound as the minimum over all open nodes.
    fn update_global_lower_bound(&mut self) {
        // An unresolved subtree (a node fathomed with no branching direction and
        // no valid finite bound) genuinely bounds the objective at -inf. Pin the
        // global lower bound there and skip the min-over-open computation: neither
        // the `min_lb == INFINITY → incumbent` collapse nor any finite open-node
        // minimum may override an honest -inf, or the tree would certify a false
        // optimal on an unbranchable, unbounded-below root (issue #467).
        if self.bound_unresolved {
            // #933: a root seed is proved over the WHOLE root box, so it covers
            // even a subtree removed with no bound of its own; it remains the
            // honest floor here (capped at the incumbent as below). Unseeded
            // (`root_seed = -inf`) this is exactly the pre-#933 `-inf` pin.
            self.global_lower_bound = self.root_seed.min(self.incumbent_value);
            return;
        }
        // Seed the frontier minimum with the unresolved-fathom floor (#598): a
        // subtree removed without proof still constrains the global dual bound
        // at its valid inherited bound, permanently. `+inf` (no such fathom)
        // leaves the computation unchanged.
        let mut min_lb = self
            .unresolved_floor
            .min(self.tight_floor())
            .min(self.safe_fathom_floor);
        for i in 0..self.pool.total_count() {
            let node = self.pool.get(NodeId(i));
            match node.status {
                NodeStatus::Pending | NodeStatus::Evaluated if node.local_lower_bound < min_lb => {
                    min_lb = node.local_lower_bound;
                }
                _ => {}
            }
        }
        if min_lb == f64::INFINITY {
            self.global_lower_bound = self.incumbent_value - self.lattice_window();
        } else {
            // The global lower bound can never exceed the best known incumbent:
            // the optimum is <= any feasible solution, so a valid lower bound is
            // <= the incumbent too. When every open node's bound is already >=
            // the incumbent (which happens transiently after the incumbent
            // improves but before those nodes are re-pruned), the incumbent is
            // proven optimal and the bound equals it. Without this cap,
            // global_lower_bound could exceed the incumbent, producing a
            // negative gap (masked by the clamp in `gap()`) and an unsound
            // "bound > objective" at a certified-optimal exit.
            // #933: the root seed is a valid lower bound for every subtree, so
            // flooring the frontier minimum at it is always sound (`-inf` when
            // never seeded, leaving this identical to the pre-#933 value).
            // Lift onto the objective lattice (no-op without one). The lift is
            // applied to the frontier BEFORE the incumbent cap, so it can close a
            // gap but never push the reported bound past a feasible solution.
            // #1953: a drifting lattice may have fathomed values down to
            // `U - 2*drift`, so the cap is that, not `U` (identical without drift).
            let frontier = self.round_bound_up(min_lb.max(self.root_seed));
            self.global_lower_bound = frontier.min(self.incumbent_value - self.lattice_window());
        }
    }

    /// Check if the search is complete.
    ///
    /// The search is finished when there are no open nodes and no pending
    /// results, or the gap is closed (within tolerance).
    pub fn is_finished(&self) -> bool {
        if self.pool.open_count() == 0 && self.pending_results.is_empty() {
            return true;
        }
        if self.incumbent_value < f64::INFINITY && self.gap() < 1e-8 {
            return true;
        }
        false
    }

    /// Whether the search has nothing left: no open node and no pending result.
    ///
    /// Unlike [`Self::is_finished`], which also reports `true` once the relative
    /// gap is below a fixed `1e-8`, this never ends a search on a tolerance the
    /// caller did not choose. #2163: the MILP driver stopped on that shortcut at a
    /// gap of 1.7e-9 with two nodes open under `gap_tol = 1e-9`, then (rightly)
    /// reported the uncertified result as `Feasible`; it now stops on its own gap
    /// test or on this.
    pub fn is_drained(&self) -> bool {
        self.pool.open_count() == 0 && self.pending_results.is_empty()
    }

    /// Current relative optimality gap.
    ///
    /// gap = (incumbent - global_lb) / max(1, |incumbent|)
    pub fn gap(&self) -> f64 {
        if self.incumbent_value >= f64::INFINITY {
            return f64::INFINITY;
        }
        if self.global_lower_bound <= f64::NEG_INFINITY {
            return f64::INFINITY;
        }
        let denom = self.incumbent_value.abs().max(1.0);
        let raw = (self.incumbent_value - self.global_lower_bound) / denom;
        // Clamp to zero: a negative gap means the bound exceeds the
        // incumbent due to numerical noise or suboptimal NLP solves.
        // Don't report it as closed; keep exploring.
        raw.max(0.0)
    }

    /// Relative gap with the Python MILP tree's denominator,
    /// `(incumbent - global_lb) / max(|incumbent|, |global_lb|, 1e-10)`
    /// (`solver._gap_values_converged`). Unlike [`Self::gap`] it does not floor the
    /// denominator at 1, so a near-zero optimum is not declared converged on an
    /// absolute difference (#1243). Infinite while either side is missing; clamped
    /// at zero like [`Self::gap`].
    pub fn gap_max_abs(&self) -> f64 {
        if self.incumbent_value >= f64::INFINITY || self.global_lower_bound <= f64::NEG_INFINITY {
            return f64::INFINITY;
        }
        let denom = self
            .incumbent_value
            .abs()
            .max(self.global_lower_bound.abs())
            .max(1e-10);
        ((self.incumbent_value - self.global_lower_bound) / denom).max(0.0)
    }

    /// Incumbent objective (`+inf` while there is none) and global lower bound
    /// (`-inf` while unknown), for a caller that forms its own gap (#2733).
    pub fn gap_pair(&self) -> (f64, f64) {
        (self.incumbent_value, self.global_lower_bound)
    }

    /// Current **absolute** optimality gap, `incumbent - global_lb`.
    ///
    /// Infinite while either side is missing. Clamped at zero for the same
    /// reason as [`TreeManager::gap`]: a bound above the incumbent is numerical
    /// noise, not a closed search.
    ///
    /// Separate from [`TreeManager::gap`] because that one floors its
    /// denominator at 1.0, which makes it *not* an absolute gap for
    /// `|incumbent| > 1` and *not* a relative one for `|incumbent| < 1`. #1315:
    /// `abs_gap_tolerance` was a no-op on this engine precisely because there
    /// was no absolute quantity to compare it against.
    pub fn absolute_gap(&self) -> f64 {
        if self.incumbent_value >= f64::INFINITY {
            return f64::INFINITY;
        }
        if self.global_lower_bound <= f64::NEG_INFINITY {
            return f64::INFINITY;
        }
        (self.incumbent_value - self.global_lower_bound).max(0.0)
    }

    /// Get aggregate tree statistics.
    pub fn stats(&self) -> TreeStats {
        TreeStats {
            total_nodes: self.pool.total_count(),
            open_nodes: self.pool.open_count(),
            incumbent_value: self.incumbent_value,
            global_lower_bound: self.global_lower_bound,
            gap: self.gap(),
            bound_unresolved: self.bound_unresolved,
            // Both kinds of unproven removal (#598 failed-node, #1510 tight box)
            // report through one floor: a driver must not certify an empty tree
            // over either.
            unresolved_floor: self.unresolved_floor.min(self.tight_floor()),
            safe_fathom_floor: self.safe_fathom_floor,
            bound_contradicted: self.bound_contradicted,
            proved_lower_bound: self.proved_lower_bound(),
        }
    }

    /// See [`TreeStats::proved_lower_bound`]. The frontier minimum of
    /// [`Self::update_global_lower_bound`] with the closed leaves' proved bounds
    /// in place of the incumbent cap; no objective-lattice lift (that reasons
    /// from the incumbent), so it is never above what the cap-free search proved.
    fn proved_lower_bound(&self) -> f64 {
        if self.bound_unresolved {
            return self.root_seed;
        }
        let mut min_lb = self
            .unresolved_floor
            .min(self.tight_floor())
            .min(self.safe_fathom_floor)
            .min(self.closed_floor);
        for i in 0..self.pool.total_count() {
            let node = self.pool.get(NodeId(i));
            if matches!(node.status, NodeStatus::Pending | NodeStatus::Evaluated)
                && node.local_lower_bound < min_lb
            {
                min_lb = node.local_lower_bound;
            }
        }
        min_lb.max(self.root_seed)
    }

    /// Minimum over the tight-fathom floors (#1510); `+inf` when none.
    fn tight_floor(&self) -> f64 {
        self.tight_floors
            .values()
            .fold(f64::INFINITY, |acc, &v| acc.min(v))
    }

    /// Drain the ids of nodes fathomed as TIGHT boxes since the last call
    /// (#1510), in fathom order, so the driver can offer each a tighter valid
    /// bound via [`Self::raise_tight_fathom_floor`] and record its point.
    pub fn take_tight_fathoms(&mut self) -> Vec<NodeId> {
        std::mem::take(&mut self.tight_unread)
    }

    /// Raise the floor a tight-fathomed node (#1510) holds on the global dual
    /// bound to `bound`, which the caller asserts is a valid lower bound of the
    /// (internally minimized) objective over that node's box — e.g. an
    /// outward-rounded interval enclosure. Monotone: a lower or non-finite
    /// `bound` is ignored. The global lower bound is recomputed.
    ///
    /// Errors when `node_id` was not tight-fathomed: raising any other node's
    /// bound through this entry point would be a caller bug, and silently
    /// accepting it would hide one.
    pub fn raise_tight_fathom_floor(&mut self, node_id: NodeId, bound: f64) -> Result<(), String> {
        let Some(floor) = self.tight_floors.get_mut(&node_id) else {
            return Err(format!(
                "raise_tight_fathom_floor: node {} was not fathomed as a tight box",
                node_id.0
            ));
        };
        if bound.is_finite() && bound > *floor {
            *floor = bound;
            self.update_global_lower_bound();
        }
        Ok(())
    }

    /// Move a node off the frontier with `status` and free its per-node vectors
    /// (#1874; see [`NodePool::release_storage`]). A node kept as a #1510 tight
    /// floor keeps its box: the Python driver reads it back through
    /// [`Self::node_box`] to offer an interval enclosure of the same box.
    /// O(1) upper bound on the open frontier (see [`NodePool::open_upper_bound`]).
    pub fn open_upper_bound(&self) -> usize {
        self.pool.open_upper_bound()
    }

    /// #1869: branch `id` on an unbounded column at the finite point `bp`. Both
    /// children inherit the parent's bound; the unbounded one keeps it until a
    /// relaxation bounds it, so no subtree is removed without proof.
    fn branch_unbounded(&mut self, id: NodeId, idx: usize, bp: f64, is_int: bool) {
        let parent = self.pool.get(id).clone();
        self.retire(id, NodeStatus::Branched);
        let (left, right) = if is_int {
            create_children_spatial_int(&parent, idx, bp, || self.next_id())
        } else {
            let decision = BranchDecision {
                var_index: idx,
                branch_point: bp,
            };
            create_children_spatial(&parent, &decision, || self.next_id())
        };
        self.pool.add(left);
        self.pool.add(right);
        self.record_branch_var(idx);
    }

    fn retire(&mut self, id: NodeId, status: NodeStatus) {
        self.pool.get_mut(id).status = status;
        if !self.tight_floors.contains_key(&id) {
            self.pool.release_storage(id);
        }
    }

    /// A node's stored `local_lower_bound`, or `None` when the id was never
    /// allocated in the pool.
    ///
    /// Read-only accessor for certification accounting (task #89 / B2-FIX):
    /// between `export_batch` and `import_results` this is the node's
    /// *pop-time* bound — the value inherited from its parent's rigorous
    /// relaxation solve (children are floored at the parent bound on import).
    /// When a node is later fathomed non-rigorously (failure sentinel with no
    /// infeasibility proof), this pop-time bound is still a valid lower bound
    /// for the node's entire subtree, so the driver can keep it as a floor in
    /// the reported global dual bound instead of discarding the whole tree
    /// bound.
    pub fn node_lower_bound(&self, id: NodeId) -> Option<f64> {
        if id.0 < self.pool.total_count() {
            Some(self.pool.get(id).local_lower_bound)
        } else {
            None
        }
    }

    /// A node's box `(lb, ub)`, or `None` for an id never allocated.
    ///
    /// Panics on a node whose box was released when it left the frontier
    /// (#1874): an empty box returned in its place would read as "no columns".
    pub fn node_box(&self, id: NodeId) -> Option<(Vec<f64>, Vec<f64>)> {
        if id.0 < self.pool.total_count() {
            assert!(
                !self.pool.is_released(id),
                "node_box({:?}): the node left the frontier and its box was released",
                id
            );
            // #2092: a pending child may still hold its box in shared form.
            Some(self.pool.get(id).box_owned())
        } else {
            None
        }
    }

    /// Depth of a node in the B&B tree (root = 0, incremented per branch).
    ///
    /// Read-only; the depth is set at node creation and immutable, so it is
    /// valid for any id in the pool (including popped/branched nodes). Used by
    /// the in-tree presolve depth-stride gate (issue #632 / PF1) to make the
    /// stride schedule real instead of hardcoding depth 0. Unknown ids map to
    /// `None`.
    pub fn node_depth(&self, id: NodeId) -> Option<usize> {
        if id.0 < self.pool.total_count() {
            Some(self.pool.get(id).depth)
        } else {
            None
        }
    }

    /// Parent, depth, creating branch decision and current status of a node
    /// (#2043). All but the status are fixed at creation, so this is valid for
    /// any id ever allocated, including nodes pruned before they were selected
    /// and nodes whose box was released (#1874). Unknown ids map to `None`.
    pub fn node_lineage(&self, id: NodeId) -> Option<NodeLineage> {
        if id.0 < self.pool.total_count() {
            let n = self.pool.get(id);
            Some(NodeLineage {
                id,
                parent: n.parent,
                depth: n.depth,
                branch: n.branch,
                status: n.status,
            })
        } else {
            None
        }
    }

    /// Ids of the nodes created by the latest `process_evaluated` call (#2043),
    /// in creation order: every child that call made, including ones that will
    /// be pruned before they are ever selected. Before the first call this is
    /// the root.
    pub fn last_created(&self) -> std::ops::Range<usize> {
        self.created_from..self.node_counter
    }

    /// The warm-start basis stored on a node (cloned), for the Rust-internal
    /// simplex MILP driver. `None` if the node has no inherited basis (root).
    pub fn node_basis(&self, id: NodeId) -> Option<crate::lp::basis::Basis> {
        self.pool.get(id).basis.as_deref().cloned()
    }

    /// Stored warm-start bases of the frontier nodes (D2 W1 cut-row deletion).
    pub fn frontier_bases(&self) -> impl Iterator<Item = &crate::lp::basis::Basis> {
        self.pool.frontier_bases()
    }

    /// Rewrite every stored basis (D2 W1 cut-row deletion); `None` drops it.
    pub fn map_bases(
        &mut self,
        f: impl FnMut(&crate::lp::basis::Basis) -> Option<crate::lp::basis::Basis>,
    ) {
        self.pool.map_bases(f);
    }

    /// Store a node's optimal basis before it is branched, so its children
    /// inherit it as their dual-simplex warm-start state.
    pub fn set_node_basis(&mut self, id: NodeId, basis: Option<crate::lp::basis::Basis>) {
        self.pool.get_mut(id).basis = basis.map(std::sync::Arc::new);
    }

    /// Declare that every attainable objective value lies on the lattice
    /// `k*spacing + offset`, which lets node fathoming use `U - spacing` instead
    /// of the incumbent `U` itself and lets the global dual bound be lifted to
    /// the next lattice point at or above it.
    ///
    /// The caller owns the proof. A `spacing` LARGER than the true one fathoms
    /// nodes that may hold the optimum, and a wrong `offset` lifts the dual bound
    /// past the optimum — both false certificates, the one outcome forbidden
    /// outright (CLAUDE.md §1). So the only supported `spacing` is
    /// [`crate::bnb::obj_integral::objective_granularity`], which refuses rather
    /// than guesses. `offset` must anchor the lattice in the same units
    /// `TreeManager` uses, which include the objective constant (the driver
    /// injects `sobj + obj_const` and imports `sol.obj + obj_const`): either that
    /// constant alone, or it plus the `shift` from
    /// [`crate::bnb::obj_integral::objective_lattice`] when the lattice was
    /// derived by resolving a costed continuous column through its defining
    /// equality row. Anything else mis-anchors the lattice and the rounding below
    /// lifts the dual bound past the optimum. A non-finite or non-positive
    /// `spacing`, or a non-finite `offset`, is ignored.
    ///
    /// `drift` is the [`crate::bnb::obj_integral::ObjLattice::drift`] of the
    /// detected lattice: attainable values lie within `drift` of a lattice point,
    /// and every consumer below widens by it (#1953). A negative or non-finite
    /// `drift` disables the lattice.
    pub fn set_objective_lattice(&mut self, spacing: Option<f64>, offset: f64, drift: f64) {
        self.obj_lattice = match spacing {
            Some(g)
                if g.is_finite()
                    && g > 0.0
                    && offset.is_finite()
                    && drift.is_finite()
                    && drift >= 0.0 =>
            {
                Some(ObjLattice {
                    spacing: g,
                    offset,
                    drift,
                })
            }
            _ => None,
        };
    }

    /// How far below the incumbent a lattice-fathomed node may still reach:
    /// `2 * drift` (see [`Self::cutoff_value`]), zero without a lattice.
    fn lattice_window(&self) -> f64 {
        match self.obj_lattice {
            Some(ObjLattice { drift, .. }) => 2.0 * drift,
            None => 0.0,
        }
    }

    /// The value a node's lower bound must reach before the node can be
    /// fathomed: the incumbent normally, and `incumbent - spacing` once an
    /// objective lattice is known.
    ///
    /// With spacing `g`, the best objective strictly better than an attained
    /// incumbent `U` is `U - g`; a node whose bound exceeds that cannot improve
    /// on `U`. The `+eps` keeps the comparison strict at the lattice point
    /// itself — a node bounded at exactly `U - g` may *contain* the value `U - g`,
    /// which is an improvement, so it must be branched, not fathomed.
    ///
    /// This is the single fathoming cutoff, deliberately: SCIP folds the same
    /// rounding into `primalbound` once (`scip/src/scip/primal.c:428`) so node
    /// fathoming, the leaf queue and the LP objective limit cannot disagree.
    /// Reduced-cost fixing reads the raw incumbent separately in the driver and
    /// is intentionally left alone here.
    ///
    /// With a drift `D` (#1953) the values are only within `D` of the lattice. A
    /// value `v < U` either shares `U`'s lattice point, so `v >= U - 2D`, or sits
    /// at least one spacing below it, so `v <= U - g + 2D`. The cutoff is the
    /// latter; what it may fathom is the band `[U - 2D, U)`, and the global bound
    /// is capped at `U - 2D` to keep that band in the reported bound.
    pub fn cutoff_value(&self) -> f64 {
        self.cutoff_for(self.incumbent_value)
    }

    /// [`Self::cutoff_value`] for an incumbent value `inc` held elsewhere (the
    /// HiGHS-design search keeps its own incumbent; it prunes on the same lattice).
    pub fn cutoff_for(&self, inc: f64) -> f64 {
        match self.obj_lattice {
            Some(ObjLattice {
                spacing,
                drift,
                offset,
            }) if inc.is_finite() => {
                let mut c = inc - spacing + 2.0 * drift;
                // `inc` may sit off the lattice: with an `optimum_only` lattice
                // (`obj_integral::ObjLattice::optimum_only`) an incumbent's
                // continuous column need not be at an interval end, and a caller's
                // `objective_cutoff` is a value of another problem's lattice (#2674:
                // a sub-MIP's fixings shift and coarsen its lattice, so the parent's
                // incumbent is off it). A strictly better value is a lattice point
                // below `inc`; when `inc` is not within the drift window of one, the
                // largest such point is `floor`, not `inc - spacing`, and every
                // attainable value below `inc` is at most that point plus the drift.
                // A value attained on a lattice that holds at every feasible point is
                // always within the window, so this changes nothing for it.
                let k = (inc - offset) / spacing;
                if !k.is_finite() {
                    return inc;
                }
                let near = (k - k.round()).abs() * spacing
                    <= 2.0 * drift + LATTICE_EPS * inc.abs().max(1.0);
                if !near {
                    c = c.max(k.floor() * spacing + offset + drift);
                }
                c + LATTICE_EPS * c.abs().max(1.0)
            }
            _ => inc,
        }
    }

    /// Lift a valid dual bound to the smallest lattice value at or above it.
    ///
    /// If every attainable objective is a lattice point and `v` is a valid lower
    /// bound on the optimum, then the optimum — being a lattice point ≥ `v` — is
    /// at least `ceil((v - offset)/g)*g + offset`. This is the half of objective
    /// integrality that *certifies*: it is what turns a frontier stuck at 7.72
    /// under an optimum of 8 into a closed gap. HiGHS applies the same lift to
    /// its dual bound (`highs/src/mip/HighsMipSolver.cpp`, the `ceil` guarded by
    /// `objectiveFunction.isIntegral()`).
    ///
    /// The `-eps` before the ceiling is load-bearing in the other direction: an
    /// LP dual bound that lands a hair above a lattice point (7.72 is exact, but
    /// `8.0000000001` happens) must not be lifted a whole unit past the optimum.
    /// The result is floored at `v` so the lift can only ever tighten.
    ///
    /// With a drift `D` (#1953): the optimum `v* >= v` is within `D` of a lattice
    /// point `L >= v - D`, so `v* >= ceil_lattice(v - D) - D`.
    pub fn round_bound_up(&self, v: f64) -> f64 {
        let Some(ObjLattice {
            spacing,
            offset,
            drift,
            ..
        }) = self.obj_lattice
        else {
            return v;
        };
        if !v.is_finite() {
            return v;
        }
        let k = (v - drift - offset) / spacing;
        if !k.is_finite() {
            return v;
        }
        let lifted = (k - LATTICE_EPS * k.abs().max(1.0)).ceil() * spacing + offset - drift;
        if lifted.is_finite() && lifted > v {
            lifted
        } else {
            v
        }
    }

    /// Get the current incumbent solution, if any.
    pub fn incumbent(&self) -> Option<(&[f64], f64)> {
        self.incumbent_solution
            .as_ref()
            .map(|sol| (sol.as_slice(), self.incumbent_value))
    }

    /// A part of the box leaves the search with nothing proved about it but `bound`, a valid
    /// lower bound over it (#2610: the values of the integers that a caller refused a point
    /// of, whose other points were not asked about). The global bound stays at or below it.
    pub(crate) fn leave_open(&mut self, bound: f64) {
        self.unresolved_floor = self.unresolved_floor.min(bound);
    }

    /// Set a branch hint for a specific node.
    ///
    /// The next call to `process_evaluated` will use this variable index
    /// instead of most-fractional branching for the given node, provided
    /// the variable is actually fractional. The hint is consumed after use.
    /// A hint on a column that is not an integer variable is ignored (#2165
    /// review): the hint arm's integer split is not a valid cover of a continuous
    /// column.
    pub fn set_branch_hint(&mut self, node_id: NodeId, var_index: usize) {
        self.branch_hints.insert(node_id, var_index);
    }

    /// Whether flat column `j` belongs to an integer (or binary) variable.
    fn is_integer_col(&self, j: usize) -> bool {
        self.integer_vars
            .iter()
            .any(|v| v.is_integer && j >= v.offset && j < v.offset + v.size)
    }

    /// Return branching candidate info for a solution vector.
    ///
    /// For each fractional integer variable, returns:
    /// `(var_index, frac_part, observation_count, pseudocost_score)`.
    ///
    /// This allows the Python orchestrator to identify unreliable candidates
    /// and perform strong branching before calling `process_evaluated`.
    pub fn score_candidates(&self, solution: &[f64]) -> Vec<(usize, f64, u32, f64)> {
        let mut candidates = Vec::new();
        for var in &self.integer_vars {
            if !var.is_integer {
                continue;
            }
            for i in 0..var.size {
                let idx = var.offset + i;
                if idx >= solution.len() {
                    continue;
                }
                let val = solution[idx];
                let frac = val - val.floor();
                if frac > 1e-5 && frac < 1.0 - 1e-5 {
                    let obs = self.pseudocosts.observation_count(idx);
                    let score = self.pseudocosts.score(idx, frac);
                    candidates.push((idx, frac, obs, score));
                }
            }
        }
        candidates
    }

    /// Set the branching rule (see [`crate::bnb::branching::BranchRule`]). Changes
    /// only which column a node splits on, never a bound.
    pub fn set_branch_rule(&mut self, rule: crate::bnb::branching::BranchRule) {
        self.branch_rule = rule;
    }

    /// The branching rule in force.
    pub fn branch_rule(&self) -> crate::bnb::branching::BranchRule {
        self.branch_rule
    }

    /// Get the reliability threshold for pseudocost branching.
    pub fn get_reliability_threshold(&self) -> u32 {
        self.reliability_threshold
    }

    /// Fold strong-branching probe results into the pseudocost tracker. Each
    /// optimal probe is an exact pseudocost observation `(var, frac, Δobj,
    /// is_down)`; recording them (in addition to the retroactive child-result
    /// updates) is the reliability-branching feedback loop that lets a probed
    /// variable reach the reliability threshold and stop being re-probed. The
    /// delta is passed as `child_lb - parent_lb` with `parent_lb = 0`, matching
    /// `Pseudocosts::update`'s use of only the difference. Affects branching
    /// variable *selection* only — never a bound — so soundness is untouched.
    pub fn record_sb_observations(&mut self, obs: &[(usize, f64, f64, bool)]) {
        for &(var_index, frac, delta, is_down) in obs {
            self.pseudocosts
                .update(var_index, 0.0, delta, frac, is_down);
        }
    }

    /// Replace a node's structural variable bounds with node-propagation
    /// (FBBT) tightened ones, so its children inherit the contracted box. A
    /// sound contraction (the tightened box is a subset of the original), so no
    /// feasible integer point is lost. Called in the batch reduce before
    /// `process_evaluated` branches the node.
    pub fn set_node_bounds(&mut self, node_id: NodeId, lb: Vec<f64>, ub: Vec<f64>) {
        let node = self.pool.get_mut(node_id);
        // #2092: a pending child's box may still be shared; materialize it so the
        // length test below compares against the real box, never an empty one.
        node.materialize_box();
        if lb.len() == node.lb.len() {
            node.lb = lb;
        }
        if ub.len() == node.ub.len() {
            node.ub = ub;
        }
    }

    /// Raise a node's stored lower bound, keeping the tighter of the two.
    ///
    /// The companion to [`Self::requeue_node`] (#1141). Re-opening a node throws
    /// its evaluation away and leaves it on the *parent-inherited* bound — which
    /// is valid, but is the bound the tree already had. On a fractional-separation
    /// re-queue that is a measurable loss: the node's own LP optimum over its box
    /// IS a valid lower bound for that box (the relaxation it was computed on is a
    /// relaxation of the problem, and adding the separator's cuts can only tighten
    /// it), so discarding it drops the frontier minimum for no reason. Measured on
    /// `clay0303hfsg`: the master's reported dual bound fell 1700.0 -> 3.98e-12
    /// purely because 40 separated nodes went back into the frontier carrying
    /// their parents' bounds.
    ///
    /// Monotone by construction — it never lowers a bound, so it cannot weaken
    /// `global_lower_bound`, and it never raises one above what an evaluation
    /// proved, so it cannot fabricate one. A non-finite `bound` is ignored.
    pub fn raise_node_bound(&mut self, node_id: NodeId, bound: f64) {
        if !bound.is_finite() {
            return;
        }
        let node = self.pool.get_mut(node_id);
        if bound > node.local_lower_bound {
            node.local_lower_bound = bound;
        }
    }

    /// Return an exported node to the open frontier without importing a result.
    ///
    /// The single-tree lazy-constraint path (#1060) calls this when a user
    /// separator vetoes the integer point a node's relaxation found: the node
    /// keeps its (parent-inherited) lower bound and is re-solved against the
    /// cut-augmented matrix on a later batch. The caller MUST NOT also import a
    /// `NodeResult` for it — `import_results` asserts `Evaluated` status and
    /// would queue a `PendingResult` for a node that is open again.
    ///
    /// Re-opening rather than sentinelling is what keeps this sound: the veto
    /// says "this *point* is not acceptable", never "this *box* is empty", and
    /// the sentinel spells the latter (see `NodePool::reopen`).
    pub fn requeue_node(&mut self, node_id: NodeId) {
        self.pool.reopen(node_id);
    }

    /// Inject an externally-found incumbent (e.g. from a primal heuristic).
    ///
    /// Updates the incumbent only if `obj_val` is strictly better than the
    /// current incumbent value. Returns `true` if the incumbent was updated.
    pub fn inject_incumbent(&mut self, solution: Vec<f64>, obj_val: f64) -> bool {
        if obj_val < self.incumbent_value {
            self.incumbent_value = obj_val;
            crate::bnb::milp_driver::incumbent_pool::record(&solution, obj_val);
            self.incumbent_solution = Some(solution);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_integer_vars() -> Vec<VarBranchInfo> {
        vec![VarBranchInfo {
            offset: 0,
            size: 2,
            is_integer: true,
        }]
    }

    /// #2092 review: importing a result for a node that never went through
    /// `export_batch` must fail loudly in every build, not branch on an empty box.
    #[test]
    #[should_panic(expected = "not in Evaluated status")]
    fn import_of_an_unexported_node_panics() {
        let mut tm = TreeManager::new(
            2,
            vec![0.0; 2],
            vec![1.0; 2],
            simple_integer_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        let batch = tm.export_batch(1);
        let root = batch.node_ids[0];
        tm.import_results(&[NodeResult {
            node_id: root,
            lower_bound: 0.0,
            solution: vec![0.5, 0.5],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();
        // The root's children are pending: their boxes are still shared.
        let child = NodeId(tm.last_created().start);
        tm.import_results(&[NodeResult {
            node_id: child,
            lower_bound: 0.0,
            solution: vec![0.5, 0.5],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
    }

    #[test]
    fn test_tree_manager_lifecycle() {
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            simple_integer_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();

        let stats = tm.stats();
        assert_eq!(stats.total_nodes, 1);
        assert_eq!(stats.open_nodes, 1);
        assert_eq!(stats.incumbent_value, f64::INFINITY);

        // Export root node.
        let batch = tm.export_batch(10);
        assert_eq!(batch.node_ids.len(), 1);
        assert_eq!(batch.lb[0], vec![0.0, 0.0]);
        assert_eq!(batch.ub[0], vec![1.0, 1.0]);

        // Simulate relaxation: solution (0.5, 0.7), obj=1.2, not integer-feasible.
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1.2,
            solution: vec![0.5, 0.7],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);

        let proc_stats = tm.process_evaluated();
        assert_eq!(proc_stats.branched, 1);
        assert_eq!(proc_stats.pruned, 0);
        assert_eq!(proc_stats.fathomed, 0);

        // Should have 2 children now.
        let stats = tm.stats();
        assert_eq!(stats.total_nodes, 3);
        assert_eq!(stats.open_nodes, 2);
    }

    /// #2043: every child carries its parent, depth and the branch that made it,
    /// and `last_created` names exactly the children of the latest process.
    #[test]
    fn test_node_lineage_records_the_branch() {
        use crate::bnb::node::BranchRecord;
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![3.0, 3.0],
            simple_integer_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        assert_eq!(tm.last_created(), 0..1);
        let root = tm.node_lineage(NodeId(0)).unwrap();
        assert_eq!((root.parent, root.depth, root.branch), (None, 0, None));

        let batch = tm.export_batch(10);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1.0,
            solution: vec![1.5, 2.0],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();
        assert_eq!(tm.last_created(), 1..3);
        assert_eq!(
            tm.node_lineage(NodeId(0)).unwrap().status,
            NodeStatus::Branched
        );

        let down = tm.node_lineage(NodeId(1)).unwrap();
        let up = tm.node_lineage(NodeId(2)).unwrap();
        for c in [down, up] {
            assert_eq!(c.parent, Some(NodeId(0)));
            assert_eq!(c.depth, 1);
        }
        // x0 = 1.5 is the only fractional column: x0 <= 1 | x0 >= 2.
        assert_eq!(
            down.branch,
            Some(BranchRecord {
                var: 0,
                up: false,
                value: 1.0
            })
        );
        assert_eq!(
            up.branch,
            Some(BranchRecord {
                var: 0,
                up: true,
                value: 2.0
            })
        );
        // The recorded bound is the one the child's box carries.
        let (_, dub) = tm.node_box(NodeId(1)).unwrap();
        let (ulb, _) = tm.node_box(NodeId(2)).unwrap();
        assert_eq!((dub[0], ulb[0]), (1.0, 2.0));
        assert!(tm.node_lineage(NodeId(3)).is_none());
    }

    #[test]
    fn test_pruning() {
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            simple_integer_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();

        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 5.0,
            solution: vec![1.0, 0.0],
            is_feasible: true,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        let stats = tm.process_evaluated();
        assert_eq!(stats.fathomed, 1);
        assert_eq!(stats.incumbent_updates, 1);
        assert_eq!(tm.incumbent().unwrap().1, 5.0);
    }

    #[test]
    fn certified_infeasible_prunes_without_an_incumbent() {
        // #956 T3' regression. Pruning by bound is `lower_bound >= incumbent_value`
        // and `incumbent_value` starts at `+inf`, so a node whose region is PROVEN
        // empty — encoded by the caller as a large finite sentinel bound — was
        // never pruned before an incumbent existed, i.e. never at all on an
        // infeasible model. Measured consequence: `x*y >= 0.6, x + y <= 1` on the
        // unit box certified 3603/3603 of its node LPs infeasible and still ran
        // 4000+ nodes to the time limit.
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        let batch = tm.export_batch(1);
        assert_eq!(tm.incumbent_value, f64::INFINITY, "no incumbent yet");

        // A huge finite sentinel bound, exactly as the Python orchestrator encodes
        // an infeasible node — and NOT >= +inf, which is the whole defect.
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1e30,
            solution: vec![3.5],
            is_feasible: false,
            certified_infeasible: true,
            sentinel_is_exclusion: false,
        }]);
        let stats = tm.process_evaluated();

        assert_eq!(stats.pruned, 1, "a proven-empty region must prune");
        assert_eq!(stats.branched, 0, "a proven-empty region must not branch");
        assert!(tm.is_finished(), "tree should be exhausted, not still open");
    }

    /// The same sentinel WITHOUT a certificate must still branch — fathoming a
    /// mere failure sentinel is #927's false-certificate mode.
    #[test]
    fn uncertified_sentinel_still_branches_without_an_incumbent() {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1e30,
            solution: vec![3.5],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        let stats = tm.process_evaluated();
        assert_eq!(stats.pruned, 0, "an UNPROVEN sentinel must not prune");
    }

    /// #1038: a sentinelled node whose solution happens to be integer-feasible
    /// must never be promoted to the incumbent, even with no incumbent yet.
    ///
    /// This is how a `incumbent_callback` veto (and a `lazy_constraints` cut) is
    /// communicated: the orchestrator rewrites the node's bound to 1e30. That
    /// value is finite, so the node used to pass the `trusted`/`bound_trusted`
    /// checks and — because `1e30 >= +inf` is false, so the bound-cut in step 1
    /// could not fire before the first incumbent — was fathomed AND promoted,
    /// making the VETOED point the incumbent and reporting it `optimal`.
    ///
    /// C-47 split the tail of this test by the sentinel's MEANING. The
    /// bound-treatment assertions below used to be written once, for a sentinel
    /// that did not say which kind it was; with `sentinel_prune_guard()` ON a
    /// *failure* sentinel no longer becomes the node's bound, so it fathoms
    /// untrusted and pins the tree bound at -inf — which is the whole point of
    /// the guard. A declared *exclusion* keeps the pre-existing treatment.
    #[test]
    fn sentinelled_integer_node_is_never_promoted_to_the_incumbent() {
        for is_exclusion in [false, true] {
            sentinelled_integer_node_is_never_promoted_inner(is_exclusion);
        }
    }

    fn sentinelled_integer_node_is_never_promoted_inner(is_exclusion: bool) {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        let batch = tm.export_batch(1);
        assert_eq!(tm.incumbent_value, f64::INFINITY, "no incumbent yet");

        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1e30,   // the orchestrator's exclusion sentinel
            solution: vec![3.0], // INTEGER-feasible, and the excluded point
            is_feasible: true,
            certified_infeasible: false,
            sentinel_is_exclusion: is_exclusion,
        }]);
        let stats = tm.process_evaluated();

        assert_eq!(
            stats.incumbent_updates, 0,
            "a sentinelled (callback-excluded) point must not become the incumbent"
        );
        assert!(
            tm.incumbent_solution.is_none(),
            "no incumbent solution may be recorded from a sentinelled node, got {:?}",
            tm.incumbent_solution
        );
        assert_eq!(
            tm.incumbent_value,
            f64::INFINITY,
            "the sentinel must not become the incumbent value"
        );
        // The fix is confined to TRUST, not routing: the node still branches, so
        // its subtree is explored rather than silently removed (#927), and the
        // tree bound is not discarded — the orchestrator's `_taint_floor_internal`
        // is what keeps a sentinelled node's bound honest.
        assert_eq!(
            stats.fathomed, 1,
            "every integer variable is fixed here, so the node has no branch direction \
             and is fathomed — the point is that it is fathomed WITHOUT being promoted"
        );
        // A DECLARED exclusion is a region the caller removed on purpose, so no
        // bound is owed for it and the tree bound survives. A *failure* sentinel
        // is a subtree nobody bounded: the guard demotes it to -inf at import, it
        // fathoms untrusted here, and the tree bound must go to -inf with it.
        //
        // The pre-C-47 text asserted the first for both, on the measured ground
        // that it "costs m3 its certificate". The graduation panel retracts that:
        // with the guard ON, m3 still exits `optimal obj=37.80000007276868
        // bound=37.8 cert=True nodes=0`, identical to the OFF arm — it certifies
        // at the root and never reaches this branch.
        assert_eq!(
            tm.bound_unresolved, !is_exclusion,
            "a declared exclusion must not discard the tree bound; an unbounded \
             subtree must (is_exclusion={is_exclusion})"
        );
        assert_eq!(
            tm.unresolved_floor,
            f64::INFINITY,
            "the 1e30 sentinel must never enter the unresolved floor — capped at the \
             incumbent it would certify the unproven subtree"
        );
    }

    #[test]
    fn test_node_pruned_by_bound() {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();

        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1.0,
            solution: vec![3.5],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();

        // Manually set incumbent to test pruning.
        tm.incumbent_value = 2.0;
        tm.incumbent_solution = Some(vec![3.0]);

        let batch = tm.export_batch(2);
        assert_eq!(batch.node_ids.len(), 2);

        tm.import_results(&[
            NodeResult {
                node_id: batch.node_ids[0],
                lower_bound: 3.0,
                solution: vec![2.5],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
            NodeResult {
                node_id: batch.node_ids[1],
                lower_bound: 5.0,
                solution: vec![5.5],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
        ]);
        let stats = tm.process_evaluated();
        assert_eq!(stats.pruned, 2);
    }

    /// Build a one-variable manager with a single root node, ready to receive a
    /// node result. Used by the objective-lattice tests below.
    fn lattice_tm(granularity: Option<f64>, incumbent: f64) -> TreeManager {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.set_objective_lattice(granularity, 0.0, 0.0);
        tm.initialize();
        tm.incumbent_value = incumbent;
        tm.incumbent_solution = Some(vec![3.0]);
        tm
    }

    /// Feed one node a fractional bound `lb` and report whether it was fathomed.
    fn fathomed_at(tm: &mut TreeManager, lb: f64) -> bool {
        let batch = tm.export_batch(1);
        assert_eq!(
            batch.node_ids.len(),
            1,
            "fixture must hand out exactly one node"
        );
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: lb,
            solution: vec![3.5],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated().pruned == 1
    }

    /// The whole point of the rule, at the line that implements it. A node bounded
    /// at 7.72 under an incumbent of 8 cannot hold anything better than 8 when the
    /// objective only takes integer values — the next attainable value down is 7 —
    /// yet the plain `lb >= incumbent` test keeps branching it. (Measured on
    /// `mk_binpack`: 551,849 nodes with the bound frozen at 7.72.)
    ///
    /// Both arms are asserted, so this fails whichever way the rule breaks:
    /// reverting it leaves the node unfathomed, and applying it where no lattice
    /// was proven fathoms a node that may hold the optimum.
    #[test]
    fn objective_lattice_fathoms_a_node_the_plain_cutoff_cannot() {
        let mut with = lattice_tm(Some(1.0), 8.0);
        assert!(
            fathomed_at(&mut with, 7.72),
            "with an integral objective, lb=7.72 under incumbent 8 must fathom"
        );
        let mut without = lattice_tm(None, 8.0);
        assert!(
            !fathomed_at(&mut without, 7.72),
            "with no proven lattice the node must still be branched"
        );
    }

    /// The soundness boundary. A node bounded at exactly `U - g` may *contain* a
    /// solution worth `U - g`, which is a strict improvement, so it must survive.
    /// Fathoming here would be a false certificate (CLAUDE.md §1).
    #[test]
    fn objective_lattice_never_fathoms_the_next_attainable_value() {
        let mut tm = lattice_tm(Some(1.0), 8.0);
        assert!(
            !fathomed_at(&mut tm, 7.0),
            "lb == U - g still admits an improving solution and must be branched"
        );
    }

    /// Granularity below one unit: `U - g` is much closer to `U`, so the rule is
    /// correspondingly weaker — it must not behave as though the spacing were 1.
    #[test]
    fn objective_lattice_respects_a_sub_unit_spacing() {
        let mut coarse = lattice_tm(Some(1.0), 8.0);
        assert!(fathomed_at(&mut coarse, 7.4), "spacing 1 fathoms lb=7.4");
        let mut fine = lattice_tm(Some(0.5), 8.0);
        assert!(
            !fathomed_at(&mut fine, 7.4),
            "spacing 0.5 must NOT fathom lb=7.4 -- a solution worth 7.5 is admissible"
        );
    }

    /// A granularity the caller could not prove, or one that is nonsense, must
    /// degrade to the plain incumbent cutoff rather than silently doing something.
    #[test]
    fn a_nonsense_granularity_is_refused_not_applied() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut tm = lattice_tm(Some(bad), 8.0);
            assert_eq!(
                tm.cutoff_value(),
                8.0,
                "granularity {bad} must be ignored, leaving the plain cutoff"
            );
            assert!(
                !fathomed_at(&mut tm, 7.72),
                "granularity {bad} must not fathom anything"
            );
        }
    }

    /// Without an incumbent there is nothing to subtract from; the cutoff stays at
    /// `+inf` so the lattice cannot make an empty tree prune itself.
    #[test]
    fn objective_lattice_is_inert_before_the_first_incumbent() {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.set_objective_lattice(Some(1.0), 0.0, 0.0);
        assert_eq!(tm.cutoff_value(), f64::INFINITY);
    }

    /// #2674: a cutoff that is not a value of this problem's lattice (a parent's
    /// incumbent handed to a sub-MIP whose fixings coarsened its lattice) keeps every
    /// lattice point strictly below it. With spacing 2 the values are ..., -18, -16,
    /// -14; a cutoff of -15 wants -16, which `cutoff - spacing = -17` fathomed: the
    /// sub-MIP answered infeasible above its own optimum.
    #[test]
    fn off_lattice_cutoff_keeps_the_largest_lattice_point_below_it_2674() {
        let tm = lattice_tm(Some(2.0), f64::INFINITY);
        let c = tm.cutoff_for(-15.0);
        assert!(c >= -16.0, "cutoff {c} fathoms -16 < -15");
        assert!(c < -15.0, "cutoff {c} keeps a value not below -15");
        // On the lattice, the step is a full spacing, as before.
        let c = tm.cutoff_for(-16.0);
        assert!(c >= -18.0 && c < -16.0 - 1.0, "cutoff {c}");
        // With an offset and a drift: values within 0.01 of 0.5 + 2k.
        let mut tm = lattice_tm(Some(2.0), f64::INFINITY);
        tm.set_objective_lattice(Some(2.0), 0.5, 0.01);
        let c = tm.cutoff_for(3.0);
        assert!(c >= 1.5 + 0.01, "cutoff {c} fathoms 1.51 < 3");
        let c = tm.cutoff_for(2.5);
        assert!(c >= 0.5 + 0.01 && c < 2.5 - 0.02 + 1e-9, "cutoff {c}");
    }

    /// The certifying half of the rule. A frontier stuck at 7.72 under an integral
    /// objective proves the optimum is at least 8 — which is exactly how an
    /// odd-hole / bin-packing gap closes without a single extra node.
    #[test]
    fn objective_lattice_lifts_a_fractional_dual_bound_onto_the_lattice() {
        let mut tm = lattice_tm(Some(1.0), 8.0);
        assert!((tm.round_bound_up(7.72) - 8.0).abs() < 1e-12);
        assert!(
            (tm.round_bound_up(7.0) - 7.0).abs() < 1e-12,
            "already on the lattice"
        );
        assert!(
            (tm.round_bound_up(-0.4) - 0.0).abs() < 1e-12,
            "negatives lift too"
        );
        tm.set_objective_lattice(None, 0.0, 0.0);
        assert!(
            (tm.round_bound_up(7.72) - 7.72).abs() < 1e-12,
            "no proven lattice must leave the bound untouched"
        );
    }

    /// The lift must respect the lattice OFFSET, not assume it passes through
    /// zero. With `obj_const = 0.5` the attainable values are 7.5, 8.5, ... so a
    /// bound of 7.72 proves only 8.5 — lifting it to 8.0 would be a bound that no
    /// solution can attain, and lifting to 9.0 would exceed the optimum.
    #[test]
    fn objective_lattice_lift_respects_the_objective_constant() {
        let mut tm = lattice_tm(Some(1.0), 100.0);
        tm.set_objective_lattice(Some(1.0), 0.5, 0.0);
        assert!(
            (tm.round_bound_up(7.72) - 8.5).abs() < 1e-12,
            "got {}",
            tm.round_bound_up(7.72)
        );
        assert!(
            (tm.round_bound_up(8.5) - 8.5).abs() < 1e-12,
            "already on the lattice"
        );
    }

    /// Floating-point noise must not buy a whole unit. A dual bound a hair above
    /// an integer is that integer, not the next one — lifting it would report a
    /// bound above the true optimum, i.e. a false certificate (CLAUDE.md §1).
    #[test]
    fn objective_lattice_lift_does_not_round_up_lp_noise() {
        let tm = lattice_tm(Some(1.0), 100.0);
        let lifted = tm.round_bound_up(8.0 + 1e-11);
        assert!(
            lifted <= 8.0 + 1e-9,
            "noise at 8+1e-11 was lifted to {lifted}, past the optimum"
        );
    }

    /// The lift can only tighten. Whatever the arithmetic does, the returned
    /// value is a valid dual bound iff it is >= the one handed in, so the floor at
    /// `v` is the invariant worth asserting directly.
    /// #1953: with a drift `D` the lift must stay a valid bound (`ceil` of
    /// `v - D`, minus `D`), the cutoff must leave values more than `2D` below the
    /// incumbent alive, and the global bound is capped at `U - 2D`.
    #[test]
    fn objective_lattice_drift_widens_every_consumer() {
        let drifting = |u: f64| {
            let mut tm = lattice_tm(None, u);
            tm.set_objective_lattice(Some(1.0), 0.0, 0.01);
            tm
        };
        let tm = drifting(5.0);
        // v* >= 7.005 is within 0.01 of a lattice point >= 6.995, i.e. >= 7, so the
        // valid lift is 6.99 -- already below 7.005, so no lift.
        assert_eq!(tm.round_bound_up(7.005), 7.005);
        assert!((tm.round_bound_up(6.5) - 6.99).abs() < 1e-9);
        // Values below U lie in [U - 2D, U) or at most U - g + 2D.
        assert!((tm.cutoff_value() - (5.0 - 1.0 + 0.02)).abs() < 1e-8);
        // A node at 4.01 may hold 4.01 + ... up to U - g + 2D = 4.02: keep it.
        assert!(!fathomed_at(&mut drifting(5.0), 4.01));
        // A node at 4.03 may only hold values in [4.98, 5): fathom it, and keep
        // that band in the reported bound.
        let mut tm = drifting(5.0);
        assert!(fathomed_at(&mut tm, 4.03));
        tm.update_global_lower_bound();
        assert!(
            tm.global_lower_bound <= 5.0 - 0.02 + 1e-12,
            "bound {} hides the fathomed band",
            tm.global_lower_bound
        );
    }

    #[test]
    fn objective_lattice_lift_never_loosens_a_bound() {
        let tm = lattice_tm(Some(0.25), 100.0);
        let mut checked = 0;
        let mut lifted_any = 0;
        for i in -400i32..400 {
            let v = i as f64 * 0.0137;
            let r = tm.round_bound_up(v);
            assert!(r >= v - 1e-12, "lift loosened {v} to {r}");
            assert!(
                r <= v + 0.25 + 1e-12,
                "lift overshot a full spacing: {v} -> {r}"
            );
            if r > v + 1e-12 {
                lifted_any += 1;
            }
            checked += 1;
        }
        // CLAUDE.md §6 -- 800 no-ops would prove nothing.
        assert_eq!(checked, 800);
        assert!(lifted_any > 100, "the lift barely fired ({lifted_any})");
    }

    #[test]
    fn test_gap_computation() {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![1.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        assert_eq!(tm.gap(), f64::INFINITY);

        tm.incumbent_value = 10.0;
        tm.global_lower_bound = 5.0;
        assert!((tm.gap() - 0.5).abs() < 1e-10);
    }

    /// R4 (Python-MILP-tree retirement step 6): the max-abs denominator does not
    /// floor at 1, so a near-zero optimum's relative gap is not shrunk by it.
    #[test]
    fn gap_max_abs_does_not_floor_the_denominator_at_one() {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![1.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        assert_eq!(tm.gap_max_abs(), f64::INFINITY);
        tm.incumbent_value = 1e-3;
        tm.global_lower_bound = 0.0;
        assert!((tm.gap() - 1e-3).abs() < 1e-15, "{}", tm.gap());
        assert!(
            (tm.gap_max_abs() - 1.0).abs() < 1e-12,
            "{}",
            tm.gap_max_abs()
        );
        // Large magnitudes: the bound's magnitude enters the denominator too.
        tm.incumbent_value = -100.0;
        tm.global_lower_bound = -200.0;
        assert!((tm.gap() - 1.0).abs() < 1e-12);
        assert!((tm.gap_max_abs() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_absolute_gap_is_not_the_relative_one(/* #1315 */) {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![1.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        assert_eq!(tm.absolute_gap(), f64::INFINITY);

        // Large objective: the relative gap is tiny where the absolute one is not.
        tm.incumbent_value = 40_177.0;
        tm.global_lower_bound = 36_103.0;
        assert!((tm.absolute_gap() - 4074.0).abs() < 1e-9);
        assert!(tm.gap() < 0.11);

        // A bound above the incumbent is numerical noise, not a closed search:
        // clamped to zero exactly as `gap()` does, never reported negative.
        tm.global_lower_bound = 40_178.0;
        assert_eq!(tm.absolute_gap(), 0.0);

        // No incumbent, no gap.
        tm.incumbent_value = f64::INFINITY;
        assert_eq!(tm.absolute_gap(), f64::INFINITY);
    }

    #[test]
    fn test_global_lower_bound_capped_at_incumbent() {
        // Regression: when the incumbent improves below an already-open node's
        // bound (before that node is re-pruned), the global lower bound must be
        // capped at the incumbent — never exceed it. An uncapped bound yields a
        // negative gap (masked by the clamp in `gap()`) and an unsound
        // "bound > objective" at a certified-optimal exit.
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![1.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        // One open node whose bound sits above the (later, better) incumbent.
        let node = tm.pool.get_mut(NodeId(0));
        node.local_lower_bound = 2.48;
        node.status = NodeStatus::Evaluated;
        tm.incumbent_value = 1.92;

        tm.update_global_lower_bound();

        assert!(
            tm.global_lower_bound <= tm.incumbent_value + 1e-12,
            "global_lower_bound {} must not exceed incumbent {}",
            tm.global_lower_bound,
            tm.incumbent_value
        );
        assert!((tm.global_lower_bound - 1.92).abs() < 1e-12);
        assert!(tm.gap() >= 0.0);
    }

    #[test]
    fn test_unresolved_bound_not_collapsed_to_incumbent() {
        // Issue #467: a node fathomed with no branching direction and no valid
        // finite dual bound (an unbounded-below / spatially-unbranchable root)
        // must NOT let the tree declare `global_lower_bound := incumbent`. The
        // bound must stay -inf so the gap is infinite and the search reports
        // feasible/unknown, never a false optimal.
        let mut tm = TreeManager::new(
            1,
            vec![f64::NEG_INFINITY],
            vec![f64::INFINITY],
            vec![],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        // An incumbent was injected (e.g. a local NLP / feasibility-pump point).
        tm.incumbent_value = 0.2986;
        tm.incumbent_solution = Some(vec![0.0]);
        // The (only) node was fathomed with no valid bound: mark it Fathomed with
        // a -inf local bound and flag the tree bound unresolved, mirroring the
        // no-branch-candidate / untrusted-node fathom sites in `process_evaluated`.
        {
            let node = tm.pool.get_mut(NodeId(0));
            node.local_lower_bound = f64::NEG_INFINITY;
            node.status = NodeStatus::Fathomed;
        }
        tm.bound_unresolved = true;

        tm.update_global_lower_bound();

        assert_eq!(
            tm.global_lower_bound,
            f64::NEG_INFINITY,
            "unresolved subtree must keep global_lower_bound at -inf, not the incumbent"
        );
        assert_eq!(
            tm.gap(),
            f64::INFINITY,
            "an unresolved -inf bound must yield an infinite gap (never a certified 0)"
        );
    }

    #[test]
    fn test_resolved_root_close_still_collapses_to_incumbent() {
        // Contrast to the #467 case: when the bound is NOT flagged unresolved (a
        // node was closed with a valid finite bound), the standard
        // "all nodes closed → global_lower_bound = incumbent" behaviour must be
        // preserved (the honest root-close, e.g. `chance`/`st_miqp3`).
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![1.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        tm.incumbent_value = -6.0;
        {
            let node = tm.pool.get_mut(NodeId(0));
            node.local_lower_bound = -6.0;
            node.status = NodeStatus::Fathomed;
        }
        // bound_unresolved stays false.
        tm.update_global_lower_bound();
        assert!((tm.global_lower_bound - (-6.0)).abs() < 1e-12);
        assert!(tm.gap() < 1e-9);
    }

    #[test]
    fn test_empty_batch_on_empty_pool() {
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            simple_integer_vars(),
            SelectionStrategy::BestFirst,
        );
        let batch = tm.export_batch(10);
        assert!(batch.node_ids.is_empty());
        assert!(batch.lb.is_empty());
        assert!(batch.ub.is_empty());
    }

    #[test]
    fn test_is_finished_no_open_nodes() {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![1.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();

        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 3.0,
            solution: vec![1.0],
            is_feasible: true,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();

        assert!(tm.is_finished());
    }

    #[test]
    fn test_determinism() {
        let mut results = Vec::new();
        for _ in 0..3 {
            let mut tm = TreeManager::new(
                2,
                vec![0.0, 0.0],
                vec![5.0, 5.0],
                vec![VarBranchInfo {
                    offset: 0,
                    size: 2,
                    is_integer: true,
                }],
                SelectionStrategy::BestFirst,
            );
            tm.initialize();

            let batch = tm.export_batch(1);
            tm.import_results(&[NodeResult {
                node_id: batch.node_ids[0],
                lower_bound: 1.0,
                solution: vec![2.3, 1.7],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            }]);
            let stats = tm.process_evaluated();

            let batch2 = tm.export_batch(2);
            results.push((
                tm.stats().total_nodes,
                stats.branched,
                batch2.node_ids.clone(),
                batch2.lb.clone(),
                batch2.ub.clone(),
            ));
        }
        assert_eq!(results[0], results[1]);
        assert_eq!(results[1], results[2]);
    }

    #[test]
    fn test_incumbent_update_on_better_feasible() {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();

        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 10.0,
            solution: vec![5.0],
            is_feasible: true,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();
        assert_eq!(tm.incumbent().unwrap().1, 10.0);
    }

    #[test]
    fn test_failed_node_lp_never_becomes_incumbent() {
        // A node whose LP failed (iteration limit / numerical) reports
        // is_feasible=false, a non-finite (-inf) bound, and an untrusted
        // bound-box midpoint as its "solution". With integer bounds [0, 10] the
        // midpoint 5.0 is integral, so is_integer_feasible() is spuriously true.
        // The failed node must NOT be promoted to the incumbent at -inf.
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();

        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: f64::NEG_INFINITY,
            solution: vec![5.0],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();

        // No trusted feasible point was found, so there must be no incumbent
        // (and certainly not one valued at -inf).
        assert!(tm.incumbent().is_none());
    }

    #[test]
    fn test_pseudocost_updates_retroactive() {
        // Verify that pseudocosts are updated when child results arrive.
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 2,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();

        // Root: fractional at (3.5, 4.5), lb=1.0.
        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1.0,
            solution: vec![3.5, 4.5],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();
        // Root branched on the most-fractional variable (both are 0.5 from
        // integer, tie-break picks first = var 0 or var 1).

        // Export the two children.
        let batch = tm.export_batch(2);
        assert_eq!(batch.node_ids.len(), 2);

        // Simulate child results with higher LBs.
        tm.import_results(&[
            NodeResult {
                node_id: batch.node_ids[0],
                lower_bound: 3.0, // LB improved by 2.0 from parent's 1.0
                solution: vec![3.0, 4.5],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
            NodeResult {
                node_id: batch.node_ids[1],
                lower_bound: 2.5, // LB improved by 1.5 from parent's 1.0
                solution: vec![4.0, 4.5],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
        ]);
        let stats = tm.process_evaluated();
        // Both children should have updated pseudocosts (branched further).
        assert_eq!(stats.branched, 2);
        // Pseudocosts should have been updated (2 observations total).
    }

    #[test]
    fn test_pseudocost_ignores_infeasible_child_sentinel() {
        // An LP-infeasible child comes back from the MILP driver with the 1e30
        // exclusion sentinel (`sentinel_is_exclusion`), which `import_results`
        // keeps as its `local_lower_bound`. The retroactive pseudocost update runs
        // before pruning, and used to record (1e30 - parent_lb)/frac as a gain.
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1.0,
            solution: vec![3.5],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();
        let batch = tm.export_batch(2);
        assert_eq!(batch.node_ids.len(), 2);
        tm.import_results(&[
            NodeResult {
                node_id: batch.node_ids[0],
                lower_bound: 2.0,
                solution: vec![3.0],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
            NodeResult {
                node_id: batch.node_ids[1],
                lower_bound: 1e30,
                solution: vec![0.0],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: true,
            },
        ]);
        let stats = tm.process_evaluated();
        assert!(stats.pruned >= 1, "the sentinel child is pruned");
        // Exactly one observation (the feasible child), worth (2-1)/0.5 = 2.
        assert_eq!(tm.pseudocosts.observation_count(0), 1);
        let worst = tm.pseudocosts.down_cost(0).max(tm.pseudocosts.up_cost(0));
        assert!(worst < 1e3, "sentinel leaked into the pseudocost: {worst}");
    }

    #[test]
    fn test_unreliable_candidates_returned() {
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            simple_integer_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();

        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 0.0,
            solution: vec![0.5, 0.5],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        let stats = tm.process_evaluated();
        // With no pseudocost observations and threshold=8, both fractional
        // variables should be unreliable.
        assert!(!stats.unreliable_candidates.is_empty());
        assert!(stats.branched > 0);
    }

    #[test]
    fn test_full_solve_two_binary_vars() {
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 2,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();

        // Root relaxation: fractional.
        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 0.0,
            solution: vec![0.5, 0.5],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();

        // Two children.
        let batch = tm.export_batch(2);
        assert_eq!(batch.node_ids.len(), 2);

        tm.import_results(&[
            NodeResult {
                node_id: batch.node_ids[0],
                lower_bound: 1.0,
                solution: vec![0.0, 0.5],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
            NodeResult {
                node_id: batch.node_ids[1],
                lower_bound: 0.5,
                solution: vec![1.0, 0.5],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
        ]);
        tm.process_evaluated();

        // Export grandchildren.
        let batch = tm.export_batch(4);
        assert!(!batch.node_ids.is_empty());

        let mut node_results = Vec::new();
        for (i, &nid) in batch.node_ids.iter().enumerate() {
            node_results.push(NodeResult {
                node_id: nid,
                lower_bound: (i as f64) + 1.0,
                solution: batch.lb[i].clone(),
                is_feasible: true,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            });
        }
        tm.import_results(&node_results);
        tm.process_evaluated();

        assert!(tm.is_finished());
        assert!(tm.incumbent().is_some());
    }

    // ---- #598 (B1-FIX): failed-relaxation results must stay soundly accounted ----
    //
    // A node whose relaxation FAILED is imported with a raw -inf bound and an
    // untrusted placeholder solution (the box midpoint). `import_results` floors
    // the bound at the parent-inherited value, which is finite below a solved
    // ancestor — so `node_lb.is_finite()` can NOT detect the failure. Pre-fix,
    // such a node whose midpoint happened to be integral (e.g. branching had
    // fixed every integer variable) was fathomed as "integer feasible" in convex
    // mode and PROMOTED TO THE INCUMBENT at the parent's lower bound — a false
    // incumbent at an unverified point, and an unproven subtree removal.

    fn two_int_vars() -> Vec<VarBranchInfo> {
        vec![
            VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            },
            VarBranchInfo {
                offset: 1,
                size: 1,
                is_integer: true,
            },
        ]
    }

    /// Box midpoint — exactly what `milp_driver::solve_node` hands back as the
    /// untrusted placeholder solution on an IterLimit/Numerical LP exit.
    fn mid(lb: &[f64], ub: &[f64]) -> Vec<f64> {
        lb.iter().zip(ub).map(|(l, u)| 0.5 * (l + u)).collect()
    }

    /// Drive the tree so one child of the root solves fine and becomes the
    /// incumbent (obj 5.0), the other branches; then FAIL one of its children
    /// (raw -inf import, midpoint solution). Returns the tree post-processing.
    fn tm_after_grandchild_lp_failure() -> TreeManager {
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            two_int_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        // Root: lb=1.0, fractional at var 0 -> branch var 0.
        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1.0,
            solution: vec![0.5, 0.0],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();
        // Children c1, c2 (x0 fixed to 0 / 1). c1: good LP, lb=2.0, fractional
        // at var 1 -> branch var 1 (grandchildren have BOTH integers fixed).
        // c2: good LP, integral solution, obj 5.0 -> fathom + incumbent.
        let batch = tm.export_batch(2);
        assert_eq!(batch.node_ids.len(), 2);
        tm.import_results(&[
            NodeResult {
                node_id: batch.node_ids[0],
                lower_bound: 2.0,
                solution: {
                    let mut s = mid(&batch.lb[0], &batch.ub[0]);
                    s[1] = 0.5;
                    s
                },
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
            NodeResult {
                node_id: batch.node_ids[1],
                lower_bound: 5.0,
                solution: batch.lb[1].clone(),
                is_feasible: true,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
        ]);
        tm.process_evaluated();
        assert_eq!(tm.incumbent().map(|(_, v)| v), Some(5.0));
        // Grandchildren g1, g2 (every integer variable fixed; inherited lb 2.0).
        // g1's LP FAILS: raw -inf, box-midpoint solution — which is INTEGRAL
        // here, the exact spurious-int-feasibility trap. g2 solves fine at 6.0
        // (>= incumbent -> rigorously pruned).
        let batch = tm.export_batch(2);
        assert_eq!(batch.node_ids.len(), 2);
        tm.import_results(&[
            NodeResult {
                node_id: batch.node_ids[0],
                lower_bound: f64::NEG_INFINITY,
                solution: mid(&batch.lb[0], &batch.ub[0]),
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
            NodeResult {
                node_id: batch.node_ids[1],
                lower_bound: 6.0,
                solution: mid(&batch.lb[1], &batch.ub[1]),
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
        ]);
        tm.process_evaluated();
        tm
    }

    #[test]
    fn failed_node_with_integral_midpoint_never_becomes_incumbent() {
        // Pre-fix: the failed grandchild's floored bound (2.0, the PARENT's
        // bound) is finite and its box midpoint is integral, so it was fathomed
        // as "integer feasible" and PROMOTED to the incumbent (2.0 at an
        // unverified point), silently replacing the true incumbent 5.0.
        let tm = tm_after_grandchild_lp_failure();
        assert_eq!(
            tm.incumbent().map(|(_, v)| v),
            Some(5.0),
            "a failed relaxation's floored parent bound must never become the incumbent"
        );
        // The unproven removal is floored into the global bound permanently:
        // the removed subtree (bounded below by the inherited 2.0) still
        // constrains it, so the gap honestly stays open.
        let stats = tm.stats();
        assert_eq!(stats.unresolved_floor, 2.0);
        assert_eq!(stats.global_lower_bound, 2.0);
        assert!(
            !stats.bound_unresolved,
            "a finite floor must not -inf-pin the tree"
        );
        // The tree has drained (open_nodes == 0) but the gap honestly stays
        // open: (5.0 - 2.0)/5.0. The driver's `decide_status` refuses both
        // `Optimal` (gap not closed) and `Infeasible` (tree_unresolved) here.
        assert!(
            tm.gap() > 0.5,
            "gap {} must stay open across an unproven subtree removal",
            tm.gap()
        );
    }

    #[test]
    fn failed_node_with_fractional_midpoint_is_branched_not_fathomed() {
        // A failed node whose box still has a branchable integer: it must be
        // BRANCHED (children re-solve fresh relaxations; subtree stays in the
        // frontier), never fathomed or promoted.
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            two_int_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1.5,
            solution: vec![0.5, 0.0],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();
        // One child's LP fails; its box midpoint is fractional at var 1.
        let batch = tm.export_batch(1);
        assert_eq!(batch.node_ids.len(), 1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: f64::NEG_INFINITY,
            solution: mid(&batch.lb[0], &batch.ub[0]),
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        let stats = tm.process_evaluated();
        assert_eq!(
            stats.branched, 1,
            "failed node must be branched, not fathomed"
        );
        assert!(tm.incumbent().is_none());
        let ts = tm.stats();
        // No unproven removal happened: the floor stays disengaged and the
        // frontier (failed node's children at the inherited 1.5 + the sibling)
        // carries the bound.
        assert_eq!(ts.unresolved_floor, f64::INFINITY);
        assert!(ts.open_nodes >= 2, "failed node's children must be open");
        assert_eq!(ts.global_lower_bound, 1.5);
    }

    #[test]
    fn trusted_integral_result_still_fathoms_and_promotes() {
        // Control: a node that produced its OWN finite bound with an integral
        // solution still fathoms and becomes the incumbent (unchanged behavior).
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            simple_integer_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 2.0,
            solution: vec![1.0, 0.0],
            is_feasible: true,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();
        assert_eq!(tm.incumbent().map(|(_, v)| v), Some(2.0));
        assert!(tm.is_finished());
    }

    #[test]
    fn seed_root_bound_makes_global_bound_finite_immediately() {
        // #933 part (a): the seeded root bound is the reported global lower
        // bound from the moment it is installed — before any batch is
        // exported, imported, or processed.
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            simple_integer_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        assert_eq!(tm.stats().global_lower_bound, f64::NEG_INFINITY);
        tm.seed_root_bound(-7.5);
        assert_eq!(tm.stats().global_lower_bound, -7.5);
        // A non-finite seed is ignored, never installed.
        tm.seed_root_bound(f64::NEG_INFINITY);
        tm.seed_root_bound(f64::NAN);
        assert_eq!(tm.stats().global_lower_bound, -7.5);
        // A tighter (larger) seed replaces it; a looser one does not.
        tm.seed_root_bound(-9.0);
        assert_eq!(tm.stats().global_lower_bound, -7.5);
        tm.seed_root_bound(-6.0);
        assert_eq!(tm.stats().global_lower_bound, -6.0);
    }

    #[test]
    fn seed_root_bound_propagates_to_children() {
        // The seed floors node 0, so children inherit it and the frontier
        // minimum stays at/above the seed for the whole search.
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            simple_integer_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        tm.seed_root_bound(1.0);
        let batch = tm.export_batch(1);
        // The root's own relaxation FAILS (raw -inf import): without the seed
        // its children would carry -inf and the tree bound would be pinned
        // there; with it, the floored root bound (the seed) is inherited.
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: f64::NEG_INFINITY,
            solution: vec![0.5, 0.7],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();
        let ts = tm.stats();
        assert!(ts.open_nodes >= 2, "root must have branched");
        assert_eq!(ts.global_lower_bound, 1.0);
    }

    #[test]
    fn seed_root_bound_covers_unresolved_subtrees() {
        // A subtree removed with no bound of its own (#467 pin) is still
        // covered by the root seed: the seed was proved over the WHOLE root
        // box, so the reported bound is the seed, not -inf — and never above
        // the incumbent.
        let mut tm = TreeManager::new(
            1,
            vec![f64::NEG_INFINITY],
            vec![f64::INFINITY],
            vec![],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        tm.incumbent_value = 0.3;
        tm.incumbent_solution = Some(vec![0.0]);
        {
            let node = tm.pool.get_mut(NodeId(0));
            node.status = NodeStatus::Fathomed;
        }
        tm.bound_unresolved = true;
        tm.update_global_lower_bound();
        assert_eq!(tm.global_lower_bound, f64::NEG_INFINITY);
        tm.seed_root_bound(-2.0);
        assert_eq!(tm.global_lower_bound, -2.0);
        // The seed can never lift the reported bound above the incumbent.
        tm.seed_root_bound(0.9);
        assert_eq!(tm.global_lower_bound, 0.3);
    }

    /// Root at bound `root_lb` branched on a fractional point; returns the manager
    /// and the id of one child, whose inherited bound is `root_lb`.
    fn branched_child(root_lb: f64) -> (TreeManager, NodeId) {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![10.0],
            vec![VarBranchInfo {
                offset: 0,
                size: 1,
                is_integer: true,
            }],
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: root_lb,
            solution: vec![3.5],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        assert_eq!(tm.process_evaluated().branched, 1);
        let batch = tm.export_batch(1);
        assert_eq!(batch.node_ids.len(), 1);
        (tm, batch.node_ids[0])
    }

    /// #1296: an integral node whose relaxation value is BELOW its inherited bound
    /// proves that bound invalid. The incumbent must record the point's own value
    /// (before the fix it recorded the floored 3.0, so objective != c·x), and the
    /// tree must flag that its dual bound is no certificate.
    #[test]
    fn integral_node_below_inherited_bound_flags_contradiction() {
        let (mut tm, child) = branched_child(3.0);
        assert!(!tm.stats().bound_contradicted);
        tm.import_results(&[NodeResult {
            node_id: child,
            lower_bound: 1.0,
            solution: vec![3.0],
            is_feasible: true,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        let stats = tm.process_evaluated();
        assert_eq!(stats.incumbent_updates, 1);
        assert_eq!(tm.incumbent().unwrap().1, 1.0);
        assert!(tm.stats().bound_contradicted);
    }

    /// The consistent case keeps the certificate: a value at or above the inherited
    /// bound (within tolerance) is what every valid tree produces.
    #[test]
    fn integral_node_at_or_above_inherited_bound_keeps_certificate() {
        for raw in [4.0, 3.0, 3.0 - 1e-7] {
            let (mut tm, child) = branched_child(3.0);
            tm.import_results(&[NodeResult {
                node_id: child,
                lower_bound: raw,
                solution: vec![3.0],
                is_feasible: true,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            }]);
            tm.process_evaluated();
            assert_eq!(tm.incumbent().unwrap().1, raw);
            assert!(!tm.stats().bound_contradicted, "raw {raw} flagged");
        }
    }

    /// #2163 / #2165 review: the step-2 gate that branches a node instead of
    /// fathoming it applies only to a hint on an INTEGER column. The root here is
    /// integer-feasible within tolerance (`x0 = 3 - 1e-7`, integer) with a
    /// continuous `x1 = 4.5`, at a trusted bound. Three arms:
    /// * no hint: fathomed (control);
    /// * hint on the continuous `x1`: still fathomed -- the integer split
    ///   `x1 <= 4` / `x1 >= 5` would drop `(4, 5)`, so the hint is ignored;
    /// * hint on the integer `x0` (not exactly integral): branched, not fathomed.
    #[test]
    fn hint_gate_applies_to_integer_columns_only_2163() {
        let run = |hint: Option<usize>| {
            let mut tm = TreeManager::new(
                2,
                vec![0.0, 0.0],
                vec![10.0, 10.0],
                vec![
                    VarBranchInfo {
                        offset: 0,
                        size: 1,
                        is_integer: true,
                    },
                    VarBranchInfo {
                        offset: 1,
                        size: 1,
                        is_integer: false,
                    },
                ],
                SelectionStrategy::BestFirst,
            );
            tm.initialize();
            let root = tm.export_batch(1).node_ids[0];
            tm.import_results(&[NodeResult {
                node_id: root,
                lower_bound: 2.0,
                solution: vec![3.0 - 1e-7, 4.5],
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            }]);
            if let Some(j) = hint {
                tm.set_branch_hint(root, j);
            }
            let st = tm.process_evaluated();
            (st.fathomed, st.branched)
        };
        assert_eq!(
            run(None),
            (1, 0),
            "control: integer-feasible root is fathomed"
        );
        assert_eq!(
            run(Some(1)),
            (1, 0),
            "a continuous-column hint must not split"
        );
        assert_eq!(
            run(Some(0)),
            (0, 1),
            "an off-integral integer hint branches"
        );
    }

    fn integral_result(node_id: NodeId, bound: f64) -> NodeResult {
        NodeResult {
            node_id,
            lower_bound: bound,
            solution: vec![3.0],
            is_feasible: true,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }
    }

    /// Branch a root at bound 3.0, then close BOTH children as integral: the
    /// first with `bound` and point value `pv`, the second at 9.0 (pruned once
    /// the first is the incumbent). Leaves no open node.
    fn closed_children(bound: f64, pv: f64) -> TreeManager {
        let (mut tm, first) = branched_child(3.0);
        let second = tm.export_batch(1).node_ids[0];
        tm.import_results_with_point_values(
            &[integral_result(first, bound), integral_result(second, 9.0)],
            &[pv, f64::NAN],
        )
        .unwrap();
        tm.process_evaluated();
        assert_eq!(tm.stats().open_nodes, 0);
        tm
    }

    /// #2067: a convex integral node imported with a proved bound BELOW its
    /// point's objective records the point's objective as the incumbent and keeps
    /// the proved bound as the global dual bound, so the tree never reports a
    /// bound above what it proved -- the closed subtree may hold a point down to
    /// the proved bound.
    #[test]
    fn point_value_above_bound_keeps_bound_as_floor_2067() {
        let tm = closed_children(3.5, 3.5 + 2e-7);
        assert_eq!(tm.incumbent().unwrap().1, 3.5 + 2e-7);
        let ts = tm.stats();
        assert_eq!(ts.safe_fathom_floor, 3.5);
        // The pre-#2067 tree reports the point value here: a bound 2e-7 above
        // what the node proved.
        assert_eq!(ts.global_lower_bound, 3.5);
        assert!(!ts.bound_contradicted);
        assert!(tm.point_values.is_empty());
    }

    /// A proved bound ABOVE the point's value (the point is feasible only to a
    /// solver tolerance): the incumbent records the point's value, the capped
    /// `global_lower_bound` collapses onto it as before, and `proved_lower_bound`
    /// keeps what the closed leaves proved. The #1296 test reads the inherited
    /// (ancestor) bound, which the point does not contradict.
    #[test]
    fn proved_bound_above_point_value_is_kept_uncapped() {
        let pv = 3.5 - 1e-5;
        let tm = closed_children(3.5, pv);
        let ts = tm.stats();
        assert_eq!(tm.incumbent().unwrap().1, pv);
        assert_eq!(ts.global_lower_bound, pv, "the capped bound is unchanged");
        assert_eq!(
            ts.proved_lower_bound, 3.5,
            "min(closed 3.5, pruned sibling 9.0)"
        );
        assert_eq!(ts.safe_fathom_floor, f64::INFINITY);
        // `node_lb` (3.5) exceeds the value by more than the 1e-6 tolerance; the
        // ancestor bound (3.0) does not.
        assert!(pv + 1e-6 * (1.0 + pv.abs()) < 3.5);
        assert!(!ts.bound_contradicted);
    }

    /// The narrowed #1296 test still catches an ANCESTOR bound the point
    /// contradicts when the node's own bound is above its point value.
    #[test]
    fn ancestor_contradiction_is_still_caught_above_point_value() {
        let tm = closed_children(3.5, 2.0); // parent bound 3.0 > 2.0
        assert!(tm.stats().bound_contradicted);
    }

    /// Where the node's own bound is at most its point value -- every driver
    /// before the keep-proved import -- the #1296 test is the pre-change one, and
    /// `proved_lower_bound` equals `global_lower_bound` on an exhausted tree.
    #[test]
    fn proved_lower_bound_matches_the_capped_bound_on_legacy_imports() {
        for (bound, pv) in [(3.5, f64::NAN), (3.5, 3.5 + 2e-7), (3.5, 3.5)] {
            let ts = closed_children(bound, pv).stats();
            assert_eq!(ts.proved_lower_bound, ts.global_lower_bound, "{bound} {pv}");
            assert!(!ts.bound_contradicted);
        }
        // A node whose OWN bound (2.0) is below the inherited one (3.0) and whose
        // value is below the inherited one: contradicted, exactly as before.
        let ts = closed_children(2.0, 2.0).stats();
        assert!(ts.bound_contradicted);
    }

    /// With nodes still open the proved bound is the frontier minimum, uncapped;
    /// an unresolved tree reports the root seed, as `global_lower_bound` does.
    #[test]
    fn proved_lower_bound_reads_the_open_frontier_and_unresolved_tree() {
        let (tm, _first) = branched_child(3.0);
        let ts = tm.stats();
        assert_eq!(ts.proved_lower_bound, 3.0);
        let mut tm = tm;
        tm.bound_unresolved = true;
        assert_eq!(tm.stats().proved_lower_bound, f64::NEG_INFINITY);
    }

    /// A non-finite point value is the pre-#2067 import: the bound is the point
    /// value, and no floor is recorded. A length mismatch is refused.
    #[test]
    fn missing_point_value_is_the_legacy_import_2067() {
        for pv in [f64::NAN, f64::INFINITY] {
            let tm = closed_children(3.5, pv);
            assert_eq!(tm.incumbent().unwrap().1, 3.5);
            assert_eq!(tm.stats().safe_fathom_floor, f64::INFINITY);
            assert_eq!(tm.stats().global_lower_bound, 3.5);
        }
        let (mut tm, child) = branched_child(3.0);
        assert!(tm
            .import_results_with_point_values(&[integral_result(child, 3.5)], &[])
            .is_err());
    }

    /// The floor never lifts above a later, better incumbent: the global bound is
    /// still capped there.
    #[test]
    fn safe_floor_is_capped_by_a_better_incumbent_2067() {
        let mut tm = closed_children(4.0, 4.0 + 1e-7);
        assert_eq!(tm.stats().safe_fathom_floor, 4.0);
        assert!(tm.inject_incumbent(vec![3.0], 3.2));
        // `inject_incumbent` does not recompute the bound; the next processing
        // pass does.
        tm.process_evaluated();
        let ts = tm.stats();
        assert!(
            ts.global_lower_bound <= 3.2,
            "bound {} above incumbent",
            ts.global_lower_bound
        );
    }

    /// Build the shape of the defect: the root branches; one child returns a
    /// clean integer-feasible point (incumbent 5.0); its sibling returns the
    /// `1e30` sentinel for the reason `is_exclusion` selects.
    fn tm_after_sibling_sentinel(is_exclusion: bool) -> TreeManager {
        let mut tm = TreeManager::new(
            2,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            two_int_vars(),
            SelectionStrategy::BestFirst,
        );
        tm.initialize();
        // Root: valid bound 1.0, fractional at var 0 -> branches var 0.
        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: 1.0,
            solution: vec![0.5, 0.0],
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        tm.process_evaluated();

        let batch = tm.export_batch(2);
        assert_eq!(
            batch.node_ids.len(),
            2,
            "root should have produced 2 children"
        );
        tm.import_results(&[
            // The sentinelled sibling: its region was either never bounded or
            // deliberately excluded -- that is exactly what `is_exclusion` says.
            NodeResult {
                node_id: batch.node_ids[0],
                lower_bound: 1e30,
                solution: mid(&batch.lb[0], &batch.ub[0]),
                is_feasible: false,
                certified_infeasible: false,
                sentinel_is_exclusion: is_exclusion,
            },
            // A clean integer-feasible point: the incumbent, 5.0.
            NodeResult {
                node_id: batch.node_ids[1],
                lower_bound: 5.0,
                solution: batch.lb[1].clone(),
                is_feasible: true,
                certified_infeasible: false,
                sentinel_is_exclusion: false,
            },
        ]);
        tm.process_evaluated();
        tm
    }

    #[test]
    fn a_failed_relaxation_does_not_certify_its_subtree() {
        // THE REGRESSION. Guard OFF (today's shipped default): `import_results`
        // installs the 1e30 sentinel AS the sibling's `local_lower_bound`, step 1
        // of `process_evaluated` prunes it as "dominated" (1e30 >= 5.0), and with
        // nothing left open `update_global_lower_bound` collapses the tree bound
        // onto the incumbent. The tree reads as closed at 5.0 while a subtree
        // that was never bounded could hold anything better.
        {
            let _g = test_guard_override::Scoped::new(false);
            let tm = tm_after_sibling_sentinel(false);
            assert_eq!(
                tm.stats().global_lower_bound,
                5.0,
                "pre-fix behaviour: the bound collapsed onto the incumbent"
            );
        }
        // Guard ON: the sentinel is not a bound, so it never becomes one. The
        // node keeps the 1.0 its parent proved, stays in the search, and the
        // global bound may not exceed it -- the incumbent is NOT certified.
        {
            let _g = test_guard_override::Scoped::new(true);
            let tm = tm_after_sibling_sentinel(false);
            let stats = tm.stats();
            assert_eq!(
                tm.incumbent().map(|(_, v)| v),
                Some(5.0),
                "the clean sibling must still become the incumbent"
            );
            assert!(
                stats.global_lower_bound < 5.0,
                "a failed relaxation must not certify the incumbent: glb={}",
                stats.global_lower_bound
            );
            assert_eq!(
                stats.global_lower_bound, 1.0,
                "the bound must be what was actually proved -- the root's 1.0"
            );
        }
    }

    #[test]
    fn a_declared_exclusion_still_prunes() {
        // The sentinel's OTHER meaning (#1038/#748): the caller really did remove
        // the region, so pruning is correct and must be preserved -- the guard is
        // a soundness fix, not a blanket refusal to prune. Both arms must agree
        // here, which is what shows the fix discriminates on the REASON rather
        // than on the value.
        let off = {
            let _g = test_guard_override::Scoped::new(false);
            tm_after_sibling_sentinel(true).stats().global_lower_bound
        };
        let on = {
            let _g = test_guard_override::Scoped::new(true);
            tm_after_sibling_sentinel(true).stats().global_lower_bound
        };
        assert_eq!(
            off, on,
            "a declared exclusion must behave identically under both arms"
        );
        assert_eq!(
            off, 5.0,
            "an excluded region leaves the incumbent certified"
        );
    }

    /// #2167: a nonconvex 4-column tree over `[0, 2]^4` with pairs `(0, 1)` and
    /// `(2, 3)` registered; the root is evaluated at `point` and processed.
    fn compl_tree(point: Vec<f64>, pairs: &[(usize, usize)]) -> (TreeManager, ProcessingStats) {
        let mut tm = TreeManager::new(
            4,
            vec![0.0; 4],
            vec![2.0; 4],
            vec![],
            SelectionStrategy::BestFirst,
        );
        tm.set_nonconvex(true);
        tm.set_complementarity_pairs(pairs);
        tm.initialize();
        let batch = tm.export_batch(1);
        tm.import_results(&[NodeResult {
            node_id: batch.node_ids[0],
            lower_bound: -1.0,
            solution: point,
            is_feasible: false,
            certified_infeasible: false,
            sentinel_is_exclusion: false,
        }]);
        let stats = tm.process_evaluated();
        (tm, stats)
    }

    #[test]
    fn compl_branch_splits_most_violated_pair_exactly_2167() {
        // min(y, s): pair (0,1) -> 0.3, pair (2,3) -> 0.9. The second is split.
        let (mut tm, stats) = compl_tree(vec![0.3, 1.0, 0.9, 1.5], &[(0, 1), (2, 3)]);
        assert_eq!(stats.branched, 1);
        assert_eq!(tm.compl_branches(), 1);
        let batch = tm.export_batch(2);
        assert_eq!(batch.node_ids.len(), 2);
        let mut fixed: Vec<usize> = Vec::new();
        for (lb, ub) in batch.lb.iter().zip(batch.ub.iter()) {
            // exactly one column changed from the parent box, and to ub = 0
            let changed: Vec<usize> = (0..4).filter(|&c| ub[c] != 2.0 || lb[c] != 0.0).collect();
            assert_eq!(changed.len(), 1, "lb={lb:?} ub={ub:?}");
            assert_eq!(ub[changed[0]], 0.0);
            assert_eq!(lb[changed[0]], 0.0);
            fixed.push(changed[0]);
        }
        fixed.sort();
        assert_eq!(fixed, vec![2, 3], "children must be ub(y)=0 and ub(s)=0");
    }

    #[test]
    fn compl_branch_falls_through_when_complementary_2167() {
        // Every pair has min(y, s) <= tol: no dichotomy, the standard rule branches.
        let (tm, stats) = compl_tree(vec![0.0, 1.0, 1.2, 1e-9], &[(0, 1), (2, 3)]);
        assert_eq!(tm.compl_branches(), 0);
        assert_eq!(
            stats.branched, 1,
            "the ordinary spatial rule still branches"
        );
    }

    #[test]
    fn compl_branch_inert_without_pairs_2167() {
        let (tm, _) = compl_tree(vec![1.0, 1.0, 1.0, 1.0], &[]);
        assert_eq!(tm.compl_branches(), 0);
    }

    #[test]
    fn compl_pairs_filter_bad_columns_2167() {
        let mut tm = TreeManager::new(
            2,
            vec![0.0; 2],
            vec![1.0; 2],
            vec![],
            SelectionStrategy::BestFirst,
        );
        tm.set_complementarity_pairs(&[(0, 1), (0, 0), (1, 7)]);
        assert_eq!(tm.compl_pairs, vec![(0, 1)]);
    }

    #[test]
    fn compl_branch_skips_closed_pairs_and_is_finite_2167() {
        // Drive the whole tree with a point that violates every open pair: the
        // dichotomy must stop after each pair is split once per path (2 pairs ->
        // at most 4 leaves of dichotomy), with every leaf fixing one side of each
        // pair, and every child box must keep every feasible point of its parent
        // in one of the two children (checked on the leaf cover below).
        let mut tm = TreeManager::new(
            4,
            vec![0.0; 4],
            vec![2.0; 4],
            vec![],
            SelectionStrategy::BestFirst,
        );
        tm.set_nonconvex(true);
        tm.set_complementarity_pairs(&[(0, 1), (2, 3)]);
        tm.initialize();
        let mut leaves: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        for _ in 0..16 {
            let batch = tm.export_batch(8);
            if batch.node_ids.is_empty() {
                break;
            }
            let results: Vec<NodeResult> = batch
                .node_ids
                .iter()
                .map(|&id| NodeResult {
                    node_id: id,
                    lower_bound: -1.0,
                    solution: vec![1.0; 4],
                    is_feasible: false,
                    certified_infeasible: false,
                    sentinel_is_exclusion: false,
                })
                .collect();
            let before = tm.compl_branches();
            tm.import_results(&results);
            tm.process_evaluated();
            if tm.compl_branches() == before {
                // no dichotomy left: these nodes were the leaves of the dichotomy
                for (lb, ub) in batch.lb.iter().zip(batch.ub.iter()) {
                    leaves.push((lb.clone(), ub.clone()));
                }
                break;
            }
        }
        assert_eq!(
            tm.compl_branches(),
            3,
            "root + one split per child: 2 pairs"
        );
        assert_eq!(leaves.len(), 4);
        // every feasible pattern (one side of each pair zero) lies in some leaf
        let mut covered = 0;
        for &(a, b) in &[(0usize, 2usize), (0, 3), (1, 2), (1, 3)] {
            let ok = leaves.iter().any(|(_, ub)| ub[a] == 0.0 && ub[b] == 0.0);
            assert!(ok, "pattern zero({a}),zero({b}) not covered");
            covered += 1;
        }
        assert_eq!(covered, 4);
    }

    /// A nonconvex root narrowed to a TIGHT box `[0, 1e-7]` of `[0, 1]`, with
    /// relaxation bound `lb` and (unless `lb` is the sentinel, which an
    /// incumbent would prune first) an injected incumbent `-1`.
    fn tight_fathom_tree(lb: f64) -> TreeManager {
        let mut tm = TreeManager::new(
            1,
            vec![0.0],
            vec![1.0],
            vec![],
            SelectionStrategy::BestFirst,
        );
        tm.set_nonconvex(true);
        tm.initialize();
        if lb < SENTINEL_THRESHOLD {
            assert!(tm.inject_incumbent(vec![1e-7], -1.0));
        }
        let batch = tm.export_batch(1);
        let id = batch.node_ids[0];
        tm.set_node_bounds(id, vec![0.0], vec![1e-7]);
        tm.import_results(&[NodeResult {
            node_id: id,
            lower_bound: lb,
            solution: vec![5e-8],
            is_feasible: true,
            certified_infeasible: false,
            sentinel_is_exclusion: lb >= SENTINEL_THRESHOLD,
        }]);
        tm
    }

    #[test]
    fn test_tight_fathom_floors_global_bound_1510() {
        // #1510: before the fix the tight box was fathomed and its bound -2
        // dropped, so the drained tree reported global_lower_bound = incumbent
        // (-1) — a certificate for a box it never proved (#1492's asin edge).
        let mut tm = tight_fathom_tree(-2.0);
        let ps = tm.process_evaluated();
        assert_eq!(ps.fathomed, 1);
        assert_eq!(tm.stats().open_nodes, 0);
        assert_eq!(
            tm.global_lower_bound, -2.0,
            "tight box must floor the bound"
        );
        assert_eq!(tm.stats().unresolved_floor, -2.0);
        assert!(!tm.stats().bound_unresolved);
        assert!(tm.gap() > 0.5, "gap must stay open over the unproven box");

        let ids = tm.take_tight_fathoms();
        assert_eq!(ids.len(), 1);
        assert!(tm.take_tight_fathoms().is_empty(), "drained");

        // A tighter valid bound for the same box (e.g. an interval enclosure)
        // raises the floor; a lower or non-finite one is ignored.
        tm.raise_tight_fathom_floor(ids[0], -3.0).unwrap();
        tm.raise_tight_fathom_floor(ids[0], f64::NAN).unwrap();
        assert_eq!(tm.global_lower_bound, -2.0);
        tm.raise_tight_fathom_floor(ids[0], -1.0).unwrap();
        assert_eq!(tm.global_lower_bound, -1.0);
        assert!(tm.gap() < 1e-12);
        // Raised past the incumbent: the reported bound stays capped at it.
        tm.raise_tight_fathom_floor(ids[0], 5.0).unwrap();
        assert_eq!(tm.global_lower_bound, -1.0);

        // Only a tight-fathomed node may be raised through this entry point.
        assert!(tm.raise_tight_fathom_floor(NodeId(99), 0.0).is_err());
    }

    #[test]
    fn test_tight_fathom_sentinel_owes_no_floor_1510() {
        // A callback exclusion (1e30 sentinel) proved no bound; it keeps the
        // pre-#1510 treatment and does not pin a floor at 1e30.
        let mut tm = tight_fathom_tree(1e30);
        let ps = tm.process_evaluated();
        assert_eq!(ps.fathomed, 1, "reached the tight arm, not the prune");
        assert_eq!(tm.stats().unresolved_floor, f64::INFINITY);
        assert!(tm.take_tight_fathoms().is_empty());
    }
}
