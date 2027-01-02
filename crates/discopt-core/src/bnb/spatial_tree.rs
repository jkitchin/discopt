//! Native spatial branch-and-bound tree loop (issue #764, C1 build-order item 4).
//!
//! Composes [`solve_spatial_node`] into a full spatial B&B: pop a box, solve the
//! node relaxation (rigorous safe bound), OBBT-tighten the box, and either accept a
//! feasible point as the incumbent or branch. Runs entirely in `discopt-core`.
//!
//! Soundness (the non-negotiable, correctness-first contract):
//! * **Pruning** uses only the [`ns_safe_bound_csc`](crate::lp::simplex::refine)
//!   safe lower bound (`<=` the true node optimum), so a node is fathomed only when
//!   its relaxation *provably* cannot beat the incumbent.
//! * **Incumbent acceptance** requires a *sufficient* feasibility condition — every
//!   integer candidate integral AND every lifted term tight (`|x_aux − f(operands)|
//!   <= mccormick_tol`, i.e. the McCormick relaxation is exact at the point) — so an
//!   accepted point is genuinely feasible for the original nonconvex problem and its
//!   linear objective value is valid. A looser check could bless an infeasible point
//!   (`incorrect_count > 0`); this never does.
//! * **Branching** partitions the box into two covering children (`ub = p` and
//!   `lo = p` for a split point `p in [lo,hi]`), whose union is the parent — so no
//!   feasible point is ever lost.

use crate::bnb::complement::Complement;
use crate::bnb::convex_quad_cuts::{
    detect_convex_quad_forms, separate_round, truncate_by_group, ConvexQuadForm,
};
use crate::bnb::dual_proof::{proof_with_global_lp, DualProofPool, PoolInsert, ProofReject};
use crate::bnb::kernel_mip_cuts::separate_mip_cuts;
use crate::bnb::mccormick_patch as mc;
use crate::bnb::minor_cuts::{collect_minor_blocks, separate_minors, MinorBlock};
use crate::bnb::obj_floor::box_floor;
use crate::bnb::search_memory::Record;
use crate::bnb::spatial_kernel::{
    assemble_node_lp_with_cuts, exact_ties, farkas_robust_all_nodes_enabled,
    solve_spatial_node_tol, solve_spatial_node_with_cuts, AssembledLp, EnvTerm, FixedRow,
    SpatialKernelSpec, SpatialNodeResult, UniTerm,
};
use crate::bnb::spatial_propagate::{
    order_crossed_box, propagate_spec_fixpoint, propagate_spec_fixpoint_with_proofs, ProofRows,
};
use crate::bnb::spatial_solve::box_centre;
use crate::bnb::uni_tangent_cuts::{collect_uni_atoms, UniAtom};
use crate::caller_cuts::{self, Asking};
use crate::clock::Instant;
use crate::debug::{At, Fate, Look, Miss, Nothing, Progress, Raw, RawFate, RawRelaxed, Tap};
use crate::lp::basis::Basis;
use crate::lp::simplex::{LpStatus, SimplexOptions};
use crate::numeric::clamp_ordered;
use crate::presolve::directed::{add_down, next_down, next_up};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::rc::Rc;
use std::time::Duration;

/// An end of a box beyond this is open.
const LP_INF: f64 = 1e20;

/// An open B&B node in the best-bound frontier: its box and the inherited lower
/// bound `pb` (the parent's rigorous bound, a valid lower bound for this region).
/// Ordered so a max-heap yields the SMALLEST `pb` first (best-bound search): the
/// lowest-bound region is explored + tightened first, which is what lifts the global
/// frontier minimum — pure DFS leaves low-bound siblings unexplored and the reported
/// bound stuck at the root value.
struct QNode {
    pb: f64,
    /// The box this node branched from, shared with its sibling: a child is its
    /// parent's box with ONE coordinate overridden (`fix`), so two full copies per
    /// sibling pair held the same data twice. Materialized when the node is popped
    /// ([`QNode::into_box`]). On 3,600 s runs whose gap never closes nothing on
    /// the frontier is dominated (measured: 0 of 7,948 open nodes at a time-limit
    /// exit), so the frontier is the solve's memory and this halves its box part.
    base: Rc<NodeBox>,
    /// The coordinate the branch changed: `(column, upper side?, value)`. `None`
    /// at the root.
    fix: Option<(usize, bool, f64)>,
    /// #1913: the integer branch that created this node -- `(column, up, distance
    /// the LP value moved)` -- so its LP bound can update that column's pseudocost.
    /// `None` at the root and for spatial children.
    br: Option<(usize, bool, f64)>,
    /// #1970: the same for a spatial branch -- `(column, up, width cut off)` --
    /// recorded only under `SpatialTreeConfig::spatial_score`.
    sbr: Option<(usize, bool, f64)>,
    /// The node-LP basis this node starts from, shared by both children: the
    /// parent's optimal basis, or, when the parent's LP decided nothing, the one
    /// the parent itself inherited. `None` unless
    /// [`SpatialTreeConfig::warm_start_children`] is on (and at the root).
    basis: Option<Rc<FrontierBasis>>,
    /// The `node_count` id of the node that pushed this one (`None` at the root);
    /// read only by a [`NodeObserver`].
    parent: Option<usize>,
    /// #1962: the cuts this node's LP starts with -- the ones that were binding at
    /// its parent's final LP. They are the last rows of the node LP, in this order,
    /// so `basis` (which was taken over the same rows) fits it. Each is valid on
    /// this node's box; only those [`NodeCuts`] marks global hold on the spec's
    /// global box (#2686).
    cuts: NodeCuts,
    /// Its place in the [`Record`], 0 without one.
    side: u32,
}

/// #2686: a node's cut block, in LP row order, with each cut's scope. Every cut is
/// valid on the box it was separated over and so on every descendant's box (which
/// is all a node LP and inheritance need). Only a GLOBAL cut also holds on the
/// spec's global box: the convex-form and norm cuts, whose rounding slack is sized
/// over the global box. A univariate tangent is LOCAL: its curvature side and
/// rounding slack come from the node box, and outside it the tangent can cut off
/// feasible points (the tangent to `w = x³` at `x = 1`, `w ≥ 3x − 2`, fails at
/// `x = −3`). A tree-global object -- a learned dual proof -- may aggregate only
/// global cuts.
#[derive(Clone, Debug, Default)]
struct NodeCuts {
    rows: Rc<Vec<FixedRow>>,
    /// `local[k]`: `rows[k]` holds only on the box it was separated over.
    local: Rc<Vec<bool>>,
}

impl NodeCuts {
    fn new(rows: Vec<FixedRow>, local: Vec<bool>) -> Self {
        assert_eq!(rows.len(), local.len(), "a cut without a scope");
        Self {
            rows: Rc::new(rows),
            local: Rc::new(local),
        }
    }
}

impl std::ops::Deref for NodeCuts {
    type Target = [FixedRow];
    fn deref(&self) -> &[FixedRow] {
        &self.rows
    }
}

/// A frontier node's parent box (see [`QNode::base`]).
struct NodeBox {
    lo: Vec<f64>,
    hi: Vec<f64>,
}

impl QNode {
    /// The node's own box: its parent's with the branch's coordinate applied. The
    /// last sibling to be popped takes the shared vectors without copying them.
    fn into_box(base: Rc<NodeBox>, fix: Option<(usize, bool, f64)>) -> (Vec<f64>, Vec<f64>) {
        let (mut lo, mut hi) = match Rc::try_unwrap(base) {
            Ok(b) => (b.lo, b.hi),
            Err(shared) => (shared.lo.clone(), shared.hi.clone()),
        };
        if let Some((col, upper, v)) = fix {
            if upper {
                hi[col] = v;
            } else {
                lo[col] = v;
            }
        }
        (lo, hi)
    }
}

/// A warm-start basis as the frontier stores it: [`Basis`] with its basic column
/// indices as `u32` rather than `usize`. They are the larger part of a basis
/// (`8 m` of `n + 9 m` bytes) and a sibling pair holds one for as long as either
/// child is open. Converted back to the identical [`Basis`] when a node is
/// popped, so the LP sees exactly the start it saw before.
struct FrontierBasis {
    col_status: Vec<i8>,
    basic_vars: Vec<u32>,
}

impl FrontierBasis {
    fn pack(b: &Basis) -> Self {
        let basic_vars = b
            .basic_vars
            .iter()
            // An LP with more than 2^32 columns cannot be held in memory by this
            // kernel (its dense per-column vectors alone would be > 32 GB), so the
            // panic is unreachable in practice; it is a loud guard, not a fallback.
            .map(|&j| u32::try_from(j).expect("LP column index exceeds u32"))
            .collect();
        Self {
            col_status: b.col_status.clone(),
            basic_vars,
        }
    }

    fn unpack(&self) -> Basis {
        Basis {
            dse: None,
            col_status: self.col_status.clone(),
            basic_vars: self.basic_vars.iter().map(|&j| j as usize).collect(),
        }
    }
}

impl PartialEq for QNode {
    fn eq(&self, o: &Self) -> bool {
        self.pb == o.pb
    }
}
impl Eq for QNode {}
impl PartialOrd for QNode {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for QNode {
    fn cmp(&self, o: &Self) -> Ordering {
        // Reverse: BinaryHeap is a max-heap, we want the min `pb` on top.
        o.pb.partial_cmp(&self.pb).unwrap_or(Ordering::Equal)
    }
}

/// What a node LP's terminal status licenses the tree to conclude about the region
/// the node covers.
///
/// #927: this mapping is the soundness hinge of the whole search. Only a
/// Farkas-certified [`LpStatus::Infeasible`] proves a region is empty; every other
/// non-optimal status is the LP declining to decide, and pruning on it fabricates
/// an emptiness proof the solver never had. The `match` is exhaustive on purpose —
/// a new `LpStatus` variant must make an explicit choice here rather than silently
/// inheriting "prune it".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeVerdict {
    /// The LP solved: its safe bound is a valid lower bound for the region.
    Bound,
    /// The region is PROVEN empty (certified infeasible) — it contributes nothing.
    EmptyRegion,
    /// The LP decided nothing. The region may well contain the optimum, so it must
    /// be branched (or closed with its inherited bound), never pruned.
    Undecided,
}

fn verdict_for(status: LpStatus) -> NodeVerdict {
    match status {
        LpStatus::Optimal => NodeVerdict::Bound,
        // `Infeasible` is returned only after the simplex verifies a Farkas dual
        // ray (see `lp::simplex`), so it is a proof.
        LpStatus::Infeasible => NodeVerdict::EmptyRegion,
        LpStatus::Unbounded | LpStatus::IterLimit | LpStatus::Numerical => NodeVerdict::Undecided,
    }
}

/// Termination status of the tree solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeStatus {
    /// The gap closed to `gap_tol` (global bound met the incumbent) — a genuine
    /// certificate: every region was either explored or fathomed with a rigorous
    /// bound `>= incumbent - gap_tol`.
    Optimal,
    /// The node budget was exhausted with the gap still open.
    NodeLimit,
    /// The wall-clock budget was exhausted with the gap still open.
    TimeLimit,
    /// The worklist emptied but the certified global bound did NOT reach
    /// `incumbent - gap_tol` — some regions could only be closed with weaker
    /// rigorous bounds (width-exhausted boxes, uncertifiable node duals). The
    /// incumbent and `bound` are both valid; the gap between them is honest
    /// residual uncertainty. NEVER reported as `Optimal`.
    Exhausted,
    /// No feasible point exists (the root relaxation was infeasible).
    Infeasible,
    /// The caller's [`IncumbentValueFn`] answered [`IncumbentPrice::Decline`]: at a
    /// McCormick-tight point the lifted objective and the caller's objective
    /// disagree beyond what slack explains, so this kernel's model is not the
    /// caller's problem (#1656). Neither the incumbent nor the bound is a claim
    /// about the caller's problem; the caller solves it another way.
    Declined,
}

/// Whether `bound` closes the region against `inc` under the configured gap.
///
/// The single place the gap criterion is spelled out, so the fathoming tests,
/// the node-limit exit and the terminal `Optimal` verdict can never drift apart
/// — which is exactly how a fathom looser than the certificate becomes a false
/// `Optimal`.
///
/// The test is three clauses, all of which must hold:
/// `inc - bound <= gap_tol` AND (`inc - bound <= abs_gap_tol` OR
/// `inc - bound <= rel_gap_tol * max(|inc_pub|, |bound_pub|)`). What a caller's
/// `gap_tolerance` means therefore depends on how `solver.py` fills the fields
/// (#1615 D-12, #1678):
///
/// - `gap_tolerance <= 1e-4` (the default or tighter): `gap_tol = gap_tolerance`
///   (or `min` with `abs_gap_tolerance`), so the stop is ABSOLUTE at
///   `gap_tolerance`, further conjoined with the relative clause below unit
///   objective magnitude (#1263).
/// - `gap_tolerance > 1e-4` (an explicit loosening): `gap_tol = 1e300`, so the
///   first clause is vacuous for any finite bound and the stop is the Python
///   tree's disjunction — absolute `abs_gap_tol` OR RELATIVE `gap_tolerance`.
///
/// History of the absolute clause below. The kernel was purely absolute
/// before #1263/#1615; #1243 briefly gave it a
/// relative second arm so it would match the Python tree's disjunction; that was
/// reverted, because the relative arm never existed here and adding one can only
/// LOOSEN the fathom — a caller tightening `abs_gap_tolerance` would have
/// widened the effective tolerance by orders of magnitude on a large objective.
/// `solver.py` now maps a caller's absolute tolerance through `min`, so this
/// route honours a tightening and declines a loosening.
///
/// #1263: the absolute `gap_tol` is additionally CONJOINED with the documented
/// `solver.py` criterion (absolute `abs_gap_tol` OR relative `rel_gap_tol` against
/// `max(|inc|, |bound|)`). `solver.py` passes `gap_tol = gap_tolerance`, so below
/// unit objective magnitude the absolute arm alone was exactly the 1.0-floored
/// relative test `_DEFAULT_ABS_GAP_TOL` exists to correct (`st_z`: `Optimal` at
/// incumbent 2.7e-5 over a true optimum of 0). A conjunction can only TIGHTEN, and
/// at `|inc| >= 1` with `rel_gap_tol >= gap_tol` the second clause is implied by
/// the first, so those solves are unchanged. The defaults (`rel_gap_tol = inf`)
/// reproduce the purely absolute test.
///
/// #1656: the relative arm is measured on the objective the caller is handed,
/// `inc + obj_offset`, not on the kernel's constant-free internal value. The two
/// differ whenever the objective carries a constant: `(xy-1)^2 + ...` expands to
/// an internal optimum of -1.1026 with offset +1.13, published as 0.02735. The
/// internal test closed a 9.7e-5 gap as 8.8e-5 relative; against the published
/// 0.02735 it is 3.6e-3, and `_refuse_unclosed_published_pair` (#1536) withdrew
/// the certificate the kernel had stopped on. The gap itself is offset-invariant.
#[inline]
pub(crate) fn gap_closed(bound: f64, inc: f64, config: &SpatialTreeConfig) -> bool {
    // An unknown bound closes nothing. With `gap_tol = inf` every test below reads
    // `inf <= inf` on it, and a root holding an initial incumbent came back
    // `Optimal` after 0 nodes (#2610).
    if bound == f64::NEG_INFINITY {
        return false;
    }
    let absolute_closed = bound >= inc - config.gap_tol; // false on NaN
    if !absolute_closed {
        return false;
    }
    let gap = inc - bound;
    if gap <= config.abs_gap_tol {
        return true;
    }
    let (inc_pub, bound_pub) = (inc + config.obj_offset, bound + config.obj_offset);
    gap <= config.rel_gap_tol * inc_pub.abs().max(bound_pub.abs()).max(1e-10)
}

/// Tunables for [`solve_spatial_tree`].
#[derive(Clone, Copy, Debug)]
pub struct SpatialTreeConfig {
    /// Maximum nodes to process before returning [`TreeStatus::NodeLimit`].
    pub max_nodes: usize,
    /// Most open (frontier) nodes the search may hold (#2092): a memory budget
    /// expressed in nodes by the caller. Reaching it ends the search exactly as
    /// `max_nodes` does -- [`TreeStatus::NodeLimit`], the incumbent, and the
    /// rigorous frontier bound -- with [`SpatialTreeResult::frontier_capped`]
    /// set. `usize::MAX` (the default) never binds.
    pub max_open_nodes: usize,
    /// Absolute monotonic-clock deadline. Checked before every node so an expired
    /// solve returns its best incumbent and rigorous frontier bound without ever
    /// claiming [`TreeStatus::Optimal`]. `None` means no wall-clock limit.
    pub deadline: Option<Instant>,
    /// Absolute gap `incumbent − global_bound` at/below which the solve stops.
    pub gap_tol: f64,
    /// Relative gap (against `max(|incumbent|, |bound|)`) that must ALSO hold
    /// unless the absolute gap is within [`Self::abs_gap_tol`] (#1263). `inf`
    /// (the default) disables the extra clause.
    pub rel_gap_tol: f64,
    /// Absolute gap that satisfies the #1263 clause on its own.
    pub abs_gap_tol: f64,
    /// Constant added to the internal objective to give the published one
    /// (`meta_obj_offset`). Only the relative arm of [`gap_closed`] reads it, so the
    /// relative gap is judged on the scale the caller sees (#1656). `0.0` (the
    /// default) reproduces the pre-#1656 test.
    pub obj_offset: f64,
    /// Integrality tolerance for incumbent acceptance / integer branching.
    pub int_tol: f64,
    /// McCormick-exactness tolerance for incumbent acceptance (`|x_aux − f|`).
    pub mccormick_tol: f64,
    /// Minimum box width worth spatial-branching (avoids infinite splitting).
    pub min_box_width: f64,
    /// Whether to run the in-kernel OBBT sweep at each node. Default OFF since the
    /// C2 entry experiment (2026-07-19): cheap FBBT propagation is the validated
    /// default tightening; OBBT's ~2·n LP probes/node are the expensive substitute
    /// it replaces.
    pub run_obbt: bool,
    /// Whether to run the FBBT fixpoint propagation at each node BEFORE the LP:
    /// linear rows, products with extended division, sqrt/monomial/affine-square,
    /// integer rounding, and the objective cutoff. Default ON — the C2-validated
    /// mechanism that climbs the dual bound (zero LP solves).
    pub run_propagation: bool,
    /// Fixpoint round cap for the per-node propagation.
    pub propagation_rounds: usize,
    /// Externally-supplied valid upper bound — the objective value (internal
    /// minimize units) of a KNOWN feasible point (e.g. from an NLP heuristic).
    /// Seeded as the initial incumbent (with an empty `incumbent_x`, since the
    /// point lives with the caller): it prunes and cutoff-propagates exactly like
    /// an internally-found incumbent, and is reported back unchanged if never
    /// improved. Soundness requires the value to genuinely be attained by a
    /// feasible point.
    pub initial_incumbent: Option<f64>,
    /// Also call the [`PrimalHook`] at nodes 1, 2, 4, 8, ... when the LP point is
    /// fractional on an integer column. For a hook that repairs the integers rather
    /// than rounding them (`spatial_solve`); a rounding hook fails there (#1990).
    pub hook_fractional_points: bool,
    /// Extra wall-clock time this search may take when [`Self::deadline`] expires —
    /// but ONLY if it already holds an incumbent (#917).
    ///
    /// `Model.solve` withholds 35% of the caller's `time_limit` as a reserve for the
    /// #844 no-incumbent fallback and spends it only when the primary returns
    /// nothing, so a primary that finds an incumbent and then hits its reduced
    /// deadline forfeits that slice outright — nobody spends it. Reclaiming it here is
    /// safe by construction: the fallback exists exclusively for the no-incumbent
    /// case, so the state that unlocks this extension is precisely the state in which
    /// the fallback provably has nothing to contribute.
    ///
    /// Taken at most once. `None` (the default) reproduces the pre-#917 deadline
    /// exactly. Measured on the in-repo corpus at a 60 s budget, giving the reserve
    /// back is worth a lot on this path: nvs17's bound goes -1149.20 -> -1100.40
    /// (closing onto its own incumbent), nvs19 -4017.37 -> -2303.40, nvs23
    /// -23735.23 -> -18951.65.
    pub incumbent_time_extension: Option<Duration>,
    /// Extra wall-clock time this search may take when [`Self::deadline`] expires —
    /// but ONLY if its global dual bound is already finite (#933).
    ///
    /// This is the kernel-side mirror of `Model.solve`'s #844 policy ("withhold the
    /// root-fallback reserve precisely while the search is bound-less"): the caller
    /// shortens the kernel's deadline by the reserve it wants to keep for the
    /// root-relaxation fallback and passes that reserve here. A kernel whose
    /// frontier is finite at the shortened deadline reclaims the slice (the
    /// fallback has nothing to contribute — the kernel's own bound is at least as
    /// tight as any root bound); a kernel still bound-less exits immediately,
    /// leaving the reserve unspent so the caller can compute a root-relaxation
    /// bound INSIDE the original budget instead of reporting no bound at all.
    ///
    /// Taken at most once. `None` (the default) reproduces the prior deadline
    /// exactly.
    pub bound_time_extension: Option<Duration>,
    /// #2610: stop as on a time limit when, this long after the tree starts, the
    /// global bound is still the root's. For a caller with another search to give the
    /// time to: `Model.solve` sets it on the open-box route, whose uncertified runs
    /// fall back to the Python tree. Tested once, before the first node popped after it;
    /// the bound reported is the frontier's, as at any deadline. `None` (the default)
    /// never tests it.
    pub stall_time: Option<Duration>,
    /// #1619 D-11: choose the spatial branch scale-free. Off (the default), the
    /// term to branch is the one with the largest absolute McCormick gap
    /// `|x_aux - f(x)|` and its operand the one with the widest absolute box, so
    /// the tree depends on the units the model is written in: the issue's pooling
    /// plant took 15,745 nodes with flows in barrels and 593 in hundreds of
    /// barrels. On, each term's gap is divided by its aux column's root width and
    /// each operand's width by its own root width, which a change of units (a
    /// positive rescaling of a column) leaves unchanged. Branching order only:
    /// every child pair still covers its parent box, so no bound moves. `false`
    /// here (the struct default) is the legacy rule, and so is the Python
    /// orchestrator's default since 2026-10-22 (`DISCOPT_SCALE_FREE_BRANCHING=1`
    /// opts in): scaling by possibly-loose ROOT widths lost tanksize's certificate.
    pub scale_free_branching: bool,
    /// #1913: choose the fractional integer column to branch on by pseudocost
    /// (product rule over the per-unit bound gains observed on each side, unknown
    /// sides taking the average of the known ones). Off (the struct default) is the
    /// legacy rule: the lowest-index fractional column; the Python orchestrator turns
    /// it on by default since #1941 (`DISCOPT_KERNEL_PSEUDOCOST=0` opts out).
    /// Branching order only: every child pair still covers its parent box, so no
    /// bound moves.
    pub pseudocost_branching: bool,
    /// #1913: reliability initialisation for `pseudocost_branching`. A fractional
    /// candidate with fewer than this many observations on either side has both
    /// child LPs solved (after propagation) before the pick, and their gains are
    /// recorded as observations (at most `STRONG_BRANCH_CANDIDATES` per node, and
    /// skipped unless ~128 more nodes fit in the time left). `0` is plain pseudocost branching.
    pub pseudocost_reliability: usize,
    /// #2847 (`DISCOPT_KERNEL_INFERENCE_BRANCHING`): weight, under
    /// `pseudocost_branching` with propagation on, of what propagation closes after
    /// a branch next to the share of the gap the LP bound is expected to close; `0`
    /// (the default) is the pseudocost score alone. See [`pseudocost_ranking`].
    /// Branching order only: every child pair still covers its parent box.
    pub inference_weight: f64,
    /// #2847 (`DISCOPT_KERNEL_STRONG_BRANCH_WARM`): start each strong-branching child
    /// LP from the branched node's own optimal basis (dual simplex, the start the
    /// child itself gets under [`Self::warm_start_children`]) instead of from
    /// scratch, and stop it at twice the mean node pivots. Off (the default) is the
    /// cold, uncapped solve. The child LPs only fill the pseudocosts, so this moves
    /// no bound.
    pub strong_branch_warm: bool,
    /// `solve(deterministic=True)`: take no decision that reads the clock other than
    /// the role-1 [`Self::deadline`]. Today that is the reliability pass's
    /// affordability test (~128 more nodes in the time left), which otherwise makes
    /// the branching order, and so a node-capped bound, depend on machine speed:
    /// tspn10 at `max_nodes=300` returned three different bounds in three runs, and
    /// three identical ones with the test passing every time. Under this flag the
    /// pass always runs, and the deadline still stops the search. Off (the default)
    /// keeps the wall-clock test.
    pub deterministic: bool,
    /// #1935 warm-start experiment: start each child's node LP from its parent's
    /// optimal basis (dual simplex) instead of solving it from scratch. Off (the
    /// default) is the cold solve every node has always had.
    ///
    /// Why it is worth measuring: #1935 replaced the node-LP engine with HiGHS
    /// warm-started from the parent and measured the median per-node LP time
    /// falling 6.27 -> 0.81 ms, but its baseline was this kernel's COLD solve, so
    /// the number does not separate the engine from the warm start. This flag is
    /// the other half of that comparison, on the in-house simplex.
    ///
    /// Bound-changing, not bound-neutral: a different starting basis can end on a
    /// different optimal vertex of a degenerate node LP, with different duals and
    /// so a different safe bound, LP point and branching decision. Soundness does
    /// not depend on the start (see `solve_spatial_node_from`). Cost: each queued
    /// node holds one shared parent basis (`n_total` status bytes plus `m` indices).
    pub warm_start_children: bool,
    /// #1962: separation rounds at the root node. Each round adds the violated
    /// outer-approximation cut of every certified convex quadratic form
    /// ([`crate::bnb::convex_quad_cuts`]) at the node LP's point and re-solves the
    /// LP warm. `0` (the default), together with `cut_rounds_node == 0`, is the
    /// single-solve node every release before it has had.
    pub cut_rounds_root: usize,
    /// #1962: separation rounds at every non-root node (see `cut_rounds_root`).
    pub cut_rounds_node: usize,
    /// #1962: most cuts one round adds (the most violated first). With
    /// `cut_split_forms` (#2651) it counts restrictions, not rows: the blocks of one
    /// restriction stand or fall together (`truncate_by_group`), so a round can add
    /// up to `MAX_FORM_DIM` (300) block cuts per restriction, not a hard 50 rows.
    pub max_cuts_per_round: usize,
    /// #2651 (`DISCOPT_KERNEL_CONVEX_CUT_SPLIT`): register each separable block of a
    /// convex quadratic form as a form of its own, a single variable included
    /// ([`crate::bnb::convex_quad_cuts::detect_convex_quad_forms`]), so a round
    /// adds one tangent per block instead of one aggregated tangent. Off (the
    /// default) is the whole-form separator of #1962.
    pub cut_split_forms: bool,
    /// #2421 (`DISCOPT_KERNEL_NORM_OA`): separation rounds at every node for the
    /// spec's Euclidean norms (`NormTerm::separate`, the tangent at the LP point),
    /// with the quadratic forms when those are configured too. `0` (the default)
    /// leaves the loop as `cut_rounds_root` / `cut_rounds_node` set it.
    pub norm_cut_rounds: usize,
    /// `DISCOPT_KERNEL_UNI_TANGENT_CUTS`: separation rounds at the root for the
    /// tangent of every univariate atom at the LP point
    /// ([`crate::bnb::uni_tangent_cuts`]), valid on the node box and so handed to
    /// children. `0` (the default) leaves the loop as the other rounds set it. Past
    /// [`UNI_TAIL_START`] rounds they go on only while they make progress (#2893).
    pub uni_cut_rounds_root: usize,
    /// As `uni_cut_rounds_root`, at every non-root node.
    pub uni_cut_rounds_node: usize,
    /// #2896 (`DISCOPT_KERNEL_MINOR_CUTS`): separation rounds at the root for the
    /// principal-minor cuts of the lifted products ([`crate::bnb::minor_cuts`]),
    /// after the other separators. The binding ones are inherited by every node.
    /// `0` (the default) never looks for them.
    pub minor_cut_rounds_root: usize,
    /// #2904 (`DISCOPT_KERNEL_MIP_CUTS`): separation rounds at the root for c-MIR cuts of
    /// the node LP ([`crate::bnb::kernel_mip_cuts`]), after every other separator. They hold
    /// on the root box, so the binding ones are inherited by every node. `0` (the default)
    /// never looks for them, and a model without an integer column never does.
    pub mip_cut_rounds_root: usize,
    /// #1962: the integral-point probe. When a node's LP point is integral on every
    /// integer column but some lifted term is not tight, re-solve the node LP with
    /// the integer original columns fixed at their LP values (once per assignment)
    /// and judge that LP's point for acceptance like any other. Primal only. Off
    /// (the default) is the tree before it.
    pub int_fix_probe: bool,
    /// #1970: choose the spatial branching column by a score over candidates
    /// (SCIP's nonlinear-handler rule, Bestuzheva et al. 2023) instead of the
    /// widest operand of the single largest-gap term. Every operand of every
    /// violated term is a candidate; its violation score is the sum, over the
    /// terms it appears in, of that term's gap split evenly across the term's
    /// operands. With [`Self::spatial_pscost_weight`] `> 0` a spatial pseudocost
    /// (per-side bound gain per unit of width cut off, recorded as children are
    /// solved) is added, each component normalised by its maximum over the
    /// candidates. Off (the default) is the legacy rule. Branching order only:
    /// every child pair still covers its parent box, so no bound moves.
    pub spatial_score: bool,
    /// #1970: weight of the pseudocost component under [`Self::spatial_score`]
    /// (the violation component has weight 1). `0` scores by violation alone.
    pub spatial_pscost_weight: f64,
    /// #3013: a column that was split fewer times than this on either side is strong-branched
    /// before [`Self::spatial_score`] picks (`spatial_strong_branch_init`), as
    /// [`Self::pseudocost_reliability`] says for integer columns, and the gains are compared
    /// as `expected_gains` says. `0` leaves the first splits to the gaps alone. Branching
    /// order only.
    pub spatial_reliability: usize,
    /// #1970: spatial split point. `0` (the default) splits at the LP value
    /// (pulled to the midpoint only within ~1e-9 of a bound); `m in (0, 1]` takes
    /// `m * mid + (1 - m) * lp` (SCIP's `branching/midpull`), which keeps the
    /// point at least `m / 2` of the width from either bound.
    pub spatial_midpull: f64,
    /// From here on a side of the box is none for the choice of a split point. A side of
    /// `1e20` or 9.999e19 stands for no bound, and its midpoint, 5e19, for no place where a
    /// term has a relaxation. Infinity (the default) takes every number below `1e20` for a side,
    /// as the kernel route of `Model.solve()` needs it: that one ends without a bound on such a box,
    /// and then proves the model by another relaxation of its root.
    pub no_side: f64,
    /// #1995: when a node LP decides nothing (`Numerical` / `IterLimit` /
    /// `Unbounded`) over a box that propagation tightened, solve the node again
    /// over the box it had BEFORE propagation and use that result. The objective
    /// cutoff can collapse a box against an incumbent at the LP optimum into a
    /// sliver of width ~1e-8, where the McCormick LP is numerically degenerate;
    /// every descendant inherits the sliver, so the undecided arm branches forever.
    /// Sound: the pre-propagation box contains every point of the node's region
    /// (propagation removes only points that are infeasible or no better than the
    /// incumbent), so its LP bound, Farkas emptiness proof and McCormick-tight
    /// points are valid for the region -- that node is solved exactly as
    /// `run_propagation = false` would solve it. Changes nothing at a node whose
    /// first LP decides. Off (the default) is the tree before it.
    pub undecided_unpropagated_retry: bool,
    /// #2202: when a node LP ends `Numerical` / `IterLimit`, re-solve it once from
    /// the sign-matched slack basis (`spatial_kernel::cold_dual_start_basis`) and
    /// keep that answer if it is `Optimal` or `Infeasible`.
    ///
    /// **The defect.** A child's LP starts from the basis its nearest solved
    /// ancestor ended on (#1935). On MINLPLib `nous1` that inherited start sends the
    /// warm dual into a breakdown, and the cold fallback (the two-phase primal) ends
    /// `Numerical` too, its phase-1 handoff box-infeasible from `x_B` drift (#956
    /// T2'). The node is then undecided and branches with its parent's bound, so its
    /// subtree learns nothing. On 40 captured nous1 node LPs that ended this way
    /// (`m = 368`, `|a_ij| <= 300`, bounds `<= 300`) HiGHS decides every one (36
    /// optimal, 4 infeasible), and so does the warm dual started from the slack
    /// basis, with the same split and objectives equal to HiGHS's to 6 digits; from
    /// the inherited start, 0 of 40. Under fixed-row permutations of nous1 the
    /// cascade stalls the tree at the time limit with ~1,400 undecided nodes, with
    /// `dual_proof_propagation` on or off: which arm falls into it depends on the
    /// order of floating-point work, which is why #2202 looked like a macOS-only
    /// regression of #2169.
    ///
    /// **Sound.** The re-solve is another START for the same LP, through the same
    /// entry (`solve_lp_warm_csc`): the same equilibration, final feasibility audit
    /// and Farkas-ray verification as every node LP. Only a terminal verdict replaces
    /// the first one, so it can turn "undecided" into a certificate, never one
    /// certificate into another. Off (the default) is the tree before it, bit for bit.
    pub node_lp_slack_retry: bool,
    /// #2472 (`DISCOPT_KERNEL_HELD_WIDTH_SHARE`): share a HELD univariate term's
    /// branching gap among its argument's columns in proportion to how much each
    /// widens the argument (`|coeff| * width`), not equally. Equal shares tie, and
    /// [`spatial_score_pick`] gives held operands priority over every other
    /// violation and the tie to the lowest column, whatever its width: on MINLPLib
    /// `mathopt4` (`sin(2 x1 + 3 x2)` held) the tree split `x1` to width 1e-4 while
    /// `x2` kept its root width 13.45, so the `x2^2` secant gap (415) was never
    /// reduced and the bound sat at -454.76 against a nonnegative objective for
    /// 584k nodes. Branching order only: every child pair still covers its parent
    /// box. Off (the default) is the tree before it, bit for bit.
    pub held_width_share: bool,
    /// #2472 (`DISCOPT_KERNEL_BLF_WIDTH_SHARE`): share an affine-form product or
    /// square's (`BlfTerm`) branching gap among its forms' columns in proportion to
    /// how much each widens the product ([`blf_operand_reach`]), not equally. The
    /// McCormick and secant gaps of `A * B` scale with the widths of `A` and `B`, and
    /// splitting a column that adds almost nothing to them barely moves the bound;
    /// equal shares ignore that. On MINLPLib `kall_congruentcircles_c51/c61/c72`
    /// (non-overlap rows `(x_i - x_j)^2 + (y_i - y_j)^2 >= 1`) the tree split
    /// coordinates already 1e-3 wide while their partners stayed 1 to 3 wide, and
    /// the bound sat at 0.118 / 0 / 0 for 310k / 161k / 15k nodes in 60 s. Branching
    /// order only: every child pair still covers its parent box. Off (the default)
    /// is the tree before it, bit for bit.
    pub blf_width_share: bool,
    /// The same share for the violation score of a term of one argument: its gap goes to the
    /// argument's columns by `|coeff| * width`. Shared evenly, `1 / (x + y)` had `x` split down
    /// to a width of 1e-9 while the gap came from `y`. Branching order only, so no bound moves.
    /// `false` here (the struct default); [`default_tree_config`] has it on.
    ///
    /// [`default_tree_config`]: crate::bnb::spatial_solve::default_tree_config
    pub uni_width_share: bool,
    /// #2472 (`DISCOPT_KERNEL_FORM_ROW_RANGE`): clip an affine-form product or
    /// square's operand interval to the range a fixed row places on that same
    /// linear form ([`crate::bnb::spatial_kernel::attach_form_row_ranges`]). The
    /// interval was taken from the column box alone, so an ordering row
    /// `x_i - x_j <= 0` never made the operand of `(x_i - x_j)^2` sign-definite:
    /// the inverse square step and the secant then missed the linear consequence
    /// of `(x_i - x_j)^2 >= 1` (`x_j - x_i >= 1`). Bound-changing (tighter
    /// propagation and envelopes), sound because every feasible point satisfies the
    /// row. Off (the default) is the tree before it, bit for bit.
    pub form_row_range: bool,
    /// #2142: learn a dual-proof row from the Farkas ray of every certified-empty
    /// node LP (global rows only: the fixed rows and the global cuts, never a
    /// univariate tangent, #2686; [`crate::bnb::dual_proof`]) and propagate the
    /// tree-global pool of them at every node after the fixed rows. Never added to
    /// the LP. Off (the default) is the tree before it, bit for bit.
    pub dual_proof_propagation: bool,
    /// #2441 item 7: call the caller's [`LnsHook`] at every node whose count is a
    /// multiple of this, once an incumbent exists. `0` (the default) never calls it,
    /// which is the tree before it, bit for bit.
    pub lns_hook_every: usize,
    /// #2894: also call the primal hook at a node whose LP point is integral, better
    /// than the incumbent and nearly feasible: every lifted term within this distance
    /// of its true value, relative to `max(1, |value|)`. Such a point is one short
    /// local solve from a solution, and the hook's own schedule (nodes 1, 2, 4, 8, ...)
    /// misses nearly all of them. After a call that finds nothing the wait to the next
    /// such call doubles; an improvement resets it. `0` (the default) never calls on
    /// this ground, which is the tree before it, bit for bit.
    pub hook_near_tol: f64,
    /// #2892 (`DISCOPT_KERNEL_PLUNGE`): while the search holds no incumbent, or one far
    /// from the node's bound (`plunge_min_gap`), solve one child of each branched node
    /// next instead of the open node with the smallest bound. See [`PlungeRule`]. `Off` (the default) is best-bound search,
    /// bit for bit.
    pub plunge: PlungeRule,
    /// #2892: once an incumbent exists, plunge only while the tree's relative gap to it
    /// is above this. `inf` (the default) stops plunging at the first incumbent.
    pub plunge_min_gap: f64,
    /// #2892: once an incumbent exists, plunge only from nodes whose bound has used at
    /// most this share of the gap between the smallest open bound and the incumbent.
    pub plunge_max_quot: f64,
}

/// #2892: which child of a branched node the search solves next while it plunges.
///
/// Best-bound order alternates between regions whose bounds are close, so on a model
/// whose bound climbs slowly no box gets narrow enough for its LP point to be
/// McCormick-tight, and the tree never meets a point it can accept. A plunge follows
/// one path until it is fathomed and then returns to the smallest-bound open node.
/// It is ORDER only: the other child stays on the frontier, so no region is lost and
/// the global bound is still the minimum over every open and closed region. Near the
/// incumbent the order is best-bound again, which is what closes the last of the gap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlungeRule {
    /// Best-bound order throughout.
    #[default]
    Off,
    /// The child with the larger share of the split column's range (an integer
    /// column: the side the LP value rounds to).
    Wider,
    /// The child with the smaller share (an integer column: as `Wider`).
    Narrower,
    /// Always the lower child.
    Down,
    /// Always the upper child.
    Up,
}

/// Whether the search plunges from a node with region bound `bound`, where `lower` is
/// the smallest bound of any open region (this node's included).
///
/// Without an incumbent, always. With one, while the tree's gap `incumbent - lower` is
/// above [`SpatialTreeConfig::plunge_min_gap`] relative to the incumbent and the node
/// has used at most [`SpatialTreeConfig::plunge_max_quot`] of it, SCIP's rule
/// (`nodeselection/estimate/maxplungequot`): a node whose bound is already close to the
/// incumbent is unlikely to hold a better point, and following it only delays the
/// regions that hold the global bound down.
fn plunge_on(bound: f64, lower: f64, incumbent: Option<f64>, config: &SpatialTreeConfig) -> bool {
    config.plunge != PlungeRule::Off
        && incumbent.is_none_or(|inc| {
            let scale = (inc + config.obj_offset).abs().max(1e-10);
            let gap = inc - lower;
            // `bound <= ...` with an open (`-inf`) `lower` would be `-inf + inf`.
            gap > config.plunge_min_gap * scale
                && (gap.is_infinite() || bound - lower <= config.plunge_max_quot * gap)
        })
}

impl PlungeRule {
    /// Whether to go to the upper child of a split of `[lo, hi]` at `at`, where the
    /// LP point has the column at `x`.
    fn goes_up(self, is_int: bool, x: f64, at: f64, lo: f64, hi: f64) -> bool {
        match self {
            PlungeRule::Off | PlungeRule::Down => false,
            PlungeRule::Up => true,
            _ if is_int => x > at,
            PlungeRule::Wider => hi - at > at - lo,
            PlungeRule::Narrower => hi - at < at - lo,
        }
    }
}

impl Default for SpatialTreeConfig {
    fn default() -> Self {
        Self {
            lns_hook_every: 0,
            hook_near_tol: 0.0,
            plunge: PlungeRule::Off,
            plunge_min_gap: f64::INFINITY,
            plunge_max_quot: 0.25,
            max_nodes: 100_000,
            max_open_nodes: usize::MAX,
            deadline: None,
            gap_tol: 1e-6,
            rel_gap_tol: f64::INFINITY,
            abs_gap_tol: 0.0,
            obj_offset: 0.0,
            int_tol: 1e-5,
            mccormick_tol: 1e-6,
            min_box_width: 1e-9,
            run_obbt: false,
            run_propagation: true,
            propagation_rounds: 15,
            initial_incumbent: None,
            hook_fractional_points: false,
            incumbent_time_extension: None,
            bound_time_extension: None,
            stall_time: None,
            scale_free_branching: false,
            pseudocost_branching: false,
            pseudocost_reliability: 0,
            inference_weight: 0.0,
            strong_branch_warm: false,
            deterministic: false,
            warm_start_children: false,
            cut_rounds_root: 0,
            cut_rounds_node: 0,
            max_cuts_per_round: 50,
            cut_split_forms: false,
            norm_cut_rounds: 0,
            uni_cut_rounds_root: 0,
            uni_cut_rounds_node: 0,
            minor_cut_rounds_root: 0,
            mip_cut_rounds_root: 0,
            int_fix_probe: false,
            spatial_score: false,
            spatial_pscost_weight: 0.0,
            spatial_reliability: 0,
            spatial_midpull: 0.0,
            no_side: f64::INFINITY,
            undecided_unpropagated_retry: false,
            node_lp_slack_retry: false,
            held_width_share: false,
            blf_width_share: false,
            uni_width_share: false,
            form_row_range: false,
            dual_proof_propagation: false,
        }
    }
}

/// #2142: learned dual-proof counters ([`SpatialTreeConfig::dual_proof_propagation`]).
#[derive(Clone, Debug, Default)]
pub struct DualProofStats {
    /// Certified-empty node LPs whose Farkas ray was examined.
    pub n_rays: usize,
    /// Global-rows feasibility LPs solved (the fallback when the node ray,
    /// restricted to the global rows, does not cut the node).
    pub n_global_lps: usize,
    /// Proof rows stored (new rows; duplicates excluded).
    pub n_learned: usize,
    /// Offered rows that tightened an existing row's rhs.
    pub n_tightened_rhs: usize,
    /// Offered rows already in the pool.
    pub n_duplicates: usize,
    /// Rays rejected: no global-row support / unbounded error / not violated / too dense.
    pub n_reject_no_support: usize,
    /// See `n_reject_no_support`.
    pub n_reject_unbounded: usize,
    /// See `n_reject_no_support`.
    pub n_reject_not_violated: usize,
    /// See `n_reject_no_support`.
    pub n_reject_too_dense: usize,
    /// Node propagations that ran with a non-empty pool.
    pub n_propagations: usize,
    /// Bound changes made by proof rows.
    pub n_tightenings: usize,
    /// Nodes a proof row proved empty.
    pub n_fathoms: usize,
    /// Rows evicted from the pool.
    pub n_evicted: usize,
    /// Rows in the pool at return.
    pub pool_size: usize,
}

/// Counters a running tree accumulates outside the pool.
#[derive(Clone, Debug, Default)]
struct DpCounts {
    s: DualProofStats,
}

fn dp_stats(pool: &DualProofPool, c: &DpCounts) -> DualProofStats {
    let mut s = c.s.clone();
    s.n_evicted = pool.n_evicted;
    s.pool_size = pool.rows.len();
    s
}

/// Result of the tree solve.
#[derive(Clone, Debug)]
pub struct SpatialTreeResult {
    /// Termination status.
    pub status: TreeStatus,
    /// Best feasible objective found, or `None` if no incumbent was accepted.
    pub incumbent: Option<f64>,
    /// The incumbent point (structural columns), empty if none.
    pub incumbent_x: Vec<f64>,
    /// Global lower bound (min sense): `<=` the true optimum.
    pub bound: f64,
    /// Nodes processed.
    pub node_count: usize,
    /// Total LP solves across all nodes (relaxation + OBBT probes).
    pub n_lp_solves: usize,
    /// Nodes whose LP solved to optimality but whose Neumaier–Shcherbina safe
    /// bound could NOT be certified (`-inf` — non-finite duals / infinite-bound
    /// reduced costs). These nodes carry only their inherited parent bound, so a
    /// subtree of them freezes the frontier — the diagnostic for a bound plateau
    /// caused by certification failure rather than relaxation looseness.
    pub n_uncertified: usize,
    /// #927: nodes whose LP came back with a status that DECIDES NOTHING
    /// (`Numerical` / `IterLimit` / `Unbounded`). These are branched rather than
    /// fathomed — a nonzero count means the search hit ill-conditioned node LPs and
    /// paid for them in extra nodes, which is exactly the trade that keeps the
    /// certificate honest. Reported so "the fallback fired" is observable.
    pub n_undecided: usize,
    /// #1869 (c): nodes the separable objective floor (`spec.obj_floor`) fathomed
    /// against the incumbent, and nodes where it raised the node bound. Both 0
    /// without a floor, so "the floor fired" is observable (CLAUDE.md §6).
    pub n_obj_floor_prunes: usize,
    /// #1869 (c): nodes whose bound the objective floor raised (see above).
    pub n_obj_floor_tighter: usize,
    /// #917: seconds of the caller's withheld reserve this search actually reclaimed
    /// (0.0 when it never did). Reported so "the extension fired" is directly
    /// observable instead of inferred from a wall-clock reading — a panel that can
    /// only guess whether the mechanism ran cannot score it (CLAUDE.md §6).
    pub incumbent_extension_s: f64,
    /// #933: seconds of the caller's withheld bound-fallback reserve this search
    /// reclaimed because its dual bound was already finite at the shortened
    /// deadline (0.0 when it never did — including the bound-less exit that
    /// leaves the reserve to the caller's root-relaxation fallback). Reported
    /// for the same §6 observability reason as `incumbent_extension_s`.
    pub bound_extension_s: f64,
    /// #1236: the valid lower bound this search established for the ROOT region —
    /// the contribution node 1 makes to `bound` before any branching. `-inf` when
    /// the root never produced one (the search exited on its deadline before the
    /// root node finished, or the root LP could not be certified).
    ///
    /// This is what makes the kernel's dual side diagnosable at all. Everything
    /// the caller could previously see was the FINAL `bound`, so "the relaxation
    /// is loose at the root and the tree closes it" and "the root is already tight
    /// and the tree is spending its nodes on the primal side" were the same
    /// observation — and the Python `SolveResult` reported `root_bound=None` on
    /// every kernel-routed solve (CLAUDE.md §6).
    pub root_bound: f64,
    /// #1236: seconds elapsed when `root_bound` was established (0.0 when it never
    /// was). The kernel's analogue of the `root_time` every Python driver reports.
    pub root_time_s: f64,
    /// #1236 (review finding 8): WHICH arm node 1 left by, because `root_bound`
    /// alone cannot say. Three distinct outcomes carry a non-finite bound —
    /// `"infeasible"` (the root region was certified empty, `+inf`), `"undecided"`
    /// (the root LP decided nothing, so the region closes with the parent's `-inf`)
    /// and `"not_reached"` (the search exited before node 1 finished) — and the
    /// Python mapping turns every non-finite value into `root_bound=None`. Without
    /// this they are the same observation from Python, which is the §6 conflation
    /// this instrumentation exists to remove, reproduced inside it.
    pub root_status: &'static str,
    /// #1522: how many times the caller's primal hook was consulted, and how many
    /// of those calls replaced the incumbent. Reported so a panel can tell "the
    /// hook never fired" from "it fired and found nothing" (CLAUDE.md §6). Both
    /// are 0 when no hook was supplied.
    pub n_primal_hook_calls: usize,
    /// #1522: primal-hook calls that replaced the incumbent (see above).
    pub n_primal_hook_improvements: usize,
    /// #2894: primal-hook calls made only because the LP point was nearly feasible
    /// ([`SpatialTreeConfig::hook_near_tol`]); counted in `n_primal_hook_calls` too.
    pub n_primal_hook_near_calls: usize,
    /// #2441 item 7: [`LnsHook`] calls.
    pub n_lns_hook_calls: usize,
    /// #2441 item 7: [`LnsHook`] calls that replaced the incumbent.
    pub n_lns_hook_improvements: usize,
    /// #1656: how many McCormick-tight LP points the caller's
    /// [`IncumbentValueFn`] priced, and how many of those it priced ABOVE `cᵀx`
    /// (the point's lifted objective was optimistic). Both 0 with no function.
    pub n_incumbent_value_calls: usize,
    /// #1656: [`IncumbentValueFn`] calls whose value exceeded `cᵀx` (see above).
    pub n_incumbent_value_raised: usize,
    /// #1913: integer branches chosen by pseudocost (`config.pseudocost_branching`);
    /// 0 when the flag is off -- the probe that the rule fired.
    pub n_pseudocost_picks: usize,
    /// #1970: spatial branches chosen by the candidate score
    /// (`config.spatial_score`); 0 when the flag is off.
    pub n_spatial_score_picks: usize,
    /// #1935: node LPs started from the parent's basis
    /// ([`SpatialTreeConfig::warm_start_children`]). 0 with the flag off, which is
    /// how a panel tells "the warm start never engaged" from "it engaged and did
    /// not help" (CLAUDE.md §6). Whether a warm start then stayed warm or fell back
    /// to a cold solve inside the simplex is `DualWarmSolves`/`DualColdFallbacks`
    /// under `DISCOPT_PROFILE`.
    pub n_warm_starts: usize,
    /// #1935: nodes that had a parent basis but were solved without it because
    /// the node LP's dimensions differ from the parent's.
    pub n_warm_shape_mismatch: usize,
    /// #1935: simplex pivots summed over node relaxation solves (OBBT probes
    /// excluded). Deterministic, unlike `node_lp_s`.
    pub n_node_pivots: usize,
    /// #1935: wall seconds spent inside the node solve (LP assembly, the LP, the
    /// safe bound and any OBBT sweep).
    pub node_lp_s: f64,
    /// #1962: certified convex quadratic forms the separator found in the spec
    /// (0 with separation off, where detection is skipped).
    pub n_cut_forms: usize,
    /// #1962: kept separation rounds that added at least one convex-form or norm
    /// cut (the univariate tangents are counted in `n_uni_cut_rounds`).
    pub n_cut_rounds: usize,
    /// #1962: convex-form and norm cuts added across all rounds (inherited cuts
    /// are not recounted).
    pub n_cuts_added: usize,
    /// Kept separation rounds that added at least one univariate tangent.
    pub n_uni_cut_rounds: usize,
    /// Univariate tangents added across all rounds.
    pub n_uni_cuts_added: usize,
    /// #2896: principal-minor cuts the root node ends with, i.e. what its children
    /// inherit (0 when none raised the LP).
    pub n_minor_cuts_kept: usize,
    /// #2904: c-MIR cuts of the root that its children inherit.
    pub n_mip_cuts_kept: usize,
    /// Univariate tangent rounds undone because they did not raise the LP
    /// objective (see `separation_loop`). 0 with the tangents off.
    pub n_uni_rounds_undone: usize,
    /// Whether the univariate tangents ran below the root: false when no root
    /// round with them raised the root LP objective, or with them off.
    pub uni_below_root: bool,
    /// #1962: integral-point probes run ([`SpatialTreeConfig::int_fix_probe`]) and
    /// how many of them replaced the incumbent. Both 0 with the probe off.
    pub n_int_probes: usize,
    /// #1962: integral-point probes that replaced the incumbent (see above).
    pub n_int_probe_improvements: usize,
    /// #1995: undecided node LPs re-solved over their pre-propagation box
    /// ([`SpatialTreeConfig::undecided_unpropagated_retry`]), and how many of those
    /// re-solves decided (bounded or certified empty). Both 0 with the flag off.
    pub n_prop_retries: usize,
    /// #1995: pre-propagation re-solves that decided (see above).
    pub n_prop_retry_decided: usize,
    /// #2202: node LPs (the node's own and its #1995 re-solve) re-solved from the
    /// slack basis ([`SpatialTreeConfig::node_lp_slack_retry`]), and how many of
    /// those re-solves decided. Both 0 with the flag off.
    pub n_slack_retries: usize,
    /// #2202: slack-basis re-solves that decided (see above).
    pub n_slack_retry_decided: usize,
    /// #2092: the search stopped because the open frontier reached
    /// [`SpatialTreeConfig::max_open_nodes`] (status [`TreeStatus::NodeLimit`]).
    pub frontier_capped: bool,
    /// #2142: learned dual-proof counters (all zero with the flag off).
    pub dual_proof: DualProofStats,
    /// #1296: a point the search accepted has a value below a bound the search proved for a
    /// region that holds it, so one of its bounds is wrong. The search then proves nothing:
    /// `bound` and `root_bound` are `-inf` and `status` is never [`TreeStatus::Optimal`]
    /// ([`withdraw_contradicted`]). See [`beats`] for where it is looked for.
    pub bound_contradicted: bool,
}

/// #1296: `v`, the value of a point the search accepted, lies below `bound`, proved for a
/// region that holds the point, by more than `1e-6 * (1 + |v|)`: the tolerance of the
/// Python tree's test of the same thing (`TreeManager::bound_contradicted`), at least as wide
/// as the ones a point passes by (the McCormick terms' `1e-6`). An unknown or infinite bound
/// says nothing.
///
/// The search is not convex, so a child's bound need not exceed its parent's and a test on
/// the order of the bounds would be wrong. What is tested is the definition: a bound holds
/// for every point of its region. It is looked for
///
/// * where the tree takes the point of a node's relaxation (or of its integer probe), which
///   lies in the node's box: against the node's bound, which is at least the bounds of its
///   ancestors and the objective floor;
/// * where a node is closed by its bound, inherited or its own: against the incumbent, if
///   that is such a point and it lies in the node's box (a point from elsewhere carries the
///   lifted columns of no box, and is not placed in one);
/// * at every end: the incumbent, whatever found it, against the bound the search would
///   report, the least over every region and the floor, which holds for the whole box.
///
/// A region closed before a later incumbent inside it is found is looked at only through the
/// last: the tree keeps no closed box.
///
/// Only a value that is the objective of a point is compared. Without an
/// [`IncumbentValueFn`] the tree takes a relaxation point at its `cᵀx`, which lies below the
/// objective at the point by up to the terms' composed slack, and can lie below the optimum
/// itself: on an `ex4_1_5`-like model (optimum 0) with the objective floor, `cᵀx = -1.16e-6`
/// at a point the floor's valid bound `1.06e-7` covers. Such a value is not compared. The
/// crate's `spatial_solve` always prices its points, so there every value is compared.
#[inline]
pub(crate) fn beats(v: f64, bound: f64) -> bool {
    bound.is_finite() && v < bound - 1e-6 * (1.0 + v.abs())
}

/// Whether `x`, every column of the spec, lies in the box `base` with `fix` applied.
fn in_node_box(x: &[f64], base: &NodeBox, fix: Option<(usize, bool, f64)>) -> bool {
    x.len() == base.lo.len()
        && (0..x.len()).all(|j| {
            let (mut lo, mut hi) = (base.lo[j], base.hi[j]);
            match fix {
                Some((col, true, v)) if col == j => hi = v,
                Some((col, false, v)) if col == j => lo = v,
                _ => {}
            }
            lo <= x[j] && x[j] <= hi
        })
}

/// Whether `x` lies in `[lo, hi]`, column by column.
fn in_box(x: &[f64], lo: &[f64], hi: &[f64]) -> bool {
    x.len() == lo.len() && (0..x.len()).all(|j| lo[j] <= x[j] && x[j] <= hi[j])
}

/// #1296: a contradicted search keeps its points and proves nothing.
fn withdraw_contradicted(res: &mut SpatialTreeResult) {
    if res.bound_contradicted {
        if res.status == TreeStatus::Optimal {
            res.status = TreeStatus::Exhausted;
        }
        res.bound = f64::NEG_INFINITY;
        res.root_bound = f64::NEG_INFINITY;
    }
}

/// One solved node, as a [`NodeObserver`] sees it (#1935 engine comparison).
pub struct NodeObservation<'a> {
    /// This node's id (the tree's `node_count` when it was solved; the root is 1).
    pub id: usize,
    /// The id of the node that pushed it; `None` at the root.
    pub parent: Option<usize>,
    /// The box the node LP was assembled over (after propagation).
    pub lo: &'a [f64],
    /// Upper side of that box.
    pub hi: &'a [f64],
    /// #2142: the box as the node was popped, BEFORE propagation (`None` when
    /// propagation is off). Copied only while an observer is attached.
    pub pre_lo: Option<&'a [f64]>,
    /// Upper side of the pre-propagation box.
    pub pre_hi: Option<&'a [f64]>,
    /// #2142: the objective cutoff propagation ran under (the incumbent then).
    pub cutoff: Option<f64>,
    /// The basis the LP was started from, if any.
    pub start: Option<&'a Basis>,
    /// The node solve's result.
    pub result: &'a crate::bnb::spatial_kernel::SpatialNodeResult,
}

/// Called after every node LP with that node's [`NodeObservation`]. It observes
/// only: nothing it does reaches the search.
pub type NodeObserver<'a> = dyn FnMut(&NodeObservation<'_>) + 'a;

/// Where the primal hook runs on a model with integer columns (#1990,
/// `DISCOPT_HOOK_INTEGRAL_POINTS`, default ON; `=0` restores the #1522 schedule).
///
/// #1522 called the hook at nodes 1, 2, 4, 8, ... from whatever LP point the node
/// had, and the caller rounds the integer columns and fixes them. At a fractional
/// point that rounding is a guess, and a guess the local NLP usually cannot make
/// feasible: on `genpooling_lee1` all 10 calls (about 1 s each, a third of a 30 s
/// solve) found nothing, and the slowdown cost its certificate; on ex1252a the 8
/// calls at fractional points took 1-3 s each and failed, and the one that found
/// the optimum (0.06 s) was at a point integral on every integer column. ON, each
/// scheduled call is held until the next node whose LP point is integral on every
/// integer column with an integer assignment not yet tried, which is SCIP's
/// sub-NLP rule. The number of scheduled calls stays at most one per power of two;
/// a continuous model keeps the #1522 schedule, and a newly accepted incumbent is
/// still handed to the hook. Primal only.
fn hook_integral_points_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_HOOK_INTEGRAL_POINTS")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| !matches!(v.trim(), "0" | "false" | "False"))
            .unwrap_or(true)
    })
}

/// A caller-supplied primal heuristic for [`solve_spatial_tree_with_hook`] (#1522).
///
/// Called with a node's LP point (all `n_cols` columns) and the current incumbent
/// value; returns `Some((value, point))` ONLY for a point the caller has
/// independently VERIFIED feasible for the problem being solved, `value` being that
/// point's objective in the kernel's internal minimize units. The kernel adopts it
/// as the incumbent when it strictly improves, and records `point` as
/// `incumbent_x` (so `incumbent_x` may then be shorter than `n_cols`: it holds
/// whatever columns the caller's point carries).
///
/// Why the kernel needs one. Its only internal source of incumbents is an LP vertex
/// at which every lifted term is McCormick-tight to `mccormick_tol`. When the
/// optimum lies on a curved manifold (an equality whose lifted terms are tight only
/// on tiny boxes) that condition is met rarely and far from the optimum: on MINLPLib
/// `prob09` with no external seed, 100k nodes produced incumbents 2e-3 above an
/// optimum the root bound had already proven, so the gap could never close. One
/// local NLP from the first such vertex lands on the optimum.
///
/// Soundness. The value only prunes: the reported bound is still the min of the
/// closed regions' rigorous bounds, so a hook can never make the bound invalid —
/// but a value that no feasible point attains would prune regions that hold the
/// optimum, which is why the contract demands a verified point.
pub type PrimalHook<'a> = dyn FnMut(&[f64], Option<f64>) -> Option<(f64, Vec<f64>)> + 'a;

/// What the tree hands an [`LnsHook`] (#2441 item 7).
pub struct LnsHookCall<'a> {
    /// Nodes processed so far (SCIP's `SCIPgetNNodes`).
    pub node_count: usize,
    /// The node's LP point (all `n_cols` columns).
    pub x: &'a [f64],
    /// The incumbent value (internal units); `None` only at node 1.
    pub incumbent: Option<f64>,
    /// The incumbent point, or empty when it is the caller's seed (the caller
    /// holds that point).
    pub incumbent_x: &'a [f64],
    /// The tree's global lower bound at this node: the min of the closed regions'
    /// bounds, the frontier's and this node's parent bound (internal units). The
    /// caller uses it for its objective cutoff only. It costs a look at every open node.
    pub global_bound: &'a dyn Fn() -> f64,
}

/// The caller's large-neighbourhood search (#2441 item 7: DINS, GINS, crossover,
/// ALNS), called at node 1 and every `lns_hook_every` nodes once an incumbent
/// exists. Same
/// contract as [`PrimalHook`]: a returned value must be the internal-units
/// objective of a point the caller has VERIFIED feasible; it is adopted only on
/// strict improvement and only prunes.
pub type LnsHook<'a> = dyn FnMut(&LnsHookCall<'_>) -> Option<(f64, Vec<f64>)> + 'a;

/// The caller's objective at a McCormick-tight LP point, for
/// [`solve_spatial_tree_with_hooks`] (#1656).
///
/// Called with the point (all `n_cols` columns) before the tree accepts it as the
/// incumbent; returns the objective, in the kernel's internal minimize units, of
/// the point the caller will PUBLISH from it, or `None` when that objective cannot
/// be evaluated (the point is then not accepted).
///
/// Why the kernel needs one. A point is accepted when every lifted term is tight
/// to `mccormick_tol`, but `cᵀx` is the true objective only when the terms are
/// exact: each term's slack composes through the lift. On `(xy-1)^2 + ...` over
/// `[-100, 100]^2` the lift `w = x^2 * y^2` reads `x^2` with slack 8.1e-7 and
/// multiplies it by `y^2 ~ 7.8`, so `cᵀx` sat 7.5e-6 BELOW the objective at the
/// point -- 2.7x the relative gap the caller asked for on an optimum of 0.0274. The
/// tree pruned and stopped against a value no point attains, and the published
/// pair (the objective AT the point) could not close.
///
/// The tree accepts at `max(cᵀx, value)`: never more optimistic than before, and
/// never more optimistic than the value the caller publishes.
///
/// Called with the point and its `cᵀx`; see [`IncumbentPrice`] for the answers.
pub type IncumbentValueFn<'a> = dyn FnMut(&[f64], f64) -> IncumbentPrice + 'a;

/// An [`IncumbentValueFn`]'s answer for one McCormick-tight point (#1656).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IncumbentPrice {
    /// The caller's objective at the point, in internal minimize units.
    Value(f64),
    /// The objective cannot be evaluated there: the point is not accepted.
    Reject,
    /// The point's `cᵀx` and the caller's objective disagree by more than lifted
    /// slack can explain, so the lift is not the caller's problem (MINLPLib
    /// `prob10`: `cᵀx = 2.345` at a point whose objective is 3.446, a lift
    /// strictly looser than the model). The search stops with
    /// [`TreeStatus::Declined`]: pricing alone would keep it honest but not
    /// finished, since its bound can never pass the lift's own optimum and it
    /// would run to its node or time limit.
    Decline,
}

/// True value of a lifted term at the point `x` (structural columns), for the
/// McCormick-exactness feasibility test. `None` for a sqrt of a negative argument
/// (infeasible point — never accepted).
/// #2430: the band within which an affine argument below a domain boundary of 0
/// (sqrt, a fractional power) is read as the boundary itself: the node LP's primal
/// feasibility tolerance (`SimplexOptions::tol`, 1e-9) scaled by the affine map.
/// An LP point with its operand at the box bound 0 can come back at `-1e-15`; read
/// as "outside the domain" that made the term's gap infinite, which outranks every
/// branching candidate and rejects the point as an incumbent, and a split of the
/// operand leaves 0 in a child, so the next LP returns the same point (st_e35: one
/// column split 3,456 times, 79% with no bound gain, and the dual bound stalled).
const DOMAIN_EDGE_TOL: f64 = 1e-9;

/// `DISCOPT_KERNEL_DOMAIN_EDGE_SNAP` (#2430): default ON; `=0` restores the
/// unsnapped evaluation (an opt-out for the shipped default, kept so the default can
/// be A/B'd; read once per process).
/// Ships as a bug fix, not a graduated gate: there was no isolated ON/OFF panel (it
/// was ON in both arms of the kernel-presolve panel; flag-retirement-audit.md).
fn domain_edge_snap_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_KERNEL_DOMAIN_EDGE_SNAP")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| !matches!(v.trim(), "0" | "false" | "False"))
            .unwrap_or(true)
    })
}

/// `t`, or `0.0` when `t` is negative within [`DOMAIN_EDGE_TOL`] of 0 (scaled by
/// `1 + |coeff| + |cst|`); a larger violation is returned unchanged. Applied only
/// where the term is not finite at `t` itself, so every point that evaluated before
/// evaluates exactly as before.
pub(crate) fn snap_domain_edge(t: f64, coeff: f64, cst: f64) -> f64 {
    if !domain_edge_snap_enabled() {
        return t;
    }
    if t < 0.0 && t >= -DOMAIN_EDGE_TOL * (1.0 + coeff.abs() + cst.abs()) {
        0.0
    } else {
        t
    }
}

fn term_true_value(t: &EnvTerm, x: &[f64]) -> Option<f64> {
    Some(match *t {
        EnvTerm::Bilinear { i, j, .. } => x[i] * x[j],
        EnvTerm::Monomial { i, p, .. } => x[i].powi(p),
        EnvTerm::AffineSquare { j, coeff, cst, .. } => {
            let t = coeff * x[j] + cst;
            t * t
        }
        EnvTerm::Sqrt {
            x: xc, coeff, cst, ..
        } => {
            let arg = snap_domain_edge(coeff * x[xc] + cst, coeff, cst);
            if arg < 0.0 {
                return None;
            }
            arg.sqrt()
        }
        EnvTerm::AffinePow {
            x: xc,
            coeff,
            cst,
            p,
            ..
        } => {
            let t = coeff * x[xc] + cst;
            let mut v = t.powf(p);
            if !v.is_finite() {
                v = snap_domain_edge(t, coeff, cst).powf(p);
            }
            if !v.is_finite() {
                return None;
            }
            v
        }
        EnvTerm::AffineAbs {
            x: xc, coeff, cst, ..
        } => (coeff * x[xc] + cst).abs(),
    })
}

/// The operand column a spatial branch on this term should split, and the term's
/// current McCormick gap `|x_aux − f(operands)|`. For a bilinear term we split the
/// operand with the wider box (passed in via `width`); for the 1-D terms the sole
/// operand.
fn term_gap_and_branch_col(t: &EnvTerm, x: &[f64], width: &dyn Fn(usize) -> f64) -> (f64, usize) {
    let aux = t.aux_col();
    let true_v = term_true_value(t, x);
    let gap = match true_v {
        Some(v) => (x[aux] - v).abs(),
        None => f64::INFINITY, // infeasible operand: force a branch here
    };
    let col = match *t {
        EnvTerm::Bilinear { i, j, .. } => {
            if width(i) >= width(j) {
                i
            } else {
                j
            }
        }
        EnvTerm::Monomial { i, .. } => i,
        EnvTerm::AffineSquare { j, .. } => j,
        EnvTerm::Sqrt { x: xc, .. } => xc,
        EnvTerm::AffinePow { x: xc, .. } => xc,
        EnvTerm::AffineAbs { x: xc, .. } => xc,
    };
    (gap, col)
}

/// The [`SimplexOptions`] a node LP runs under, given the caller's base options
/// and the tree's *live* deadline (#1009).
///
/// The tree checks its clock only BETWEEN nodes, so without this the wall-clock
/// budget bounds nothing: one pathological node LP runs uninterruptibly to
/// `max_iter` and the whole search overruns by an unbounded margin. Measured on
/// QPLIB_1157 with `DISCOPT_RLT_LINEQ=1` and a 20 s `time_limit`: **240.83 s on
/// node 1**, 11.9x over budget, because the root LP alone could not be stopped.
///
/// Takes the EARLIER of the two when both are set: the caller's own per-LP cap
/// (e.g. the `DISCOPT_LP_WARM_DEADLINE` path) is a cap on a single solve and the
/// tree's is a cap on the whole search — honoring the later of them would let one
/// of the two budgets be silently ignored, which is the bug being fixed.
///
/// Sound by construction: a deadline bail is reported as [`LpStatus::IterLimit`],
/// which the loop below routes to `NodeVerdict::Undecided` — the region is
/// BRANCHED with the parent's (valid) bound inherited, never fathomed, and
/// `n_uncertified`/`n_undecided` record it. Cutting an LP short can therefore
/// only make the reported bound looser, never wrong. When `config.deadline` is
/// `None` and the caller set none either, this is `base` unchanged and the solve
/// is bit-identical to before.
fn node_lp_opts(base: &SimplexOptions, live_deadline: Option<Instant>) -> SimplexOptions {
    let deadline = match (base.deadline, live_deadline) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    SimplexOptions {
        deadline,
        ..base.clone()
    }
}

/// Solve `spec` by native spatial branch-and-bound. `spec.global_lo/global_hi` is
/// the root box; `spec.integrality` marks integer columns; `spec.obbt_candidates`
/// (if `config.run_obbt`) are probed per node.
pub fn solve_spatial_tree(
    spec: &SpatialKernelSpec,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
) -> SpatialTreeResult {
    solve_spatial_tree_with_hook(spec, config, opts, None)
}

/// [`solve_spatial_tree`] with an optional caller primal heuristic (#1522); see
/// [`PrimalHook`]. It is consulted when the tree accepts a new McCormick-tight
/// incumbent and at nodes 1, 2, 4, 8, ... (a geometric schedule, so the calls grow
/// with the logarithm of the node count). `None` is exactly [`solve_spatial_tree`].
pub fn solve_spatial_tree_with_hook(
    spec: &SpatialKernelSpec,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    hook: Option<&mut PrimalHook<'_>>,
) -> SpatialTreeResult {
    solve_spatial_tree_with_hooks(spec, config, opts, hook, None)
}

/// [`solve_spatial_tree_with_hook`] with an optional [`IncumbentValueFn`] (#1656)
/// pricing every McCormick-tight LP point before it is accepted. `None` is exactly
/// [`solve_spatial_tree_with_hook`].
pub fn solve_spatial_tree_with_hooks(
    spec: &SpatialKernelSpec,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    hook: Option<&mut PrimalHook<'_>>,
    value_fn: Option<&mut IncumbentValueFn<'_>>,
) -> SpatialTreeResult {
    solve_spatial_tree_observed(spec, config, opts, hook, value_fn, None)
}

/// [`solve_spatial_tree_with_hooks`] that also reports every solved node to
/// `observer` (#1935: capturing the node-LP sequence to replay it through another
/// LP engine). `None` is exactly [`solve_spatial_tree_with_hooks`].
pub fn solve_spatial_tree_observed(
    spec: &SpatialKernelSpec,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    hook: Option<&mut PrimalHook<'_>>,
    value_fn: Option<&mut IncumbentValueFn<'_>>,
    observer: Option<&mut NodeObserver<'_>>,
) -> SpatialTreeResult {
    solve_spatial_tree_lns(spec, config, opts, hook, value_fn, observer, None)
}

/// [`solve_spatial_tree_observed`] with an optional [`LnsHook`] (#2441 item 7),
/// called every `config.lns_hook_every` nodes. `None` (or `lns_hook_every == 0`)
/// is exactly [`solve_spatial_tree_observed`].
pub fn solve_spatial_tree_lns(
    spec: &SpatialKernelSpec,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    hook: Option<&mut PrimalHook<'_>>,
    value_fn: Option<&mut IncumbentValueFn<'_>>,
    observer: Option<&mut NodeObserver<'_>>,
    lns_hook: Option<&mut LnsHook<'_>>,
) -> SpatialTreeResult {
    solve_spatial_tree_proved(spec, config, opts, hook, value_fn, observer, lns_hook, None)
}

/// Where the search stands before a node, for a [`WatchFn`] (internal units).
#[derive(Clone, Copy, Debug)]
pub struct TreeProgress {
    /// Nodes processed so far.
    pub node_count: usize,
    /// Nodes still open, the next one included.
    pub open_nodes: usize,
    /// The global lower bound.
    pub bound: f64,
    /// The incumbent value.
    pub incumbent: Option<f64>,
}

/// Asked before every node (#2610): `true` stops the search the way the deadline
/// does, with [`TreeStatus::TimeLimit`] and a valid bound.
pub type WatchFn<'a> = dyn FnMut(&TreeProgress) -> bool + 'a;

/// [`solve_spatial_tree_with_hooks`] with a [`WatchFn`].
pub fn solve_spatial_tree_watched(
    spec: &SpatialKernelSpec,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    hook: Option<&mut PrimalHook<'_>>,
    value_fn: Option<&mut IncumbentValueFn<'_>>,
    watch: Option<&mut WatchFn<'_>>,
) -> SpatialTreeResult {
    solve_spatial_tree_recorded(
        spec, config, opts, hook, None, value_fn, None, 0.0, watch, None, None, None,
    )
}

/// [`solve_spatial_tree_watched`] that writes its splits and leaves to `record` (#2610). If
/// that holds the leaves of an earlier search, the root is solved again, for its cuts and
/// its basis, and then these leaves are open in place of its two children. `region` is
/// asked before a box is split, and `asking` for rows at each node.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_spatial_tree_recorded(
    spec: &SpatialKernelSpec,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    hook: Option<&mut PrimalHook<'_>>,
    lns_hook: Option<&mut LnsHook<'_>>,
    value_fn: Option<&mut IncumbentValueFn<'_>>,
    floor_hook: Option<&mut FloorHook<'_>>,
    floor_after_s: f64,
    watch: Option<&mut WatchFn<'_>>,
    record: Option<&mut Record>,
    region: Option<&mut RegionFn<'_>>,
    asking: Option<&Asking>,
) -> SpatialTreeResult {
    let mut floor = FloorState::new(floor_hook, floor_after_s);
    let mut res = solve_tree(
        spec, config, opts, hook, value_fn, None, lns_hook, None, &mut floor, watch, record,
        region, asking,
    );
    res.bound = floor.under(&res);
    withdraw_contradicted(&mut res);
    res
}

/// A caller's exact emptiness proof for a node box (#2773), handed every column of
/// the spec (`n_cols` each; the caller maps them to its model's columns): `true`
/// only when no point of the caller's model lies in `[lo, hi]`, proved -- not when
/// the caller merely failed to find one. A `false` costs nothing but the call.
pub type BoxProofFn<'a> = dyn FnMut(&[f64], &[f64]) -> bool + 'a;

/// The caller's knowledge of a node box, if it has any, given every column of the spec and a
/// valid lower bound over the box.
pub(crate) type RegionFn<'a> = dyn FnMut(&[f64], &[f64], f64) -> Option<Known> + 'a;

/// What a [`RegionFn`] knows.
pub(crate) enum Known {
    /// The best value of the caller's model in the box, infinity where it has no point.
    Value(f64),
    /// Nothing but the bound, and that it is as much as the caller wants to know.
    Enough,
    /// An integer column to split first, and where: between two integers of the box.
    Split(usize, f64),
}

/// What a [`FloorHook`] call returns (#2894).
#[derive(Clone, Debug, Default)]
pub struct FloorHookReply {
    /// A proved lower bound, in internal units, on the spec's optimum or, where that is
    /// smaller, on the incumbent the call was given: no feasible point is better than
    /// both. `None` = nothing new.
    pub floor: Option<f64>,
    /// A point the caller has VERIFIED feasible with its internal-units value, as for
    /// [`PrimalHook`].
    pub point: Option<(f64, Vec<f64>)>,
    /// Seconds of tree search before the next call; `None` = never again.
    pub next_after_s: Option<f64>,
}

/// #2894: the caller's own bounding procedure (a piecewise relaxation solved as a
/// MILP), called with `(incumbent, global_bound)` once `first_after_s` seconds of tree
/// search have passed and then when its last reply asked for. The tree closes a region
/// against the best floor or the region's own bound, whichever is higher, and ends as
/// soon as a floor closes the incumbent's gap.
pub type FloorHook<'a> = dyn FnMut(Option<f64>, f64) -> FloorHookReply + 'a;

/// The floor hook's state inside the tree.
struct FloorState<'a, 'b> {
    hook: Option<&'a mut FloorHook<'b>>,
    /// Tree seconds until the next call; `None` = no more calls.
    wait_s: Option<f64>,
    /// When the tree last got control back.
    since: Instant,
    /// The best floor so far (`-inf` = none).
    floor: f64,
    n_calls: usize,
}

impl<'a, 'b> FloorState<'a, 'b> {
    fn new(hook: Option<&'a mut FloorHook<'b>>, first_after_s: f64) -> Self {
        FloorState {
            wait_s: hook.is_some().then_some(first_after_s),
            hook,
            since: Instant::now(),
            floor: f64::NEG_INFINITY,
            n_calls: 0,
        }
    }

    /// The bound of `res` with the floor: nothing better than both the floor and the
    /// incumbent exists.
    fn under(&self, res: &SpatialTreeResult) -> f64 {
        let best = res.incumbent.unwrap_or(f64::INFINITY);
        res.bound.max(self.floor.min(best))
    }
}

/// [`solve_spatial_tree_proved`] with a [`FloorHook`] (#2894) whose first call comes
/// after `first_after_s` seconds. The result's `bound` includes the floor. Also returns
/// the best floor (`-inf` = none) and the number of calls.
#[allow(clippy::too_many_arguments)]
pub fn solve_spatial_tree_floored(
    spec: &SpatialKernelSpec,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    hook: Option<&mut PrimalHook<'_>>,
    value_fn: Option<&mut IncumbentValueFn<'_>>,
    observer: Option<&mut NodeObserver<'_>>,
    lns_hook: Option<&mut LnsHook<'_>>,
    box_proof: Option<&mut BoxProofFn<'_>>,
    floor_hook: Option<&mut FloorHook<'_>>,
    first_after_s: f64,
) -> (SpatialTreeResult, f64, usize) {
    let mut st = FloorState::new(floor_hook, first_after_s);
    let mut res = solve_tree(
        spec, config, opts, hook, value_fn, observer, lns_hook, box_proof, &mut st, None, None,
        None, None,
    );
    res.bound = st.under(&res);
    withdraw_contradicted(&mut res);
    (res, st.floor, st.n_calls)
}

/// [`solve_spatial_tree_lns`] with an optional [`BoxProofFn`] (#2773), asked at a
/// node whose LP decided nothing (`Numerical` / `IterLimit`) once every integer
/// original column is fixed. Such a node is otherwise split on its widest continuous
/// column until the boxes reach `min_box_width`: on #2773's `64 j + 63 x b >= 65536 +
/// 2^-15` the box `j = 1024, b = 0` is empty by `2^-15`, below the node LP's
/// tolerance-robust Farkas widening (#2649), and the tree bisected `x` for the whole
/// time limit. A proved box is fathomed as empty, exactly as a verified Farkas ray
/// fathoms one. `None` is exactly [`solve_spatial_tree_lns`].
#[allow(clippy::too_many_arguments)]
pub fn solve_spatial_tree_proved(
    spec: &SpatialKernelSpec,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    hook: Option<&mut PrimalHook<'_>>,
    value_fn: Option<&mut IncumbentValueFn<'_>>,
    observer: Option<&mut NodeObserver<'_>>,
    lns_hook: Option<&mut LnsHook<'_>>,
    box_proof: Option<&mut BoxProofFn<'_>>,
) -> SpatialTreeResult {
    solve_spatial_tree_floored(
        spec, config, opts, hook, value_fn, observer, lns_hook, box_proof, None, 0.0,
    )
    .0
}

/// The search behind every `solve_spatial_tree*`; a `None` hook changes nothing.
#[allow(clippy::too_many_arguments)]
fn solve_tree(
    spec: &SpatialKernelSpec,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    mut hook: Option<&mut PrimalHook<'_>>,
    mut value_fn: Option<&mut IncumbentValueFn<'_>>,
    mut observer: Option<&mut NodeObserver<'_>>,
    mut lns_hook: Option<&mut LnsHook<'_>>,
    mut box_proof: Option<&mut BoxProofFn<'_>>,
    fl: &mut FloorState<'_, '_>,
    mut watch: Option<&mut WatchFn<'_>>,
    mut record: Option<&mut Record>,
    mut region: Option<&mut RegionFn<'_>>,
    asking: Option<&Asking>,
) -> SpatialTreeResult {
    let _ties = exact_ties();
    let mut n_lns_hook_calls = 0usize;
    let mut n_lns_hook_improvements = 0usize;
    let mut n_primal_hook_calls = 0usize;
    let mut n_primal_hook_improvements = 0usize;
    let mut n_primal_hook_near_calls = 0usize;
    // #2894: the near-feasible calls' back-off, in nodes.
    let mut near_wait = 1usize;
    let mut near_next = 0usize;
    // #1990: the hook's integral-point schedule (`hook_integral_points_enabled`).
    let hook_has_int = spec.integrality[..spec.n_orig].iter().any(|&b| b);
    let mut hook_armed = false;
    let mut hook_tried: std::collections::HashSet<Vec<i64>> = std::collections::HashSet::new();
    let mut n_incumbent_value_calls = 0usize;
    let mut n_incumbent_value_raised = 0usize;
    let mut n_pseudocost_picks = 0usize;
    let mut n_spatial_score_picks = 0usize;
    let mut n_warm_starts = 0usize;
    let mut n_warm_shape_mismatch = 0usize;
    let mut n_node_pivots = 0usize;
    let mut node_lp_s = 0.0f64;
    // #1962: the separator's certified convex quadratic forms (none unless
    // separation is configured, so the default path never runs detection).
    let cut_forms: Vec<ConvexQuadForm> = if config.cut_rounds_root > 0 || config.cut_rounds_node > 0
    {
        detect_convex_quad_forms(spec, config.cut_split_forms)
    } else {
        Vec::new()
    };
    // The univariate atoms the tangent separator reads (none unless configured).
    let uni_atoms: Vec<UniAtom> =
        if config.uni_cut_rounds_root > 0 || config.uni_cut_rounds_node > 0 {
            collect_uni_atoms(spec)
        } else {
            Vec::new()
        };
    let mut n_cut_rounds = 0usize;
    // Whether the tangents run below the root: only if a root round with them
    // raised the root LP objective (see `separation_loop`'s stall test).
    let mut uni_below_root = true;
    let mut n_uni_rounds_undone = 0usize;
    let mut n_uni_cut_rounds = 0usize;
    let mut n_uni_cuts_added = 0usize;
    let mut n_minor_cuts_kept = 0usize;
    let mut n_mip_cuts_kept = 0usize;
    // Root work of the cut loop. Strong branching sizes itself by the average node, which
    // this one-off cost must not enter: at node 1 it would read as the price of a node and
    // skip the pass (MINLPLib sfacloc2_2_80: 1.5 s of loop, no cut kept, certificate lost).
    let mut n_mip_cut_pivots = 0usize;
    let mut mip_cut_time = Duration::ZERO;
    let mut n_cuts_added = 0usize;
    // #1962: the integer assignments the integral-point probe has tried.
    let mut int_probed: std::collections::HashSet<Vec<i64>> = std::collections::HashSet::new();
    let mut n_int_probes = 0usize;
    let mut n_int_probe_improvements = 0usize;
    // #1995: pre-propagation re-solves of undecided node LPs (probe counters).
    let mut n_prop_retries = 0usize;
    let mut n_prop_retry_decided = 0usize;
    let mut n_slack_retries = 0usize;
    let mut n_slack_retry_decided = 0usize;
    // #2092: set only on the frontier-budget exit below.
    let mut frontier_capped = false;
    // #2142: the tree-global pool of learned dual-proof rows (empty, and never
    // read, with the flag off).
    let mut dp_pool = DualProofPool::with_capacity(crate::bnb::dual_proof::DEFAULT_POOL_CAP);
    let mut dp_counts = DpCounts::default();
    // Best-bound frontier: a min-heap on the inherited lower bound. Exploring the
    // lowest-bound region first lifts the global frontier minimum (the reported dual
    // bound) as fast as possible — the key to certifying instances like tanksize
    // whose bound climbs only slowly.
    let mut heap: BinaryHeap<QNode> = BinaryHeap::new();
    // What the box alone says of the objective is known before any LP. With it a point of that
    // value ends the search at once: any point of a constant objective, and one without
    // residuals of a sum of squares (MINLPLib camcns had its point at 2 s and searched on).
    // Points past the incumbent may be missing from the box, so it holds up to its value.
    let of_box = box_floor(&spec.c, &spec.global_lo, &spec.global_hi)
        .min(config.initial_incumbent.unwrap_or(f64::INFINITY));
    let of_record = (record.as_ref()).map_or(f64::NEG_INFINITY, |r| r.known());
    heap.push(QNode {
        pb: of_record.max(of_box),
        base: Rc::new(NodeBox {
            lo: spec.global_lo.clone(),
            hi: spec.global_hi.clone(),
        }),
        fix: None,
        br: None,
        sbr: None,
        basis: None,
        parent: None,
        cuts: NodeCuts::default(),
        side: 0,
    });
    // #1913: per-column pseudocosts, `[down, up]` sums of per-unit bound gains and
    // their observation counts. Read only under `config.pseudocost_branching`.
    let mut pc_sum = [vec![0.0f64; spec.n_cols], vec![0.0f64; spec.n_cols]];
    let mut pc_cnt = [vec![0usize; spec.n_cols], vec![0usize; spec.n_cols]];
    // The same for the columns of `spec.complements`, per unit of the value that goes to 0:
    // sums and counts. Not with the integers', whose mean stands in for a side never seen.
    let mut zero_gain = vec![
        (0.0f64, 0usize);
        if spec.complements.is_empty() {
            0
        } else {
            spec.n_cols
        }
    ];
    // The products that `spec.complements` has: the row judges those and not their gap.
    let mut held_by_pair = vec![
        None;
        if spec.complements.is_empty() {
            0
        } else {
            spec.n_cols
        }
    ];
    for (k, p) in spec.complements.iter().enumerate() {
        if let Some(w) = p.w {
            held_by_pair[w] = Some(k);
        }
    }
    // #2847: what propagation closed after branching each column, per side.
    let use_inference =
        config.pseudocost_branching && config.run_propagation && config.inference_weight > 0.0;
    let mut inference = InferenceHistory::new(if use_inference { spec.n_cols } else { 0 });
    let mut sb_undecided = vec![0usize; spec.n_cols];
    let mut spatial_undecided = vec![0usize; spec.n_cols];
    let mut spatial_probe_pivots = 0usize;
    // #1970: spatial pseudocosts, the same layout, per unit of width cut off.
    let mut spc_sum = [vec![0.0f64; spec.n_cols], vec![0.0f64; spec.n_cols]];
    let mut spc_cnt = [vec![0usize; spec.n_cols], vec![0usize; spec.n_cols]];
    // Root box widths (for root-relative branch scoring in the fallback rule).
    let root_w: Vec<f64> = spec
        .global_lo
        .iter()
        .zip(spec.global_hi.iter())
        .map(|(&l, &h)| root_width(l, h, config.no_side))
        .collect();
    // An externally-supplied feasible value seeds the incumbent (empty point —
    // the caller holds it); it prunes and cutoff-propagates like any incumbent.
    let mut incumbent: Option<f64> = config.initial_incumbent;
    let mut incumbent_x: Vec<f64> = Vec::new();
    // #1296: set once a bound is contradicted (see `beats`), never cleared. `whole` is the
    // incumbent's value while `incumbent_x` is a point of a node's own relaxation, every
    // lifted column with it, which can be placed in a box. `rough` is the incumbent's value
    // while it is a relaxation's `cᵀx` that no caller priced: that lies below the objective
    // at the point by as much as the terms' composed slack (see [`IncumbentValueFn`]), so it
    // shows no bound wrong. Every other value is the objective of a point (a caller's or the
    // pricer's), or the best of a decided box.
    let mut contradicted = false;
    let mut whole: Option<f64> = None;
    let mut rough: Option<f64> = None;
    // #917: the live deadline, which the incumbent-conditional extension below may
    // push out ONCE. Kept local because `config` is `Copy` and shared.
    let mut deadline = config.deadline;
    let mut extension_taken = false;
    let mut extension_s = 0.0f64;
    let mut bound_extension_taken = false;
    let mut bound_extension_s = 0.0f64;
    // #2610: cleared once tested.
    let mut stall_time = config.stall_time;
    let mut node_count = 0usize;
    let mut n_lp_solves = 0usize;
    let mut n_uncertified = 0usize;
    let mut n_undecided = 0usize;
    let mut n_obj_floor_prunes = 0usize;
    let mut n_obj_floor_tighter = 0usize;
    // #1236: the root region's proven lower bound, and when it was proven. Set at
    // whichever of the four arms node 1 leaves by (propagation-fathom, certified-
    // empty, undecided-LP, bounded), and read only when the result is built -- the
    // search never branches on either, which is what keeps this bound-neutral.
    let mut root_bound = f64::NEG_INFINITY;
    let mut root_time_s = 0.0f64;
    // Stays "not_reached" unless node 1 actually finishes; each arm below names
    // itself, so a non-finite `root_bound` is never ambiguous downstream.
    let mut root_status: &'static str = "not_reached";
    let t_tree_start = Instant::now();

    // Global lower bound = min, over every region that leaves the tree WITHOUT being
    // subdivided (pruned / infeasible / feasible-leaf / width-exhausted), of a valid
    // lower bound for that region. Each contribution is a safe bound (`<=` the
    // region's true optimum), so the accumulated min is `<=` the true global optimum
    // — a rigorous lower bound. Branched regions contribute nothing (their children
    // do). Open frontier nodes carry their `pb` as a valid region lower bound; under
    // best-bound the heap top is exactly that frontier minimum.
    let mut global_lb_closed = f64::INFINITY;
    // #2212 (found by its smoke run): set when a region is closed WITHOUT a proof
    // that it is empty, i.e. with only its rigorous bound. With no incumbent at the
    // end, such a region may still hold feasible points, so the tree must not report
    // `Infeasible` (see the end of this function).
    let mut closed_unproven = false;
    // #2892: the child a plunge solves next. Filled only by the branching step that
    // ends an iteration and taken at the top of the next one, so it is always empty
    // while a node is processed and every "minimum over the frontier" below, which
    // reads `heap` and the node in hand, still sees every open region.
    let mut plunge_next: Option<QNode> = None;

    let tap = Tap::open();

    while let Some(QNode {
        pb: parent_bound,
        base,
        fix,
        br,
        sbr,
        basis: frontier_basis,
        parent: parent_id,
        cuts: inherited_cuts,
        side,
    }) = {
        let now = || Progress {
            nodes: node_count,
            open: heap.len() + usize::from(plunge_next.is_some()),
            bound: (heap.peek().into_iter().chain(&plunge_next))
                .fold(global_lb_closed, |b, q| b.min(q.pb))
                .max(fl.floor),
            best: incumbent,
        };
        if let Some(t) = tap.as_ref().filter(|_| now().open > 0) {
            t.step(At::IterStart, now(), None, &Nothing);
        }
        plunge_next.take().or_else(|| heap.pop())
    } {
        // The node ends here with this bound (#2610).
        macro_rules! ends {
            ($bound:expr) => {
                if let Some(r) = record.as_deref_mut() {
                    r.leaf(side, $bound, incumbent);
                }
            };
        }
        // A debugger hears where the search is with this node and what becomes of it (#2933).
        macro_rules! tell {
            ($at:expr, $bound:expr, $relaxed:expr, $fate:expr, $look:expr) => {
                if let Some(t) = &tap {
                    let fate: Option<RawFate> = $fate;
                    let in_hand = if fate.is_none() {
                        $bound
                    } else {
                        f64::INFINITY
                    };
                    let next = heap.peek().into_iter().chain(&plunge_next).map(|q| q.pb);
                    let bound = next.fold(global_lb_closed.min(in_hand), f64::min);
                    let now = Progress {
                        nodes: node_count,
                        open: heap.len() + usize::from(plunge_next.is_some()),
                        bound: bound.max(fl.floor),
                        best: incumbent,
                    };
                    let node = Raw {
                        id: node_count as u64,
                        parent: parent_id.map(|p| p as u64),
                        split: fix,
                        bound: $bound,
                        relaxed: $relaxed,
                        fate,
                    };
                    t.step($at, now, Some(node), &$look);
                }
            };
        }
        macro_rules! closed {
            ($fate:expr, $bound:expr, $relaxed:expr, $lo:expr, $hi:expr) => {
                tell!(
                    At::AfterProcess,
                    $bound,
                    $relaxed,
                    Some($fate),
                    Spot(spec, &$lo, &$hi, None)
                )
            };
        }
        // `region` knows the best value in the box: its only point's, or infinity. The
        // lifted columns of `incumbent_x` are then the box's lower corner, not the point's.
        // Only `solve_spatial_tree_recorded` has a `region`: its caller keeps the points
        // itself, and its LNS hook does not read them.
        macro_rules! decided {
            ($value:expr, $lo:expr) => {
                let value: f64 = $value;
                if incumbent.is_none_or(|inc| value < inc) && value.is_finite() {
                    incumbent = Some(value);
                    incumbent_x = $lo[..spec.n_cols].to_vec();
                }
                global_lb_closed = global_lb_closed.min(value);
                ends!(value);
            };
        }
        // The box is done with, and nothing is proven of it but its bound.
        macro_rules! enough {
            ($bound:expr, $relaxed:expr, $lo:expr, $hi:expr) => {
                global_lb_closed = global_lb_closed.min($bound);
                ends!($bound);
                closed_unproven = true;
                closed!(RawFate::Is(Fate::Narrow), $bound, $relaxed, $lo, $hi);
            };
        }
        // The search ends here and leaves this node and the others open.
        macro_rules! stops {
            () => {
                ends!(parent_bound);
                if let Some(r) = record.as_deref_mut() {
                    heap.iter().for_each(|q| r.leaf(q.side, q.pb, incumbent));
                }
            };
        }
        if crate::clock::over(deadline) && !extension_taken && incumbent.is_some() {
            // #917: reclaim the caller's withheld #844 reserve, once, and only while
            // this search already holds an incumbent — the one state in which that
            // fallback provably has nothing to contribute. Purely additive: with no
            // extension configured, or with no incumbent, the exit below is the
            // pre-#917 one.
            //
            // This is the kernel's own reclaim point. The Python node loops have one
            // (`_extend_budget_for_incumbent`) but this kernel is a single
            // uninterruptible call that never enters them, so before this a
            // kernel-routed solve forfeited the reserve outright: nvs17 at a 60 s
            // budget stopped at 39.4 s with its bound 4.4% short of its own incumbent.
            if let (Some(d), Some(ext)) = (deadline, config.incumbent_time_extension) {
                deadline = Some(d + ext);
                extension_taken = true;
                extension_s = ext.as_secs_f64();
            }
        }
        if crate::clock::over(deadline)
            && !bound_extension_taken
            && config.bound_time_extension.is_some()
        {
            // #933: the caller shortened this kernel's deadline by the reserve it
            // withholds for its root-relaxation fallback. If the global bound is
            // already finite, that fallback has nothing to contribute (the
            // kernel's frontier bound is at least as tight as any root bound), so
            // reclaim the slice — once — and keep searching. If the bound is
            // still -inf, fall through to the exit below with the reserve
            // unspent, so the caller can still prove a root bound inside the
            // original budget instead of reporting none at all.
            let frontier = heap.iter().map(|n| n.pb).fold(f64::INFINITY, f64::min);
            let gb = global_lb_closed.min(frontier).min(parent_bound);
            // Not with the box's own bound, which a root relaxation can beat.
            if gb.is_finite() && (node_count > 0 || of_record.is_finite()) {
                if let (Some(d), Some(ext)) = (deadline, config.bound_time_extension) {
                    deadline = Some(d + ext);
                    bound_extension_taken = true;
                    bound_extension_s = ext.as_secs_f64();
                }
            }
        }
        let mut stalled = false;
        if node_count > 0 && stall_time.is_some_and(|t| t_tree_start.elapsed() >= t) {
            stall_time = None;
            let frontier = heap.iter().map(|n| n.pb).fold(f64::INFINITY, f64::min);
            let gb = global_lb_closed.min(frontier).min(parent_bound);
            stalled = gb <= root_bound + 1e-9 * root_bound.abs().max(1.0);
        }
        let stopped = watch.as_mut().is_some_and(|w| {
            // The heap's first node has its smallest bound; a plunge searches others (#2925).
            let frontier = heap.peek().map_or(f64::INFINITY, |n| n.pb);
            w(&TreeProgress {
                node_count,
                open_nodes: heap.len() + 1,
                bound: (global_lb_closed.min(parent_bound).min(frontier))
                    .max(fl.floor.min(incumbent.unwrap_or(f64::INFINITY))),
                incumbent,
            })
        });
        if stopped || stalled || crate::clock::over(deadline) {
            // Global bound = min(closed regions, open frontier, this unprocessed
            // node). Every term is rigorous for its region, so the partial result
            // remains an honest certificate even though the gap is still open.
            let frontier = heap.iter().map(|n| n.pb).fold(f64::INFINITY, f64::min);
            let gb = global_lb_closed.min(frontier).min(parent_bound);
            contradicted |=
                incumbent.is_some_and(|v| rough != Some(v) && beats(v, gb.max(fl.floor)));
            stops!();
            return SpatialTreeResult {
                status: TreeStatus::TimeLimit,
                incumbent,
                incumbent_x,
                bound: gb,
                node_count,
                n_lp_solves,
                n_uncertified,
                n_undecided,
                n_obj_floor_prunes,
                n_obj_floor_tighter,
                incumbent_extension_s: extension_s,
                bound_extension_s,
                root_bound,
                root_time_s,
                root_status,
                n_primal_hook_calls,
                n_primal_hook_improvements,
                n_primal_hook_near_calls,
                n_lns_hook_calls,
                n_lns_hook_improvements,
                n_incumbent_value_calls,
                n_incumbent_value_raised,
                n_pseudocost_picks,
                n_spatial_score_picks,
                n_warm_starts,
                n_warm_shape_mismatch,
                n_node_pivots,
                node_lp_s,
                n_cut_forms: cut_forms.len(),
                n_cut_rounds,
                n_uni_rounds_undone,
                n_uni_cut_rounds,
                n_uni_cuts_added,
                n_minor_cuts_kept,
                n_mip_cuts_kept,
                uni_below_root: uni_below_root && !uni_atoms.is_empty(),
                n_cuts_added,
                n_int_probes,
                n_int_probe_improvements,
                n_prop_retries,
                n_prop_retry_decided,
                n_slack_retries,
                n_slack_retry_decided,
                frontier_capped,
                dual_proof: dp_stats(&dp_pool, &dp_counts),
                bound_contradicted: contradicted,
            };
        }
        // #2894: the caller's bounding procedure, on its own schedule.
        if let (Some(h), Some(wait)) = (fl.hook.as_mut(), fl.wait_s) {
            if node_count > 0 && fl.since.elapsed().as_secs_f64() >= wait {
                let frontier = heap.iter().map(|n| n.pb).fold(f64::INFINITY, f64::min);
                let gb = global_lb_closed.min(frontier).min(parent_bound);
                fl.n_calls += 1;
                let reply = h(incumbent, gb);
                // The floor holds against the incumbent it was computed with, so it
                // enters before the reply's point replaces that incumbent.
                if let Some(f) = reply.floor.filter(|f| !f.is_nan()) {
                    fl.floor = fl.floor.max(incumbent.map_or(f, |inc| f.min(inc)));
                }
                if let Some((v, xp)) = reply.point {
                    if v.is_finite() && incumbent.map(|inc| v < inc - 1e-12).unwrap_or(true) {
                        incumbent = Some(v);
                        incumbent_x = xp;
                    }
                }
                fl.wait_s = reply.next_after_s.filter(|w| *w >= 0.0);
                fl.since = Instant::now();
            }
        }
        // A point that a debugger offers, which the caller's hook checks on the model
        // before it says anything else (#2933).
        if tap.as_ref().is_some_and(Tap::is_offered) {
            if let Some((v, xp)) = hook.as_mut().and_then(|h| h(&[], incumbent)) {
                if v.is_finite() && incumbent.is_none_or(|inc| v < inc - 1e-12) {
                    incumbent = Some(v);
                    incumbent_x = xp;
                }
            }
        }
        // Fathom by the parent bound if the incumbent already dominates it. The
        // region's valid lower bound is `parent_bound`. At the root the box's part of it does
        // so only without a gap: within the tolerance the first LP mostly has a tighter bound
        // to report (MINLPLib ex8_2_1b, -979.17827 and not -979.1811).
        if let Some(inc) = incumbent {
            let known = match node_count == 0 && parent_bound < inc {
                true => of_record,
                false => parent_bound,
            };
            if gap_closed(known.max(fl.floor), inc, config) {
                contradicted |= whole == Some(inc)
                    && beats(inc, parent_bound)
                    && in_node_box(&incumbent_x, &base, fix);
                global_lb_closed = global_lb_closed.min(parent_bound);
                ends!(parent_bound);
                if let Some(t) = &tap {
                    t.drops(parent_id.map(|p| p as u64), fix, parent_bound);
                }
                continue;
            }
        }
        // #2092: the frontier memory budget ends the search the same way the node
        // budget does; `heap` holds every open node but this popped one.
        if heap.len() >= config.max_open_nodes {
            frontier_capped = true;
        }
        if node_count >= config.max_nodes || frontier_capped {
            // Global bound = min(closed regions, open frontier, this unpopped node).
            // Under best-bound the heap top is the frontier minimum, but take the full
            // min defensively.
            let frontier = heap.iter().map(|n| n.pb).fold(f64::INFINITY, f64::min);
            let gb = global_lb_closed.min(frontier).min(parent_bound);
            contradicted |=
                incumbent.is_some_and(|v| rough != Some(v) && beats(v, gb.max(fl.floor)));
            stops!();
            return SpatialTreeResult {
                status: TreeStatus::NodeLimit,
                incumbent,
                incumbent_x,
                bound: gb,
                node_count,
                n_lp_solves,
                n_uncertified,
                n_undecided,
                n_obj_floor_prunes,
                n_obj_floor_tighter,
                incumbent_extension_s: extension_s,
                bound_extension_s,
                root_bound,
                root_time_s,
                root_status,
                n_primal_hook_calls,
                n_primal_hook_improvements,
                n_primal_hook_near_calls,
                n_lns_hook_calls,
                n_lns_hook_improvements,
                n_incumbent_value_calls,
                n_incumbent_value_raised,
                n_pseudocost_picks,
                n_spatial_score_picks,
                n_warm_starts,
                n_warm_shape_mismatch,
                n_node_pivots,
                node_lp_s,
                n_cut_forms: cut_forms.len(),
                n_cut_rounds,
                n_uni_rounds_undone,
                n_uni_cut_rounds,
                n_uni_cuts_added,
                n_minor_cuts_kept,
                n_mip_cuts_kept,
                uni_below_root: uni_below_root && !uni_atoms.is_empty(),
                n_cuts_added,
                n_int_probes,
                n_int_probe_improvements,
                n_prop_retries,
                n_prop_retry_decided,
                n_slack_retries,
                n_slack_retry_decided,
                frontier_capped,
                dual_proof: dp_stats(&dp_pool, &dp_counts),
                bound_contradicted: contradicted,
            };
        }
        node_count += 1;

        // FBBT fixpoint propagation BEFORE the LP (C2, entry experiment GO
        // 2026-07-19): linear rows + products (extended division) + 1-D terms +
        // integer rounding + objective cutoff, zero LP solves. Tightens the box the
        // LP and the children see; a box proven empty under the cutoff is fathomed
        // with region lower bound `incumbent` (no feasible point beats it there),
        // or `+inf` when no cutoff was active (genuinely empty region).
        // Materialized only now, past the deadline exit and the parent-bound
        // fathom above: a node fathomed straight off the heap never copies its
        // box or its basis, and dropping its `Rc<NodeBox>` frees the sibling's
        // share early.
        let (mut lo, mut hi) = QNode::into_box(base, fix);
        tell!(
            At::AfterSelect,
            parent_bound,
            None,
            None,
            Spot(spec, &lo, &hi, None)
        );
        // One `Basis` allocation per evaluated node (the `u32` indices are
        // widened back), where the LP used to borrow the shared `Rc<Basis>`:
        // O(n + m), negligible next to the node LP it warm-starts.
        let parent_basis: Option<Basis> = frontier_basis.as_deref().map(FrontierBasis::unpack);
        // #1995: the box as the node was pushed, kept only under the retry flag.
        let mut pre_propagation = (config.undecided_unpropagated_retry && config.run_propagation)
            .then(|| (lo.clone(), hi.clone()));
        // #2142: the pre-propagation box and its cutoff, for an attached observer
        // only (instrumentation; nothing here reaches the search).
        let observed_pre =
            (observer.is_some() && config.run_propagation).then(|| (lo.clone(), hi.clone()));
        let observed_cutoff = incumbent;
        let inference_pre = br
            .filter(|_| use_inference)
            .map(|(col, up, _)| (col, up, lo.clone(), hi.clone()));
        let live = if !config.run_propagation {
            true
        } else if config.dual_proof_propagation && !dp_pool.rows.is_empty() {
            let mut pr = ProofRows::new(&dp_pool.rows);
            let live = propagate_spec_fixpoint_with_proofs(
                spec,
                &mut lo,
                &mut hi,
                incumbent,
                config.propagation_rounds,
                Some(&mut pr),
            );
            dp_counts.s.n_propagations += 1;
            dp_counts.s.n_tightenings += pr.n_tightenings;
            dp_counts.s.n_fathoms += usize::from(pr.fathomed);
            crate::profile::incr_by(
                crate::profile::Ctr::DualProofTightenings,
                pr.n_tightenings as u64,
            );
            if pr.fathomed {
                crate::profile::incr(crate::profile::Ctr::DualProofFathoms);
            }
            let hits = std::mem::take(&mut pr.hits);
            dp_pool.touch(&hits, node_count);
            live
        } else {
            propagate_spec_fixpoint(spec, &mut lo, &mut hi, incumbent, config.propagation_rounds)
        };
        if let Some((col, up, plo, phi)) = &inference_pre {
            let after = live.then_some((&lo[..], &hi[..]));
            inference.record(*col, *up, box_reduction((plo, phi), after));
        }
        if !live {
            contradicted |= incumbent.is_some_and(|inc| {
                whole == Some(inc) && beats(inc, parent_bound) && in_box(&incumbent_x, &lo, &hi)
            });
            let contrib = incumbent.unwrap_or(f64::INFINITY).max(parent_bound);
            global_lb_closed = global_lb_closed.min(contrib);
            ends!(contrib);
            if node_count == 1 {
                root_bound = contrib;
                root_time_s = t_tree_start.elapsed().as_secs_f64();
                root_status = "propagation_fathom";
            }
            closed!(RawFate::Is(Fate::Empty), contrib, None, lo, hi);
            continue;
        }

        // #1009: hand the node LP the tree's LIVE deadline (post-extension), not
        // `config.deadline` — an extension taken above must reach the LP too, or
        // the extra slice the tree just granted itself is spent on an LP that
        // still cannot be interrupted. See `node_lp_opts`.
        let mut node_opts = node_lp_opts(opts, deadline);
        // #2894: the root has no parent bound to fall back on, so its LP is not cut short.
        if node_count > 1 {
            node_opts.node_fallback_factor = super::spatial_kernel::kernel_node_fallback_factor();
        }
        let t_node = Instant::now();
        // #2649: the tolerance-robust Farkas verdict at the root, and at every node
        // (`farkas_robust_all_nodes_enabled`, see `solve_spatial_node_tol`).
        let tol_robust_here = node_count == 1 || farkas_robust_all_nodes_enabled();
        let mut node = solve_spatial_node_tol(
            spec,
            &lo,
            &hi,
            config.run_obbt,
            &node_opts,
            parent_basis.as_ref(),
            &inherited_cuts,
            config.node_lp_slack_retry,
            tol_robust_here,
        );
        if let Some(decided) = node.slack_retry {
            n_slack_retries += 1;
            n_slack_retry_decided += usize::from(decided);
        }
        // #1962: the separation loop. Every LP solved here is a relaxation of the
        // node region (each cut holds at every feasible point), so each one's safe
        // bound is valid and the node keeps the best of them; a round whose LP
        // decides nothing is dropped and the node keeps the last decided result.
        let rounds = if node_count == 1 {
            config.cut_rounds_root
        } else {
            config.cut_rounds_node
        };
        let rounds = if spec.norm_terms.is_empty() {
            rounds
        } else {
            rounds.max(config.norm_cut_rounds)
        };
        // The tangents run in the first `uni_rounds` rounds only: the convex
        // forms' and norms' rounds are their own budget, and a tangent round
        // count of 0 at a node means no tangents there.
        let uni_rounds = if uni_atoms.is_empty() {
            0
        } else if node_count == 1 {
            config.uni_cut_rounds_root
        } else if uni_below_root {
            config.uni_cut_rounds_node
        } else {
            0
        };
        let rounds = rounds.max(uni_rounds);
        let mut node_cuts: NodeCuts = inherited_cuts.clone();
        // #2896: the principal-minor cuts run at the root only, after the separators
        // below, which then run once more if any was kept; every child inherits the
        // binding ones. Run first, a slow minor loop took the others' time: on MINLPLib
        // watercontamination0202r the 20 s bound was -9.9e3 instead of -1.5e3.
        let passes = if node_count == 1 && config.minor_cut_rounds_root > 0 {
            2
        } else {
            1
        };
        let mut minor_rows: Vec<FixedRow> = Vec::new();
        for pass in 0..passes {
            if pass > 0 {
                let blocks = collect_minor_blocks(spec);
                let before = node_cuts.clone();
                node_cuts = minor_cut_loop(
                    spec,
                    (&lo, &hi),
                    config,
                    &node_opts,
                    &blocks,
                    &mut node,
                    before.clone(),
                    &mut n_lp_solves,
                    &mut n_node_pivots,
                    tol_robust_here,
                );
                minor_rows = node_cuts
                    .iter()
                    .filter(|r| !before.iter().any(|b| b == *r))
                    .cloned()
                    .collect();
                if minor_rows.is_empty() {
                    break;
                }
            }
            if rounds > 0
                && (!cut_forms.is_empty() || !spec.norm_terms.is_empty() || uni_rounds > 0)
            {
                let sep = separation_loop(
                    spec,
                    (&lo, &hi),
                    config,
                    &node_opts,
                    &cut_forms,
                    &uni_atoms[..],
                    uni_rounds,
                    rounds,
                    &mut node,
                    &node_cuts,
                    &mut n_lp_solves,
                    &mut n_node_pivots,
                    tol_robust_here,
                    incumbent,
                );
                node_cuts = sep.cuts;
                n_cut_rounds += sep.rounds;
                n_cuts_added += sep.added;
                n_uni_cut_rounds += sep.uni_rounds;
                n_uni_cuts_added += sep.uni_added;
                n_uni_rounds_undone += usize::from(sep.undone);
                // A separator that raised nothing at the root is not run in the tree
                // (measured on MINLPLib gsg_0001: 19 violated root tangents, root
                // bound unmoved; with them at every node the tree's bound at 3000
                // nodes was 2369.88 against 2375.74 without, at twice the node LP
                // time, and its 15 s certified solve timed out at 30 s).
                if node_count == 1 && uni_rounds > 0 {
                    uni_below_root = sep.uni_kept > 0 || (pass > 0 && uni_below_root);
                }
            }
        }
        // Counted after the second separation pass, which prunes rows that stopped
        // binding: what is left is what the children inherit.
        if !minor_rows.is_empty() {
            n_minor_cuts_kept = node_cuts
                .iter()
                .filter(|r| minor_rows.iter().any(|m| m == *r))
                .count();
        }
        if node_count == 1 && config.mip_cut_rounds_root > 0 {
            let before = node_cuts.len();
            let t_cuts = Instant::now();
            node_cuts = mip_cut_loop(
                spec,
                (&lo, &hi),
                config,
                &node_opts,
                &mut node,
                node_cuts,
                incumbent,
                &mut n_lp_solves,
                &mut n_mip_cut_pivots,
                tol_robust_here,
            );
            mip_cut_time = t_cuts.elapsed();
            n_node_pivots += n_mip_cut_pivots;
            n_mip_cuts_kept = node_cuts.len().saturating_sub(before);
        }
        // #1995: an undecided LP over a box propagation tightened is re-solved over
        // the pre-propagation box (see `SpatialTreeConfig::undecided_unpropagated_retry`
        // for why that box's verdict holds for this region). A decided re-solve
        // replaces the node -- box included, so the children split the box the LP
        // was solved over -- and the first attempt's work is still counted.
        if verdict_for(node.status) == NodeVerdict::Undecided {
            if let Some((plo, phi)) = pre_propagation.take().filter(|(l, h)| *l != lo || *h != hi) {
                n_prop_retries += 1;
                n_lp_solves += node.n_lp_solves;
                n_node_pivots += node.n_pivots;
                let retry = solve_spatial_node_tol(
                    spec,
                    &plo,
                    &phi,
                    config.run_obbt,
                    &node_opts,
                    parent_basis.as_ref(),
                    &inherited_cuts,
                    config.node_lp_slack_retry,
                    tol_robust_here,
                );
                if let Some(decided) = retry.slack_retry {
                    n_slack_retries += 1;
                    n_slack_retry_decided += usize::from(decided);
                }
                if verdict_for(retry.status) != NodeVerdict::Undecided {
                    n_prop_retry_decided += 1;
                    node = retry;
                    lo = plo;
                    hi = phi;
                    node_cuts = inherited_cuts.clone();
                    if node_count == 1 {
                        n_minor_cuts_kept = 0;
                        n_mip_cuts_kept = 0;
                    }
                } else {
                    n_lp_solves += retry.n_lp_solves;
                    n_node_pivots += retry.n_pivots;
                }
            }
        }
        let node_wall = t_node.elapsed();
        node_lp_s += node_wall.as_secs_f64();
        let node_time = match node_count {
            1 => node_wall.saturating_sub(mip_cut_time),
            _ => node_wall,
        };
        n_lp_solves += node.n_lp_solves;
        n_node_pivots += node.n_pivots;
        // Not in the times above, which the search goes by: a caller who writes nothing
        // leaves it as it is.
        if let Some(asking) = asking {
            node_cuts = caller_cut_loop(
                spec,
                (&lo, &hi),
                config,
                &node_opts,
                (asking, node_count, parent_bound),
                &mut node,
                node_cuts,
                (&mut n_lp_solves, &mut n_node_pivots),
                tol_robust_here,
            );
        }
        n_warm_starts += usize::from(node.warm_started);
        n_warm_shape_mismatch += usize::from(node.warm_shape_mismatch);
        if let Some(obs) = observer.as_mut() {
            obs(&NodeObservation {
                id: node_count,
                parent: parent_id,
                lo: &lo,
                hi: &hi,
                pre_lo: observed_pre.as_ref().map(|(l, _)| l.as_slice()),
                pre_hi: observed_pre.as_ref().map(|(_, h)| h.as_slice()),
                cutoff: observed_cutoff,
                start: parent_basis.as_ref(),
                result: &node,
            });
        }
        if node.status == LpStatus::Optimal && node.bound == f64::NEG_INFINITY {
            n_uncertified += 1;
        }

        let relaxed = tap.is_some().then(|| RawRelaxed {
            status: status_name(node.status),
            bound: node.bound,
            value: node.obj,
            iterations: node.n_pivots,
        });
        tell!(
            At::BeforeImport,
            node.bound.max(parent_bound),
            relaxed,
            None,
            Spot(spec, &lo, &hi, Some(&node))
        );

        // #1869 (c): the separable objective floor over this node's final box. It
        // bounds the TRUE objective on every feasible point of the region, so it is
        // a valid region bound whatever the LP decided; on an open box it is the only
        // bound an `Unbounded` LP leaves.
        let obj_floor = spec
            .obj_floor
            .as_ref()
            .map_or(f64::NEG_INFINITY, |f| f.bound(&lo, &hi));
        let verdict = verdict_for(node.status);
        if verdict != NodeVerdict::Bound {
            // Certified-infeasible node: empty region, contributes +inf (nothing).
            if verdict == NodeVerdict::EmptyRegion {
                // #2142: learn a dual-proof row from the verified Farkas ray.
                if config.dual_proof_propagation {
                    dp_counts.s.n_rays += 1;
                    crate::profile::incr(crate::profile::Ctr::DualProofRays);
                    // The node LP's own ray first; when the envelope rows carried
                    // the infeasibility, the global-rows feasibility LP on the same
                    // box (pilot, seed 0 at 20k nodes: 1.889 ray-only vs 2.788 with
                    // this fallback; performance-plan §112).
                    // #2686: only the global cuts may enter a tree-global row; a
                    // univariate tangent separated on this node's (or an
                    // ancestor's) box can fail in a sibling.
                    let (got, solved) = proof_with_global_lp(
                        spec,
                        &node_cuts.rows,
                        &node_cuts.local,
                        &node.dual,
                        &lo,
                        &hi,
                        &node_opts,
                    );
                    n_lp_solves += usize::from(solved);
                    dp_counts.s.n_global_lps += usize::from(solved);
                    if solved {
                        crate::profile::incr(crate::profile::Ctr::DualProofGlobalLps);
                    }
                    match got {
                        Ok(row) => match dp_pool.insert(row, node_count) {
                            PoolInsert::Added => {
                                dp_counts.s.n_learned += 1;
                                crate::profile::incr(crate::profile::Ctr::DualProofLearned);
                            }
                            PoolInsert::Tightened => dp_counts.s.n_tightened_rhs += 1,
                            PoolInsert::Duplicate => dp_counts.s.n_duplicates += 1,
                        },
                        Err(ProofReject::NoGlobalSupport) => dp_counts.s.n_reject_no_support += 1,
                        Err(ProofReject::Unbounded) => dp_counts.s.n_reject_unbounded += 1,
                        Err(ProofReject::NotViolated) => dp_counts.s.n_reject_not_violated += 1,
                        Err(ProofReject::TooDense) => dp_counts.s.n_reject_too_dense += 1,
                    }
                }
                if node_count == 1 {
                    root_bound = f64::INFINITY;
                    root_time_s = t_tree_start.elapsed().as_secs_f64();
                    root_status = "infeasible";
                }
                ends!(f64::INFINITY);
                closed!(
                    RawFate::Is(Fate::Infeasible),
                    f64::INFINITY,
                    relaxed,
                    lo,
                    hi
                );
                continue;
            }
            // #927: every OTHER non-Optimal status (`Numerical`, `IterLimit`,
            // `Unbounded`) is the LP *failing to decide*, NOT a proof that the
            // region is empty — and the simplex contract is explicit that an
            // unproven verdict may "force a fallback, never an unsound fathom".
            // Treating them as empty is a false emptiness proof: on ex1252 under
            // `DISCOPT_INTEGER_MULTILINEAR_REFORM` + `DISCOPT_MULTILINEAR_COUPLING_RLT`
            // the reformulation lifts x^3 of a variable near 2950, so the envelope
            // rows carry magnitudes near 1e11 and the node LP on a tight box came
            // back `Numerical`. The region it covered held the true optimum
            // (128893.74); fathoming it produced a certified `optimal` at
            // 216826.52 — a false certificate.
            //
            // An undecided LP is a reason to BRANCH, not to prune: the children
            // are better conditioned (narrower boxes → smaller envelope
            // coefficients) and each carries `parent_bound`, which is a valid lower
            // bound for this region because the parent's region contains it. When
            // no branchable column is left, the region closes with that same honest
            // bound rather than with `+inf`.
            n_undecided += 1;
            // #1869 (c): an undecided node keeps the better of its inherited bound
            // and the objective floor, and is fathomed when that closes the gap.
            let parent_bound = if obj_floor > parent_bound {
                n_obj_floor_tighter += 1;
                obj_floor
            } else {
                parent_bound
            };
            if let Some(inc) = incumbent {
                if gap_closed(parent_bound.max(fl.floor), inc, config) {
                    n_obj_floor_prunes += usize::from(obj_floor == parent_bound);
                    global_lb_closed = global_lb_closed.min(parent_bound);
                    ends!(parent_bound);
                    if node_count == 1 {
                        root_bound = parent_bound;
                        root_time_s = t_tree_start.elapsed().as_secs_f64();
                        root_status = "bounded";
                    }
                    closed!(RawFate::Is(Fate::Bounded), parent_bound, relaxed, lo, hi);
                    continue;
                }
            }
            // The caller's search for a first point needs no LP: without this a model whose
            // LPs are all unbounded never got one (MINLPLib hhfair, 763 nodes).
            if config.hook_fractional_points
                && incumbent.is_none()
                && node_count.is_power_of_two()
                && !crate::clock::over(deadline)
            {
                if let Some(h) = hook.as_mut() {
                    n_primal_hook_calls += 1;
                    // `LP_INF` stands for an open end in the kernel's boxes.
                    let open = |v: &[f64]| -> Vec<f64> {
                        let end = |&v: &f64| match v.abs() >= LP_INF {
                            true => v.signum() * f64::INFINITY,
                            false => v,
                        };
                        v[..spec.n_cols].iter().map(end).collect()
                    };
                    let found = h(&box_centre(&open(&lo), &open(&hi)), None);
                    if let Some((v, xp)) = found.filter(|(v, _)| v.is_finite()) {
                        incumbent = Some(v);
                        incumbent_x = xp;
                        n_primal_hook_improvements += 1;
                    }
                }
            }
            // #2610: a row that the box misses by less than the LP can certify (3e-5 on a
            // row of 65536) leaves every child undecided too. Empty in outward rounding,
            // the region holds no point.
            if fixed_box_is_empty(spec, &lo, &hi, config.int_tol) {
                if node_count == 1 {
                    root_bound = f64::INFINITY;
                    root_time_s = t_tree_start.elapsed().as_secs_f64();
                    root_status = "infeasible";
                }
                ends!(f64::INFINITY);
                closed!(RawFate::Is(Fate::Empty), f64::INFINITY, relaxed, lo, hi);
                continue;
            }
            let known_of = region.as_mut().and_then(|f| f(&lo, &hi, parent_bound));
            if let Some(Known::Enough) = known_of {
                enough!(parent_bound, relaxed, lo, hi);
                continue;
            }
            if let Some(Known::Value(v)) = known_of {
                if node_count == 1 {
                    root_bound = v;
                    root_time_s = t_tree_start.elapsed().as_secs_f64();
                    root_status = if v.is_finite() {
                        "bounded"
                    } else {
                        "infeasible"
                    };
                }
                decided!(v, lo);
                closed!(known(v), v, relaxed, lo, hi);
                continue;
            }
            // #2773: every integer column fixed, so the integer split is spent and
            // only the continuous columns are left to split. Ask the caller for an
            // exact emptiness proof of the box first (see `solve_spatial_tree_proved`).
            if let Some(f) = box_proof.as_mut() {
                let ints_fixed = (0..spec.n_orig).all(|j| !spec.integrality[j] || lo[j] == hi[j]);
                if ints_fixed {
                    crate::profile::incr(crate::profile::Ctr::SpatialBoxProofCalls);
                    if f(&lo[..spec.n_cols], &hi[..spec.n_cols]) {
                        crate::profile::incr(crate::profile::Ctr::SpatialBoxProofEmpty);
                        if node_count == 1 {
                            root_bound = f64::INFINITY;
                            root_time_s = t_tree_start.elapsed().as_secs_f64();
                            root_status = "infeasible";
                        }
                        ends!(f64::INFINITY);
                        closed!(RawFate::Is(Fate::Empty), f64::INFINITY, relaxed, lo, hi);
                        continue;
                    }
                }
            }
            if node_count == 1 {
                root_bound = parent_bound;
                root_time_s = t_tree_start.elapsed().as_secs_f64();
                root_status = "undecided";
            }
            let before = record.as_deref_mut().map(Record::take_waiting);
            if let Some(leaves) = before.filter(|l| !l.is_empty()) {
                let r = record.as_deref_mut().expect("it held the leaves");
                push_leaves(
                    &mut heap,
                    r,
                    leaves,
                    (&lo, &hi),
                    parent_bound,
                    incumbent,
                    frontier_basis.clone(),
                    inherited_cuts.clone(),
                );
                closed!(RawFate::Is(Fate::Resumed), parent_bound, relaxed, lo, hi);
                continue;
            }
            let split = widest_original_col(spec, &lo, &hi, &root_w, config.min_box_width);
            match split {
                Some(j) => {
                    let (l, h) = sides(lo[j], hi[j], config.no_side);
                    let at = pole_inside(spec, j, lo[j], hi[j]).unwrap_or_else(|| {
                        clamp_interior(0.5 * (l + h), lo[j], hi[j], config.no_side)
                    });
                    // An undecided LP has no optimal basis of its own, so the
                    // children inherit the one THIS node was started from (its
                    // nearest solved ancestor's). Handing down nothing made the
                    // whole subtree cold, and cold solves are what fail: on
                    // MINLPLib `hybriddynamic_var` 85% of cold node LPs end
                    // `Numerical` against 1% of warm ones, so one undecided node
                    // turned its subtree undecided (#1935). The children's boxes
                    // lie inside that ancestor's, so the basis fits their LP; it
                    // is a start only, never a verdict. `None` with the flag off.
                    push_children(
                        &mut heap,
                        &lo,
                        &hi,
                        j,
                        at,
                        parent_bound,
                        spec.integrality[j],
                        None,
                        frontier_basis.clone(),
                        Some(node_count),
                        inherited_cuts.clone(),
                        None,
                        None,
                        record.as_deref_mut().map(|r| (r, side, incumbent)),
                    );
                    closed!(RawFate::Branched(j, at), parent_bound, relaxed, lo, hi);
                }
                None => {
                    enough!(parent_bound, relaxed, lo, hi);
                }
            }
            continue;
        }
        // Rigorous safe lower bound for this region, inheriting the parent's bound as
        // a floor: `parent_bound` is a valid lower bound for the parent region, which
        // CONTAINS this child, so the child's region optimum is `>= parent_bound`.
        // Taking the max keeps the bound finite and monotone when the node's own safe
        // bound is looser or uncertifiable (`-inf` — e.g. non-finite duals from an
        // ill-conditioned McCormick LP on tanksize), which would otherwise poison the
        // global lower bound. Sound: `max(safe, parent)` is still `<=` the true region
        // optimum since both terms are.
        let bound = node.bound.max(parent_bound);
        // #1869 (c): the objective floor is a valid region bound too.
        let bound = if obj_floor > bound {
            n_obj_floor_tighter += 1;
            obj_floor
        } else {
            bound
        };
        #[cfg(test)]
        let bound = wrong_bound::apply(node_count, bound, incumbent);
        if let Some((col, up, dist)) = br {
            if node.bound.is_finite() && parent_bound.is_finite() && dist > 0.0 {
                let gain = (node.bound - parent_bound).max(0.0) / dist;
                if spec.integrality[col] {
                    let d = usize::from(up);
                    pc_sum[d][col] += gain;
                    pc_cnt[d][col] += 1;
                } else {
                    zero_gain[col].0 += gain;
                    zero_gain[col].1 += 1;
                }
            }
        }
        if let Some((col, up, dist)) = sbr {
            if node.bound.is_finite() && parent_bound.is_finite() && dist > 0.0 {
                let d = usize::from(up);
                spc_sum[d][col] += (node.bound - parent_bound).max(0.0) / dist;
                spc_cnt[d][col] += 1;
            }
        }
        // #1236: node 1 IS the root region, and `bound` is the rigorous lower bound
        // just proven for it — the same value that reaches `global_lb_closed` or the
        // children's `pb`. Recorded here (and at the three other arms node 1 can
        // leave by) so the caller can tell a loose root relaxation from a tight one,
        // which the final `bound` alone cannot say.
        if node_count == 1 {
            root_bound = bound;
            root_time_s = t_tree_start.elapsed().as_secs_f64();
            root_status = "bounded";
        }
        // Fathom by bound vs incumbent. The region's valid lower bound is `bound`.
        if let Some(inc) = incumbent {
            if gap_closed(bound.max(fl.floor), inc, config) {
                contradicted |=
                    whole == Some(inc) && beats(inc, bound) && in_box(&incumbent_x, &lo, &hi);
                n_obj_floor_prunes += usize::from(obj_floor == bound && node.bound < bound);
                global_lb_closed = global_lb_closed.min(bound);
                ends!(bound);
                closed!(RawFate::Is(Fate::Bounded), bound, relaxed, lo, hi);
                continue;
            }
        }

        // Apply OBBT-tightened bounds to the box (tighten-only, sound).
        if config.run_obbt {
            for (k, &cand) in spec.obbt_candidates.iter().enumerate() {
                if k < node.tightened.len() {
                    let (glo, ghi) = node.tightened[k];
                    lo[cand] = lo[cand].max(glo);
                    hi[cand] = hi[cand].min(ghi);
                }
            }
            // #1917: an OBBT edge is a safe LP bound, so over a non-empty node LP it
            // can cross the node edge only by round-off; widen that outward. A
            // crossing beyond the tolerance proves the node LP empty: fathom it, with
            // the node's own safe LP bound as its region bound (never above +inf).
            if !order_crossed_box(&mut lo, &mut hi) {
                global_lb_closed = global_lb_closed.min(node.bound.max(parent_bound));
                ends!(node.bound.max(parent_bound));
                closed!(RawFate::Is(Fate::Infeasible), bound, relaxed, lo, hi);
                continue;
            }
        }

        let x = &node.x;

        // --- Feasibility test (sufficient condition for a valid incumbent) --- //
        // (a) integer candidates integral.
        let mut int_ok = true;
        let mut frac_int: Option<usize> = None;
        for (j, &is_int) in spec.integrality.iter().enumerate().take(spec.n_cols) {
            if is_int && (x[j] - x[j].round()).abs() > config.int_tol {
                int_ok = false;
                frac_int = Some(j);
                break;
            }
        }
        let search_time = || t_tree_start.elapsed().saturating_sub(mip_cut_time);
        // Strong branching amortises only over a long tree: see
        // `strong_branching_affordable`. Under `clock::determine` it is affordable in
        // every tree, the short ones a search runs near its best point included, whose
        // configs do not set `deterministic` (#2610: a clock 40x as slow changed
        // tspn08's objective in its last bits through such a tree).
        let affordable = || {
            config.deterministic
                || crate::clock::is_deterministic()
                || deadline.is_none_or(|d| {
                    strong_branching_affordable(
                        search_time(),
                        node_count,
                        node_time,
                        d.saturating_duration_since(Instant::now()),
                    )
                })
        };
        // `n_node_pivots` counts the cut loop's pivots too (added at node 1).
        let tree_pivots = n_node_pivots.saturating_sub(n_mip_cut_pivots);
        let strong_branch_iter = (2 * tree_pivots / node_count.max(1))
            .clamp(STRONG_BRANCH_MIN_ITER, STRONG_BRANCH_MAX_ITER);
        if config.pseudocost_branching && frac_int.is_some() {
            if use_inference {
                inference_init(
                    spec,
                    x,
                    (&lo, &hi),
                    incumbent,
                    config,
                    &node_opts,
                    &mut inference,
                );
            }
            if config.pseudocost_reliability > 0 && bound.is_finite() && affordable() {
                #[cfg(test)]
                strong_branch_probe::record(tree_pivots, search_time(), node_time);
                let warm = config.strong_branch_warm.then(|| StrongBranchStart {
                    basis: &node.basis,
                    max_iter: strong_branch_iter,
                    undecided: &mut sb_undecided,
                });
                n_lp_solves += strong_branch_init(
                    spec,
                    x,
                    (&lo, &hi),
                    bound,
                    incumbent,
                    config,
                    &node_opts,
                    (&mut pc_sum, &mut pc_cnt),
                    &inference,
                    warm,
                    &node_cuts,
                );
            }
            let gap = incumbent.map(|inc| (inc - bound).max(0.0));
            frac_int = pseudocost_ranking(spec, x, config, (&pc_sum, &pc_cnt), &inference, gap)
                .first()
                .copied();
            n_pseudocost_picks += 1;
        }
        // (b) every lifted term McCormick-tight — fixed-width EnvTerms and the
        //     affine-form product (BlfTerm) terms alike.
        let width = |c: usize| hi[c] - lo[c];
        // #1619 D-11: the widths and gaps the branch CHOICE compares. Scale-free,
        // both are relative to the column's root width; otherwise absolute.
        let choice_width = |c: usize| {
            if config.scale_free_branching {
                width(c) / root_w[c]
            } else {
                width(c)
            }
        };
        let choice_gap = |gap: f64, aux: usize| {
            if config.scale_free_branching {
                gap / root_w[aux]
            } else {
                gap
            }
        };
        // `worst_gap` (absolute) decides McCormick-tightness; `worst_score` picks
        // the term to branch. They coincide unless `scale_free_branching`.
        let mut worst_gap = 0.0f64;
        let mut worst_score = 0.0f64;
        // A held `UniTerm` (`uni_branch_gap`) outranks every term that is not.
        let mut worst_held = false;
        let mut branch_col: Option<usize> = None;
        // The gap of the product of a complementarity row says nothing the row does not:
        // at `x_i = 1e-9` and `x_j = 1e5` it is 1e-4, and no split of `x_j` would help.
        let of_a_pair = |w: usize| held_by_pair.get(w).is_some_and(|k| k.is_some());
        for t in &spec.terms {
            if of_a_pair(t.aux_col()) {
                continue;
            }
            let (gap, col) = term_gap_and_branch_col(t, x, &choice_width);
            worst_gap = worst_gap.max(gap);
            let score = choice_gap(gap, t.aux_col());
            if score > worst_score {
                worst_score = score;
                branch_col = Some(col);
            }
        }
        for t in &spec.blf_terms {
            if of_a_pair(t.w) {
                continue;
            }
            let a_val = t.a_const + dot_form(&t.a_cols, &t.a_coeffs, x);
            let b_val = t.b_const + dot_form(&t.b_cols, &t.b_coeffs, x);
            let gap = (x[t.w] - a_val * b_val).abs();
            worst_gap = worst_gap.max(gap);
            let score = choice_gap(gap, t.w);
            if score > worst_score {
                worst_score = score;
                // Spatial-branch the widest operand column across A ∪ B.
                let mut best = None;
                let mut best_w = -1.0f64;
                for &c in t.a_cols.iter().chain(t.b_cols.iter()) {
                    let cw = choice_width(c);
                    if cw > best_w {
                        best_w = cw;
                        best = Some(c);
                    }
                }
                branch_col = best;
            }
        }
        // #2421: univariate atoms of an affine form -- branch the widest base column.
        for t in &spec.uni_terms {
            let (gap, held) = uni_branch_gap(t, x, &lo, &hi, config.mccormick_tol);
            worst_gap = worst_gap.max(gap);
            let score = choice_gap(gap, t.w);
            if (held && !worst_held) || (held == worst_held && score > worst_score) {
                worst_score = score;
                worst_held = held;
                let mut best = None;
                let mut best_w = -1.0f64;
                for &c in &t.cols {
                    let cw = choice_width(c);
                    if cw > best_w {
                        best_w = cw;
                        best = Some(c);
                    }
                }
                branch_col = best;
            }
        }
        let pair = pair_pick(spec, x, &hi, &zero_gain, config.mccormick_tol);
        let missed_pair = pair.filter(|p| p.1 > config.mccormick_tol);
        let terms_tight = worst_gap <= config.mccormick_tol && missed_pair.is_none();

        let mut accepted_lp_point = false;
        // #1938: the caller's pricer rejected this point (see below).
        let mut rejected_lp_point = false;
        if int_ok && terms_tight {
            // Feasible point: accept if it improves the incumbent. The objective is
            // linear over the (now-tight) lifted columns, so `cᵀx` is the objective
            // at this point up to the terms' composed slack; the caller's
            // `value_fn` prices that slack in (#1656, see [`IncumbentValueFn`]).
            let lp_obj = dot(&spec.c, x);
            if incumbent.map(|inc| lp_obj < inc - 1e-12).unwrap_or(true) {
                let priced = match value_fn.as_mut() {
                    None => Some(lp_obj),
                    Some(f) => {
                        n_incumbent_value_calls += 1;
                        match f(x, lp_obj) {
                            // NaN fails `is_finite` and rejects the point.
                            IncumbentPrice::Value(v) if v.is_finite() => {
                                if v > lp_obj {
                                    n_incumbent_value_raised += 1;
                                }
                                Some(v.max(lp_obj))
                            }
                            IncumbentPrice::Value(_) | IncumbentPrice::Reject => None,
                            IncumbentPrice::Decline => {
                                let frontier =
                                    heap.iter().map(|n| n.pb).fold(f64::INFINITY, f64::min);
                                let gb = global_lb_closed.min(frontier).min(bound);
                                contradicted |= incumbent.is_some_and(|v| {
                                    rough != Some(v) && beats(v, gb.max(fl.floor))
                                });
                                stops!();
                                return SpatialTreeResult {
                                    status: TreeStatus::Declined,
                                    incumbent,
                                    incumbent_x,
                                    bound: gb,
                                    node_count,
                                    n_lp_solves,
                                    n_uncertified,
                                    n_undecided,
                                    n_obj_floor_prunes,
                                    n_obj_floor_tighter,
                                    incumbent_extension_s: extension_s,
                                    bound_extension_s,
                                    root_bound,
                                    root_time_s,
                                    root_status,
                                    n_primal_hook_calls,
                                    n_primal_hook_improvements,
                                    n_primal_hook_near_calls,
                                    n_lns_hook_calls,
                                    n_lns_hook_improvements,
                                    n_incumbent_value_calls,
                                    n_incumbent_value_raised,
                                    n_pseudocost_picks,
                                    n_spatial_score_picks,
                                    n_warm_starts,
                                    n_warm_shape_mismatch,
                                    n_node_pivots,
                                    node_lp_s,
                                    n_cut_forms: cut_forms.len(),
                                    n_cut_rounds,
                                    n_uni_rounds_undone,
                                    n_uni_cut_rounds,
                                    n_uni_cuts_added,
                                    n_minor_cuts_kept,
                                    n_mip_cuts_kept,
                                    uni_below_root: uni_below_root && !uni_atoms.is_empty(),
                                    n_cuts_added,
                                    n_int_probes,
                                    n_int_probe_improvements,
                                    n_prop_retries,
                                    n_prop_retry_decided,
                                    n_slack_retries,
                                    n_slack_retry_decided,
                                    frontier_capped,
                                    dual_proof: dp_stats(&dp_pool, &dp_counts),
                                    bound_contradicted: contradicted,
                                };
                            }
                        }
                    }
                };
                rejected_lp_point = priced.is_none();
                if let Some(obj) = priced {
                    if incumbent.map(|inc| obj < inc - 1e-12).unwrap_or(true) {
                        incumbent = Some(obj);
                        incumbent_x = x[..spec.n_cols].to_vec();
                        accepted_lp_point = true;
                        if value_fn.is_some() {
                            whole = Some(obj);
                            contradicted |= beats(obj, bound);
                        } else {
                            rough = Some(obj);
                        }
                    }
                }
            }
        }
        // #2610: a term worth more than the LP's infinity (`x^6` near `x = 5000`) has a
        // column that stops short of it, so no point of the node is ever tight, and the
        // search split boxes to its limit around an optimum it had at its root. The
        // caller judges points against the model itself, and is asked about this one.
        if int_ok && !terms_tight && config.hook_fractional_points && past_the_lp(spec, x) {
            if let Some(f) = value_fn.as_mut() {
                n_incumbent_value_calls += 1;
                if let IncumbentPrice::Value(v) = f(x, dot(&spec.c, x)) {
                    if v.is_finite() && incumbent.is_none_or(|inc| v < inc - 1e-12) {
                        incumbent = Some(v);
                        incumbent_x = x[..spec.n_cols].to_vec();
                        accepted_lp_point = true;
                    }
                }
            }
        }
        // #1962: the integral-point probe. The LP point is integral but some lifted
        // term is not tight, so it cannot be accepted; fix every integer original
        // column at its LP value and re-solve over that sub-box (once per integer
        // assignment). When every term reads only integer columns the fixed box pins
        // them all, so the probe's LP point is McCormick-tight and is judged by the
        // SAME acceptance test and pricing as any LP point. Primal only: nothing it
        // does reaches a bound, and a probe that does not decide is ignored.
        if config.int_fix_probe
            && int_ok
            && !terms_tight
            && !accepted_lp_point
            && !rejected_lp_point
            && spec.integrality[..spec.n_orig].iter().any(|&b| b)
        {
            let key: Vec<i64> = (0..spec.n_orig)
                .filter(|&j| spec.integrality[j])
                .map(|j| x[j].round() as i64)
                .collect();
            if int_probed.insert(key) {
                n_int_probes += 1;
                let mut l2 = lo.clone();
                let mut h2 = hi.clone();
                for j in 0..spec.n_orig {
                    if spec.integrality[j] {
                        let v = clamp_ordered(x[j].round(), lo[j], hi[j]);
                        l2[j] = v;
                        h2[j] = v;
                    }
                }
                let live = !config.run_propagation
                    || propagate_spec_fixpoint(
                        spec,
                        &mut l2,
                        &mut h2,
                        incumbent,
                        config.propagation_rounds,
                    );
                if live {
                    let probe = solve_spatial_node_with_cuts(
                        spec,
                        &l2,
                        &h2,
                        false,
                        &node_opts,
                        None,
                        &node_cuts,
                        config.node_lp_slack_retry,
                    );
                    n_lp_solves += probe.n_lp_solves;
                    let px = &probe.x;
                    let tight = probe.status == LpStatus::Optimal
                        && (0..spec.n_cols).all(|j| {
                            !spec.integrality[j] || (px[j] - px[j].round()).abs() <= config.int_tol
                        })
                        && max_term_gap(spec, px) <= config.mccormick_tol;
                    if tight {
                        let lp_obj = dot(&spec.c, px);
                        if incumbent.map(|inc| lp_obj < inc - 1e-12).unwrap_or(true) {
                            // A `Decline` is left to the main path to act on: the
                            // probe only ever declines to accept.
                            let priced = match value_fn.as_mut() {
                                None => Some(lp_obj),
                                Some(f) => {
                                    n_incumbent_value_calls += 1;
                                    match f(px, lp_obj) {
                                        IncumbentPrice::Value(v) if v.is_finite() => {
                                            if v > lp_obj {
                                                n_incumbent_value_raised += 1;
                                            }
                                            Some(v.max(lp_obj))
                                        }
                                        _ => None,
                                    }
                                }
                            };
                            if let Some(obj) = priced {
                                if incumbent.map(|inc| obj < inc - 1e-12).unwrap_or(true) {
                                    incumbent = Some(obj);
                                    incumbent_x = px[..spec.n_cols].to_vec();
                                    accepted_lp_point = true;
                                    if value_fn.is_some() {
                                        whole = Some(obj);
                                        contradicted |= beats(obj, bound);
                                    } else {
                                        rough = Some(obj);
                                    }
                                    n_int_probe_improvements += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        // #1522: the caller's local primal step, from this node's LP point. Adopted
        // only on strict improvement; the caller has verified the point.
        if let Some(h) = hook.as_mut() {
            // #1990: on a model with integer columns, a scheduled call waits for an
            // LP point integral on every integer column whose assignment has not
            // been tried (see `hook_integral_points_enabled`).
            if node_count.is_power_of_two() {
                hook_armed = true;
            }
            let due = node_count.is_power_of_two();
            let scheduled = if hook_has_int && hook_integral_points_enabled() {
                (due && config.hook_fractional_points)
                    || hook_armed
                        && (0..spec.n_orig).all(|j| {
                            !spec.integrality[j] || (x[j] - x[j].round()).abs() <= config.int_tol
                        })
                        && hook_tried.insert(
                            (0..spec.n_orig)
                                .filter(|&j| spec.integrality[j])
                                .map(|j| x[j].round() as i64)
                                .collect::<Vec<i64>>(),
                        )
            } else {
                node_count.is_power_of_two()
            };
            if scheduled && !(due && config.hook_fractional_points) {
                hook_armed = false;
            }
            // #2894: a nearly feasible point that beats the incumbent.
            let near = !(accepted_lp_point || scheduled)
                && config.hook_near_tol > 0.0
                && node_count >= near_next
                && int_ok
                && incumbent
                    .map(|inc| dot(&spec.c, x) < inc - 1e-4 * inc.abs().max(1.0))
                    .unwrap_or(true)
                && max_rel_term_gap(spec, x) <= config.hook_near_tol;
            if near {
                n_primal_hook_near_calls += 1;
            }
            let improvements_before = n_primal_hook_improvements;
            if accepted_lp_point || scheduled || near {
                n_primal_hook_calls += 1;
                if let Some((v, xp)) = h(x, incumbent) {
                    if v.is_finite() && incumbent.map(|inc| v < inc - 1e-12).unwrap_or(true) {
                        incumbent = Some(v);
                        incumbent_x = xp;
                        n_primal_hook_improvements += 1;
                    }
                }
            }
            if n_primal_hook_improvements > improvements_before {
                near_wait = 1;
                near_next = 0;
            } else if near {
                near_next = node_count.saturating_add(near_wait);
                near_wait = near_wait.saturating_mul(2);
            }
        }
        // #2441 item 7: the caller's LNS heuristics, on SCIP's node-count schedule
        // (every `lns_hook_every` nodes once an incumbent exists), plus node 1 so
        // the caller sees the root LP point.
        if config.lns_hook_every > 0
            && (node_count == 1
                || (node_count.is_multiple_of(config.lns_hook_every) && incumbent.is_some()))
        {
            if let Some(h) = lns_hook.as_mut() {
                n_lns_hook_calls += 1;
                let call = LnsHookCall {
                    node_count,
                    x,
                    incumbent,
                    incumbent_x: &incumbent_x,
                    global_bound: &|| {
                        global_lb_closed
                            .min(heap.iter().map(|n| n.pb).fold(f64::INFINITY, f64::min))
                            .min(parent_bound)
                    },
                };
                if let Some((v, xp)) = h(&call) {
                    if v.is_finite() && incumbent.map(|inc| v < inc - 1e-12).unwrap_or(true) {
                        incumbent = Some(v);
                        incumbent_x = xp;
                        n_lns_hook_improvements += 1;
                    }
                }
            }
        }
        // CLOSE the region ONLY when its rigorous bound certifies that no point in
        // it beats the incumbent by more than the gap. A feasible point does NOT
        // prove the region optimal — with a loose bound the region may hold BETTER
        // points, so it must be branched further (closing here would be a premature
        // fathom → a false certificate). The incumbent can only have changed since
        // the bound-vs-incumbent fathom above through the two updates just made, so
        // with no hook this fires exactly where it did when it sat inside the
        // feasible branch.
        if let Some(inc_now) = incumbent {
            if gap_closed(bound.max(fl.floor), inc_now, config) {
                global_lb_closed = global_lb_closed.min(bound);
                ends!(bound);
                let fate = match accepted_lp_point {
                    true => Fate::Solved,
                    false => Fate::Bounded,
                };
                closed!(RawFate::Is(fate), bound, relaxed, lo, hi);
                continue;
            }
        }
        // #2610: the leaves of the search before stand in for the root's children, with
        // the root's cuts and basis, as those would have them.
        let before = record.as_deref_mut().map(Record::take_waiting);
        if let Some(leaves) = before.filter(|l| !l.is_empty()) {
            let (cuts, basis) = binding_cuts(
                spec.n_cols,
                &node_cuts,
                node.basis,
                config.warm_start_children,
            );
            push_leaves(
                &mut heap,
                record.as_deref_mut().expect("it held the leaves"),
                leaves,
                (&lo, &hi),
                bound,
                incumbent,
                basis.map(|b| Rc::new(FrontierBasis::pack(&b))),
                cuts,
            );
            closed!(RawFate::Is(Fate::Resumed), bound, relaxed, lo, hi);
            continue;
        }
        // fall through to branching (branch_col may be None: all terms tight — the
        // widest-column fallback below picks the split).

        // --- Branch --- //
        // Prefer closing an integer infeasibility; else spatial-branch the worst
        // McCormick gap; else (all terms tight but the bound uncertified) the widest
        // root-relative original column. A region with no branchable column left is
        // closed with its honest rigorous `bound` (surfaced as `Exhausted` if that
        // leaves the gap open — never silently upgraded to `Optimal`).
        let fallback = || -> Option<(usize, f64)> {
            widest_original_col(spec, &lo, &hi, &root_w, config.min_box_width)
                .map(|j| (j, fallback_split_point(spec, j, x, &lo, &hi, config)))
        };
        // #1938: a rejected point passed `int_tol` but not the caller's check on
        // its integral realisation (a binary at 1e-6 on a big-M row). Spatial
        // branching leaves that value inside both children and the LP returns it
        // again, so branch the unfixed integer column farthest from an integer at
        // its floor/ceil: both children exclude the value.
        let near_int = if rejected_lp_point && frac_int.is_none() {
            near_integral_col(spec, x, &lo, &hi)
        } else {
            None
        };
        let near_int = near_int.or_else(|| match frac_int {
            None => switch_of_a_share(spec, x, &lo, &hi, config.mccormick_tol),
            Some(_) => None,
        });
        // What is left of the box may be known without a split, and splits of the lifted
        // columns alone need not end: where the model has no value (`log(x)` at `x = 0` with
        // other columns still open), or with one point left that the LP cannot place.
        let first_split = match region.as_mut().and_then(|f| f(&lo, &hi, bound)) {
            Some(Known::Value(v)) => {
                decided!(v, lo);
                closed!(known(v), v, relaxed, lo, hi);
                continue;
            }
            Some(Known::Enough) => {
                enough!(bound, relaxed, lo, hi);
                continue;
            }
            Some(Known::Split(j, at)) => Some((j, at)),
            None => None,
        };
        // #2610: the same where the LP takes the point and the caller does not.
        if rejected_lp_point && fixed_box_is_empty(spec, &lo, &hi, config.int_tol) {
            ends!(f64::INFINITY);
            closed!(RawFate::Is(Fate::Empty), f64::INFINITY, relaxed, lo, hi);
            continue;
        }
        // #1913: only a genuinely fractional pick feeds the pseudocosts; a #1938
        // near-integral column moves ~1e-6, which would inflate its per-unit gain.
        let mut int_frac = frac_int.map(|j| x[j] - x[j].floor());
        // Where a debugger wants the split, if the column has room for one (#2933).
        let wish = tap.as_ref().and_then(Tap::wish).filter(|&c| {
            let least = if spec.integrality[c] {
                1.0
            } else {
                config.min_box_width
            };
            width(c) >= least && width(c) > 0.0
        });
        // One of the two columns of a complementarity row is 0: a side for each. A miss
        // within the tolerance is only split where nothing else is left to split.
        let nothing_else = || branch_col.is_none_or(|c| width(c) <= config.min_box_width);
        let split_pair = pair.filter(|_| frac_int.or(near_int).is_none() && wish.is_none());
        if let Some((p, _)) = split_pair.filter(|_| missed_pair.is_some() || nothing_else()) {
            let (child_cuts, child_basis) = binding_cuts(
                spec.n_cols,
                &node_cuts,
                node.basis,
                config.warm_start_children,
            );
            let basis = child_basis.map(|b| Rc::new(FrontierBasis::pack(&b)));
            let sides = (record.as_deref_mut()).map_or((0, 0), |r| r.split_pair(side, p.i, p.j));
            let base = Rc::new(NodeBox {
                lo: lo.clone(),
                hi: hi.clone(),
            });
            for (col, side) in [(p.i, sides.0), (p.j, sides.1)] {
                heap.push(QNode {
                    pb: bound,
                    base: base.clone(),
                    fix: Some((col, true, 0.0)),
                    br: Some((col, false, x[col])),
                    sbr: None,
                    basis: basis.clone(),
                    parent: Some(node_count),
                    cuts: child_cuts.clone(),
                    side,
                });
            }
            closed!(RawFate::Branched(p.i, 0.0), bound, relaxed, lo, hi);
            continue;
        }
        let pick = if let Some(c) = wish {
            int_frac = None;
            Some((c, column_split_point(spec, c, x, &lo, &hi, config)))
        } else if first_split.is_some() {
            int_frac = None;
            first_split
        } else if let Some(j) = frac_int.or(near_int) {
            Some((j, x[j].floor() + 0.5)) // integer branch: <= floor, >= ceil
        } else if let Some(col) = branch_col.filter(|&c| width(c) > config.min_box_width) {
            // #1970: score the candidates instead of taking the worst term's
            // widest operand. `None` only if every candidate is too narrow to
            // split, which the legacy column above is not.
            let col = if config.spatial_score {
                n_spatial_score_picks += 1;
                let budget = (tree_pivots / SPATIAL_PROBE_SHARE + SPATIAL_PROBE_FREE)
                    .saturating_sub(spatial_probe_pivots);
                if config.spatial_reliability > 0 && bound.is_finite() && budget > 0 && affordable()
                {
                    let mut opts = node_opts.clone();
                    opts.max_iter = opts.max_iter.min(strong_branch_iter);
                    let mut probe = Probe {
                        spec,
                        lo: &lo,
                        hi: &hi,
                        bound,
                        incumbent,
                        config,
                        opts,
                        basis: Some(&node.basis),
                        cuts: &node_cuts,
                        slack_retry: false,
                        n_lp: 0,
                        pivots: 0,
                    };
                    let history = (&mut spc_sum, &mut spc_cnt);
                    let undecided = &mut spatial_undecided;
                    spatial_strong_branch_init(&mut probe, x, &root_w, history, undecided, budget);
                    n_lp_solves += probe.n_lp;
                    spatial_probe_pivots += probe.pivots;
                }
                let history = (&spc_sum, &spc_cnt);
                let room = incumbent.map_or(f64::INFINITY, |inc| inc - bound);
                spatial_score_pick(spec, x, (&lo, &hi), &root_w, config, history, room)
                    .unwrap_or(col)
            } else {
                col
            };
            // #2420 composition: split a `branch_through` atom's argument.
            let col = branch_through_uni(spec, col, &choice_width, |c| {
                width(c) > config.min_box_width
            });
            // Spatial branch at the LP value, pulled to the interior.
            Some((col, column_split_point(spec, col, x, &lo, &hi, config)))
        } else {
            fallback()
        };
        // #2420: `push_children` reads an integer column's split as `floor + 0.5`
        // (the convention of the integer branch above). A SPATIAL pick on an integer
        // column -- a lifted term whose operand is integer, or the widest-column
        // fallback -- carries a real split point instead: at 0.375 in [0, 1] it made
        // `floor(0.375 - 0.5) = -1`, an empty down child and an up child equal to the
        // parent, and the tree re-solved that box until its node limit (a separable
        // `sin` of integers: 100,000 nodes, uncertified). Where that reading leaves a
        // child empty, snap to the integer split at or below the point that leaves
        // both non-empty. A split that already had both children (every integer
        // branch's `floor + 0.5`, and a spatial point the reading happened to split
        // properly) is left exactly as it was.
        let pick = pick.map(|(c, at)| {
            if spec.integrality[c] {
                (c, snap_integer_split(at, lo[c], hi[c]))
            } else {
                (c, at)
            }
        });
        let Some((split_col, split_at)) = pick else {
            // No branchable column: close with the honest rigorous bound. The region
            // is NOT shown empty (its LP was feasible), only too narrow to split.
            enough!(bound, relaxed, lo, hi);
            continue;
        };

        // Two covering children. #1962: they inherit the cuts binding at this
        // node's final LP (a cut whose slack is basic is dropped, and with it that
        // slack from the basis, which leaves the basis exact for the kept rows).
        let x_split = node.x[split_col];
        // The heap's top is its smallest bound whatever order nodes were pushed in.
        let lower = heap.peek().map_or(bound, |q| q.pb.min(bound));
        let (child_cuts, child_basis) = binding_cuts(
            spec.n_cols,
            &node_cuts,
            node.basis,
            config.warm_start_children,
        );
        push_children(
            &mut heap,
            &lo,
            &hi,
            split_col,
            split_at,
            bound,
            spec.integrality[split_col],
            int_frac,
            child_basis.map(|b| Rc::new(FrontierBasis::pack(&b))),
            Some(node_count),
            child_cuts,
            (config.spatial_score).then(|| {
                let (lo, hi) = (lo[split_col], hi[split_col]);
                cut_off(split_at, lo, hi, config.no_side)
            }),
            // Not before the #2610 stall test is taken: a plunge leaves the root's other
            // child, and with it the root's bound, waiting in the heap.
            (stall_time.is_none() && plunge_on(bound, lower, incumbent, config)).then(|| {
                let up = config.plunge.goes_up(
                    spec.integrality[split_col],
                    x_split,
                    split_at,
                    lo[split_col],
                    hi[split_col],
                );
                (&mut plunge_next, up)
            }),
            record.as_deref_mut().map(|r| (r, side, incumbent)),
        );
        closed!(
            RawFate::Branched(split_col, split_at),
            bound,
            relaxed,
            lo,
            hi
        );
    }

    // Worklist empty: every region was explored or fathomed. The reported bound is
    // the min rigorous bound over all closed regions — a valid global lower bound
    // (`<=` the true optimum), never the incumbent (an upper bound). `Optimal` is
    // claimed ONLY when that bound actually closes the gap; a residual gap (from
    // width-exhausted boxes or uncertifiable node duals) is surfaced honestly as
    // `Exhausted` — both the incumbent and the bound remain valid, but the tree
    // does NOT certify optimality.
    match incumbent {
        Some(inc) => {
            // #1296: before the bound is clamped to the incumbent, which would hide it.
            contradicted |= rough != Some(inc) && beats(inc, global_lb_closed.max(fl.floor));
            let bound = global_lb_closed.min(inc);
            let status = if gap_closed(bound.max(fl.floor), inc, config) {
                TreeStatus::Optimal
            } else {
                TreeStatus::Exhausted
            };
            SpatialTreeResult {
                status,
                incumbent,
                incumbent_x,
                bound,
                node_count,
                n_lp_solves,
                n_uncertified,
                n_undecided,
                n_obj_floor_prunes,
                n_obj_floor_tighter,
                incumbent_extension_s: extension_s,
                bound_extension_s,
                root_bound,
                root_time_s,
                root_status,
                n_primal_hook_calls,
                n_primal_hook_improvements,
                n_primal_hook_near_calls,
                n_lns_hook_calls,
                n_lns_hook_improvements,
                n_incumbent_value_calls,
                n_incumbent_value_raised,
                n_pseudocost_picks,
                n_spatial_score_picks,
                n_warm_starts,
                n_warm_shape_mismatch,
                n_node_pivots,
                node_lp_s,
                n_cut_forms: cut_forms.len(),
                n_cut_rounds,
                n_uni_rounds_undone,
                n_uni_cut_rounds,
                n_uni_cuts_added,
                n_minor_cuts_kept,
                n_mip_cuts_kept,
                uni_below_root: uni_below_root && !uni_atoms.is_empty(),
                n_cuts_added,
                n_int_probes,
                n_int_probe_improvements,
                n_prop_retries,
                n_prop_retry_decided,
                n_slack_retries,
                n_slack_retry_decided,
                frontier_capped,
                dual_proof: dp_stats(&dp_pool, &dp_counts),
                bound_contradicted: contradicted,
            }
        }
        // No incumbent. `Infeasible` is a certificate that the feasible set is empty,
        // so it is claimed only when every region was proven empty. A region closed
        // with just its bound (too narrow to split, or undecided with nothing left to
        // split) was not: measured on `x**6` with `x` pinned at an endpoint of a
        // straddling box, the box narrows below `min_box_width` around the feasible
        // point, whose `s = 1e6` cannot pass the absolute McCormick tolerance as an
        // incumbent, and the tree used to answer `Infeasible` (bound +inf) for a
        // feasible problem. That is `Exhausted`, with the honest closed bound.
        None => SpatialTreeResult {
            status: if closed_unproven {
                TreeStatus::Exhausted
            } else {
                TreeStatus::Infeasible
            },
            incumbent: None,
            incumbent_x: Vec::new(),
            bound: if closed_unproven {
                global_lb_closed
            } else {
                f64::INFINITY
            },
            node_count,
            n_lp_solves,
            n_uncertified,
            n_undecided,
            n_obj_floor_prunes,
            n_obj_floor_tighter,
            incumbent_extension_s: extension_s,
            bound_extension_s,
            root_bound,
            root_time_s,
            root_status,
            n_primal_hook_calls,
            n_primal_hook_improvements,
            n_primal_hook_near_calls,
            n_lns_hook_calls,
            n_lns_hook_improvements,
            n_incumbent_value_calls,
            n_incumbent_value_raised,
            n_pseudocost_picks,
            n_spatial_score_picks,
            n_warm_starts,
            n_warm_shape_mismatch,
            n_node_pivots,
            node_lp_s,
            n_cut_forms: cut_forms.len(),
            n_cut_rounds,
            n_uni_rounds_undone,
            n_uni_cut_rounds,
            n_uni_cuts_added,
            n_minor_cuts_kept,
            n_mip_cuts_kept,
            uni_below_root: uni_below_root && !uni_atoms.is_empty(),
            n_cuts_added,
            n_int_probes,
            n_int_probe_improvements,
            n_prop_retries,
            n_prop_retry_decided,
            n_slack_retries,
            n_slack_retry_decided,
            frontier_capped,
            dual_proof: dp_stats(&dp_pool, &dp_counts),
            bound_contradicted: contradicted,
        },
    }
}

/// What a debugger can look at in a node: its box and, once solved, its relaxation.
struct Spot<'a>(
    &'a SpatialKernelSpec,
    &'a [f64],
    &'a [f64],
    Option<&'a SpatialNodeResult>,
);

impl Look for Spot<'_> {
    fn domain(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        Some((self.1.to_vec(), self.2.to_vec()))
    }

    fn point(&self) -> Option<Vec<f64>> {
        let node = self.3.filter(|r| r.status == LpStatus::Optimal)?;
        Some(node.x[..self.0.n_cols].to_vec())
    }

    fn misses(&self) -> Vec<Miss> {
        let (Some(x), spec) = (self.point(), self.0) else {
            return Vec::new();
        };
        let on = |cols: &[usize], coeffs: &[f64], c: f64| c + dot_form(cols, coeffs, &x);
        let terms = (spec.terms.iter()).map(|t| (t.aux_col(), term_true_value(t, &x)));
        let products = spec.blf_terms.iter().map(|t| {
            let (a, b) = (
                on(&t.a_cols, &t.a_coeffs, t.a_const),
                on(&t.b_cols, &t.b_coeffs, t.b_const),
            );
            (t.w, Some(a * b))
        });
        let atoms = spec.uni_terms.iter().map(|t| (t.w, t.true_value(&x)));
        let norms = spec.norm_terms.iter().map(|t| (t.w, t.true_value(&x)));
        let all = terms.chain(products).chain(atoms).chain(norms);
        all.map(|(w, truth)| Miss {
            own: w - spec.n_orig,
            value: x[w],
            truth: truth.filter(|v| !v.is_nan()),
        })
        .collect()
    }
}

/// The box's best value is `v`, infinity where it has no point.
fn known(v: f64) -> RawFate {
    RawFate::Is(if v.is_finite() {
        Fate::Solved
    } else {
        Fate::Empty
    })
}

fn status_name(s: LpStatus) -> &'static str {
    match s {
        LpStatus::Optimal => "optimal",
        LpStatus::Infeasible => "infeasible",
        LpStatus::Unbounded => "unbounded",
        LpStatus::IterLimit => "iteration limit",
        LpStatus::Numerical => "numerical trouble",
    }
}

/// A column's root width for root-relative scoring. An open column (an infinite
/// width) gets 1.0, so a ratio over it stays a number: `inf / inf` was NaN, which
/// never compares greater, so an open column could never be the widest.
fn root_width(l: f64, h: f64, none: f64) -> f64 {
    let (l, h) = sides(l, h, none);
    let w = h - l;
    if w.is_finite() {
        w.max(1e-12)
    } else {
        1.0
    }
}

/// Widest ORIGINAL column relative to its root width, or `None` when every one is
/// already at or below `min_box_width` (nothing left to branch on).
/// The tree's default spatial branching choice at an LP point, for a caller that
/// runs its own search over the kernel's node relaxation (#2491, the primal dive's
/// assignment refutation). Returns `(worst_gap, pick)`: the largest McCormick gap
/// `|x_aux - f(operands)|` over every lifted term (`EnvTerm`, `BlfTerm`,
/// `UniTerm`), and the column and split point the tree would branch on when no
/// integer is fractional, exactly as the node loop picks them with
/// `config.spatial_score` off: the worst term's widest operand (a held `UniTerm`
/// first), through `branch_through_uni`, split at `spatial_split_point`; else the
/// widest root-relative original column. `pick` is `None` when no column is wider
/// than `config.min_box_width`. `x`, `lo`, `hi` and `root_w` have length `n_cols`.
pub fn spatial_branch_pick(
    spec: &SpatialKernelSpec,
    x: &[f64],
    lo: &[f64],
    hi: &[f64],
    root_w: &[f64],
    config: &SpatialTreeConfig,
) -> (f64, Option<(usize, f64)>) {
    let width = |c: usize| hi[c] - lo[c];
    let choice_width = |c: usize| {
        if config.scale_free_branching {
            width(c) / root_w[c]
        } else {
            width(c)
        }
    };
    let choice_gap = |gap: f64, aux: usize| {
        if config.scale_free_branching {
            gap / root_w[aux]
        } else {
            gap
        }
    };
    let widest = |cols: &mut dyn Iterator<Item = usize>| {
        let mut best = None;
        let mut best_w = -1.0f64;
        for c in cols {
            let cw = choice_width(c);
            if cw > best_w {
                best_w = cw;
                best = Some(c);
            }
        }
        best
    };
    let mut worst_gap = 0.0f64;
    let mut worst_score = 0.0f64;
    let mut worst_held = false;
    let mut branch_col: Option<usize> = None;
    for t in &spec.terms {
        let (gap, col) = term_gap_and_branch_col(t, x, &choice_width);
        worst_gap = worst_gap.max(gap);
        let score = choice_gap(gap, t.aux_col());
        if score > worst_score {
            worst_score = score;
            branch_col = Some(col);
        }
    }
    for t in &spec.blf_terms {
        let a_val = t.a_const + dot_form(&t.a_cols, &t.a_coeffs, x);
        let b_val = t.b_const + dot_form(&t.b_cols, &t.b_coeffs, x);
        let gap = (x[t.w] - a_val * b_val).abs();
        worst_gap = worst_gap.max(gap);
        let score = choice_gap(gap, t.w);
        if score > worst_score {
            worst_score = score;
            branch_col = widest(&mut t.a_cols.iter().chain(t.b_cols.iter()).copied());
        }
    }
    for t in &spec.uni_terms {
        let (gap, held) = uni_branch_gap(t, x, lo, hi, config.mccormick_tol);
        worst_gap = worst_gap.max(gap);
        let score = choice_gap(gap, t.w);
        if (held && !worst_held) || (held == worst_held && score > worst_score) {
            worst_score = score;
            worst_held = held;
            branch_col = widest(&mut t.cols.iter().copied());
        }
    }
    let pick = if let Some(col) = branch_col.filter(|&c| width(c) > config.min_box_width) {
        let col = branch_through_uni(spec, col, &choice_width, |c| {
            width(c) > config.min_box_width
        });
        Some((col, column_split_point(spec, col, x, lo, hi, config)))
    } else {
        widest_original_col(spec, lo, hi, root_w, config.min_box_width)
            .map(|j| (j, fallback_split_point(spec, j, x, lo, hi, config)))
    };
    (worst_gap, pick)
}

fn widest_original_col(
    spec: &SpatialKernelSpec,
    lo: &[f64],
    hi: &[f64],
    root_w: &[f64],
    min_box_width: f64,
) -> Option<usize> {
    // A share is known once its variable and the sum are: it is split only where nothing
    // else is left.
    let share = |j: usize| spec.zeros.iter().any(|&(_, _, r)| r == j);
    let mut best: Option<(f64, usize)> = None;
    let mut best_share: Option<(f64, usize)> = None;
    for j in 0..spec.n_orig {
        let wj = hi[j] - lo[j];
        if wj > min_box_width.max(1e-9) {
            let rw = wj / root_w[j];
            let wider = |best: Option<(f64, usize)>| best.is_none_or(|(bw, _)| rw > bw);
            if wider(best) {
                if !share(j) {
                    best = Some((rw, j));
                } else if wider(best_share) {
                    best_share = Some((rw, j));
                }
            }
        }
    }
    best.or(best_share).map(|(_, j)| j)
}

/// The unfixed integer column whose value is farthest from an integer, among those
/// with a NONZERO distance, or `None` (#1938). Used only after the caller rejected a
/// point every integer column of which is within `int_tol`.
fn near_integral_col(spec: &SpatialKernelSpec, x: &[f64], lo: &[f64], hi: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut best_d = 0.0f64;
    for (j, &is_int) in spec.integrality.iter().enumerate().take(spec.n_cols) {
        if !is_int || hi[j] - lo[j] < 0.5 {
            continue;
        }
        let d = (x[j] - x[j].round()).abs();
        if d > best_d {
            best_d = d;
            best = Some(j);
        }
    }
    best
}

/// The unfixed integer column that `x` has at the value where a share ([`SpatialKernelSpec::zeros`])
/// is 0, with the share farthest from it. No row and no term says that the share is 0 there, so
/// that a split at another column leaves both children this point.
fn switch_of_a_share(
    spec: &SpatialKernelSpec,
    x: &[f64],
    lo: &[f64],
    hi: &[f64],
    tol: f64,
) -> Option<usize> {
    (spec.zeros.iter())
        .filter(|&&(j, c, r)| {
            let open = spec.integrality[j] && hi[j] - lo[j] >= 0.5;
            open && x[j].round() == c && x[r].abs() > tol
        })
        .max_by(|a, b| x[a.2].abs().total_cmp(&x[b.2].abs()))
        .map(|z| z.0)
}

/// Whether a row proves that `[lo, hi]`, with every integer column fixed, holds no point.
fn fixed_box_is_empty(spec: &SpatialKernelSpec, lo: &[f64], hi: &[f64], int_tol: f64) -> bool {
    let fixed = |j: usize| !spec.integrality[j] || hi[j] - lo[j] < 0.5;
    let misses = |r: &FixedRow| row_misses_box(r, lo, hi, &spec.integrality, int_tol);
    (0..spec.n_orig).all(fixed) && spec.fixed_rows.iter().any(misses)
}

/// Whether no point of `[lo, hi]` satisfies `row`, by more than the `1e-6` a reported point
/// may miss a row by. The least activity is rounded down, so `true` is a proof. An integer
/// column is held to the integers within `int_tol` of its box.
fn row_misses_box(row: &FixedRow, lo: &[f64], hi: &[f64], integer: &[bool], int_tol: f64) -> bool {
    let mut least = 0.0f64;
    for (&j, &a) in row.cols.iter().zip(&row.coeffs) {
        let end = match (a > 0.0, integer.get(j).copied().unwrap_or(false)) {
            (true, true) => (lo[j] - int_tol).ceil(),
            (true, false) => lo[j],
            (false, true) => (hi[j] + int_tol).floor(),
            (false, false) => hi[j],
        };
        if a == 0.0 {
            continue;
        }
        if end.abs() >= 1e20 {
            return false; // no bound on this side
        }
        // The product is within half an ulp of the exact one, or below the normal range.
        let product = next_down(a * end) - f64::MIN_POSITIVE;
        least = add_down(least, product);
    }
    least.is_finite() && least > next_up(row.rhs + 1e-6)
}

/// Push the two covering children of `[lo, hi]` split on `split_col` at `split_at`,
/// each inheriting `pb` as its (valid) region lower bound. The two children cover
/// the parent box exactly, so no feasible point is lost. `record_spatial` is what the split
/// takes from each ([`cut_off`]), where the score wants it.
#[allow(clippy::too_many_arguments)]
fn push_children(
    heap: &mut BinaryHeap<QNode>,
    lo: &[f64],
    hi: &[f64],
    split_col: usize,
    split_at: f64,
    pb: f64,
    is_int: bool,
    frac: Option<f64>,
    basis: Option<Rc<FrontierBasis>>,
    parent: Option<usize>,
    cuts: NodeCuts,
    record_spatial: Option<(f64, f64)>,
    plunge: Option<(&mut Option<QNode>, bool)>,
    record: Option<(&mut Record, u32, Option<f64>)>,
) {
    // #2892: the child on the plunge's side goes to its slot, the other to the heap.
    let (mut slot, slot_up) = match plunge {
        Some((slot, up)) => (Some(slot), up),
        None => (None, false),
    };
    let mut push = |up: bool, q: QNode| match slot.as_mut() {
        Some(s) if up == slot_up => **s = Some(q),
        _ => heap.push(q),
    };
    // #1913: a fractional-integer branch records its column, side and the distance
    // the LP value moves, for the pseudocost update when each child is solved.
    let br = |up: bool| frac.map(|f| (split_col, up, if up { 1.0 - f } else { f }));
    // One copy of the parent box, shared by both children (see `QNode::base`).
    let base = Rc::new(NodeBox {
        lo: lo.to_vec(),
        hi: hi.to_vec(),
    });
    let (down, up) = match is_int {
        true => {
            let f = (split_at - 0.5).floor();
            (f, f + 1.0)
        }
        false => (split_at, split_at),
    };
    let sides = record.map_or((0, 0), |(r, side, incumbent)| {
        let sides = r.split(side, split_col, down, up);
        // A side that is not searched was cut off, perhaps with the incumbent.
        if let (true, Some(v)) = (is_int, incumbent) {
            if down < lo[split_col] - 1e-12 {
                r.leaf(sides.0, v, incumbent);
            }
            if hi[split_col] < up - 1e-12 {
                r.leaf(sides.1, v, incumbent);
            }
        }
        sides
    });
    if is_int {
        // integer: child1 x<=floor, child2 x>=ceil
        let f = down;
        if f >= lo[split_col] - 1e-12 {
            push(
                false,
                QNode {
                    pb,
                    base: base.clone(),
                    fix: Some((split_col, true, f)),
                    br: br(false),
                    sbr: None,
                    basis: basis.clone(),
                    parent,
                    cuts: cuts.clone(),
                    side: sides.0,
                },
            );
        }
        if hi[split_col] >= (f + 1.0) - 1e-12 {
            push(
                true,
                QNode {
                    pb,
                    base,
                    fix: Some((split_col, false, f + 1.0)),
                    br: br(true),
                    sbr: None,
                    basis: basis.clone(),
                    parent,
                    cuts: cuts.clone(),
                    side: sides.1,
                },
            );
        }
    } else {
        // #1970: a spatial child records the width it cut off its parent's box.
        let sbr = |up: bool| {
            record_spatial.map(|(above, below)| (split_col, up, if up { below } else { above }))
        };
        push(
            false,
            QNode {
                pb,
                base: base.clone(),
                fix: Some((split_col, true, split_at)),
                br: None,
                sbr: sbr(false),
                basis: basis.clone(),
                parent,
                cuts: cuts.clone(),
                side: sides.0,
            },
        );
        push(
            true,
            QNode {
                pb,
                base,
                fix: Some((split_col, false, split_at)),
                br: None,
                sbr: sbr(true),
                basis: basis.clone(),
                parent,
                cuts: cuts.clone(),
                side: sides.1,
            },
        );
    }
}

/// Open the leaves of an earlier search (#2610) inside the root's box `lo..hi`, whose
/// bound is `pb`, with its cuts and basis.
#[allow(clippy::too_many_arguments)]
fn push_leaves(
    heap: &mut BinaryHeap<QNode>,
    record: &mut Record,
    leaves: Vec<(u32, f64)>,
    (lo, hi): (&[f64], &[f64]),
    pb: f64,
    incumbent: Option<f64>,
    basis: Option<Rc<FrontierBasis>>,
    cuts: NodeCuts,
) {
    for (side, bound) in leaves {
        let (mut lo, mut hi) = (lo.to_vec(), hi.to_vec());
        if !record.cut(side, &mut lo, &mut hi) {
            // The root's box may leave this out only because of the incumbent.
            if let Some(v) = incumbent {
                record.leaf(side, v, incumbent);
            }
            continue;
        }
        heap.push(QNode {
            pb: bound.max(pb),
            base: Rc::new(NodeBox { lo, hi }),
            fix: None,
            br: None,
            sbr: None,
            basis: basis.clone(),
            parent: Some(1),
            cuts: cuts.clone(),
            side,
        });
    }
}

/// #1970: the spatial split point for a column with LP value `xv` on `[lo, hi]`:
/// `config.spatial_midpull` of the way from `xv` to the midpoint (`0` is the
/// legacy LP-value split). Any point strictly inside the box gives two covering
/// children, so the choice moves no bound.
/// #2420: the split point for an integer column `[lo, hi]` that `push_children`
/// reads as `floor(at - 0.5) + 0.5`. A spatial point that reading would turn into
/// an empty child is snapped to the integer split at or below it that leaves both
/// children non-empty; a point it already splits properly, and a box holding at
/// most one integer, are returned unchanged. The box is read through the integers
/// it contains: propagation can leave a binary at `lo = 4e-7`, where `lo.ceil()`
/// would name a split whose only child is the parent.
fn snap_integer_split(at: f64, lo: f64, hi: f64) -> f64 {
    let li = (lo - 1e-12).ceil();
    let ui = (hi + 1e-12).floor();
    let f_old = (at - 0.5).floor();
    if ui >= li + 1.0 && !(f_old >= li && f_old + 1.0 <= ui) {
        at.floor().min(ui - 1.0).max(li) + 0.5
    } else {
        at
    }
}

/// Where a function of column `j` alone has a pole strictly inside `[lo, hi]`: 0 for `1 / u`.
///
/// Such a function has no envelope over the box, and has one on either side of the pole. A split
/// anywhere else leaves the pole inside one child, which then knows no more than its parent: with
/// `1 / u <= 0.85` and `y / u^3 >= 1.44` the box of `u` was halved down to 1e-10 around 0, and the
/// bound stood still.
fn pole_inside(spec: &SpatialKernelSpec, j: usize, lo: f64, hi: f64) -> Option<f64> {
    (spec.uni_terms.iter())
        .filter(|t| matches!(t.atom, mc::Univariate::Pow(p) if p < 0.0))
        .filter_map(|t| match (&t.cols[..], &t.coeffs[..]) {
            (&[c], &[a]) if c == j => Some(-t.cst / a),
            _ => None,
        })
        .find(|&pole| lo < pole && pole < hi)
}

/// Where the spatial branch splits column `j`: at a pole ([`pole_inside`]), else at the LP value,
/// pulled to the interior ([`spatial_split_point`]).
fn column_split_point(
    spec: &SpatialKernelSpec,
    j: usize,
    x: &[f64],
    lo: &[f64],
    hi: &[f64],
    config: &SpatialTreeConfig,
) -> f64 {
    pole_inside(spec, j, lo[j], hi[j])
        .unwrap_or_else(|| spatial_split_point(x[j], lo[j], hi[j], config))
}

/// The same for a column that no term asks to split, which stays at the LP value.
fn fallback_split_point(
    spec: &SpatialKernelSpec,
    j: usize,
    x: &[f64],
    lo: &[f64],
    hi: &[f64],
    config: &SpatialTreeConfig,
) -> f64 {
    pole_inside(spec, j, lo[j], hi[j])
        .unwrap_or_else(|| clamp_interior(x[j], lo[j], hi[j], config.no_side))
}

fn spatial_split_point(xv: f64, lo: f64, hi: f64, config: &SpatialTreeConfig) -> f64 {
    let m = config.spatial_midpull.clamp(0.0, 1.0);
    let (l, h) = sides(lo, hi, config.no_side);
    let p = if m > 0.0 && l.is_finite() && h.is_finite() {
        m * 0.5 * (lo + hi) + (1.0 - m) * xv
    } else {
        xv
    };
    clamp_interior(p, lo, hi, config.no_side)
}

/// `DISCOPT_KERNEL_CURV_HOLD` (#2421): the branching gap of a [`UniTerm`] at the LP
/// point `x` over the node box. A `sin`/`cos` atom whose base box spans more than one
/// curvature region emits no envelope row there, so only its operand's box ties the
/// aux to `x`; a positive gap then reads as infinite, so the branch splits the
/// atom's OWN operand. Ranking it by its finite gap let a downstream term's aux
/// (the `cos` aux as the base of `(a cos + b)**-6`) win every pick, which never
/// narrows the operand: ex8_1_2's two `cos` atoms stayed decoupled and the bound
/// stalled at the sum of the per-term minima for 100,000 nodes.
///
/// Returns `(gap, held)`. A HELD term (no envelope on this box, gap above `tol`)
/// outranks every term that is not, and held terms rank among themselves by their
/// finite gap. The first version returned an infinite gap instead, which made every
/// held term tie: the pick then went to the first term in spec order (the legacy
/// rule) or the lowest column index (`spatial_score_pick`), whatever its violation.
/// mathopt6 (nine nested `sin`/`exp` atoms, most held at once) kept splitting the
/// same column: 100,000 nodes, bound -3.442 against the optimum -3.30687; ranked by
/// gap, certified in 775 nodes (measured on the #2421 merge). `tanh` straddling its
/// inflection is held the same way, and a function the caller supplies always: its rows
/// depend on the box alone, so no cut can close its gap.
fn uni_branch_gap(t: &UniTerm, x: &[f64], lo: &[f64], hi: &[f64], tol: f64) -> (f64, bool) {
    let gap = match t.true_value(x) {
        Some(v) => (x[t.w] - v).abs(),
        None => return (f64::INFINITY, false),
    };
    // Within the acceptance tolerance the point is already feasible for this atom.
    if gap > tol
        && matches!(
            t.atom,
            mc::Univariate::Sin
                | mc::Univariate::Cos
                | mc::Univariate::Tanh
                | mc::Univariate::Erf
                | mc::Univariate::Custom(_)
                | mc::Univariate::Elementary(_)
                | mc::Univariate::SignedPower(_)
        )
    {
        let (t_lo, t_hi) = t.t_interval(lo, hi);
        if t.atom.curvature(t_lo, t_hi).is_none() {
            return (gap, true);
        }
    }
    (gap, false)
}

/// The operand columns of a lifted term (a bilinear term's two, a 1-D term's one).
fn term_operands(t: &EnvTerm) -> [Option<usize>; 2] {
    match *t {
        EnvTerm::Bilinear { i, j, .. } => [Some(i), (j != i).then_some(j)],
        EnvTerm::Monomial { i, .. } => [Some(i), None],
        EnvTerm::AffineSquare { j, .. } => [Some(j), None],
        EnvTerm::Sqrt { x: xc, .. } => [Some(xc), None],
        EnvTerm::AffinePow { x: xc, .. } => [Some(xc), None],
        EnvTerm::AffineAbs { x: xc, .. } => [Some(xc), None],
    }
}

/// #2420 composition: the column to split in place of `col`. While `col` is the
/// output of a `branch_through` [`UniTerm`], move to the widest (by `width`)
/// splittable column of that term's argument; stop at a column no such term
/// outputs, or when no argument column is splittable. Every column is a valid
/// split (each child's box is a sub-box), so this changes which box sequence the
/// tree explores, never what a node proves. Bounded by the number of terms: a
/// chain visits each term at most once.
fn branch_through_uni(
    spec: &SpatialKernelSpec,
    col: usize,
    width: &dyn Fn(usize) -> f64,
    splittable: impl Fn(usize) -> bool,
) -> usize {
    let mut col = col;
    for _ in 0..spec.uni_terms.len() {
        let Some(t) = spec
            .uni_terms
            .iter()
            .find(|t| t.branch_through && t.w == col)
        else {
            break;
        };
        let mut best = None;
        let mut best_w = f64::NEG_INFINITY;
        for &c in &t.cols {
            if splittable(c) && width(c) > best_w {
                best_w = width(c);
                best = Some(c);
            }
        }
        match best {
            Some(c) => col = c,
            None => break,
        }
    }
    col
}

/// The gain that a split of each column of `cuts` is expected to give, both sides multiplied
/// (#3013). Beside a column stands what its split takes from it on either side.
///
/// A column without a gain of its own on a side gets the mean gain of the others there. The
/// mean of their gains per unit, which [`spatial_score_pick`] takes without
/// [`SpatialTreeConfig::spatial_reliability`], has no meaning where the units differ: in a
/// market the shares of a total in `[0, 1]` gained 4,000 per unit, and the next split was of a
/// column in `[0, 150]` that the probes had not reached.
///
/// No side gains more than `room`, which is what the bound has left to the incumbent. A column
/// that was tried once, near the root, keeps the gain per unit of a bound that was far off,
/// and was split again and again deep in the tree for nothing.
fn expected_gains(
    cuts: &[(usize, (f64, f64))],
    (sum, cnt): (&[Vec<f64>; 2], &[Vec<usize>; 2]),
    room: f64,
) -> Vec<f64> {
    const EPS: f64 = 1e-6;
    let mut gains = vec![1.0f64; cuts.len()];
    for d in 0..2 {
        let known = |&(c, (above, below)): &(usize, (f64, f64))| {
            let by = if d == 0 { above } else { below };
            (cnt[d][c] > 0).then(|| sum[d][c] / cnt[d][c] as f64 * by)
        };
        let own: Vec<Option<f64>> = cuts.iter().map(known).collect();
        let n = own.iter().flatten().count();
        if n == 0 {
            return vec![0.0; cuts.len()];
        }
        let mean = own.iter().flatten().sum::<f64>() / n as f64;
        for (gain, own) in gains.iter_mut().zip(own) {
            *gain *= own.unwrap_or(mean).min(room).max(EPS);
        }
    }
    gains
}

/// The gaps of the terms at `x`, shared over the columns that a split can narrow. The second
/// is of the held [`UniTerm`]s alone ([`uni_branch_gap`]), which go first.
fn spatial_violations(
    spec: &SpatialKernelSpec,
    x: &[f64],
    (lo, hi): (&[f64], &[f64]),
    root_w: &[f64],
    config: &SpatialTreeConfig,
) -> (Vec<f64>, Vec<f64>) {
    let mut viol = vec![0.0f64; spec.n_cols];
    // #2472: gaps shared by operand reach (`blf_width_share`, `uni_width_share`), merged into
    // `viol` once `add`, which holds it, is done.
    let mut by_reach = vec![0.0f64; spec.n_cols];
    let mut add = |cols: &mut dyn Iterator<Item = usize>, gap: f64, aux: usize| {
        let gap = if config.scale_free_branching {
            gap / root_w[aux]
        } else {
            gap
        };
        let cols: Vec<usize> = cols
            .filter(|&c| hi[c] - lo[c] > config.min_box_width)
            .collect();
        let share = gap / cols.len().max(1) as f64;
        for c in cols {
            viol[c] += share;
        }
    };
    for t in &spec.terms {
        let gap = match term_true_value(t, x) {
            Some(v) => (x[t.aux_col()] - v).abs(),
            None => f64::INFINITY,
        };
        if gap > 0.0 {
            add(
                &mut term_operands(t).into_iter().flatten(),
                gap,
                t.aux_col(),
            );
        }
    }
    for t in &spec.blf_terms {
        let a_val = t.a_const + dot_form(&t.a_cols, &t.a_coeffs, x);
        let b_val = t.b_const + dot_form(&t.b_cols, &t.b_coeffs, x);
        let gap = (x[t.w] - a_val * b_val).abs();
        if gap > 0.0 {
            let mut cols: Vec<usize> = t.a_cols.iter().chain(t.b_cols.iter()).copied().collect();
            cols.sort_unstable();
            cols.dedup();
            if config.blf_width_share {
                let split: Vec<usize> = cols
                    .iter()
                    .copied()
                    .filter(|&c| hi[c] - lo[c] > config.min_box_width)
                    .collect();
                let reach: Vec<f64> = split
                    .iter()
                    .map(|&c| blf_operand_reach(t, c, lo, hi))
                    .collect();
                let total: f64 = reach.iter().sum();
                if total.is_finite() && total > 0.0 {
                    let g = if config.scale_free_branching {
                        gap / root_w[t.w]
                    } else {
                        gap
                    };
                    for (&c, r) in split.iter().zip(reach) {
                        by_reach[c] += g * r / total;
                    }
                    continue;
                }
            }
            add(&mut cols.into_iter(), gap, t.w);
        }
    }
    // Held `UniTerm`s (`uni_branch_gap`): their gaps, shared over their operands
    // the way `add` shares, rank the candidates ahead of every other violation.
    let mut held_viol = vec![0.0f64; spec.n_cols];
    for t in &spec.uni_terms {
        let (gap, held) = uni_branch_gap(t, x, lo, hi, config.mccormick_tol);
        if gap > 0.0 {
            let mut cols = t.cols.clone();
            cols.sort_unstable();
            cols.dedup();
            let g = if config.scale_free_branching {
                gap / root_w[t.w]
            } else {
                gap
            };
            let split: Vec<usize> = cols
                .iter()
                .copied()
                .filter(|&c| hi[c] - lo[c] > config.min_box_width)
                .collect();
            // #2472: each column's share of the argument's width, if that has one.
            let reach: Vec<f64> = split
                .iter()
                .map(|&c| held_operand_reach(t, c, lo, hi))
                .collect();
            let total: f64 = reach.iter().sum();
            let known = total.is_finite() && total > 0.0;
            if held {
                let even = g / split.len().max(1) as f64;
                for (&c, r) in split.iter().zip(&reach) {
                    held_viol[c] += match config.held_width_share && known {
                        true => g * r / total,
                        false => even,
                    };
                }
            }
            if config.uni_width_share && known {
                for (&c, r) in split.iter().zip(&reach) {
                    by_reach[c] += g * r / total;
                }
            } else {
                add(&mut cols.into_iter(), gap, t.w);
            }
        }
    }
    for (v, b) in viol.iter_mut().zip(&by_reach) {
        *v += b;
    }
    (viol, held_viol)
}

/// #1970: the spatial branching column under `config.spatial_score`, after SCIP's
/// nonlinear-handler rule (Bestuzheva et al. 2023, `constraints/nonlinear/branching`):
/// every operand of a term with a nonzero McCormick gap is a candidate, its
/// violation score the sum of those terms' gaps split evenly over their operands.
/// With `spatial_pscost_weight > 0`, the product of the two children's estimated
/// gains (spatial pseudocost per unit of width cut off, times the width each side
/// cuts; a column not yet observed on a side takes the mean over observed columns)
/// is added, each component divided by its maximum over the candidates. Columns
/// no wider than `min_box_width` are not candidates. `None` when none remains.
/// Under `config.scale_free_branching` each gap is divided by its aux column's
/// root width, as the legacy rule does, so the pick does not depend on units (the
/// pseudocost estimate, a gain, already does not).
/// #2472: how much column `c` widens a held term's argument over the box:
/// `|coeff| * width`, summed over the argument's entries for `c`.
fn held_operand_reach(t: &UniTerm, c: usize, lo: &[f64], hi: &[f64]) -> f64 {
    let a: f64 = t
        .cols
        .iter()
        .zip(&t.coeffs)
        .filter(|(&k, _)| k == c)
        .map(|(_, v)| v.abs())
        .sum();
    a * (hi[c] - lo[c])
}

/// #2472: how much column `c` widens an affine-form product `w = A * B` over the
/// box: `(|a_c| * width(B) + |b_c| * width(A)) * width(c)`, the first-order change
/// in the McCormick gap `width(A) * width(B)` (and, for a square, the secant gap
/// `width(A)^2 / 4`) per unit of `c`'s width, times that width. `width(F)` is
/// `sum |coeff| * width` over the form's columns.
fn blf_operand_reach(
    t: &crate::bnb::spatial_kernel::BlfTerm,
    c: usize,
    lo: &[f64],
    hi: &[f64],
) -> f64 {
    let width = |cols: &[usize], coeffs: &[f64]| -> f64 {
        cols.iter()
            .zip(coeffs)
            .map(|(&k, a)| a.abs() * (hi[k] - lo[k]))
            .sum()
    };
    let coeff = |cols: &[usize], coeffs: &[f64]| -> f64 {
        cols.iter()
            .zip(coeffs)
            .filter(|(&k, _)| k == c)
            .map(|(_, a)| a.abs())
            .sum()
    };
    let (wa, wb) = (width(&t.a_cols, &t.a_coeffs), width(&t.b_cols, &t.b_coeffs));
    (coeff(&t.a_cols, &t.a_coeffs) * wb + coeff(&t.b_cols, &t.b_coeffs) * wa) * (hi[c] - lo[c])
}

fn spatial_score_pick(
    spec: &SpatialKernelSpec,
    x: &[f64],
    (lo, hi): (&[f64], &[f64]),
    root_w: &[f64],
    config: &SpatialTreeConfig,
    (spc_sum, spc_cnt): (&[Vec<f64>; 2], &[Vec<usize>; 2]),
    room: f64,
) -> Option<usize> {
    let (viol, held_viol) = spatial_violations(spec, x, (lo, hi), root_w, config);
    let cands: Vec<usize> = (0..spec.n_cols).filter(|&c| viol[c] > 0.0).collect();
    if cands.is_empty() {
        return None;
    }
    // An infinite gap (an operand outside a term's domain) outranks everything.
    if let Some(&c) = cands.iter().find(|&&c| viol[c].is_infinite()) {
        return Some(c);
    }
    // Then the operand of a held term with the largest held gap.
    let mut held_pick: Option<usize> = None;
    for &c in &cands {
        if held_viol[c] > 0.0 && held_pick.is_none_or(|b| held_viol[c] > held_viol[b]) {
            held_pick = Some(c);
        }
    }
    if held_pick.is_some() {
        return held_pick;
    }
    let vmax = cands.iter().map(|&c| viol[c]).fold(0.0f64, f64::max);
    let w = config.spatial_pscost_weight;
    let mut ps = vec![0.0f64; cands.len()];
    // What a split of `c` cuts off below and above it.
    let cut = |c: usize| {
        let p = spatial_split_point(x[c], lo[c], hi[c], config);
        cut_off(p, lo[c], hi[c], config.no_side)
    };
    if w > 0.0 && config.spatial_reliability > 0 {
        let cuts: Vec<_> = cands.iter().map(|&c| (c, cut(c))).collect();
        ps = expected_gains(&cuts, (spc_sum, spc_cnt), room);
    } else if w > 0.0 {
        let mean = |d: usize| {
            let (s, n) = spc_sum[d]
                .iter()
                .zip(spc_cnt[d].iter())
                .filter(|(_, &n)| n > 0)
                .fold((0.0, 0usize), |(s, n), (&ps, &pn)| {
                    (s + ps / pn as f64, n + 1)
                });
            (n > 0).then_some(s / n as f64)
        };
        // Before any observation the component is uniform, so it changes nothing.
        if let (Some(m0), Some(m1)) = (mean(0), mean(1)) {
            let avg = [m0, m1];
            let pc = |d: usize, c: usize| {
                if spc_cnt[d][c] > 0 {
                    spc_sum[d][c] / spc_cnt[d][c] as f64
                } else {
                    avg[d]
                }
            };
            const EPS: f64 = 1e-6;
            for (k, &c) in cands.iter().enumerate() {
                let (above, below) = cut(c);
                let down = (pc(0, c) * above).max(EPS);
                let up = (pc(1, c) * below).max(EPS);
                ps[k] = down * up;
            }
        }
    }
    let pmax = ps.iter().copied().fold(0.0f64, f64::max);
    let mut best: Option<(f64, usize)> = None;
    for (k, &c) in cands.iter().enumerate() {
        let mut score = viol[c] / vmax;
        if pmax > 0.0 {
            score += w * ps[k] / pmax;
        }
        if best.map(|(b, _)| score > b).unwrap_or(true) {
            best = Some((score, c));
        }
    }
    best.map(|(_, c)| c)
}

/// #2847: per column and side, what bound propagation closed right after branching
/// on it -- the inference history of SCIP's reliability pseudocost rule (Achterberg,
/// Koch & Martin 2005; Achterberg 2007, section 5.10).
///
/// Pseudocosts carry no information while the LP bound does not move, and that can
/// last thousands of nodes: on facility location with products of assignment
/// binaries and distances (MINLPLib `sfacloc2_*`) the LP bound stays 0 until many
/// binaries are fixed, every score is the same `EPS * EPS`, and the pick fell to the
/// lowest column index. Relabelling the binaries of `sfacloc2_4_95` moved the 40 s
/// bound between 0.40 and 5.28.
///
/// The measure is [`box_reduction`], not SCIP's count of tightened bounds: on that
/// class every assignment tightens the same columns and only the amount differs.
struct InferenceHistory {
    sum: [Vec<f64>; 2],
    cnt: [Vec<usize>; 2],
}

impl InferenceHistory {
    fn new(n_cols: usize) -> Self {
        Self {
            sum: [vec![0.0; n_cols], vec![0.0; n_cols]],
            cnt: [vec![0; n_cols], vec![0; n_cols]],
        }
    }

    fn record(&mut self, col: usize, up: bool, reduction: f64) {
        self.sum[usize::from(up)][col] += reduction;
        self.cnt[usize::from(up)][col] += 1;
    }

    /// Whether either side of `col` was never observed.
    fn unobserved(&self, col: usize) -> bool {
        self.cnt[0][col].min(self.cnt[1][col]) == 0
    }

    /// Mean reduction on one side of `col`; 0 when it was never observed.
    fn mean(&self, up: bool, col: usize) -> f64 {
        let d = usize::from(up);
        match self.cnt[d][col] {
            0 => 0.0,
            n => self.sum[d][col] / n as f64,
        }
    }
}

/// Sum over the columns of the fraction of its width a box lost, from `(lo, hi)` to
/// `after`. A column that went from open to finite counts 1, and an empty box
/// (`None`) counts 1 for every column that still had width.
fn box_reduction((lo, hi): (&[f64], &[f64]), after: Option<(&[f64], &[f64])>) -> f64 {
    // The LP layer's infinite bound.
    const OPEN: f64 = 1e20;
    let mut total = 0.0;
    for j in 0..lo.len() {
        let w = hi[j] - lo[j];
        if w.is_nan() || w <= 0.0 {
            continue;
        }
        total += match after {
            None => 1.0,
            Some((alo, ahi)) => {
                let aw = (ahi[j] - alo[j]).max(0.0);
                let open = |l: f64, h: f64| l <= -OPEN || h >= OPEN;
                if open(alo[j], ahi[j]) {
                    0.0
                } else if open(lo[j], hi[j]) {
                    1.0
                } else {
                    ((w - aw) / w).clamp(0.0, 1.0)
                }
            }
        };
    }
    total
}

/// #2847: propagate both children of every fractional integer column whose
/// inference was never observed, and record what each closed. No LP is solved, and
/// each column is probed once per tree.
fn inference_init(
    spec: &SpatialKernelSpec,
    x: &[f64],
    (lo, hi): (&[f64], &[f64]),
    incumbent: Option<f64>,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    inference: &mut InferenceHistory,
) {
    for (j, &is_int) in spec.integrality.iter().enumerate().take(spec.n_cols) {
        if !is_int || (x[j] - x[j].round()).abs() <= config.int_tol || !inference.unobserved(j) {
            continue;
        }
        if crate::clock::over(opts.deadline) {
            return;
        }
        for up in [false, true] {
            let mut l2 = lo.to_vec();
            let mut h2 = hi.to_vec();
            if up {
                l2[j] = x[j].ceil();
            } else {
                h2[j] = x[j].floor();
            }
            let (l1, h1) = (l2.clone(), h2.clone());
            let live = l2[j] <= h2[j]
                && propagate_spec_fixpoint(
                    spec,
                    &mut l2,
                    &mut h2,
                    incumbent,
                    config.propagation_rounds,
                );
            let after = live.then_some((&l2[..], &h2[..]));
            inference.record(j, up, box_reduction((&l1, &h1), after));
        }
    }
}

/// #2847: pseudocosts that expect some candidate to close this share of the open gap
/// (geometric mean of its two sides) are informative, and the inference score stays out.
const INFORMATIVE_GAP_SHARE: f64 = 0.01;

/// The complementarity row of `spec` to split at `x`, and by how much `x` misses it: of
/// those missed by more than `tol` the one whose two sides are expected to raise the bound the
/// most, by the product rule of [`pseudocost_ranking`], else the one missed by the most. `None`
/// where `x` misses none that is still open in the box below `hi`.
///
/// `gain` has per column the gains seen when it went to 0, per unit of its value. A column
/// without one takes their mean, or 1 before the first.
fn pair_pick(
    spec: &SpatialKernelSpec,
    x: &[f64],
    hi: &[f64],
    gain: &[(f64, usize)],
    tol: f64,
) -> Option<(Complement, f64)> {
    const EPS: f64 = 1e-6;
    let missed = (spec.complements.iter()).filter(|p| p.open(hi) && p.miss(x) > 0.0);
    let mut missed = missed.map(|p| (*p, p.miss(x))).peekable();
    missed.peek()?;
    let seen = gain.iter().filter(|g| g.1 > 0);
    let (sum, n) = seen.fold((0.0, 0), |(s, n), g| (s + g.0 / g.1 as f64, n + 1));
    let mean = if n > 0 { sum / n as f64 } else { 1.0 };
    let side = |j: usize| {
        let per_unit = match gain[j] {
            (_, 0) => mean,
            (sum, n) => sum / n as f64,
        };
        (x[j] * per_unit).max(EPS)
    };
    let score = |&(p, miss): &(Complement, f64)| match miss > tol {
        true => (true, side(p.i) * side(p.j)),
        false => (false, miss),
    };
    // Ties to the first.
    missed.reduce(|a, b| {
        let (own, other) = (score(&a), score(&b));
        if (other.0, other.1) > (own.0, own.1) {
            b
        } else {
            a
        }
    })
}

/// #1913: the fractional integer columns by decreasing pseudocost product score
/// `max(f_down * pc_down, eps) * max(f_up * pc_up, eps)` (Achterberg, Koch & Martin
/// 2005), ties to the lowest index. A side never observed takes the mean of the
/// observed pseudocosts on that side, or 1 before any observation, so the first
/// choices fall back to the most balanced fractionality. Not `branching::Pseudocosts`:
/// its unobserved default is a fixed 1.0, which on an objective scaled like nvs17's
/// (gains ~1e3 per unit) ranks every unobserved column last, so it is never tried.
///
/// #2847: with `config.inference_weight = w > 0` a side scores
/// `min(1, dist * pc / gap) + w * reduction / max_reduction` and the two sides are
/// multiplied (`gap` is `incumbent - bound`, or the largest expected gain without an
/// incumbent; `max_reduction` is over the candidates, see [`InferenceHistory`]). The
/// pseudocost part is the share of the open gap the branch is expected to close. The
/// plain score is kept once some candidate's share reaches [`INFORMATIVE_GAP_SHARE`]:
/// without that gate, models with informative pseudocosts (`synheat`,
/// `genpooling_lee2`) got looser bounds.
fn pseudocost_ranking(
    spec: &SpatialKernelSpec,
    x: &[f64],
    config: &SpatialTreeConfig,
    (pc_sum, pc_cnt): (&[Vec<f64>; 2], &[Vec<usize>; 2]),
    inference: &InferenceHistory,
    gap: Option<f64>,
) -> Vec<usize> {
    let mean = |d: usize| {
        let (s, n) = pc_sum[d]
            .iter()
            .zip(pc_cnt[d].iter())
            .filter(|(_, &n)| n > 0)
            .fold((0.0, 0usize), |(s, n), (&ps, &pn)| {
                (s + ps / pn as f64, n + 1)
            });
        if n > 0 {
            s / n as f64
        } else {
            1.0
        }
    };
    let avg = [mean(0), mean(1)];
    let pc = |d: usize, j: usize| {
        if pc_cnt[d][j] > 0 {
            pc_sum[d][j] / pc_cnt[d][j] as f64
        } else {
            avg[d]
        }
    };
    const EPS: f64 = 1e-6;
    let mut cands: Vec<(f64, usize)> = Vec::new();
    for (j, &is_int) in spec.integrality.iter().enumerate().take(spec.n_cols) {
        if !is_int || (x[j] - x[j].round()).abs() <= config.int_tol {
            continue;
        }
        let f = x[j] - x[j].floor();
        let score = (f * pc(0, j)).max(EPS) * ((1.0 - f) * pc(1, j)).max(EPS);
        cands.push((score, j));
    }
    if config.inference_weight > 0.0 && !inference.cnt[0].is_empty() {
        // The largest reduction either side of a candidate was seen to make, and the
        // largest expected gain, which stands in for the gap without an incumbent.
        let mut top = 0.0f64;
        let mut gain = 0.0f64;
        for &(_, j) in &cands {
            let f = x[j] - x[j].floor();
            top = top
                .max(inference.mean(false, j))
                .max(inference.mean(true, j));
            gain = gain.max(f * pc(0, j)).max((1.0 - f) * pc(1, j));
        }
        let scale = gap.unwrap_or(gain);
        let share = |v: f64, of: f64| if of > 0.0 { (v / of).min(1.0) } else { 0.0 };
        // Pseudocosts that expect some candidate to close a visible share of the gap on
        // both sides are informative: the plain score decides.
        let informative = cands.iter().any(|&(_, j)| {
            let f = x[j] - x[j].floor();
            (share(f * pc(0, j), scale) * share((1.0 - f) * pc(1, j), scale)).sqrt()
                >= INFORMATIVE_GAP_SHARE
        });
        if !informative {
            for (s, j) in cands.iter_mut() {
                let f = x[*j] - x[*j].floor();
                let side = |up: bool, dist: f64| {
                    let g = share(dist * pc(usize::from(up), *j), scale);
                    (g + config.inference_weight * share(inference.mean(up, *j), top)).max(EPS)
                };
                *s = side(false, f) * side(true, 1.0 - f);
            }
        }
    }
    // Largest score first; ties to the lowest index.
    cands.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    cands.into_iter().map(|(_, j)| j).collect()
}

/// #1913: most candidates strong-branched at one node by [`strong_branch_init`].
const STRONG_BRANCH_CANDIDATES: usize = 8;

/// Nodes that must still fit in the time left for a strong-branching pass to pay
/// ([`strong_branching_affordable`]).
///
/// It was 512, which `cecil_13` (30 s) sits on the edge of: a few seconds of primal
/// hooks in its first nodes kept the pass off for most of the search, and its bound
/// ended at -118,000 to -118,700 instead of -116,400 to -116,700 (optimum -115,656).
/// 32 loosened `carton7` and `st_e35` (#2911, `performance-plan.md` section 241).
const STRONG_BRANCH_MIN_NODES_LEFT: u32 = 128;

/// Whether a strong-branching pass is worth its time: [`STRONG_BRANCH_MIN_NODES_LEFT`]
/// more nodes fit in `left`, judged both at the tree's measured wall time per node
/// (`spent / nodes`, which includes the propagation and primal-hook work around the LP,
/// and earlier passes) and at the pass's own expected cost, two child LPs per candidate at
/// this node's solve time, within 1/32 of `left`.
///
/// Wall time and not LP time alone: a tree whose nodes cost far more than their LP has
/// few nodes left to repay the pass. A global LP-count or wall-time quota instead
/// throttled the cheap-node instances that gain from it (st_e31, genpooling_meyer04).
fn strong_branching_affordable(
    spent: Duration,
    nodes: usize,
    node_lp: Duration,
    left: Duration,
) -> bool {
    spent / nodes.max(1) as u32 * STRONG_BRANCH_MIN_NODES_LEFT <= left
        && node_lp * (2 * STRONG_BRANCH_CANDIDATES as u32) <= left / 32
}

/// #2847: iteration cap of a warm-started strong-branching LP, twice the mean pivots
/// of a node LP clamped to this range (SCIP's `relpscost` rule, whose cap is 500).
const STRONG_BRANCH_MIN_ITER: usize = 100;
const STRONG_BRANCH_MAX_ITER: usize = 500;

/// The child LPs of [`spatial_strong_branch_init`] have together at most one in this many of
/// the tree's pivots, and so many more. Without an end to it `st_e35` and `casctanks` had half
/// the nodes in the same time. SCIP gives its strong branching half the pivots and 100,000.
/// Without the free ones the first splits, which decide a small tree, have no probe: 1,341
/// nodes for 823 on 41 pooling models.
const SPATIAL_PROBE_SHARE: usize = 4;
const SPATIAL_PROBE_FREE: usize = 100;

/// What a warm strong-branching LP starts from, and how long it may run.
struct StrongBranchStart<'a> {
    basis: &'a Basis,
    max_iter: usize,
    /// Per column, the passes whose child LPs left a side undecided (iteration cap or
    /// numerical trouble). They count as observations for the reliability test, or
    /// the column would be strong-branched again at every later node.
    undecided: &'a mut [usize],
}

/// #1913 reliability initialisation: for the (at most [`STRONG_BRANCH_CANDIDATES`])
/// best-scoring fractional integer columns observed fewer than
/// `config.pseudocost_reliability` times on either side, solve both child LPs after
/// propagation and record each child's per-unit bound gain as a pseudocost
/// observation. A child proven empty records the gap to the incumbent (or one unit
/// of the bound's magnitude without one), so a column that prunes a side ranks
/// high. Only the branching choice reads these numbers; no bound or box of the tree is
/// changed. Returns the LP solves spent.
#[allow(clippy::too_many_arguments)]
fn strong_branch_init(
    spec: &SpatialKernelSpec,
    x: &[f64],
    (lo, hi): (&[f64], &[f64]),
    bound: f64,
    incumbent: Option<f64>,
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    (pc_sum, pc_cnt): (&mut [Vec<f64>; 2], &mut [Vec<usize>; 2]),
    inference: &InferenceHistory,
    warm: Option<StrongBranchStart<'_>>,
    cuts: &[FixedRow],
) -> usize {
    let rel = config.pseudocost_reliability;
    let mut cands: Vec<(f64, usize)> = Vec::new();
    for (j, &is_int) in spec.integrality.iter().enumerate().take(spec.n_cols) {
        if !is_int || (x[j] - x[j].round()).abs() <= config.int_tol {
            continue;
        }
        let gave_up = warm.as_ref().map_or(0, |w| w.undecided[j]);
        if pc_cnt[0][j].min(pc_cnt[1][j]) + gave_up >= rel {
            continue;
        }
        let f = x[j] - x[j].floor();
        cands.push(((f * (1.0 - f)), j));
    }
    // Most balanced fractionality first; ties to the lowest index.
    cands.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    // #2847: with the inference score, the columns the pick would rank first.
    if config.inference_weight > 0.0 && !inference.cnt[0].is_empty() {
        let gap = incumbent.map(|inc| (inc - bound).max(0.0));
        let rank = pseudocost_ranking(spec, x, config, (&*pc_sum, &*pc_cnt), inference, gap);
        cands.sort_by_key(|&(_, j)| rank.iter().position(|&r| r == j));
    }
    // The child LPs feed scores only, so under the warm start they stop at the
    // iteration cap and skip the slack-basis re-solve.
    let mut capped = opts.clone();
    if let Some(w) = &warm {
        capped.max_iter = capped.max_iter.min(w.max_iter);
    }
    let mut probe = Probe {
        spec,
        lo,
        hi,
        bound,
        incumbent,
        config,
        opts: capped,
        basis: warm.as_ref().map(|w| w.basis),
        cuts,
        slack_retry: config.node_lp_slack_retry && warm.is_none(),
        n_lp: 0,
        pivots: 0,
    };
    let mut undecided = warm.map(|w| w.undecided);
    for &(_, j) in cands.iter().take(STRONG_BRANCH_CANDIDATES) {
        let f = x[j] - x[j].floor();
        let halves = [(lo[j], x[j].floor(), f), (x[j].ceil(), hi[j], 1.0 - f)];
        let Some(decided) = probe.halves(j, halves, &mut *pc_sum, &mut *pc_cnt) else {
            break;
        };
        if let (false, Some(undecided)) = (decided, undecided.as_mut()) {
            undecided[j] += 1;
        }
    }
    probe.n_lp
}

/// The child LPs of a node that are solved only to score a branching column.
struct Probe<'a> {
    spec: &'a SpatialKernelSpec,
    lo: &'a [f64],
    hi: &'a [f64],
    bound: f64,
    incumbent: Option<f64>,
    config: &'a SpatialTreeConfig,
    opts: SimplexOptions,
    basis: Option<&'a Basis>,
    cuts: &'a [FixedRow],
    slack_retry: bool,
    /// The LPs solved so far, and their pivots.
    n_lp: usize,
    pivots: usize,
}

impl Probe<'_> {
    /// Solve the node with column `j` in each of `halves`, a range and what it takes from the
    /// column, and add the gain of the bound per unit to `sum`. Whether both were decided, or
    /// `None` once the time is over. An empty half gains what is left to the incumbent.
    fn halves(
        &mut self,
        j: usize,
        halves: [(f64, f64, f64); 2],
        sum: &mut [Vec<f64>; 2],
        cnt: &mut [Vec<usize>; 2],
    ) -> Option<bool> {
        let (spec, config, bound) = (self.spec, self.config, self.bound);
        let pruned = (self.incumbent).map_or(bound.abs().max(1.0), |inc| (inc - bound).max(0.0));
        let mut decided = true;
        for (d, (from, to, dist)) in halves.into_iter().enumerate() {
            if crate::clock::over(self.opts.deadline) {
                return None;
            }
            let (mut lo, mut hi) = (self.lo.to_vec(), self.hi.to_vec());
            (lo[j], hi[j]) = (from, to);
            let rounds = config.propagation_rounds;
            let empty = from > to
                || (config.run_propagation
                    && !propagate_spec_fixpoint(spec, &mut lo, &mut hi, self.incumbent, rounds));
            let gain = if empty {
                Some(pruned)
            } else {
                let child = solve_spatial_node_with_cuts(
                    spec,
                    &lo,
                    &hi,
                    false,
                    &self.opts,
                    self.basis,
                    self.cuts,
                    self.slack_retry,
                );
                self.n_lp += child.n_lp_solves;
                self.pivots += child.n_pivots;
                match verdict_for(child.status) {
                    NodeVerdict::EmptyRegion => Some(pruned),
                    NodeVerdict::Bound if child.bound.is_finite() => {
                        Some((child.bound - bound).max(0.0))
                    }
                    _ => None,
                }
            };
            if let Some(g) = gain {
                sum[d][j] += g / dist.max(1e-9);
                cnt[d][j] += 1;
            } else {
                decided = false;
            }
        }
        Some(decided)
    }
}

/// [`strong_branch_init`] for the columns of the terms that a node's point does not keep
/// (#3013): for the [`STRONG_BRANCH_CANDIDATES`] with the largest gaps that were split fewer
/// than `config.spatial_reliability` times on either side, solve the two child LPs at the
/// point where [`spatial_score_pick`] would split, from the node's basis.
///
/// The gaps alone do not say which factor of a product to split. In a pooling model all else
/// is linear once the proportions are known, so splitting those raises the bound, and splitting
/// the flows hardly does. But a wrong mixture shows in all products of one flow, which so has
/// the largest share of the gaps, and each proportion has a part of it. Pseudocosts would know,
/// but not of a column that was never split.
///
/// It ends where `budget` pivots are spent.
fn spatial_strong_branch_init(
    probe: &mut Probe<'_>,
    x: &[f64],
    root_w: &[f64],
    (sum, cnt): (&mut [Vec<f64>; 2], &mut [Vec<usize>; 2]),
    undecided: &mut [usize],
    budget: usize,
) {
    let (spec, config, lo, hi) = (probe.spec, probe.config, probe.lo, probe.hi);
    let (viol, held) = spatial_violations(spec, x, (lo, hi), root_w, config);
    // These go first whatever a split gives.
    if held.iter().any(|&v| v > 0.0) || viol.iter().any(|v| v.is_infinite()) {
        return;
    }
    let known = |c: usize| cnt[0][c].min(cnt[1][c]) + undecided[c];
    let mut cands: Vec<usize> = (0..spec.n_cols)
        .filter(|&c| viol[c] > 0.0 && known(c) < config.spatial_reliability)
        .collect();
    cands.sort_by(|&a, &b| viol[b].total_cmp(&viol[a]).then(a.cmp(&b)));
    for &c in cands.iter().take(STRONG_BRANCH_CANDIDATES) {
        if probe.pivots >= budget {
            return;
        }
        let p = column_split_point(spec, c, x, lo, hi, config);
        let (above, below) = cut_off(p, lo[c], hi[c], config.no_side);
        let halves = [(lo[c], p, above), (p, hi[c], below)];
        match probe.halves(c, halves, &mut *sum, &mut *cnt) {
            Some(decided) => undecided[c] += usize::from(!decided),
            None => return,
        }
    }
}

/// What [`separation_loop`] returns: the node's cuts and the kept rounds and
/// cuts, the univariate tangents' counted apart from the convex forms' and norms'.
struct SeparationOut {
    cuts: NodeCuts,
    /// Kept rounds that added a convex-form or norm cut, and those cuts.
    rounds: usize,
    added: usize,
    /// Kept rounds that added a univariate tangent, and those tangents.
    uni_rounds: usize,
    uni_added: usize,
    /// Rounds inside the tangent budget that were kept.
    uni_kept: usize,
    /// Whether a tangent round was undone (did not raise the LP objective).
    undone: bool,
}

/// Tangent rounds that run without a progress test (#2893; the flat cap before it).
const UNI_TAIL_START: usize = 30;
/// Past [`UNI_TAIL_START`], the last this many rounds together ...
const UNI_TAIL_WINDOW: usize = 10;
/// ... must raise the LP objective by this fraction of its size: a tenth of the
/// default relative gap tolerance, below which a round cannot matter to the gap.
const UNI_TAIL_MIN_GAIN: f64 = 1e-5;

/// Whether tangent round `objs.len() - 1` may run, given the LP objective before every
/// round so far, this one included (#2893).
///
/// A flat cap stops a separable convex model mid-climb: MINLPLib gilbert's root bound was
/// 417.4 after 30 rounds and 482.02, its optimum, after 187, for 1.3 s more. A cap
/// that is only larger spends the root on rounds that have stopped paying.
fn uni_tail_pays(objs: &[f64], unit: f64) -> bool {
    let round = objs.len().saturating_sub(1);
    if round < UNI_TAIL_START {
        return true;
    }
    let now = objs[round];
    now - objs[round - UNI_TAIL_WINDOW] > unit * UNI_TAIL_MIN_GAIN * now.abs().max(1.0)
}

/// The accuracy of an objective of size 1, for which the thresholds of [`separation_loop`]
/// were chosen: a cut has to be violated by 1e-6 and a round has to gain as much.
const CUT_ACCURACY: f64 = 1e-4;
/// The least [`cut_unit`]. Below it a cut would be violated by less than the LP's tolerance.
const CUT_UNIT_LEAST: f64 = 1e-3;

/// `DISCOPT_CUT_UNIT`: [`cut_unit`] is asked. Default ON, `0` opts out;
/// `docs/dev/performance-plan.md`, section 288, has the measurement.
fn cut_unit_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_CUT_UNIT") {
        Err(_) => true,
        Ok(v) => crate::bnb::spatial_build::not_zero("DISCOPT_CUT_UNIT", &v),
    })
}

/// By how much smaller than usual a violation or a gain counts in [`separation_loop`]:
/// the accuracy that `config` asks for, against [`CUT_ACCURACY`], at most 1. That is for an
/// objective as large as `incumbent` or as its distance to `bound`, whichever is more.
///
/// The objective of MacMPEC portfl-i-1 is a sum of 86 squares and 1.5e-5 at its best point.
/// With each square up to 1e-6 below its value the bound stayed at 8e-6 for good. An
/// incumbent of 0 alone says nothing: the first of MINLPLib nvs24 is 0 with a bound of
/// -1038, and 2.3 s went into cuts for an accuracy that nothing there needs. The unit only
/// decides which valid cuts are worth their row.
fn cut_unit(config: &SpatialTreeConfig, incumbent: Option<f64>, bound: f64) -> f64 {
    let asked = config.rel_gap_tol.is_finite() && cut_unit_enabled();
    let Some(inc) = incumbent.filter(|_| asked) else {
        return 1.0;
    };
    let size = (inc + config.obj_offset).abs().max(inc - bound);
    let accuracy = (config.rel_gap_tol * size).max(config.abs_gap_tol);
    (accuracy / CUT_ACCURACY).clamp(CUT_UNIT_LEAST, 1.0)
}

/// #1962: run up to `rounds` separation rounds on a solved node. Each round adds
/// the violated cuts of `forms` at `node`'s LP point, extends its basis by the new
/// rows (each new slack basic, so the extended basis is primal-feasible except on
/// the violated rows, the dual simplex's textbook restart), and re-solves.
///
/// On return `node` is the last LP that decided (`Optimal`, or a Farkas-certified
/// `Infeasible`) with its `bound` raised to the best safe bound any round proved,
/// and the returned cut list is exactly the cut block of that LP. Stops early when a
/// round finds nothing violated, when the LP objective stalls, or when an LP decides
/// nothing (that round's cuts are dropped). `incumbent` scales what counts as violated and
/// as a gain ([`cut_unit`]). Returns the cuts and the counts in [`SeparationOut`].
#[allow(clippy::too_many_arguments)]
fn separation_loop(
    spec: &SpatialKernelSpec,
    (lo, hi): (&[f64], &[f64]),
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    forms: &[ConvexQuadForm],
    uni_atoms: &[UniAtom],
    uni_rounds: usize,
    rounds: usize,
    node: &mut SpatialNodeResult,
    inherited: &NodeCuts,
    n_lp_solves: &mut usize,
    n_node_pivots: &mut usize,
    tol_robust: bool,
    incumbent: Option<f64>,
) -> SeparationOut {
    use crate::lp::basis::BASIC;
    let mut cuts: Vec<FixedRow> = inherited.rows.as_ref().clone();
    // #2686: each cut's scope, aligned with `cuts` (a tangent is local).
    let mut local: Vec<bool> = inherited.local.as_ref().clone();
    let mut best_bound = node.bound;
    let mut done = 0usize;
    let mut added = 0usize;
    // Rounds with the tangents on that were kept (raised the LP or proved the
    // node infeasible).
    let mut uni_kept = 0usize;
    let mut undone = false;
    // Kept rounds and cuts of the univariate tangents, counted apart from the
    // convex forms' and norms' (`done` / `added`).
    let mut uni_done = 0usize;
    let mut uni_added = 0usize;
    let mut objs: Vec<f64> = Vec::new();
    for round in 0..rounds {
        let uni_atoms: &[UniAtom] = if round < uni_rounds { uni_atoms } else { &[] };
        if node.status != LpStatus::Optimal {
            break;
        }
        objs.push(node.obj);
        let unit = cut_unit(config, incumbent, node.obj);
        let least = 1e-6 * unit; // of a cut's violation, and of the round's gain
        if round < uni_rounds && !uni_tail_pays(&objs, unit) {
            break;
        }
        if crate::clock::over(opts.deadline) {
            break;
        }
        // Each cut with whether it is a univariate tangent.
        let new: Vec<(FixedRow, bool)> = if spec.norm_terms.is_empty() && uni_atoms.is_empty() {
            separate_round(forms, &node.x, least, config.max_cuts_per_round)
                .into_iter()
                .map(|r| (r, false))
                .collect()
        } else {
            // #2421: the norms' tangents at the LP point, ranked with the quadratic
            // forms' cuts by violation.
            let all: Vec<((FixedRow, bool), f64, Option<usize>)> = forms
                .iter()
                .filter_map(|f| {
                    f.separate(&node.x, least)
                        .map(|(r, v)| ((r, false), v, Some(f.source)))
                })
                .chain(spec.norm_terms.iter().filter_map(|t| {
                    t.separate(&node.x, &spec.global_lo, &spec.global_hi, least)
                        .map(|(r, v)| ((r, false), v, None))
                }))
                // The univariate tangents hold on this node's box (the children
                // inherit cuts, and their boxes are sub-boxes of it).
                .chain(
                    uni_atoms
                        .iter()
                        .filter_map(|a| a.separate(&node.x, lo, hi, least))
                        .map(|(r, v)| ((r, true), v, None)),
                )
                .collect();
            truncate_by_group(all, config.max_cuts_per_round)
        };
        if new.is_empty() {
            break;
        }
        let k = new.len();
        let k_uni = new.iter().filter(|(_, uni)| *uni).count();
        let k_other = k - k_uni;
        let mut warm = node.basis.clone();
        let n_total = warm.col_status.len();
        warm.col_status.extend(std::iter::repeat_n(BASIC, k));
        warm.basic_vars.extend(n_total..n_total + k);
        let base_len = cuts.len();
        local.extend(new.iter().map(|(_, uni)| *uni));
        cuts.extend(new.into_iter().map(|(r, _)| r));
        let next = solve_spatial_node_tol(
            spec,
            lo,
            hi,
            false,
            opts,
            Some(&warm),
            &cuts,
            config.node_lp_slack_retry,
            tol_robust,
        );
        *n_lp_solves += next.n_lp_solves;
        *n_node_pivots += next.n_pivots;
        match next.status {
            LpStatus::Optimal => {
                let stalled = next.obj - node.obj <= least * node.obj.abs().max(1.0);
                best_bound = best_bound.max(next.bound);
                if stalled && round < uni_rounds {
                    // With the tangents on, a round that does not raise the LP
                    // objective is undone: its rows only move the LP point among
                    // alternative optima, which re-steers branching, and the
                    // children would inherit them. Its bound still counts (its
                    // rows are valid). Without the tangents the round is kept as
                    // before.
                    cuts.truncate(base_len);
                    local.truncate(base_len);
                    undone = true;
                    break;
                }
                uni_kept += usize::from(round < uni_rounds);
                done += usize::from(k_other > 0);
                added += k_other;
                uni_done += usize::from(k_uni > 0);
                uni_added += k_uni;
                // The re-solve skips OBBT; keep the first solve's tightenings. It
                // is also always warm, so keep the first solve's warm-start record:
                // that is what `n_warm_starts` reports (the inherited basis).
                let tightened = std::mem::take(&mut node.tightened);
                let (ws, wm) = (node.warm_started, node.warm_shape_mismatch);
                *node = next;
                node.tightened = tightened;
                node.warm_started = ws;
                node.warm_shape_mismatch = wm;
                if stalled {
                    break;
                }
            }
            LpStatus::Infeasible => {
                // A verified Farkas ray over valid rows: the region holds no
                // feasible point.
                done += usize::from(k_other > 0);
                added += k_other;
                uni_done += usize::from(k_uni > 0);
                uni_added += k_uni;
                uni_kept += usize::from(round < uni_rounds);
                let (ws, wm) = (node.warm_started, node.warm_shape_mismatch);
                *node = next;
                node.warm_started = ws;
                node.warm_shape_mismatch = wm;
                return SeparationOut {
                    cuts: NodeCuts::new(cuts, local),
                    rounds: done,
                    added,
                    uni_rounds: uni_done,
                    uni_added,
                    uni_kept,
                    undone,
                };
            }
            LpStatus::Unbounded | LpStatus::IterLimit | LpStatus::Numerical => {
                cuts.truncate(base_len);
                local.truncate(base_len);
                break;
            }
        }
    }
    node.bound = best_bound;
    SeparationOut {
        cuts: NodeCuts::new(cuts, local),
        rounds: done,
        added,
        uni_rounds: uni_done,
        uni_added,
        uni_kept,
        undone,
    }
}

/// Most principal-minor cuts one round adds.
const MINOR_CUTS_PER_ROUND: usize = 500;
/// Rounds in a row that may leave the LP objective unmoved before the minor loop
/// stops. The first rounds often only move the LP point: on MINLPLib powerflow0014r
/// the root LP stays at 0 for at least 3 rounds and is at 7443.9 after 40.
const MINOR_STALL_ROUNDS: usize = 12;
/// Pivots the minor loop may spend, as a multiple of the first root LP's rows and
/// columns. A deterministic budget, so the search stays reproducible.
const MINOR_PIVOT_FACTOR: usize = 20;

/// #2896: separate principal-minor cuts ([`crate::bnb::minor_cuts`]) at the root.
///
/// Unlike [`separation_loop`], a round that leaves the LP objective unmoved does not
/// end the loop at once ([`MINOR_STALL_ROUNDS`]), but the rounds after the last one that
/// raised it are undone: their rows only move the LP point among alternative optima.
/// So `node` and the returned cuts are those of the last improving round, reduced to
/// the binding rows, and a model the cuts do nothing for is left as it was. Every LP
/// here is a relaxation over valid rows, so the best safe bound seen is kept, and a
/// Farkas-certified `Infeasible` is the node's verdict.
#[allow(clippy::too_many_arguments)]
fn minor_cut_loop(
    spec: &SpatialKernelSpec,
    (lo, hi): (&[f64], &[f64]),
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    blocks: &[MinorBlock],
    node: &mut SpatialNodeResult,
    inherited: NodeCuts,
    n_lp_solves: &mut usize,
    n_node_pivots: &mut usize,
    tol_robust: bool,
) -> NodeCuts {
    use crate::lp::basis::BASIC;
    if blocks.is_empty() || node.status != LpStatus::Optimal {
        return inherited;
    }
    let budget = MINOR_PIVOT_FACTOR.saturating_mul(node.basis.col_status.len());
    let mut spent = 0usize;
    let mut best_bound = node.bound;
    let mut kept = inherited;
    let mut cuts = kept.clone();
    let mut cur = node.clone();
    let mut stalls = 0usize;
    for _ in 0..config.minor_cut_rounds_root {
        if spent > budget || crate::clock::over(opts.deadline) {
            break;
        }
        let new = separate_minors(blocks, &cur.x, 1e-6, MINOR_CUTS_PER_ROUND);
        if new.is_empty() {
            break;
        }
        let mut warm = cur.basis.clone();
        let n_total = warm.col_status.len();
        warm.col_status
            .extend(std::iter::repeat_n(BASIC, new.len()));
        warm.basic_vars.extend(n_total..n_total + new.len());
        let mut rows = cuts.rows.as_ref().clone();
        let mut local = cuts.local.as_ref().clone();
        local.extend(std::iter::repeat_n(false, new.len()));
        rows.extend(new);
        let next = solve_spatial_node_tol(
            spec,
            lo,
            hi,
            false,
            opts,
            Some(&warm),
            &rows,
            config.node_lp_slack_retry,
            tol_robust,
        );
        *n_lp_solves += next.n_lp_solves;
        *n_node_pivots += next.n_pivots;
        spent += next.n_pivots;
        cuts = NodeCuts::new(rows, local);
        // The re-solve skips OBBT and is always warm; the node keeps the first
        // solve's record of both, as in `separation_loop`.
        let adopt = |node: &mut SpatialNodeResult, next: SpatialNodeResult| {
            let tightened = std::mem::take(&mut node.tightened);
            let (ws, wm) = (node.warm_started, node.warm_shape_mismatch);
            *node = next;
            node.tightened = tightened;
            node.warm_started = ws;
            node.warm_shape_mismatch = wm;
        };
        match next.status {
            LpStatus::Optimal => {
                best_bound = best_bound.max(next.bound);
                cur = next;
                if cur.obj - node.obj > 1e-6 * node.obj.abs().max(1.0) {
                    stalls = 0;
                    let (rows, basis) = binding_cuts(spec.n_cols, &cuts, cur.basis.clone(), true);
                    if let Some(basis) = basis {
                        cuts = rows;
                        cur.basis = basis;
                    }
                    kept = cuts.clone();
                    adopt(node, cur.clone());
                } else {
                    stalls += 1;
                    if stalls >= MINOR_STALL_ROUNDS {
                        break;
                    }
                }
            }
            LpStatus::Infeasible => {
                adopt(node, next);
                return cuts;
            }
            LpStatus::Unbounded | LpStatus::IterLimit | LpStatus::Numerical => break,
        }
    }
    node.bound = best_bound;
    kept
}

/// Test instrument: what the first strong-branching pass of a tree sized itself by, before
/// any clamp, and an artificial delay in [`mip_cut_loop`]. Per thread, as the tree is.
#[cfg(test)]
pub(crate) mod strong_branch_probe {
    use std::cell::Cell;
    use std::time::Duration;

    thread_local! {
        static DELAY: Cell<Duration> = const { Cell::new(Duration::ZERO) };
        static FIRST: Cell<Option<(usize, Duration, Duration)>> = const { Cell::new(None) };
    }

    /// Clear the record and delay every later cut loop on this thread by `d`.
    pub(crate) fn arm(d: Duration) {
        DELAY.set(d);
        FIRST.set(None);
    }
    /// `(pivots, search time, node time)` of the first pass since [`arm`].
    pub(crate) fn first() -> Option<(usize, Duration, Duration)> {
        FIRST.get()
    }
    pub(super) fn record(pivots: usize, search: Duration, node: Duration) {
        if FIRST.get().is_none() {
            FIRST.set(Some((pivots, search, node)));
        }
    }
    pub(super) fn delay() {
        if !DELAY.get().is_zero() {
            std::thread::sleep(DELAY.get());
        }
    }
}

/// Test instrument for #1296: a wrong bound put into a region of the tree on purpose, to
/// show that the search notices it. Per thread, as the tree is.
#[cfg(test)]
pub(crate) mod wrong_bound {
    use std::cell::{Cell, RefCell};

    /// Maps `(node number, its proved bound, the incumbent)` to the bound the node gets.
    type Raise = Box<dyn Fn(usize, f64, Option<f64>) -> f64>;

    thread_local! {
        static RAISE: RefCell<Option<Raise>> = const { RefCell::new(None) };
        static RAISED: Cell<usize> = const { Cell::new(0) };
    }

    /// Every later node of a tree on this thread has the bound `f` gives it.
    pub(crate) fn arm(f: impl Fn(usize, f64, Option<f64>) -> f64 + 'static) {
        RAISE.with(|r| *r.borrow_mut() = Some(Box::new(f)));
        RAISED.set(0);
    }
    /// Back to the trees' own bounds; how many nodes had a raised one.
    pub(crate) fn disarm() -> usize {
        RAISE.with(|r| r.borrow_mut().take());
        RAISED.get()
    }
    pub(super) fn apply(node: usize, bound: f64, incumbent: Option<f64>) -> f64 {
        RAISE.with(|r| match r.borrow().as_ref() {
            Some(f) => {
                let raised = f(node, bound, incumbent);
                if raised != bound {
                    RAISED.set(RAISED.get() + 1);
                }
                raised
            }
            None => bound,
        })
    }
}

/// Most c-MIR cuts one round adds, as a share of the root LP's rows and at least this many.
const MIP_CUTS_PER_ROUND_MIN: usize = 50;
/// Rounds in a row that may raise the LP objective by less than [`MIP_MIN_GAIN`] of its size
/// before the loop stops.
const MIP_STALL_ROUNDS: usize = 3;
/// See [`MIP_STALL_ROUNDS`].
const MIP_MIN_GAIN: f64 = 1e-4;
/// Pivots the loop may spend, as a multiple of the first root LP's rows and columns. A
/// deterministic budget, so the search stays reproducible.
const MIP_PIVOT_FACTOR: usize = 2;
/// Share of the time left the loop may spend, unless the search is `deterministic`: then it
/// ends on its rounds and pivots, and on the deadline only (role 1). Without that end a
/// deterministic MINLPLib watercontamination0202r spent 113 s of a 10 s limit here.
const MIP_TIME_SHARE: f64 = 0.1;
/// Share of the root gap (to the incumbent) the cuts must close to be kept. The rows cost
/// every node LP and re-steer branching, and a root they barely move does not pay for that
/// (#2904: on MINLPLib sfacloc2_4_95, 48 rows that left the root where it was cost the
/// certificate).
const MIP_MIN_GAP_SHARE: f64 = 0.2;
/// The same without an incumbent, as a share of the root objective's size.
const MIP_MIN_REL_GAIN: f64 = 0.01;

/// How long [`mip_cut_loop`] may run from `start`: [`MIP_TIME_SHARE`] of the time to the
/// deadline; no end when the tree is `deterministic` (a `trial`, whose deadline is a slice,
/// not the caller's) or has no deadline; and under [`crate::clock::determine`] the whole
/// time to the deadline, which is then the caller's (role 1).
fn mip_time_cap(
    deadline: Option<Instant>,
    start: Instant,
    deterministic: bool,
) -> Option<Duration> {
    let left = deadline?.saturating_duration_since(start);
    match (crate::clock::is_deterministic(), deterministic) {
        (true, _) => Some(left),
        (false, true) => None,
        (false, false) => Some(left.mul_f64(MIP_TIME_SHARE)),
    }
}

/// #2904: separate c-MIR cuts of the root LP ([`crate::bnb::kernel_mip_cuts`]).
///
/// Same contract as [`minor_cut_loop`]: the rounds after the last one that raised the LP
/// objective are undone, and `node` and the returned cuts are those of that round reduced to
/// the binding rows. When they close too little of the root gap ([`MIP_MIN_GAP_SHARE`]) the
/// whole loop is undone, its bound included: node order and pseudocosts read that bound, so
/// keeping it would give a different search with no cut to pay for it (MINLPLib
/// sfacloc2_2_80 lost its certificate that way). The cuts read the envelope rows of
/// `(lo, hi)`, so they are marked local to that box.
#[allow(clippy::too_many_arguments)]
fn mip_cut_loop(
    spec: &SpatialKernelSpec,
    (lo, hi): (&[f64], &[f64]),
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    node: &mut SpatialNodeResult,
    inherited: NodeCuts,
    incumbent: Option<f64>,
    n_lp_solves: &mut usize,
    n_node_pivots: &mut usize,
    tol_robust: bool,
) -> NodeCuts {
    use crate::lp::basis::BASIC;
    if node.status != LpStatus::Optimal || !spec.integrality.iter().any(|&i| i) {
        return inherited;
    }
    #[cfg(test)]
    strong_branch_probe::delay();
    let budget = MIP_PIVOT_FACTOR.saturating_mul(node.basis.col_status.len());
    let t_start = Instant::now();
    let time_cap = mip_time_cap(opts.deadline, t_start, config.deterministic);
    let mut spent = 0usize;
    let mut best_bound = node.bound;
    let before = (node.clone(), inherited.clone());
    let mut kept = inherited;
    let mut cuts = kept.clone();
    let mut cur = node.clone();
    let mut stalls = 0usize;
    for _ in 0..config.mip_cut_rounds_root {
        if spent > budget || time_cap.is_some_and(|cap| t_start.elapsed() >= cap) {
            break;
        }
        let lp = assemble_node_lp_with_cuts(spec, lo, hi, &cuts);
        let per_round = MIP_CUTS_PER_ROUND_MIN.max(lp.m / 10);
        let new = separate_mip_cuts(
            &lp,
            spec.n_cols,
            &spec.integrality,
            &cur.x,
            &cur.basis,
            per_round,
            time_cap.map(|cap| t_start + cap),
        );
        if new.is_empty() {
            break;
        }
        let mut warm = cur.basis.clone();
        warm.dse = None;
        let n_total = warm.col_status.len();
        warm.col_status
            .extend(std::iter::repeat_n(BASIC, new.len()));
        warm.basic_vars.extend(n_total..n_total + new.len());
        let mut rows = cuts.rows.as_ref().clone();
        let mut local = cuts.local.as_ref().clone();
        local.extend(std::iter::repeat_n(true, new.len()));
        rows.extend(new);
        let next = solve_spatial_node_tol(
            spec,
            lo,
            hi,
            false,
            opts,
            Some(&warm),
            &rows,
            config.node_lp_slack_retry,
            tol_robust,
        );
        *n_lp_solves += next.n_lp_solves;
        *n_node_pivots += next.n_pivots;
        spent += next.n_pivots;
        cuts = NodeCuts::new(rows, local);
        let adopt = |node: &mut SpatialNodeResult, next: SpatialNodeResult| {
            let tightened = std::mem::take(&mut node.tightened);
            let (ws, wm) = (node.warm_started, node.warm_shape_mismatch);
            *node = next;
            node.tightened = tightened;
            node.warm_started = ws;
            node.warm_shape_mismatch = wm;
        };
        match next.status {
            LpStatus::Optimal => {
                best_bound = best_bound.max(next.bound);
                let gain = next.obj - cur.obj;
                cur = next;
                let (rows, basis) = binding_cuts(spec.n_cols, &cuts, cur.basis.clone(), true);
                if let Some(basis) = basis {
                    cuts = rows;
                    cur.x.truncate(spec.n_cols);
                    cur.basis = basis;
                    // The slacks of the rows that are left, in their new positions.
                    let lp = assemble_node_lp_with_cuts(spec, lo, hi, &cuts);
                    cur.x.extend(row_slacks(&lp, spec.n_cols, &cur.x));
                }
                if gain > MIP_MIN_GAIN * cur.obj.abs().max(1.0) {
                    stalls = 0;
                } else {
                    stalls += 1;
                }
                if cur.obj - node.obj > 1e-6 * node.obj.abs().max(1.0) {
                    kept = cuts.clone();
                    adopt(node, cur.clone());
                }
                if stalls >= MIP_STALL_ROUNDS {
                    break;
                }
            }
            LpStatus::Infeasible => {
                adopt(node, next);
                return cuts;
            }
            LpStatus::Unbounded | LpStatus::IterLimit | LpStatus::Numerical => break,
        }
    }
    let gain = node.obj - before.0.obj;
    let needed = match incumbent {
        Some(inc) => MIP_MIN_GAP_SHARE * (inc - before.0.obj),
        None => MIP_MIN_REL_GAIN * before.0.obj.abs().max(1.0),
    };
    if gain < needed {
        *node = before.0;
        return before.1;
    }
    // Every LP solved here is over valid rows, so the best safe bound holds.
    node.bound = best_bound;
    kept
}

/// Add the rows that the caller writes for this node ([`caller_cuts`]).
///
/// They hold at every solution, so each LP here is a relaxation and the best safe bound of them
/// counts. `node` and the returned cuts are those of the last LP that decided.
#[allow(clippy::too_many_arguments)]
fn caller_cut_loop(
    spec: &SpatialKernelSpec,
    (lo, hi): (&[f64], &[f64]),
    config: &SpatialTreeConfig,
    opts: &SimplexOptions,
    (asking, number, inherited_bound): (&Asking, usize, f64),
    node: &mut SpatialNodeResult,
    inherited: NodeCuts,
    (n_lp_solves, n_node_pivots): (&mut usize, &mut usize),
    tol_robust: bool,
) -> NodeCuts {
    use crate::lp::basis::BASIC;
    let rounds = match number {
        1 => caller_cuts::ROOT_ROUNDS,
        _ => caller_cuts::NODE_ROUNDS,
    };
    let mut best_bound = node.bound;
    let mut cuts = inherited;
    let mut idle = 0;
    for _ in 0..rounds {
        if node.status != LpStatus::Optimal || crate::clock::over(opts.deadline) {
            break;
        }
        let bound = best_bound.max(inherited_bound);
        let mut new = asking.rows(&node.x, (lo, hi), bound, number - 1);
        // One that is there and still broken by a little.
        new.retain(|r| !cuts.contains(r));
        if new.is_empty() {
            break;
        }
        let k = new.len();
        let mut warm = node.basis.clone();
        let n_total = warm.col_status.len();
        warm.col_status.extend(std::iter::repeat_n(BASIC, k));
        warm.basic_vars.extend(n_total..n_total + k);
        let mut rows = cuts.rows.as_ref().clone();
        let mut local = cuts.local.as_ref().clone();
        local.extend(std::iter::repeat_n(false, k));
        rows.extend(new);
        let next = solve_spatial_node_tol(
            spec,
            lo,
            hi,
            false,
            opts,
            Some(&warm),
            &rows,
            config.node_lp_slack_retry,
            tol_robust,
        );
        *n_lp_solves += next.n_lp_solves;
        *n_node_pivots += next.n_pivots;
        let decided = matches!(next.status, LpStatus::Optimal | LpStatus::Infeasible);
        if !decided {
            break;
        }
        cuts = NodeCuts::new(rows, local);
        best_bound = best_bound.max(next.bound);
        let before = node.obj;
        // The first solve's record of what only it did, as in `separation_loop`.
        let tightened = std::mem::take(&mut node.tightened);
        let (ws, wm) = (node.warm_started, node.warm_shape_mismatch);
        *node = next;
        node.tightened = tightened;
        node.warm_started = ws;
        node.warm_shape_mismatch = wm;
        if node.status == LpStatus::Infeasible {
            return cuts;
        }
        if !caller_cuts::pays(before, node.obj, &mut idle) {
            break;
        }
    }
    node.bound = best_bound;
    cuts
}

/// `b - A x` over the structural columns of `lp`.
fn row_slacks(lp: &AssembledLp, n_cols: usize, x: &[f64]) -> Vec<f64> {
    let mut s = lp.b.clone();
    let (ptr, idx, val) = lp.sp.raw();
    for j in 0..n_cols {
        for k in ptr[j]..ptr[j + 1] {
            s[idx[k]] -= val[k] * x[j];
        }
    }
    s
}

/// #1962: the cuts a node hands its children -- those whose slack is NONBASIC
/// (binding) in its final basis -- and, when `keep_basis`, that basis restricted to
/// the kept rows. A dropped cut's slack is basic, so removing the row and its slack
/// together leaves a square basis over the remaining rows with the same basic
/// structurals: still the node's optimal vertex, now of the smaller LP.
fn binding_cuts(
    n_cols: usize,
    cuts: &NodeCuts,
    basis: Basis,
    keep_basis: bool,
) -> (NodeCuts, Option<Basis>) {
    use crate::lp::basis::BASIC;
    if cuts.is_empty() {
        return (cuts.clone(), keep_basis.then_some(basis));
    }
    let m = basis.basic_vars.len();
    let n_total = basis.col_status.len();
    // A basis that does not span this node's rows (an undecided LP has none):
    // hand down the cuts unchanged and no basis.
    if n_total != n_cols + m || m < cuts.len() {
        return (cuts.clone(), None);
    }
    let first = n_cols + m - cuts.len(); // slack column of the first cut row
    let keep: Vec<bool> = (0..cuts.len())
        .map(|t| basis.col_status[first + t] != BASIC)
        .collect();
    if keep.iter().all(|&k| k) {
        return (cuts.clone(), keep_basis.then_some(basis));
    }
    let kept: Vec<FixedRow> = cuts
        .iter()
        .zip(keep.iter())
        .filter(|(_, &k)| k)
        .map(|(c, _)| c.clone())
        .collect();
    let kept_local: Vec<bool> = cuts
        .local
        .iter()
        .zip(keep.iter())
        .filter(|(_, &k)| k)
        .map(|(&l, _)| l)
        .collect();
    let basis = keep_basis.then(|| {
        let mut col_status = basis.col_status[..first].to_vec();
        col_status.extend(
            (0..cuts.len())
                .filter(|&t| keep[t])
                .map(|t| basis.col_status[first + t]),
        );
        // Every cut slack still basic is a dropped one; nothing else moves.
        let basic_vars = basis
            .basic_vars
            .into_iter()
            .filter(|&c| c < first)
            .collect();
        Basis {
            dse: None,
            col_status,
            basic_vars,
        }
    });
    (NodeCuts::new(kept, kept_local), basis)
}

/// Whether some term is worth more at `x` than a column of the LP can hold.
fn past_the_lp(spec: &SpatialKernelSpec, x: &[f64]) -> bool {
    let far = |v: f64| v.abs() >= LP_INF;
    let on = |cols: &[usize], coeffs: &[f64], c: f64| c + dot_form(cols, coeffs, x);
    (spec.terms.iter()).any(|t| term_true_value(t, x).is_some_and(far))
        || (spec.uni_terms.iter()).any(|t| t.true_value(x).is_some_and(far))
        || (spec.blf_terms.iter()).any(|t| {
            far(on(&t.a_cols, &t.a_coeffs, t.a_const) * on(&t.b_cols, &t.b_coeffs, t.b_const))
        })
}

/// The largest McCormick gap `|x_aux − f(operands)|` over every lifted term at `x`
/// (`inf` when a term cannot be evaluated there) -- the acceptance test's measure.
fn max_term_gap(spec: &SpatialKernelSpec, x: &[f64]) -> f64 {
    let mut worst = 0.0f64;
    for t in &spec.terms {
        let gap = match term_true_value(t, x) {
            Some(v) => (x[t.aux_col()] - v).abs(),
            None => f64::INFINITY,
        };
        worst = worst.max(gap);
    }
    for t in &spec.blf_terms {
        let a_val = t.a_const + dot_form(&t.a_cols, &t.a_coeffs, x);
        let b_val = t.b_const + dot_form(&t.b_cols, &t.b_coeffs, x);
        worst = worst.max((x[t.w] - a_val * b_val).abs());
    }
    for t in &spec.uni_terms {
        worst = worst.max(match t.true_value(x) {
            Some(v) => (x[t.w] - v).abs(),
            None => f64::INFINITY,
        });
    }
    if worst.is_nan() {
        f64::INFINITY
    } else {
        worst
    }
}

/// [`max_term_gap`] with each gap relative to `max(1, |true value|)`.
fn max_rel_term_gap(spec: &SpatialKernelSpec, x: &[f64]) -> f64 {
    let rel = |w: f64, v: f64| (w - v).abs() / v.abs().max(1.0);
    let mut worst = 0.0f64;
    let mut take = |gap: f64| {
        worst = if gap.is_nan() {
            f64::INFINITY
        } else {
            worst.max(gap)
        }
    };
    for t in &spec.terms {
        take(term_true_value(t, x).map_or(f64::INFINITY, |v| rel(x[t.aux_col()], v)));
    }
    for t in &spec.blf_terms {
        let a_val = t.a_const + dot_form(&t.a_cols, &t.a_coeffs, x);
        let b_val = t.b_const + dot_form(&t.b_cols, &t.b_coeffs, x);
        take(rel(x[t.w], a_val * b_val));
    }
    for t in &spec.uni_terms {
        take(t.true_value(x).map_or(f64::INFINITY, |v| rel(x[t.w], v)));
    }
    worst
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// `Σ coeffs[k] * x[cols[k]]` — the value of a sparse affine form's linear part.
fn dot_form(cols: &[usize], coeffs: &[f64], x: &[f64]) -> f64 {
    cols.iter()
        .zip(coeffs.iter())
        .map(|(&c, &a)| a * x[c])
        .sum()
}

/// From here on no term has a relaxation that reads a side of the box: their `_BIG`.
pub const NO_SIDE: f64 = 1e19;

/// `lo..hi` with an infinity for a side at `none` or past it, and for one at the LP's own infinity
/// in any case: `1 / y` over `[-1.8, 1e20]` was split at `3.75e19`, then at `1.4e19`, and all that
/// mattered of it stayed in one child, with the bound of its parent.
fn sides(lo: f64, hi: f64, none: f64) -> (f64, f64) {
    let none = none.min(LP_INF);
    let l = if lo <= -none { f64::NEG_INFINITY } else { lo };
    let h = if hi >= none { f64::INFINITY } else { hi };
    (l, h)
}

/// Pull a split point strictly inside `(lo, hi)` so both children are nonempty; if
/// `p` sits at a bound, use the midpoint.
///
/// An OPEN side (`lo = -inf` or `hi = +inf`) has no midpoint, and `0.5 * (lo + hi)`
/// is infinite there. Such a column gets the #1869 rule the Python tree's
/// `select_unbounded_branch` uses: `lo + 2 max(1, |lo|, |p|)` for `[lo, inf)`, the
/// mirror for `(-inf, hi]`, and `p` (or 0) for a free column. The point is finite and
/// strictly inside, so the children still cover the parent; it grows geometrically on
/// re-splits of the open child, so the finite children cover any bounded region in
/// finitely many splits.
///
/// A side at `none` or past it is open here too ([`SpatialTreeConfig::no_side`]).
fn clamp_interior(p: f64, lo: f64, hi: f64, none: f64) -> f64 {
    let (l, h) = sides(lo, hi, none);
    if !(l.is_finite() && h.is_finite()) {
        // `p` can be such a side itself, and then says nothing.
        let at = [p, f64::NAN].map(|p| open_split_point(p, l, h));
        if let Some(&at) = at.iter().find(|&&at| at > lo && at < hi) {
            return at;
        }
    }
    let eps = 1e-9 * (1.0 + (hi - lo).abs());
    if p <= lo + eps || p >= hi - eps {
        0.5 * (lo + hi)
    } else {
        p
    }
}

/// How much of `[lo, hi]` a split at `p` takes from the down child (what is above `p`) and from
/// the up child (what is below), for the spatial pseudocosts. An open side counts as the other
/// one does, or as `max(1, |p|)` where both are open: read as `1e20`, one open column's estimate
/// was `1e18` times every other's, which then all came to nothing in the score, and the search
/// split a column `3e-9` wide for 20,000 nodes.
fn cut_off(p: f64, lo: f64, hi: f64, none: f64) -> (f64, f64) {
    match sides(lo, hi, none) {
        (f64::NEG_INFINITY, f64::INFINITY) => (p.abs().max(1.0), p.abs().max(1.0)),
        (f64::NEG_INFINITY, hi) => (hi - p, hi - p),
        (lo, f64::INFINITY) => (p - lo, p - lo),
        (lo, hi) => (hi - p, p - lo),
    }
}

/// The #1869 split point for a column with at least one open side (see
/// [`clamp_interior`]). `p` is the caller's point (an LP value, a pulled point, or a
/// non-finite midpoint), used only for its magnitude when it is finite.
fn open_split_point(p: f64, lo: f64, hi: f64) -> f64 {
    let mag = if p.is_finite() { p.abs() } else { 0.0 };
    if lo.is_finite() {
        lo + 2.0 * 1f64.max(lo.abs()).max(mag)
    } else if hi.is_finite() {
        hi - 2.0 * 1f64.max(hi.abs()).max(mag)
    } else if p.is_finite() {
        p
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::spatial_kernel::FixedRow;

    /// A deterministic cut loop gives up its share of the time, not the deadline (#2610):
    /// without one it ran 113 s of a 10 s limit on MINLPLib watercontamination0202r. A
    /// `trial` tree, whose deadline is a slice of a race, keeps no cap (as before #2610).
    #[test]
    fn a_deterministic_cut_loop_still_ends_at_the_deadline() {
        let start = Instant::now();
        let deadline = start + Duration::from_secs(10);
        let cap = |trial| mip_time_cap(Some(deadline), start, trial);
        assert_eq!(cap(false), Some(Duration::from_secs(1)));
        assert_eq!(cap(true), None, "a trial has no cap");
        {
            let _det = crate::clock::determine(true, Some(Duration::from_secs(10)));
            assert_eq!(cap(true), Some(Duration::from_secs(10)));
            assert_eq!(cap(false), Some(Duration::from_secs(10)));
            assert_eq!(mip_time_cap(None, start, true), None);
        }
        assert_eq!(mip_time_cap(None, start, false), None);
    }

    /// #2911: a pass pays once 128 more nodes fit in the time left, not 512. MINLPLib
    /// cecil_13 (30 s) averages about 0.1 s a node over its first nodes, primal hooks
    /// included, which the 512 test read as too few nodes to come.
    #[test]
    fn strong_branching_needs_128_nodes_left_2911() {
        let ms = Duration::from_millis;
        let left = Duration::from_secs(25);
        let lp = ms(9);
        assert!(strong_branching_affordable(ms(1000), 10, lp, left));
        // 128 nodes at 0.25 s do not fit in 25 s.
        assert!(!strong_branching_affordable(ms(2500), 10, lp, left));
        // Sixteen child LPs at 0.1 s are more than 1/32 of 25 s, however cheap the nodes.
        assert!(!strong_branching_affordable(ms(10), 10, ms(100), left));
        // No node yet: the time spent counts as one node's.
        assert!(!strong_branching_affordable(ms(250), 0, lp, left));
        assert!(strong_branching_affordable(ms(100), 0, lp, left));
    }

    /// An open side has no midpoint: the split is the #1869 point, finite and
    /// strictly inside, growing with the bound and the LP value.
    #[test]
    fn open_box_split_point_is_finite_and_interior() {
        let inf = f64::INFINITY;
        assert_eq!(clamp_interior(0.5 * (0.0 + inf), 0.0, inf, inf), 2.0);
        assert_eq!(clamp_interior(7.0, 3.0, inf, inf), 3.0 + 14.0);
        assert_eq!(clamp_interior(f64::NAN, -inf, -5.0, inf), -15.0);
        assert_eq!(clamp_interior(4.0, -inf, inf, inf), 4.0);
        assert_eq!(clamp_interior(inf, -inf, inf, inf), 0.0);
        for (p, lo, hi) in [(1e3, 0.0, inf), (-2.0, -inf, 10.0), (0.0, -inf, inf)] {
            let at = clamp_interior(p, lo, hi, inf);
            assert!(at.is_finite() && at > lo && at < hi, "{at} in ({lo}, {hi})");
        }
        // The LP layer writes no bound as 1e20, Python's models as 9.999e19: the midpoint of
        // such a side was 5e19, and no term has a relaxation in either child.
        for far in [1e20, 9.999e19, 1e19] {
            assert_eq!(clamp_interior(0.5 * far, 0.0, far, NO_SIDE), 2.0);
            assert_eq!(clamp_interior(far, 0.0, far, NO_SIDE), 2.0);
            assert_eq!(clamp_interior(7.0, 3.0, far, NO_SIDE), 17.0);
            assert_eq!(clamp_interior(f64::NAN, -far, -5.0, NO_SIDE), -15.0);
            assert_eq!(clamp_interior(4.0, -far, far, NO_SIDE), 4.0);
            // For the kernel route of `Model.solve()` it stays a number like any other, but for the
            // infinity of the LP.
            let at = if far == LP_INF { 2.0 } else { 0.5 * far };
            assert_eq!(clamp_interior(0.0, 0.0, far, inf), at);
            let config = SpatialTreeConfig {
                no_side: NO_SIDE,
                ..SpatialTreeConfig::default()
            };
            assert_eq!(spatial_split_point(7.0, 3.0, far, &config), 17.0);
            assert_eq!(spatial_split_point(4.0, -far, far, &config), 4.0);
        }
        // Finite boxes are untouched, and so is one that begins that far out.
        assert_eq!(clamp_interior(0.0, 0.0, 1e18, NO_SIDE), 0.5e18);
        assert_eq!(clamp_interior(2e19, 1e19, 3e19, NO_SIDE), 2e19);
        assert_eq!(clamp_interior(1.0, 0.0, 4.0, NO_SIDE), 1.0);
        assert_eq!(clamp_interior(0.0, 0.0, 4.0, NO_SIDE), 2.0);
    }

    /// `1 / (2 x - 3)` is split at 1.5 while that is inside the box, whatever the LP says; a
    /// function without a pole, or of several columns, does not ask for it.
    #[test]
    fn a_column_is_split_at_the_pole_of_its_functions() {
        let term = |cols: &[usize], coeffs: &[f64], cst: f64, atom| UniTerm {
            cols: cols.to_vec(),
            coeffs: coeffs.to_vec(),
            cst,
            w: 3,
            atom,
            branch_through: false,
        };
        let pow = mc::Univariate::Pow;
        let spec = SpatialKernelSpec {
            uni_terms: vec![
                term(&[0], &[2.0], -3.0, pow(-1.0)),
                term(&[1], &[1.0], -1.0, pow(3.0)),
                term(&[1, 2], &[1.0, 1.0], -1.0, pow(-1.0)),
                term(&[2], &[-1.0], 0.0, pow(-3.0)),
            ],
            ..xy_min_spec()
        };
        let cfg = SpatialTreeConfig::default();
        let split = |j: usize, x: f64, lo: f64, hi: f64| {
            let at = |v: f64| [v; 4];
            let (x, lo, hi) = (at(x), at(lo), at(hi));
            let found = column_split_point(&spec, j, &x, &lo, &hi, &cfg);
            assert_eq!(
                found,
                fallback_split_point(&spec, j, &x, &lo, &hi, &cfg),
                "{j}"
            );
            found
        };
        assert_eq!(split(0, 0.7, 0.0, 4.0), 1.5);
        assert_eq!(split(0, 0.7, 0.0, f64::INFINITY), 1.5);
        assert_eq!(split(2, 0.7, -1e-12, 4.0), 0.0);
        // Once: at an end of the box it is not inside.
        assert_eq!(split(0, 0.7, 0.0, 1.5), 0.7);
        assert_eq!(split(0, 2.5, 1.5, 4.0), 2.5);
        assert_eq!(split(1, 0.7, 0.0, 4.0), 0.7);
    }

    /// The LP's infinity, `1e20`, is an open side in every rule that reads a width, also where
    /// `no_side` is none: a split halfway to it leaves all of the column in one child.
    #[test]
    fn an_end_at_the_lps_infinity_is_open() {
        let inf = f64::INFINITY;
        let cfg = SpatialTreeConfig {
            spatial_midpull: 0.75,
            ..SpatialTreeConfig::default()
        };
        for (lo, hi) in [(-1.8, 1e20), (-1e20, 3.0), (-1e20, 1e20), (2.0, 4.2e20)] {
            let (l, h) = sides(lo, hi, inf);
            assert_eq!((l == -inf, h == inf), (lo <= -LP_INF, hi >= LP_INF));
            for x in [2.5, 1e19] {
                let split = |l, h| spatial_split_point(x, l, h, &cfg);
                assert_eq!(split(lo, hi), split(l, h));
                assert_eq!(clamp_interior(x, lo, hi, inf), clamp_interior(x, l, h, inf));
                assert_eq!(cut_off(x, lo, hi, inf), cut_off(x, l, h, inf));
            }
            assert_eq!(root_width(lo, hi, inf), 1.0);
        }
        // The column of `1 / u` was split at 3.75e19.
        assert!((spatial_split_point(2.5, -1.8, 1e20, &cfg) - 3.2).abs() < 1e-12);
        // What a split takes from the down child, and from the up child.
        assert_eq!(cut_off(1.0, 0.0, 4.0, inf), (3.0, 1.0));
        assert_eq!(cut_off(1.0, -2.0, inf, inf), (3.0, 3.0));
        assert_eq!(cut_off(1.0, -inf, 5.0, inf), (4.0, 4.0));
        assert_eq!(cut_off(-7.0, -inf, inf, inf), (7.0, 7.0));
        // 9e19 is a number, but where `no_side` says otherwise.
        assert_eq!(root_width(-1.0, 9e19, inf), 9e19 + 1.0);
        assert_eq!(root_width(-1.0, 9e19, NO_SIDE), 1.0);
        assert_eq!(cut_off(1.0, -2.0, 9e19, NO_SIDE), (3.0, 3.0));
    }

    /// A share is split only where no other column is left.
    #[test]
    fn widest_original_col_leaves_shares_for_last() {
        let mut spec = xy_min_spec();
        let n = spec.n_orig;
        assert!(n >= 2);
        let root_w = vec![1.0; n];
        let lo = vec![0.0; spec.n_cols];
        let mut hi = vec![0.0; spec.n_cols];
        (hi[0], hi[1]) = (0.25, 1.0);
        let pick = |spec: &SpatialKernelSpec, hi: &[f64]| {
            widest_original_col(spec, &lo, hi, &root_w, 1e-9)
        };
        assert_eq!(pick(&spec, &hi), Some(1));
        spec.zeros = vec![(0, 0.0, 1)];
        assert_eq!(pick(&spec, &hi), Some(0));
        hi[0] = 0.0;
        assert_eq!(pick(&spec, &hi), Some(1));
        hi[1] = 0.0;
        assert_eq!(pick(&spec, &hi), None);
    }

    /// `r <= -1` is a row and `r` is 0 where the integer `b` is 1. The LP has a point there, and
    /// only a split at `b` shows that none of the model has `b = 1`.
    #[test]
    fn an_integer_with_a_share_that_is_not_zero_is_split() {
        let mut spec = xy_min_spec();
        let n = spec.n_cols;
        spec.integrality[0] = true;
        spec.zeros = vec![(0, 1.0, 1)];
        let (lo, mut hi) = (vec![0.0; n], vec![1.0; n]);
        let mut x = vec![0.0; n];
        let pick = |x: &[f64], hi: &[f64]| switch_of_a_share(&spec, x, &lo, hi, 1e-6);
        (x[0], x[1]) = (1.0, -3.0);
        assert_eq!(pick(&x, &hi), Some(0));
        x[1] = 1e-9;
        assert_eq!(pick(&x, &hi), None);
        (x[0], x[1]) = (0.0, -3.0);
        assert_eq!(pick(&x, &hi), None);
        x[0] = 1.0;
        hi[0] = 0.0;
        assert_eq!(pick(&x, &hi), None);
    }

    /// The root width of an open column is a finite proxy, so width ratios stay
    /// numbers and an open column is the widest one.
    #[test]
    fn widest_original_col_prefers_an_open_column() {
        let lo = [0.0, 0.0];
        let hi = [10.0, f64::INFINITY];
        let root_w =
            [(0.0, 10.0), (0.0, f64::INFINITY)].map(|(l, h)| root_width(l, h, f64::INFINITY));
        assert_eq!(root_w[1], 1.0);
        let spec_n_orig = 2;
        let mut best = None;
        let mut bw = -1.0;
        for j in 0..spec_n_orig {
            let rw = (hi[j] - lo[j]) / root_w[j];
            if rw > bw {
                bw = rw;
                best = Some(j);
            }
        }
        assert_eq!(best, Some(1));
    }

    /// #2430: an operand a rounding error below a domain edge of 0 is read at the
    /// edge, so the term's gap is finite (it was infinite, which outranked every
    /// branching candidate and rejected the point as an incumbent). A real domain
    /// violation still evaluates to `None`, and a finite evaluation is unchanged.
    /// (Assumes `DISCOPT_KERNEL_DOMAIN_EDGE_SNAP` is unset, the default.)
    #[test]
    fn domain_edge_rounding_is_read_at_the_edge() {
        let pow = EnvTerm::AffinePow {
            x: 0,
            w: 1,
            coeff: 1.0,
            cst: 0.0,
            p: 0.83,
        };
        let sqrt = EnvTerm::Sqrt {
            x: 0,
            w: 1,
            coeff: 2.0,
            cst: 0.0,
        };
        for t in [&pow, &sqrt] {
            assert_eq!(term_true_value(t, &[-1e-15, 0.0]), Some(0.0));
            assert_eq!(term_true_value(t, &[-1e-6, 0.0]), None);
            let (gap, col) = term_gap_and_branch_col(t, &[-1e-15, 0.25], &|_| 1.0);
            assert_eq!((gap, col), (0.25, 0));
        }
        // finite values are untouched: an integer power at a slightly negative base
        let cube = EnvTerm::AffinePow {
            x: 0,
            w: 1,
            coeff: 1.0,
            cst: 0.0,
            p: 3.0,
        };
        assert_eq!(
            term_true_value(&cube, &[-1e-5, 0.0]),
            Some((-1e-5f64).powf(3.0))
        );
        assert_eq!(term_true_value(&pow, &[4.0, 0.0]), Some(4.0f64.powf(0.83)));
    }

    fn drain_boxes(heap: &mut BinaryHeap<QNode>) -> Vec<(Vec<f64>, Vec<f64>)> {
        let mut out = Vec::new();
        while let Some(q) = heap.pop() {
            out.push(QNode::into_box(q.base, q.fix));
        }
        out.sort_by(|a, b| a.partial_cmp(b).unwrap());
        out
    }

    /// Frontier compaction: siblings share one copy of the parent box and each
    /// materializes exactly the box the two full copies used to hold.
    #[test]
    fn shared_frontier_box_materializes_each_childs_box() {
        let (lo, hi) = (vec![0.0, -1.0, 2.0], vec![4.0, 1.0, 3.0]);
        let cuts = NodeCuts::default();
        let mut heap = BinaryHeap::new();
        push_children(
            &mut heap,
            &lo,
            &hi,
            1,
            0.25,
            7.0,
            false,
            None,
            None,
            None,
            cuts.clone(),
            None,
            None,
            None,
        );
        assert_eq!(heap.len(), 2);
        assert!(heap
            .iter()
            .all(|q| q.pb == 7.0 && Rc::strong_count(&q.base) == 2));
        let boxes = drain_boxes(&mut heap);
        assert_eq!(
            boxes,
            vec![
                (vec![0.0, -1.0, 2.0], vec![4.0, 0.25, 3.0]),
                (vec![0.0, 0.25, 2.0], vec![4.0, 1.0, 3.0]),
            ]
        );

        // Integer branch: <= floor and >= ceil.
        push_children(
            &mut heap,
            &lo,
            &hi,
            0,
            2.5,
            0.0,
            true,
            Some(0.5),
            None,
            None,
            cuts.clone(),
            None,
            None,
            None,
        );
        let boxes = drain_boxes(&mut heap);
        assert_eq!(
            boxes,
            vec![
                (vec![0.0, -1.0, 2.0], vec![2.0, 1.0, 3.0]),
                (vec![3.0, -1.0, 2.0], vec![4.0, 1.0, 3.0]),
            ]
        );

        // An empty integer side is still not pushed: x in [0, 4], split at 4.5
        // gives x <= 4 (kept) and x >= 5 (empty, dropped).
        push_children(
            &mut heap, &lo, &hi, 0, 4.5, 0.0, true, None, None, None, cuts, None, None, None,
        );
        assert_eq!(heap.len(), 1);
        let q = heap.pop().unwrap();
        assert_eq!(
            Rc::strong_count(&q.base),
            1,
            "the dropped sibling holds no reference"
        );
        assert_eq!(
            QNode::into_box(q.base, q.fix),
            (lo.clone(), vec![4.0, 1.0, 3.0])
        );
    }

    /// The frontier's packed basis unpacks to the identical `Basis`.
    #[test]
    fn frontier_basis_round_trips_exactly() {
        let b = Basis {
            dse: None,
            col_status: vec![1, 0, 2, 1, 0],
            basic_vars: vec![3, 0],
        };
        let packed = FrontierBasis::pack(&b);
        assert_eq!(packed.unpack(), b);
    }

    // minimize w = x*y  s.t.  x + y >= 3,  x,y in [0,2].
    // True feasible region on [0,2]^2 with x+y>=3: the min of x*y is 2 (corners
    // (2,1),(1,2)); the interior x=y=1.5 gives 2.25 > 2. McCormick underestimates
    // at the root, so B&B must branch to certify 2.0.
    pub(super) fn xy_min_spec() -> SpatialKernelSpec {
        SpatialKernelSpec {
            n_cols: 3,
            n_orig: 2,
            c: vec![0.0, 0.0, 1.0], // minimize w
            integrality: vec![false, false, false],
            global_lo: vec![0.0, 0.0, -1e20],
            global_hi: vec![2.0, 2.0, 1e20],
            // x + y >= 3  ==>  -x - y <= -3
            fixed_rows: vec![FixedRow {
                cols: vec![0, 1],
                coeffs: vec![-1.0, -1.0],
                rhs: -3.0,
            }],
            terms: vec![EnvTerm::Bilinear { i: 0, j: 1, w: 2 }],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![0, 1],
            obj_floor: None,
        }
    }

    /// #2491: `spatial_branch_pick` reports the worst McCormick gap and branches the
    /// wider operand of the violated product at the LP value; with every term tight
    /// the gap is 0 and the pick falls back to the widest original column.
    #[test]
    fn spatial_branch_pick_follows_the_violated_term() {
        let spec = xy_min_spec();
        let cfg = SpatialTreeConfig::default();
        let lo = vec![0.0, 0.0, 0.0];
        let hi = vec![2.0, 1.0, 4.0];
        let rw = vec![2.0, 2.0, 4.0];
        // w = 0.5 against x*y = 1.5 * 0.5 = 0.75: gap 0.25; x is the wider operand.
        let (gap, pick) = spatial_branch_pick(&spec, &[1.5, 0.5, 0.5], &lo, &hi, &rw, &cfg);
        assert!((gap - 0.25).abs() < 1e-12);
        let (col, at) = pick.expect("a violated term is branched");
        assert_eq!(col, 0);
        assert!((at - spatial_split_point(1.5, 0.0, 2.0, &cfg)).abs() < 1e-12);
        // Tight point: no gap, widest root-relative original column (x: 2/2 > 1/2).
        let (gap, pick) = spatial_branch_pick(&spec, &[1.5, 0.5, 0.75], &lo, &hi, &rw, &cfg);
        assert_eq!(gap, 0.0);
        assert_eq!(pick.map(|p| p.0), Some(0));
    }

    /// #2420 composition: a split picked on a `branch_through` atom's output moves
    /// down the chain to the original column; without the flag, or with no
    /// splittable argument, it stays where the pick put it.
    #[test]
    fn branch_through_follows_an_atom_chain_to_the_original() {
        use crate::bnb::mccormick_patch::Univariate;
        use crate::bnb::spatial_kernel::UniTerm;
        // w2 = cos(x0); w3 = (10.8 - 4.2 w2)^6; w4 = exp(x0 + x1).
        let mk = |bt: bool| {
            let mut spec = xy_min_spec();
            spec.n_cols = 5;
            spec.uni_terms = vec![
                UniTerm {
                    cols: vec![0],
                    coeffs: vec![1.0],
                    cst: 0.0,
                    w: 3,
                    atom: Univariate::Cos,
                    branch_through: bt,
                },
                UniTerm {
                    cols: vec![3],
                    coeffs: vec![-4.2],
                    cst: 10.8,
                    w: 4,
                    atom: Univariate::Pow(6.0),
                    branch_through: bt,
                },
                UniTerm {
                    cols: vec![0, 1],
                    coeffs: vec![1.0, 1.0],
                    cst: 0.0,
                    w: 2,
                    atom: Univariate::Exp,
                    branch_through: bt,
                },
            ];
            spec
        };
        let widths = [0.5, 2.0, 7.0, 2.0, 1e7];
        let width = |c: usize| widths[c];
        let on = mk(true);
        assert_eq!(branch_through_uni(&on, 4, &width, |_| true), 0);
        assert_eq!(
            branch_through_uni(&on, 2, &width, |_| true),
            1,
            "widest argument"
        );
        assert_eq!(branch_through_uni(&on, 2, &width, |c| c != 1), 0);
        assert_eq!(
            branch_through_uni(&on, 4, &width, |c| c != 0),
            3,
            "stops above x0"
        );
        assert_eq!(
            branch_through_uni(&on, 1, &width, |_| true),
            1,
            "not an output"
        );
        let off = mk(false);
        assert_eq!(branch_through_uni(&off, 4, &width, |_| true), 4);
    }

    /// #1619 D-11: the operand a bilinear branch splits must not depend on the
    /// units a column is written in. Node widths `(0.75, 2.5)` inside root widths
    /// `(1.5, 2.5)`, then the same node with `y` rescaled by 0.01: the legacy
    /// (absolute) rule flips from `y` to `x`; the root-relative rule keeps `y`.
    #[test]
    fn scale_free_operand_choice_is_unit_invariant() {
        let t = EnvTerm::Bilinear { i: 0, j: 1, w: 2 };
        let x = [1.0, 1.0, 1.0];
        let pick = |node: [f64; 2], root: [f64; 2], relative: bool| {
            let width = move |c: usize| {
                if relative {
                    node[c] / root[c]
                } else {
                    node[c]
                }
            };
            term_gap_and_branch_col(&t, &x, &width).1
        };
        for relative in [false, true] {
            let a = pick([0.75, 2.5], [1.5, 2.5], relative);
            let b = pick([0.75, 0.025], [1.5, 0.025], relative);
            if relative {
                assert_eq!((a, b), (1, 1), "relative rule changed with the units");
            } else {
                assert_eq!(
                    (a, b),
                    (1, 0),
                    "the probe must show the legacy unit dependence"
                );
            }
        }
    }

    #[test]
    fn branches_to_certify_bilinear_min() {
        let spec = xy_min_spec();
        let opts = SimplexOptions::default();
        let cfg = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &opts);
        assert_eq!(res.status, TreeStatus::Optimal, "did not converge: {res:?}");
        let inc = res.incumbent.expect("incumbent found");
        // Global optimum is 2.0.
        assert!((inc - 2.0).abs() < 1e-3, "incumbent {inc} != 2.0");
        // Soundness: global bound never above the true optimum.
        assert!(
            res.bound <= 2.0 + 1e-6,
            "bound {} above optimum 2.0",
            res.bound
        );
        // The incumbent point is feasible: x*y == w and x+y>=3.
        let x = &res.incumbent_x;
        assert!((x[0] * x[1] - x[2]).abs() < 1e-4, "w != x*y at incumbent");
        assert!(x[0] + x[1] >= 3.0 - 1e-4, "x+y>=3 violated");
    }

    /// #1236 review finding 8: a non-finite `root_bound` must still say WHICH
    /// outcome it was.
    ///
    /// `root_bound` is `+inf` when the root region was certified empty, the
    /// parent's `-inf` when the root LP decided nothing, and the initial `-inf`
    /// when the search never finished node 1. The Python mapping turns every
    /// non-finite value into `root_bound=None`, so all three read as "the root
    /// never produced a bound" — the §6 conflation this instrumentation exists to
    /// remove, reproduced inside it. `root_status` names the arm.
    #[test]
    fn a_non_finite_root_bound_still_names_its_outcome() {
        let spec = xy_min_spec();

        // Arm 1: a normal solve leaves by the bounded arm and says so.
        let cfg = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!(
            res.root_status, "bounded",
            "a solve whose root produced a finite bound must say `bounded`"
        );
        assert!(res.root_bound.is_finite());

        // Arm 2: stopped before node 1 can finish. `root_bound` is non-finite and
        // MUST be distinguishable from the two arms that also leave it non-finite.
        let cfg0 = SpatialTreeConfig {
            max_nodes: 0,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let res0 = solve_spatial_tree(&spec, &cfg0, &SimplexOptions::default());
        assert_eq!(res0.node_count, 0, "node 1 must not have run");
        assert!(
            !res0.root_bound.is_finite(),
            "expected a non-finite root bound, got {}",
            res0.root_bound
        );
        assert_eq!(
            res0.root_status, "not_reached",
            "a search that never reached node 1 must say so, not share \
             `root_bound = None` with a root that was certified empty"
        );

        // The point of the whole thing: the two runs are distinguishable even
        // though a Python caller sees `root_bound=None` for one of them.
        assert_ne!(res.root_status, res0.root_status);
    }

    /// #1236: the root region's bound is recorded, is a VALID lower bound on the
    /// true optimum, and is no tighter than the final tree bound.
    ///
    /// The kernel used to report only its final `bound`, which left every
    /// kernel-routed Python `SolveResult` with `root_bound=None` — so "the
    /// relaxation is loose at the root and the tree closed it" was
    /// indistinguishable from "the root was already tight". On this spec the
    /// McCormick root strictly underestimates (that is what
    /// `branches_to_certify_bilinear_min` pins), so the root bound must be BELOW
    /// the optimum 2.0 while the final bound reaches it — a single assertion that
    /// the recorded value is the root's and not a copy of the final bound.
    #[test]
    fn records_the_root_region_bound() {
        let spec = xy_min_spec();
        let cfg = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!(res.status, TreeStatus::Optimal, "did not converge: {res:?}");
        assert!(
            res.root_bound.is_finite(),
            "root bound was never recorded: {}",
            res.root_bound
        );
        // Soundness: a root bound is a lower bound on the true optimum (2.0).
        assert!(
            res.root_bound <= 2.0 + 1e-6,
            "root bound {} above the optimum 2.0",
            res.root_bound
        );
        // Monotonicity: branching only ever tightens the global bound.
        assert!(
            res.root_bound <= res.bound + 1e-9,
            "root bound {} tighter than the final bound {}",
            res.root_bound,
            res.bound
        );
        assert!(res.root_time_s >= 0.0);

        // It is the ROOT's value, not a copy of the final bound. Spec-independent
        // identity: a search stopped after node 1 reports exactly the bound the
        // root region proved, so the full search's `root_bound` must equal the
        // one-node search's `bound`. (On THIS spec McCormick happens to be tight
        // at the root, so a "strictly looser than the final bound" assertion would
        // pass only by accident of the instance -- the identity holds either way.)
        let cfg1 = SpatialTreeConfig {
            max_nodes: 1,
            ..cfg
        };
        let res1 = solve_spatial_tree(&spec, &cfg1, &SimplexOptions::default());
        assert_eq!(
            res1.node_count, 1,
            "one-node run processed {}",
            res1.node_count
        );
        assert!(
            (res1.bound - res.root_bound).abs() <= 1e-9,
            "root bound {} != the one-node search's bound {}",
            res.root_bound,
            res1.bound
        );
        assert!(
            (res1.root_bound - res.root_bound).abs() <= 1e-9,
            "the two runs disagree on the root bound: {} vs {}",
            res1.root_bound,
            res.root_bound
        );
    }

    /// #1236 companion: a spec whose McCormick root is genuinely LOOSE, so the
    /// recorded root bound is visibly weaker than the bound the tree ends with.
    /// Minimize `-x*y` on `x + y = 2`, `x,y in [0,2]`: the optimum is -1 at
    /// (1,1), while the root McCormick overestimator allows `w <= 2` and so bounds
    /// the objective only by -2. Without a root bound on the result there is no
    /// way to see that from Python -- which is the whole point of the field.
    #[test]
    fn root_bound_shows_a_loose_root_relaxation() {
        let spec = SpatialKernelSpec {
            n_cols: 3,
            n_orig: 2,
            c: vec![0.0, 0.0, -1.0], // minimize -w
            integrality: vec![false, false, false],
            global_lo: vec![0.0, 0.0, -1e20],
            global_hi: vec![2.0, 2.0, 1e20],
            // x + y == 2, as the two inequalities the fixed-row form takes.
            fixed_rows: vec![
                FixedRow {
                    cols: vec![0, 1],
                    coeffs: vec![1.0, 1.0],
                    rhs: 2.0,
                },
                FixedRow {
                    cols: vec![0, 1],
                    coeffs: vec![-1.0, -1.0],
                    rhs: -2.0,
                },
            ],
            terms: vec![EnvTerm::Bilinear { i: 0, j: 1, w: 2 }],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![0, 1],
            obj_floor: None,
        };
        let cfg = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert!(res.root_bound.is_finite(), "root bound never recorded");
        // Sound: below the true optimum -1.
        assert!(
            res.root_bound <= -1.0 + 1e-6,
            "root bound {} above the optimum -1.0",
            res.root_bound
        );
        // Loose: the root envelope gives about -2, and the tree tightens it.
        assert!(
            res.root_bound < res.bound - 1e-3,
            "root bound {} not looser than the final bound {}",
            res.root_bound,
            res.bound
        );
    }

    /// #1296: the root's bound raised above the optimum (2) of `xy_min_spec` is seen, whether
    /// the point below it is the tree's own, priced, or only the value a caller seeded. The
    /// search then keeps its point and proves nothing. (`spatial_solve`'s test raises the
    /// bounds of the nodes below the root, which this one-node search has none of.)
    ///
    /// An unpriced point's `cᵀx` is no objective value (see [`beats`]) and is not compared.
    #[test]
    fn a_point_below_a_bound_of_its_region_withdraws_the_bounds_1296() {
        let spec = xy_min_spec();
        let cfg = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let honest = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!(honest.status, TreeStatus::Optimal);
        assert!(!honest.bound_contradicted);
        assert!((honest.incumbent.unwrap() - 2.0).abs() < 1e-6);
        let seeded = SpatialTreeConfig {
            initial_incumbent: Some(2.0),
            ..cfg
        };
        let mut asserted = 0usize;
        let raise = || wrong_bound::arm(|n, bound, _| if n == 1 { bound.max(2.5) } else { bound });
        raise();
        let rough = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert!(wrong_bound::disarm() > 0);
        assert!(!rough.bound_contradicted, "an unpriced cᵀx was compared");
        for (what, cfg) in [("own point", cfg), ("seeded value", seeded)] {
            raise();
            let mut price = |_: &[f64], lp: f64| IncumbentPrice::Value(lp);
            let res = solve_spatial_tree_with_hooks(
                &spec,
                &cfg,
                &SimplexOptions::default(),
                None,
                Some(&mut price),
            );
            assert!(wrong_bound::disarm() > 0, "{what}: no bound was raised");
            assert!(res.bound_contradicted, "{what}");
            assert_ne!(res.status, TreeStatus::Optimal, "{what}");
            assert_eq!(res.bound, f64::NEG_INFINITY, "{what}");
            assert_eq!(res.root_bound, f64::NEG_INFINITY, "{what}");
            assert!(res.incumbent.unwrap() < 2.5 - 1e-3, "{what}");
            asserted += 1;
        }
        assert_eq!(asserted, 2);
    }

    /// [`box_floor`] ends the search before any LP where a point has its value. A point within
    /// the tolerance of it does not, for the LP may have a tighter bound; and without a point
    /// it is the bound of a search that had no time.
    #[test]
    fn the_floor_of_the_box_is_the_first_bound() {
        let mut spec = xy_min_spec();
        spec.global_lo[2] = 1.99; // the optimum is 2
        let solve = |known: Option<f64>, spec: &SpatialKernelSpec, deadline, ext| {
            let cfg = SpatialTreeConfig {
                initial_incumbent: known,
                gap_tol: 0.1,
                abs_gap_tol: 0.1,
                deadline,
                bound_time_extension: ext,
                ..SpatialTreeConfig::default()
            };
            solve_spatial_tree(spec, &cfg, &SimplexOptions::default())
        };
        let near = solve(Some(2.0), &spec, None, None);
        assert_eq!((near.status, near.node_count), (TreeStatus::Optimal, 1));
        assert!(near.bound >= 1.99 && near.n_lp_solves > 0, "{}", near.bound);
        for known in [1.99, 1.98] {
            let at = solve(Some(known), &spec, None, None);
            assert_eq!((at.status, at.node_count), (TreeStatus::Optimal, 0));
            assert_eq!((at.bound, at.n_lp_solves), (known, 0));
        }
        let now = Some(Instant::now());
        let late = solve(None, &spec, now, Some(Duration::from_secs(30)));
        assert_eq!((late.status, late.node_count), (TreeStatus::TimeLimit, 0));
        assert_eq!((late.bound, late.bound_extension_s), (1.99, 0.0));
        spec.global_lo[2] = -1e20;
        assert_eq!(solve(None, &spec, now, None).bound, f64::NEG_INFINITY);
    }

    /// Regression (premature-fathom fix): a feasible leaf whose region bound does
    /// NOT certify must keep branching until the gap genuinely closes — `Optimal`
    /// is only ever reported with `bound >= incumbent - gap_tol`.
    #[test]
    fn optimal_status_implies_certified_gap() {
        let spec = xy_min_spec();
        let cfg = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        if res.status == TreeStatus::Optimal {
            let inc = res.incumbent.expect("Optimal implies incumbent");
            assert!(
                res.bound >= inc - cfg.gap_tol - 1e-12,
                "Optimal with open gap: bound {} vs incumbent {}",
                res.bound,
                inc
            );
        }
        // And an externally seeded incumbent is honored + reported back.
        let cfg2 = SpatialTreeConfig {
            initial_incumbent: Some(2.0), // the true optimum, externally known
            ..cfg
        };
        let res2 = solve_spatial_tree(&spec, &cfg2, &SimplexOptions::default());
        assert!(res2.incumbent.is_some());
        assert!(res2.incumbent.unwrap() <= 2.0 + 1e-9);
        if res2.status == TreeStatus::Optimal {
            assert!(res2.bound >= res2.incumbent.unwrap() - cfg2.gap_tol - 1e-12);
        }
    }

    // A pure integer-branch case: minimize -x s.t. x in [0,2] integer, no terms.
    // Optimum x=2, obj -2. Exercises integer branching + acceptance.
    #[test]
    fn integer_split_snap_leaves_both_children_non_empty() {
        // `floor(0.375 - 0.5) = -1` would be an empty down child on [0, 1].
        assert_eq!(snap_integer_split(0.375, 0.0, 1.0), 0.5);
        // A binary propagated to lo = 4e-7 holds only the integer 1: no split to
        // make (`lo.ceil()` used to name 1.5, whose only child is the parent).
        assert_eq!(snap_integer_split(0.375, 4e-7, 1.0), 0.375);
        assert_eq!(snap_integer_split(1.2, 4e-7, 1.0), 1.2);
        // Rounding noise below an integer bound does not lose it.
        assert_eq!(snap_integer_split(0.375, -4e-13, 1.0 + 4e-13), 0.5);
        // At or past the top integer: snap down to the last proper split.
        assert_eq!(snap_integer_split(3.6, 0.0, 3.0), 2.5);
        assert_eq!(snap_integer_split(3.0, 0.0, 3.0), 3.0); // [0, 2] and [3, 3]
        assert_eq!(snap_integer_split(7.2, -2.0, 5.0), 4.5);
        // A split the reading already makes proper is left exactly as it was.
        assert_eq!(snap_integer_split(2.5, 0.0, 4.0), 2.5);
        assert_eq!(snap_integer_split(1.7, 0.0, 4.0), 1.7);
        // A box with one integer (or none) has no split to make: unchanged.
        assert_eq!(snap_integer_split(0.3, 4e-7, 0.9), 0.3);
        assert_eq!(snap_integer_split(1.0, 1.0, 1.0), 1.0);
        // Every snapped point gives floor(at - 0.5) in [li, ui - 1].
        let mut checks = 0;
        for &(lo, hi) in &[(0.0, 1.0), (-4e-13, 1.0), (-3.0, 4.0), (-0.5, 2.5)] {
            let (li, ui) = ((lo - 1e-12_f64).ceil(), (hi + 1e-12_f64).floor());
            for k in 0..=80 {
                let at = lo - 1.0 + (hi - lo + 2.0) * k as f64 / 80.0;
                let f = (snap_integer_split(at, lo, hi) - 0.5).floor();
                assert!(f >= li && f + 1.0 <= ui, "lo={lo} hi={hi} at={at} f={f}");
                checks += 1;
            }
        }
        assert_eq!(checks, 4 * 81);
    }

    #[test]
    fn integer_branch_finds_optimum() {
        let spec = SpatialKernelSpec {
            n_cols: 1,
            n_orig: 1,
            c: vec![-1.0],
            integrality: vec![true],
            global_lo: vec![0.0],
            global_hi: vec![2.0],
            fixed_rows: vec![],
            terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        let cfg = SpatialTreeConfig {
            run_obbt: false,
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!(res.status, TreeStatus::Optimal);
        assert!((res.incumbent.unwrap() - (-2.0)).abs() < 1e-9);
        assert!((res.incumbent_x[0] - 2.0).abs() < 1e-9);
    }

    /// #1913: with no observations every side takes pseudocost 1, so the product
    /// rule picks the most balanced fractionality; observed gains then decide, and
    /// integral or continuous columns are never picked.
    #[test]
    fn pseudocost_pick_prefers_balanced_then_observed_gains() {
        let spec = SpatialKernelSpec {
            n_cols: 4,
            n_orig: 4,
            c: vec![0.0; 4],
            integrality: vec![true, true, true, false],
            global_lo: vec![0.0; 4],
            global_hi: vec![5.0; 4],
            fixed_rows: vec![],
            terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        let x = [1.1, 2.5, 3.0, 0.5];
        let zero_s = [vec![0.0; 4], vec![0.0; 4]];
        let zero_n = [vec![0usize; 4], vec![0usize; 4]];
        let pick = |x: &[f64], s: &[Vec<f64>; 2], n: &[Vec<usize>; 2]| {
            let cfg = SpatialTreeConfig::default();
            let r = pseudocost_ranking(&spec, x, &cfg, (s, n), &InferenceHistory::new(0), None);
            r.first().copied()
        };
        assert_eq!(pick(&x, &zero_s, &zero_n), Some(1));
        // Column 0 has gained 10 per unit on both sides, column 1 only 0.1.
        let s = [vec![10.0, 0.1, 0.0, 0.0], vec![10.0, 0.1, 0.0, 0.0]];
        let n = [vec![1, 1, 0, 0], vec![1, 1, 0, 0]];
        assert_eq!(pick(&x, &s, &n), Some(0));
        // No fractional integer column: nothing to pick.
        let xi = [1.0, 2.0, 3.0, 0.5];
        assert_eq!(pick(&xi, &s, &n), None);
    }

    /// #2847: the reduction sums relative width losses, counts an emptied box as
    /// every open column, and ignores columns that were already fixed.
    #[test]
    fn box_reduction_sums_relative_width_losses() {
        let (lo, hi) = ([0.0, 0.0, 3.0, 0.0], [4.0, 1e20, 3.0, 1.0]);
        let after_hi = [1.0, 7.0, 3.0, 1.0];
        let got = box_reduction((&lo, &hi), Some((&lo, &after_hi)));
        assert!((got - 1.75).abs() < 1e-12, "{got}");
        assert_eq!(box_reduction((&lo, &hi), Some((&lo, &hi))), 0.0);
        assert_eq!(box_reduction((&lo, &hi), None), 3.0);
    }

    /// #2847: while no LP gain was seen the inference history decides; once a
    /// column is expected to close a visible share of it, the plain score does.
    #[test]
    fn inference_decides_only_while_lp_gains_are_negligible() {
        let spec = SpatialKernelSpec {
            n_cols: 3,
            n_orig: 3,
            c: vec![0.0; 3],
            integrality: vec![true; 3],
            global_lo: vec![0.0; 3],
            global_hi: vec![5.0; 3],
            fixed_rows: vec![],
            terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        let x = [0.5, 0.5, 0.5];
        let n = [vec![1usize; 3], vec![1usize; 3]];
        let mut inference = InferenceHistory::new(3);
        for (j, red) in [(0, 1.0), (1, 2.0), (2, 8.0)] {
            assert!(inference.unobserved(j));
            inference.record(j, false, red);
            inference.record(j, true, red);
            assert!(!inference.unobserved(j));
        }
        let rank = |w: f64, s: &[Vec<f64>; 2]| {
            let cfg = SpatialTreeConfig {
                inference_weight: w,
                ..SpatialTreeConfig::default()
            };
            pseudocost_ranking(&spec, &x, &cfg, (s, &n), &inference, Some(10.0))
        };
        let zero = [vec![0.0; 3], vec![0.0; 3]];
        // Weight 0 is a tie on the lowest index, whatever was recorded.
        assert_eq!(rank(0.0, &zero), vec![0, 1, 2]);
        assert_eq!(rank(0.3, &zero), vec![2, 1, 0]);
        // Column 0 is expected to close the whole gap of 10 on both sides.
        let s = [vec![20.0, 0.0, 0.0], vec![20.0, 0.0, 0.0]];
        assert_eq!(rank(0.3, &s), vec![0, 1, 2]);
        // A thousandth of the gap is not informative: inference still decides.
        let s = [vec![0.02, 0.0, 0.0], vec![0.02, 0.0, 0.0]];
        assert_eq!(rank(0.3, &s), vec![2, 1, 0]);
    }

    /// #1913: the rule changes only which column is branched, so a pure integer
    /// program certifies the same optimum either way; the probe counter is 0 with
    /// the rule off and positive with it on.
    #[test]
    fn pseudocost_branching_certifies_the_same_optimum() {
        // max 5a + 4b + 3c  s.t.  2a + 3b + c <= 5.5,  4a + b + 2c <= 10.5,
        // 3a + 4b + 2c <= 7.5, a,b,c in [0, 5] integer; the optimum is found by
        // enumeration below.
        let rows = vec![
            (vec![2.0, 3.0, 1.0], 5.5),
            (vec![4.0, 1.0, 2.0], 10.5),
            (vec![3.0, 4.0, 2.0], 7.5),
        ];
        let c = vec![-5.0, -4.0, -3.0];
        let mut best = f64::INFINITY;
        for a in 0..=5 {
            for b in 0..=5 {
                for cc in 0..=5 {
                    let v = [a as f64, b as f64, cc as f64];
                    if rows.iter().all(|(r, rhs)| dot(r, &v) <= *rhs) {
                        best = best.min(dot(&c, &v));
                    }
                }
            }
        }
        let spec = SpatialKernelSpec {
            n_cols: 3,
            n_orig: 3,
            c,
            integrality: vec![true, true, true],
            global_lo: vec![0.0; 3],
            global_hi: vec![5.0; 3],
            fixed_rows: rows
                .iter()
                .map(|(r, rhs)| FixedRow {
                    cols: vec![0, 1, 2],
                    coeffs: r.clone(),
                    rhs: *rhs,
                })
                .collect(),
            terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        // #2847: the inference score and the warm strong-branching start too.
        for (on, rel, weight, warm) in [
            (false, 0, 0.0, false),
            (true, 0, 0.0, false),
            (true, 2, 0.0, false),
            (true, 0, 0.3, false),
            (true, 2, 0.0, true),
            (true, 2, 0.3, true),
        ] {
            let cfg = SpatialTreeConfig {
                pseudocost_branching: on,
                pseudocost_reliability: rel,
                inference_weight: weight,
                strong_branch_warm: warm,
                ..SpatialTreeConfig::default()
            };
            let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
            assert_eq!(res.status, TreeStatus::Optimal);
            assert!((res.incumbent.unwrap() - best).abs() < 1e-9);
            assert!(res.bound <= best + 1e-9);
            assert_eq!(res.n_pseudocost_picks > 0, on);
        }
    }

    /// `1 / (x0 + x1)` with next to no width left in `x0`: its gap is one of `x1`.
    #[test]
    fn a_gap_belongs_to_the_columns_with_a_width() {
        let mut spec = xy_min_spec();
        (spec.n_cols, spec.n_orig) = (3, 2);
        spec.c = vec![0.0, 0.0, 1.0];
        spec.integrality = vec![false; 3];
        spec.global_lo = vec![1.5, 1.0, 0.0];
        spec.global_hi = vec![1.5 + 1e-6, 140.0, 1.0];
        spec.fixed_rows = vec![];
        spec.terms = vec![];
        spec.uni_terms = vec![UniTerm {
            cols: vec![0, 1],
            coeffs: vec![1.0, 1.0],
            cst: 0.0,
            w: 2,
            atom: mc::Univariate::Pow(-1.0),
            branch_through: false,
        }];
        let x = [1.5, 60.0, 0.1];
        let (lo, hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        let (sum, count) = ([vec![1.0; 3], vec![1.0; 3]], [vec![0; 3], vec![0; 3]]);
        let pick = |on: bool| {
            let cfg = SpatialTreeConfig {
                spatial_score: true,
                uni_width_share: on,
                ..SpatialTreeConfig::default()
            };
            spatial_score_pick(
                &spec,
                &x,
                (&lo, &hi),
                &[1.0; 3],
                &cfg,
                (&sum, &count),
                f64::INFINITY,
            )
        };
        assert_eq!((pick(false), pick(true)), (Some(0), Some(1)));
    }

    /// #1970: the score sums each column's share of every violated term's gap, so
    /// a column in two moderately violated terms outranks the operands of the one
    /// term with the largest gap (which the legacy rule splits).
    #[test]
    fn spatial_score_prefers_the_column_shared_by_violated_terms() {
        let spec = SpatialKernelSpec {
            n_cols: 8,
            n_orig: 5,
            c: vec![0.0; 8],
            integrality: vec![false; 8],
            global_lo: vec![0.0; 8],
            global_hi: vec![2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0],
            fixed_rows: vec![],
            terms: vec![
                EnvTerm::Bilinear { i: 0, j: 1, w: 5 },
                EnvTerm::Bilinear { i: 0, j: 2, w: 6 },
                EnvTerm::Bilinear { i: 3, j: 4, w: 7 },
            ],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        // Every product is 1; the gaps are 1, 1 and 1.5.
        let x = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.5];
        let (lo, hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        let none = [vec![0.0; 8], vec![0.0; 8]];
        let zero = [vec![0usize; 8], vec![0usize; 8]];
        for w in [0.0, 1.0] {
            let cfg = SpatialTreeConfig {
                spatial_score: true,
                spatial_pscost_weight: w,
                ..SpatialTreeConfig::default()
            };
            // Column 0 scores 0.5 + 0.5; columns 3 and 4 score 0.75 each. With
            // no observation the pseudocost component is uniform and moves nothing.
            assert_eq!(
                spatial_score_pick(
                    &spec,
                    &x,
                    (&lo, &hi),
                    &[1.0; 8],
                    &cfg,
                    (&none, &zero),
                    f64::INFINITY
                ),
                Some(0)
            );
        }
        // An observed pseudocost can outweigh the violation: column 3 gains a lot
        // per unit cut on both sides, column 0 nothing.
        let mut s = [vec![0.0; 8], vec![0.0; 8]];
        let mut n = [vec![1usize; 8], vec![1usize; 8]];
        s[0][3] = 10.0;
        s[1][3] = 10.0;
        n[0][0] = 1;
        let cfg = SpatialTreeConfig {
            spatial_score: true,
            spatial_pscost_weight: 1.0,
            ..SpatialTreeConfig::default()
        };
        assert_eq!(
            spatial_score_pick(
                &spec,
                &x,
                (&lo, &hi),
                &[1.0; 8],
                &cfg,
                (&s, &n),
                f64::INFINITY
            ),
            Some(3)
        );
        // An open column's estimate is one among the others. With its width as 1e20 it was the
        // only one the score did not round to nothing.
        let mut open = hi.clone();
        open[1] = 1e20;
        let even = |c: usize| if c == 3 { 10.0 } else { 1.0 };
        let s = [
            (0..8).map(even).collect::<Vec<_>>(),
            (0..8).map(even).collect(),
        ];
        let n = [vec![1usize; 8], vec![1usize; 8]];
        assert_eq!(
            spatial_score_pick(
                &spec,
                &x,
                (&lo, &open),
                &[1.0; 8],
                &cfg,
                (&s, &n),
                f64::INFINITY
            ),
            Some(3)
        );
        // A column too narrow to split is never a candidate.
        let mut hi2 = hi.clone();
        hi2[0] = lo[0] + 1e-12;
        let cfg0 = SpatialTreeConfig {
            spatial_score: true,
            ..SpatialTreeConfig::default()
        };
        let pick = spatial_score_pick(
            &spec,
            &x,
            (&lo, &hi2),
            &[1.0; 8],
            &cfg0,
            (&none, &zero),
            f64::INFINITY,
        );
        // Column 0's shares go to its partners: columns 1 and 2 score 1 each.
        assert_eq!(pick, Some(1));
    }

    /// #2421 merge: held `UniTerm`s (no envelope on the box) rank by their gap, in
    /// both pick rules. Before, each returned an infinite gap and the pick went to
    /// the first term (legacy) or the lowest column (`spatial_score`), whatever its
    /// violation: mathopt6 stalled at 100,000 nodes. A held term still outranks an
    /// unheld one with a larger gap.
    #[test]
    fn held_uni_terms_rank_by_their_gap() {
        use crate::bnb::mccormick_patch::Univariate;
        use crate::bnb::spatial_kernel::UniTerm;
        // w2 = sin(x0), w3 = sin(x1), w4 = exp(x0): both sin over [0, 6] (no curvature).
        let mut spec = xy_min_spec();
        spec.n_cols = 5;
        spec.integrality = vec![false; 5];
        spec.global_lo = vec![0.0, 0.0, -1.0, -1.0, 1.0];
        spec.global_hi = vec![6.0, 6.0, 1.0, 1.0, 500.0];
        spec.terms = vec![];
        let uni = |col: usize, w: usize, atom| UniTerm {
            cols: vec![col],
            coeffs: vec![1.0],
            cst: 0.0,
            w,
            atom,
            branch_through: false,
        };
        spec.uni_terms = vec![
            uni(0, 2, Univariate::Sin),
            uni(1, 3, Univariate::Sin),
            uni(0, 4, Univariate::Exp),
        ];
        let (lo, hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        // x0 = x1 = 1: sin gaps 0.1 (w2) and 0.6 (w3); the exp gap is 10.
        let x = [
            1.0,
            1.0,
            1.0f64.sin() + 0.1,
            1.0f64.sin() + 0.6,
            1.0f64.exp() + 10.0,
        ];
        let tol = 1e-6;
        let g = |k: usize| uni_branch_gap(&spec.uni_terms[k], &x, &lo, &hi, tol);
        assert!(g(0).1 && g(1).1 && !g(2).1);
        assert!((g(0).0 - 0.1).abs() < 1e-12 && (g(1).0 - 0.6).abs() < 1e-12);
        let none = [vec![0.0; 5], vec![0.0; 5]];
        let zero = [vec![0usize; 5], vec![0usize; 5]];
        let cfg = SpatialTreeConfig {
            spatial_score: true,
            ..SpatialTreeConfig::default()
        };
        // x1 carries the larger held gap; x0 the larger total (0.1 + 10).
        assert_eq!(
            spatial_score_pick(
                &spec,
                &x,
                (&lo, &hi),
                &[1.0; 5],
                &cfg,
                (&none, &zero),
                f64::INFINITY
            ),
            Some(1)
        );
    }

    #[test]
    fn spatial_midpull_moves_the_split_toward_the_midpoint() {
        let cfg = |m: f64| SpatialTreeConfig {
            spatial_midpull: m,
            ..SpatialTreeConfig::default()
        };
        assert_eq!(spatial_split_point(0.1, 0.0, 4.0, &cfg(0.0)), 0.1);
        assert!((spatial_split_point(0.1, 0.0, 4.0, &cfg(0.75)) - 1.525).abs() < 1e-12);
        assert_eq!(spatial_split_point(0.1, 0.0, 4.0, &cfg(1.0)), 2.0);
        // At a bound the legacy rule already takes the midpoint.
        assert_eq!(spatial_split_point(0.0, 0.0, 4.0, &cfg(0.0)), 2.0);
    }

    /// #2142 item 3: whatever the midpull, the two spatial children cover the
    /// parent box exactly: each differs from it in the split column only, they meet
    /// at the split point, and that point is strictly interior. So the split rule
    /// moves no bound. (Kept from the retired `DISCOPT_SPATIAL_BRANCH_CLAMP`, whose
    /// clamp / relative-width trigger arms it also covered; performance-plan §107.)
    #[test]
    fn spatial_children_cover_parent_under_every_midpull() {
        let lo = vec![0.0, -3.0, 1.0];
        let hi = vec![2.0, 5.0, 1.5];
        let mut checked = 0usize;
        for m in [0.0, 0.25, 0.75, 1.0] {
            let cfg = SpatialTreeConfig {
                spatial_midpull: m,
                ..SpatialTreeConfig::default()
            };
            for col in 0..3 {
                for f in [0.0, 1e-12, 0.01, 0.37, 0.5, 0.93, 1.0 - 1e-12, 1.0] {
                    let xv = lo[col] + f * (hi[col] - lo[col]);
                    let p = spatial_split_point(xv, lo[col], hi[col], &cfg);
                    assert!(p > lo[col] && p < hi[col], "{p} not interior");
                    let mut heap = BinaryHeap::new();
                    push_children(
                        &mut heap,
                        &lo,
                        &hi,
                        col,
                        p,
                        0.0,
                        false,
                        None,
                        None,
                        None,
                        NodeCuts::default(),
                        Some((1.0, 1.0)),
                        None,
                        None,
                    );
                    let boxes = drain_boxes(&mut heap);
                    assert_eq!(boxes.len(), 2);
                    let (down, up) = if boxes[0].1[col] == p {
                        (&boxes[0], &boxes[1])
                    } else {
                        (&boxes[1], &boxes[0])
                    };
                    for j in 0..3 {
                        assert_eq!(down.0[j], lo[j]);
                        assert_eq!(up.1[j], hi[j]);
                        if j != col {
                            assert_eq!((down.1[j], up.0[j]), (hi[j], lo[j]));
                        }
                    }
                    assert_eq!((down.1[col], up.0[col]), (p, p));
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 4 * 3 * 8);
    }

    /// `max x0 x1 + x1 x2` on `x0 + x1 + x2 <= 3`: the optimum 2.25 needs branching.
    fn two_products_spec() -> SpatialKernelSpec {
        SpatialKernelSpec {
            n_cols: 5,
            n_orig: 3,
            c: vec![0.0, 0.0, 0.0, -1.0, -1.0],
            integrality: vec![false; 5],
            global_lo: vec![0.0, 0.0, 0.0, -1e20, -1e20],
            global_hi: vec![2.0, 2.0, 2.0, 1e20, 1e20],
            fixed_rows: vec![FixedRow {
                cols: vec![0, 1, 2],
                coeffs: vec![1.0, 1.0, 1.0],
                rhs: 3.0,
            }],
            terms: vec![
                EnvTerm::Bilinear { i: 0, j: 1, w: 3 },
                EnvTerm::Bilinear { i: 1, j: 2, w: 4 },
            ],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    /// A pool with the proportions `x0`, `x1` of its two sources and the flows `x2`, `x3` to two
    /// products: `x4..x8` are the flows of a source to a product.
    fn pool_spec(c: [f64; 8], most: [f64; 3]) -> SpatialKernelSpec {
        let row = |cols: [usize; 2], rhs: f64| FixedRow {
            cols: cols.to_vec(),
            coeffs: vec![1.0, 1.0],
            rhs,
        };
        let product = |i: usize, j: usize| EnvTerm::Bilinear {
            i,
            j,
            w: 2 + 2 * i + j,
        };
        SpatialKernelSpec {
            n_cols: 8,
            n_orig: 4,
            c: c.to_vec(),
            integrality: vec![false; 8],
            global_lo: vec![0.0, 0.0, 0.0, 0.0, -1e20, -1e20, -1e20, -1e20],
            global_hi: vec![1.0, 1.0, most[0], most[1], 1e20, 1e20, 1e20, 1e20],
            fixed_rows: vec![row([0, 1], 1.0), row([2, 3], most[2])],
            terms: vec![product(0, 2), product(0, 3), product(1, 2), product(1, 3)],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    /// #3013: with the columns of the products strong-branched the search proves the same
    /// value in fewer nodes, and no point of the model is below its bound.
    #[test]
    fn strong_branching_a_product_changes_the_order_alone_3013() {
        let mut dice = 7u64;
        let mut roll = |lo: f64, hi: f64| {
            dice = dice
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * ((dice >> 33) as f64 / (1u64 << 31) as f64)
        };
        let (mut nodes, mut branched, mut probed, mut points) = ([0usize; 2], 0, 0, 0);
        for _ in 0..400 {
            let c = std::array::from_fn(|j| roll(-9.0, 9.0) * if j < 2 { 9.0 } else { 1.0 });
            let mut spec = pool_spec(c, [roll(1.0, 9.0), roll(1.0, 9.0), roll(4.0, 12.0)]);
            // Of two qualities each product has at most so much.
            for (y, w) in [(2, [4, 6]), (3, [5, 7])].repeat(2) {
                spec.fixed_rows.push(FixedRow {
                    cols: vec![w[0], w[1], y],
                    coeffs: vec![roll(1.0, 4.0), roll(1.0, 4.0), -roll(0.5, 2.0)],
                    rhs: 0.0,
                });
            }
            let runs = [0, 1].map(|spatial_reliability| {
                let config = SpatialTreeConfig {
                    spatial_score: true,
                    spatial_pscost_weight: 0.9,
                    spatial_reliability,
                    ..SpatialTreeConfig::default()
                };
                solve_spatial_tree(&spec, &config, &SimplexOptions::default())
            });
            let value = runs[0].incumbent.unwrap();
            let slack = 2e-4 * value.abs().max(1.0);
            for r in &runs {
                assert_eq!(r.status, TreeStatus::Optimal);
                assert!((r.incumbent.unwrap() - value).abs() <= slack, "{runs:?}");
                for _ in 0..50 {
                    let mut x = vec![0.0; 4];
                    x[0] = roll(0.0, 1.0);
                    x[1] = roll(0.0, 1.0 - x[0]);
                    for j in [2, 3] {
                        x[j] = roll(0.0, spec.global_hi[j].min(spec.fixed_rows[1].rhs - x[2]));
                    }
                    let w = [x[0] * x[2], x[0] * x[3], x[1] * x[2], x[1] * x[3]];
                    x.extend(w);
                    let kept = |r: &FixedRow| dot_form(&r.cols, &r.coeffs, &x) <= r.rhs;
                    if spec.fixed_rows.iter().all(kept) {
                        let at: f64 = x.iter().zip(&spec.c).map(|(v, c)| v * c).sum();
                        assert!(r.bound <= at + 1e-9, "{} above {at}", r.bound);
                        points += 1;
                    }
                }
            }
            if runs[0].node_count > 1 {
                branched += 1;
                probed += usize::from(runs[1].n_lp_solves > runs[1].node_count);
                (0..2).for_each(|k| nodes[k] += runs[k].node_count);
            }
        }
        assert!(
            branched > 50 && probed == branched,
            "{probed} of {branched}"
        );
        assert!(points > 1000, "{points}");
        assert!(nodes[1] < nodes[0], "{nodes:?}");
    }

    /// #3013: what is recorded for a column is what its two children give, and the columns
    /// whose LPs do not end are not tried again. It ends where the pivots are spent.
    #[test]
    fn a_probe_records_the_gain_of_both_children_3013() {
        let c = [40.0, -30.0, 5.0, -4.0, -8.0, 3.0, 6.0, -7.0];
        let spec = pool_spec(c, [6.0, 7.0, 9.0]);
        let (lo, hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        let config = SpatialTreeConfig {
            spatial_reliability: 1,
            run_propagation: false,
            ..SpatialTreeConfig::default()
        };
        let solve = |lo: &[f64], hi: &[f64]| {
            let opts = SimplexOptions::default();
            solve_spatial_node_with_cuts(&spec, lo, hi, false, &opts, None, &[], false)
        };
        let node = solve(&lo, &hi);
        assert_eq!(node.status, LpStatus::Optimal);
        let root_w = [1.0; 8];
        // No product is kept, and no column is in the middle of its range.
        let x = [0.3, 0.2, 2.0, 1.5, 1.0, 1.0, 1.0, 1.0];
        let (viol, _) = spatial_violations(&spec, &x, (&lo, &hi), &root_w, &config);
        let open: Vec<usize> = (0..8).filter(|&j| viol[j] > 0.0).collect();
        assert_eq!(open, [0, 1, 2, 3], "{viol:?}");
        let run = |budget: usize, max_iter: usize, undecided: &mut [usize]| {
            let mut probe = Probe {
                spec: &spec,
                lo: &lo,
                hi: &hi,
                bound: node.bound,
                incumbent: None,
                config: &config,
                opts: SimplexOptions {
                    max_iter,
                    ..SimplexOptions::default()
                },
                basis: None,
                cuts: &[],
                slack_retry: false,
                n_lp: 0,
                pivots: 0,
            };
            let (mut sum, mut cnt) = ([vec![0.0; 8], vec![0.0; 8]], [vec![0; 8], vec![0; 8]]);
            let history = (&mut sum, &mut cnt);
            spatial_strong_branch_init(&mut probe, &x, &root_w, history, undecided, budget);
            (sum, cnt, probe.n_lp)
        };
        let (sum, cnt, n_lp) = run(usize::MAX, 1000, &mut [0; 8]);
        assert_eq!(n_lp, 2 * open.len());
        for j in 0..8 {
            let tried = usize::from(open.contains(&j));
            assert_eq!([cnt[0][j], cnt[1][j]], [tried; 2]);
            if tried == 1 {
                let p = column_split_point(&spec, j, &x, &lo, &hi, &config);
                let (mut below, mut above) = (hi.clone(), lo.clone());
                (below[j], above[j]) = (p, p);
                let gain = [solve(&lo, &below), solve(&above, &hi)].map(|r| r.bound - node.bound);
                assert!((sum[0][j] * (hi[j] - p) - gain[0].max(0.0)).abs() < 1e-6);
                assert!((sum[1][j] * (p - lo[j]) - gain[1].max(0.0)).abs() < 1e-6);
            }
        }
        // The budget is asked for before each column, and the first one here has pivots.
        assert_eq!(run(0, 1000, &mut [0; 8]).2, 0);
        assert_eq!(run(1, 1000, &mut [0; 8]).2, 2);
        // LPs that may not pivot decide nothing.
        let mut undecided = [0; 8];
        let (_, cnt, _) = run(usize::MAX, 0, &mut undecided);
        assert!(undecided.iter().sum::<usize>() > 0);
        for j in 0..8 {
            assert!(undecided[j] == 0 || cnt[0][j] == 0 || cnt[1][j] == 0);
        }
        let left = open.iter().filter(|&&j| undecided[j] == 0).count();
        assert_eq!(run(usize::MAX, 1000, &mut undecided).2, 2 * left);
    }

    /// #3013: what a split is expected to give is compared between columns of any unit, and is
    /// never more than what the bound has left. Without the probes both are as before.
    #[test]
    fn a_gain_is_one_of_a_split_and_not_of_a_unit_3013() {
        let spec = pool_spec([1.0; 8], [200.0, 200.0, 300.0]);
        let (lo, hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        // The products of column 0 have a gap of 3 together, those of column 1 a gap of 1.
        let x = [0.5, 0.5, 100.0, 100.0, 52.0, 51.0, 50.5, 50.5];
        let pick = |spatial_reliability: usize, per_unit: [f64; 4], room: f64| {
            let config = SpatialTreeConfig {
                spatial_score: true,
                spatial_pscost_weight: 0.9,
                spatial_reliability,
                ..SpatialTreeConfig::default()
            };
            let mut all = per_unit.to_vec();
            all.extend([0.0; 4]);
            let cnt = all
                .iter()
                .map(|&g| usize::from(g > 0.0))
                .collect::<Vec<_>>();
            let (sum, cnt) = ([all.clone(), all], [cnt.clone(), cnt]);
            let history = (&sum, &cnt);
            spatial_score_pick(&spec, &x, (&lo, &hi), &[1.0; 8], &config, history, room)
        };
        // Column 0 has the largest gap and gives the most of those that were tried.
        let tried = [40.0, 30.0, 0.0, 0.0];
        assert_eq!(pick(0, tried, f64::INFINITY), Some(2));
        assert_eq!(pick(1, tried, f64::INFINITY), Some(0));
        // Column 1 gave ten times as much where the bound was far off. Now 2 are left.
        let tried = [40.0, 400.0, 0.1, 0.1];
        for (reliability, room, col) in [(1, f64::INFINITY, 1), (1, 2.0, 0), (0, 2.0, 1)] {
            assert_eq!(
                pick(reliability, tried, room),
                Some(col),
                "{reliability} {room}"
            );
        }
        // Nothing is known: the gaps alone.
        assert_eq!(pick(1, [0.0; 4], 2.0), Some(0));
    }

    /// #1970: the scored rule certifies the same optima as the legacy one, and
    /// reports that it ran. `min -x*y - y*z  s.t.  x + y + z <= 3` on `[0, 2]^3`:
    /// `-y * (x + z) >= -y * (3 - y) >= -2.25`, attained at `y = 1.5`.
    #[test]
    fn spatial_score_certifies_the_same_optimum() {
        let spec = two_products_spec();
        for (score, w, m) in [(false, 0.0, 0.0), (true, 0.0, 0.0), (true, 1.0, 0.75)] {
            for s in [&spec, &xy_min_spec()] {
                let cfg = SpatialTreeConfig {
                    spatial_score: score,
                    spatial_pscost_weight: w,
                    spatial_midpull: m,
                    gap_tol: 1e-5,
                    ..SpatialTreeConfig::default()
                };
                let res = solve_spatial_tree(s, &cfg, &SimplexOptions::default());
                let opt = if s.n_cols == 5 { -2.25 } else { 2.0 };
                assert_eq!(res.status, TreeStatus::Optimal, "{score} {w} {m}");
                assert!((res.incumbent.unwrap() - opt).abs() < 1e-4, "{res:?}");
                assert!(res.bound <= opt + 1e-9);
                // `xy_min_spec` certifies at its root; the other has to branch.
                if s.n_cols == 5 {
                    assert_eq!(res.n_spatial_score_picks > 0, score, "{res:?}");
                    assert!(res.node_count > 1);
                }
            }
        }
    }

    /// Issue #788: an expired wall-clock budget must retain the best known
    /// incumbent/bound and, above all, must never be upgraded to `Optimal`.
    #[test]
    fn expired_deadline_returns_honest_time_limit() {
        let spec = xy_min_spec();
        let cfg = SpatialTreeConfig {
            deadline: Some(Instant::now()),
            initial_incumbent: Some(2.0),
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!(res.status, TreeStatus::TimeLimit);
        assert_eq!(res.node_count, 0);
        assert_eq!(res.incumbent, Some(2.0));
        assert_eq!(res.bound, f64::NEG_INFINITY);
    }

    /// #2610: a search whose bound has not left the root's when `stall_time` passes
    /// ends as on a time limit, with a valid bound; without the option it goes on.
    #[test]
    fn stalled_bound_ends_the_search_honestly() {
        let spec = two_products_spec();
        let base = SpatialTreeConfig {
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let full = solve_spatial_tree(&spec, &base, &SimplexOptions::default());
        assert_eq!(full.status, TreeStatus::Optimal);
        assert!(full.node_count > 1, "the instance must branch: {full:?}");
        let cfg = SpatialTreeConfig {
            stall_time: Some(Duration::ZERO),
            ..base
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!(res.status, TreeStatus::TimeLimit);
        assert_eq!(res.node_count, 1, "tested before the second node");
        assert!(res.bound <= full.incumbent.unwrap() + 1e-9);
        // Not reached: the search is the one without the option.
        let cfg = SpatialTreeConfig {
            stall_time: Some(Duration::from_secs(3600)),
            ..base
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!((res.status, res.node_count), (full.status, full.node_count));
    }

    /// #2892: while the #2610 stall test is pending the search is best-bound, so a
    /// plunge cannot make a healthy search look stalled.
    #[test]
    fn plunging_waits_for_the_stall_test_2892() {
        let spec = two_products_spec();
        let run = |plunge, stall_time| {
            let cfg = SpatialTreeConfig {
                gap_tol: 1e-5,
                plunge,
                plunge_min_gap: 1e-3,
                stall_time,
                ..SpatialTreeConfig::default()
            };
            let r = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
            assert_eq!(r.status, TreeStatus::Optimal);
            r.node_count
        };
        let late = Some(Duration::from_secs(3600));
        let best_bound = run(PlungeRule::Off, None);
        let differs = [PlungeRule::Down, PlungeRule::Up, PlungeRule::Wider]
            .into_iter()
            .filter(|&rule| {
                assert_eq!(run(rule, late), best_bound, "{rule:?}");
                run(rule, None) != best_bound
            })
            .count();
        assert!(
            differs > 0,
            "the plunge must change this tree when it is allowed"
        );
    }

    // ---- #917: incumbent-conditional budget extension ----------------------

    #[test]
    fn extension_is_taken_only_with_an_incumbent_in_hand() {
        // Same already-expired deadline as above, but the caller withheld a reserve
        // it is willing to hand back. An incumbent IS held, so the search reclaims it
        // and actually runs instead of exiting at node 0.
        let spec = xy_min_spec();
        let cfg = SpatialTreeConfig {
            deadline: Some(Instant::now()),
            initial_incumbent: Some(2.0),
            incumbent_time_extension: Some(Duration::from_secs(30)),
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert!(
            res.node_count > 0,
            "the extension must let the search proceed, got node_count=0"
        );
        assert!(
            res.bound > f64::NEG_INFINITY,
            "a running search must produce a bound"
        );
    }

    #[test]
    fn extension_is_declined_without_an_incumbent() {
        // The whole safety argument: with no incumbent the search must stop at its
        // reduced deadline, because that is exactly when the caller's #844
        // no-incumbent fallback needs the reserve it withheld.
        let spec = xy_min_spec();
        let cfg = SpatialTreeConfig {
            deadline: Some(Instant::now()),
            initial_incumbent: None,
            incumbent_time_extension: Some(Duration::from_secs(30)),
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!(res.status, TreeStatus::TimeLimit);
        assert_eq!(res.node_count, 0, "no incumbent means no extension");
    }

    #[test]
    fn extension_is_taken_at_most_once() {
        // A zero-length extension with an incumbent: the guard fires once, the
        // deadline does not move, and the very next check exits. If the "once" latch
        // were missing this would spin forever rather than return.
        let spec = xy_min_spec();
        let cfg = SpatialTreeConfig {
            deadline: Some(Instant::now()),
            initial_incumbent: Some(2.0),
            incumbent_time_extension: Some(Duration::from_secs(0)),
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!(res.status, TreeStatus::TimeLimit);
    }

    #[test]
    fn no_extension_configured_is_the_pre_917_deadline() {
        // The default must be bit-identical to the old behaviour.
        let spec = xy_min_spec();
        let cfg = SpatialTreeConfig {
            deadline: Some(Instant::now()),
            initial_incumbent: Some(2.0),
            incumbent_time_extension: None,
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!(res.status, TreeStatus::TimeLimit);
        assert_eq!(res.node_count, 0);
        assert_eq!(res.bound, f64::NEG_INFINITY);
    }

    /// #1009: the node LP must run under the tree's LIVE deadline.
    ///
    /// Before this, `SimplexOptions::deadline` was left `None` on the kernel path
    /// and the tree could only check its clock BETWEEN nodes, so a single slow
    /// node LP overran the budget without limit — measured 240.83 s against a
    /// 20 s `time_limit` on QPLIB_1157 (`DISCOPT_RLT_LINEQ=1`), 11.9x over, on
    /// node 1.
    #[test]
    fn node_lp_opts_takes_the_earlier_deadline_and_preserves_everything_else() {
        let now = Instant::now();
        let early = now + Duration::from_secs(1);
        let late = now + Duration::from_secs(100);
        let base = SimplexOptions::default();
        let mut checked = 0usize;

        // No deadline anywhere: unchanged, so a solve with no time limit stays
        // bit-identical to the pre-#1009 path.
        assert_eq!(node_lp_opts(&base, None).deadline, None);
        checked += 1;
        // Tree deadline only — the case the bug dropped on the floor.
        assert_eq!(node_lp_opts(&base, Some(late)).deadline, Some(late));
        checked += 1;
        // Caller's per-LP cap only: still honored when the tree has no budget.
        let capped = SimplexOptions {
            deadline: Some(early),
            ..base.clone()
        };
        assert_eq!(node_lp_opts(&capped, None).deadline, Some(early));
        checked += 1;
        // Both set: the EARLIER wins, in either order. Taking the later would let
        // one of the two budgets be silently ignored — the bug being fixed.
        assert_eq!(node_lp_opts(&capped, Some(late)).deadline, Some(early));
        checked += 1;
        let capped_late = SimplexOptions {
            deadline: Some(late),
            ..base.clone()
        };
        assert_eq!(
            node_lp_opts(&capped_late, Some(early)).deadline,
            Some(early)
        );
        checked += 1;

        // Every other field is carried through untouched: this composes a
        // deadline, it does not reset the caller's tuning (a silent revert of
        // `cold_dual_start` or `max_iter` here would be invisible in a bound).
        let tuned = SimplexOptions {
            max_iter: 12345,
            tol: 1e-9,
            cold_dual_start: true,
            warm_stall_guard: false,
            ..base.clone()
        };
        let out = node_lp_opts(&tuned, Some(late));
        assert_eq!(out.max_iter, 12345);
        assert_eq!(out.tol, 1e-9);
        assert!(out.cold_dual_start);
        assert!(!out.warm_stall_guard);
        checked += 4;

        assert_eq!(checked, 9, "probe fired on every arm");
    }

    /// The other half of the chain: an expired deadline reaching the LP must come
    /// back as `IterLimit`, and the tree must treat that as UNDECIDED — branch the
    /// region with the parent's valid bound inherited, never fathom it.
    ///
    /// This is why threading the deadline in is sound rather than merely
    /// convenient: cutting an LP short can only make the reported bound looser.
    /// If a future change ever routed `IterLimit` to a fathom, this fails.
    #[test]
    fn an_interrupted_node_lp_is_undecided_never_fathomed() {
        let spec = xy_min_spec();
        // Expired per-LP deadline, no tree deadline: the tree's between-node check
        // passes, so nodes really are processed and every node LP is cut at entry
        // (the iteration loop polls at `_iter == 0`).
        let opts = SimplexOptions {
            deadline: Some(Instant::now() - Duration::from_secs(1)),
            ..SimplexOptions::default()
        };
        let cfg = SpatialTreeConfig {
            max_nodes: 8,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let res = solve_spatial_tree(&spec, &cfg, &opts);

        assert!(
            res.node_count > 0,
            "no node was processed, probe never fired"
        );
        assert!(
            res.n_undecided >= 1,
            "an LP cut by its deadline was not recorded undecided: {res:?}"
        );
        // Never a false certificate off an interrupted LP.
        assert_ne!(
            res.status,
            TreeStatus::Optimal,
            "claimed Optimal with every node LP interrupted: {res:?}"
        );
        // The bound stays a valid lower bound for the true optimum (2.0).
        assert!(
            res.bound <= 2.0 + 1e-6,
            "interrupted search reported bound {} above the true optimum 2.0",
            res.bound
        );

        // Control: the identical search with no deadline decides its nodes, so the
        // assertions above are about the deadline and not about this spec.
        let clean = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert_eq!(
            clean.n_undecided, 0,
            "control run should decide every node LP: {clean:?}"
        );
    }

    /// #927 regression: ONLY a certified `Infeasible` licenses the tree to treat a
    /// region as empty.
    ///
    /// The false certificate on ex1252 (a certified `optimal` 216826.52 against a
    /// true optimum of 128893.74, under `DISCOPT_INTEGER_MULTILINEAR_REFORM` +
    /// `DISCOPT_MULTILINEAR_COUPLING_RLT`) came from exactly one line: the tree
    /// fathomed on `status != Optimal`, and the node LP had returned `Numerical`.
    /// That reformulation lifts `x^3` for an `x` near 2950, so the cubic's tangent
    /// envelope rows carry coefficients near `3*2950^2 = 2.6e7` and right-hand sides
    /// near `7.7e10` formed by a cancelling subtraction; at the box corner `x = ui`
    /// the row and the auxiliary column's own upper bound `ui^3` are two different
    /// roundings of the same number, leaving an absolute residual near 1e-5 that no
    /// LP feasibility tolerance can absorb. The simplex said so honestly
    /// (`Numerical`, not `Infeasible`) and was overruled.
    ///
    /// Pinning the mapping is what keeps that from coming back: a region is empty
    /// only when something PROVED it empty.
    #[test]
    fn only_certified_infeasible_proves_a_region_empty() {
        assert_eq!(verdict_for(LpStatus::Optimal), NodeVerdict::Bound);
        assert_eq!(verdict_for(LpStatus::Infeasible), NodeVerdict::EmptyRegion);
        for undecided in [
            LpStatus::Numerical,
            LpStatus::IterLimit,
            LpStatus::Unbounded,
        ] {
            assert_eq!(
                verdict_for(undecided),
                NodeVerdict::Undecided,
                "{undecided:?} is not a proof of emptiness and must not fathom"
            );
        }
    }
}

#[cfg(test)]
mod gap_criterion_tests {
    use super::*;

    #[test]
    fn an_unknown_bound_closes_no_gap() {
        for gap_tol in [1e-6, 1e300, f64::INFINITY] {
            for rel_gap_tol in [1e-4, f64::INFINITY] {
                let config = SpatialTreeConfig {
                    gap_tol,
                    rel_gap_tol,
                    ..Default::default()
                };
                assert!(!gap_closed(f64::NEG_INFINITY, 3.0, &config));
                assert!(gap_closed(3.0, 3.0, &config));
            }
        }
    }

    #[test]
    fn gap_closed_is_the_absolute_test_it_consolidates() {
        // `gap_closed` exists so the fathoming tests, the node-limit exit and
        // the terminal `Optimal` verdict cannot drift apart. It must therefore
        // stay EXACTLY the `bound >= inc - gap_tol` each of them spelled out
        // inline before, across the whole range of magnitudes -- a helper that
        // quietly differs from the four sites it replaced is worse than none.
        // (#1263's extra clause is disabled by the defaults used here.)
        let config = SpatialTreeConfig {
            gap_tol: 1e-4,
            ..Default::default()
        };
        let mut checked = 0usize;
        for &inc in &[-1e6, -1.0, -1e-8, 0.0, 1e-8, 1.0, 1e6] {
            for &gap in &[0.0, 1e-9, 1e-5, 1e-4, 1.1e-4, 1.0] {
                let bound = inc - gap;
                assert_eq!(
                    gap_closed(bound, inc, &config),
                    bound >= inc - config.gap_tol,
                    "inc={inc} gap={gap}"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 42, "probe ran {checked} comparisons");
    }

    #[test]
    fn relative_clause_rejects_small_magnitude_open_gaps() {
        // #1263: with `gap_tol = 1e-4` alone, st_z closed at incumbent 2.727e-5
        // over a bound of -5.6e-10 (true optimum 0). The conjoined clause is the
        // Python `_gap_values_converged` test: absolute 1e-6 OR relative 1e-4.
        let config = SpatialTreeConfig {
            gap_tol: 1e-4,
            rel_gap_tol: 1e-4,
            abs_gap_tol: 1e-6,
            ..Default::default()
        };
        let cases: [(f64, f64, bool); 8] = [
            (2.727e-5, -5.6e-10, false),       // st_z
            (0.1, 0.09995, false),             // relative 5e-4
            (-0.68607228, -0.68616931, false), // mathopt5_8 shape
            (4e-12, 0.0, true),                // absolute arm
            (0.1, 0.1 - 5e-7, true),           // absolute arm
            (100.0, 100.0 - 5e-5, true),       // |inc| > 1: unchanged
            (-1e6, -1e6 - 50.0, false),        // old absolute test already open
            (5.0, 5.0 - 5e-5, true),           // |inc| > 1: unchanged
        ];
        let mut checked = 0usize;
        for (inc, bound, want) in cases {
            assert_eq!(
                gap_closed(bound, inc, &config),
                want,
                "inc={inc} bound={bound}"
            );
            // The clause only ever tightens the absolute test.
            if want {
                assert!(bound >= inc - config.gap_tol);
            }
            checked += 1;
        }
        // At |inc| >= 1 with rel_gap_tol >= gap_tol the result is unchanged.
        for &inc in &[-1e6, -1.0, 1.0, 1e6] {
            for &gap in &[0.0, 1e-9, 1e-5, 1e-4, 1.1e-4, 1.0] {
                let bound = inc - gap;
                assert_eq!(
                    gap_closed(bound, inc, &config),
                    bound >= inc - config.gap_tol,
                    "inc={inc} gap={gap}"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 32, "probe ran {checked} comparisons");
    }

    #[test]
    fn conjoined_clause_never_closes_what_the_absolute_test_leaves_open() {
        // The #1260 hazard was a relative DISJUNCT loosening the fathom. #1263's
        // clause is a conjunct: for any `rel_gap_tol` / `abs_gap_tol` it may only
        // close a subset of what the absolute test alone closes.
        let mut checked = 0usize;
        for &inc in &[-1e5, -1.0, -1e-3, 0.0, 1e-3, 1.0, 1e5] {
            for &gap in &[0.0, 1e-9, 1e-7, 1e-5, 1e-4, 1e-2, 1.0, 11.0] {
                for &rel in &[0.0, 1e-9, 1e-4, 1.0, f64::INFINITY] {
                    for &abs in &[0.0, 1e-6, 1e-4, 10.0] {
                        let bound = inc - gap;
                        let base = SpatialTreeConfig {
                            gap_tol: 1e-4,
                            ..Default::default()
                        };
                        let conj = SpatialTreeConfig {
                            gap_tol: 1e-4,
                            rel_gap_tol: rel,
                            abs_gap_tol: abs,
                            ..Default::default()
                        };
                        if gap_closed(bound, inc, &conj) {
                            assert!(
                                gap_closed(bound, inc, &base),
                                "inc={inc} gap={gap} rel={rel} abs={abs}"
                            );
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 7 * 8 * 5 * 4, "probe ran {checked} comparisons");
    }

    #[test]
    fn a_tighter_gap_tol_never_widens_the_fathom() {
        // The #1260 review finding, pinned at the level it happened. A relative
        // second arm was briefly added here so this route would match the Python
        // tree's disjunction; on a large objective it turned a caller's TIGHTER
        // absolute tolerance into a fathom orders of magnitude LOOSER
        // (1e-9 requested, 10.0 effective at |inc| ~ 1e5). The criterion must be
        // monotone in `gap_tol`: shrinking it can only ever close fewer regions.
        let mut checked = 0usize;
        for &inc in &[-1e5, -1.0, 0.0, 1.0, 1e5] {
            for &gap in &[0.0, 1e-9, 1e-7, 1e-4, 1e-2, 1.0, 11.0] {
                let bound = inc - gap;
                let loose = SpatialTreeConfig {
                    gap_tol: 1e-4,
                    ..Default::default()
                };
                let tight = SpatialTreeConfig {
                    gap_tol: 1e-9,
                    ..Default::default()
                };
                if gap_closed(bound, inc, &tight) {
                    assert!(
                        gap_closed(bound, inc, &loose),
                        "tightening closed a region the looser tolerance does not: \
                         inc={inc} gap={gap}"
                    );
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 35, "probe ran {checked} comparisons");
    }

    /// #1656: the relative arm is judged on `inc + obj_offset`, the objective the
    /// caller is handed. The internal pair of the `(xy-1)^2` least squares
    /// (-1.102645878, -1.102743252; offset 1.13) is 8.8e-5 relative internally but
    /// 3.6e-3 relative once published, so it must stay open.
    #[test]
    fn relative_clause_uses_published_objective() {
        let base = SpatialTreeConfig {
            gap_tol: 1e-4,
            rel_gap_tol: 1e-4,
            abs_gap_tol: 1e-6,
            ..Default::default()
        };
        let with_off = SpatialTreeConfig {
            obj_offset: 1.13,
            ..base
        };
        let (inc, bound) = (-1.102645878110912, -1.1027432524576144);
        assert!(gap_closed(bound, inc, &base), "internal scale closes it");
        assert!(
            !gap_closed(bound, inc, &with_off),
            "published scale keeps it open"
        );
        // A gap within 1e-4 of the published 0.0273541 still closes.
        assert!(gap_closed(inc - 2.0e-6, inc, &with_off));
        // The offset only rescales the relative arm: the absolute arms ignore it.
        assert!(gap_closed(inc - 5e-7, inc, &with_off));
        assert!(!gap_closed(inc - 2e-4, inc, &with_off));
    }

    /// #1522: with no hook, `solve_spatial_tree_with_hook` is `solve_spatial_tree`
    /// node-for-node — the incumbent re-check was moved out of the feasible branch,
    /// and this pins that the move changed nothing.
    #[test]
    fn no_hook_is_node_for_node_identical() {
        let spec = super::tests::xy_min_spec();
        let cfg = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let a = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        let b = solve_spatial_tree_with_hook(&spec, &cfg, &SimplexOptions::default(), None);
        assert_eq!(a.status, b.status);
        assert_eq!(a.node_count, b.node_count);
        assert_eq!(a.incumbent, b.incumbent);
        assert_eq!(a.bound, b.bound);
        assert_eq!(
            (b.n_primal_hook_calls, b.n_primal_hook_improvements),
            (0, 0)
        );
    }

    /// `max x*y s.t. x + y <= 3` over `[0,2]^2` as `min -w`, optimum -2.25 at
    /// (1.5, 1.5). The root McCormick LP sits at `w = 3`, not tight, so the kernel
    /// has to branch before it can accept a point of its own.
    fn xy_max_spec() -> SpatialKernelSpec {
        SpatialKernelSpec {
            n_cols: 3,
            n_orig: 2,
            c: vec![0.0, 0.0, -1.0],
            integrality: vec![false, false, false],
            global_lo: vec![0.0, 0.0, -1e20],
            global_hi: vec![2.0, 2.0, 1e20],
            fixed_rows: vec![crate::bnb::spatial_kernel::FixedRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, 1.0],
                rhs: 3.0,
            }],
            terms: vec![EnvTerm::Bilinear { i: 0, j: 1, w: 2 }],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![0, 1],
            obj_floor: None,
        }
    }

    /// #1656: an [`IncumbentValueFn`] that echoes `cᵀx` is node-for-node the
    /// unpriced search; one that raises the value keeps the incumbent honest;
    /// `Reject` keeps every LP point out; `Decline` stops at the first tight point.
    #[test]
    fn incumbent_value_fn_answers() {
        let spec = super::tests::xy_min_spec();
        let cfg = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let opts = SimplexOptions::default();
        let base = solve_spatial_tree(&spec, &cfg, &opts);

        let mut echo = |_x: &[f64], lp: f64| IncumbentPrice::Value(lp);
        let e = solve_spatial_tree_with_hooks(&spec, &cfg, &opts, None, Some(&mut echo));
        assert_eq!((e.status, e.node_count), (base.status, base.node_count));
        assert_eq!((e.incumbent, e.bound), (base.incumbent, base.bound));
        assert!(
            e.n_incumbent_value_calls >= 1,
            "the function was never consulted"
        );
        assert_eq!(e.n_incumbent_value_raised, 0);

        let mut raise = |_x: &[f64], lp: f64| IncumbentPrice::Value(lp + 1.0);
        let r = solve_spatial_tree_with_hooks(&spec, &cfg, &opts, None, Some(&mut raise));
        assert!(r.n_incumbent_value_raised >= 1);
        // Every accepted value is some tight point's `cᵀx + 1`, and a tight point's
        // `cᵀx` is the optimum up to lifted slack.
        if let (Some(ri), Some(bi)) = (r.incumbent, base.incumbent) {
            assert!(
                ri >= bi + 1.0 - 1e-4,
                "a raised price was not kept: {ri} vs {bi}"
            );
        }

        let mut reject = |_x: &[f64], _lp: f64| IncumbentPrice::Reject;
        let j = solve_spatial_tree_with_hooks(&spec, &cfg, &opts, None, Some(&mut reject));
        assert!(
            j.incumbent.is_none(),
            "a rejected point became the incumbent"
        );

        let mut decline = |_x: &[f64], _lp: f64| IncumbentPrice::Decline;
        let d = solve_spatial_tree_with_hooks(&spec, &cfg, &opts, None, Some(&mut decline));
        assert_eq!(d.status, TreeStatus::Declined);
        assert_eq!(d.n_incumbent_value_calls, 1);
        assert!(d.node_count <= base.node_count);
    }

    #[test]
    fn a_row_misses_a_box_only_past_the_tolerance_of_a_point() {
        let misses = |rhs: f64, hi: f64| {
            let row = FixedRow {
                cols: vec![0, 1],
                coeffs: vec![-64.0, 63.0],
                rhs,
            };
            row_misses_box(&row, &[0.0, 0.0], &[hi, 1.0], &[true, false], 1e-5)
        };
        assert!(misses(-65536.0 - 3e-5, 1024.0));
        // What propagation leaves of an integer that the row pushes past its bound.
        assert!(misses(-65536.0 - 3e-5, 1024.0 + 5e-7));
        assert!(!misses(-65536.0 - 9e-7, 1024.0));
        assert!(!misses(-65536.0, 1024.0));
        assert!(!misses(-1e30, 1e20));
    }

    /// #1938: a pricer that rejects a point whose binary sits within `int_tol` of
    /// an integer but whose integral realisation violates a big-M row must not
    /// stall the tree. `min -y*v - x + c*z + w` s.t. `x - M*z <= 0`,
    /// `x - w <= eps`, `y + v = 2`: the node LPs return `z = eps/M = 1e-6`, and
    /// spatial branching keeps that value in both children. Branching the
    /// near-integral `z` at its floor/ceil excludes it; the tree then certifies
    /// the true optimum `-1 - eps + c = -1.005` at `z = 1`.
    #[test]
    fn rejected_near_integral_point_branches_the_integer() {
        use crate::bnb::spatial_kernel::FixedRow;
        let (eps, big_m, c) = (1e-2, 1e4, 5e-3);
        // cols: x, w, z (binary), y, v, t = y*v
        let spec = SpatialKernelSpec {
            n_cols: 6,
            n_orig: 5,
            c: vec![-1.0, 1.0, c, 0.0, 0.0, -1.0],
            integrality: vec![false, false, true, false, false, false],
            global_lo: vec![0.0, 0.0, 0.0, 0.0, 0.0, -1e20],
            global_hi: vec![big_m, big_m, 1.0, 2.0, 2.0, 1e20],
            fixed_rows: vec![
                FixedRow {
                    cols: vec![0, 2],
                    coeffs: vec![1.0, -big_m],
                    rhs: 0.0,
                },
                FixedRow {
                    cols: vec![0, 1],
                    coeffs: vec![1.0, -1.0],
                    rhs: eps,
                },
                FixedRow {
                    cols: vec![3, 4],
                    coeffs: vec![1.0, 1.0],
                    rhs: 2.0,
                },
                FixedRow {
                    cols: vec![3, 4],
                    coeffs: vec![-1.0, -1.0],
                    rhs: -2.0,
                },
            ],
            terms: vec![EnvTerm::Bilinear { i: 3, j: 4, w: 5 }],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        let cfg = SpatialTreeConfig {
            max_nodes: 20_000,
            gap_tol: 1e-6,
            ..SpatialTreeConfig::default()
        };
        // The integral realisation the caller verifies: `z` snapped.
        let mut rejected = 0usize;
        let mut snap_check = |x: &[f64], lp: f64| {
            if x[0] - big_m * x[2].round() > 1e-6 {
                rejected += 1;
                IncumbentPrice::Reject
            } else {
                IncumbentPrice::Value(lp)
            }
        };
        let r = solve_spatial_tree_with_hooks(
            &spec,
            &cfg,
            &SimplexOptions::default(),
            None,
            Some(&mut snap_check),
        );
        assert!(
            rejected >= 1,
            "the probe never produced a near-integral point"
        );
        assert_eq!(r.status, TreeStatus::Optimal, "{r:?}");
        let inc = r.incumbent.expect("no incumbent");
        let opt = -1.0 - eps + c;
        assert!((inc - opt).abs() < 1e-5, "incumbent {inc} vs optimum {opt}");
        assert!(
            r.bound <= opt + 1e-6,
            "bound {} above optimum {opt}",
            r.bound
        );
        assert!(
            (r.incumbent_x[2] - 1.0).abs() < 1e-9,
            "z = {}",
            r.incumbent_x[2]
        );
    }

    /// #2441 item 7: the LNS hook runs only on its node schedule and only with an
    /// incumbent; a better verified point is adopted, a hook returning nothing (or
    /// `lns_hook_every == 0`) leaves the search node-for-node unchanged.
    #[test]
    fn lns_hook_runs_on_schedule_and_is_adopted_only_on_improvement() {
        let spec = xy_max_spec();
        let cfg = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            initial_incumbent: Some(-1.0),
            ..SpatialTreeConfig::default()
        };
        let base = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert!(base.node_count > 4, "the control must branch: {base:?}");

        // Off: the hook is never called and the tree is the control's.
        let mut never = |_c: &LnsHookCall<'_>| -> Option<(f64, Vec<f64>)> { panic!("called") };
        let off = solve_spatial_tree_lns(
            &spec,
            &cfg,
            &SimplexOptions::default(),
            None,
            None,
            None,
            Some(&mut never),
        );
        assert_eq!(off.node_count, base.node_count);
        assert_eq!(off.n_lns_hook_calls, 0);

        // On, finding nothing: called at multiples of 2 only, search unchanged.
        let every = SpatialTreeConfig {
            lns_hook_every: 2,
            ..cfg
        };
        let mut seen: Vec<usize> = Vec::new();
        let mut bounds_ok = true;
        let mut nothing = |c: &LnsHookCall<'_>| -> Option<(f64, Vec<f64>)> {
            seen.push(c.node_count);
            bounds_ok &= (c.global_bound)() <= -2.25 + 1e-6
                && c.incumbent
                    .map(|v| v >= -2.25 - 1e-9)
                    .unwrap_or(c.node_count == 1);
            None
        };
        let quiet = solve_spatial_tree_lns(
            &spec,
            &every,
            &SimplexOptions::default(),
            None,
            None,
            None,
            Some(&mut nothing),
        );
        assert_eq!(quiet.node_count, base.node_count);
        assert!(quiet.bound == base.bound && quiet.incumbent == base.incumbent);
        assert_eq!(seen.first(), Some(&1), "node 1 is always offered: {seen:?}");
        assert!(
            seen.len() > 1 && seen[1..].iter().all(|n| n % 2 == 0),
            "{seen:?}"
        );
        assert_eq!(quiet.n_lns_hook_calls, seen.len());
        assert!(
            bounds_ok,
            "a global bound above the optimum reached the hook"
        );

        // On, returning the optimum: adopted, counted, bound still valid.
        let mut good = |_c: &LnsHookCall<'_>| -> Option<(f64, Vec<f64>)> {
            Some((-2.25, vec![1.5, 1.5, 2.25]))
        };
        let res = solve_spatial_tree_lns(
            &spec,
            &every,
            &SimplexOptions::default(),
            None,
            None,
            None,
            Some(&mut good),
        );
        assert_eq!(res.status, TreeStatus::Optimal);
        assert!((res.incumbent.expect("incumbent") + 2.25).abs() < 1e-9);
        assert_eq!(res.n_lns_hook_improvements, 1);
        assert!(
            res.bound <= -2.25 + 1e-6,
            "bound {} above the optimum",
            res.bound
        );
        assert!(res.node_count <= base.node_count);
    }

    /// #1522: a hook handing back the optimum at the root is adopted, recorded as
    /// the incumbent point, never moves the bound above the optimum, and costs no
    /// nodes; a hook that finds nothing is consulted but leaves the search
    /// node-for-node unchanged.
    #[test]
    fn primal_hook_is_adopted_only_on_improvement() {
        let spec = xy_max_spec();
        let cfg = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let base = solve_spatial_tree(&spec, &cfg, &SimplexOptions::default());
        assert!(
            base.node_count > 1,
            "the control must need to branch: {base:?}"
        );

        let mut calls = 0usize;
        let mut good = |_x: &[f64], _inc: Option<f64>| -> Option<(f64, Vec<f64>)> {
            calls += 1;
            Some((-2.25, vec![1.5, 1.5, 2.25])) // feasible and optimal
        };
        let res =
            solve_spatial_tree_with_hook(&spec, &cfg, &SimplexOptions::default(), Some(&mut good));
        assert_eq!(res.status, TreeStatus::Optimal);
        let inc = res.incumbent.expect("incumbent");
        assert!((inc + 2.25).abs() < 1e-9, "incumbent {inc} != -2.25");
        assert!(
            res.bound <= -2.25 + 1e-6,
            "bound {} above the optimum",
            res.bound
        );
        assert!(res.n_primal_hook_improvements >= 1);
        assert_eq!(res.n_primal_hook_calls, calls);
        assert!(
            res.node_count <= base.node_count,
            "an optimal cutoff from node 1 cost nodes: {} > {}",
            res.node_count,
            base.node_count
        );

        let mut nothing = |_x: &[f64], _inc: Option<f64>| -> Option<(f64, Vec<f64>)> { None };
        let res_w = solve_spatial_tree_with_hook(
            &spec,
            &cfg,
            &SimplexOptions::default(),
            Some(&mut nothing),
        );
        assert!(
            res_w.n_primal_hook_calls >= 1,
            "the hook was never consulted"
        );
        assert_eq!(res_w.n_primal_hook_improvements, 0);
        assert_eq!(res_w.node_count, base.node_count);
        assert_eq!(res_w.incumbent, base.incumbent);
        assert_eq!(res_w.bound, base.bound);
    }

    /// Where every node LP is unbounded, the hook is still asked for a first point, at the
    /// finite centre of the box.
    #[test]
    fn primal_hook_is_asked_where_the_lp_is_unbounded() {
        let mut spec = xy_max_spec();
        spec.global_lo.fill(-1e20);
        spec.global_hi.fill(1e20);
        spec.fixed_rows.clear();
        let opts = SimplexOptions::default();
        for asked in [false, true] {
            let cfg = SpatialTreeConfig {
                max_nodes: 2,
                hook_fractional_points: asked,
                ..SpatialTreeConfig::default()
            };
            let mut calls = 0usize;
            let mut second = |x: &[f64], inc: Option<f64>| -> Option<(f64, Vec<f64>)> {
                assert!(inc.is_none() && x.iter().all(|v| v.is_finite()), "{x:?}");
                calls += 1;
                (calls == 2).then(|| (-2.25, vec![1.5, 1.5, 2.25]))
            };
            let res = solve_spatial_tree_with_hook(&spec, &cfg, &opts, Some(&mut second));
            assert_ne!(res.status, TreeStatus::Optimal);
            assert_eq!(calls, if asked { 2 } else { 0 });
            assert_eq!(res.incumbent, asked.then_some(-2.25));
        }
    }

    /// #2092: the frontier memory budget ends the search like the node budget --
    /// `NodeLimit`, flagged `frontier_capped`, with a bound still valid -- and an
    /// unbinding budget changes nothing.
    #[test]
    fn frontier_budget_stops_with_a_valid_bound() {
        let spec = three_term_spec();
        let opts = SimplexOptions::default();
        let base = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-5,
            ..SpatialTreeConfig::default()
        };
        let free = solve_spatial_tree(&spec, &base, &opts);
        assert_eq!(free.status, TreeStatus::Optimal);
        assert!(!free.frontier_capped);
        assert!(free.node_count > 3, "the probe needs a tree: {free:?}");

        let capped = solve_spatial_tree(
            &spec,
            &SpatialTreeConfig {
                max_open_nodes: 2,
                ..base
            },
            &opts,
        );
        assert_eq!(capped.status, TreeStatus::NodeLimit, "{capped:?}");
        assert!(capped.frontier_capped);
        assert!(capped.node_count < free.node_count);
        // Stopping never fabricates a bound: still below the optimum 2.0.
        assert!(
            capped.bound <= 2.0 + 1e-6,
            "bound {} above optimum",
            capped.bound
        );

        let roomy = solve_spatial_tree(
            &spec,
            &SpatialTreeConfig {
                max_open_nodes: 1_000_000,
                ..base
            },
            &opts,
        );
        assert_eq!(
            (roomy.status, roomy.node_count, roomy.frontier_capped),
            (free.status, free.node_count, false)
        );
        assert_eq!((roomy.incumbent, roomy.bound), (free.incumbent, free.bound));
    }

    /// #2892: plunging changes the node order only. Under every rule and gap threshold
    /// the certified optimum is best-bound's, and a search stopped at any node count
    /// reports a bound at or below the optimum (the sibling a plunge left behind is
    /// still counted).
    #[test]
    fn plunging_keeps_the_optimum_and_every_partial_bound_valid_2892() {
        let opts = SimplexOptions::default();
        let mut checked = 0;
        let mut reordered = false;
        for spec in [three_term_spec(), convex_iqp_spec()] {
            let base = SpatialTreeConfig {
                max_nodes: 5000,
                gap_tol: 1e-5,
                ..SpatialTreeConfig::default()
            };
            let off = solve_spatial_tree(&spec, &base, &opts);
            assert_eq!(off.status, TreeStatus::Optimal);
            let opt = off.incumbent.unwrap();
            for plunge in [
                PlungeRule::Wider,
                PlungeRule::Narrower,
                PlungeRule::Down,
                PlungeRule::Up,
            ] {
                for plunge_min_gap in [f64::INFINITY, 0.01, 0.0] {
                    let cfg = SpatialTreeConfig {
                        plunge,
                        plunge_min_gap,
                        ..base
                    };
                    let on = solve_spatial_tree(&spec, &cfg, &opts);
                    assert_eq!(on.status, TreeStatus::Optimal, "{plunge:?}");
                    assert!((on.incumbent.unwrap() - opt).abs() <= 1e-4, "{on:?}");
                    reordered |= on.node_count != off.node_count;
                    for max_nodes in 1..on.node_count.min(40) {
                        let cut = solve_spatial_tree(
                            &spec,
                            &SpatialTreeConfig { max_nodes, ..cfg },
                            &opts,
                        );
                        assert!(
                            cut.bound <= opt + 1e-6,
                            "{plunge:?} at {max_nodes} nodes: bound {} above {opt}",
                            cut.bound
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 100, "only {checked} partial bounds checked");
        assert!(reordered, "no rule changed the search on either model");
    }

    /// #2892: which child each rule takes, and when a plunge goes on.
    #[test]
    fn plunge_rule_picks_the_side_it_names_2892() {
        // Split [0, 10] at 2: the upper child is the wider one.
        assert!(PlungeRule::Wider.goes_up(false, 2.0, 2.0, 0.0, 10.0));
        assert!(!PlungeRule::Narrower.goes_up(false, 2.0, 2.0, 0.0, 10.0));
        assert!(PlungeRule::Narrower.goes_up(false, 8.0, 8.0, 0.0, 10.0));
        assert!(!PlungeRule::Down.goes_up(false, 8.0, 8.0, 0.0, 10.0));
        assert!(PlungeRule::Up.goes_up(false, 2.0, 2.0, 0.0, 10.0));
        // An integer column (split at floor + 0.5) goes to the side it rounds to.
        assert!(PlungeRule::Narrower.goes_up(true, 3.8, 3.5, 0.0, 10.0));
        assert!(!PlungeRule::Narrower.goes_up(true, 3.2, 3.5, 0.0, 10.0));

        let on = SpatialTreeConfig {
            plunge: PlungeRule::Narrower,
            plunge_min_gap: 0.01,
            ..SpatialTreeConfig::default()
        };
        assert!(plunge_on(5.0, f64::NEG_INFINITY, None, &on));
        assert!(plunge_on(90.0, 90.0, Some(100.0), &on));
        assert!(!plunge_on(99.5, 99.5, Some(100.0), &on));
        // A node that has used more than `plunge_max_quot` of the gap ends the plunge.
        assert!(plunge_on(92.0, 90.0, Some(100.0), &on));
        assert!(!plunge_on(93.0, 90.0, Some(100.0), &on));
        // An open region with no bound yet leaves the whole gap to use.
        assert!(plunge_on(93.0, f64::NEG_INFINITY, Some(100.0), &on));
        // The gap is relative to the published objective (offset included).
        let shifted = SpatialTreeConfig {
            obj_offset: 900.0,
            ..on
        };
        assert!(!plunge_on(95.0, 95.0, Some(100.0), &shifted));
        assert!(!plunge_on(90.0, 90.0, None, &SpatialTreeConfig::default()));
    }

    /// #2925: a plunge leaves the node with the smallest bound open, so what a watched search
    /// reports as its bound is that node's, not the one of the node it is at: the bound never
    /// falls, and is never above the optimum.
    #[test]
    fn a_plunge_reports_the_bound_of_the_whole_search_2925() {
        let spec = three_term_spec();
        let config = SpatialTreeConfig {
            plunge: PlungeRule::Narrower,
            plunge_min_gap: 0.0,
            plunge_max_quot: 1e9,
            max_nodes: 20_000,
            ..SpatialTreeConfig::default()
        };
        let mut seen: Vec<f64> = Vec::new();
        let mut watch = |p: &TreeProgress| {
            seen.push(p.bound);
            false
        };
        let r = solve_spatial_tree_watched(
            &spec,
            &config,
            &SimplexOptions::default(),
            None,
            None,
            Some(&mut watch as &mut WatchFn),
        );
        assert_eq!(r.status, TreeStatus::Optimal);
        let best = r.incumbent.unwrap();
        assert!(seen.len() > 20, "{}", seen.len());
        assert!(seen.iter().all(|&b| b <= best + 1e-9));
        assert!(seen.windows(2).all(|w| w[1] >= w[0] - 1e-9), "{seen:?}");
    }

    /// A nonconvex box-constrained problem with several lifted terms that needs a
    /// real tree to certify (#1935; shared with #2092's frontier-budget test).
    fn three_term_spec() -> SpatialKernelSpec {
        use crate::bnb::spatial_kernel::FixedRow;
        // min  w01 - 2 w12 + s0 - x2   with w01 = x0*x1, w12 = x1*x2, s0 = x0^2
        // s.t. x0 + x1 + x2 <= 2.5,   x in [-1, 2]^3.
        SpatialKernelSpec {
            n_cols: 6,
            n_orig: 3,
            c: vec![0.0, 0.0, -1.0, 1.0, -2.0, 1.0],
            integrality: vec![false; 6],
            global_lo: vec![-1.0, -1.0, -1.0, -1e20, -1e20, -1e20],
            global_hi: vec![2.0, 2.0, 2.0, 1e20, 1e20, 1e20],
            fixed_rows: vec![FixedRow {
                cols: vec![0, 1, 2],
                coeffs: vec![1.0, 1.0, 1.0],
                rhs: 2.5,
            }],
            terms: vec![
                EnvTerm::Bilinear { i: 0, j: 1, w: 3 },
                EnvTerm::Bilinear { i: 1, j: 2, w: 4 },
                EnvTerm::Monomial {
                    i: 0,
                    s: 5,
                    p: 2,
                    hold_big: true,
                },
            ],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    /// #1935: `warm_start_children` changes how node LPs START, never what the
    /// search may conclude. On a nonconvex box-constrained problem with several
    /// lifted terms (two bilinear products, a square, a linear coupling row), the
    /// warm and cold searches must both certify, agree on the optimum to the gap,
    /// keep each bound below the other arm's incumbent, and the warm arm must
    /// actually have warm-started (the probe-fired check, CLAUDE.md §6). Off, no
    /// node may warm-start.
    #[test]
    fn warm_start_children_certifies_the_cold_optimum() {
        let spec = three_term_spec();
        let base = SpatialTreeConfig {
            max_nodes: 20_000,
            gap_tol: 1e-6,
            ..SpatialTreeConfig::default()
        };
        let warm_cfg = SpatialTreeConfig {
            warm_start_children: true,
            ..base
        };
        let opts = SimplexOptions::default();
        let cold = solve_spatial_tree(&spec, &base, &opts);
        let warm = solve_spatial_tree(&spec, &warm_cfg, &opts);
        let mut checked = 0usize;

        assert_eq!(cold.status, TreeStatus::Optimal, "{cold:?}");
        assert_eq!(warm.status, TreeStatus::Optimal, "{warm:?}");
        checked += 2;
        assert!(cold.node_count > 3, "too few nodes to exercise inheritance");
        assert_eq!(cold.n_warm_starts, 0, "flag off must never warm-start");
        assert_eq!(cold.n_warm_shape_mismatch, 0);
        checked += 3;
        assert!(warm.n_warm_starts > 0, "warm arm never warm-started");
        // Every node but the root has an inherited basis.
        assert!(warm.n_warm_starts + warm.n_warm_shape_mismatch < warm.node_count);
        checked += 2;
        let (ic, iw) = (cold.incumbent.unwrap(), warm.incumbent.unwrap());
        assert!((ic - iw).abs() <= 2e-6, "incumbents {ic} vs {iw}");
        // Each arm's certified bound is a valid lower bound: never above an
        // incumbent either arm found.
        assert!(warm.bound <= ic + 1e-9 && warm.bound <= iw + 1e-9);
        assert!(cold.bound <= ic + 1e-9 && cold.bound <= iw + 1e-9);
        checked += 3;
        // The incumbent is feasible for the original problem.
        let x = &warm.incumbent_x;
        assert!(x[0] + x[1] + x[2] <= 2.5 + 1e-6);
        let obj = x[0] * x[1] - 2.0 * x[1] * x[2] + x[0] * x[0] - x[2];
        assert!(
            (obj - iw).abs() <= 1e-4,
            "objective at point {obj} vs incumbent {iw}"
        );
        checked += 2;
        assert_eq!(
            checked, 12,
            "warm-start tree probe did not run every assertion"
        );
    }

    /// #1935: a node whose LP decides nothing hands its children the basis it was
    /// itself started from. Forcing undecided LPs with a tiny pivot cap, every
    /// LP-solved node except the root must then be warm-started: the root solved,
    /// and each later node inherits from its nearest solved ancestor. Before this,
    /// an undecided node handed down nothing and its whole subtree solved cold.
    #[test]
    fn undecided_nodes_pass_their_inherited_basis_down() {
        let spec = probe_spec_1935();
        let cfg = SpatialTreeConfig {
            max_nodes: 4_000,
            gap_tol: 1e-6,
            warm_start_children: true,
            ..SpatialTreeConfig::default()
        };
        let mut checked = 0usize;
        let mut exercised = 0usize;
        for max_iter in [3usize, 4, 5, 6, 8] {
            let opts = SimplexOptions {
                max_iter,
                ..SimplexOptions::default()
            };
            // Read off each node, not off `n_lp_solves`: a node can solve more than
            // one LP (the widened re-solve of a tolerance-level infeasibility).
            let (mut solved, mut cold) = (0usize, Vec::new());
            let mut observe = |o: &NodeObservation<'_>| {
                solved += 1;
                if !(o.result.warm_started || o.result.warm_shape_mismatch) {
                    cold.push(o.id);
                }
            };
            let res =
                solve_spatial_tree_observed(&spec, &cfg, &opts, None, None, Some(&mut observe));
            if res.root_status != "bounded" {
                continue;
            }
            assert!(solved > 1, "max_iter={max_iter}: only the root was solved");
            assert_eq!(
                cold,
                vec![1],
                "max_iter={max_iter}: a solved node other than the root started cold: {res:?}"
            );
            checked += 1;
            if res.n_undecided > 0 {
                exercised += 1;
            }
        }
        assert!(checked > 0, "no run solved its root");
        assert!(exercised > 0, "no run produced an undecided node LP");
    }

    /// #1995: the pre-propagation re-solve keeps the certificate honest where node
    /// LPs fail. A small `max_iter` makes node LPs end `IterLimit` (undecided); with
    /// the retry ON every run must still report a bound `<=` the true optimum and
    /// never certify a wrong value, and the retry must actually run in some of them.
    #[test]
    fn undecided_retry_never_certifies_a_wrong_value() {
        let spec = probe_spec_1935();
        let base = SpatialTreeConfig {
            max_nodes: 4_000,
            gap_tol: 1e-6,
            ..SpatialTreeConfig::default()
        };
        let reference = solve_spatial_tree(&spec, &base, &SimplexOptions::default());
        assert_eq!(reference.status, TreeStatus::Optimal, "{reference:?}");
        // At `x0 = -1, x1 = x2 = 7/4`, on the row with multiplier 9/2. The incumbent of a run
        // may be better than that, by what a point may miss the row.
        let opt = -8.625;
        let control = reference.incumbent.expect("the control run certifies");
        assert!((control - opt).abs() <= 1e-5, "{control}");
        let cfg = SpatialTreeConfig {
            undecided_unpropagated_retry: true,
            ..base
        };
        let mut checked = 0usize;
        let mut retried = 0usize;
        for max_iter in [2usize, 3, 4, 5, 6, 8] {
            let opts = SimplexOptions {
                max_iter,
                ..SimplexOptions::default()
            };
            let res = solve_spatial_tree(&spec, &cfg, &opts);
            assert!(
                res.bound <= opt + 1e-9,
                "max_iter={max_iter}: bound {} above the optimum {opt}",
                res.bound
            );
            if res.status == TreeStatus::Optimal {
                let inc = res.incumbent.expect("optimal carries an incumbent");
                assert!(
                    (inc - opt).abs() <= 1e-5,
                    "max_iter={max_iter}: {inc} vs {opt}"
                );
            }
            assert!(res.n_prop_retry_decided <= res.n_prop_retries);
            checked += 1;
            retried += res.n_prop_retries;
        }
        assert!(checked > 0);
        assert!(retried > 0, "no run re-solved an undecided node");
    }

    /// #1995: where every node LP decides, the retry flag changes nothing.
    #[test]
    fn undecided_retry_is_neutral_when_every_node_decides() {
        for spec in [
            super::tests::xy_min_spec(),
            probe_spec_1935(),
            convex_iqp_spec(),
        ] {
            let off = SpatialTreeConfig {
                max_nodes: 4_000,
                gap_tol: 1e-6,
                ..SpatialTreeConfig::default()
            };
            let on = SpatialTreeConfig {
                undecided_unpropagated_retry: true,
                ..off
            };
            let a = solve_spatial_tree(&spec, &off, &SimplexOptions::default());
            let b = solve_spatial_tree(&spec, &on, &SimplexOptions::default());
            assert_eq!(a.n_undecided, 0, "control must decide every node: {a:?}");
            assert_eq!(b.n_prop_retries, 0);
            assert_eq!(a.status, b.status);
            assert_eq!(a.node_count, b.node_count);
            assert_eq!(a.n_lp_solves, b.n_lp_solves);
            assert_eq!(a.bound.to_bits(), b.bound.to_bits());
            assert_eq!(a.incumbent.map(f64::to_bits), b.incumbent.map(f64::to_bits));
        }
    }

    fn probe_spec_1935() -> SpatialKernelSpec {
        use crate::bnb::spatial_kernel::FixedRow;
        SpatialKernelSpec {
            n_cols: 6,
            n_orig: 3,
            c: vec![0.0, 0.0, -1.0, 1.0, -2.0, 1.0],
            integrality: vec![false; 6],
            global_lo: vec![-1.0, -1.0, -1.0, -1e20, -1e20, -1e20],
            global_hi: vec![2.0, 2.0, 2.0, 1e20, 1e20, 1e20],
            fixed_rows: vec![FixedRow {
                cols: vec![0, 1, 2],
                coeffs: vec![1.0, 1.0, 1.0],
                rhs: 2.5,
            }],
            terms: vec![
                EnvTerm::Bilinear { i: 0, j: 1, w: 3 },
                EnvTerm::Bilinear { i: 1, j: 2, w: 4 },
                EnvTerm::Monomial {
                    i: 0,
                    s: 5,
                    p: 2,
                    hold_big: true,
                },
            ],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    /// #1962: `min x0² + x1² + x0·x1 − 7x0 − 8x1` over integers in `[0, 10]²` with
    /// `x0 + x1 <= 6`. Columns `x0, x1, s0 = x0², s1 = x1², w = x0·x1`; the
    /// objective's quadratic part is positive definite, which the per-term
    /// McCormick relaxation cannot see.
    fn convex_iqp_spec() -> SpatialKernelSpec {
        use crate::bnb::spatial_kernel::BlfTerm;
        SpatialKernelSpec {
            n_cols: 5,
            n_orig: 2,
            c: vec![-7.0, -8.0, 1.0, 1.0, 1.0],
            integrality: vec![true, true, false, false, false],
            global_lo: vec![0.0, 0.0, 0.0, 0.0, 0.0],
            global_hi: vec![10.0, 10.0, 100.0, 100.0, 100.0],
            fixed_rows: vec![FixedRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, 1.0],
                rhs: 6.0,
            }],
            terms: vec![
                EnvTerm::Monomial {
                    i: 0,
                    s: 2,
                    p: 2,
                    hold_big: true,
                },
                EnvTerm::Monomial {
                    i: 1,
                    s: 3,
                    p: 2,
                    hold_big: true,
                },
            ],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![BlfTerm {
                a_cols: vec![0],
                a_coeffs: vec![1.0],
                a_const: 0.0,
                b_cols: vec![1],
                b_coeffs: vec![1.0],
                b_const: 0.0,
                w: 4,
                square: false,
                form_ranges: [crate::bnb::mccormick_patch::NO_FORM_RANGE; 2],
                clip_by_aux: false,
            }],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    /// #2472: a square of a two-column form, `w = (x0 - x1)^2`, at a box where `x0` is
    /// 1e-3 wide and `x1` is 2 wide. Equal shares tie and the lowest column, the
    /// narrow one, wins; splitting it cannot shrink the secant gap (`width^2 / 4`
    /// of `x0 - x1`, almost all of it from `x1`). `blf_width_share` picks `x1`.
    #[test]
    fn blf_width_share_branches_the_wide_operand_2472() {
        use crate::bnb::spatial_kernel::BlfTerm;
        let spec = SpatialKernelSpec {
            n_cols: 3,
            n_orig: 2,
            c: vec![0.0, 0.0, 1.0],
            integrality: vec![false; 3],
            global_lo: vec![0.0, 0.0, 0.0],
            global_hi: vec![3.0, 3.0, 9.0],
            fixed_rows: vec![],
            terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![BlfTerm {
                a_cols: vec![0, 1],
                a_coeffs: vec![1.0, -1.0],
                a_const: 0.0,
                b_cols: vec![0, 1],
                b_coeffs: vec![1.0, -1.0],
                b_const: 0.0,
                w: 2,
                square: true,
                form_ranges: [crate::bnb::mccormick_patch::NO_FORM_RANGE; 2],
                clip_by_aux: false,
            }],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        let lo = [1.0, 0.0, 0.0];
        let hi = [1.001, 2.0, 9.0];
        // LP point: x0 - x1 = 0, but the secant lets w sit at 1.
        let x = [1.0, 1.0, 1.0];
        let root_w = [3.0, 3.0, 9.0];
        let sums = [vec![0.0; 3], vec![0.0; 3]];
        let cnts = [vec![0usize; 3], vec![0usize; 3]];
        let mut cfg = SpatialTreeConfig::default();
        let off = spatial_score_pick(
            &spec,
            &x,
            (&lo, &hi),
            &root_w,
            &cfg,
            (&sums, &cnts),
            f64::INFINITY,
        );
        assert_eq!(off, Some(0), "equal shares tie to the lowest column");
        cfg.blf_width_share = true;
        let on = spatial_score_pick(
            &spec,
            &x,
            (&lo, &hi),
            &root_w,
            &cfg,
            (&sums, &cnts),
            f64::INFINITY,
        );
        assert_eq!(on, Some(1));
        // Each column's reach: |coeff| * width(form) * width(c), twice for a square.
        let t = &spec.blf_terms[0];
        let r0 = blf_operand_reach(t, 0, &lo, &hi);
        let r1 = blf_operand_reach(t, 1, &lo, &hi);
        assert!((r0 - 2.0 * 2.001 * 0.001).abs() < 1e-12, "{r0}");
        assert!((r1 - 2.0 * 2.001 * 2.0).abs() < 1e-12, "{r1}");
    }

    /// #1990: on a model with integer columns the hook runs only at LP points
    /// integral on every integer column, never twice on one integer assignment
    /// (a kernel-accepted incumbent aside), and a hook that finds nothing leaves
    /// the search node-for-node unchanged.
    #[test]
    fn primal_hook_waits_for_integral_unseen_points() {
        let spec = convex_iqp_spec();
        let cfg = SpatialTreeConfig::default();
        let opts = SimplexOptions::default();
        let base = solve_spatial_tree(&spec, &cfg, &opts);
        assert_eq!(base.status, TreeStatus::Optimal);
        let mut seen: Vec<(Vec<i64>, bool)> = Vec::new();
        let mut rec = |x: &[f64], _inc: Option<f64>| -> Option<(f64, Vec<f64>)> {
            let integral = (0..2).all(|j| (x[j] - x[j].round()).abs() <= 1e-5);
            seen.push(((0..2).map(|j| x[j].round() as i64).collect(), integral));
            None
        };
        let res = solve_spatial_tree_with_hook(&spec, &cfg, &opts, Some(&mut rec));
        assert_eq!(res.node_count, base.node_count);
        assert_eq!(res.incumbent, base.incumbent);
        assert_eq!(res.bound, base.bound);
        assert_eq!(res.n_primal_hook_calls, seen.len());
        assert!(!seen.is_empty(), "the hook was never consulted");
        // Every call is at an integral point (a kernel incumbent is one too).
        let mut checks = 0usize;
        for (_, integral) in &seen {
            assert!(*integral, "hook called at a fractional point: {seen:?}");
            checks += 1;
        }
        // At most one repeat per accepted incumbent (those bypass the dedup).
        let mut keys: Vec<&Vec<i64>> = seen.iter().map(|(k, _)| k).collect();
        keys.sort();
        keys.dedup();
        assert!(seen.len() - keys.len() <= base.node_count, "{seen:?}");
        assert!(checks >= 1);
    }

    /// #2894: `hook_near_tol` adds calls at nearly feasible LP points that beat the
    /// incumbent, and only there; a hook that finds nothing leaves the search as it
    /// was, and its near calls back off (the gaps between them at least double).
    #[test]
    fn primal_hook_is_offered_nearly_feasible_points_with_a_back_off() {
        let spec = xy_max_spec();
        let off = SpatialTreeConfig {
            max_nodes: 5000,
            gap_tol: 1e-7,
            ..SpatialTreeConfig::default()
        };
        let near = SpatialTreeConfig {
            hook_near_tol: 1e-2,
            ..off
        };
        let opts = SimplexOptions::default();
        let run = |cfg: &SpatialTreeConfig| {
            let mut seen: Vec<(f64, f64, Option<f64>)> = Vec::new();
            let mut rec = |x: &[f64], inc: Option<f64>| -> Option<(f64, Vec<f64>)> {
                seen.push((max_rel_term_gap(&spec, x), dot(&spec.c, x), inc));
                None
            };
            let res = solve_spatial_tree_with_hook(&spec, cfg, &opts, Some(&mut rec));
            (res, seen)
        };
        let (a, seen_off) = run(&off);
        let (b, seen_near) = run(&near);
        assert_eq!(a.n_primal_hook_near_calls, 0);
        assert!(b.n_primal_hook_near_calls >= 1, "never fired: {b:?}");
        assert_eq!(b.n_primal_hook_calls, seen_near.len());
        assert_eq!(
            b.n_primal_hook_calls,
            seen_off.len() + b.n_primal_hook_near_calls
        );
        assert_eq!(a.node_count, b.node_count);
        assert!(a.bound == b.bound && a.incumbent == b.incumbent);
        // Every call the setting added meets its three conditions.
        let extra: Vec<_> = seen_near.iter().filter(|c| !seen_off.contains(c)).collect();
        assert!(!extra.is_empty());
        for (gap, obj, inc) in extra {
            assert!(*gap <= 1e-2, "gap {gap}");
            assert!(inc.map(|v| *obj < v).unwrap_or(true), "{obj} vs {inc:?}");
        }
        // Waits 1, 2, 4, ...: k fruitless near calls span at least 2^(k-1) nodes.
        let k = b.n_primal_hook_near_calls as u32;
        assert!(2usize.pow(k - 1) <= b.node_count, "{k} in {}", b.node_count);
    }

    /// #2651: `min Σ (x_i − t_i)²` over `[-5, 5]^n` with `x_i + x_{i+1} >= −2`, the
    /// issue's separable shape. `t` repeats `(−1.5, −1.5, 1)`: in each triple the
    /// first pair is pushed to `(−1, −1)` and every other row is slack, so the
    /// optimum is `0.5` per triple. Most terms cost nothing at the LP point, so the
    /// most violated tangents are on terms the LP moves for free.
    fn separable_chain_spec(n_triples: usize) -> (SpatialKernelSpec, f64) {
        let n = 3 * n_triples;
        let t: Vec<f64> = (0..n)
            .map(|i| if i % 3 == 2 { 1.0 } else { -1.5 })
            .collect();
        let spec = SpatialKernelSpec {
            n_cols: 2 * n,
            n_orig: n,
            c: [vec![0.0; n], vec![1.0; n]].concat(),
            integrality: vec![false; 2 * n],
            global_lo: [vec![-5.0; n], vec![0.0; n]].concat(),
            global_hi: [vec![5.0; n], vec![100.0; n]].concat(),
            fixed_rows: (0..n - 1)
                .map(|i| FixedRow {
                    cols: vec![i, i + 1],
                    coeffs: vec![-1.0, -1.0],
                    rhs: 2.0,
                })
                .collect(),
            terms: (0..n)
                .map(|i| EnvTerm::AffineSquare {
                    j: i,
                    w: n + i,
                    coeff: 1.0,
                    cst: -t[i],
                })
                .collect(),
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        (spec, 0.5 * n_triples as f64)
    }

    /// #2651: with the whole objective one form, a round adds one aggregated
    /// tangent and the tree does not certify within the node budget; split into
    /// its separable blocks, with the round cap counting the objective once, the
    /// root closes and the tree certifies the known optimum. Every bound of both
    /// arms stays at or below it.
    #[test]
    fn split_convex_forms_certify_a_separable_objective_2651() {
        let (spec, opt) = separable_chain_spec(20);
        let opts = SimplexOptions::default();
        let off = SpatialTreeConfig {
            cut_rounds_root: 30,
            cut_rounds_node: 3,
            max_nodes: 300,
            ..SpatialTreeConfig::default()
        };
        let on = SpatialTreeConfig {
            cut_split_forms: true,
            ..off
        };
        let r_off = solve_spatial_tree(&spec, &off, &opts);
        let r_on = solve_spatial_tree(&spec, &on, &opts);
        let mut checked = 0usize;
        for r in [&r_off, &r_on] {
            assert!(
                r.bound <= opt + 1e-6 && r.root_bound <= opt + 1e-6,
                "{r:?} vs {opt}"
            );
            // An incumbent is the lifted objective of a point whose products are
            // within `mccormick_tol` of exact, 60 of them: 1e-4 below is allowed.
            if let Some(inc) = r.incumbent {
                assert!(inc >= opt - 1e-4, "{r:?} vs {opt}");
            }
            checked += 1;
        }
        assert_eq!(r_off.n_cut_forms, 1, "{r_off:?}");
        assert_eq!(r_on.n_cut_forms, 60, "{r_on:?}");
        assert_eq!(r_on.status, TreeStatus::Optimal, "{r_on:?}");
        assert!(
            (r_on.incumbent.unwrap() - opt).abs() <= 1e-4,
            "{r_on:?} vs {opt}"
        );
        assert!(
            opt - r_on.root_bound <= 1e-4 * opt,
            "split root {} vs optimum {opt}",
            r_on.root_bound
        );
        assert_ne!(r_off.status, TreeStatus::Optimal, "{r_off:?}");
        assert!(r_on.root_bound > r_off.root_bound, "{r_on:?} vs {r_off:?}");
        eprintln!(
            "2651 off: {:?} root {} bound {} nodes {}; on: {:?} root {} bound {} nodes {}",
            r_off.status,
            r_off.root_bound,
            r_off.bound,
            r_off.node_count,
            r_on.status,
            r_on.root_bound,
            r_on.bound,
            r_on.node_count
        );
        assert_eq!(checked, 2);
    }

    /// #1962: the separation loop tightens the root, keeps every bound valid, and
    /// certifies the same optimum as the single-solve tree, cold and warm.
    #[test]
    fn convex_cut_loop_tightens_root_and_certifies_the_same_optimum() {
        let spec = convex_iqp_spec();
        // Brute-force oracle over the integer grid.
        let mut opt = f64::INFINITY;
        for a in 0..=10 {
            for b in 0..=10 {
                let (x, y) = (a as f64, b as f64);
                if x + y <= 6.0 {
                    opt = opt.min(x * x + y * y + x * y - 7.0 * x - 8.0 * y);
                }
            }
        }
        let opts = SimplexOptions::default();
        let mut checked = 0usize;
        for warm in [false, true] {
            let off = SpatialTreeConfig {
                warm_start_children: warm,
                ..SpatialTreeConfig::default()
            };
            let on = SpatialTreeConfig {
                cut_rounds_root: 20,
                cut_rounds_node: 3,
                ..off
            };
            let r_off = solve_spatial_tree(&spec, &off, &opts);
            let r_on = solve_spatial_tree(&spec, &on, &opts);
            assert_eq!(r_off.status, TreeStatus::Optimal, "{r_off:?}");
            assert_eq!(r_on.status, TreeStatus::Optimal, "{r_on:?}");
            assert_eq!(
                r_off.n_cut_forms + r_off.n_cut_rounds + r_off.n_cuts_added,
                0
            );
            assert_eq!(r_on.n_cut_forms, 1, "the objective form was not certified");
            assert!(r_on.n_cut_rounds > 0 && r_on.n_cuts_added > 0, "{r_on:?}");
            checked += 5;
            for r in [&r_off, &r_on] {
                assert!((r.incumbent.unwrap() - opt).abs() <= 1e-6, "{r:?} vs {opt}");
                assert!(r.bound <= opt + 1e-9 && r.root_bound <= opt + 1e-9, "{r:?}");
                checked += 2;
            }
            // The cuts close most of the root gap the envelopes leave.
            assert!(
                r_on.root_bound > r_off.root_bound + 0.5 * (opt - r_off.root_bound),
                "root {} (off {}) vs optimum {opt}",
                r_on.root_bound,
                r_off.root_bound
            );
            assert!(r_on.node_count <= r_off.node_count, "{r_on:?} vs {r_off:?}");
            checked += 2;
            if warm {
                // The extended / restricted bases always fit their node LPs.
                assert!(r_on.n_warm_starts > 0);
                assert_eq!(r_on.n_warm_shape_mismatch, 0);
                checked += 2;
            }
        }
        assert_eq!(
            checked,
            2 * 11 + 2,
            "cut-loop probe did not run every assertion"
        );
    }

    /// #2894: a floor closes a region the way its own bound would, is part of the
    /// result's bound, and never lifts it over the incumbent.
    #[test]
    fn a_caller_floor_closes_the_tree() {
        use super::{solve_spatial_tree_floored, FloorHookReply};
        let spec = convex_iqp_spec();
        let opts = SimplexOptions::default();
        let cfg = SpatialTreeConfig::default();
        let plain = solve_spatial_tree(&spec, &cfg, &opts);
        let (opt, x) = (plain.incumbent.unwrap(), plain.incumbent_x.clone());
        let run = |floor: f64, point: Option<(f64, Vec<f64>)>| {
            let mut hook = |_: Option<f64>, gb: f64| {
                assert!(gb <= opt + 1e-9);
                FloorHookReply {
                    floor: Some(floor),
                    point: point.clone(),
                    next_after_s: None,
                }
            };
            solve_spatial_tree_floored(
                &spec,
                &cfg,
                &opts,
                None,
                None,
                None,
                None,
                None,
                Some(&mut hook),
                0.0,
            )
        };
        let (closed, floor, calls) = run(opt - 1e-9, Some((opt, x)));
        assert_eq!(
            (closed.status, calls, floor),
            (TreeStatus::Optimal, 1, opt - 1e-9)
        );
        assert!(closed.node_count < plain.node_count, "{closed:?}");
        assert!((opt - 1e-9..=opt).contains(&closed.bound), "{closed:?}");
        // A floor that closes nothing changes nothing.
        let (loose, _, calls) = run(opt - 50.0, None);
        assert_eq!((calls, loose.node_count), (1, plain.node_count));
        assert_eq!(
            (loose.incumbent, loose.bound),
            (plain.incumbent, plain.bound)
        );
    }

    /// A violation counts as much as the accuracy asked for makes it worth.
    #[test]
    fn the_unit_of_a_cut_follows_the_accuracy() {
        use super::{cut_unit, CUT_UNIT_LEAST};
        let config = |rel, abs, offset| SpatialTreeConfig {
            rel_gap_tol: rel,
            abs_gap_tol: abs,
            obj_offset: offset,
            ..SpatialTreeConfig::default()
        };
        let own = config(1e-4, 1e-6, 0.0);
        let cases = [
            (1.0, 1.0, 1.0),
            (-300.0, -300.0, 1.0),
            (0.1, 0.05, 0.1),
            (1.5e-5, 0.0, 0.01),
            (0.0, 0.0, 0.01),
            // A small value says nothing while much better ones are possible.
            (0.0, -1000.0, 1.0),
            (1.5e-5, -0.2, 0.200015),
        ];
        for (value, bound, unit) in cases {
            let is = cut_unit(&own, Some(value), bound);
            assert!((is - unit).abs() < 1e-12, "{value} {bound}: {is}");
        }
        // The value is the one the caller sees.
        let shifted = config(1e-4, 1e-6, 7.0);
        assert_eq!(cut_unit(&shifted, Some(-6.0), -6.0), 1.0);
        let fine = config(1e-9, 0.0, 0.0);
        assert_eq!(cut_unit(&fine, Some(1.0), 0.0), CUT_UNIT_LEAST);
        // Without a point, or without a relative gap, as ever.
        assert_eq!(cut_unit(&own, None, 0.0), 1.0);
        let none = config(f64::INFINITY, 0.0, 0.0);
        assert_eq!(cut_unit(&none, Some(0.0), 0.0), 1.0);
    }

    /// #2893: the tail test never touches the first rounds, stops a flat tail and
    /// lets a climbing one run.
    #[test]
    fn uni_tail_runs_only_while_it_pays() {
        use super::{uni_tail_pays, UNI_TAIL_START};
        let flat = vec![100.0; UNI_TAIL_START + 1];
        assert!(uni_tail_pays(&flat[..UNI_TAIL_START], 1.0));
        assert!(!uni_tail_pays(&flat, 1.0));
        let climb = |step: f64| -> Vec<f64> { (0..60).map(|k| 100.0 + step * k as f64).collect() };
        assert!(uni_tail_pays(&climb(1e-3), 1.0));
        assert!(!uni_tail_pays(&climb(1e-5), 1.0));
        // Near zero the gain is absolute.
        let small: Vec<f64> = (0..60).map(|k| -1e-3 + 1e-5 * k as f64).collect();
        assert!(uni_tail_pays(&small, 1.0));
    }

    /// `DISCOPT_KERNEL_UNI_TANGENT_CUTS`: tangents whose root rounds raise
    /// nothing are undone and not run below the root, so the tree is the one
    /// without them, node for node. The atom `w = exp(u)` sits in no
    /// row and costs next to nothing: its root tangent is violated and moves
    /// the objective by less than the stall test's step (MINLPLib gsg_0001 was this case at scale).
    #[test]
    fn uni_tangents_that_raise_nothing_at_the_root_leave_the_tree_unchanged() {
        use crate::bnb::spatial_kernel::UniTerm;
        // Without the squares (they are tangent atoms too): `-7x - 8y + xy`
        // over the integer grid, so the tree still branches.
        let mut spec = convex_iqp_spec();
        spec.terms.clear();
        spec.c[2] = 0.0;
        spec.c[3] = 0.0;
        // `x + y <= 6.5` so the root LP is fractional and the tree branches.
        spec.fixed_rows[0].rhs = 6.5;
        // `w = exp(u)`, `u` in [0, 2]. The costs pull `u` up and `w` down at a
        // ratio between the envelope's tangent slopes, so the LP sits at a
        // breakpoint of the under-estimator, below the curve; a tangent there
        // raises the objective by about 1e-8, below the stall test's 1e-6
        // relative step.
        spec.n_cols += 2;
        spec.c.extend([-1.5e-7, 1e-7]);
        spec.integrality.extend([false, false]);
        spec.global_lo.extend([0.0, -10.0]);
        spec.global_hi.extend([2.0, 10.0]);
        spec.uni_terms.push(UniTerm {
            cols: vec![5],
            coeffs: vec![1.0],
            cst: 0.0,
            w: 6,
            atom: mc::Univariate::Exp,
            branch_through: false,
        });
        let opts = SimplexOptions::default();
        let off = SpatialTreeConfig::default();
        let on = SpatialTreeConfig {
            uni_cut_rounds_root: 30,
            uni_cut_rounds_node: 3,
            ..off
        };
        let r_off = solve_spatial_tree(&spec, &off, &opts);
        let r_on = solve_spatial_tree(&spec, &on, &opts);
        let mut checked = 0usize;
        assert_eq!(r_off.status, TreeStatus::Optimal, "{r_off:?}");
        assert_eq!(r_on.status, TreeStatus::Optimal, "{r_on:?}");
        checked += 2;
        // The probe fired: a root round was separated and undone.
        assert_eq!(r_off.n_uni_rounds_undone, 0);
        assert_eq!(r_on.n_uni_rounds_undone, 1, "{r_on:?}");
        assert!(!r_off.uni_below_root && !r_on.uni_below_root, "{r_on:?}");
        checked += 3;
        assert!(r_off.node_count > 1, "the tree must branch: {r_off:?}");
        assert_eq!(r_on.node_count, r_off.node_count);
        assert_eq!(r_on.incumbent, r_off.incumbent);
        assert_eq!(r_on.bound, r_off.bound);
        // The undone round's bound still counts (its rows are valid), so the
        // root bound may only rise, and stays below the optimum.
        let opt = r_off.incumbent.unwrap();
        assert!(r_on.root_bound >= r_off.root_bound, "{r_on:?}");
        assert!(r_on.root_bound <= opt + 1e-9, "{r_on:?}");
        assert_eq!((r_on.n_cut_rounds, r_on.n_cuts_added), (0, 0), "{r_on:?}");
        assert_eq!(
            (r_on.n_uni_cut_rounds, r_on.n_uni_cuts_added),
            (0, 0),
            "{r_on:?}"
        );
        checked += 8;
        assert_eq!(checked, 13, "gating probe did not run every assertion");
    }

    /// #1962: a child inherits exactly the cuts binding at its parent, and the
    /// parent's basis restricted to them stays square and consistent.
    #[test]
    fn binding_cuts_drops_basic_cut_rows_and_their_slacks() {
        use crate::lp::basis::{AT_LOWER, AT_UPPER, BASIC};
        let cut = |r: f64| FixedRow {
            cols: vec![0],
            coeffs: vec![1.0],
            rhs: r,
        };
        let cuts = NodeCuts::new(vec![cut(1.0), cut(2.0), cut(3.0)], vec![false, true, false]);
        // n_cols = 2, two base rows (slacks 2, 3) and three cut rows (slacks 4..7).
        let basis = Basis {
            dse: None,
            col_status: vec![BASIC, AT_LOWER, AT_LOWER, BASIC, BASIC, AT_UPPER, BASIC],
            basic_vars: vec![0, 3, 4, 6, 2],
        };
        // Row 2 (slack 4) and row 4 (slack 6) are basic, so only the middle cut is binding.
        let (kept, b) = binding_cuts(2, &cuts, basis.clone(), true);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].rhs, 2.0);
        // #2686: the kept cut carries its own scope.
        assert_eq!(*kept.local, vec![true]);
        let b = b.unwrap();
        assert_eq!(
            b.col_status,
            vec![BASIC, AT_LOWER, AT_LOWER, BASIC, AT_UPPER]
        );
        assert_eq!(b.basic_vars, vec![0, 3, 2]);
        assert_eq!(b.col_status.len(), 2 + b.basic_vars.len());
        // Without a warm start the cuts are filtered the same way.
        let (kept2, b2) = binding_cuts(2, &cuts, basis, false);
        assert_eq!(kept2.len(), 1);
        assert!(b2.is_none());
        // A basis that does not span the rows hands the cuts down unfiltered.
        let short = Basis {
            dse: None,
            col_status: vec![BASIC; 3],
            basic_vars: vec![0],
        };
        let (kept3, b3) = binding_cuts(2, &cuts, short, true);
        assert_eq!(kept3.len(), 3);
        assert!(b3.is_none());
        // Every cut binding (all slacks nonbasic): the basis passes through
        // unchanged. n_cols = 5, two base rows and the three cuts.
        let all = Basis {
            dse: None,
            col_status: [vec![BASIC; 5], vec![AT_LOWER; 5]].concat(),
            basic_vars: vec![0, 1, 2, 3, 4],
        };
        let (kept4, b4) = binding_cuts(5, &cuts, all.clone(), true);
        assert_eq!(kept4.len(), 3);
        assert_eq!(b4.unwrap().col_status, all.col_status);
    }

    /// #1962: the integral-point probe finds a tight point from an integral but
    /// untight LP point and changes no bound's validity.
    #[test]
    fn int_fix_probe_accepts_only_tight_points() {
        let spec = convex_iqp_spec();
        let opts = SimplexOptions::default();
        let base = SpatialTreeConfig::default();
        let probe = SpatialTreeConfig {
            int_fix_probe: true,
            ..base
        };
        let r0 = solve_spatial_tree(&spec, &base, &opts);
        let r1 = solve_spatial_tree(&spec, &probe, &opts);
        assert_eq!(r0.n_int_probes, 0);
        assert_eq!(r1.status, TreeStatus::Optimal, "{r1:?}");
        assert!(r1.n_int_probes > 0, "probe never fired: {r1:?}");
        assert!((r1.incumbent.unwrap() - r0.incumbent.unwrap()).abs() <= 1e-6);
        // The accepted point is genuinely feasible: integral, and its objective
        // recomputed from the operands matches the incumbent.
        let x = &r1.incumbent_x;
        assert!((x[0] - x[0].round()).abs() <= 1e-6 && (x[1] - x[1].round()).abs() <= 1e-6);
        let obj = x[0] * x[0] + x[1] * x[1] + x[0] * x[1] - 7.0 * x[0] - 8.0 * x[1];
        assert!(
            (obj - r1.incumbent.unwrap()).abs() <= 1e-6,
            "{obj} vs {r1:?}"
        );
        assert!(x[0] + x[1] <= 6.0 + 1e-9);
    }
}

/// #2686: a univariate tangent is valid only on the box it was separated over, so
/// a dual proof built from a Farkas ray that weights one must not enter the
/// tree-global pool.
#[cfg(test)]
mod local_cut_proof_tests {
    use super::*;
    use crate::bnb::spatial_kernel::{EnvTerm, FixedRow};

    fn row(entries: &[(usize, f64)], rhs: f64) -> FixedRow {
        let (cols, coeffs) = entries.iter().copied().unzip();
        FixedRow { cols, coeffs, rhs }
    }

    /// `min x³ − 3x + 100y + v² − 2.3v` with `z = 0 ⇒ x > 0` (infeasible: the first
    /// row needs `x³ − 3x ≤ −2.25`) and `z = 1 ⇒ x ∈ [−3, −2], y ≥ 0.5`. The minimum
    /// is 30.6775 at `(x,u,z,y,v,s,r) = (−3,1,1,0.5,1.15,0,0)`. The tangent to
    /// `w = x³` separated on the `z = 0` side cuts the `z = 1` optimum off.
    fn spec() -> SpatialKernelSpec {
        // x, u, z, y, v, s, r, w = x^3, t = v^2
        SpatialKernelSpec {
            n_orig: 7,
            n_cols: 9,
            c: vec![-3., 0., 0., 100., -2.3, 0., 0., 1., 1.],
            integrality: vec![false, true, true, false, false, false, false, false, false],
            global_lo: vec![-3., 1., 0., 0., 0., -100., -100., -27., 0.],
            global_hi: vec![3., 2., 1., 1., 3., 100., 100., 27., 9.],
            fixed_rows: vec![
                row(&[(0, -3.), (1, 1.), (5, 1.), (6, -1.), (7, 1.)], -1.25),
                row(&[(5, -1.), (6, 1.)], 0.),
                row(&[(0, -1.), (2, -3.000001)], -0.000001),
                row(&[(0, 1.), (2, 5.)], 3.),
                row(&[(2, -1.), (3, -1.)], -0.5),
                row(&[(2, 1.), (3, -1.)], 0.5),
            ],
            terms: vec![
                EnvTerm::Monomial {
                    i: 0,
                    s: 7,
                    p: 3,
                    hold_big: true,
                },
                EnvTerm::Monomial {
                    i: 4,
                    s: 8,
                    p: 2,
                    hold_big: true,
                },
            ],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    const OPT: f64 = 30.6775;

    #[test]
    fn tangent_local_to_one_branch_does_not_prune_the_sibling() {
        let spec = spec();
        let mut checked = 0usize;
        for seed in [None, Some(82.0)] {
            for learn in [false, true] {
                let config = SpatialTreeConfig {
                    max_nodes: 50,
                    uni_cut_rounds_root: 30,
                    uni_cut_rounds_node: 3,
                    initial_incumbent: seed,
                    dual_proof_propagation: learn,
                    ..Default::default()
                };
                let t = solve_spatial_tree(&spec, &config, &SimplexOptions::default());
                let tag = format!(
                    "seed={seed:?} learn={learn}: {:?} {:?} {}",
                    t.status, t.incumbent, t.bound
                );
                if learn {
                    // The probe fired: the `z = 0` node was proved empty and its
                    // ray examined; with the tangent excluded neither it nor the
                    // global-rows LP proves anything (both were what learned the
                    // false row before #2686).
                    assert_eq!(t.dual_proof.n_rays, 1, "{tag} {:?}", t.dual_proof);
                    assert_eq!(t.dual_proof.n_learned, 0, "{tag} {:?}", t.dual_proof);
                    assert_eq!(t.dual_proof.n_fathoms, 0, "{tag} {:?}", t.dual_proof);
                }
                assert_eq!(t.status, TreeStatus::Optimal, "{tag}");
                let inc = t.incumbent.expect("an incumbent");
                assert!((inc - OPT).abs() <= 1e-5, "{tag}");
                // The certificate: the bound never crosses the true optimum.
                assert!(t.bound <= OPT + 1e-6, "{tag}");
                checked += 1;
            }
        }
        assert_eq!(checked, 4);
    }
}
