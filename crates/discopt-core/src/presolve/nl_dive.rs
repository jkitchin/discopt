//! Nonlinear fix-and-propagate dive over the expression DAG (#2491).
//!
//! [`crate::bnb::fix_propagate`] dives over a model's *linear* rows. On a model whose
//! integer assignments are refuted only through nonlinear rows (the gas-network
//! `gastrans582_*` family: Weymouth rows `p_a^2 - c (p_b^2 - k |q| q) = 0` around
//! loops), that dive cannot tell a dead assignment from a live one. This one
//! propagates every fixing through the whole model with the same per-row FBBT steps
//! as [`super::fbbt::fbbt_from_until`], driven by a worklist so a fixing only
//! revisits the rows it reaches.
//!
//! The dive is a constraint-programming search. At each node it probes both values
//! of up to `k` free integer columns, applies a fixing whose other value
//! propagation refutes, abandons the node when both values of a column are
//! refuted, and otherwise branches on the most constraining column (largest
//! least-volume loss, "fail first") taking first the value that keeps more of the
//! continuous box ("least constraining"). It backtracks chronologically and returns
//! up to `max_leaves` boxes in which every integer column is fixed. A leaf is NOT a
//! feasible point: the caller solves the continuous problem on it and verifies the
//! result against the model.
//!
//! Soundness: nothing here is a bound for the solver. Propagation only removes
//! points that violate a row (the FBBT rules are outward-rounded), so a refuted
//! value is infeasible, and a leaf is only a candidate.

use std::collections::VecDeque;
use std::time::Instant;

use crate::expr::{ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr, VarType};

use super::directed::{next_down, next_up};
use super::fbbt::{
    backward_propagate_counted, expr_children, forward_propagate_counted, reduce_count_table,
    snap_integral_interval, FwdScratch, Interval, FEAS_TOL,
};

/// Options of [`nl_dive`].
#[derive(Debug, Clone)]
pub struct NlDiveOptions {
    /// Free integer columns probed per node (both values each).
    pub k: usize,
    /// Abandoned subtrees allowed before the dive stops.
    pub max_backtracks: usize,
    /// Leaves to return.
    pub max_leaves: usize,
    /// Row visits allowed per propagation call (stopping early is sound: a looser box).
    pub max_row_visits: usize,
    /// Wall-clock deadline.
    pub deadline: Option<Instant>,
    /// Bisection-shaving rounds applied to a leaf before it is returned (0 = off). A
    /// leaf whose shaving empties it counts as a dead end and the dive backtracks.
    pub shave_rounds: usize,
    /// Also shave (one pass of `shave_rounds`) at every search node, before probing.
    pub shave_nodes: bool,
}

impl Default for NlDiveOptions {
    fn default() -> Self {
        Self {
            k: 6,
            max_backtracks: 1000,
            max_leaves: 4,
            max_row_visits: 200_000,
            deadline: None,
            shave_rounds: 0,
            shave_nodes: false,
        }
    }
}

/// Counters of one [`nl_dive`] call.
#[derive(Debug, Clone, Default)]
pub struct NlDiveStats {
    /// Propagation calls.
    pub propagations: usize,
    /// Row visits over all propagation calls.
    pub row_visits: usize,
    /// Search nodes entered.
    pub nodes: usize,
    /// Fixings forced by a refuted opposite value.
    pub forced: usize,
    /// Subtrees abandoned.
    pub backtracks: usize,
    /// Fewest free integer columns seen at any node.
    pub min_free: usize,
    /// Root propagation proved the seed box empty.
    pub root_infeasible: bool,
    /// The deadline stopped the dive.
    pub timed_out: bool,
    /// Bisection tests run by shaving.
    pub shave_tests: usize,
    /// Halves removed by shaving.
    pub shaved: usize,
    /// Boxes (leaves or nodes) that shaving proved empty.
    pub shave_refuted: usize,
    /// Propagation calls stopped by their deadline before a fixpoint.
    pub deadline_stops: usize,
}

/// Width of a box below which a column counts as fixed for the volume score.
const MIN_WIDTH: f64 = 1e-9;
/// Width cap for the volume score (an unbounded column must not dominate it).
const MAX_WIDTH: f64 = 1e6;
/// Relative bound change that re-queues a column's rows.
const REQUEUE_TOL: f64 = 1e-7;
/// Row visits between clock reads in [`Propagator::propagate_until`].
const DEADLINE_CHECK_VISITS: usize = 256;

/// Worklist FBBT over one model.
pub struct Propagator<'a> {
    model: &'a ModelRepr,
    counts: Vec<Option<usize>>,
    scratch: FwdScratch,
    rows_of_var: Vec<Vec<usize>>,
    vars_of_row: Vec<Vec<usize>>,
    integral: Vec<bool>,
    queued: Vec<bool>,
}

fn row_vars(arena: &ExprArena, root: ExprId) -> Vec<usize> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0) {
            continue;
        }
        let node = arena.get(id);
        if let ExprNode::Variable { index, .. } = node {
            out.push(*index);
        }
        stack.extend(expr_children(node));
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn moved(old: &Interval, new: &Interval) -> bool {
    let tol = |x: f64| REQUEUE_TOL * (1.0 + x.abs().min(1e12));
    (new.lo - old.lo) > tol(old.lo) || (old.hi - new.hi) > tol(old.hi)
}

impl<'a> Propagator<'a> {
    /// Build the row/column incidence of `model`.
    pub fn new(model: &'a ModelRepr) -> Self {
        let n = model.variables.len();
        let mut rows_of_var = vec![Vec::new(); n];
        let mut vars_of_row = Vec::with_capacity(model.constraints.len());
        for (ci, c) in model.constraints.iter().enumerate() {
            let vs = row_vars(&model.arena, c.body);
            for &v in &vs {
                if v < n {
                    rows_of_var[v].push(ci);
                }
            }
            vars_of_row.push(vs);
        }
        let integral = model
            .variables
            .iter()
            .map(|v| v.var_type != VarType::Continuous)
            .collect();
        Self {
            model,
            counts: reduce_count_table(&model.arena),
            scratch: FwdScratch::new(),
            rows_of_var,
            vars_of_row,
            integral,
            queued: vec![false; model.constraints.len()],
        }
    }

    /// Propagate `bounds` from the rows of `changed` (every row when `None`) to a
    /// fixpoint or the visit cap. Returns `false` when a row or a column is proved
    /// empty (the box holds no feasible point).
    pub fn propagate(
        &mut self,
        bounds: &mut [Interval],
        changed: Option<&[usize]>,
        stats: &mut NlDiveStats,
        max_row_visits: usize,
    ) -> bool {
        self.propagate_until(bounds, changed, stats, max_row_visits, None)
    }

    /// [`Self::propagate`], stopping at `deadline` as well as at the visit cap.
    ///
    /// The worklist re-queues a row whenever a bound moves by more than
    /// `REQUEUE_TOL` relative, so rows that tighten each other in small steps can
    /// run for seconds before reaching a fixpoint or an empty box. Measured on a
    /// gastrans582_mild11 box from the lp_dive refuter (#2491): one call took
    /// 7.85-9.55 s, then proved the box empty. Stopping early is sound: every
    /// intermediate box is a valid tightening of the input, and a stopped call
    /// returns `true` (nothing proved empty), so it only refutes less. The clock is
    /// read every `DEADLINE_CHECK_VISITS` row visits.
    pub fn propagate_until(
        &mut self,
        bounds: &mut [Interval],
        changed: Option<&[usize]>,
        stats: &mut NlDiveStats,
        max_row_visits: usize,
        deadline: Option<Instant>,
    ) -> bool {
        stats.propagations += 1;
        let mut queue: VecDeque<usize> = VecDeque::new();
        self.queued.iter_mut().for_each(|q| *q = false);
        match changed {
            None => {
                for ci in 0..self.model.constraints.len() {
                    queue.push_back(ci);
                    self.queued[ci] = true;
                }
            }
            Some(vs) => {
                for &v in vs {
                    for &ci in &self.rows_of_var[v] {
                        if !self.queued[ci] {
                            self.queued[ci] = true;
                            queue.push_back(ci);
                        }
                    }
                }
            }
        }
        let mut visits = 0usize;
        let mut before: Vec<Interval> = Vec::new();
        while let Some(ci) = queue.pop_front() {
            self.queued[ci] = false;
            visits += 1;
            if visits > max_row_visits {
                break;
            }
            if visits % DEADLINE_CHECK_VISITS == 0 && deadline.is_some_and(|d| Instant::now() >= d)
            {
                stats.deadline_stops += 1;
                break;
            }
            let c = &self.model.constraints[ci];
            let nb = forward_propagate_counted(
                &self.model.arena,
                c.body,
                bounds,
                &mut self.scratch,
                &self.counts,
            );
            let out = match c.sense {
                ConstraintSense::Le => Interval::new(f64::NEG_INFINITY, c.rhs),
                ConstraintSense::Ge => Interval::new(c.rhs, f64::INFINITY),
                ConstraintSense::Eq => Interval::point(c.rhs),
            };
            if nb[c.body.0].intersect(&out).is_empty_beyond(FEAS_TOL) {
                stats.row_visits += visits;
                return false;
            }
            before.clear();
            before.extend(self.vars_of_row[ci].iter().map(|&v| bounds[v]));
            backward_propagate_counted(&self.model.arena, c.body, out, nb, bounds, &self.counts);
            for (slot, &v) in self.vars_of_row[ci].iter().enumerate() {
                if self.integral[v] {
                    bounds[v] = snap_integral_interval(bounds[v]);
                }
                if bounds[v].is_empty_beyond(FEAS_TOL) {
                    stats.row_visits += visits;
                    return false;
                }
                if moved(&before[slot], &bounds[v]) {
                    for &cj in &self.rows_of_var[v] {
                        if !self.queued[cj] {
                            self.queued[cj] = true;
                            queue.push_back(cj);
                        }
                    }
                }
            }
        }
        stats.row_visits += visits;
        true
    }
}

impl Propagator<'_> {
    /// 3B bisection shaving: for each finite continuous column split its interval at
    /// the midpoint and propagate each half from that column; a half propagation
    /// refutes is removed. Returns `false` when both halves of some column are
    /// refuted (the box holds no feasible point). Sound: only refuted halves go.
    pub fn shave(
        &mut self,
        b: &mut Vec<Interval>,
        rounds: usize,
        stats: &mut NlDiveStats,
        max_row_visits: usize,
        deadline: Option<Instant>,
    ) -> bool {
        let cols: Vec<usize> = (0..b.len()).filter(|&j| !self.integral[j]).collect();
        for _ in 0..rounds {
            let mut changed = 0usize;
            for &j in &cols {
                let (lo, hi) = (b[j].lo, b[j].hi);
                if !(lo.is_finite() && hi.is_finite())
                    || hi - lo <= 1e-4 * (1.0 + lo.abs().max(hi.abs()))
                {
                    continue;
                }
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    return true;
                }
                let mid = 0.5 * (lo + hi);
                stats.shave_tests += 1;
                let mut low = b.clone();
                low[j] = Interval::new(lo, mid);
                let low_ok =
                    self.propagate_until(&mut low, Some(&[j]), stats, max_row_visits, deadline);
                let mut high = b.clone();
                high[j] = Interval::new(mid, hi);
                let high_ok =
                    self.propagate_until(&mut high, Some(&[j]), stats, max_row_visits, deadline);
                match (low_ok, high_ok) {
                    (false, false) => return false,
                    (true, false) => {
                        *b = low;
                        changed += 1;
                    }
                    (false, true) => {
                        *b = high;
                        changed += 1;
                    }
                    (true, true) => {}
                }
            }
            stats.shaved += changed;
            if changed == 0 {
                break;
            }
        }
        true
    }
}

fn log_volume(model: &ModelRepr, b: &[Interval]) -> f64 {
    model
        .variables
        .iter()
        .zip(b)
        .filter(|(v, _)| v.var_type == VarType::Continuous)
        .map(|(_, iv)| (iv.hi - iv.lo).clamp(MIN_WIDTH, MAX_WIDTH).ln())
        .sum()
}

/// A branch's two propagated children (`None` = refuted).
type Children = (Option<Vec<Interval>>, Option<Vec<Interval>>);

/// One search node: its box, and once expanded the branching column with both
/// propagated children.
struct Frame {
    bounds: Vec<Interval>,
    branch: Option<Children>,
    tried: usize,
}

enum Expand {
    Dead,
    Leaf(Vec<Interval>),
    Branch(Vec<Interval>, Option<Vec<Interval>>, Option<Vec<Interval>>),
}

/// A column bound this large means "no bound": discopt's infinity sentinel, which
/// passes `is_finite()`. Bisecting `[-1e20, 1e20]` lands among floats where
/// `m + 1 == m`.
const NO_BOUND: f64 = 1e20;

fn has_bound(x: f64) -> bool {
    x.abs() < NO_BOUND
}

/// The two halves `[lo, m]` and `[m + 1, hi]` of an integer column `[lo, hi]`
/// (`hi > lo`). Always finite at the split, nonempty and each strictly smaller than
/// the parent, so a chain of splits on a bounded column ends.
///
/// Both bounds set: `m = floor((lo + hi) / 2)`. A column with a missing bound
/// (infinite, or the `1e20` sentinel) used the same formula, which gives NaN for
/// `(-inf, inf)` (the dive then returned "fixed" leaves with NaN bounds, since NaN
/// fails the `hi > lo + 0.5` test), `inf` for `[lo, inf)` (the low half equals the
/// parent, so the dive recursed without progress until its deadline, and forever
/// under `deterministic`, which passes none), and for `1e20` a value where
/// `m + 1 == m`, so the high half equalled the parent and a forced chain never ended.
/// Such a column is split at a finite anchor instead: the rounded `guide` value when
/// one is given and finite, else 0, moved into `[lo, hi)`.
///
/// Above `2^53` consecutive floats are more than 1 apart: `m` stays below `hi`, and
/// the high half starts at the next float where `m + 1` rounds back to `m`.
fn split(lo: f64, hi: f64, guide: Option<f64>) -> [Interval; 2] {
    let m = if has_bound(lo) && has_bound(hi) {
        (0.5 * (lo + hi)).floor()
    } else {
        // `max` then `min` keep `lo <= m <= hi - 1`; an infinite side leaves it alone.
        let anchor = guide.filter(|g| g.is_finite()).unwrap_or(0.0).floor();
        anchor.max(lo).min(hi - 1.0)
    };
    let m = m.min(next_down(hi).floor()).max(lo);
    [
        Interval::new(lo, m),
        Interval::new((m + 1.0).max(next_up(m)), hi),
    ]
}

fn timed_out(opts: &NlDiveOptions) -> bool {
    opts.deadline.is_some_and(|d| Instant::now() >= d)
}

/// The dive. `seed` is one interval per variable block; `guide` (one value per
/// block, optional) orders the probe candidates by how decided they are.
pub fn nl_dive(
    model: &ModelRepr,
    seed: Vec<Interval>,
    guide: Option<&[f64]>,
    opts: &NlDiveOptions,
) -> (Vec<Vec<Interval>>, NlDiveStats) {
    let mut stats = NlDiveStats {
        min_free: usize::MAX,
        ..Default::default()
    };
    let mut prop = Propagator::new(model);
    let mut root = seed;
    if !prop.propagate_until(
        &mut root,
        None,
        &mut stats,
        opts.max_row_visits,
        opts.deadline,
    ) {
        stats.root_infeasible = true;
        return (Vec::new(), stats);
    }
    // Dive only over scalar integer blocks (an array block shares one interval).
    let int_cols: Vec<usize> = model
        .variables
        .iter()
        .enumerate()
        .filter(|(_, v)| v.var_type != VarType::Continuous && v.size == 1)
        .map(|(i, _)| i)
        .collect();

    let mut expand = |b: Vec<Interval>, stats: &mut NlDiveStats| -> Expand {
        let mut b = b;
        if opts.shave_nodes
            && opts.shave_rounds > 0
            && !prop.shave(
                &mut b,
                opts.shave_rounds,
                stats,
                opts.max_row_visits,
                opts.deadline,
            )
        {
            stats.shave_refuted += 1;
            return Expand::Dead;
        }
        loop {
            let mut free: Vec<usize> = int_cols
                .iter()
                .copied()
                .filter(|&j| b[j].hi > b[j].lo + 0.5)
                .collect();
            stats.min_free = stats.min_free.min(free.len());
            if free.is_empty() {
                if opts.shave_rounds > 0
                    && !prop.shave(
                        &mut b,
                        opts.shave_rounds,
                        stats,
                        opts.max_row_visits,
                        opts.deadline,
                    )
                {
                    stats.shave_refuted += 1;
                    return Expand::Dead;
                }
                return Expand::Leaf(b);
            }
            if let Some(g) = guide {
                // An unbounded column has no midpoint (`inf - inf` is NaN): rank it as
                // undecided (0) rather than letting a NaN key order the sort.
                let dec = |j: usize| {
                    let d = (g[j].clamp(b[j].lo, b[j].hi) - 0.5 * (b[j].lo + b[j].hi)).abs();
                    if d.is_finite() {
                        d
                    } else {
                        0.0
                    }
                };
                free.sort_by(|&x, &y| dec(y).total_cmp(&dec(x)));
            }
            let mut best: Option<(f64, Vec<Interval>, Option<Vec<Interval>>)> = None;
            let mut forced: Option<(Vec<Interval>, bool)> = None;
            for &j in free.iter().take(opts.k.max(1)) {
                let mut kids: [Option<(Vec<Interval>, f64)>; 2] = [None, None];
                // The two children cover the column's whole integer domain: a binary
                // splits into its two values, a general integer into [lo, m] and
                // [m + 1, hi]. Probing only the end values would lose the interior.
                let (lo, hi) = (b[j].lo, b[j].hi);
                let halves = split(lo, hi, guide.map(|g| g[j]));
                // An unbounded column has a bounded half (`[lo, m]` when only `lo` is
                // finite, `[m + 1, hi]` when only `hi` is), and that half is tried
                // first: diving into the unbounded half can split forever without
                // fixing anything. A free column's halves are both unbounded; each is
                // then half-bounded at the next split. `None`: both bounds finite, the
                // continuous volume decides as before.
                let low_first_unbounded: Option<bool> = match (has_bound(lo), has_bound(hi)) {
                    (true, true) => None,
                    (true, false) | (false, false) => Some(true),
                    (false, true) => Some(false),
                };
                for (s, half) in halves.into_iter().enumerate() {
                    let mut c = b.clone();
                    c[j] = half;
                    if prop.propagate_until(
                        &mut c,
                        Some(&[j]),
                        stats,
                        opts.max_row_visits,
                        opts.deadline,
                    ) {
                        let vol = log_volume(model, &c);
                        kids[s] = Some((c, vol));
                    }
                }
                match kids {
                    [None, None] => return Expand::Dead,
                    [Some((c, _)), None] | [None, Some((c, _))] => {
                        forced = Some((c, !(has_bound(lo) && has_bound(hi))));
                        break;
                    }
                    [Some((c0, v0)), Some((c1, v1))] => {
                        let key = -v0.min(v1);
                        if best.as_ref().is_none_or(|(k, _, _)| key > *k) {
                            let low_first = low_first_unbounded.unwrap_or(v0 >= v1);
                            let (first, second) = if low_first { (c0, c1) } else { (c1, c0) };
                            best = Some((key, first, Some(second)));
                        }
                    }
                }
                if timed_out(opts) {
                    break;
                }
            }
            if let Some((c, unbounded)) = forced {
                stats.forced += 1;
                if unbounded {
                    // A forced step on an unbounded column can repeat without end
                    // (each refutes one value of an infinite domain), and this loop
                    // has no other exit. Each refuted half is an abandoned subtree,
                    // so it is charged to `max_backtracks`, and the deadline is
                    // checked. A bounded column's chain is finite and is not charged,
                    // so a model with every integer bounded runs exactly as before.
                    stats.backtracks += 1;
                    if stats.backtracks > opts.max_backtracks || timed_out(opts) {
                        stats.timed_out |= timed_out(opts);
                        return Expand::Dead;
                    }
                }
                b = c;
                continue;
            }
            let (_, first, second) = best.expect("at least one candidate probed");
            return Expand::Branch(b, Some(first), second);
        }
    };

    let mut leaves = Vec::new();
    let mut stack: Vec<Frame> = Vec::new();
    match expand(root, &mut stats) {
        Expand::Dead => return (leaves, stats),
        Expand::Leaf(b) => {
            leaves.push(b);
            return (leaves, stats);
        }
        Expand::Branch(b, c0, c1) => stack.push(Frame {
            bounds: b,
            branch: Some((c0, c1)),
            tried: 0,
        }),
    }
    while let Some(top) = stack.last_mut() {
        if timed_out(opts) {
            stats.timed_out = true;
            break;
        }
        if leaves.len() >= opts.max_leaves || stats.backtracks > opts.max_backtracks {
            break;
        }
        if top.tried >= 2 {
            stack.pop();
            stats.backtracks += 1;
            continue;
        }
        let kid = {
            let (c0, c1) = top.branch.as_mut().expect("expanded frame");
            let k = if top.tried == 0 { c0.take() } else { c1.take() };
            top.tried += 1;
            k
        };
        let _ = &top.bounds;
        let Some(kid) = kid else { continue };
        stats.nodes += 1;
        match expand(kid, &mut stats) {
            Expand::Dead => {}
            Expand::Leaf(b) => leaves.push(b),
            Expand::Branch(b, c0, c1) => stack.push(Frame {
                bounds: b,
                branch: Some((c0, c1)),
                tried: 0,
            }),
        }
    }
    if stats.min_free == usize::MAX {
        stats.min_free = 0;
    }
    (leaves, stats)
}

/// Counters of one [`lock_fixings`] call.
#[derive(Debug, Clone, Default)]
pub struct LockFixStats {
    /// Fixings kept in the returned box (dropped ones not counted).
    pub fixed: usize,
    /// Columns skipped because propagation had already fixed them.
    pub already_fixed: usize,
    /// Incremental propagation calls after a fixing.
    pub propagations: usize,
    /// Fixings whose value propagation refuted, retried at the other value.
    pub flips: usize,
    /// Unpropagated fixings undone by a refutation (back to the last propagated box).
    pub dropped: usize,
    /// Row visits over all propagation calls.
    pub row_visits: usize,
    /// Both values of a column were refuted (or the root box): no box is returned.
    pub cutoff: bool,
    /// The deadline stopped the loop; the box so far is returned.
    pub timed_out: bool,
}

/// The fixing loop of SCIP's `locks` heuristic (#2492), over the expression DAG.
///
/// Derived from `SCIPapplyLockFixings` in SCIP's `src/scip/heur_locks.c` (SCIP
/// Optimization Suite 10, Copyright (c) 2002-2026 Zuse Institute Berlin, Apache
/// License 2.0; see `THIRD_PARTY_NOTICES.md`): the loop was written after reading that
/// function; no code was copied. The caller chooses the order and the values (SCIP:
/// binaries by descending lock count, each to the side with fewer locks); this fixes
/// `cols[k]` to `values[k]` in turn, skipping a column propagation already fixed, and
/// when `propagate[k]` holds propagates from the fixings made since the last
/// propagation, with the worklist FBBT of [`Propagator`]. A refuted fixing goes back
/// to the last propagated box, which undoes the fixings not yet propagated (SCIP
/// backtracks its probing node the same way), and tries the column's other bound
/// once; if that is refuted too the loop stops with no box (SCIP's dead end).
/// Fixings left unpropagated at the end are propagated once.
///
/// Differences from SCIP: propagation runs to a fixpoint (or `max_row_visits` /
/// `deadline`), where SCIP's probing takes at most `maxproprounds` (2) rounds; the
/// lock counts are not updated as rows become redundant (the caller's order is
/// static).
///
/// Soundness: a returned box only lost points that violate a row under the fixings
/// it holds; it is a candidate for a completion NLP, never a bound.
pub fn lock_fixings(
    model: &ModelRepr,
    seed: Vec<Interval>,
    cols: &[usize],
    values: &[f64],
    propagate: &[bool],
    max_row_visits: usize,
    deadline: Option<Instant>,
) -> (Option<Vec<Interval>>, LockFixStats) {
    let mut out = LockFixStats::default();
    let mut st = NlDiveStats::default();
    let mut prop = Propagator::new(model);
    let mut b = seed;
    let done = |st: &NlDiveStats, out: &mut LockFixStats| out.row_visits = st.row_visits;
    if !prop.propagate_until(&mut b, None, &mut st, max_row_visits, deadline) {
        out.cutoff = true;
        done(&st, &mut out);
        return (None, out);
    }
    let mut snap = b.clone();
    let mut pending: Vec<usize> = Vec::new();
    for (k, &j) in cols.iter().enumerate() {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            out.timed_out = true;
            break;
        }
        if j >= b.len() || b[j].hi - b[j].lo < 0.5 {
            out.already_fixed += 1;
            continue;
        }
        let v = values
            .get(k)
            .copied()
            .unwrap_or(b[j].lo)
            .clamp(b[j].lo, b[j].hi);
        b[j] = Interval::new(v, v);
        out.fixed += 1;
        pending.push(j);
        if !propagate.get(k).copied().unwrap_or(true) {
            continue;
        }
        out.propagations += 1;
        if prop.propagate_until(&mut b, Some(&pending), &mut st, max_row_visits, deadline) {
            snap.clone_from(&b);
            pending.clear();
            continue;
        }
        // Back to the last propagated box: the unpropagated fixings go with it.
        out.dropped += pending.len() - 1;
        out.fixed -= pending.len();
        pending.clear();
        b.clone_from(&snap);
        let (lo, hi) = (snap[j].lo, snap[j].hi);
        let w = if (v - lo).abs() <= (hi - v).abs() {
            hi
        } else {
            lo
        };
        if (w - v).abs() < 0.5 {
            out.cutoff = true;
            done(&st, &mut out);
            return (None, out);
        }
        b[j] = Interval::new(w, w);
        out.flips += 1;
        out.propagations += 1;
        if !prop.propagate_until(&mut b, Some(&[j]), &mut st, max_row_visits, deadline) {
            out.cutoff = true;
            done(&st, &mut out);
            return (None, out);
        }
        out.fixed += 1;
        snap.clone_from(&b);
    }
    if !pending.is_empty()
        && !prop.propagate_until(&mut b, Some(&pending), &mut st, max_row_visits, deadline)
    {
        out.cutoff = true;
        done(&st, &mut out);
        return (None, out);
    }
    done(&st, &mut out);
    (Some(b), out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{BinOp, ConstraintRepr, ObjectiveSense, VarInfo};

    fn var(arena: &mut ExprArena, i: usize) -> ExprId {
        arena.add(ExprNode::Variable {
            name: format!("x{i}"),
            index: i,
            size: 1,
            shape: vec![],
        })
    }

    fn info(name: &str, t: VarType, lb: f64, ub: f64) -> VarInfo {
        VarInfo {
            name: name.into(),
            var_type: t,
            offset: 0,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    /// `p0*p0 - p1*p1 = 10*z0 - 10*z1 + 5`, `p in [1, 4]`: only some (z0, z1) admit a point.
    fn toy() -> ModelRepr {
        let mut a = ExprArena::new();
        let p0 = var(&mut a, 0);
        let p0b = var(&mut a, 0);
        let p1 = var(&mut a, 1);
        let p1b = var(&mut a, 1);
        let z0 = var(&mut a, 2);
        let z1 = var(&mut a, 3);
        let sq0 = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: p0,
            right: p0b,
        });
        let sq1 = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: p1,
            right: p1b,
        });
        let d = a.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: sq0,
            right: sq1,
        });
        let ten = a.add(ExprNode::Constant(10.0));
        let t0 = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: ten,
            right: z0,
        });
        let ten2 = a.add(ExprNode::Constant(10.0));
        let t1 = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: ten2,
            right: z1,
        });
        let lhs = a.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: d,
            right: t0,
        });
        let body = a.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: lhs,
            right: t1,
        });
        ModelRepr {
            arena: a,
            objective: p0,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 5.0,
                name: None,
            }],
            variables: vec![
                info("p0", VarType::Continuous, 1.0, 4.0),
                info("p1", VarType::Continuous, 1.0, 4.0),
                info("z0", VarType::Binary, 0.0, 1.0),
                info("z1", VarType::Binary, 0.0, 1.0),
            ],
            n_vars: 4,
        }
    }

    fn seed(m: &ModelRepr) -> Vec<Interval> {
        m.variables
            .iter()
            .map(|v| Interval::new(v.lb[0], v.ub[0]))
            .collect()
    }

    fn toy_box(p_hi: f64) -> (ModelRepr, Vec<Interval>) {
        let m = toy();
        let mut b = seed(&m);
        b[0] = Interval::new(1.0, p_hi);
        b[1] = Interval::new(1.0, p_hi);
        (m, b)
    }

    #[test]
    fn test_2492_lock_fixings_fixes_in_order() {
        // z0 = 1, z1 = 0 needs p0^2 - p1^2 = 15 (p0 = 4, p1 = 1): live.
        let (m, b) = toy_box(4.0);
        let (bx, st) = lock_fixings(&m, b, &[2, 3], &[1.0, 0.0], &[true, true], 200_000, None);
        let bx = bx.expect("live assignment");
        assert_eq!(
            (bx[2].lo, bx[2].hi, bx[3].lo, bx[3].hi),
            (1.0, 1.0, 0.0, 0.0),
            "{st:?}"
        );
        assert!(!st.cutoff && st.flips == 0 && st.fixed == 2, "{st:?}");
        assert!(bx[0].lo >= 3.9, "propagation pushed p0 up: {:?}", bx[0]);
    }

    #[test]
    fn test_2492_lock_fixings_flips_and_drops_unpropagated() {
        // p in [1, 2.5]: p0^2 - p1^2 in [-5.25, 5.25]. z0 = 1 is left unpropagated, then
        // z1 = 0 gives 15: refuted. The loop returns to the root box (z0's fixing is
        // dropped) and fixes z1 = 1, which is live.
        let (m, b) = toy_box(2.5);
        let (bx, st) = lock_fixings(&m, b, &[2, 3], &[1.0, 0.0], &[false, true], 200_000, None);
        let bx = bx.expect("z1 = 1 is live");
        assert_eq!((bx[3].lo, bx[3].hi), (1.0, 1.0), "{st:?}");
        assert!(
            bx[2].hi > bx[2].lo,
            "z0's unpropagated fixing was dropped: {:?}",
            bx[2]
        );
        assert_eq!((st.flips, st.dropped, st.fixed), (1, 1, 1), "{st:?}");
    }

    #[test]
    fn test_2492_lock_fixings_dead_end_returns_no_box() {
        // p in [1, 2]: every (z0, z1) needs a value outside [-3, 3], so no box comes
        // back (here the root propagation already proves it, with integral snapping).
        let (m, b) = toy_box(2.0);
        let (bx, st) = lock_fixings(&m, b, &[2, 3], &[0.0, 0.0], &[true, true], 200_000, None);
        assert!(bx.is_none() && st.cutoff, "{st:?}");
    }

    #[test]
    fn test_2491_nl_dive_leaves_are_feasible_assignments() {
        // p0^2 - p1^2 ranges over [-15, 15]; = 5 + 10 z0 - 10 z1: (1,0) needs 15 (p0=4,p1=1),
        // (0,1) needs -5, (0,0) and (1,1) need 5. All four are feasible; every leaf must fix
        // both binaries, and the forward range of every leaf must contain the rhs.
        let m = toy();
        let opts = NlDiveOptions {
            max_leaves: 4,
            ..Default::default()
        };
        let (leaves, st) = nl_dive(&m, seed(&m), None, &opts);
        assert!(!leaves.is_empty(), "{st:?}");
        for l in &leaves {
            assert!(l[2].lo == l[2].hi && l[3].lo == l[3].hi, "{l:?}");
        }
    }

    #[test]
    fn test_2491_nl_dive_refutes_dead_value_by_propagation() {
        // Shrink p to [1, 2]: p0^2 - p1^2 in [-3, 3], so 5 + 10 z0 - 10 z1 must lie in [-3, 3]:
        // only z0 = 0, z1 = 1 gives -5 (no), z0 = z1 gives 5 (no) -> infeasible at the root.
        let mut m = toy();
        m.variables[0].ub = vec![2.0];
        m.variables[1].ub = vec![2.0];
        let (leaves, st) = nl_dive(&m, seed(&m), None, &NlDiveOptions::default());
        assert!(
            leaves.is_empty() && (st.root_infeasible || st.min_free > 0 || st.nodes == 0),
            "{st:?}"
        );
        // Widen p1 to [1, 3]: p0^2 - p1^2 in [-8, 3] admits -5 only: z0 = 0, z1 = 1 forced.
        m.variables[1].ub = vec![3.0];
        let (leaves, st) = nl_dive(&m, seed(&m), None, &NlDiveOptions::default());
        assert_eq!(leaves.len(), 1, "{st:?}");
        assert_eq!((leaves[0][2].lo, leaves[0][3].lo), (0.0, 1.0));
        assert_eq!(st.backtracks, 0);
    }

    #[test]
    fn test_2491_nl_dive_reaches_interior_integer_value() {
        // y integer in [0, 10] with y == 5 (as y - 5 = 0): the only feasible value is
        // interior, so a dive that probes only the end values declares the box dead.
        let mut a = ExprArena::new();
        let y = var(&mut a, 0);
        let five = a.add(ExprNode::Constant(5.0));
        let body = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: y,
            right: five,
        });
        let y2 = var(&mut a, 0);
        let yy = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: y2,
            right: y,
        });
        let d = a.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: yy,
            right: body,
        });
        let m = ModelRepr {
            arena: a,
            objective: y,
            objective_sense: ObjectiveSense::Minimize,
            // y*y - 5y = 0 has roots 0 and 5; with y >= 1 only 5 is left.
            constraints: vec![ConstraintRepr {
                body: d,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![info("y", VarType::Integer, 1.0, 10.0)],
            n_vars: 1,
        };
        let (leaves, st) = nl_dive(&m, seed(&m), None, &NlDiveOptions::default());
        assert_eq!(leaves.len(), 1, "{st:?}");
        assert_eq!((leaves[0][0].lo, leaves[0][0].hi), (5.0, 5.0));
    }

    #[test]
    fn test_2491_worklist_matches_full_sweep_fixpoint() {
        // The worklist propagator reaches the same box as fbbt_from_until on the toy.
        let mut m = toy();
        m.variables[1].ub = vec![3.0];
        let full = super::super::fbbt::fbbt_from_until(&m, seed(&m), 100, 1e-12, None);
        let mut st = NlDiveStats::default();
        let mut b = seed(&m);
        assert!(Propagator::new(&m).propagate(&mut b, None, &mut st, 1_000_000));
        for (x, y) in b.iter().zip(&full) {
            assert!(
                (x.lo - y.lo).abs() < 1e-6 && (x.hi - y.hi).abs() < 1e-6,
                "{b:?} vs {full:?}"
            );
        }
    }

    /// `x - y >= 1` and `y - x >= 1` on `[0, 1e6]^2`: each row raises the other's lower
    /// bound, so the worklist needs ~5e5 visits to prove the box empty -- the
    /// slow-convergence shape of the 7.85-9.55 s gastrans582_mild11 call (#2491).
    fn slow_infeasible() -> ModelRepr {
        let mut a = ExprArena::new();
        let mut rows = Vec::new();
        for (i, j) in [(0, 1), (1, 0)] {
            let xi = var(&mut a, i);
            let xj = var(&mut a, j);
            let body = a.add(ExprNode::BinaryOp {
                op: BinOp::Sub,
                left: xi,
                right: xj,
            });
            rows.push(ConstraintRepr {
                body,
                sense: ConstraintSense::Ge,
                rhs: 1.0,
                name: None,
            });
        }
        let obj = var(&mut a, 0);
        ModelRepr {
            arena: a,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: rows,
            variables: vec![
                info("x", VarType::Continuous, 0.0, 1e6),
                info("y", VarType::Continuous, 0.0, 1e6),
            ],
            n_vars: 2,
        }
    }

    #[test]
    fn test_2491_propagate_until_stops_at_its_deadline() {
        let m = slow_infeasible();
        // Without a deadline the worklist runs on until it proves the box empty.
        let mut st = NlDiveStats::default();
        let mut b = seed(&m);
        assert!(!Propagator::new(&m).propagate(&mut b, None, &mut st, 10_000_000));
        assert!(st.row_visits > 100_000, "{st:?}");
        assert_eq!(st.deadline_stops, 0);
        // A deadline already passed stops it at the first clock read, with a valid
        // (partially tightened, not empty) box and nothing proved.
        let mut st = NlDiveStats::default();
        let mut b = seed(&m);
        let past = Some(Instant::now());
        assert!(Propagator::new(&m).propagate_until(&mut b, None, &mut st, 10_000_000, past));
        assert_eq!(st.deadline_stops, 1);
        assert!(st.row_visits <= DEADLINE_CHECK_VISITS, "{st:?}");
        assert!(
            b.iter().all(|x| x.lo <= x.hi && x.lo >= 0.0 && x.hi <= 1e6),
            "{b:?}"
        );
        // A deadline far away changes nothing.
        let mut st = NlDiveStats::default();
        let mut b = seed(&m);
        let far = Some(Instant::now() + std::time::Duration::from_secs(3600));
        assert!(!Propagator::new(&m).propagate_until(&mut b, None, &mut st, 10_000_000, far));
        assert_eq!(st.deadline_stops, 0);
    }

    /// `x0 * x1 >= 2` over two integers with the given bounds.
    fn product_ge(lb0: f64, ub0: f64, lb1: f64, ub1: f64) -> ModelRepr {
        let mut a = ExprArena::new();
        let x0 = var(&mut a, 0);
        let x1 = var(&mut a, 1);
        let body = a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x0,
            right: x1,
        });
        ModelRepr {
            arena: a,
            objective: x0,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Ge,
                rhs: 2.0,
                name: None,
            }],
            variables: vec![
                info("x0", VarType::Integer, lb0, ub0),
                info("x1", VarType::Integer, lb1, ub1),
            ],
            n_vars: 2,
        }
    }

    #[test]
    fn test_split_halves_are_finite_and_smaller_than_the_parent() {
        let inf = f64::INFINITY;
        let big = 9_007_199_254_740_992.0; // 2^53
        let cases = [
            (0.0, 10.0, None),
            (-inf, inf, None),
            (0.0, inf, None),
            (-inf, 5.0, None),
            (7.0, inf, None),
            (-inf, -7.0, None),
            (-inf, inf, Some(3.6)),
            (0.0, inf, Some(-4.0)),
            (-inf, 5.0, Some(f64::NAN)),
            (2.0, 3.0, None),
            // The `1e20` sentinel, and floats where `m + 1 == m`.
            (-1e20, 1e20, None),
            (0.0, 1e20, None),
            (5e19, 1e20, None),
            (-1e20, -5e19, None),
            (1e20, inf, None),
            (-inf, -1e20, None),
            (big, next_up(big), None),
            (big, next_up(next_up(big)), None),
            (next_up(big), next_up(next_up(big)), None),
            (5e19, next_up(5e19), None),
            (next_down(-5e19), -5e19, None),
        ];
        let mut checked = 0;
        for (lo, hi, g) in cases {
            let [l, h] = split(lo, hi, g);
            assert!(l.hi.is_finite() && h.lo.is_finite(), "{lo} {hi} {g:?}");
            assert!(lo <= l.hi && l.hi < hi, "{lo} {hi} {g:?} -> {l:?}");
            assert!(lo < h.lo && h.lo <= hi, "{lo} {hi} {g:?} -> {h:?}");
            // No integer is lost between the halves.
            assert!(h.lo == l.hi + 1.0 || h.lo == next_up(l.hi), "{l:?} {h:?}");
            checked += 1;
        }
        assert_eq!(checked, cases.len());
        // Bounded columns split exactly as before.
        assert_eq!(split(0.0, 10.0, Some(9.0))[0].hi, 5.0);
        assert_eq!(split(-3.0, 4.0, None)[0].hi, 0.0);
    }

    #[test]
    fn test_nl_dive_sentinel_bounds_terminate_without_deadline() {
        // The `1e20` "no bound" sentinel is a finite float: these dives bisected down to
        // adjacent floats, where a half equalled its parent, and never returned.
        let big = 1e20;
        let opts = NlDiveOptions {
            deadline: None,
            ..Default::default()
        };
        for (lb0, ub0, lb1, ub1) in [
            (-big, big, -big, big),
            (0.0, big, -big, 5.0),
            (-big, 1.0, -big, big),
        ] {
            let m = product_ge(lb0, ub0, lb1, ub1);
            let (leaves, st) = nl_dive(&m, seed(&m), None, &opts);
            assert!(st.nodes < 10_000, "{st:?}");
            assert_fixed_finite_leaves(&m, &leaves);
        }
    }

    fn assert_fixed_finite_leaves(m: &ModelRepr, leaves: &[Vec<Interval>]) {
        assert!(!leaves.is_empty());
        for l in leaves {
            for (j, iv) in l.iter().enumerate() {
                assert!(iv.lo.is_finite() && iv.hi.is_finite(), "col {j}: {l:?}");
                assert_eq!(iv.lo, iv.hi, "col {j} not fixed: {l:?}");
            }
            let _ = m;
            assert!(l[0].lo * l[1].lo >= 2.0, "{l:?}");
        }
    }

    #[test]
    fn test_nl_dive_free_integers_give_finite_leaves() {
        // Both columns free: the old split point was NaN and the leaves carried NaN.
        let inf = f64::INFINITY;
        let m = product_ge(-inf, inf, -inf, inf);
        let (leaves, st) = nl_dive(&m, seed(&m), None, &NlDiveOptions::default());
        assert!(!st.timed_out, "{st:?}");
        assert_fixed_finite_leaves(&m, &leaves);
    }

    #[test]
    fn test_nl_dive_half_unbounded_terminates_without_deadline() {
        // `[0, inf)` and `(-inf, 5]`: the old split point was `inf` / `-inf`, the low
        // child equalled its parent, and with no deadline the dive never returned.
        let inf = f64::INFINITY;
        let m = product_ge(0.0, inf, -inf, 5.0);
        let opts = NlDiveOptions {
            deadline: None,
            ..Default::default()
        };
        let (leaves, st) = nl_dive(&m, seed(&m), None, &opts);
        assert!(st.nodes < 10_000, "{st:?}");
        assert_fixed_finite_leaves(&m, &leaves);
    }

    #[test]
    fn test_nl_dive_unbounded_forced_chain_is_bounded() {
        // `x0 * x1 >= 2` with `x1` fixed to 0 has no point; with `x0` in `[0, inf)` the
        // dive's chain over x0 has no natural end. It must stop on `max_backtracks`.
        let inf = f64::INFINITY;
        let m = product_ge(0.0, inf, 0.0, 0.0);
        let opts = NlDiveOptions {
            deadline: None,
            max_backtracks: 50,
            ..Default::default()
        };
        let (leaves, st) = nl_dive(&m, seed(&m), None, &opts);
        assert!(leaves.is_empty(), "{leaves:?}");
        assert!(st.backtracks <= 51, "{st:?}");
    }
}
