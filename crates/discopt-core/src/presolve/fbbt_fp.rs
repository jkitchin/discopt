//! Watch-list FBBT to a true fixed point (B4 of the presolve roadmap).
//!
//! ## What this pass does
//!
//! Runs forward/backward bound propagation as a constraint-by-constraint
//! work-queue: a constraint is processed only if one of its variables
//! has had its bound tightened since the last visit. The queue starts
//! with every constraint dirty; processing a constraint runs the same
//! `forward_propagate` / `backward_propagate` kernels as
//! [`super::fbbt::fbbt_with_cutoff`], then queues every constraint that
//! shares a freshly-tightened variable.
//!
//! ## Why it matters
//!
//! The existing iterative-with-cap FBBT in `fbbt.rs` (B4 reference)
//! visits every constraint on every sweep. That is wasteful when only
//! a small part of the model has changed since the last sweep, and
//! oscillates in the tail of convergence — the cap is a defensive cap
//! against non-termination on cyclic DAGs, not a tightness check.
//!
//! The watch-list version:
//!
//! 1. Avoids re-visiting constraints whose inputs haven't changed.
//! 2. Terminates the moment the queue is empty — that's the true
//!    fixed point on the linear and DAG-monotone parts of the model,
//!    no `max_iter` artefact.
//! 3. Still respects an explicit work cap (`max_visits`) for the
//!    pathological non-monotone case (e.g. cyclic DAGs through
//!    nonconvex envelopes), so termination is guaranteed.
//!
//! This is the closest Rust-only realisation of the Belotti–Cafieri–
//! Lee–Liberti (2010) FBBT-as-LP idea: same monotone tightening
//! contract, terminates at the fixed point, no LP solver. The full LP
//! formulation (which closes the gap on inherently non-monotone
//! cycles) requires the A3 Rust↔Python LP handshake and is deferred
//! to phase P3.
//!
//! ## Determinism
//!
//! Constraints are pushed into the queue in `model.constraints` order
//! and popped FIFO (`VecDeque`). The watch-set bookkeeping uses
//! `Vec<Vec<usize>>` keyed by variable index — no `HashMap` iteration
//! on the hot path.

use std::collections::VecDeque;

use super::fbbt::{
    backward_propagate_counted, forward_propagate_counted, reduce_count_table,
    snap_integral_interval, FwdScratch, Interval, FEAS_TOL,
};
use crate::expr::{ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr, VarType};

/// Per-pass statistics from watch-list FBBT.
#[derive(Debug, Clone, Default)]
pub struct FbbtFpStats {
    /// Number of times a constraint was popped from the queue and
    /// processed. ≥ `model.constraints.len()` since every constraint
    /// is queued once at startup.
    pub constraint_visits: usize,
    /// Number of `(var_index, change)` events recorded — one per
    /// strictly-tightening update.
    pub bound_updates: usize,
    /// True if the work cap was hit before the queue drained.
    pub hit_work_cap: bool,
    /// True if the model was determined infeasible during propagation.
    pub infeasible: bool,
}

/// Options for [`fbbt_fixed_point`].
#[derive(Debug, Clone, Copy)]
pub struct FbbtFpOptions {
    /// Tolerance below which a bound change does not re-trigger
    /// dependent constraints.
    pub tol: f64,
    /// Hard cap on the number of constraint visits. Set to a generous
    /// multiple of `n_constraints` (e.g. 200×) to leave the natural
    /// fixed point well within budget.
    pub max_visits: usize,
}

impl Default for FbbtFpOptions {
    fn default() -> Self {
        Self {
            tol: 1e-9,
            max_visits: 0, // 0 => derive from model size
        }
    }
}

/// Run watch-list FBBT to a fixed point. `bounds` is updated in place
/// with strictly-monotone tightenings.
pub fn fbbt_fixed_point(
    model: &ModelRepr,
    bounds: &mut [Interval],
    opts: FbbtFpOptions,
) -> FbbtFpStats {
    fbbt_fixed_point_seeded(model, bounds, opts, None, None)
}

/// [`fbbt_fixed_point`] with the initial queue restricted to the constraints that
/// mention a variable in `seed_vars` (#2492), and an optional wall-clock deadline.
///
/// `seed_vars = None` queues every constraint, which is [`fbbt_fixed_point`]. With
/// `Some(vars)` the caller asserts nothing about `bounds` beyond what every FBBT
/// caller does: each tightening is still a valid consequence of one constraint and
/// the current box, so any subset of propagations is sound. What the seed changes
/// is only how much is propagated: a caller whose box is the result of an earlier
/// propagation and who has since narrowed only `seed_vars` (undercover's
/// fix-and-propagate) visits the rows those columns reach instead of the model.
/// Measured on MINLPLib pooling_sppb5stp (16715 rows): a full re-propagation per
/// fixing costs about 0.21 s, so the 546 fixings of one cover take 115 s.
///
/// A `deadline` stops the queue early with `hit_work_cap = true`; the box is then
/// the sound but partial propagation reached so far.
pub fn fbbt_fixed_point_seeded(
    model: &ModelRepr,
    bounds: &mut [Interval],
    opts: FbbtFpOptions,
    seed_vars: Option<&[usize]>,
    deadline: Option<std::time::Instant>,
) -> FbbtFpStats {
    if model.constraints.is_empty() {
        return FbbtFpStats::default();
    }
    let index = FbbtFpIndex::new(model);
    fbbt_fixed_point_indexed(model, &index, bounds, opts, seed_vars, deadline)
}

/// The structure [`fbbt_fixed_point`] derives from a model before propagating:
/// which constraints mention each variable, the variables of each constraint, and
/// the reduction count table. Built once and reused by a caller that propagates
/// the same model many times (#2492): on pooling_sppb5stp building it costs about
/// 36 ms, several times the seeded propagation that follows one fixing.
///
/// It depends only on the model's expressions and constraints, not its bounds; an
/// index is valid for the model it was built from as long as those are unchanged.
pub struct FbbtFpIndex {
    watchers: Vec<Vec<usize>>,
    per_constr_vars: Vec<Vec<usize>>,
    counts: Vec<Option<usize>>,
    /// #2492: univariate-polynomial rows (empty unless `DISCOPT_FBBT_UNIPOLY`).
    unipoly: super::univariate_poly::UniPolyRows,
    /// Memo for `unipoly` (skip / replay state and each row's last image),
    /// kept for the index's life: every entry is keyed on actual bounds, so it
    /// stays valid from one call to the next. On MINLPLib arki0003, undercover's
    /// dive made 424 calls and 45,679 row propagations, which needed a fresh
    /// image only 1,426 times.
    unipoly_memo: std::sync::Mutex<super::univariate_poly::UniPolyMemo>,
    n_constraints: usize,
    n_variables: usize,
}

impl FbbtFpIndex {
    /// Build the index for `model` (one pass over its constraints).
    pub fn new(model: &ModelRepr) -> Self {
        let n_constr = model.constraints.len();
        let mut watchers: Vec<Vec<usize>> = vec![Vec::new(); model.variables.len()];
        let mut per_constr_vars: Vec<Vec<usize>> = Vec::with_capacity(n_constr);
        for (ci, c) in model.constraints.iter().enumerate() {
            let mut vs = Vec::new();
            collect_variable_indices(&model.arena, c.body, &mut vs);
            vs.sort_unstable();
            vs.dedup();
            for &v in &vs {
                if let Some(list) = watchers.get_mut(v) {
                    list.push(ci);
                }
            }
            per_constr_vars.push(vs);
        }
        Self {
            watchers,
            per_constr_vars,
            counts: reduce_count_table(&model.arena),
            unipoly: super::univariate_poly::UniPolyRows::detect_if_enabled(model),
            unipoly_memo: Default::default(),
            n_constraints: n_constr,
            n_variables: model.variables.len(),
        }
    }

    /// Whether this index has `model`'s shape (a cheap guard, not a proof that it
    /// was built from `model`).
    pub fn matches(&self, model: &ModelRepr) -> bool {
        self.n_constraints == model.constraints.len() && self.n_variables == model.variables.len()
    }
}

/// [`fbbt_fixed_point_seeded`] with a prebuilt [`FbbtFpIndex`] for `model`.
///
/// # Panics
/// If `index` does not have `model`'s shape.
pub fn fbbt_fixed_point_indexed(
    model: &ModelRepr,
    index: &FbbtFpIndex,
    bounds: &mut [Interval],
    opts: FbbtFpOptions,
    seed_vars: Option<&[usize]>,
    deadline: Option<std::time::Instant>,
) -> FbbtFpStats {
    assert!(
        index.matches(model),
        "fbbt_fixed_point_indexed: index built for another model"
    );
    let mut stats = FbbtFpStats::default();
    let n_constr = model.constraints.len();
    if n_constr == 0 {
        return stats;
    }
    let cap = if opts.max_visits == 0 {
        n_constr.saturating_mul(200).max(1024)
    } else {
        opts.max_visits
    };

    // var_index -> constraints that mention it (`ExprNode::Variable.index`).
    let watchers = &index.watchers;
    let per_constr_vars = &index.per_constr_vars;

    // Initial queue: every constraint, in order. `in_queue` avoids
    // pushing the same constraint twice.
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(n_constr);
    let mut in_queue: Vec<bool> = vec![false; n_constr];
    match seed_vars {
        None => {
            for (ci, slot) in in_queue.iter_mut().enumerate() {
                queue.push_back(ci);
                *slot = true;
            }
        }
        Some(vars) => {
            // Constraints in `model.constraints` order, as the full queue, so the
            // seeded pass is deterministic.
            for &v in vars {
                if let Some(list) = watchers.get(v) {
                    for &ci in list {
                        in_queue[ci] = true;
                    }
                }
            }
            for (ci, &queued) in in_queue.iter().enumerate() {
                if queued {
                    queue.push_back(ci);
                }
            }
        }
    }

    // One buffer for the whole pass, not one per constraint visit.
    let mut scratch = FwdScratch::new();
    // #2469: built once per call (now once per index), not once per propagated row.
    let counts = &index.counts;
    // #2492: a row reached with its variables where it last left them is skipped.
    // The index's memo is shared by every call; a concurrent call (the lock is
    // held) uses a fresh one, which only forgoes skips.
    let mut local_memo = super::univariate_poly::UniPolyMemo::default();
    let mut memo_guard = index.unipoly_memo.try_lock().ok();
    let unipoly_memo: &mut super::univariate_poly::UniPolyMemo = match memo_guard.as_deref_mut() {
        Some(m) => m,
        None => &mut local_memo,
    };

    while let Some(ci) = queue.pop_front() {
        in_queue[ci] = false;
        stats.constraint_visits += 1;
        if stats.constraint_visits > cap {
            stats.hit_work_cap = true;
            break;
        }
        if let Some(t) = deadline {
            if stats.constraint_visits % 64 == 0 && std::time::Instant::now() >= t {
                stats.hit_work_cap = true;
                break;
            }
        }

        let constr = &model.constraints[ci];
        let node_bounds =
            forward_propagate_counted(&model.arena, constr.body, bounds, &mut scratch, counts);

        let output_bound = match constr.sense {
            ConstraintSense::Le => Interval::new(f64::NEG_INFINITY, constr.rhs),
            ConstraintSense::Ge => Interval::new(constr.rhs, f64::INFINITY),
            ConstraintSense::Eq => Interval::point(constr.rhs),
        };
        let body_bound = node_bounds[constr.body.0];
        // cert:C-20. Declare infeasibility only when the violation exceeds the
        // feasibility tolerance, matching the main engine (fbbt.rs:1138-1140 /
        // :1229-1231). A strict `lo > hi` check mistakes the ~1e-8 residuals that
        // GDP hull perspective forms leave at integer faces (see fbbt.rs:74-87)
        // for real infeasibility — a false "infeasible" when this opt-in engine
        // is enabled.
        if body_bound
            .intersect(&output_bound)
            .is_empty_beyond(FEAS_TOL)
        {
            stats.infeasible = true;
            for b in bounds.iter_mut() {
                *b = Interval::empty();
            }
            return stats;
        }

        // Snapshot the variables this constraint touches so we can
        // detect which ones changed after backward propagation.
        let vs = &per_constr_vars[ci];
        let snapshot: Vec<(usize, Interval)> = vs
            .iter()
            .filter_map(|&v| bounds.get(v).map(|b| (v, *b)))
            .collect();

        backward_propagate_counted(
            &model.arena,
            constr.body,
            output_bound,
            node_bounds,
            bounds,
            counts,
        );
        // #2492: exact propagation through this row if it is a polynomial in one
        // variable; its tightenings are picked up by the change detection below.
        let ok = index.unipoly.rows.is_empty()
            || index
                .unipoly
                .propagate_constraint_memo(model, ci, bounds, unipoly_memo);
        if !ok {
            stats.infeasible = true;
            for b in bounds.iter_mut() {
                *b = Interval::empty();
            }
            return stats;
        }

        // Detect changes; queue downstream constraints. Integer/binary vars
        // are snapped inward to integrality first, so an indicator fixing
        // counts as a tightening and requeues its watchers (indicator-aware
        // propagation, consistent with the iterative FBBT loops).
        for (v, prev) in snapshot {
            if model.variables[v].var_type != VarType::Continuous {
                bounds[v] = snap_integral_interval(bounds[v]);
            }
            let cur = bounds[v];
            // cert:C-20. Same tolerance-aware rule as the constraint check above:
            // an eps-empty variable interval (~1e-8 residual) is numerical noise,
            // not infeasibility. The main engine has no strict per-variable check
            // here at all; gate this one on FEAS_TOL to avoid a false "infeasible".
            if cur.is_empty_beyond(FEAS_TOL) {
                stats.infeasible = true;
                for b in bounds.iter_mut() {
                    *b = Interval::empty();
                }
                return stats;
            }
            let dlo = (cur.lo - prev.lo).abs();
            let dhi = (cur.hi - prev.hi).abs();
            if dlo > opts.tol || dhi > opts.tol {
                stats.bound_updates += 1;
                if let Some(list) = watchers.get(v) {
                    for &cj in list {
                        if cj == ci {
                            continue;
                        }
                        if !in_queue[cj] {
                            queue.push_back(cj);
                            in_queue[cj] = true;
                        }
                    }
                }
            }
        }
    }
    stats
}

// ─────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────

/// Collect every variable-block index referenced under `root`.
/// Indexed accesses (`ExprNode::Index { base, .. }`) contribute
/// the base variable's block index; the watcher map is per-block,
/// not per-element.
pub(crate) fn collect_variable_indices(arena: &ExprArena, root: ExprId, out: &mut Vec<usize>) {
    walk(arena, root, out);
}

fn walk(arena: &ExprArena, id: ExprId, out: &mut Vec<usize>) {
    match arena.get(id) {
        ExprNode::Variable { index, .. } => out.push(*index),
        ExprNode::Index { base, .. } => walk(arena, *base, out),
        ExprNode::UnaryOp { operand, .. } => walk(arena, *operand, out),
        ExprNode::BinaryOp { left, right, .. } => {
            walk(arena, *left, out);
            walk(arena, *right, out);
        }
        ExprNode::FunctionCall { args, .. } => {
            for a in args {
                walk(arena, *a, out);
            }
        }
        ExprNode::MatMul { left, right } => {
            walk(arena, *left, out);
            walk(arena, *right, out);
        }
        ExprNode::Sum { operand, .. } => walk(arena, *operand, out),
        ExprNode::SumOver { terms } => {
            for t in terms {
                walk(arena, *t, out);
            }
        }
        ExprNode::Constant(_) | ExprNode::Parameter { .. } | ExprNode::ConstantArray(_, _) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{
        BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprNode, ModelRepr, ObjectiveSense,
        VarInfo, VarType,
    };

    fn scalar_var(arena: &mut ExprArena, name: &str, idx: usize) -> ExprId {
        arena.add(ExprNode::Variable {
            name: name.into(),
            index: idx,
            size: 1,
            shape: vec![],
        })
    }

    fn vinfo(name: &str, offset: usize, lb: f64, ub: f64) -> VarInfo {
        VarInfo {
            name: name.into(),
            var_type: VarType::Continuous,
            offset,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    fn lin(arena: &mut ExprArena, c: f64, var: ExprId) -> ExprId {
        let cn = arena.add(ExprNode::Constant(c));
        arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: cn,
            right: var,
        })
    }

    fn add(arena: &mut ExprArena, a: ExprId, b: ExprId) -> ExprId {
        arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: a,
            right: b,
        })
    }

    /// Two linear constraints chained: tightening from row 0 should
    /// requeue row 1, which then tightens further.
    /// `x + y ≤ 5; x − y ≤ 1; x, y ∈ [0, 10]`.
    /// Expect both rows visited at least twice (initial pass + requeue
    /// after row 0 lowers x to 5 / y to 5).
    #[test]
    fn watch_requeues_after_tightening() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let r1 = {
            let a = lin(&mut arena, 1.0, x);
            let b = lin(&mut arena, 1.0, y);
            add(&mut arena, a, b)
        };
        let r2 = {
            let a = lin(&mut arena, 1.0, x);
            let b = lin(&mut arena, -1.0, y);
            add(&mut arena, a, b)
        };
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body: r1,
                    sense: ConstraintSense::Le,
                    rhs: 5.0,
                    name: None,
                },
                ConstraintRepr {
                    body: r2,
                    sense: ConstraintSense::Le,
                    rhs: 1.0,
                    name: None,
                },
            ],
            variables: vec![vinfo("x", 0, 0.0, 10.0), vinfo("y", 1, 0.0, 10.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(0.0, 10.0); 2];
        let stats = fbbt_fixed_point(&model, &mut bounds, FbbtFpOptions::default());
        assert!(!stats.infeasible);
        assert!(!stats.hit_work_cap);
        // After fixed-point, x ≤ 5, y ≤ 5 from the first row alone.
        assert!(bounds[0].hi <= 5.0 + 1e-6);
        assert!(bounds[1].hi <= 5.0 + 1e-6);
        // At least the 2 initial visits.
        assert!(stats.constraint_visits >= 2);
        // At least one bound update happened.
        assert!(stats.bound_updates >= 1);
    }

    /// `x + y <= 5; y - z <= 0; w <= 3`, all in [0, 10]: a three-row model
    /// where row 2 shares no variable with the others.
    fn seeded_model() -> ModelRepr {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let z = scalar_var(&mut arena, "z", 2);
        let w = scalar_var(&mut arena, "w", 3);
        let r1 = {
            let a = lin(&mut arena, 1.0, x);
            let b = lin(&mut arena, 1.0, y);
            add(&mut arena, a, b)
        };
        let r2 = {
            let a = lin(&mut arena, 1.0, y);
            let b = lin(&mut arena, -1.0, z);
            add(&mut arena, a, b)
        };
        let r3 = lin(&mut arena, 1.0, w);
        let con = |body, rhs| ConstraintRepr {
            body,
            sense: ConstraintSense::Le,
            rhs,
            name: None,
        };
        ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![con(r1, 5.0), con(r2, 0.0), con(r3, 3.0)],
            variables: vec![
                vinfo("x", 0, 0.0, 10.0),
                vinfo("y", 1, 0.0, 10.0),
                vinfo("z", 2, 0.0, 10.0),
                vinfo("w", 3, 0.0, 10.0),
            ],
            n_vars: 4,
        }
    }

    /// #2492: a seed queues only the rows of the seeded columns, then the rows
    /// their tightenings reach. Fixing x = 4 tightens y <= 1 through row 0;
    /// row 1 then gives nothing new on z (z >= y >= 0 already holds); row 2 is
    /// never visited, so w keeps its [0, 10] box.
    #[test]
    fn seeded_queue_visits_only_reached_rows() {
        let model = seeded_model();
        let mut bounds = vec![Interval::new(0.0, 10.0); 4];
        bounds[0] = Interval::point(4.0);
        let stats = fbbt_fixed_point_seeded(
            &model,
            &mut bounds,
            FbbtFpOptions::default(),
            Some(&[0]),
            None,
        );
        assert!(!stats.infeasible);
        assert!(bounds[1].hi <= 1.0 + 1e-9);
        assert_eq!(bounds[3].hi, 10.0, "row 2 was not reached and must not run");
        assert!(stats.constraint_visits <= 2);
        // The full queue does run row 2.
        let mut full = vec![Interval::new(0.0, 10.0); 4];
        full[0] = Interval::point(4.0);
        fbbt_fixed_point(&model, &mut full, FbbtFpOptions::default());
        assert!(full[3].hi <= 3.0 + 1e-9);
    }

    /// An empty seed visits nothing; a seed that empties the box reports it.
    #[test]
    fn seeded_empty_seed_and_infeasible_seed() {
        let model = seeded_model();
        let mut bounds = vec![Interval::new(0.0, 10.0); 4];
        let stats = fbbt_fixed_point_seeded(
            &model,
            &mut bounds,
            FbbtFpOptions::default(),
            Some(&[]),
            None,
        );
        assert_eq!(stats.constraint_visits, 0);
        // x = 4 and y = 2 break x + y <= 5.
        let mut bad = vec![Interval::new(0.0, 10.0); 4];
        bad[0] = Interval::point(4.0);
        bad[1] = Interval::point(2.0);
        let st =
            fbbt_fixed_point_seeded(&model, &mut bad, FbbtFpOptions::default(), Some(&[1]), None);
        assert!(st.infeasible);
    }

    /// The prebuilt index gives the same propagation as the per-call one, and a
    /// passed deadline stops the queue as a work cap.
    #[test]
    fn indexed_matches_seeded_and_deadline_stops() {
        let model = seeded_model();
        let index = FbbtFpIndex::new(&model);
        assert!(index.matches(&model));
        let mut a = vec![Interval::new(0.0, 10.0); 4];
        a[0] = Interval::point(4.0);
        let mut b = a.clone();
        fbbt_fixed_point_seeded(&model, &mut a, FbbtFpOptions::default(), Some(&[0]), None);
        fbbt_fixed_point_indexed(
            &model,
            &index,
            &mut b,
            FbbtFpOptions::default(),
            Some(&[0]),
            None,
        );
        for (p, q) in a.iter().zip(&b) {
            assert_eq!((p.lo, p.hi), (q.lo, q.hi));
        }
        // Visits are checked against the deadline every 64; a model this small
        // drains its queue before the first check, so the cap never fires.
        let past = std::time::Instant::now();
        let mut c = vec![Interval::new(0.0, 10.0); 4];
        let st = fbbt_fixed_point_indexed(
            &model,
            &index,
            &mut c,
            FbbtFpOptions::default(),
            None,
            Some(past),
        );
        assert!(!st.hit_work_cap && st.constraint_visits == 3);
    }

    /// Empty queue: a model where no row tightens anything means each
    /// constraint is visited exactly once.
    #[test]
    fn idempotent_loose_model() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let r1 = {
            let a = lin(&mut arena, 1.0, x);
            let b = lin(&mut arena, 1.0, y);
            add(&mut arena, a, b)
        };
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: r1,
                sense: ConstraintSense::Le,
                rhs: 1000.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0, 0.0, 10.0), vinfo("y", 1, 0.0, 10.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(0.0, 10.0); 2];
        let stats = fbbt_fixed_point(&model, &mut bounds, FbbtFpOptions::default());
        assert_eq!(stats.constraint_visits, 1);
        assert_eq!(stats.bound_updates, 0);
        assert_eq!(bounds[0].lo, 0.0);
        assert_eq!(bounds[0].hi, 10.0);
    }

    /// Indicator inference through the watch queue: guard `x ≤ 10·b` with x
    /// branched to [3, 10] forces b ≥ 0.3, which snaps to b = 1.
    #[test]
    fn infers_binary_through_watch_queue() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let b = scalar_var(&mut arena, "b", 1);
        let mb = lin(&mut arena, 10.0, b);
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: x,
            right: mb,
        });
        let mut bvar = vinfo("b", 1, 0.0, 1.0);
        bvar.var_type = VarType::Binary;
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0, 3.0, 10.0), bvar],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(3.0, 10.0), Interval::new(0.0, 1.0)];
        let stats = fbbt_fixed_point(&model, &mut bounds, FbbtFpOptions::default());
        assert!(!stats.infeasible);
        assert!((bounds[1].lo - 1.0).abs() < 1e-9 && (bounds[1].hi - 1.0).abs() < 1e-9);
    }

    /// Infeasibility detection: `x + 1 ≤ 0` with `x ∈ [0, 10]`.
    #[test]
    fn infeasibility_zeros_bounds() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let one = arena.add(ExprNode::Constant(1.0));
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: one,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0, 0.5, 10.0)],
            n_vars: 1,
        };
        let mut bounds = vec![Interval::new(0.5, 10.0)];
        let stats = fbbt_fixed_point(&model, &mut bounds, FbbtFpOptions::default());
        assert!(stats.infeasible);
        assert!(bounds[0].is_formally_inverted());
    }

    // cert:C-20 regression: the watch-list engine declared infeasibility with a
    // strict `lo > hi`, so an eps-residual equality (the ~1e-8 noise GDP hull
    // perspective forms leave at integer faces) was a false "infeasible". It must
    // agree with the main engine (fbbt.rs), which uses `is_empty_beyond(FEAS_TOL)`.

    /// Build `x == (1.0 - eps)` with `x` fixed at `1.0`; the body forward-props to
    /// a point `eps` off the rhs.
    fn eps_residual_equality_model(eps: f64) -> ModelRepr {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: x,
                sense: ConstraintSense::Eq,
                rhs: 1.0 - eps,
                name: None,
            }],
            variables: vec![vinfo("x", 0, 1.0, 1.0)],
            n_vars: 1,
        }
    }

    #[test]
    fn c20_eps_residual_equality_matches_main_engine_feasible() {
        let eps = 5e-7; // < FEAS_TOL (1e-6): numerical noise, not infeasibility.

        // Main engine tolerates it (bounds not collapsed to empty).
        let main_bounds = crate::presolve::fbbt::fbbt(&eps_residual_equality_model(eps), 100, 1e-9);
        assert!(
            !main_bounds.iter().any(|b| b.is_formally_inverted()),
            "main engine (reference) should treat the eps residual as feasible"
        );

        // Watch-list engine must agree — false "infeasible" before the fix.
        let model = eps_residual_equality_model(eps);
        let mut bounds: Vec<Interval> = model
            .variables
            .iter()
            .map(|v| Interval::new(v.lb[0], v.ub[0]))
            .collect();
        let stats = fbbt_fixed_point(&model, &mut bounds, FbbtFpOptions::default());
        assert!(
            !stats.infeasible,
            "C-20: eps-residual equality falsely reported infeasible by the watch-list engine"
        );
        assert!(!bounds.iter().any(|b| b.is_formally_inverted()));
    }

    #[test]
    fn c20_real_infeasibility_still_detected() {
        // Guard against over-loosening: a residual >> FEAS_TOL stays infeasible.
        let model = eps_residual_equality_model(4.0); // x fixed at 1, requires == -3
        let mut bounds: Vec<Interval> = model
            .variables
            .iter()
            .map(|v| Interval::new(v.lb[0], v.ub[0]))
            .collect();
        let stats = fbbt_fixed_point(&model, &mut bounds, FbbtFpOptions::default());
        assert!(
            stats.infeasible,
            "a genuine residual (4.0 >> FEAS_TOL) must still be detected as infeasible"
        );
    }
}
