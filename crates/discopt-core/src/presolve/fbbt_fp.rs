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
    any_formally_inverted, backward_propagate_counted, drop_unconfirmed_integer_cuts,
    forward_propagate_counted, reduce_count_table, row_output_bound, rows_refute,
    snap_integral_interval, FwdScratch, Growth, Interval, FEAS_TOL,
};
use crate::expr::{ExprArena, ExprId, ExprNode, ModelRepr, VarType};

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
///
/// An infeasibility verdict is confirmed against the tolerance-relaxed rows
/// before it is returned (#2538): the emptiness test allows [`FEAS_TOL`] but
/// backward propagation against the exact rhs does not, and that cut compounds
/// across visits until a model whose only feasible points are within tolerance
/// is declared empty (see `fbbt::fbbt_sweeps_confirmed`). On a refutation the
/// pass is re-run from the input box with every row widened by `FEAS_TOL`; the
/// verdict stands only if that run is infeasible too, and otherwise `bounds`
/// holds its (valid, looser) result. The same happens when the strict run ends
/// on a box with a crossed interval, one with a bound that grew out of a cut within the
/// tolerance ([`Growth`]), or (when capped) one that a row refutes beyond `FEAS_TOL`
/// ([`rows_refute`]). Any other run is unchanged.
pub fn fbbt_fixed_point(
    model: &ModelRepr,
    bounds: &mut [Interval],
    opts: FbbtFpOptions,
) -> FbbtFpStats {
    let start = bounds.to_vec();
    // #2469: one table per call, shared by both runs and the row check.
    let counts = reduce_count_table(&model.arena);
    let mut growth = Growth::default();
    let strict = fbbt_fixed_point_with(model, bounds, opts, 0.0, &counts, &mut growth);
    // A crossed interval, however slight, is a deferred refutation (see
    // `any_formally_inverted`). A drained queue re-checked every row on every
    // moved variable; a capped one did not, so check the rows once (see
    // `rows_refute`).
    let suspect = strict.infeasible
        || any_formally_inverted(bounds)
        || growth.any(bounds)
        || (strict.hit_work_cap && rows_refute(model, bounds, &counts));
    if !suspect {
        return strict;
    }
    bounds.copy_from_slice(&start);
    let mut relaxed = fbbt_fixed_point_with(model, bounds, opts, FEAS_TOL, &counts, &mut growth);
    relaxed.constraint_visits += strict.constraint_visits;
    relaxed.bound_updates += strict.bound_updates;
    relaxed
}

/// [`fbbt_fixed_point`]'s kernel; `relax` widens each row for backward
/// propagation ([`row_output_bound`]), `0.0` being the exact row. `growth` sees every cut.
fn fbbt_fixed_point_with(
    model: &ModelRepr,
    bounds: &mut [Interval],
    opts: FbbtFpOptions,
    relax: f64,
    counts: &[Option<usize>],
    growth: &mut Growth,
) -> FbbtFpStats {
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

    // Build var_index → list of constraints that mention it.
    // Variable indices come from `ExprNode::Variable.index`.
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

    // Initial queue: every constraint, in order. `in_queue` avoids
    // pushing the same constraint twice.
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(n_constr);
    let mut in_queue: Vec<bool> = vec![false; n_constr];
    for (ci, slot) in in_queue.iter_mut().enumerate() {
        queue.push_back(ci);
        *slot = true;
    }

    // One buffer for the whole pass, not one per constraint visit.
    let mut scratch = FwdScratch::new();

    while let Some(ci) = queue.pop_front() {
        in_queue[ci] = false;
        stats.constraint_visits += 1;
        if stats.constraint_visits > cap {
            stats.hit_work_cap = true;
            break;
        }

        let constr = &model.constraints[ci];
        let node_bounds =
            forward_propagate_counted(&model.arena, constr.body, bounds, &mut scratch, counts);

        let output_bound = row_output_bound(constr.sense, constr.rhs, 0.0);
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

        // #2538: backward against the row widened by `relax` (exact at 0).
        let target = if relax == 0.0 {
            output_bound
        } else {
            row_output_bound(constr.sense, constr.rhs, relax)
        };
        backward_propagate_counted(
            &model.arena,
            constr.body,
            target,
            node_bounds,
            bounds,
            counts,
        );
        if relax == 0.0 {
            drop_unconfirmed_integer_cuts(model, constr, &snapshot, bounds, &mut scratch, counts);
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
            growth.see(v, &prev, &cur);
            let dlo = (cur.lo - prev.lo).abs();
            let dhi = (cur.hi - prev.hi).abs();
            if dlo > opts.tol || dhi > opts.tol {
                stats.bound_updates += 1;
                if let Some(list) = watchers.get(v) {
                    // Every row on `v` is re-queued, this one included (#2538):
                    // one backward walk is not idempotent, and skipping the row
                    // itself left its last cut unchecked. On the #2538 model
                    // (d = 5e-7) a single cut ended the pass at
                    // `y <= U - 9.4e-7`, a box with no point within tolerance
                    // of feasibility that the forward test cannot see (interval
                    // dependency) and the next consumer refuted.
                    // `probe_worklist` re-queues the row for the same reason.
                    for &cj in list {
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

    /// #2538: the fixed-point engine must not refute a model whose only
    /// feasible point is within the 1e-6 tolerance, and must still refute one
    /// that misses beyond it.
    #[test]
    fn fbbt_fp_2538_tolerance_feasible_corner_is_not_refuted() {
        use crate::presolve::fbbt::issue_2538::{model, A, B, U};
        let mut checked = 0usize;
        for &(d, refuted) in &[(1e-12, false), (1e-9, false), (5e-7, false), (1e-4, true)] {
            let m = model(d, VarType::Integer, 2.0, 0.0);
            let mut bounds: Vec<Interval> = m
                .variables
                .iter()
                .map(|v| Interval::new(v.lb[0], v.ub[0]))
                .collect();
            let stats = fbbt_fixed_point(&m, &mut bounds, FbbtFpOptions::default());
            assert_eq!(stats.infeasible, refuted, "d={d:e}: {bounds:?}");
            if !refuted {
                // An unrefuted strict run may stop a hair short of `U` (1.9e-12 at
                // d = 1e-12); the box must still hold a tolerance-feasible point.
                let y = bounds[0].hi;
                let miss = (A * U * U - B * U) + d - (A * y * y - B * y);
                assert!(
                    miss <= FEAS_TOL,
                    "d={d:e}: {:?} misses by {miss:e}",
                    bounds[0]
                );
            }
            checked += 1;
        }
        assert_eq!(checked, 4);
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
