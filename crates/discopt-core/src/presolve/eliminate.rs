//! Variable elimination via singleton equality detection (M10 of issue #51).
//!
//! ## What this pass does
//!
//! Detects continuous scalar variables that are *uniquely determined*
//! by exactly one equality constraint of the form
//!
//! ```text
//!     coeff · v + const  ==  rhs        (coeff ≠ 0)
//! ```
//!
//! where `v` is the only variable appearing in the constraint body.
//! When such a `v` is found, its declared bounds are pinned to the
//! derived value `(rhs − const) / coeff` and the determining equality
//! is dropped.
//!
//! Distinct from `simplify::simplify`, which strengthens bounds and
//! drops *redundant* constraints but leaves variables in the active
//! set. This pass takes one further step: when a variable is fixed by
//! its determining equation alone, both the variable's degree of
//! freedom and the equation are eliminated from the active model.
//!
//! ## Why the variable may still appear in the objective
//!
//! Once `v.lb == v.ub == value`, every feasible point of the new
//! model has `v = value` exactly, so any subsequent objective or
//! constraint reference to `v` evaluates to the same number it would
//! have under the original model. We do not need to rewrite those
//! references — pinning the bounds suffices. This is the same
//! soundness argument used by LP-presolve free-column elimination.
//!
//! ## Scope (intentional, conservative)
//!
//! - Continuous, scalar (`size == 1`) variables only.
//! - The candidate variable must appear (as an arena leaf) in the
//!   *body* of exactly one constraint, and that constraint must be
//!   an equality.
//! - The body must be polynomial (interpretable by `try_polynomial`)
//!   and reduce to `coeff · v + const` after canonicalisation. Other
//!   monomials referring to *other* variables are not allowed in
//!   the determining equality (that case requires arena-level
//!   substitution, which is a follow-up).
//! - The derived value must lie inside `v`'s current `[lb, ub]`. If
//!   not, the pass abstains and leaves infeasibility detection to
//!   FBBT.
//!
//! Anything outside this scope is left untouched.
//!
//! ## Acceptance criteria from issue #51
//!
//! - **Feasibility/optimality preservation:** post-pass model has the
//!   same feasible set as the original model (verified by sampling).
//! - **No feasible point lost:** `v` was uniquely determined by the
//!   dropped constraint, so pinning its bound to the derived value
//!   does not exclude any feasible solution.
//! - **Idempotent:** a second application makes no further changes
//!   (every fixed variable is already pinned, every singleton
//!   equation already removed).

use std::collections::HashSet;
use std::time::Instant;

use super::leaf_occurrence::{CandidateQueue, LeafOccurrences};
use super::polynomial::try_polynomial;
use crate::expr::{ConstraintSense, ExprId, ExprNode, ModelRepr, VarType};

/// Per-pass statistics from variable elimination.
#[derive(Debug, Clone, Default)]
pub struct EliminationStats {
    /// Number of variables fixed by elimination (lb := ub := value).
    pub variables_fixed: usize,
    /// Number of equality constraints dropped because they uniquely
    /// determined the eliminated variable.
    pub constraints_removed: usize,
    /// Number of variables that were inspected as candidates.
    pub candidates_examined: usize,
}

/// HiGHS's `small_matrix_value` default (`HighsOptions.h:787`; entries at or below
/// it are dropped from the matrix, `HighsMatrixUtils.cpp:257`). No bound, fixing or
/// elimination pivots on a coefficient this small (#2362 sweep).
const SMALL_MATRIX_VALUE: f64 = 1e-9;

/// Run M10 variable elimination on `model`.
///
/// Pure function: input is not modified. The caller decides whether
/// to swap in the result.
pub fn eliminate_variables(model: &ModelRepr) -> (ModelRepr, EliminationStats) {
    eliminate_variables_until(model, None)
}

/// Like [`eliminate_variables`] but stops once `deadline` passes, returning the
/// eliminations performed so far.
///
/// The fixed-point loop rebuilds the candidate leaf map every outer iteration and
/// scans every candidate against every constraint body, and it fixes at most ONE
/// variable per outer iteration — so the work is O(fixings · leaves · constraints ·
/// body). The orchestrator only checks its time budget *between passes*
/// (`orchestrator.rs`), so without an internal poll a single invocation runs to
/// completion no matter what `time_limit_ms` says.
///
/// Measured on `watercontamination0202` (106,711 variables / 107,209 constraints,
/// issue #863): this pass alone ran **>90 s against a 7.5 s budget** (>12x) and was
/// still going, while its siblings honoured the same budget to 1.0x
/// (`factorable_elim`: 7.51 s, terminated_by=TimeBudget). It is the reason a
/// `solve(time_limit=30)` on that instance never reached branch-and-bound.
///
/// Bailing mid-loop only performs *fewer* sound eliminations: the returned model
/// keeps the not-yet-eliminated variables unpinned and their defining equalities
/// present, so it stays equivalent to the input. This mirrors
/// [`super::factorable_elim::factorable_eliminate_until`] and
/// [`super::probing::probe_binary_vars_until`], the two passes that already poll
/// `ctx.deadline` for exactly this reason.
pub fn eliminate_variables_until(
    model: &ModelRepr,
    deadline: Option<Instant>,
) -> (ModelRepr, EliminationStats) {
    let mut out = model.clone();
    let mut stats = EliminationStats::default();

    // The candidate leaves never change during the pass: it pins bounds and drops
    // constraints, neither of which touches the arena or a variable's type.
    let leaves = scalar_continuous_var_leaves(&out);
    let bodies: Vec<ExprId> = out.constraints.iter().map(|c| c.body).collect();
    let mut occ = LeafOccurrences::build(&out.arena, &bodies, &leaves);
    let mut queue = CandidateQueue::new(leaves.len());

    // Iterate to a fixed point. Each fixing may expose new ones (dropping its
    // equality can leave another leaf in exactly one constraint). Each outer
    // iteration takes the FIRST acceptable leaf in arena order, as the literal
    // rescan did; `leaf_occurrence` explains why the queue yields the same leaf.
    // Equivalence precondition: a leaf's verdict depends only on its live count,
    // its one constraint's body and its OWN bounds, and the pass changes a
    // variable's bounds only by pinning the victim (which then reads as pinned).
    'outer: loop {
        if let Some(dl) = deadline {
            if crate::clock::past(dl) {
                break;
            }
        }
        stats.candidates_examined += leaves.len();

        let mut victim: Option<(usize, usize, f64)> = None;
        while let Some(p) = queue.pop_first() {
            if let Some(dl) = deadline {
                if crate::clock::past(dl) {
                    break 'outer;
                }
            }
            let (vblock, leaf) = leaves[p];
            // Pinned (lb == ub) is permanent.
            let lb = out.variables[vblock].lb[0];
            let ub = out.variables[vblock].ub[0];
            if lb == ub {
                continue;
            }
            // Count 0 is permanent; count > 1 is re-queued if it falls to 1.
            if occ.live_count(p) != 1 {
                continue;
            }
            let ci = occ.sole_constraint(p);
            if out.constraints[ci].sense != ConstraintSense::Eq {
                continue;
            }

            // The body must be polynomial, with a single linear
            // monomial in `leaf` and only constant terms otherwise.
            let body = out.constraints[ci].body;
            let poly = match try_polynomial(&out.arena, body) {
                Some(p) => p,
                None => continue,
            };

            let mut coeff = 0.0;
            let mut leaf_count = 0usize;
            let mut other_var_terms = false;
            for m in &poly.monomials {
                let touches_leaf = m.factors.iter().any(|(fid, _)| *fid == leaf);
                if touches_leaf {
                    if m.factors.len() == 1 && m.factors[0].1 == 1 {
                        coeff += m.coeff;
                        leaf_count += 1;
                    } else {
                        // Non-linear in v (e.g. v^2 or v*other). Out of scope.
                        other_var_terms = true;
                        break;
                    }
                } else {
                    // Term in other variables — out of scope for v0.
                    other_var_terms = true;
                    break;
                }
            }
            // `value` divides the row's residual, round-off included, by `coeff`; a
            // noise coefficient turns that round-off into the fixed value (#2362).
            if other_var_terms || leaf_count == 0 || coeff.abs() <= SMALL_MATRIX_VALUE {
                continue;
            }

            let value = (out.constraints[ci].rhs - poly.constant) / coeff;
            if !value.is_finite() {
                continue;
            }
            // Conservative bound check — leave infeasibility for FBBT.
            if value < lb - 1e-12 || value > ub + 1e-12 {
                continue;
            }

            victim = Some((ci, vblock, crate::numeric::clamp_ordered(value, lb, ub)));
            break;
        }

        match victim {
            Some((ci, vb, value)) => {
                out.variables[vb].lb[0] = value;
                out.variables[vb].ub[0] = value;
                occ.remove(ci, &mut queue);
                stats.variables_fixed += 1;
                stats.constraints_removed += 1;
            }
            None => break,
        }
    }

    // Drop the eliminated equalities, keeping the survivors' order.
    if stats.constraints_removed > 0 {
        let mut ci = 0usize;
        out.constraints.retain(|_| {
            let keep = !occ.is_removed(ci);
            ci += 1;
            keep
        });
    }
    (out, stats)
}

// ─────────────────────────────────────────────────────────────
// Internals
// ─────────────────────────────────────────────────────────────

/// Return `(var_block_index, leaf_expr_id)` for every continuous,
/// scalar variable in the model whose `Variable` node is present in
/// the arena.
fn scalar_continuous_var_leaves(model: &ModelRepr) -> Vec<(usize, ExprId)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for nid in 0..model.arena.len() {
        if let ExprNode::Variable { index, size, .. } = model.arena.get(ExprId(nid)) {
            if *size != 1 {
                continue;
            }
            if !seen.insert(*index) {
                // Multiple Variable nodes for the same block — skip.
                continue;
            }
            if *index < model.variables.len()
                && model.variables[*index].var_type == VarType::Continuous
                && model.variables[*index].size == 1
            {
                out.push((*index, ExprId(nid)));
            }
        }
    }
    out
}

// ─────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{
        BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprNode, ModelRepr, ObjectiveSense,
        VarInfo, VarType,
    };

    fn scalar_var(arena: &mut ExprArena, name: &str, idx: usize) -> ExprId {
        arena.add(ExprNode::Variable {
            name: name.to_string(),
            index: idx,
            size: 1,
            shape: vec![],
        })
    }

    fn vinfo(name: &str, lb: f64, ub: f64) -> VarInfo {
        VarInfo {
            name: name.to_string(),
            var_type: VarType::Continuous,
            offset: 0,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    /// #2362 sweep. `0.1 + 0.2 + c x == 0.3`, `x` in `[-1, 1]`: the row's residual
    /// is the round-off `0.3 - 0.30000000000000004`, so `value = -5.6e-17 / c`. For a
    /// noise `c` that fixes `x` at `-5.6e-5` (or `-5.6e-7`), away from the `x = 0` the
    /// row states and from every other point it admits to tolerance. The control
    /// (`c = 1e-3`, value `-5.6e-14`) is still fixed.
    #[test]
    fn never_fixes_through_a_noise_coefficient() {
        let mut checked = 0;
        for c in [1e-12, -1e-10, 1e-3] {
            let mut arena = ExprArena::new();
            let x = scalar_var(&mut arena, "x", 0);
            let cn = arena.add(ExprNode::Constant(c));
            let cx = arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: cn,
                right: x,
            });
            let k1 = arena.add(ExprNode::Constant(0.1));
            let k2 = arena.add(ExprNode::Constant(0.2));
            let k = arena.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: k1,
                right: k2,
            });
            let body = arena.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: k,
                right: cx,
            });
            let model = ModelRepr {
                arena,
                objective: x,
                objective_sense: ObjectiveSense::Minimize,
                constraints: vec![ConstraintRepr {
                    body,
                    sense: ConstraintSense::Eq,
                    rhs: 0.3,
                    name: None,
                }],
                variables: vec![vinfo("x", -1.0, 1.0)],
                n_vars: 1,
            };
            let (out, stats) = eliminate_variables(&model);
            let noise = c.abs() <= SMALL_MATRIX_VALUE;
            assert_eq!(stats.variables_fixed, usize::from(!noise), "c={c}");
            let v = &out.variables[0];
            assert!(
                v.lb[0] <= 1e-9 && v.ub[0] >= -1e-9,
                "c={c}: x in [{}, {}] excludes x = 0",
                v.lb[0],
                v.ub[0]
            );
            checked += 1;
        }
        assert_eq!(checked, 3);
    }

    #[test]
    fn fixes_singleton_equality() {
        // Model: minimize x ; subject to 2*x == 6 ; x ∈ [0, 10]
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let two = arena.add(ExprNode::Constant(2.0));
        let two_x = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: two,
            right: x,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: two_x,
                sense: ConstraintSense::Eq,
                rhs: 6.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 10.0)],
            n_vars: 1,
        };
        let (out, stats) = eliminate_variables(&model);
        assert_eq!(stats.variables_fixed, 1);
        assert_eq!(stats.constraints_removed, 1);
        assert_eq!(out.constraints.len(), 0);
        assert_eq!(out.variables[0].lb[0], 3.0);
        assert_eq!(out.variables[0].ub[0], 3.0);
    }

    #[test]
    fn honors_past_deadline() {
        // The same eliminable model as `fixes_singleton_equality`, but with a
        // deadline already in the past. The fixed-point loop fixes at most one
        // variable per outer iteration and re-scans every candidate against every
        // constraint body, so on a large model a single invocation runs far past the
        // orchestrator's *between-passes* time check: on watercontamination0202 it
        // ran >90 s against a 7.5 s budget (#863). It must poll the deadline and
        // bail. Bailing performs *fewer* sound eliminations, so the returned model
        // keeps the (still-valid) equality and the unpinned variable.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let two = arena.add(ExprNode::Constant(2.0));
        let two_x = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: two,
            right: x,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: two_x,
                sense: ConstraintSense::Eq,
                rhs: 6.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 10.0)],
            n_vars: 1,
        };

        // No deadline: the variable is fixed (control).
        let (_out, stats) = eliminate_variables_until(&model, None);
        assert_eq!(stats.variables_fixed, 1);

        // Deadline already passed: bail before any work; model unchanged and still
        // valid (x is unpinned, its defining equality is still there).
        let past = std::time::Instant::now();
        let (out, stats) = eliminate_variables_until(&model, Some(past));
        assert_eq!(
            stats.variables_fixed, 0,
            "elimination must bail before any work once the deadline has passed"
        );
        assert_eq!(stats.constraints_removed, 0);
        assert_eq!(out.constraints.len(), 1);
        assert_eq!(out.variables[0].lb[0], 0.0);
        assert_eq!(out.variables[0].ub[0], 10.0);
    }

    #[test]
    fn future_deadline_does_not_change_the_result() {
        // A deadline far in the future must be indistinguishable from no deadline:
        // the poll is the only difference, so the eliminations must be identical.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let two = arena.add(ExprNode::Constant(2.0));
        let two_x = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: two,
            right: x,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: two_x,
                sense: ConstraintSense::Eq,
                rhs: 6.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 10.0)],
            n_vars: 1,
        };
        let (a_out, a) = eliminate_variables_until(&model, None);
        let future = std::time::Instant::now() + std::time::Duration::from_secs(3600);
        let (b_out, b) = eliminate_variables_until(&model, Some(future));
        assert_eq!(a.variables_fixed, b.variables_fixed);
        assert_eq!(a.constraints_removed, b.constraints_removed);
        assert_eq!(a.candidates_examined, b.candidates_examined);
        assert_eq!(a_out.constraints.len(), b_out.constraints.len());
        assert_eq!(a_out.variables[0].lb[0], b_out.variables[0].lb[0]);
        assert_eq!(a_out.variables[0].ub[0], b_out.variables[0].ub[0]);
    }

    #[test]
    fn skips_inequality_constraint() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: x,
                sense: ConstraintSense::Le,
                rhs: 5.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 10.0)],
            n_vars: 1,
        };
        let (out, stats) = eliminate_variables(&model);
        assert_eq!(stats.variables_fixed, 0);
        assert_eq!(out.constraints.len(), 1);
    }

    #[test]
    fn skips_when_var_appears_in_two_constraints() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body: x,
                    sense: ConstraintSense::Eq,
                    rhs: 3.0,
                    name: None,
                },
                ConstraintRepr {
                    body: x,
                    sense: ConstraintSense::Le,
                    rhs: 5.0,
                    name: None,
                },
            ],
            variables: vec![vinfo("x", 0.0, 10.0)],
            n_vars: 1,
        };
        let (out, stats) = eliminate_variables(&model);
        assert_eq!(stats.variables_fixed, 0);
        assert_eq!(out.constraints.len(), 2);
    }

    #[test]
    fn skips_when_other_var_in_equality() {
        // 2*x + y == 5, both vars present — out of scope for v0.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let two = arena.add(ExprNode::Constant(2.0));
        let two_x = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: two,
            right: x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: two_x,
            right: y,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 5.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 10.0), vinfo("y", 0.0, 10.0)],
            n_vars: 2,
        };
        let (out, stats) = eliminate_variables(&model);
        assert_eq!(stats.variables_fixed, 0);
        assert_eq!(out.constraints.len(), 1);
    }

    #[test]
    fn skips_when_value_outside_bounds() {
        // 2*x == 6 but x ∈ [0, 2]. Derived value 3 outside bounds:
        // leave for FBBT to flag.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let two = arena.add(ExprNode::Constant(2.0));
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: two,
            right: x,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 6.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 2.0)],
            n_vars: 1,
        };
        let (out, stats) = eliminate_variables(&model);
        assert_eq!(stats.variables_fixed, 0);
        assert_eq!(out.constraints.len(), 1);
    }

    #[test]
    fn idempotent_on_second_pass() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let two = arena.add(ExprNode::Constant(2.0));
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: two,
            right: x,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 6.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 10.0)],
            n_vars: 1,
        };
        let (m1, s1) = eliminate_variables(&model);
        assert_eq!(s1.variables_fixed, 1);
        let (m2, s2) = eliminate_variables(&m1);
        assert_eq!(s2.variables_fixed, 0);
        assert_eq!(m2.constraints.len(), m1.constraints.len());
        assert_eq!(m2.variables[0].lb[0], m1.variables[0].lb[0]);
    }

    #[test]
    fn cascades_two_eliminations() {
        // Two independent singleton equalities.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body: x,
                    sense: ConstraintSense::Eq,
                    rhs: 1.5,
                    name: None,
                },
                ConstraintRepr {
                    body: y,
                    sense: ConstraintSense::Eq,
                    rhs: 2.5,
                    name: None,
                },
            ],
            variables: vec![vinfo("x", 0.0, 10.0), vinfo("y", 0.0, 10.0)],
            n_vars: 2,
        };
        let (out, stats) = eliminate_variables(&model);
        assert_eq!(stats.variables_fixed, 2);
        assert_eq!(stats.constraints_removed, 2);
        assert_eq!(out.constraints.len(), 0);
        assert_eq!(out.variables[0].lb[0], 1.5);
        assert_eq!(out.variables[1].ub[0], 2.5);
    }
}

/// Differential test against the literal restart-from-the-top scan this pass
/// used before the occurrence index (#2387): same model, same stats, on random
/// models built to exercise chains of singletons.
#[cfg(test)]
mod literal_scan_equivalence {
    use super::*;
    use crate::expr::ExprArena;
    use crate::presolve::leaf_occurrence::testgen::{fingerprint, random_model, Lcg};

    /// Verbatim copy of the pass as of main d778c821f.
    fn literal_reference(
        model: &ModelRepr,
        deadline: Option<Instant>,
    ) -> (ModelRepr, EliminationStats) {
        let mut out = model.clone();
        let mut stats = EliminationStats::default();

        // Iterate to a fixed point. Each pass may expose new fixings (e.g.
        // when a previous fix made another constraint singleton).
        loop {
            if let Some(dl) = deadline {
                if crate::clock::past(dl) {
                    break;
                }
            }
            let n_before = stats.variables_fixed;

            // For each candidate variable, find its unique scalar leaf id
            // and run the elimination check. We rebuild the leaf map each
            // outer iteration because constraint indices may have shifted.
            let leaves = scalar_continuous_var_leaves(&out);
            stats.candidates_examined += leaves.len();

            let mut victim_ci: Option<usize> = None;
            let mut victim_vblock: Option<usize> = None;
            let mut victim_value: f64 = 0.0;

            'cands: for (vblock, leaf) in &leaves {
                // A single re-scan over all candidates can itself be slow on a large
                // model (per candidate it walks every constraint body); poll the
                // deadline here too so one outer iteration cannot overrun unbounded.
                if let Some(dl) = deadline {
                    if crate::clock::past(dl) {
                        break 'cands;
                    }
                }
                // Skip variables already pinned (lb == ub).
                let lb = out.variables[*vblock].lb[0];
                let ub = out.variables[*vblock].ub[0];
                if lb == ub {
                    continue;
                }

                // Count constraint appearances of `leaf`.
                let mut containing: Vec<usize> = Vec::new();
                for (ci, c) in out.constraints.iter().enumerate() {
                    if expr_contains_leaf(&out.arena, c.body, *leaf) {
                        containing.push(ci);
                        if containing.len() > 1 {
                            continue 'cands;
                        }
                    }
                }
                if containing.len() != 1 {
                    continue;
                }
                let ci = containing[0];
                if out.constraints[ci].sense != ConstraintSense::Eq {
                    continue;
                }

                // The body must be polynomial, with a single linear
                // monomial in `leaf` and only constant terms otherwise.
                let body = out.constraints[ci].body;
                let poly = match try_polynomial(&out.arena, body) {
                    Some(p) => p,
                    None => continue,
                };

                let mut coeff = 0.0;
                let mut leaf_count = 0usize;
                let mut other_var_terms = false;
                for m in &poly.monomials {
                    let touches_leaf = m.factors.iter().any(|(fid, _)| *fid == *leaf);
                    if touches_leaf {
                        if m.factors.len() == 1 && m.factors[0].1 == 1 {
                            coeff += m.coeff;
                            leaf_count += 1;
                        } else {
                            // Non-linear in v (e.g. v^2 or v*other). Out of scope.
                            other_var_terms = true;
                            break;
                        }
                    } else {
                        // Term in other variables — out of scope for v0.
                        other_var_terms = true;
                        break;
                    }
                }
                // `value` divides the row's residual, round-off included, by `coeff`; a
                // noise coefficient turns that round-off into the fixed value (#2362).
                if other_var_terms || leaf_count == 0 || coeff.abs() <= SMALL_MATRIX_VALUE {
                    continue;
                }

                let value = (out.constraints[ci].rhs - poly.constant) / coeff;
                if !value.is_finite() {
                    continue;
                }
                // Conservative bound check — leave infeasibility for FBBT.
                if value < lb - 1e-12 || value > ub + 1e-12 {
                    continue;
                }

                victim_ci = Some(ci);
                victim_vblock = Some(*vblock);
                victim_value = crate::numeric::clamp_ordered(value, lb, ub);
                break;
            }

            match (victim_ci, victim_vblock) {
                (Some(ci), Some(vb)) => {
                    out.variables[vb].lb[0] = victim_value;
                    out.variables[vb].ub[0] = victim_value;
                    out.constraints.remove(ci);
                    stats.variables_fixed += 1;
                    stats.constraints_removed += 1;
                }
                _ => break,
            }

            // Defensive guard against accidental non-termination.
            if stats.variables_fixed == n_before {
                break;
            }
        }

        (out, stats)
    }

    fn expr_contains_leaf(arena: &ExprArena, root: ExprId, target: ExprId) -> bool {
        let mut visited: HashSet<usize> = HashSet::new();
        let mut stack: Vec<ExprId> = vec![root];
        while let Some(id) = stack.pop() {
            if id == target {
                return true;
            }
            if !visited.insert(id.0) {
                continue;
            }
            match arena.get(id) {
                ExprNode::Constant(_)
                | ExprNode::ConstantArray(_, _)
                | ExprNode::Parameter { .. }
                | ExprNode::Variable { .. } => {}
                ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
                    stack.push(*left);
                    stack.push(*right);
                }
                ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => {
                    stack.push(*operand);
                }
                ExprNode::FunctionCall { args, .. } => {
                    stack.extend(args.iter().copied());
                }
                ExprNode::Index { base, .. } => stack.push(*base),
                ExprNode::SumOver { terms } => stack.extend(terms.iter().copied()),
            }
        }
        false
    }

    #[test]
    fn matches_the_literal_scan_on_random_models() {
        let mut compared = 0usize;
        let mut acted = 0usize;
        for seed in 0..2000u64 {
            let mut rng = Lcg::new(seed);
            let n = 2 + (seed as usize % 14);
            let m = 1 + (seed as usize * 7 % 18);
            let model = random_model(&mut rng, n, m);
            let (want, want_s) = literal_reference(&model, None);
            let (got, got_s) = eliminate_variables_until(&model, None);
            assert_eq!(fingerprint(&got), fingerprint(&want), "seed {seed}: model");
            assert_eq!(got_s.variables_fixed, want_s.variables_fixed, "seed {seed}");
            assert_eq!(
                got_s.constraints_removed, want_s.constraints_removed,
                "seed {seed}"
            );
            assert_eq!(
                got_s.candidates_examined, want_s.candidates_examined,
                "seed {seed}"
            );
            compared += 1;
            if want_s.constraints_removed > 1 {
                acted += 1;
            }
        }
        assert_eq!(compared, 2000);
        // The comparison must cover multi-step chains, not just no-ops.
        assert!(
            acted >= 30,
            "only {acted} models had a chain of >1 removals"
        );
    }
}
