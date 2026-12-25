//! Factorable-expression variable elimination (C2 of issue #51).
//!
//! ## What this pass does
//!
//! Detects continuous scalar variables `v` that are *uniquely
//! determined* by exactly one equality constraint of the form
//!
//! ```text
//!     coeff · v + g(other_vars) + const  ==  rhs       (coeff ≠ 0)
//! ```
//!
//! where `g` may be **any factorable expression in variables other
//! than v** (linear, polynomial, or transcendental — it doesn't
//! matter, only that it doesn't reference `v`). When such a `v`
//! is found, the determining equality is dropped and `v` is freed
//! (it remains in the variable set as an unconstrained degree of
//! freedom whose value can be recovered post-solve).
//!
//! ## Distinct from M10 (`eliminate.rs`)
//!
//! `eliminate_variables` (M10) handles the special case where
//! `g(other_vars)` is empty — i.e. the equation contains *no other
//! variables*, so v's value is a constant `(rhs - const) / coeff`.
//! That pass *pins* v's bounds to the derived constant.
//!
//! C2 generalises to factorable `g`. The derived value of v depends
//! on the values of other variables, so we cannot pin `v`'s bounds
//! to a single number. Instead we drop the determining equality and
//! leave v free; the value of v in any solution is recovered as
//! `(rhs - g(others) - const) / coeff`.
//!
//! ## Soundness
//!
//! Dropping the equation is sound iff the derived value range fits
//! within `v`'s declared bounds for *every* feasible assignment of
//! the other variables — otherwise we'd be allowing solutions that
//! violate `v`'s box. We check this conservatively via interval
//! forward-propagation on `g(others) + const`:
//!
//! ```text
//!     [G_lo, G_hi] = forward_propagate(g + const)  using current var bounds
//!     derived_v_lo = (rhs - G_hi) / coeff   (when coeff > 0)
//!     derived_v_hi = (rhs - G_lo) / coeff
//! ```
//!
//! and require `[derived_v_lo, derived_v_hi] ⊆ [v.lb, v.ub]` (with
//! a small tolerance). When the check fails, we abstain.
//!
//! ## Scope
//!
//! - Continuous, scalar (`size == 1`) variables only.
//! - The candidate variable must appear in the body of *exactly one*
//!   constraint, and that constraint must be an equality.
//! - The candidate variable must not appear in the objective body
//!   (avoiding objective rewrites in this pass).
//! - The body must be polynomial (interpretable by `try_polynomial`).
//!   In that polynomial, `v` must appear in exactly one monomial
//!   with `factors == [(v, 1)]` — i.e. as a pure linear term.
//! - Other monomials may freely reference any variables *other than v*.
//! - The interval safety check above must pass.
//!
//! Equations that pass the M10 scope (no other variables) are
//! handled there; this pass intentionally complements rather than
//! duplicates that work — but it remains correct on M10-shaped
//! equations and will simply drop them.

use std::collections::HashSet;
use std::time::Instant;

use super::fbbt::{forward_propagate, seed_block_interval, Interval};
use super::leaf_occurrence::{CandidateQueue, LeafOccurrences};
use super::polynomial::try_polynomial;
use crate::expr::{ConstraintSense, ExprId, ExprNode, ModelRepr, VarType};

/// Per-pass statistics from factorable-expression variable elimination.
#[derive(Debug, Clone, Default)]
pub struct FactorableElimStats {
    /// Number of constraints dropped because they uniquely determined
    /// a single linear-occurrence variable.
    pub constraints_removed: usize,
    /// Number of variables freed (bounds left intact, but the variable
    /// no longer appears in any active constraint after the pass).
    pub variables_freed: usize,
    /// Number of variables that were inspected as candidates.
    pub candidates_examined: usize,
    /// Indices of constraints that were removed (in original numbering).
    pub removed_constraint_indices: Vec<usize>,
}

/// HiGHS's `small_matrix_value` default (`HighsOptions.h:787`; entries at or below
/// it are dropped from the matrix, `HighsMatrixUtils.cpp:257`). No bound, fixing or
/// elimination pivots on a coefficient this small (#2362 sweep).
const SMALL_MATRIX_VALUE: f64 = 1e-9;

/// Run C2 factorable-expression variable elimination on `model`.
///
/// Pure function: input is not modified. The caller decides whether
/// to swap in the result.
pub fn factorable_eliminate(model: &ModelRepr) -> (ModelRepr, FactorableElimStats) {
    factorable_eliminate_until(model, None)
}

/// Like [`factorable_eliminate`] but stops once `deadline` passes, returning the
/// eliminations performed so far. Each outer iteration re-scans every candidate
/// leaf against every constraint (an O(K · leaves · constraints · body) loop to a
/// fixed point), so on a large model a single pass can run for tens of seconds —
/// far past the orchestrator's *between-passes* time check. Bailing mid-loop only
/// performs *fewer* sound eliminations: the returned model keeps the not-yet-
/// eliminated constraints, so it remains equivalent to the input.
pub fn factorable_eliminate_until(
    model: &ModelRepr,
    deadline: Option<Instant>,
) -> (ModelRepr, FactorableElimStats) {
    let mut out = model.clone();
    let mut stats = FactorableElimStats::default();

    // Static for the whole pass: it only drops constraints, never touching the
    // arena, the objective, a variable's type or any bound.
    let leaves = scalar_continuous_var_leaves(&out);
    let bodies: Vec<ExprId> = out.constraints.iter().map(|c| c.body).collect();
    let mut occ = LeafOccurrences::build(&out.arena, &bodies, &leaves);
    // The objective is static too: one walk, not one per candidate.
    let in_objective = LeafOccurrences::build(&out.arena, &[out.objective], &leaves);
    let mut queue = CandidateQueue::new(leaves.len());
    // One interval per block, valid for every element (C-31). Element 0's bounds,
    // read here before, dropped `s == z[1]` with `s` in [0, 1] when `z[0]` lay in
    // [0, 0.5] and `z[1]` in [0, 10], and a block with no elements panicked.
    let mut var_bounds: Vec<Interval> = out.variables.iter().map(seed_block_interval).collect();

    // Iterate to a fixed point — dropping a constraint may expose another
    // newly-singleton variable. Each outer iteration takes the FIRST acceptable
    // leaf in arena order, as the literal rescan did (see `leaf_occurrence`).
    // Equivalence precondition: a leaf's verdict depends only on its live count,
    // the objective, its one constraint's body and the bounds, and this pass
    // changes none of the last three.
    'outer: loop {
        if let Some(dl) = deadline {
            if crate::clock::past(dl) {
                break;
            }
        }
        stats.candidates_examined += leaves.len();

        let mut victim_ci: Option<usize> = None;
        while let Some(p) = queue.pop_first() {
            if let Some(dl) = deadline {
                if crate::clock::past(dl) {
                    break 'outer;
                }
            }
            let (vblock, leaf) = leaves[p];
            // Skip variables already pinned (lb == ub).
            let lb = out.variables[vblock].lb[0];
            let ub = out.variables[vblock].ub[0];
            if lb == ub {
                continue;
            }

            // Variable must not appear in the objective.
            if in_objective.occurs_in(p, 0) {
                continue;
            }

            // Variable must appear in exactly one constraint body.
            if occ.live_count(p) != 1 {
                continue;
            }
            let ci = occ.sole_constraint(p);
            if out.constraints[ci].sense != ConstraintSense::Eq {
                continue;
            }

            // The body must be polynomial. v must appear as exactly
            // one linear monomial.
            let body = out.constraints[ci].body;
            let poly = match try_polynomial(&out.arena, body) {
                Some(p) => p,
                None => continue,
            };

            let mut coeff = 0.0;
            let mut leaf_count = 0usize;
            let mut bad_leaf_term = false;
            for m in &poly.monomials {
                let touches_leaf = m.factors.iter().any(|(fid, _)| *fid == leaf);
                if touches_leaf {
                    if m.factors.len() == 1 && m.factors[0].1 == 1 {
                        coeff += m.coeff;
                        leaf_count += 1;
                    } else {
                        bad_leaf_term = true;
                        break;
                    }
                }
            }
            // The range test below divides by `coeff`; a noise coefficient makes
            // its round-off the verdict (#2362 sweep).
            if bad_leaf_term || leaf_count == 0 || coeff.abs() <= SMALL_MATRIX_VALUE {
                continue;
            }

            // Interval safety check: the derived range of v under the
            // current bounds of the *other* variables must fit inside
            // [v.lb, v.ub].
            //
            // Compute interval of (body - coeff·v) by interval-evaluating
            // the entire body with v's bounds set to [0, 0]. The result
            // is the interval of g(others) + const, since v contributes
            // 0 when its interval is [0,0].
            let saved = var_bounds[vblock];
            var_bounds[vblock] = Interval::point(0.0);
            let node_bounds = forward_propagate(&out.arena, body, &var_bounds);
            var_bounds[vblock] = saved;
            let g_iv = node_bounds[body.0];
            if !g_iv.lo.is_finite() || !g_iv.hi.is_finite() {
                continue;
            }
            let rhs = out.constraints[ci].rhs;
            let (dlo, dhi) = if coeff > 0.0 {
                ((rhs - g_iv.hi) / coeff, (rhs - g_iv.lo) / coeff)
            } else {
                ((rhs - g_iv.lo) / coeff, (rhs - g_iv.hi) / coeff)
            };
            // Require derived range to lie inside v's box (with tol).
            let tol = 1e-9_f64.max(1e-9 * (1.0 + ub.abs() + lb.abs()));
            if dlo + tol < lb || dhi - tol > ub {
                continue;
            }

            victim_ci = Some(ci);
            break;
        }

        match victim_ci {
            Some(ci) => {
                // Recorded as the literal pass did: the row's position among the
                // rows still present at the moment it is dropped.
                let shifted = (0..ci).filter(|&k| !occ.is_removed(k)).count();
                stats.removed_constraint_indices.push(shifted);
                occ.remove(ci, &mut queue);
                stats.constraints_removed += 1;
                stats.variables_freed += 1;
            }
            None => break,
        }
    }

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

fn scalar_continuous_var_leaves(model: &ModelRepr) -> Vec<(usize, ExprId)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for nid in 0..model.arena.len() {
        if let ExprNode::Variable { index, size, .. } = model.arena.get(ExprId(nid)) {
            if *size != 1 {
                continue;
            }
            if !seen.insert(*index) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{
        BinOp, ConstraintRepr, ExprArena, ExprNode, IndexSpec, MathFunc, ModelRepr, ObjectiveSense,
        VarInfo,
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

    /// `s - z[1] == 0` with `s` only here, `z[0]` in [0, 0.5] and `z[1]` in [0, hi1].
    fn indexed_definition(hi1: f64) -> ModelRepr {
        let mut arena = ExprArena::new();
        let s = scalar_var(&mut arena, "s", 0);
        let z = arena.add(ExprNode::Variable {
            name: "z".to_string(),
            index: 1,
            size: 2,
            shape: vec![2],
        });
        let z1 = arena.add(ExprNode::Index {
            base: z,
            index: IndexSpec::Scalar(1),
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: s,
            right: z1,
        });
        let mut zinfo = vinfo("z", 0.0, 0.5);
        zinfo.offset = 1;
        zinfo.size = 2;
        zinfo.shape = vec![2];
        zinfo.lb = vec![0.0, 0.0];
        zinfo.ub = vec![0.5, hi1];
        ModelRepr {
            arena,
            objective: z1,
            objective_sense: ObjectiveSense::Maximize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![vinfo("s", 0.0, 1.0), zinfo],
            n_vars: 3,
        }
    }

    #[test]
    fn the_range_test_covers_every_element_of_an_array_block() {
        // The row is what keeps `z[1]` below 1, so it must stay.
        let (_, stats) = factorable_eliminate(&indexed_definition(10.0));
        assert_eq!(stats.constraints_removed, 0);
        // With `z[1]` in [0, 1] the row binds nothing and is still dropped.
        let (_, stats) = factorable_eliminate(&indexed_definition(1.0));
        assert_eq!(stats.constraints_removed, 1);
    }

    #[test]
    fn a_block_with_no_elements_is_accepted() {
        let mut m = indexed_definition(1.0);
        let mut empty = vinfo("e", 0.0, 0.0);
        empty.offset = 3;
        empty.size = 0;
        empty.shape = vec![0];
        empty.lb = vec![];
        empty.ub = vec![];
        m.variables.push(empty);
        let (_, stats) = factorable_eliminate(&m);
        assert_eq!(stats.constraints_removed, 1);
    }

    /// #2362 sweep. `c v - x y == 0` with `v` only here: the drop is valid iff the
    /// derived range `x y / c` fits `v`'s box, a test whose round-off is divided by
    /// `c`. A noise `c` is declined (HiGHS reads the row as `- x y == 0`, which does
    /// not define `v` at all); a real `c` is still dropped.
    #[test]
    fn never_drops_through_a_noise_coefficient() {
        let mut checked = 0;
        for c in [1e-12, -1e-10, 1e-3] {
            let mut arena = ExprArena::new();
            let v = scalar_var(&mut arena, "v", 0);
            let x = scalar_var(&mut arena, "x", 1);
            let y = scalar_var(&mut arena, "y", 2);
            let cn = arena.add(ExprNode::Constant(c));
            let cv = arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: cn,
                right: v,
            });
            let xy = arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: x,
                right: y,
            });
            let neg_xy = arena.add(ExprNode::UnaryOp {
                op: crate::expr::UnOp::Neg,
                operand: xy,
            });
            let body = arena.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: cv,
                right: neg_xy,
            });
            let obj = arena.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: x,
                right: y,
            });
            let model = ModelRepr {
                arena,
                objective: obj,
                objective_sense: ObjectiveSense::Minimize,
                constraints: vec![ConstraintRepr {
                    body,
                    sense: ConstraintSense::Eq,
                    rhs: 0.0,
                    name: None,
                }],
                variables: vec![
                    vinfo("v", -1e13, 1e13),
                    vinfo("x", 0.0, 2.0),
                    vinfo("y", 0.0, 3.0),
                ],
                n_vars: 3,
            };
            let (out, stats) = factorable_eliminate(&model);
            let noise = c.abs() <= SMALL_MATRIX_VALUE;
            assert_eq!(stats.constraints_removed, usize::from(!noise), "c={c}");
            assert_eq!(out.constraints.len(), usize::from(noise), "c={c}");
            checked += 1;
        }
        assert_eq!(checked, 3);
    }

    #[test]
    fn drops_equation_with_nonlinear_other_term() {
        // v - x*y == 0 ; x ∈ [0, 2], y ∈ [0, 3] ⇒ derived v ∈ [0, 6] ⊆ [-100, 100].
        // v appears only here, not in the objective.
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let y = scalar_var(&mut arena, "y", 2);
        let xy = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: y,
        });
        let neg_xy = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: xy,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg_xy,
        });
        // Objective: minimize x+y (does not reference v)
        let obj = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: y,
        });
        let model = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![
                vinfo("v", -100.0, 100.0),
                vinfo("x", 0.0, 2.0),
                vinfo("y", 0.0, 3.0),
            ],
            n_vars: 3,
        };
        let (out, stats) = factorable_eliminate(&model);
        assert_eq!(stats.constraints_removed, 1);
        assert_eq!(stats.variables_freed, 1);
        assert_eq!(out.constraints.len(), 0);
        assert_eq!(stats.removed_constraint_indices, vec![0]);
    }

    #[test]
    fn honors_past_deadline() {
        // Same eliminable model as `drops_equation_with_nonlinear_other_term`,
        // but with a deadline already in the past. The fixed-point loop re-scans
        // every candidate against every constraint, so on a large model a single
        // pass overruns the orchestrator's between-passes time check; it must poll
        // the deadline and bail. Bailing performs *fewer* sound eliminations, so
        // the returned model keeps the (still-valid) constraint.
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let y = scalar_var(&mut arena, "y", 2);
        let xy = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: y,
        });
        let neg_xy = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: xy,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg_xy,
        });
        let obj = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: y,
        });
        let model = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![
                vinfo("v", -100.0, 100.0),
                vinfo("x", 0.0, 2.0),
                vinfo("y", 0.0, 3.0),
            ],
            n_vars: 3,
        };

        // No deadline: the equation is eliminated (control).
        let (_out, stats) = factorable_eliminate_until(&model, None);
        assert_eq!(stats.constraints_removed, 1);

        // Deadline already passed: bail before any elimination; model unchanged.
        let past = std::time::Instant::now();
        let (out, stats) = factorable_eliminate_until(&model, Some(past));
        assert_eq!(stats.constraints_removed, 0);
        assert_eq!(out.constraints.len(), 1);
    }

    #[test]
    fn skips_when_v_in_objective() {
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let neg_x = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg_x,
        });
        let model = ModelRepr {
            arena,
            objective: v,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![vinfo("v", -10.0, 10.0), vinfo("x", 0.0, 1.0)],
            n_vars: 2,
        };
        let (_out, stats) = factorable_eliminate(&model);
        assert_eq!(stats.constraints_removed, 0);
    }

    #[test]
    fn skips_when_derived_range_violates_bounds() {
        // v - 10*x == 0 with x ∈ [0,2] ⇒ derived v ∈ [0, 20], but v ∈ [0, 5].
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let ten = arena.add(ExprNode::Constant(10.0));
        let ten_x = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: ten,
            right: x,
        });
        let neg = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: ten_x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg,
        });
        // Objective references only x.
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![vinfo("v", 0.0, 5.0), vinfo("x", 0.0, 2.0)],
            n_vars: 2,
        };
        let (_out, stats) = factorable_eliminate(&model);
        assert_eq!(stats.constraints_removed, 0);
    }

    #[test]
    fn skips_inequality() {
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let neg_x = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg_x,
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
            variables: vec![vinfo("v", -10.0, 10.0), vinfo("x", 0.0, 1.0)],
            n_vars: 2,
        };
        let (_out, stats) = factorable_eliminate(&model);
        assert_eq!(stats.constraints_removed, 0);
    }

    #[test]
    fn skips_when_v_in_two_constraints() {
        // v appears in two constraints — out of scope.
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let neg_x = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: x,
        });
        let eq_body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg_x,
        });
        let le_body = v;
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body: eq_body,
                    sense: ConstraintSense::Eq,
                    rhs: 0.0,
                    name: None,
                },
                ConstraintRepr {
                    body: le_body,
                    sense: ConstraintSense::Le,
                    rhs: 5.0,
                    name: None,
                },
            ],
            variables: vec![vinfo("v", -10.0, 10.0), vinfo("x", 0.0, 1.0)],
            n_vars: 2,
        };
        let (_out, stats) = factorable_eliminate(&model);
        assert_eq!(stats.constraints_removed, 0);
    }

    #[test]
    fn handles_transcendental_other_term() {
        // v - exp(x) == 0 ; x ∈ [0, 1] ⇒ derived v ∈ [1, e] ⊂ [-10, 10].
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let exp_x = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![x],
        });
        let neg = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: exp_x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![vinfo("v", -10.0, 10.0), vinfo("x", 0.0, 1.0)],
            n_vars: 2,
        };
        let (out, stats) = factorable_eliminate(&model);
        // Note: `try_polynomial` likely refuses to handle exp, so this
        // should abstain — but if exp gets folded into the polynomial
        // tail somehow it should still pass the safety check. Either
        // outcome is acceptable; just verify no incorrect reductions.
        if stats.constraints_removed > 0 {
            assert_eq!(stats.constraints_removed, 1);
            assert_eq!(out.constraints.len(), 0);
        } else {
            assert_eq!(out.constraints.len(), 1);
        }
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
    ) -> (ModelRepr, FactorableElimStats) {
        let mut out = model.clone();
        let mut stats = FactorableElimStats::default();

        // Iterate to a fixed point — dropping a constraint may expose
        // another newly-singleton variable.
        loop {
            if let Some(dl) = deadline {
                if crate::clock::past(dl) {
                    break;
                }
            }
            let removed_before = stats.constraints_removed;
            let leaves = scalar_continuous_var_leaves(&out);
            stats.candidates_examined += leaves.len();

            let mut victim_ci: Option<usize> = None;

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

                // Variable must not appear in the objective.
                if expr_contains_leaf(&out.arena, out.objective, *leaf) {
                    continue;
                }

                // Variable must appear in exactly one constraint body.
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

                // The body must be polynomial. v must appear as exactly
                // one linear monomial.
                let body = out.constraints[ci].body;
                let poly = match try_polynomial(&out.arena, body) {
                    Some(p) => p,
                    None => continue,
                };

                let mut coeff = 0.0;
                let mut leaf_count = 0usize;
                let mut bad_leaf_term = false;
                for m in &poly.monomials {
                    let touches_leaf = m.factors.iter().any(|(fid, _)| *fid == *leaf);
                    if touches_leaf {
                        if m.factors.len() == 1 && m.factors[0].1 == 1 {
                            coeff += m.coeff;
                            leaf_count += 1;
                        } else {
                            bad_leaf_term = true;
                            break;
                        }
                    }
                }
                // The range test below divides by `coeff`; a noise coefficient makes
                // its round-off the verdict (#2362 sweep).
                if bad_leaf_term || leaf_count == 0 || coeff.abs() <= SMALL_MATRIX_VALUE {
                    continue;
                }

                // Interval safety check: the derived range of v under the
                // current bounds of the *other* variables must fit inside
                // [v.lb, v.ub].
                //
                // Compute interval of (body - coeff·v) by interval-evaluating
                // the entire body with v's bounds set to [0, 0]. The result
                // is the interval of g(others) + const, since v contributes
                // 0 when its interval is [0,0].
                let mut var_bounds: Vec<Interval> =
                    out.variables.iter().map(seed_block_interval).collect();
                let saved = var_bounds[*vblock];
                var_bounds[*vblock] = Interval::point(0.0);
                let node_bounds = forward_propagate(&out.arena, body, &var_bounds);
                var_bounds[*vblock] = saved;
                let g_iv = node_bounds[body.0];
                if !g_iv.lo.is_finite() || !g_iv.hi.is_finite() {
                    continue;
                }
                let rhs = out.constraints[ci].rhs;
                let (dlo, dhi) = if coeff > 0.0 {
                    ((rhs - g_iv.hi) / coeff, (rhs - g_iv.lo) / coeff)
                } else {
                    ((rhs - g_iv.lo) / coeff, (rhs - g_iv.hi) / coeff)
                };
                // Require derived range to lie inside v's box (with tol).
                let tol = 1e-9_f64.max(1e-9 * (1.0 + ub.abs() + lb.abs()));
                if dlo + tol < lb || dhi - tol > ub {
                    continue;
                }

                victim_ci = Some(ci);
                break;
            }

            match victim_ci {
                Some(ci) => {
                    stats.removed_constraint_indices.push(ci);
                    out.constraints.remove(ci);
                    stats.constraints_removed += 1;
                    stats.variables_freed += 1;
                }
                None => break,
            }

            if stats.constraints_removed == removed_before {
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
            let (got, got_s) = factorable_eliminate_until(&model, None);
            assert_eq!(fingerprint(&got), fingerprint(&want), "seed {seed}: model");
            assert_eq!(
                got_s.constraints_removed, want_s.constraints_removed,
                "seed {seed}"
            );
            assert_eq!(
                got_s.constraints_removed, want_s.constraints_removed,
                "seed {seed}"
            );
            assert_eq!(
                got_s.candidates_examined, want_s.candidates_examined,
                "seed {seed}"
            );
            assert_eq!(
                got_s.removed_constraint_indices, want_s.removed_constraint_indices,
                "seed {seed}: removed indices"
            );
            assert_eq!(got_s.variables_freed, want_s.variables_freed, "seed {seed}");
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
