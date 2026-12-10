//! Adapter shims wrapping each existing presolve kernel as a
//! [`PresolvePass`].
//!
//! The kernels live in `fbbt.rs`, `simplify.rs`, `probing.rs`,
//! `eliminate.rs`, and `polynomial.rs`. They retain their original
//! function signatures and tests; this module adds thin adapter structs
//! that conform to the orchestrator's [`PresolvePass`] trait.
//!
//! # OBBT
//!
//! `obbt.rs` is intentionally not wrapped here. OBBT requires an LP
//! solver, which lives on the Python side; integration via the A3
//! Rust↔Python handshake is deferred to phase P3 of the roadmap.
//!
//! # Determinism
//!
//! Every wrapper is a pure function of `(model, bounds)`; no RNG,
//! no unsorted-iteration sources. See `tests/presolve_determinism.rs`.

use super::aggregate::aggregate_variables_until;
use super::cliques::extract_cliques;
use super::coefficient_strengthening::coefficient_strengthening;
use super::delta::{count_tightened, Implication as DeltaImpl, PresolveDelta, VarAggregation};
use super::duality::{reduced_cost_fixing, ReducedCostInfo};
use super::eliminate::eliminate_variables_until;
use super::factorable_elim::factorable_eliminate_until;
use super::fbbt::{fbbt_with_cutoff_until, Interval};
use super::fbbt_fp::{fbbt_fixed_point, FbbtFpOptions};
use super::implied_bounds::propagate_implied_bounds;
use super::pass::{PassCategory, PresolveContext, PresolvePass};
use super::polynomial::reformulate_polynomial;
use super::probing::probe_binary_vars_limited;
use super::reduction_constraints::detect_reduction_constraints;
use super::redundancy::detect_row_redundancy;
use super::scaling::compute_equilibration;
use super::simplify::simplify_until;

// ─────────────────────────────────────────────────────────────────
// FBBT
// ─────────────────────────────────────────────────────────────────

/// Adapter for `fbbt::fbbt_with_cutoff`.
#[derive(Debug, Clone)]
pub struct FbbtPass {
    /// Maximum forward/backward sweeps inside the FBBT kernel.
    pub max_iter: usize,
    /// Convergence tolerance for the FBBT inner loop.
    pub tol: f64,
    /// Optional incumbent objective bound for cutoff propagation.
    pub incumbent_bound: Option<f64>,
}

impl Default for FbbtPass {
    fn default() -> Self {
        Self {
            max_iter: 20,
            tol: 1e-8,
            incumbent_bound: None,
        }
    }
}

impl PresolvePass for FbbtPass {
    fn name(&self) -> &'static str {
        "fbbt"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let before = ctx.bounds.clone();
        // `_until`: `max_iter` full sweeps over every constraint, with the
        // orchestrator's budget checked only between passes, made this pass overrun a
        // 7.5 s budget by >12x on watercontamination0202 (#863). FBBT is anytime, so
        // bailing yields a valid looser box.
        let new_bounds = fbbt_with_cutoff_until(
            &ctx.model,
            self.max_iter,
            self.tol,
            self.incumbent_bound,
            ctx.deadline,
        );
        // Intersect with the orchestrator's running bounds — the kernel
        // ignores the caller's current state and re-derives from the
        // model's declared bounds, so we have to fold in any prior
        // tightening.
        let mut after = ctx.bounds.clone();
        let n = after.len().min(new_bounds.len());
        for i in 0..n {
            after[i] = after[i].intersect(&new_bounds[i]);
        }
        ctx.bounds = after.clone();

        let mut delta = PresolveDelta::empty("fbbt", ctx.iter);
        delta.bounds_tightened = count_tightened(&before, &ctx.bounds);
        delta.var_bounds_after = Some(ctx.bounds.clone());
        delta.work_units = self.max_iter as u64;
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Simplify
// ─────────────────────────────────────────────────────────────────

/// Adapter for `simplify::simplify`.
#[derive(Debug, Default, Clone)]
pub struct SimplifyPass;

impl PresolvePass for SimplifyPass {
    fn name(&self) -> &'static str {
        "simplify"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let before = ctx.bounds.clone();
        // `_until`: the big-M and redundancy scans run a forward_propagate per
        // constraint, and the orchestrator's budget is checked only between passes.
        // >90 s against a 7.5 s budget on watercontamination0202 (#863). Bailing
        // records fewer strengthenings / removals, never wrong ones.
        let result = simplify_until(&ctx.model, &mut ctx.bounds, ctx.deadline);
        let mut delta = PresolveDelta::empty("simplify", ctx.iter);
        delta.bounds_tightened = count_tightened(&before, &ctx.bounds);
        delta.var_bounds_after = Some(ctx.bounds.clone());
        // #1053: DETECTED, not removed. This pass is `BoundsOnly` and
        // holds `&ctx.model` — it cannot drop a row. Stamping these into
        // `delta.constraints_removed` made `made_progress()` true on
        // every sweep forever, since the rows stay in the model and are
        // re-detected identically next time.
        delta.structure.redundant_constraints = result.redundant_constraints.clone();
        delta.work_units = (result.bigm_tightened
            + result.integer_bounds_tightened
            + result.constraints_removed) as u64;
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Probing
// ─────────────────────────────────────────────────────────────────

/// Adapter for `probing::probe_binary_vars`.
///
/// `max_useless` is the #2507 work limit, `DISCOPT_PROBE_MAX_USELESS` (see
/// [`probe_max_useless_from_env`]); `0` probes every binary each sweep, the
/// historical behaviour. With a limit, a sweep that stops early is resumed by the
/// next sweep at the candidate after the last one probed (SCIP's `startidx`),
/// so the binaries past the stop are not starved by re-probing the same prefix.
#[derive(Debug, Clone)]
pub struct ProbingPass {
    /// Consecutive useless probes after which a sweep stops; `0` for no limit.
    pub max_useless: usize,
    next_start: usize,
}

impl Default for ProbingPass {
    fn default() -> Self {
        Self::with_max_useless(probe_max_useless_from_env())
    }
}

impl ProbingPass {
    /// A probing pass with an explicit work limit, independent of the environment.
    pub fn with_max_useless(max_useless: usize) -> Self {
        Self {
            max_useless,
            next_start: 0,
        }
    }
}

/// `DISCOPT_PROBE_MAX_USELESS` (#2507): consecutive probes without a fixing or a
/// bound tightening after which a probing sweep stops. Unset, empty or `0` means
/// no limit (default while the flag is measured; see the #2507 PR for its panel).
/// A value that is not a non-negative integer is refused loudly rather than read
/// as "off".
pub fn probe_max_useless_from_env() -> usize {
    match std::env::var("DISCOPT_PROBE_MAX_USELESS") {
        Err(_) => 0,
        Ok(v) if v.trim().is_empty() => 0,
        Ok(v) => v.trim().parse::<usize>().unwrap_or_else(|_| {
            panic!("DISCOPT_PROBE_MAX_USELESS must be a non-negative integer, got {v:?}")
        }),
    }
}

impl PresolvePass for ProbingPass {
    fn name(&self) -> &'static str {
        "probing"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let before = ctx.bounds.clone();
        let result = probe_binary_vars_limited(
            &ctx.model,
            &ctx.bounds,
            ctx.deadline,
            self.max_useless,
            self.next_start,
        );
        let st = result.stats;
        self.next_start = if st.stopped_by_useless {
            (st.start + st.probed) as usize
        } else {
            0
        };
        // probing returns full tightened-bounds vector; intersect with
        // existing.
        let n = ctx.bounds.len().min(result.tightened_bounds.len());
        for i in 0..n {
            ctx.bounds[i] = ctx.bounds[i].intersect(&result.tightened_bounds[i]);
        }
        // Also pin any fixed vars.
        for &(idx, val) in &result.fixed_vars {
            if idx < ctx.bounds.len() {
                // Intersect, never overwrite: a fixing outside the box must surface
                // as an empty interval, not replace the box (#2469 review).
                ctx.bounds[idx] = ctx.bounds[idx].intersect(&Interval::point(val));
            }
        }

        let mut delta = PresolveDelta::empty("probing", ctx.iter);
        delta.bounds_tightened = count_tightened(&before, &ctx.bounds);
        delta.var_bounds_after = Some(ctx.bounds.clone());
        delta.vars_fixed = result.fixed_vars.clone();
        delta.structure.implications = result
            .implications
            .iter()
            .map(|imp| DeltaImpl {
                binary_var: imp.binary_var,
                binary_val: imp.binary_val,
                implied_var: imp.implied_var,
                implied_lo: imp.implied_bound.lo,
                implied_hi: imp.implied_bound.hi,
            })
            .collect();
        delta.work_units = result.implications.len() as u64;
        delta.probe_stats = Some(result.stats);
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Eliminate (M10 — variable elimination via singleton equality)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `eliminate::eliminate_variables`.
#[derive(Debug, Default, Clone)]
pub struct EliminatePass;

impl PresolvePass for EliminatePass {
    fn name(&self) -> &'static str {
        "eliminate"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let n_constr_before = ctx.model.constraints.len();
        // `_until`, not the deadline-less form: the orchestrator only checks its time
        // budget BETWEEN passes, and this pass's fixed-point loop fixes one variable
        // per outer iteration while re-scanning every candidate against every
        // constraint. On watercontamination0202 it ran >90 s against a 7.5 s budget
        // (#863). Bailing early performs fewer sound eliminations, never wrong ones.
        let (new_model, stats) = eliminate_variables_until(&ctx.model, ctx.deadline);
        let n_constr_after = new_model.constraints.len();
        ctx.model = new_model;
        // resync_bounds_after_rewrite is called by the orchestrator.

        let mut delta = PresolveDelta::empty("eliminate", ctx.iter);
        // We don't have per-index removal lists from the kernel; record
        // the count using a synthetic "removed" range. For diagnostics
        // only — downstream code uses counts, not specific indices.
        if stats.constraints_removed > 0 {
            delta.constraints_removed = (n_constr_after..n_constr_before).collect::<Vec<usize>>();
        }
        // vars_fixed: the kernel pins lb=ub but doesn't list which.
        // We don't reconstruct it here; the count is implied by
        // stats.variables_fixed. Leave list empty to avoid lying.
        delta.work_units = stats.candidates_examined as u64;
        // Use the count directly — the empty `vars_fixed` would not
        // signal progress otherwise.
        if stats.variables_fixed > 0 {
            delta.bounds_tightened = (stats.variables_fixed * 2) as u32;
        }
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Aggregate (C1 — variable aggregation / affine substitution)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `aggregate::aggregate_variables` (C1 of the roadmap).
///
/// Removes a continuous scalar variable when it appears in exactly one
/// constraint — an equality of the form `c_x · x + c_y · y + c0 == rhs` —
/// and nowhere else. The variable's block is dropped, the equality is
/// dropped, and the surviving variable's bounds are tightened from the
/// implied interval. Each successful aggregation is recorded in
/// `delta.vars_aggregated` for downstream post-solve recovery.
#[derive(Debug, Default, Clone)]
pub struct AggregatePass;

impl PresolvePass for AggregatePass {
    fn name(&self) -> &'static str {
        "aggregate"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let n_constr_before = ctx.model.constraints.len();
        let n_vars_before = ctx.model.variables.len();
        // `_until`: same reason as EliminatePass -- the orchestrator's time check is
        // between passes only, and this fixed-point loop rescans every constraint per
        // aggregation. >90 s against a 7.5 s budget on watercontamination0202 (#863).
        let (new_model, stats) = aggregate_variables_until(&ctx.model, ctx.deadline);
        let n_constr_after = new_model.constraints.len();
        let n_vars_after = new_model.variables.len();
        ctx.model = new_model;

        let mut delta = PresolveDelta::empty("aggregate", ctx.iter);
        delta.work_units = stats.candidates_examined as u64;
        if stats.variables_aggregated > 0 {
            delta.constraints_removed = (n_constr_after..n_constr_before).collect::<Vec<usize>>();
            // Use bounds_tightened to expose progress to the
            // orchestrator's `made_progress()` check, since dropping a
            // variable block also tightens (in fact, replaces) bounds
            // for the surviving variable.
            delta.bounds_tightened = (n_vars_before.saturating_sub(n_vars_after)) as u32;
            for r in &stats.aggregations {
                delta.vars_aggregated.push(VarAggregation {
                    target: r.eliminated_block,
                    sources: vec![r.source_block],
                    coeffs: vec![r.coeff],
                    constant: r.offset,
                });
            }
        }
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Redundancy (C3 — parallel-row / duplicate constraint detection)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `redundancy::detect_row_redundancy` (C3 of the roadmap).
///
/// Drops constraints whose linear part is a positive scalar multiple
/// of another constraint with a looser RHS, or duplicates of an
/// equality. Pure structural redundancy: independent of variable
/// bounds (the bound-driven case is `simplify`'s job).
#[derive(Debug, Default, Clone)]
pub struct RedundancyPass;

impl PresolvePass for RedundancyPass {
    fn name(&self) -> &'static str {
        "redundancy"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let (new_model, stats) = detect_row_redundancy(&ctx.model);
        ctx.model = new_model;

        let mut delta = PresolveDelta::empty("redundancy", ctx.iter);
        delta.constraints_removed = stats.removed_indices.clone();
        delta.work_units = stats.pairs_examined as u64;
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Equilibration scaling (E1 — Curtis–Reid row/col scale factors)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `scaling::compute_equilibration` (E1 of the roadmap).
///
/// Computes Curtis–Reid geometric-mean scale factors for the linear
/// part of the model and exposes them on the delta (`row_scales`,
/// `col_scales`). The pass does not modify the model or bounds — it
/// only emits the numbers, so its delta does NOT count as progress
/// for the orchestrator's fixed-point check. Downstream LP/NLP
/// solvers consume the factors from the delta log.
#[derive(Debug, Default, Clone)]
pub struct ScalingPass;

impl PresolvePass for ScalingPass {
    fn name(&self) -> &'static str {
        "scaling"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let (factors, stats) = compute_equilibration(&ctx.model);
        let mut delta = PresolveDelta::empty("scaling", ctx.iter);
        delta.row_scales = Some(factors.row_scales);
        delta.col_scales = Some(factors.col_scales);
        // `compute_equilibration` has always returned these two, and this
        // adapter used to keep only `linear_rows_sampled`, dropping both
        // dynamic ranges here — the one place they could have left the pass.
        // They are the "is this model badly scaled?" numbers a user actually
        // wants, so carry them on the delta beside the factors.
        delta.worst_row_dynamic_range = Some(stats.worst_row_dynamic_range);
        delta.worst_col_dynamic_range = Some(stats.worst_col_dynamic_range);
        delta.work_units = stats.linear_rows_sampled as u64;
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Watch-list FBBT (B4 — fixed-point bound propagation)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `fbbt_fp::fbbt_fixed_point` (B4 of the roadmap).
///
/// Runs forward/backward bound propagation as a constraint work-queue,
/// re-queuing only constraints that share a freshly-tightened
/// variable. Terminates at the true fixed point on monotone-DAG
/// instances and on the linear subset; the outer cap covers
/// pathological non-monotone cycles.
#[derive(Debug, Clone)]
pub struct FbbtFixedPointPass {
    /// Convergence tolerance — bound changes below this don't requeue.
    pub tol: f64,
    /// Hard cap on constraint visits (0 ⇒ derive from model size).
    pub max_visits: usize,
}

impl Default for FbbtFixedPointPass {
    fn default() -> Self {
        Self {
            tol: 1e-9,
            max_visits: 0,
        }
    }
}

impl PresolvePass for FbbtFixedPointPass {
    fn name(&self) -> &'static str {
        "fbbt_fixed_point"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let before = ctx.bounds.clone();
        let stats = fbbt_fixed_point(
            &ctx.model,
            &mut ctx.bounds,
            FbbtFpOptions {
                tol: self.tol,
                max_visits: self.max_visits,
            },
        );

        let mut delta = PresolveDelta::empty("fbbt_fixed_point", ctx.iter);
        delta.bounds_tightened = count_tightened(&before, &ctx.bounds);
        delta.var_bounds_after = Some(ctx.bounds.clone());
        delta.work_units = stats.constraint_visits as u64;
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Implied-bound propagation (B1 — linear-row activity tightening)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `implied_bounds::propagate_implied_bounds` (B1 of the
/// roadmap).
///
/// Sweeps every linear constraint once and tightens `ctx.bounds` from
/// the row activity. Complements `FbbtPass` by being a pure linear
/// pass with no DAG traversal — typically faster on the linear
/// subset of a model.
#[derive(Debug, Default, Clone)]
pub struct ImpliedBoundsPass;

impl PresolvePass for ImpliedBoundsPass {
    fn name(&self) -> &'static str {
        "implied_bounds"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let before = ctx.bounds.clone();
        let stats = propagate_implied_bounds(&ctx.model, &mut ctx.bounds);

        let mut delta = PresolveDelta::empty("implied_bounds", ctx.iter);
        delta.bounds_tightened = count_tightened(&before, &ctx.bounds);
        delta.var_bounds_after = Some(ctx.bounds.clone());
        delta.work_units = stats.linear_rows_examined as u64;
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Implied-clique extraction (F2 — pairwise binary conflicts)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `cliques::extract_cliques` (F2 of the roadmap).
///
/// Detects pairs of binary variables that cannot simultaneously be 1
/// under some linear constraint. Edges land in
/// `delta.structure.cliques`. Diagnostic only — never modifies the
/// model or bounds, so the delta does NOT count as progress for the
/// orchestrator's fixed-point check (otherwise the orchestrator would
/// loop forever as long as conflict edges exist).
#[derive(Debug, Default, Clone)]
pub struct CliquePass;

impl PresolvePass for CliquePass {
    fn name(&self) -> &'static str {
        "cliques"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let (set, stats) = extract_cliques(&ctx.model);
        let mut delta = PresolveDelta::empty("cliques", ctx.iter);
        delta.structure.cliques = set.edges;
        delta.work_units = stats.linear_rows_scanned as u64;
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Reduced-cost fixing (E2 — domain reduction via LP duality)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `duality::reduced_cost_fixing` (E2 of the roadmap).
///
/// Holds the LP-duality information (`lp_value`, `cutoff`,
/// `reduced_costs`) needed to apply reduced-cost fixing. The orchestrator
/// runs this pass after the relaxation has been solved upstream; the
/// pass adapter is constructed with the LP info already populated.
///
/// When `info` is `None` the pass is a no-op — the LP info has not been
/// supplied. This lets the pass be present in a default pipeline before
/// the A3 Rust↔Python handshake (P3) is wired through.
#[derive(Debug, Clone, Default)]
pub struct ReducedCostFixingPass {
    /// LP / NLP relaxation info. `None` ⇒ no-op.
    pub info: Option<ReducedCostInfo>,
}

impl PresolvePass for ReducedCostFixingPass {
    fn name(&self) -> &'static str {
        "reduced_cost_fixing"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let mut delta = PresolveDelta::empty("reduced_cost_fixing", ctx.iter);
        let info = match &self.info {
            Some(i) => i,
            None => return delta,
        };
        let before = ctx.bounds.clone();
        let stats = reduced_cost_fixing(&ctx.model, &mut ctx.bounds, info);
        delta.bounds_tightened = count_tightened(&before, &ctx.bounds);
        delta.var_bounds_after = Some(ctx.bounds.clone());
        delta.vars_fixed = stats.vars_fixed;
        delta.work_units = stats.blocks_examined as u64;
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Polynomial reformulation (M4 + M5)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `polynomial::reformulate_polynomial`.
#[derive(Debug, Default, Clone)]
pub struct PolynomialReformPass;

impl PresolvePass for PolynomialReformPass {
    fn name(&self) -> &'static str {
        "polynomial_reform"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let n_constr_before = ctx.model.constraints.len();
        let (new_model, stats) = reformulate_polynomial(&ctx.model);
        let n_constr_after = new_model.constraints.len();
        ctx.model = new_model;

        let mut delta = PresolveDelta::empty("polynomial_reform", ctx.iter);
        delta.aux_vars_introduced = stats.aux_variables_introduced as u32;
        delta.aux_constraints_introduced = (n_constr_after.saturating_sub(n_constr_before)) as u32;
        // Constraints "rewritten" — we know the count but not specific
        // indices. Leaving the index list empty; the count is implied
        // by stats.constraints_rewritten and made_progress() picks up
        // on aux_vars_introduced or aux_constraints_introduced.
        if stats.constraints_rewritten > 0 && delta.aux_constraints_introduced == 0 {
            // Edge case: rewritten in place without adding aux constraints.
            // Mark progress via a single-entry vec to satisfy made_progress().
            delta.constraints_rewritten.push(0);
        }
        delta.work_units = (stats.constraints_rewritten + stats.constraints_skipped) as u64;
        delta.structure.reformulated_polynomial_constraints =
            (0..stats.constraints_rewritten).collect();
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Reduction-constraint detection (D3 of #53)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `reduction_constraints::detect_reduction_constraints`.
///
/// Detects sum-of-squares (or sum-of-even-powers) inequalities of the
/// form `Σ cᵢ · ∏ xⱼ^(2 kⱼ) ≤ r` with `r ≤ 0`, and tightens every
/// participating variable's bounds to `[0, 0]`. The constraint is then
/// implied by those bounds; its index is reported in
/// `delta.structure.redundant_constraints`. Surfaces structural
/// infeasibility immediately (e.g. `x² ≤ -1`).
///
/// The redundancy report is a *detection*: this pass is `BoundsOnly`,
/// nothing consumes the list to drop the row, and the row stays in the
/// model. It therefore must not count as progress — until #1053 these
/// indices went into `delta.constraints_removed`, which does.
#[derive(Debug, Default, Clone)]
pub struct ReductionConstraintsPass;

impl PresolvePass for ReductionConstraintsPass {
    fn name(&self) -> &'static str {
        "reduction_constraints"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let before = ctx.bounds.clone();
        let stats = detect_reduction_constraints(&ctx.model, &mut ctx.bounds);
        let mut delta = PresolveDelta::empty("reduction_constraints", ctx.iter);
        delta.bounds_tightened = count_tightened(&before, &ctx.bounds);
        delta.var_bounds_after = Some(ctx.bounds.clone());
        delta.vars_fixed = stats
            .vars_fixed_to_zero
            .into_iter()
            .map(|b| (b, 0.0))
            .collect();
        delta.structure.redundant_constraints = stats.constraints_made_redundant;
        delta.work_units = stats.constraints_examined as u64;
        // Infeasibility surfaces through the bounds array (the kernel
        // writes an empty Interval); the orchestrator's standard
        // is_empty() check terminates the loop with TerminationReason::
        // Infeasible.
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Coefficient strengthening (C4 — Savelsbergh row strengthening)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `coefficient_strengthening::coefficient_strengthening`
/// (C4 of the roadmap).
///
/// Tightens the coefficient of every binary variable whose
/// LP-slack-when-fixed-to-1 is smaller than its current coefficient.
/// Bound-preserving on integer corners; tightens the LP relaxation.
#[derive(Debug, Default, Clone)]
pub struct CoefficientStrengtheningPass;

impl PresolvePass for CoefficientStrengtheningPass {
    fn name(&self) -> &'static str {
        "coefficient_strengthening"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let (new_model, stats) = coefficient_strengthening(&ctx.model);
        ctx.model = new_model;

        let mut delta = PresolveDelta::empty("coefficient_strengthening", ctx.iter);
        delta.constraints_rewritten = stats.rewritten_indices.clone();
        delta.work_units = stats.rows_examined as u64;
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Factorable-expression variable elimination (C2 of issue #51)
// ─────────────────────────────────────────────────────────────────

/// Adapter for `factorable_elim::factorable_eliminate` (C2 of the
/// roadmap).
///
/// Drops equality constraints that uniquely determine a continuous
/// scalar variable that appears nowhere else in the model. Generalises
/// M10 (`EliminatePass`) to factorable right-hand sides — the
/// determining equation may contain arbitrary nonlinear terms in
/// *other* variables, so long as the candidate variable itself enters
/// only as a single linear monomial.
#[derive(Debug, Default, Clone)]
pub struct FactorableElimPass;

impl PresolvePass for FactorableElimPass {
    fn name(&self) -> &'static str {
        "factorable_elim"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let (new_model, stats) = factorable_eliminate_until(&ctx.model, ctx.deadline);
        ctx.model = new_model;

        let mut delta = PresolveDelta::empty("factorable_elim", ctx.iter);
        delta.constraints_removed = stats.removed_constraint_indices.clone();
        delta.work_units = stats.candidates_examined as u64;
        delta
    }
}

// ─────────────────────────────────────────────────────────────────
// Test-only helper: a pass that always reports progress.
// Used by the orchestrator unit tests to drive iteration-cap behaviour.
// ─────────────────────────────────────────────────────────────────

/// Test-only no-op pass that always reports progress, used to drive
/// orchestrator iteration-cap tests without depending on a real kernel.
#[cfg(test)]
#[derive(Debug, Default, Clone)]
pub struct AlwaysProgressPass;

#[cfg(test)]
impl PresolvePass for AlwaysProgressPass {
    fn name(&self) -> &'static str {
        "always_progress"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let mut delta = PresolveDelta::empty("always_progress", ctx.iter);
        // Synthesise progress without actually changing anything that
        // would affect downstream passes.
        delta.bounds_tightened = 1;
        delta
    }
}

/// Test-only pass that reports the *same* diagnostic findings on every
/// sweep while never changing the model — the shape real probing settles
/// into once bounds stop moving (#1053).
///
/// This is the regression probe for the fixed-point break: a pass like
/// this must NOT keep the orchestrator sweeping. Before #1053,
/// `made_progress()` counted `structure.implications`, so this pass ran
/// to the iteration cap forever.
#[cfg(test)]
#[derive(Debug, Default, Clone)]
pub struct DiagnosticOnlyPass;

#[cfg(test)]
impl PresolvePass for DiagnosticOnlyPass {
    fn name(&self) -> &'static str {
        "diagnostic_only"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let mut delta = PresolveDelta::empty("diagnostic_only", ctx.iter);
        // Re-derived, identical every sweep; bounds and constraints
        // untouched. Every actionable counter stays zero.
        delta.structure.implications = vec![DeltaImpl {
            binary_var: 0,
            binary_val: true,
            implied_var: 0,
            implied_lo: 0.0,
            implied_hi: 1.0,
        }];
        delta.structure.cliques = vec![(0, 1)];
        delta.structure.redundant_constraints = vec![0];
        delta
    }
}

/// Test-only pass that fixes variable 0 to its lower bound on every sweep and
/// reports the fixing every time — the shape probing had on carton9 before
/// #2469 (the same 47 fixings re-reported each sweep, zero bound changes).
/// The first sweep's fixing is real progress; every later one re-reports a
/// variable the box already fixes and must not buy another sweep.
#[cfg(test)]
#[derive(Debug, Default, Clone)]
pub struct RefixingPass;

#[cfg(test)]
impl PresolvePass for RefixingPass {
    fn name(&self) -> &'static str {
        "refixing"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let mut delta = PresolveDelta::empty("refixing", ctx.iter);
        let before = ctx.bounds.clone();
        let lo = ctx.bounds[0].lo;
        ctx.bounds[0] = Interval::point(lo);
        delta.bounds_tightened = count_tightened(&before, &ctx.bounds);
        delta.vars_fixed = vec![(0, lo)];
        delta
    }
}

/// Test-only `BoundsOnly` pass that LIES: it claims to have removed a
/// constraint it cannot have touched. Exists to prove the
/// orchestrator's #1053 contract check actually fires — a guard nobody
/// has seen trip is a guard nobody knows is wired up.
#[cfg(test)]
#[derive(Debug, Default, Clone)]
pub struct LyingBoundsOnlyPass;

#[cfg(test)]
impl PresolvePass for LyingBoundsOnlyPass {
    fn name(&self) -> &'static str {
        "lying_bounds_only"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let mut delta = PresolveDelta::empty("lying_bounds_only", ctx.iter);
        delta.constraints_removed = vec![0];
        delta
    }
}
