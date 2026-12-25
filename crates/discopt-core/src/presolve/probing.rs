//! Binary variable probing.
//!
//! For each binary variable, temporarily fix it to 0 and 1, run FBBT,
//! and use the results to detect fixings, tightened bounds, and implications.

use std::time::Instant;

use super::fbbt::{fbbt_from_until, fbbt_with_cutoff_until, Interval, FEAS_TOL};
use super::probe_worklist::{probe_worklist_enabled, PropEnd, WorklistCtx};
use crate::expr::{ModelRepr, VarType};

/// Result of probing all binary variables.
#[derive(Debug, Clone)]
pub struct ProbingResult {
    /// Variables fixed during probing: (var_index, fixed_value).
    pub fixed_vars: Vec<(usize, f64)>,
    /// Tightened variable bounds (indexed by variable index).
    pub tightened_bounds: Vec<Interval>,
    /// Discovered implications.
    pub implications: Vec<Implication>,
    /// What the pass did, for diagnostics (#2507).
    pub stats: ProbeStats,
}

/// Counts from one call of [`probe_binary_vars_until`] (#2507): where probing's
/// time goes and how much of it finds something.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProbeStats {
    /// Binaries eligible for probing.
    pub candidates: u32,
    /// Binaries actually probed (fewer than `candidates` when the deadline or an
    /// infeasible probe stopped the call).
    pub probed: u32,
    /// Probes that fixed the binary or tightened a bound.
    pub useful: u32,
    /// 1-based position, in probe order, of the last useful probe (0: none).
    pub last_useful: u32,
    /// Row visits of the worklist probe (`DISCOPT_PROBE_WORKLIST`), base
    /// propagation included; 0 when the sweep probe ran.
    pub worklist_row_visits: u64,
}

/// An implication discovered during probing.
#[derive(Debug, Clone)]
pub struct Implication {
    /// Index of the binary variable being probed.
    pub binary_var: usize,
    /// The value (false=0, true=1) that triggers the implication.
    pub binary_val: bool,
    /// The variable whose bounds are tightened.
    pub implied_var: usize,
    /// The tightened bounds for the implied variable.
    pub implied_bound: Interval,
}

/// Probe all binary variables in the model.
///
/// Uses FBBT with each binary variable fixed to 0 and 1 to discover:
/// - Variables that must be fixed (one fixing causes infeasibility).
/// - Tighter bounds from intersecting the two cases.
/// - Implications for bound tightening.
pub fn probe_binary_vars(model: &ModelRepr, var_bounds: &[Interval]) -> ProbingResult {
    probe_binary_vars_until(model, var_bounds, None)
}

/// Like [`probe_binary_vars`] but stops once `deadline` passes, returning the
/// implications gathered so far. Probing clones the model and runs FBBT per
/// binary variable, so a full pass on a large model can take minutes — far
/// past the orchestrator's *between-passes* time check. Bailing mid-loop only
/// performs *fewer* tightenings; every implication already found stays valid,
/// so the early exit is sound.
pub fn probe_binary_vars_until(
    model: &ModelRepr,
    var_bounds: &[Interval],
    deadline: Option<Instant>,
) -> ProbingResult {
    probe_binary_vars_mode(model, var_bounds, deadline, probe_worklist_enabled())
}

/// [`probe_binary_vars_until`] with the propagation chosen by the caller:
/// `use_worklist` runs the worklist probe of [`super::probe_worklist`], otherwise
/// the historical five-sweep probe.
pub fn probe_binary_vars_mode(
    model: &ModelRepr,
    var_bounds: &[Interval],
    deadline: Option<Instant>,
    use_worklist: bool,
) -> ProbingResult {
    let mut acc = ProbeAccumulator::new(var_bounds);
    let mut stats = ProbeStats::default();
    // Worklist mode (#2507): the probing box propagated to a fixed point once,
    // and the incidence structure, shared by every probe of this pass. Built on
    // the first candidate so a model with no binary pays nothing.
    let mut worklist: Option<(WorklistCtx<'_>, Vec<Interval>)> = None;
    for (i, vinfo) in model.variables.iter().enumerate() {
        if let Some(dl) = deadline {
            if crate::clock::past(dl) {
                break;
            }
        }
        if !is_probe_candidate(vinfo.var_type, var_bounds, i) {
            continue;
        }
        if use_worklist && worklist.is_none() {
            let mut ctx = WorklistCtx::new(model, 0, PROBE_FBBT_TOL);
            ctx.max_visits = BASE_VISITS_PER_ROW * ctx.n_rows() + 1024;
            let seed = probe_seed(model, var_bounds);
            let mut base = seed.clone();
            if ctx.propagate_all_confirmed(&seed, &mut base, deadline) == PropEnd::Infeasible {
                // FBBT of the probing box alone refutes it: every probe would too.
                for b in acc.best_bounds.iter_mut() {
                    *b = Interval::empty();
                }
                stats.worklist_row_visits = ctx.visits;
                break;
            }
            ctx.max_visits = PROBE_VISITS_PER_ROW * ctx.n_rows() + 64;
            worklist = Some((ctx, base));
        }
        let (result_zero, result_one) = match worklist.as_mut() {
            Some((ctx, base)) => (
                probe_worklist_side(ctx, base, i, 0.0, deadline),
                probe_worklist_side(ctx, base, i, 1.0, deadline),
            ),
            None => (
                probe_sweep_side(model, var_bounds, i, 0.0, deadline),
                probe_sweep_side(model, var_bounds, i, 1.0, deadline),
            ),
        };
        let outcome = fold_probe(var_bounds, i, &result_zero, &result_one, &mut acc);
        stats.probed += 1;
        if outcome == ProbeOutcome::Infeasible {
            break;
        }
        if outcome == ProbeOutcome::Useful {
            stats.useful += 1;
            stats.last_useful = stats.probed;
        }
    }
    stats.candidates = model
        .variables
        .iter()
        .enumerate()
        .filter(|(i, v)| is_probe_candidate(v.var_type, var_bounds, *i))
        .count() as u32;
    if let Some((ctx, _)) = &worklist {
        stats.worklist_row_visits = ctx.visits;
    }
    acc.finish(stats)
}

fn is_probe_candidate(ty: VarType, var_bounds: &[Interval], i: usize) -> bool {
    // A binary the box already fixes IS probed: at its fixed value the probe is an
    // FBBT seeded from the current box, which the `fbbt` pass (seeded from the
    // declared bounds) does not run, and it tightens. Measured on beuster (#2469):
    // skipping fixed binaries left 26 endpoints looser. What made such probes
    // costly was re-reporting the fixing as progress every sweep; the orchestrator
    // no longer counts a fixing of an already-fixed variable.
    ty == VarType::Binary && i < var_bounds.len()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeOutcome {
    /// Both values infeasible: the box is empty (already recorded).
    Infeasible,
    /// A fixing or a bound tightening.
    Useful,
    /// Nothing changed.
    Useless,
}

struct ProbeAccumulator {
    fixed_vars: Vec<(usize, f64)>,
    best_bounds: Vec<Interval>,
    implications: Vec<Implication>,
}

impl ProbeAccumulator {
    fn new(var_bounds: &[Interval]) -> Self {
        Self {
            fixed_vars: Vec::new(),
            best_bounds: var_bounds.to_vec(),
            implications: Vec::new(),
        }
    }
    fn finish(self, stats: ProbeStats) -> ProbingResult {
        ProbingResult {
            fixed_vars: self.fixed_vars,
            tightened_bounds: self.best_bounds,
            implications: self.implications,
            stats,
        }
    }
}

/// FBBT tolerance of a probe (convergence for the sweep probe, re-queue threshold
/// for the worklist probe, and the margin an implication must clear).
const PROBE_FBBT_TOL: f64 = 1e-8;
/// Whole-model sweeps per side of a sweep probe.
const PROBE_SWEEPS: usize = 5;
/// Worklist visit cap per side of a probe, in rows: the sweep probe's worst case.
const PROBE_VISITS_PER_ROW: usize = PROBE_SWEEPS;
/// Worklist visit cap of the once-per-pass base propagation, in rows.
const BASE_VISITS_PER_ROW: usize = 10;

/// One side of a sweep probe: `var_bounds` with binary `i` fixed to `value`,
/// after up to [`PROBE_SWEEPS`] whole-model FBBT sweeps.
fn probe_sweep_side(
    model: &ModelRepr,
    var_bounds: &[Interval],
    i: usize,
    value: f64,
    deadline: Option<Instant>,
) -> Vec<Interval> {
    // `fbbt_until`, not `fbbt`: a per-binary poll is far too coarse on a
    // large model. watercontamination0202 has 107,209 constraints and only SEVEN
    // binaries, so each of these calls was ~13 s of unpollable work and this pass
    // overran a 7.5 s budget by >12x with the poll already in place (#863). The
    // deadline has to reach the inner sweeps.
    let mut seed = probe_seed(model, var_bounds);
    seed[i] = Interval::point(value);
    fbbt_from_until(model, seed, PROBE_SWEEPS, PROBE_FBBT_TOL, deadline)
}

/// One side of a worklist probe: the pass's fixed-point box `base` with binary
/// `i` fixed to `value`, propagated from the rows that mention `i`.
fn probe_worklist_side(
    ctx: &mut WorklistCtx<'_>,
    base: &[Interval],
    i: usize,
    value: f64,
    deadline: Option<Instant>,
) -> Vec<Interval> {
    let mut start = base.to_vec();
    start[i] = Interval::point(value);
    let mut b = start.clone();
    // #2538: a refutation stands only if the tolerance-relaxed rows refute too.
    ctx.propagate_from_var_confirmed(&start, &mut b, i, deadline);
    b
}

/// Fold the two sides of the probe of binary `i` from the box `var_bounds` into
/// `acc`.
fn fold_probe(
    var_bounds: &[Interval],
    i: usize,
    result_zero: &[Interval],
    result_one: &[Interval],
    acc: &mut ProbeAccumulator,
) -> ProbeOutcome {
    let n = var_bounds.len();
    let fbbt_tol = PROBE_FBBT_TOL;
    let best_bounds = &mut acc.best_bounds;
    let before: Vec<Interval> = best_bounds.clone();

    // Declare a fixing infeasible only when a bound is empty beyond the
    // feasibility tolerance. An eps-scale inverted interval (e.g. from a
    // GDP hull perspective residual) is numerical noise, not proof that
    // the selector cannot take this value — treating it as such would fix
    // the disjunction wrongly and yield an unsound bound.
    // A value outside the box the probe starts from is not a value the binary can
    // take, whatever its probe shows (#2469 review): with `y` in [0, 0], a refuted
    // y=0 probe and a feasible y=1 probe used to record the fixing y=1, outside the
    // box, and the infeasible model left presolve "feasible" with y pinned to 1.
    let can_zero = var_bounds[i].lo <= FEAS_TOL;
    let can_one = var_bounds[i].hi >= 1.0 - FEAS_TOL;
    let infeasible_zero = !can_zero || result_zero.iter().any(|b| b.is_empty_beyond(FEAS_TOL));
    let infeasible_one = !can_one || result_one.iter().any(|b| b.is_empty_beyond(FEAS_TOL));

    if infeasible_zero && infeasible_one {
        // Both infeasible — model is infeasible. Mark bounds as empty.
        for b in best_bounds.iter_mut() {
            *b = Interval::empty();
        }
        return ProbeOutcome::Infeasible;
    } else if infeasible_zero {
        // y=0 infeasible => y must be 1.
        if best_bounds[i]
            .intersect(&Interval::point(1.0))
            .is_empty_beyond(FEAS_TOL)
        {
            // An earlier probe of this pass already excluded the only value left.
            for b in best_bounds.iter_mut() {
                *b = Interval::empty();
            }
            return ProbeOutcome::Infeasible;
        }
        acc.fixed_vars.push((i, 1.0));
        best_bounds[i] = Interval::new(1.0, 1.0);
        // Apply bounds from the y=1 case.
        for j in 0..n {
            best_bounds[j] = best_bounds[j].intersect(&result_one[j]);
        }
        return ProbeOutcome::Useful;
    } else if infeasible_one {
        // y=1 infeasible => y must be 0.
        if best_bounds[i]
            .intersect(&Interval::point(0.0))
            .is_empty_beyond(FEAS_TOL)
        {
            // An earlier probe of this pass already excluded the only value left.
            for b in best_bounds.iter_mut() {
                *b = Interval::empty();
            }
            return ProbeOutcome::Infeasible;
        }
        acc.fixed_vars.push((i, 0.0));
        best_bounds[i] = Interval::new(0.0, 0.0);
        // Apply bounds from the y=0 case.
        for j in 0..n {
            best_bounds[j] = best_bounds[j].intersect(&result_zero[j]);
        }
        return ProbeOutcome::Useful;
    }
    // Both feasible: tighten bounds by intersection.
    for j in 0..n {
        if j == i {
            continue;
        }
        let combined = Interval::new(
            result_zero[j].lo.min(result_one[j].lo),
            result_zero[j].hi.max(result_one[j].hi),
        );
        let tightened = best_bounds[j].intersect(&combined);
        best_bounds[j] = tightened;

        // Record implications if one case produces tighter bounds.
        if result_zero[j].lo > var_bounds[j].lo + fbbt_tol
            || result_zero[j].hi < var_bounds[j].hi - fbbt_tol
        {
            acc.implications.push(Implication {
                binary_var: i,
                binary_val: false,
                implied_var: j,
                implied_bound: result_zero[j],
            });
        }
        if result_one[j].lo > var_bounds[j].lo + fbbt_tol
            || result_one[j].hi < var_bounds[j].hi - fbbt_tol
        {
            acc.implications.push(Implication {
                binary_var: i,
                binary_val: true,
                implied_var: j,
                implied_bound: result_one[j],
            });
        }
    }
    let tightened = best_bounds
        .iter()
        .zip(&before)
        .any(|(a, b)| a.lo > b.lo || a.hi < b.hi);
    if tightened {
        ProbeOutcome::Useful
    } else {
        ProbeOutcome::Useless
    }
}

/// Create a model copy with modified variable bounds (per-node probing, which
/// runs the cutoff-aware FBBT that reads its seed off the model).
fn make_probing_model(model: &ModelRepr, var_bounds: &[Interval]) -> ModelRepr {
    let mut probe_model = model.clone();
    for (i, vinfo) in probe_model.variables.iter_mut().enumerate() {
        if i < var_bounds.len() {
            vinfo.lb = vec![var_bounds[i].lo];
            vinfo.ub = vec![var_bounds[i].hi];
        }
    }
    probe_model
}

/// The FBBT seed box for one probe: `var_bounds` for every block it covers, the
/// model's own (block-union) bounds for any block past its end.
///
/// This is exactly the box `fbbt_until` used to read off the model clone the probe
/// built (`lb = [var_bounds[i].lo]`, `ub = [var_bounds[i].hi]` for `i <
/// var_bounds.len()`, untouched otherwise), without cloning the model (#2469).
fn probe_seed(model: &ModelRepr, var_bounds: &[Interval]) -> Vec<Interval> {
    model
        .variables
        .iter()
        .enumerate()
        .map(|(i, v)| match var_bounds.get(i) {
            Some(b) => Interval::new(b.lo, b.hi),
            None => super::fbbt::seed_block_interval(v),
        })
        .collect()
}

// ─────────────────────────────────────────────────────────────
// Per-node probing (P3 branch-and-reduce, issue #632)
// ─────────────────────────────────────────────────────────────

/// Result of per-node probing over discrete variables.
#[derive(Debug, Clone)]
pub struct NodeProbeResult {
    /// Tightened variable bounds (one interval per variable). Always a subset
    /// of the input box — probing never loosens a bound.
    pub tightened_bounds: Vec<Interval>,
    /// Variables permanently fixed by probing: `(var_index, fixed_value)`.
    pub fixed_vars: Vec<(usize, f64)>,
    /// `true` iff probing proved the node infeasible (an empty box).
    pub infeasible: bool,
    /// Number of half-bounds tightened (either endpoint contracted).
    pub n_tightened: usize,
    /// Number of discrete variables actually probed (budget accounting).
    pub n_probed: usize,
}

/// Cap on integer-endpoint peels per variable per call. A wide integer domain
/// whose whole range is infeasible would otherwise spin the inner FBBT solve
/// linearly in the domain width at one node; this bounds the per-node cost
/// (prototype budget — the surviving box is always valid regardless of the cap).
const MAX_INT_PEEL: usize = 8;

/// Per-node probing over binary **and** general-integer variables (P3).
///
/// For each discrete variable (up to `max_vars`, in index order), tentatively
/// fix it at a bound, run cutoff-aware FBBT on the resulting box, and CONTRACT
/// the domain on any *proven-infeasible* fixing:
///
///   * **binary `y`** — fix to 0 and to 1; if exactly one branch is infeasible
///     the other value is forced (permanent fix + intersect the surviving
///     branch's implied bounds into the box); if both are infeasible the node
///     is infeasible; if both are feasible, tighten every *other* variable to
///     the interval hull of the two branches (a sound implication cut);
///   * **integer `x ∈ [l, u]`** — probe the two endpoints; a proven-infeasible
///     `x = l` justifies `x ≥ l+1`, a proven-infeasible `x = u` justifies
///     `x ≤ u-1` (repeated up to [`MAX_INT_PEEL`] times per endpoint).
///
/// # Soundness
/// A bound is contracted ONLY when a fixing is *proven* infeasible via
/// [`Interval::is_empty_beyond`] at `FEAS_TOL` — an eps-scale inverted interval
/// is treated as numerical noise, never as proof (mirrors [`probe_binary_vars`]).
/// FBBT itself only ever derives valid bounds, so intersecting a surviving
/// branch's result can only tighten. When `incumbent` is `Some`, the cutoff
/// makes probing optimality-aware (`objective ⋈ incumbent`): a fixing whose
/// sub-box cannot reach the incumbent is discarded — sound inside branch &
/// bound because such points cannot improve the incumbent. Every returned bound
/// is a subset of the corresponding input bound. `incumbent` reaches the cutoff
/// row through [`fbbt_with_cutoff`], so it is in the **model's own objective
/// space** (`f(x_inc)`, positive-as-written for a maximize), not a caller's
/// internal minimization space — see that function for the mismatch's cost
/// (issue #1373).
///
/// `var_bounds` is the node box (one interval per variable). `deadline` bounds
/// wall time; on expiry the pass returns whatever it has contracted so far
/// (each contraction is independently valid, so an early exit is sound).
pub fn probe_node_bounds(
    model: &ModelRepr,
    var_bounds: &[Interval],
    max_vars: usize,
    max_fbbt_iter: usize,
    tol: f64,
    incumbent: Option<f64>,
    deadline: Option<Instant>,
) -> NodeProbeResult {
    let n = var_bounds.len();
    let mut bounds = var_bounds.to_vec();
    let mut fixed_vars: Vec<(usize, f64)> = Vec::new();
    let mut n_tightened = 0usize;
    let mut n_probed = 0usize;

    // Run cutoff-aware FBBT on `bounds` with variable `idx` pinned to
    // `[val, val]`. Returns the per-variable intervals; `is_empty_beyond`
    // on any of them proves the fixing infeasible.
    let probe = |bnds: &[Interval], idx: usize, val: f64| -> Vec<Interval> {
        let mut b = bnds.to_vec();
        b[idx] = Interval::new(val, val);
        let m = make_probing_model(model, &b);
        fbbt_with_cutoff_until(&m, max_fbbt_iter, tol, incumbent, deadline)
    };
    let branch_infeasible =
        |res: &[Interval]| -> bool { res.iter().any(|b| b.is_empty_beyond(FEAS_TOL)) };

    for (i, vinfo) in model.variables.iter().enumerate() {
        if n_probed >= max_vars {
            break;
        }
        if let Some(dl) = deadline {
            if crate::clock::past(dl) {
                break;
            }
        }
        if i >= n {
            break;
        }

        match vinfo.var_type {
            VarType::Binary => {
                // Skip binaries already pinned by branching / earlier probing.
                if bounds[i].width() < 0.5 {
                    continue;
                }
                let res0 = probe(&bounds, i, 0.0);
                let res1 = probe(&bounds, i, 1.0);
                let infeas0 = branch_infeasible(&res0);
                let infeas1 = branch_infeasible(&res1);
                n_probed += 1;

                if infeas0 && infeas1 {
                    return NodeProbeResult {
                        tightened_bounds: vec![Interval::empty(); n],
                        fixed_vars,
                        infeasible: true,
                        n_tightened,
                        n_probed,
                    };
                } else if infeas0 {
                    // y = 0 infeasible ⇒ y must be 1.
                    fixed_vars.push((i, 1.0));
                    bounds[i] = Interval::new(1.0, 1.0);
                    n_tightened += 1;
                    for j in 0..n {
                        bounds[j] = bounds[j].intersect(&res1[j]);
                    }
                } else if infeas1 {
                    // y = 1 infeasible ⇒ y must be 0.
                    fixed_vars.push((i, 0.0));
                    bounds[i] = Interval::new(0.0, 0.0);
                    n_tightened += 1;
                    for j in 0..n {
                        bounds[j] = bounds[j].intersect(&res0[j]);
                    }
                } else {
                    // Both branches feasible: any feasible point lies in
                    // res0 ∪ res1, hence in their interval hull. Intersecting
                    // that hull into every OTHER variable is a sound cut.
                    for j in 0..n {
                        if j == i {
                            continue;
                        }
                        let hull =
                            Interval::new(res0[j].lo.min(res1[j].lo), res0[j].hi.max(res1[j].hi));
                        let before = bounds[j];
                        bounds[j] = bounds[j].intersect(&hull);
                        if bounds[j].lo > before.lo + tol || bounds[j].hi < before.hi - tol {
                            n_tightened += 1;
                        }
                    }
                }
                if bounds[i].is_empty_beyond(FEAS_TOL) {
                    return NodeProbeResult {
                        tightened_bounds: vec![Interval::empty(); n],
                        fixed_vars,
                        infeasible: true,
                        n_tightened,
                        n_probed,
                    };
                }
            }
            VarType::Integer => {
                // Only finite, non-degenerate integer domains have endpoints
                // to peel.
                if !bounds[i].lo.is_finite() || !bounds[i].hi.is_finite() {
                    continue;
                }
                if bounds[i].width() < 0.5 {
                    continue;
                }
                n_probed += 1;

                // Peel infeasible lower endpoints: x = l infeasible ⇒ x ≥ l+1.
                for _ in 0..MAX_INT_PEEL {
                    if bounds[i].width() < 0.5 {
                        break;
                    }
                    let lo = bounds[i].lo;
                    if branch_infeasible(&probe(&bounds, i, lo)) {
                        bounds[i] = Interval::new(lo + 1.0, bounds[i].hi);
                        n_tightened += 1;
                    } else {
                        break;
                    }
                }
                // Peel infeasible upper endpoints: x = u infeasible ⇒ x ≤ u-1.
                for _ in 0..MAX_INT_PEEL {
                    if bounds[i].width() < 0.5 {
                        break;
                    }
                    let hi = bounds[i].hi;
                    if branch_infeasible(&probe(&bounds, i, hi)) {
                        bounds[i] = Interval::new(bounds[i].lo, hi - 1.0);
                        n_tightened += 1;
                    } else {
                        break;
                    }
                }
                if bounds[i].is_empty_beyond(FEAS_TOL) {
                    return NodeProbeResult {
                        tightened_bounds: vec![Interval::empty(); n],
                        fixed_vars,
                        infeasible: true,
                        n_tightened,
                        n_probed,
                    };
                }
                // A fully-pinned integer is a fixing worth recording.
                if bounds[i].width() < 0.5 {
                    fixed_vars.push((i, bounds[i].lo.round()));
                }
            }
            VarType::Continuous => {}
        }
    }

    NodeProbeResult {
        tightened_bounds: bounds,
        fixed_vars,
        infeasible: false,
        n_tightened,
        n_probed,
    }
}

// ─────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::super::fbbt::Interval;
    use super::*;
    use crate::expr::*;

    /// #2538: with a binary `w` that relaxes the row (`+ 100*w`), the `w = 0`
    /// side is feasible only within the 1e-6 tolerance, at `y = U`. Probing
    /// refuted it and fixed `w = 1`, cutting that point. Both probe modes must
    /// keep `w` free, and still fix it when the `w = 0` side misses beyond the
    /// tolerance.
    #[test]
    fn probing_2538_tolerance_feasible_side_is_not_refuted() {
        use crate::presolve::fbbt::issue_2538::model;
        let mut checked = 0usize;
        for use_worklist in [true, false] {
            for &(d, refuted) in &[(1e-12, false), (1e-9, false), (5e-7, false), (1e-4, true)] {
                let m = model(d, VarType::Binary, 1.0, 100.0);
                let vb: Vec<Interval> = m
                    .variables
                    .iter()
                    .map(|v| Interval::new(v.lb[0], v.ub[0]))
                    .collect();
                let r = probe_binary_vars_mode(&m, &vb, None, use_worklist);
                assert!(
                    !r.tightened_bounds
                        .iter()
                        .any(|b| b.is_empty_beyond(FEAS_TOL)),
                    "worklist={use_worklist} d={d:e}: model refuted"
                );
                let fixed = r.fixed_vars.contains(&(1, 1.0));
                assert_eq!(
                    fixed, refuted,
                    "worklist={use_worklist} d={d:e}: fixings {:?}",
                    r.fixed_vars
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 8);
    }

    #[test]
    fn test_probing_fixes_binary_var() {
        let model = fixable_model();
        let var_bounds = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 1.0)];
        let result = probe_binary_vars(&model, &var_bounds);

        // y should be fixed to 0.
        assert_eq!(result.fixed_vars.len(), 1);
        assert_eq!(result.fixed_vars[0].0, 1);
        assert!((result.fixed_vars[0].1 - 0.0).abs() < 1e-15);
    }

    /// #2469, end to end: FBBT fixes y on sweep 0, so probing must not keep the
    /// orchestrator sweeping by re-reporting that fixing. Before the fix this
    /// ran to the iteration cap (carton9: 16 sweeps, 6.9 s of probing).
    #[test]
    fn test_probing_does_not_drive_sweeps_after_fixing() {
        use super::super::delta::TerminationReason;
        use super::super::orchestrator::{run, OrchestratorOptions};
        use super::super::passes::{FbbtPass, ProbingPass};
        let mut opts = OrchestratorOptions::with_passes(vec![
            Box::new(FbbtPass::default()),
            Box::new(ProbingPass),
        ]);
        opts.max_iterations = 8;
        let result = run(fixable_model(), opts);
        assert_eq!(result.terminated_by, TerminationReason::NoProgress);
        assert_eq!(result.iterations, 2);
        // Anti-vacuity: the fixing itself happened.
        assert_eq!((result.bounds[1].lo, result.bounds[1].hi), (0.0, 0.0));
    }

    /// `pad` free binaries (in no row), then x1, x2 in [0, 1] and binary y with
    /// x1 - y >= 0, x2 - y >= 0, x1 + x2 <= 1.5. FBBT alone cannot fix y; probing
    /// y = 1 forces x1 + x2 >= 2, so probing fixes y = 0.
    fn padded_probe_model(pad: usize) -> ModelRepr {
        let mut arena = ExprArena::new();
        let mut variables = Vec::new();
        let mut var = |arena: &mut ExprArena, name: String, ty: VarType, lb: f64, ub: f64| {
            let idx = variables.len();
            variables.push(VarInfo {
                name: name.clone(),
                var_type: ty,
                offset: idx,
                size: 1,
                shape: vec![],
                lb: vec![lb],
                ub: vec![ub],
            });
            arena.add(ExprNode::Variable {
                name,
                index: idx,
                size: 1,
                shape: vec![],
            })
        };
        for k in 0..pad {
            var(&mut arena, format!("b{k}"), VarType::Binary, 0.0, 1.0);
        }
        let x1 = var(&mut arena, "x1".into(), VarType::Continuous, 0.0, 1.0);
        let x2 = var(&mut arena, "x2".into(), VarType::Continuous, 0.0, 1.0);
        let y = var(&mut arena, "y".into(), VarType::Binary, 0.0, 1.0);
        let d1 = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: x1,
            right: y,
        });
        let d2 = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: x2,
            right: y,
        });
        let s12 = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x1,
            right: x2,
        });
        let n_vars = variables.len();
        let row = |body, sense, rhs| ConstraintRepr {
            body,
            sense,
            rhs,
            name: None,
        };
        ModelRepr {
            arena,
            objective: x1,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                row(d1, ConstraintSense::Ge, 0.0),
                row(d2, ConstraintSense::Ge, 0.0),
                row(s12, ConstraintSense::Le, 1.5),
            ],
            variables,
            n_vars,
        }
    }

    fn declared_box(model: &ModelRepr) -> Vec<Interval> {
        model
            .variables
            .iter()
            .map(|v| Interval::new(v.lb[0], v.ub[0]))
            .collect()
    }

    /// #2469: probing seeds each probe from the box without cloning the model;
    /// useless pad binaries before `y` change nothing, and `y` is still fixed.
    #[test]
    fn probing_fixes_past_useless_binaries() {
        for pad in [0, 3, 10] {
            let model = padded_probe_model(pad);
            let b = declared_box(&model);
            let r = probe_binary_vars_until(&model, &b, None);
            assert_eq!(r.fixed_vars, vec![(pad + 2, 0.0)]);
        }
    }

    /// #2507: the probing stats count every candidate, every probe and the
    /// position of the last useful one.
    #[test]
    fn probe_stats_count_the_sweep() {
        for pad in [0, 3, 10] {
            let model = padded_probe_model(pad);
            let b = declared_box(&model);
            let st = probe_binary_vars_until(&model, &b, None).stats;
            let n = pad as u32 + 1;
            assert_eq!(
                st,
                ProbeStats {
                    candidates: n,
                    probed: n,
                    useful: 1,
                    last_useful: n,
                    worklist_row_visits: st.worklist_row_visits,
                }
            );
        }
    }

    /// #2469 review: x in [0, 10], y binary fixed to 0 by its bounds, and
    /// x + 10*y >= 15. The model is infeasible: y = 0 needs x >= 15. Probing used to
    /// see the y=0 probe refuted and the y=1 probe feasible, record the fixing y = 1
    /// outside y's box, and pin it, so presolve ended feasible with y = 1.
    fn fixed_binary_infeasible_model() -> ModelRepr {
        let mut m = fixable_model();
        m.constraints[0].sense = ConstraintSense::Ge;
        m.constraints[0].rhs = 15.0;
        m.variables[1].ub = vec![0.0];
        m
    }

    #[test]
    fn probing_never_fixes_a_binary_outside_its_box() {
        let model = fixed_binary_infeasible_model();
        let b = declared_box(&model);
        assert_eq!((b[1].lo, b[1].hi), (0.0, 0.0));
        let r = probe_binary_vars_until(&model, &b, None);
        assert!(r.fixed_vars.is_empty(), "fixings: {:?}", r.fixed_vars);
        assert!(
            r.tightened_bounds
                .iter()
                .all(|t| t.is_empty_beyond(FEAS_TOL)),
            "an infeasible box must come back empty: {:?}",
            r.tightened_bounds
        );
    }

    #[test]
    fn presolve_with_probing_reports_the_fixed_binary_model_infeasible() {
        use super::super::delta::TerminationReason;
        use super::super::orchestrator::{run, OrchestratorOptions};
        use super::super::passes::ProbingPass;
        let opts = OrchestratorOptions::with_passes(vec![Box::new(ProbingPass)]);
        let result = run(fixed_binary_infeasible_model(), opts);
        assert_eq!(result.terminated_by, TerminationReason::Infeasible);
    }

    /// x + 10*y <= 5, x in [0, 10], y binary.
    /// If y=1: x + 10 <= 5 => x <= -5. But x >= 0 => infeasible.
    /// Therefore y must be 0.
    fn fixable_model() -> ModelRepr {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let c10 = arena.add(ExprNode::Constant(10.0));
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c10,
            right: y,
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: prod,
        });
        ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 5.0,
                name: Some("c1".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![10.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![1.0],
                },
            ],
            n_vars: 2,
        }
    }

    #[test]
    fn test_probing_honors_past_deadline() {
        // Same model as `test_probing_fixes_binary_var` (probing would fix y=0),
        // but with a deadline already in the past. The orchestrator only checks
        // the time budget *between* passes, so probing — which clones the model
        // and runs FBBT per binary — must poll the deadline itself and bail
        // before doing work. Returning fewer tightenings is always sound.
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let c10 = arena.add(ExprNode::Constant(10.0));
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c10,
            right: y,
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: prod,
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 5.0,
                name: Some("c1".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![10.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![1.0],
                },
            ],
            n_vars: 2,
        };

        let var_bounds = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 1.0)];

        // No deadline: probing does its work and fixes y=0 (control).
        let unbounded = probe_binary_vars_until(&model, &var_bounds, None);
        assert_eq!(unbounded.fixed_vars.len(), 1);

        // Deadline already in the past: probing bails at the first loop check,
        // before probing any binary, so no fixings are reported.
        let past = std::time::Instant::now();
        let bailed = probe_binary_vars_until(&model, &var_bounds, Some(past));
        assert!(
            bailed.fixed_vars.is_empty(),
            "probing must bail before any work once the deadline has passed"
        );
        // Bounds pass through unchanged on the early exit.
        assert_eq!(bailed.tightened_bounds.len(), var_bounds.len());
        for (got, want) in bailed.tightened_bounds.iter().zip(var_bounds.iter()) {
            assert_eq!(got.lo, want.lo);
            assert_eq!(got.hi, want.hi);
        }
    }

    #[test]
    fn test_probing_no_fixing_needed() {
        // x + y <= 10, x in [0, 5], y binary
        // Both y=0 and y=1 are feasible.
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: y,
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 10.0,
                name: Some("c1".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![5.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![1.0],
                },
            ],
            n_vars: 2,
        };

        let var_bounds = vec![Interval::new(0.0, 5.0), Interval::new(0.0, 1.0)];
        let result = probe_binary_vars(&model, &var_bounds);

        // No variables should be fixed.
        assert!(result.fixed_vars.is_empty());
    }

    #[test]
    fn test_probing_discovers_implications() {
        // x + 5*y <= 8, x in [0, 10], y binary
        // y=0: x <= 8
        // y=1: x <= 3
        // Both feasible, but y=1 tightens x.
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let c5 = arena.add(ExprNode::Constant(5.0));
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c5,
            right: y,
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: prod,
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 8.0,
                name: Some("c1".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![10.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![1.0],
                },
            ],
            n_vars: 2,
        };

        let var_bounds = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 1.0)];
        let result = probe_binary_vars(&model, &var_bounds);

        // Should have implications for x from both y=0 and y=1 fixings.
        assert!(!result.implications.is_empty());

        // Find the y=1 implication on x.
        let y1_impl = result
            .implications
            .iter()
            .find(|imp| imp.binary_var == 1 && imp.binary_val && imp.implied_var == 0);
        assert!(y1_impl.is_some());
        let imp = y1_impl.unwrap();
        // x should be tightened to at most 3.
        assert!((imp.implied_bound.hi - 3.0).abs() < 1e-8);
    }

    #[test]
    fn test_probing_tightens_bounds() {
        // x + 5*y <= 8, x in [0, 10], y binary
        // Union of y=0 case (x<=8) and y=1 case (x<=3) is x<=8.
        // So best_bounds for x should be [0, 8] (intersected with original [0,10]).
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let c5 = arena.add(ExprNode::Constant(5.0));
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c5,
            right: y,
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: prod,
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 8.0,
                name: Some("c1".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![10.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![1.0],
                },
            ],
            n_vars: 2,
        };

        let var_bounds = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 1.0)];
        let result = probe_binary_vars(&model, &var_bounds);

        // x should be tightened.
        assert!(result.tightened_bounds[0].hi <= 8.0 + 1e-8);
    }

    #[test]
    fn test_probing_ignores_eps_residual() {
        // x + 1e-9*y <= 0, with x fixed to [0, 0], y binary.
        // Fixing y=1 makes the body 1e-9 — an eps-scale violation of the bound,
        // exactly the shape of a GDP hull perspective residual at an integer
        // face. This is feasible within tolerance and MUST NOT fix y=0; doing so
        // would wrongly eliminate a disjunct and yield an unsound bound (#27a).
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let eps = arena.add(ExprNode::Constant(1e-9));
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: eps,
            right: y,
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: prod,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 0.0,
                name: Some("c1".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![0.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![1.0],
                },
            ],
            n_vars: 2,
        };

        let var_bounds = vec![Interval::new(0.0, 0.0), Interval::new(0.0, 1.0)];
        let result = probe_binary_vars(&model, &var_bounds);

        // y must remain free: the eps-scale residual is not a real infeasibility.
        assert!(
            result.fixed_vars.is_empty(),
            "eps-scale residual must not fix the binary selector"
        );
    }

    #[test]
    fn test_probing_fixes_on_real_violation() {
        // x + 1.0*y <= 0, with x fixed to [0, 0], y binary.
        // Fixing y=1 makes the body 1.0 — a violation well beyond the
        // feasibility tolerance — so y must genuinely be fixed to 0.
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let one = arena.add(ExprNode::Constant(1.0));
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: one,
            right: y,
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: prod,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 0.0,
                name: Some("c1".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![0.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![1.0],
                },
            ],
            n_vars: 2,
        };

        let var_bounds = vec![Interval::new(0.0, 0.0), Interval::new(0.0, 1.0)];
        let result = probe_binary_vars(&model, &var_bounds);

        assert_eq!(result.fixed_vars.len(), 1);
        assert_eq!(result.fixed_vars[0].0, 1);
        assert!((result.fixed_vars[0].1 - 0.0).abs() < 1e-15);
    }

    /// #2507: the worklist probe reaches the same fixings as the sweep probe on
    /// the probing test models, and none of its bounds is looser.
    #[test]
    fn worklist_probe_matches_sweep_on_test_models() {
        let mut models = vec![fixable_model(), fixed_binary_infeasible_model()];
        for pad in [0, 3, 10] {
            models.push(padded_probe_model(pad));
        }
        for model in &models {
            let b = declared_box(model);
            let sweep = probe_binary_vars_mode(model, &b, None, false);
            let wl = probe_binary_vars_mode(model, &b, None, true);
            assert_eq!(sweep.stats.worklist_row_visits, 0);
            assert!(wl.stats.worklist_row_visits > 0);
            let empty = |r: &ProbingResult| {
                r.tightened_bounds
                    .iter()
                    .any(|x| x.is_empty_beyond(FEAS_TOL))
            };
            assert_eq!(empty(&sweep), empty(&wl));
            if empty(&sweep) {
                continue;
            }
            assert_eq!(sweep.fixed_vars, wl.fixed_vars);
            for (s, w) in sweep.tightened_bounds.iter().zip(&wl.tightened_bounds) {
                assert!(
                    w.lo >= s.lo - 1e-12 && w.hi <= s.hi + 1e-12,
                    "{s:?} vs {w:?}"
                );
            }
        }
    }

    /// #2507: a box FBBT alone refutes is reported empty by the worklist probe's
    /// base propagation, as by the sweep probe.
    #[test]
    fn worklist_probe_reports_a_refuted_box_empty() {
        let model = padded_probe_model(2);
        let mut b = declared_box(&model);
        // x1 >= y with x1 fixed to 0 and y fixed to 1: no point.
        let x1 = 2;
        let y = 4;
        b[x1] = Interval::point(0.0);
        b[y] = Interval::point(1.0);
        for mode in [false, true] {
            let r = probe_binary_vars_mode(&model, &b, None, mode);
            assert!(
                r.tightened_bounds
                    .iter()
                    .all(|x| x.is_empty_beyond(FEAS_TOL)),
                "worklist={mode}"
            );
        }
    }

    // ── Per-node probing (P3 branch-and-reduce) ───────────────────

    fn var(name: &str, ty: VarType, lb: f64, ub: f64, idx: usize) -> VarInfo {
        VarInfo {
            name: name.into(),
            var_type: ty,
            offset: idx,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    /// x + 10·b ≤ 5, x ∈ [0,10], b binary. At a node where branching pinned
    /// x ≥ 3, b = 1 forces x ≤ -5 (infeasible), so per-node probing must fix
    /// b = 0 — a fixing keyed to the *node* box, not the root box.
    #[test]
    fn probe_node_fixes_binary_at_node_box() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let b = arena.add(ExprNode::Variable {
            name: "b".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let c10 = arena.add(ExprNode::Constant(10.0));
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c10,
            right: b,
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: prod,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 5.0,
                name: None,
            }],
            variables: vec![
                var("x", VarType::Continuous, 0.0, 10.0, 0),
                var("b", VarType::Binary, 0.0, 1.0, 1),
            ],
            n_vars: 2,
        };
        // Node box: branching pinned x ∈ [3, 10].
        let box_ = vec![Interval::new(3.0, 10.0), Interval::new(0.0, 1.0)];
        let res = probe_node_bounds(&model, &box_, 32, 8, 1e-9, None, None);
        assert!(!res.infeasible);
        assert_eq!(res.fixed_vars.len(), 1);
        assert_eq!(res.fixed_vars[0].0, 1);
        assert!((res.fixed_vars[0].1 - 0.0).abs() < 1e-9);
        assert!(res.tightened_bounds[1].hi <= 1e-9, "b must be fixed to 0");
    }

    /// x·x ≤ 5, x integer ∈ [1, 4]. Endpoint probing peels x = 4 (16 > 5) and
    /// x = 3 (9 > 5) as infeasible, contracting to x ≤ 2 — soundly (every
    /// removed value violates the constraint) and never below the true feasible
    /// max x = 2.
    #[test]
    fn probe_node_peels_integer_endpoint() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let sq = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: x,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sq,
                sense: ConstraintSense::Le,
                rhs: 5.0,
                name: None,
            }],
            variables: vec![var("x", VarType::Integer, 1.0, 4.0, 0)],
            n_vars: 1,
        };
        let box_ = vec![Interval::new(1.0, 4.0)];
        let res = probe_node_bounds(&model, &box_, 32, 8, 1e-9, None, None);
        assert!(!res.infeasible);
        assert!(
            res.tightened_bounds[0].hi <= 2.0 + 1e-9,
            "x must be peeled to ≤ 2, got {}",
            res.tightened_bounds[0].hi
        );
        // Soundness: the feasible optimum x = 2 is retained.
        assert!(res.tightened_bounds[0].contains(2.0));
        assert!(
            res.tightened_bounds[0].lo <= 1.0 + 1e-9,
            "lb must not over-tighten"
        );
    }

    /// Both binary branches infeasible ⇒ node infeasible. x = 8 (node-pinned),
    /// x + 10·b ≤ 5 fails for b = 0 (8 > 5) and b = 1 (18 > 5).
    #[test]
    fn probe_node_detects_infeasibility() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let b = arena.add(ExprNode::Variable {
            name: "b".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let c10 = arena.add(ExprNode::Constant(10.0));
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c10,
            right: b,
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: prod,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 5.0,
                name: None,
            }],
            variables: vec![
                var("x", VarType::Continuous, 0.0, 10.0, 0),
                var("b", VarType::Binary, 0.0, 1.0, 1),
            ],
            n_vars: 2,
        };
        let box_ = vec![Interval::new(8.0, 8.0), Interval::new(0.0, 1.0)];
        let res = probe_node_bounds(&model, &box_, 32, 8, 1e-9, None, None);
        assert!(res.infeasible);
    }

    /// A slack node with no active implications: probing must return the box
    /// unchanged (never loosens, records no spurious fixings).
    #[test]
    fn probe_node_is_noop_when_slack() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let b = arena.add(ExprNode::Variable {
            name: "b".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: b,
        });
        // x + b ≤ 100 — never binding on the node box.
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 100.0,
                name: None,
            }],
            variables: vec![
                var("x", VarType::Continuous, 0.0, 10.0, 0),
                var("b", VarType::Binary, 0.0, 1.0, 1),
            ],
            n_vars: 2,
        };
        let box_ = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 1.0)];
        let res = probe_node_bounds(&model, &box_, 32, 8, 1e-9, None, None);
        assert!(!res.infeasible);
        assert_eq!(res.n_tightened, 0);
        assert!(res.fixed_vars.is_empty());
        assert!((res.tightened_bounds[0].lo - 0.0).abs() < 1e-12);
        assert!((res.tightened_bounds[0].hi - 10.0).abs() < 1e-12);
        assert!((res.tightened_bounds[1].hi - 1.0).abs() < 1e-12);
    }
}
