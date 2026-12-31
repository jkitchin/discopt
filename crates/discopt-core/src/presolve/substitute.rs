//! Batch substitution-graph aggregator — P2(a′) item (i) (issue #844).
//!
//! Provenance: the integer-doubleton rule and [`multiaggregate_singletons`]
//! implement the aggregations of SCIP's linear constraint handler (SCIP
//! Optimization Suite 10.0.2, `src/scip/cons_linear.c`: `SCIPaggregateVars` for an
//! integer column under implied integrality, and `convertLongEquality`'s
//! multi-aggregation of a column singleton with its `maxmultaggrquot` default),
//! Copyright (c) 2002-2026 Zuse Institute Berlin (ZIB), Apache License 2.0; see
//! `THIRD_PARTY_NOTICES.md`. They are written from SCIP's documented rules, not
//! translated from its source, and differ from SCIP's: the reductions are applied to
//! a model that is then solved in full (no aggregated-variable bookkeeping inside a
//! running solve), and a column inside a nonlinear term is never mapped affinely.
//!
//! ## Why this exists
//!
//! [`super::aggregate::aggregate_variables`] and
//! [`super::eliminate::eliminate_variables`] both require the eliminated
//! variable to appear in **exactly one expression** (its defining equality and
//! nowhere else), and both rescan every constraint per aggregation. The
//! P2(a) entry experiment (`docs/dev/sota-parity-analysis-2026-07-27.md`)
//! measured the consequences on `watercontamination0202` (106,711 vars,
//! 106,201 linear equalities): 342 aggregations in 30 s (≈11/s, projecting
//! ~2.6 h) for a 1.00× reduction, against SCIP's 189× in 0.19 s.
//!
//! This pass removes both limitations at once:
//!
//! 1. **Substitute-everywhere semantics.** An eliminated variable is rewritten
//!    out of *every* expression it appears in — inequalities, nonlinear rows
//!    and the objective included — not just its defining equality.
//! 2. **One rewrite pass.** All definitions are resolved *first* (into affine
//!    maps onto a surviving representative), then a single walk over the
//!    expression DAG applies every substitution and the variable renumbering
//!    together. Cost is O(nnz + nodes + eliminations·α) rather than
//!    O(eliminations × rows).
//!
//! ## The transform
//!
//! Every `Eq` row with a linear (total-degree-1) body is resolved into
//! *representative space* by the union-find below. A row that lands on
//!
//! ```text
//!   one representative:   A·x_r == R          ⇒  x_r fixed to R/A
//!   two representatives:  A·x_p + B·x_q == R  ⇒  x_p = (−B/A)·x_q + R/A
//! ```
//!
//! contributes an elimination. The union-find carries an **affine potential**:
//! each non-root block `i` stores `x_i = coeff_i · x_parent(i) + offset_i`, and
//! `find` composes the maps along the path (with path compression). Chains of
//! arbitrary depth therefore collapse to a *direct* definition on the class
//! representative, which is why postsolve needs no topological ordering (see
//! [`postsolve_point`]).
//!
//! A row whose variables all resolve to representatives that are already
//! related — the **cycle** case — carries no new elimination: it is rejected
//! and left in the model, where FBBT/redundancy can act on it. Rejecting
//! rather than "simplifying" keeps this pass an exact reformulation.
//!
//! ## Exactness
//!
//! The transform is an equivalence, not a relaxation. For every eliminated
//! block `e` with `x_e = c·x_s + o`:
//!
//! - the defining row is dropped, and it holds by construction at any point of
//!   the reduced model lifted through the definition;
//! - `x_e ∈ [l_e, u_e]` is an interval constraint on a *bijective* affine
//!   image of `x_s`, so it transfers **exactly** onto `x_s`'s bounds
//!   (`scale_interval` below). Nothing is dropped and nothing is relaxed.
//!
//! Consequently: #eliminated blocks == #dropped rows exactly (asserted), the
//! objective value is preserved, and a feasible point of the reduced model
//! lifts to a feasible point of the original.
//!
//! ## Numerical guards (why these thresholds)
//!
//! Substituting `x = m·y + q` multiplies every coefficient on `x` by `m` and
//! injects `q` into every row's constant. Unchecked, a near-zero pivot turns a
//! well-scaled model into an ill-conditioned one, so a candidate is rejected
//! (the row is *kept* — nothing is lost but the reduction) when:
//!
//! - the pivot is below [`MIN_PIVOT_ABS`] in absolute value: at that magnitude
//!   a coefficient is indistinguishable from a structural zero produced by
//!   cancellation while resolving the row into representative space;
//! - the pivot is below [`PIVOT_REL`] times the row's largest resolved
//!   coefficient, which caps the per-step multiplier `|m|` at `1/PIVOT_REL`;
//! - the *composed* multiplier or offset anywhere in the merged class would
//!   exceed [`MAX_ABS_COEFF`] / [`MAX_ABS_OFFSET`]. Chains compose
//!   multiplicatively, so a per-step cap alone does not bound a chain; the
//!   union-find carries a per-class running maximum and a union is rejected
//!   *before* it is applied when the merge would breach the cap.
//!
//! Both caps are on measurable quantities and every rejection is counted in
//! [`SubstitutionStats`], so a disappointing reduction can be attributed
//! rather than guessed at.
//!
//! ## Scope (v0)
//!
//! - Eliminated blocks must be **scalar** (`size == 1`) and have exactly one
//!   `Variable` leaf in the arena. An integer/binary block is eliminated only
//!   when its integrality stays implied: a fixing must be integral, and an affine
//!   map `x = m·y + q` needs `y` integer and `m`, `q` integral (substituting it
//!   out otherwise would move an integrality requirement onto a fractional
//!   image of another variable). The box of an integer representative is rounded
//!   inward. Integer blocks may always serve as *sources* of a continuous one.
//! - A block that occurs inside a nonlinear subexpression is eliminated only by
//!   a fixing, never by an affine map onto another column: the substituted copy
//!   would widen every interval enclosure through that term (see
//!   `nonlinear_blocks`).
//! - Only rows resolving to ≤ 2 representatives define a substitution here.
//!   A longer equality is reduced only by [`multiaggregate_singletons`], when one
//!   of its columns occurs in no other row; general ≥3-variable Gaussian
//!   elimination (fill-in into other rows) is not done.
//! - Rows with more than [`MAX_ROW_TERMS`] linear monomials are skipped as
//!   definition candidates (resolving them is quadratic in the term count and
//!   they are never doubletons); they are of course still *rewritten*.
//!
//! ## Determinism
//!
//! Rows are processed in `model.constraints` order; ties in pivot choice break
//! on the lower block index; eliminated blocks are emitted in ascending block
//! order; `HashMap`s are only point-queried, never iterated on a result path.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::directed::{next_down, next_up};
use super::polynomial::try_polynomial;
use crate::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, IndexSpec, ModelRepr,
    ObjectiveSense, UnOp,
};
use crate::expr::{VarInfo, VarType};
use crate::lp::roundoff::{finite_reach, Parts, Sum, NEGLIGIBLE};

/// Smallest absolute pivot coefficient accepted for a substitution.
pub const MIN_PIVOT_ABS: f64 = 1e-9;
/// Smallest pivot accepted *relative* to the row's largest resolved
/// coefficient. Caps the per-step substitution multiplier at `1 / PIVOT_REL`.
pub const PIVOT_REL: f64 = 1e-6;
/// Cap on the composed multiplier `|c|` of any eliminated block's definition.
pub const MAX_ABS_COEFF: f64 = 1e6;
/// Cap on the composed offset `|o|` of any eliminated block's definition.
pub const MAX_ABS_OFFSET: f64 = 1e9;
/// Largest `max_j |a_j| / |a_x|` accepted when multi-aggregating `x` out of a
/// row: SCIP's `constraints/linear/maxmultaggrquot` default.
pub const MAX_MULTAGGR_QUOT: f64 = 1e3;
/// Bound magnitude treated as infinite (the Rust LP layer's `INF` sentinel is
/// 1e20, and `.nl` readers store it either way).
const INF_BOUND: f64 = 1e19;
/// Maximum linear monomials in a row considered as a definition candidate.
pub const MAX_ROW_TERMS: usize = 64;
/// Relative slack when testing whether a transferred interval is empty or a
/// fixed value violates its declared bounds.
const FEAS_TOL: f64 = 1e-9;
/// Relative tolerance for accepting a multiplier, offset or fixed value as
/// integral when the eliminated column is integer.
const INTEGRAL_TOL: f64 = 1e-12;
/// A kept row's merged coefficient on a surviving column can be a cancellation
/// residual, and be dropped, when it is at most this fraction of the summed
/// magnitudes that produced it: SCIP drops an aggregated coefficient that
/// `SCIPisZero` (`numerics/epsilon`, absolute 1e-9); this is the relative,
/// round-off-sized form of the same rule. It is one only if it moves the row by no
/// more than [`RESIDUAL_ROOM`]: `3e12 - 2` less `3e12` is `-2`.
const CANCEL_REL: f64 = 1e-12;
/// Most that a dropped coefficient, or what a constant lost, may move its row by: below
/// the absolute feasibility tolerance (1e-6) whatever the row's scale.
const RESIDUAL_ROOM: f64 = 1e-7;
/// Why a pass whose rows would have a factor that is no floating-point number is not made.
const ROUNDED: &str = "a merged factor would be rounded";
/// Largest factor, either way, by which an aggregation may rescale a column that occurs
/// in a nonlinear term.
const MAX_NONLINEAR_SCALE: f64 = 1e3;

/// How an eliminated variable is recovered from the reduced solution.
#[derive(Debug, Clone, PartialEq)]
pub enum SubstDef {
    /// `x = value` — determined by a row that resolved to a single
    /// representative (possibly after chain resolution).
    Fixed(f64),
    /// `x = coeff · x[source_block] + offset`, where `source_block` is a
    /// **surviving** block index in the *input* model's numbering.
    Affine {
        /// Input-model block index of the surviving source variable.
        source_block: usize,
        /// Multiplier.
        coeff: f64,
        /// Additive offset.
        offset: f64,
    },
    /// `x = offset + sum(coeff * x[source_block])` over **surviving** blocks in
    /// the *input* model's numbering: a multi-aggregation
    /// ([`multiaggregate_singletons`]).
    Linear {
        /// `(source_block, coeff)` pairs, distinct blocks.
        terms: Vec<(usize, f64)>,
        /// Additive offset.
        offset: f64,
    },
}

/// One recorded elimination, in input-model block numbering.
#[derive(Debug, Clone, PartialEq)]
pub struct SubstitutionRecord {
    /// Block index of the eliminated variable in the *input* model.
    pub eliminated_block: usize,
    /// How to recover it.
    pub def: SubstDef,
}

/// Statistics and the postsolve payload from one substitution run.
#[derive(Debug, Clone, Default)]
pub struct SubstitutionStats {
    /// Number of variable blocks removed.
    pub variables_eliminated: usize,
    /// Number of equalities dropped. Always equals `variables_eliminated`.
    pub equalities_dropped: usize,
    /// Linear equality rows examined as definition candidates.
    pub candidate_rows: usize,
    /// Rows rejected because they resolved to 0 or >2 representatives.
    pub cycles_rejected: usize,
    /// Rows rejected by the pivot-magnitude guards.
    pub pivots_rejected: usize,
    /// Rows rejected because the merge would breach the coefficient/offset caps.
    pub growth_rejected: usize,
    /// Rows rejected because no resolved representative was eliminable.
    pub ineligible_rejected: usize,
    /// Set when a transferred interval is empty or a fixed value falls outside
    /// its declared bounds. The model is returned **unchanged** in that case,
    /// leaving the infeasibility for FBBT to report.
    pub infeasible_detected: bool,
    /// Set when the pass declined to apply an otherwise-computed reduction
    /// (non-finite composed definition, broken invariant). Model unchanged.
    pub aborted: Option<String>,
    /// Recovery records, one per eliminated block, ascending by block index.
    pub records: Vec<SubstitutionRecord>,
    /// `old_block -> Some(new_block)` for survivors, `None` for eliminated.
    pub block_map: Vec<Option<usize>>,
    /// Cancellation residuals dropped from kept linear rows (see `CANCEL_REL`).
    pub residuals_dropped: usize,
    /// Kept linear rows left with no terms (cancelled, or every term fixed) whose
    /// constant relation holds, removed.
    pub rows_cancelled: usize,
}

// ─────────────────────────────────────────────────────────────
// Union-find over variable blocks with an affine potential
// ─────────────────────────────────────────────────────────────

/// `x_i = coeff[i] · x_parent[i] + offset[i]`; roots are their own parent with
/// the identity map. `max_coeff`/`max_offset` are maintained **on roots only**
/// and upper-bound `|c|`/`|o|` over every member of that root's class.
struct AffineUf {
    parent: Vec<usize>,
    coeff: Vec<f64>,
    offset: Vec<f64>,
    max_coeff: Vec<f64>,
    max_offset: Vec<f64>,
    fixed: Vec<Option<f64>>,
}

impl AffineUf {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            coeff: vec![1.0; n],
            offset: vec![0.0; n],
            max_coeff: vec![1.0; n],
            max_offset: vec![0.0; n],
            fixed: vec![None; n],
        }
    }

    /// Resolve `i` to its representative, returning `(root, c, o)` with
    /// `x_i = c · x_root + o`. Iterative — substitution chains reach 10^4 on
    /// the target instances, so a recursive `find` would risk a stack overflow
    /// — with path compression: after the call, every node on the path points
    /// directly at the root carrying its composed map.
    fn find(&mut self, i: usize) -> (usize, f64, f64) {
        let mut path: Vec<usize> = Vec::new();
        let mut cur = i;
        while self.parent[cur] != cur {
            path.push(cur);
            cur = self.parent[cur];
        }
        let root = cur;
        let mut c = 1.0f64;
        let mut o = 0.0f64;
        for &node in path.iter().rev() {
            // x_node = coeff[node]·x_parent + offset[node]; the parent already
            // composes to (c, o) against the root.
            let nc = self.coeff[node] * c;
            let no = self.coeff[node] * o + self.offset[node];
            c = nc;
            o = no;
            self.parent[node] = root;
            self.coeff[node] = nc;
            self.offset[node] = no;
        }
        if i == root {
            (root, 1.0, 0.0)
        } else {
            (root, self.coeff[i], self.offset[i])
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Public entry points
// ─────────────────────────────────────────────────────────────

/// Run the batch substitution aggregator once. Pure function.
///
/// Returns the reduced model and the stats/postsolve payload. When
/// `infeasible_detected` or `aborted` is set the **input model is returned
/// unchanged** with an empty record list, so the caller can always treat the
/// result as a drop-in replacement.
pub fn substitute_variables(model: &ModelRepr) -> (ModelRepr, SubstitutionStats) {
    substitute_variables_with(model, SubstOptions::default())
}

/// Options of [`substitute_variables_with`]. The default is [`substitute_variables`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SubstOptions {
    /// Also eliminate, by an affine map, a column that occurs inside a nonlinear
    /// subexpression. Exact, but interval arithmetic then treats the two copies of
    /// the source column independently and widens every enclosure through the term
    /// (`nonlinear_blocks`), which costs a relaxation. A model that is only
    /// *evaluated*, such as the continuous NLP left once a MINLP's integers are
    /// fixed, has no enclosure to widen; there this is what SCIP's
    /// `SCIPaggregateVars` does, which rewrites an aggregated variable inside
    /// nonlinear expressions too.
    pub nonlinear_affine: bool,
    /// The part of `nonlinear_affine` that widens nothing: eliminate a column that
    /// occurs inside nonlinear terms by an affine map onto another column if no row
    /// (the objective counts as one) holds both with either of them nonlinear. Then
    /// no nonlinear term gains a second occurrence of the source, so interval
    /// arithmetic sees the same dependencies as before (#2892).
    pub nonlinear_disjoint: bool,
    /// Also eliminate a column whose bounds coincide (`lb == ub`, integral for an
    /// integer column) as a constant, with no defining row. Exact: the column can
    /// take no other value.
    pub bound_fixed: bool,
    /// Keep a column that [`multiaggregate_singletons`] would take out if that widens the
    /// range of the objective to its better side: of `x = 1000 (y - z) + w` in `[0, 1000]`
    /// with a cost, the bound 0 is a row afterwards, and the cost of `y - z` begins at -1000
    /// (#3006). A search that closes nodes by `objective <= best` over boxes needs that end.
    /// On MINLPLib oil2, with two such pairs, the root bound without it is -0.7492 and with
    /// it -0.7337.
    pub objective_range: bool,
}

/// [`substitute_variables`] under [`SubstOptions`].
pub fn substitute_variables_with(
    model: &ModelRepr,
    opts: SubstOptions,
) -> (ModelRepr, SubstitutionStats) {
    let nonlinear_affine = opts.nonlinear_affine;
    let n_blocks = model.variables.len();
    let mut stats = SubstitutionStats {
        block_map: (0..n_blocks).map(Some).collect(),
        ..Default::default()
    };

    let (leaf_to_block, block_to_leaf, aliased) = scalar_leaf_maps(model);
    if leaf_to_block.is_empty() {
        return (model.clone(), stats);
    }

    // Integer and binary columns are eligible too: a fixing must be integral, and
    // an affine map `x = m·y + q` must keep integrality implied (`y` integer, `m`
    // and `q` integral), the condition SCIP's `SCIPaggregateVars` applies to an
    // integer aggregation. `integral_map` checks it once a map is known.
    let eliminable = |b: usize| -> bool {
        model.variables[b].size == 1
            && !model.variables[b].lb.is_empty()
            && !aliased.contains(&b)
            && block_to_leaf.contains_key(&b)
    };
    // An affine elimination `x = m·y + q` rewrites every occurrence of `x`. Inside
    // a nonlinear subexpression that is exact but not neutral: where `y` already
    // occurs, interval arithmetic treats the two copies independently, so every
    // enclosure through that term widens (the dependency effect). Measured on
    // st_e32: `x10 = 0.4605·x9 + 0.4835` put x9 twice into `x9 - (1+x8)·x10`, the
    // range of an `exp` argument downstream widened to [-2747, 2740], and the
    // native kernel refused the model (1212 -> 15 nodes at 30 s). So a column is
    // eliminated by an affine map only when it occurs in linear positions alone;
    // a *fixing* (`x = v`) substitutes a constant and stays allowed everywhere.
    let nonlinear = if nonlinear_affine {
        HashSet::new()
    } else {
        nonlinear_blocks(model, &leaf_to_block)
    };
    // `nonlinear_disjoint`: per class representative, the rows its members occur in,
    // and those where a member occurs nonlinearly. Merged along with the class.
    let mut occ = opts
        .nonlinear_disjoint
        .then(|| Occurrences::new(model, &leaf_to_block));
    let eliminable_affine = |b: usize| -> bool { eliminable(b) && !nonlinear.contains(&b) };

    let mut uf = AffineUf::new(n_blocks);
    let mut consumed_rows: Vec<usize> = Vec::new();
    let mut eliminated: HashSet<usize> = HashSet::new();
    // Columns fixed by their own bounds: eliminated with no defining row.
    let mut bound_fixed = 0usize;
    if opts.bound_fixed {
        for b in 0..n_blocks {
            if !eliminable(b) || model.variables[b].ub.is_empty() {
                continue;
            }
            let (lo, hi) = (model.variables[b].lb[0], model.variables[b].ub[0]);
            if !(lo.is_finite() && hi.is_finite()) || lo != hi || lo.abs() > MAX_ABS_OFFSET {
                continue;
            }
            if is_integer(model, b) && integral(lo) != Some(lo) {
                continue;
            }
            uf.fixed[b] = Some(lo);
            eliminated.insert(b);
            bound_fixed += 1;
        }
    }

    for (ci, c) in model.constraints.iter().enumerate() {
        if c.sense != ConstraintSense::Eq {
            continue;
        }
        let Some(row) = linear_row(model, c, &leaf_to_block) else {
            continue;
        };
        stats.candidate_rows += 1;

        // Resolve the row into representative space, folding already-fixed
        // representatives into the constant.
        let mut merged: Vec<(usize, Parts)> = Vec::with_capacity(2);
        let mut lhs_const = Parts::of(row.constant, 1.0);
        let mut row_max = 0.0f64;
        for &(b, cb) in &row.terms {
            let (root, pc, po) = uf.find(b);
            lhs_const.add(cb, po);
            let a = cb * pc;
            row_max = row_max.max(a.abs());
            if let Some(v) = uf.fixed[root] {
                lhs_const.add(a, v);
            } else if let Some(slot) = merged.iter_mut().find(|(r, _)| *r == root) {
                slot.1.add(cb, pc);
            } else {
                merged.push((root, Parts::of(cb, pc)));
            }
        }
        let mut rterms: Vec<(usize, f64)> =
            (merged.iter().map(|(root, p)| (*root, p.factor()))).collect();
        // Taken off before the sum is rounded, as in [`cancelled_row`].
        lhs_const.add(-1.0, c.rhs);
        let r = -lhs_const.number();
        let lost = lhs_const.unwritable() && lhs_const.exact.lo.abs() > RESIDUAL_ROOM;
        if !r.is_finite() || !row_max.is_finite() || lost {
            stats.pivots_rejected += 1;
            continue;
        }
        // A merged coefficient of *exactly* zero is a structural absence and is
        // safe to drop; a near-zero one is a cancellation residual that must be
        // kept so the relative pivot guard below can reject it.
        rterms.retain(|(_, a)| *a != 0.0);

        match rterms.len() {
            // Constant relation: redundant or infeasible; either way the row
            // stays and FBBT decides.
            0 => stats.cycles_rejected += 1,
            1 => {
                let (root, a) = rterms[0];
                if a.abs() < MIN_PIVOT_ABS || a.abs() < PIVOT_REL * row_max {
                    stats.pivots_rejected += 1;
                    continue;
                }
                let mut v = r / a;
                if !v.is_finite() || v.abs() > MAX_ABS_OFFSET {
                    stats.growth_rejected += 1;
                    continue;
                }
                if !eliminable(root) || eliminated.contains(&root) {
                    stats.ineligible_rejected += 1;
                    continue;
                }
                if is_integer(model, root) {
                    // A fractional value for an integer column is an infeasible
                    // row: keep it, and leave the proof to FBBT.
                    match integral(v) {
                        Some(k) => v = k,
                        None => {
                            stats.ineligible_rejected += 1;
                            continue;
                        }
                    }
                }
                uf.fixed[root] = Some(v);
                eliminated.insert(root);
                consumed_rows.push(ci);
            }
            2 => {
                let (root_p, a) = rterms[0];
                let (root_q, b) = rterms[1];
                // An orientation `(elim, pivot, keep, other)` is admissible when the
                // eliminated column may be mapped affinely, both coefficients pass
                // the pivot guards, and an integer column keeps integrality implied.
                let orient = |e: usize, pivot: f64, k: usize, other: f64| -> Option<(f64, f64)> {
                    // The class rule covers the columns `e` already stands for too.
                    let allowed = match &occ {
                        Some(o) => eliminable(e) && o.disjoint(e, k),
                        None => eliminable_affine(e),
                    };
                    if !allowed || eliminated.contains(&e) {
                        return None;
                    }
                    // The kept column's coefficient must not be noise either: with
                    // `|other| <= MIN_PIVOT_ABS` (HiGHS's `small_matrix_value`,
                    // `HighsOptions.h:787`) the multiplier `m` is noise, and
                    // transferring the eliminated column's box onto the kept one
                    // divides the offset's round-off by it (#2362 sweep).
                    if pivot.abs() < MIN_PIVOT_ABS
                        || pivot.abs() < PIVOT_REL * row_max
                        || other.abs() <= MIN_PIVOT_ABS
                    {
                        return None;
                    }
                    // x_e = m·x_k + q
                    let m = -other / pivot;
                    let q = r / pivot;
                    if !m.is_finite() || !q.is_finite() || m == 0.0 {
                        return None;
                    }
                    // A column inside a nonlinear term keeps its scale: `x = 1e-5 n`
                    // puts 1e-5 into every such term (portfol_roundlot, 2 s -> 22 s).
                    let nonlinear = occ.as_ref().is_some_and(|o| !o.nonlinear[e].is_empty());
                    if nonlinear
                        && !(1.0 / MAX_NONLINEAR_SCALE..=MAX_NONLINEAR_SCALE).contains(&m.abs())
                    {
                        return None;
                    }
                    if is_integer(model, e) {
                        if !is_integer(model, k) {
                            return None;
                        }
                        return Some((integral(m)?, integral(q)?));
                    }
                    Some((m, q))
                };
                let op = orient(root_p, a, root_q, b);
                let oq = orient(root_q, b, root_p, a);
                // Prefer eliminating the block with the larger coefficient
                // (multiplier <= 1), subject to admissibility; ties on block index.
                // A column that is linear everywhere goes before one that is not:
                // mapping `z` in `z * y` onto `x + 150` makes a product of a clean
                // monomial (MINLPLib wager, #2892).
                let linear = |b: usize| occ.as_ref().is_none_or(|o| o.nonlinear[b].is_empty());
                let pick_p = match (op.is_some(), oq.is_some()) {
                    (true, true) if linear(root_p) != linear(root_q) => linear(root_p),
                    (true, true) => match a.abs().partial_cmp(&b.abs()) {
                        Some(std::cmp::Ordering::Greater) => true,
                        Some(std::cmp::Ordering::Less) => false,
                        _ => root_p < root_q,
                    },
                    (true, false) => true,
                    (false, true) => false,
                    (false, false) => {
                        let any_eligible = (eliminable_affine(root_p)
                            && !eliminated.contains(&root_p))
                            || (eliminable_affine(root_q) && !eliminated.contains(&root_q));
                        if any_eligible {
                            stats.pivots_rejected += 1;
                        } else {
                            stats.ineligible_rejected += 1;
                        }
                        continue;
                    }
                };
                let (elim_root, keep_root, (m, q)) = if pick_p {
                    (root_p, root_q, op.expect("checked"))
                } else {
                    (root_q, root_p, oq.expect("checked"))
                };
                let new_max_coeff = uf.max_coeff[elim_root] * m.abs();
                let new_max_offset = uf.max_offset[elim_root] * m.abs() + q.abs();
                if new_max_coeff > MAX_ABS_COEFF || new_max_offset > MAX_ABS_OFFSET {
                    stats.growth_rejected += 1;
                    continue;
                }
                uf.parent[elim_root] = keep_root;
                uf.coeff[elim_root] = m;
                uf.offset[elim_root] = q;
                uf.max_coeff[keep_root] = uf.max_coeff[keep_root].max(new_max_coeff);
                uf.max_offset[keep_root] = uf.max_offset[keep_root].max(new_max_offset);
                eliminated.insert(elim_root);
                consumed_rows.push(ci);
                if let Some(o) = occ.as_mut() {
                    o.merge(elim_root, keep_root);
                }
            }
            _ => stats.cycles_rejected += 1,
        }
    }

    if eliminated.is_empty() {
        return (model.clone(), stats);
    }

    // ── Resolve every eliminated block to a direct definition ──────────
    let mut lb: Vec<f64> = Vec::with_capacity(n_blocks);
    let mut ub: Vec<f64> = Vec::with_capacity(n_blocks);
    for v in &model.variables {
        if v.size == 1 && !v.lb.is_empty() && !v.ub.is_empty() {
            lb.push(v.lb[0]);
            ub.push(v.ub[0]);
        } else {
            lb.push(f64::NEG_INFINITY);
            ub.push(f64::INFINITY);
        }
    }

    let mut elim_sorted: Vec<usize> = eliminated.iter().copied().collect();
    elim_sorted.sort_unstable();
    let mut records: Vec<SubstitutionRecord> = Vec::with_capacity(elim_sorted.len());
    for &e in &elim_sorted {
        let (root, c, o) = uf.find(e);
        let (elo, ehi) = (model.variables[e].lb[0], model.variables[e].ub[0]);
        let def = if let Some(v) = uf.fixed[root] {
            let val = c * v + o;
            if !val.is_finite() {
                return abort(model, stats, "non-finite fixed value");
            }
            let slack = FEAS_TOL * (1.0 + val.abs());
            if val < elo - slack || val > ehi + slack {
                stats.infeasible_detected = true;
                return (model.clone(), stats);
            }
            SubstDef::Fixed(val)
        } else {
            if !c.is_finite() || !o.is_finite() || c == 0.0 {
                return abort(model, stats, "non-finite affine definition");
            }
            // A chain of admissible multipliers can still compose to a noise
            // coefficient; the box transfer below would divide `o`'s round-off by it.
            if c.abs() <= MIN_PIVOT_ABS {
                return abort(model, stats, "noise composite coefficient");
            }
            // Transfer x_e ∈ [l_e, u_e] onto the source exactly:
            //   x_root = (x_e − o) / c
            let (tlo, thi) = scale_interval(1.0 / c, elo - o, ehi - o);
            if tlo.is_nan() || thi.is_nan() {
                return abort(model, stats, "non-finite transferred bound");
            }
            // An integer root only takes integral values: round the transferred
            // interval inward, with the same relative slack as the checks here.
            let (tlo, thi) = if is_integer(model, root) {
                (
                    (tlo - FEAS_TOL * (1.0 + tlo.abs())).ceil(),
                    (thi + FEAS_TOL * (1.0 + thi.abs())).floor(),
                )
            } else {
                (tlo, thi)
            };
            if tlo > lb[root] {
                lb[root] = tlo;
            }
            if thi < ub[root] {
                ub[root] = thi;
            }
            if lb[root] > ub[root] + FEAS_TOL * (1.0 + lb[root].abs()) {
                stats.infeasible_detected = true;
                return (model.clone(), stats);
            }
            SubstDef::Affine {
                source_block: root,
                coeff: c,
                offset: o,
            }
        };
        records.push(SubstitutionRecord {
            eliminated_block: e,
            def,
        });
    }

    // A representative named as an Affine source must survive. Check, don't
    // trust: a violation would make postsolve read an unassigned slot.
    for rec in &records {
        if let SubstDef::Affine { source_block, .. } = rec.def {
            if eliminated.contains(&source_block) {
                return abort(model, stats, "affine source was itself eliminated");
            }
        }
    }

    let mut block_map: Vec<Option<usize>> = Vec::with_capacity(n_blocks);
    let mut next = 0usize;
    for b in 0..n_blocks {
        if eliminated.contains(&b) {
            block_map.push(None);
        } else {
            block_map.push(Some(next));
            next += 1;
        }
    }

    let drop_rows: HashSet<usize> = consumed_rows.iter().copied().collect();
    assert_eq!(
        drop_rows.len() + bound_fixed,
        records.len(),
        "substitution invariant: exactly one dropped equality per eliminated block \
         that its bounds do not fix"
    );

    let Some((new_model, residuals_dropped, rows_cancelled)) = rewrite_model(
        model,
        &records,
        &drop_rows,
        &block_map,
        &block_to_leaf,
        &lb,
        &ub,
        &HashMap::new(),
    ) else {
        return abort(model, stats, ROUNDED);
    };

    stats.variables_eliminated = records.len();
    stats.equalities_dropped = drop_rows.len();
    stats.records = records;
    stats.block_map = block_map;
    stats.residuals_dropped = residuals_dropped;
    stats.rows_cancelled = rows_cancelled;
    (new_model, stats)
}

fn is_integer(model: &ModelRepr, b: usize) -> bool {
    model.variables[b].var_type != VarType::Continuous
}

/// `v` snapped to the nearest integer when it is one up to round-off, else `None`.
fn integral(v: f64) -> Option<f64> {
    let k = v.round();
    if (v - k).abs() <= INTEGRAL_TOL * (1.0 + v.abs()) {
        Some(k)
    } else {
        None
    }
}

fn abort(
    model: &ModelRepr,
    mut stats: SubstitutionStats,
    why: &str,
) -> (ModelRepr, SubstitutionStats) {
    stats.aborted = Some(why.to_string());
    stats.variables_eliminated = 0;
    stats.equalities_dropped = 0;
    stats.records.clear();
    stats.block_map = (0..model.variables.len()).map(Some).collect();
    (model.clone(), stats)
}

/// Iterate [`substitute_variables`] and [`multiaggregate_singletons`] until
/// neither reduces anything, at most `max_sweeps` rounds. Each pass that
/// eliminates something is one entry of the chain.
///
/// Later sweeps find definitions the first cannot: a row with three variables
/// two of which land in the same class resolves to a doubleton only after the
/// first sweep's rewrite.
///
/// Returns `(models, chain)` where `chain[i]` is sweep `i`'s stats, `models[i]`
/// is the model that sweep consumed, and `models[chain.len()]` is the final
/// reduced model. [`postsolve_chain`] inverts the sweeps in reverse order.
///
/// Only the final model is whole: every earlier one keeps just its variable
/// table, which is all [`postsolve_point`] reads. Holding each intermediate
/// whole cost 5.7 GB peak on MINLPLib acopf_caseactivsg25k_qcqp, whose solve
/// alone peaks at 3.9 GB.
pub fn substitute_to_fixpoint(
    model: &ModelRepr,
    max_sweeps: usize,
) -> (Vec<ModelRepr>, Vec<SubstitutionStats>) {
    substitute_to_fixpoint_until(model, max_sweeps, None)
}

/// [`substitute_to_fixpoint`] with a wall-clock deadline: a pass that would
/// start after `deadline` does not run. Every prefix of the chain is an exact
/// reduction, so stopping early is sound; it only reduces less.
pub fn substitute_to_fixpoint_until(
    model: &ModelRepr,
    max_sweeps: usize,
    deadline: Option<crate::clock::Instant>,
) -> (Vec<ModelRepr>, Vec<SubstitutionStats>) {
    substitute_to_fixpoint_with(model, max_sweeps, deadline, SubstOptions::default())
}

/// [`substitute_to_fixpoint_until`], with `opts` passed to
/// [`substitute_variables_with`] on every sweep.
pub fn substitute_to_fixpoint_with(
    model: &ModelRepr,
    max_sweeps: usize,
    deadline: Option<crate::clock::Instant>,
    opts: SubstOptions,
) -> (Vec<ModelRepr>, Vec<SubstitutionStats>) {
    let expired = || crate::clock::over(deadline);
    let mut history: Vec<ModelRepr> = Vec::new();
    let mut chain: Vec<SubstitutionStats> = Vec::new();
    let mut current: Option<ModelRepr> = None;
    'sweeps: for _ in 0..max_sweeps {
        let mut progress = false;
        for pass in 0..2 {
            if expired() {
                break 'sweeps;
            }
            let src = current.as_ref().unwrap_or(model);
            let (next, st) = if pass == 0 {
                substitute_variables_with(src, opts)
            } else {
                multiaggregate(src, opts.objective_range)
            };
            if st.variables_eliminated > 0 {
                history.push(variables_only(src));
                current = Some(next);
                chain.push(st);
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    history.push(current.unwrap_or_else(|| model.clone()));
    (history, chain)
}

/// `model`'s variable table alone: an empty arena, no rows.
fn variables_only(model: &ModelRepr) -> ModelRepr {
    ModelRepr {
        arena: ExprArena::new(),
        objective: ExprId(0),
        objective_sense: model.objective_sense,
        constraints: Vec::new(),
        variables: model.variables.clone(),
        n_vars: model.n_vars,
    }
}

/// Lift a reduced-model point back to the original variable space.
///
/// `x_red` is a flat scalar vector over `reduced.n_vars`; the result is a flat
/// vector over `original.n_vars`. Because every `Affine` source is a
/// *surviving* block, one pass suffices — no topological ordering is needed.
pub fn postsolve_point(
    original: &ModelRepr,
    reduced: &ModelRepr,
    stats: &SubstitutionStats,
    x_red: &[f64],
) -> Result<Vec<f64>, String> {
    if x_red.len() != reduced.n_vars {
        return Err(format!(
            "postsolve: point has {} entries, reduced model has {} scalar vars",
            x_red.len(),
            reduced.n_vars
        ));
    }
    if stats.block_map.len() != original.variables.len() {
        return Err("postsolve: block_map length does not match the original model".to_string());
    }
    let mut out = vec![f64::NAN; original.n_vars];
    for (b, slot) in stats.block_map.iter().enumerate() {
        let Some(nb) = slot else { continue };
        let ov = &original.variables[b];
        let nv = reduced
            .variables
            .get(*nb)
            .ok_or_else(|| format!("postsolve: reduced block {nb} is out of range"))?;
        if ov.size != nv.size {
            return Err(format!(
                "postsolve: block {b} changed size during substitution"
            ));
        }
        out[ov.offset..ov.offset + ov.size].copy_from_slice(&x_red[nv.offset..nv.offset + nv.size]);
    }
    for rec in &stats.records {
        let ov = &original.variables[rec.eliminated_block];
        let v = match rec.def {
            SubstDef::Fixed(v) => v,
            SubstDef::Affine {
                source_block,
                coeff,
                offset,
            } => {
                let s = out[original.variables[source_block].offset];
                if s.is_nan() {
                    return Err(format!(
                        "postsolve: source block {source_block} was not recovered before use"
                    ));
                }
                coeff * s + offset
            }
            SubstDef::Linear { ref terms, offset } => {
                let mut acc = offset;
                for &(sb, c) in terms {
                    let s = out[original.variables[sb].offset];
                    if s.is_nan() {
                        return Err(format!(
                            "postsolve: source block {sb} was not recovered before use"
                        ));
                    }
                    acc += c * s;
                }
                acc
            }
        };
        out[ov.offset] = v;
    }
    if let Some(i) = out.iter().position(|v| v.is_nan()) {
        return Err(format!("postsolve: scalar variable {i} was never assigned"));
    }
    Ok(out)
}

/// Invert a whole chain of sweeps produced by [`substitute_to_fixpoint`].
///
/// `models[i]` is the model that sweep `i` consumed; `models[chain.len()]` is
/// the final reduced model. Sweeps are inverted in reverse order.
pub fn postsolve_chain(
    models: &[ModelRepr],
    chain: &[SubstitutionStats],
    x_red: &[f64],
) -> Result<Vec<f64>, String> {
    if models.len() != chain.len() + 1 {
        return Err(format!(
            "postsolve_chain: {} models for {} sweeps (expected {})",
            models.len(),
            chain.len(),
            chain.len() + 1
        ));
    }
    let mut x = x_red.to_vec();
    for i in (0..chain.len()).rev() {
        x = postsolve_point(&models[i], &models[i + 1], &chain[i], &x)?;
    }
    Ok(x)
}

// ─────────────────────────────────────────────────────────────
// Multi-aggregation of column singletons (SCIP's convertLongEquality)
// ─────────────────────────────────────────────────────────────

/// A row replaced by bounds on its surviving terms: `sum(terms) <sense> rhs` for
/// each side. Terms are in input-model block numbering.
struct RangeRow {
    terms: Vec<(usize, f64)>,
    sides: Vec<(ConstraintSense, f64)>,
}

/// Build `offset + sum(coeff * x[block])` over surviving blocks in `arena`.
fn linear_expr(
    arena: &mut ExprArena,
    survivor_node: &HashMap<usize, ExprId>,
    terms: &[(usize, f64)],
    offset: f64,
) -> ExprId {
    let mut acc: Option<ExprId> = None;
    for &(b, c) in terms {
        let src = survivor_node[&b];
        let t = if c == 1.0 {
            src
        } else {
            let k = arena.add(ExprNode::Constant(c));
            arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: k,
                right: src,
            })
        };
        acc = Some(match acc {
            None => t,
            Some(a) => arena.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: a,
                right: t,
            }),
        });
    }
    match acc {
        None => arena.add(ExprNode::Constant(offset)),
        Some(a) if offset != 0.0 => {
            let k = arena.add(ExprNode::Constant(offset));
            arena.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: a,
                right: k,
            })
        }
        Some(a) => a,
    }
}

/// Multi-aggregate column singletons out of linear equalities. Pure function.
///
/// A port of the multi-aggregation in SCIP's linear constraint handler
/// (`convertLongEquality`, `cons_linear.c`): in an equality
/// `a_x·x + sum_j a_j·y_j + k == r` with at least three columns, a column `x`
/// that occurs in **no other row** is replaced by
/// `x = (r − k − sum_j a_j·y_j) / a_x` wherever else it occurs (the objective,
/// where it may occur only linearly), and the equality becomes bounds on the
/// remaining terms: `x ∈ [l, u]` ⇔ `sum_j a_j·y_j ∈ (r − k) − a_x·[l, u]`. An
/// infinite side is dropped, so an implied-free `x` removes the row with it.
///
/// Exact, as the doubleton pass is: the row's feasible set in the surviving
/// columns is unchanged, and a reduced point lifts to the original through the
/// definition. Conditions, as in SCIP: `x` is continuous, or integer with
/// integrality implied (every other column integer, every `a_j / a_x` and
/// `(r − k) / a_x` integral); `max_j |a_j| / |a_x| <= MAX_MULTAGGR_QUOT`
/// (`maxmultaggrquot`); `x` occurs only in linear positions. Among candidates
/// the largest `|a_x|` wins, ties on the lower block index; one per row.
pub fn multiaggregate_singletons(model: &ModelRepr) -> (ModelRepr, SubstitutionStats) {
    multiaggregate(model, false)
}

/// [`multiaggregate_singletons`], under [`SubstOptions::objective_range`] if `keep_range`.
fn multiaggregate(model: &ModelRepr, keep_range: bool) -> (ModelRepr, SubstitutionStats) {
    let n_blocks = model.variables.len();
    let mut stats = SubstitutionStats {
        block_map: (0..n_blocks).map(Some).collect(),
        ..Default::default()
    };
    let (leaf_to_block, block_to_leaf, aliased) = scalar_leaf_maps(model);
    if leaf_to_block.is_empty() {
        return (model.clone(), stats);
    }
    let nonlinear = nonlinear_blocks(model, &leaf_to_block);
    let rows_of = row_counts(model, &leaf_to_block);

    let mut records: Vec<SubstitutionRecord> = Vec::new();
    let mut range_rows: HashMap<usize, RangeRow> = HashMap::new();
    let mut eliminated: HashSet<usize> = HashSet::new();
    let mut rows_dropped = 0usize;
    let mut cost = keep_range.then(|| LinearCost::of(model, &leaf_to_block));

    for (ci, c) in model.constraints.iter().enumerate() {
        if c.sense != ConstraintSense::Eq {
            continue;
        }
        let Some(row) = linear_row(model, c, &leaf_to_block) else {
            continue;
        };
        if row.terms.len() < 3 {
            continue;
        }
        stats.candidate_rows += 1;
        let r = c.rhs - row.constant;
        let row_max = row.terms.iter().fold(0.0f64, |m, t| m.max(t.1.abs()));
        if !r.is_finite() || !row_max.is_finite() {
            stats.pivots_rejected += 1;
            continue;
        }
        let mut best: Option<(usize, f64)> = None;
        let mut any_singleton = false;
        for &(b, a) in &row.terms {
            let v = &model.variables[b];
            if v.size != 1
                || v.lb.is_empty()
                || aliased.contains(&b)
                || !block_to_leaf.contains_key(&b)
            {
                continue;
            }
            if nonlinear.contains(&b) || rows_of[b] != 1 || eliminated.contains(&b) {
                continue;
            }
            any_singleton = true;
            if a.abs() < MIN_PIVOT_ABS || row_max / a.abs() > MAX_MULTAGGR_QUOT {
                continue;
            }
            if is_integer(model, b) {
                let implied =
                    row.terms.iter().all(|&(j, aj)| {
                        j == b || (is_integer(model, j) && integral(aj / a).is_some())
                    }) && integral(r / a).is_some();
                if !implied {
                    continue;
                }
            }
            if (cost.as_ref()).is_some_and(|k| k.loses_range(model, b, a, &row.terms, r)) {
                continue;
            }
            let better = match best {
                None => true,
                Some((bb, ba)) => a.abs() > ba.abs() || (a.abs() == ba.abs() && b < bb),
            };
            if better {
                best = Some((b, a));
            }
        }
        let Some((x, ax)) = best else {
            if any_singleton {
                stats.pivots_rejected += 1;
            } else {
                stats.ineligible_rejected += 1;
            }
            continue;
        };
        let others: Vec<(usize, f64)> =
            row.terms.iter().copied().filter(|&(j, _)| j != x).collect();
        let mut def_terms: Vec<(usize, f64)> =
            others.iter().map(|&(j, aj)| (j, -aj / ax)).collect();
        let mut offset = r / ax;
        if is_integer(model, x) {
            for t in def_terms.iter_mut() {
                t.1 = integral(t.1).expect("checked above");
            }
            offset = integral(offset).expect("checked above");
        }
        if !offset.is_finite()
            || offset.abs() > MAX_ABS_OFFSET
            || def_terms
                .iter()
                .any(|t| !t.1.is_finite() || t.1.abs() > MAX_ABS_COEFF)
        {
            stats.growth_rejected += 1;
            continue;
        }
        // sum_j a_j·y_j = r − a_x·x, x ∈ [l, u].
        let (l, u) = (model.variables[x].lb[0], model.variables[x].ub[0]);
        let at = |xv: f64| (r - ax * xv, xv);
        // A side that rounding moves by more than nothing is rounded away from the row.
        let out = |(side, xv): (f64, f64), away: fn(f64) -> f64| {
            let mut sum = Sum::new(r);
            sum.add_prod(-ax, xv);
            if ((side - sum.hi) - sum.lo).abs() <= NEGLIGIBLE {
                side
            } else {
                away(sum.hi)
            }
        };
        let (lo, hi) = {
            let fl = l.is_finite() && l.abs() < INF_BOUND;
            let fu = u.is_finite() && u.abs() < INF_BOUND;
            let (pl, pu) = (fl.then(|| at(l)), fu.then(|| at(u)));
            let (lo, hi) = if ax > 0.0 { (pu, pl) } else { (pl, pu) };
            (lo.map(|s| out(s, next_down)), hi.map(|s| out(s, next_up)))
        };
        let mut sides: Vec<(ConstraintSense, f64)> = Vec::with_capacity(2);
        match (lo, hi) {
            (Some(a), Some(b)) if a == b => sides.push((ConstraintSense::Eq, a)),
            (lo, hi) => {
                if let Some(a) = lo {
                    sides.push((ConstraintSense::Ge, a));
                }
                if let Some(b) = hi {
                    sides.push((ConstraintSense::Le, b));
                }
            }
        }
        if sides.iter().any(|s| !s.1.is_finite()) {
            stats.growth_rejected += 1;
            continue;
        }
        if let Some(cost) = &mut cost {
            cost.replace(x, &def_terms);
        }
        if sides.is_empty() {
            rows_dropped += 1;
        }
        eliminated.insert(x);
        records.push(SubstitutionRecord {
            eliminated_block: x,
            def: SubstDef::Linear {
                terms: def_terms,
                offset,
            },
        });
        range_rows.insert(
            ci,
            RangeRow {
                terms: others,
                sides,
            },
        );
    }

    if records.is_empty() {
        return (model.clone(), stats);
    }
    // Sources survive by construction (each is in the row that eliminated `x`,
    // so it is not a singleton of another row); check, don't trust.
    for rec in &records {
        if let SubstDef::Linear { ref terms, .. } = rec.def {
            if terms.iter().any(|(j, _)| eliminated.contains(j)) {
                return abort(
                    model,
                    stats,
                    "multi-aggregation source was itself eliminated",
                );
            }
        }
    }
    records.sort_by_key(|r| r.eliminated_block);
    let mut block_map: Vec<Option<usize>> = Vec::with_capacity(n_blocks);
    let mut next = 0usize;
    for b in 0..n_blocks {
        if eliminated.contains(&b) {
            block_map.push(None);
        } else {
            block_map.push(Some(next));
            next += 1;
        }
    }
    let lb: Vec<f64> = vec![f64::NEG_INFINITY; n_blocks];
    let ub: Vec<f64> = vec![f64::INFINITY; n_blocks];
    let Some((new_model, residuals_dropped, rows_cancelled)) = rewrite_model(
        model,
        &records,
        &HashSet::new(),
        &block_map,
        &block_to_leaf,
        &lb,
        &ub,
        &range_rows,
    ) else {
        return abort(model, stats, ROUNDED);
    };
    stats.variables_eliminated = records.len();
    stats.equalities_dropped = rows_dropped;
    stats.records = records;
    stats.block_map = block_map;
    stats.residuals_dropped = residuals_dropped;
    stats.rows_cancelled = rows_cancelled;
    (new_model, stats)
}

/// What the objective, as a minimum, has of each block as `coefficient * block` in its sum.
struct LinearCost(HashMap<usize, f64>);

impl LinearCost {
    fn of(model: &ModelRepr, leaf_to_block: &HashMap<ExprId, usize>) -> LinearCost {
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let number = |id: ExprId| match model.arena.get(id) {
            ExprNode::Constant(v) => Some(*v),
            _ => None,
        };
        let mut cost = HashMap::new();
        // The factors of the nodes still to be read. A node comes after its operands in the
        // arena, so that taking the last one first reads each once.
        let mut open = BTreeMap::from([(model.objective.0, sign)]);
        while let Some((id, f)) = open.pop_last() {
            let mut add = |id: ExprId, f: f64| *open.entry(id.0).or_insert(0.0) += f;
            if let Some(&b) = leaf_to_block.get(&ExprId(id)) {
                *cost.entry(b).or_insert(0.0) += f;
                continue;
            }
            match model.arena.get(ExprId(id)) {
                ExprNode::SumOver { terms } => terms.iter().for_each(|&t| add(t, f)),
                ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand,
                } => add(*operand, -f),
                ExprNode::BinaryOp { op, left, right } => match op {
                    BinOp::Add => [*left, *right].into_iter().for_each(|t| add(t, f)),
                    BinOp::Sub => {
                        add(*left, f);
                        add(*right, -f);
                    }
                    BinOp::Mul => match (number(*left), number(*right)) {
                        (Some(k), _) => add(*right, f * k),
                        (_, Some(k)) => add(*left, f * k),
                        _ => {}
                    },
                    BinOp::Div => {
                        if let Some(k) = number(*right).filter(|k| *k != 0.0) {
                            add(*left, f / k);
                        }
                    }
                    BinOp::Pow => {}
                },
                _ => {}
            }
        }
        LinearCost(cost)
    }

    /// Whether the least that the columns of the row `sum of terms = r` can add to the
    /// objective over their box is less with `x`, whose coefficient is `ax`, written as the
    /// others. What has no end with `x` has none to lose.
    fn loses_range(
        &self,
        model: &ModelRepr,
        x: usize,
        ax: f64,
        terms: &[(usize, f64)],
        r: f64,
    ) -> bool {
        let of = |b: usize| self.0.get(&b).copied().unwrap_or(0.0);
        let k = of(x);
        if k == 0.0 {
            return false;
        }
        let least = |b: usize, f: f64| {
            let v = &model.variables[b];
            let end = if f > 0.0 { v.lb.first() } else { v.ub.first() };
            match end {
                _ if f == 0.0 => 0.0,
                Some(e) if e.abs() < INF_BOUND => f * e,
                _ => f64::NEG_INFINITY,
            }
        };
        let (mut before, mut after) = (least(x, k), k * r / ax);
        let mut size = before.abs() + after.abs();
        for &(j, a) in terms.iter().filter(|t| t.0 != x) {
            let (old, new) = (least(j, of(j)), least(j, of(j) - k * a / ax));
            (before, after) = (before + old, after + new);
            size += old.abs() + new.abs();
        }
        // Apart by no more than rounding is as good.
        before.is_finite() && (after == f64::NEG_INFINITY || after < before - 1e-9 * size)
    }

    fn replace(&mut self, x: usize, by: &[(usize, f64)]) {
        let k = self.0.remove(&x).unwrap_or(0.0);
        if k != 0.0 {
            by.iter()
                .for_each(|&(j, a)| *self.0.entry(j).or_insert(0.0) += k * a);
        }
    }
}

/// For each block, the number of constraints whose body references it.
fn row_counts(model: &ModelRepr, leaf_to_block: &HashMap<ExprId, usize>) -> Vec<usize> {
    let mut count = vec![0usize; model.variables.len()];
    let mut seen: HashSet<usize> = HashSet::new();
    let mut blocks: HashSet<usize> = HashSet::new();
    for c in &model.constraints {
        seen.clear();
        blocks.clear();
        let mut stack = vec![c.body];
        while let Some(id) = stack.pop() {
            if !seen.insert(id.0) {
                continue;
            }
            let node = model.arena.get(id);
            if let ExprNode::Variable { index, .. } = node {
                // A non-scalar block counts too, so an array leaf that covers a
                // scalar block can never hide an occurrence.
                if let Some(&b) = leaf_to_block.get(&id) {
                    blocks.insert(b);
                } else if *index < count.len() {
                    blocks.insert(*index);
                }
            }
            stack.extend(children(node));
        }
        for &b in &blocks {
            count[b] += 1;
        }
    }
    count
}

// ─────────────────────────────────────────────────────────────
// Row extraction
// ─────────────────────────────────────────────────────────────

pub(super) struct LinearRow {
    /// `(block_index, coefficient)` in polynomial order, distinct blocks.
    pub(super) terms: Vec<(usize, f64)>,
    pub(super) constant: f64,
}

/// Extract a linear row over scalar variable blocks, or `None`.
pub(super) fn linear_row(
    model: &ModelRepr,
    c: &ConstraintRepr,
    leaf_to_block: &HashMap<ExprId, usize>,
) -> Option<LinearRow> {
    if !c.rhs.is_finite() {
        return None;
    }
    let poly = try_polynomial(&model.arena, c.body)?;
    if poly.max_total_degree() != 1 {
        return None;
    }
    if poly.monomials.is_empty() || poly.monomials.len() > MAX_ROW_TERMS {
        return None;
    }
    if !poly.constant.is_finite() {
        return None;
    }
    let mut terms: Vec<(usize, f64)> = Vec::with_capacity(poly.monomials.len());
    for m in &poly.monomials {
        if m.factors.len() != 1 || m.factors[0].1 != 1 {
            return None;
        }
        let block = *leaf_to_block.get(&m.factors[0].0)?;
        if m.coeff == 0.0 || !m.coeff.is_finite() {
            return None;
        }
        terms.push((block, m.coeff));
    }
    Some(LinearRow {
        terms,
        constant: poly.constant,
    })
}

/// `(leaf -> block, block -> canonical leaf, aliased blocks)` for scalar
/// variable blocks. A block with more than one `Variable` leaf is *aliased*:
/// it is still renumbered, but never eliminated. Its canonical (lowest-id)
/// leaf is retained so it can still serve as a substitution source.
pub(super) type LeafMaps = (
    HashMap<ExprId, usize>,
    HashMap<usize, ExprId>,
    HashSet<usize>,
);

///
/// A block of one element that has a shape is among them if every use of it is `x[0]`: its
/// replacement is a scalar.
pub(super) fn scalar_leaf_maps(model: &ModelRepr) -> LeafMaps {
    let whole = blocks_used_whole(model);
    let mut leaf_to_block: HashMap<ExprId, usize> = HashMap::new();
    let mut block_to_leaf: HashMap<usize, ExprId> = HashMap::new();
    let mut aliased: HashSet<usize> = HashSet::new();
    for nid in 0..model.arena.len() {
        let id = ExprId(nid);
        if let ExprNode::Variable { index, size, .. } = model.arena.get(id) {
            if *size != 1 || *index >= model.variables.len() || model.variables[*index].size != 1 {
                continue;
            }
            if whole.contains(index) {
                continue;
            }
            leaf_to_block.insert(id, *index);
            // Ascending scan ⇒ the first insert is the lowest node id.
            if block_to_leaf.insert(*index, id).is_some() {
                aliased.insert(*index);
                // Restore the lowest-id canonical leaf.
                block_to_leaf.insert(*index, first_leaf_of(model, *index));
            }
        }
    }
    (leaf_to_block, block_to_leaf, aliased)
}

/// Whether `index` picks the one element of an array of `rank` axes.
fn is_element(index: &IndexSpec, rank: usize) -> bool {
    match index {
        IndexSpec::Scalar(_) => rank == 1,
        IndexSpec::Tuple(v) => v.len() == rank,
        IndexSpec::Multi(_) | IndexSpec::Gather { .. } => false,
    }
}

/// Blocks of one element with a shape that are used other than as `x[0]`.
fn blocks_used_whole(model: &ModelRepr) -> HashSet<usize> {
    let mut out = HashSet::new();
    if !(model.variables.iter()).any(|v| v.size == 1 && !v.shape.is_empty()) {
        return out;
    }
    let arena = &model.arena;
    let mut note = |id: ExprId| {
        if let ExprNode::Variable { index, shape, .. } = arena.get(id) {
            if !shape.is_empty() {
                out.insert(*index);
            }
        }
    };
    note(model.objective);
    model.constraints.iter().for_each(|c| note(c.body));
    for node in (0..arena.len()).map(|i| arena.get(ExprId(i))) {
        match node {
            ExprNode::Index { base, index } => match arena.get(*base) {
                ExprNode::Variable { shape, .. } if is_element(index, shape.len()) => {}
                _ => note(*base),
            },
            _ => children(node).into_iter().for_each(&mut note),
        }
    }
    out
}

/// Scalar blocks with an occurrence inside a nonlinear subexpression of a row or
/// the objective. A position is linear when every node above it, up to the root,
/// is a sum, a difference, a negation, a product with a constant operand, or a
/// division by a constant; anything else (and any node this does not recognise)
/// counts as nonlinear, so an unrecognised form can only forbid an elimination.
fn nonlinear_blocks(model: &ModelRepr, leaf_to_block: &HashMap<ExprId, usize>) -> HashSet<usize> {
    let mut roots: Vec<ExprId> = model.constraints.iter().map(|c| c.body).collect();
    roots.push(model.objective);
    let mut out = HashSet::new();
    visit_positions(model, &roots, |id, lin| {
        if !lin {
            if let Some(&b) = leaf_to_block.get(&id) {
                out.insert(b);
            }
        }
    });
    out
}

/// The rows each class of columns occurs in, for `SubstOptions::nonlinear_disjoint`.
struct Occurrences {
    /// Sorted row numbers per block (the objective is row `constraints.len()`).
    any: Vec<Vec<usize>>,
    /// The subset where the block sits inside a nonlinear subexpression.
    nonlinear: Vec<Vec<usize>>,
}

impl Occurrences {
    fn new(model: &ModelRepr, leaf_to_block: &HashMap<ExprId, usize>) -> Self {
        let n = model.variables.len();
        let mut any = vec![Vec::new(); n];
        let mut nonlinear = vec![Vec::new(); n];
        let roots = model.constraints.iter().map(|c| c.body);
        for (row, root) in roots.chain(std::iter::once(model.objective)).enumerate() {
            visit_positions(model, &[root], |id, lin| {
                // An array leaf counts for its whole block, as in `row_counts`.
                let ExprNode::Variable { index, .. } = model.arena.get(id) else {
                    return;
                };
                let b = leaf_to_block.get(&id).copied().unwrap_or(*index);
                if b >= n {
                    return;
                }
                let note = |v: &mut Vec<usize>| {
                    if v.last() != Some(&row) {
                        v.push(row);
                    }
                };
                note(&mut any[b]);
                if !lin {
                    note(&mut nonlinear[b]);
                }
            });
        }
        Self { any, nonlinear }
    }

    /// Whether class `e` may be replaced by class `k`: `e` is linear everywhere (the
    /// default rule), or no row holds both with either of them nonlinear.
    fn disjoint(&self, e: usize, k: usize) -> bool {
        fn meet(a: &[usize], b: &[usize]) -> bool {
            let (mut i, mut j) = (0, 0);
            while i < a.len() && j < b.len() {
                match a[i].cmp(&b[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => return true,
                }
            }
            false
        }
        self.nonlinear[e].is_empty()
            || !(meet(&self.nonlinear[e], &self.any[k]) || meet(&self.any[e], &self.nonlinear[k]))
    }

    /// Class `e` now stands for columns of class `k`.
    fn merge(&mut self, e: usize, k: usize) {
        for set in [&mut self.any, &mut self.nonlinear] {
            let mut moved = std::mem::take(&mut set[e]);
            set[k].append(&mut moved);
            set[k].sort_unstable();
            set[k].dedup();
        }
    }
}

/// Call `leaf(id, linear)` for every variable leaf under `roots`, with whether its
/// position is linear (see [`nonlinear_blocks`]).
fn visit_positions(model: &ModelRepr, roots: &[ExprId], mut leaf: impl FnMut(ExprId, bool)) {
    let arena = &model.arena;
    let is_const = |id: ExprId| {
        matches!(
            arena.get(id),
            ExprNode::Constant(_) | ExprNode::ConstantArray(_, _) | ExprNode::Parameter { .. }
        )
    };
    let mut seen: HashSet<(usize, bool)> = HashSet::new();
    let mut stack: Vec<(ExprId, bool)> = roots.iter().map(|&r| (r, true)).collect();
    while let Some((id, lin)) = stack.pop() {
        if !seen.insert((id.0, lin)) {
            continue;
        }
        let node = arena.get(id);
        match node {
            ExprNode::Variable { .. } => leaf(id, lin),
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add | BinOp::Sub => {
                    stack.push((*left, lin));
                    stack.push((*right, lin));
                }
                BinOp::Mul if is_const(*left) => stack.push((*right, lin)),
                BinOp::Mul if is_const(*right) => stack.push((*left, lin)),
                BinOp::Div if is_const(*right) => stack.push((*left, lin)),
                _ => {
                    stack.push((*left, false));
                    stack.push((*right, false));
                }
            },
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => stack.push((*operand, lin)),
            ExprNode::SumOver { terms } => stack.extend(terms.iter().map(|t| (*t, lin))),
            _ => stack.extend(children(node).into_iter().map(|c| (c, false))),
        }
    }
}

fn first_leaf_of(model: &ModelRepr, block: usize) -> ExprId {
    for nid in 0..model.arena.len() {
        if let ExprNode::Variable { index, size, .. } = model.arena.get(ExprId(nid)) {
            if *index == block && *size == 1 {
                return ExprId(nid);
            }
        }
    }
    unreachable!("block {block} has at least one scalar leaf by construction")
}

// ─────────────────────────────────────────────────────────────
// Single-pass rewrite
// ─────────────────────────────────────────────────────────────

/// The model without the columns of `records`, and how many residuals and rows went.
///
/// `None` where a merged factor cannot be written down ([`CleanRow::rounded`]).
#[allow(clippy::too_many_arguments)]
fn rewrite_model(
    model: &ModelRepr,
    records: &[SubstitutionRecord],
    drop_rows: &HashSet<usize>,
    block_map: &[Option<usize>],
    block_to_leaf: &HashMap<usize, ExprId>,
    lb: &[f64],
    ub: &[f64],
    range_rows: &HashMap<usize, RangeRow>,
) -> Option<(ModelRepr, usize, usize)> {
    let old = &model.arena;
    let mut new = ExprArena::with_capacity(old.len());
    let mut map: Vec<Option<ExprId>> = vec![None; old.len()];

    // Pre-create the `Variable` nodes for surviving scalar blocks so that a
    // substitution can reference its source regardless of node ordering.
    let mut survivor_node: HashMap<usize, ExprId> = HashMap::new();
    for (b, slot) in block_map.iter().enumerate() {
        let Some(nb) = slot else { continue };
        let Some(leaf) = block_to_leaf.get(&b) else {
            continue;
        };
        if let ExprNode::Variable { name, shape, .. } = old.get(*leaf) {
            let id = new.add(ExprNode::Variable {
                name: name.clone(),
                index: *nb,
                size: 1,
                shape: shape.clone(),
            });
            map[leaf.0] = Some(id);
            let element = match shape.len() {
                0 => id,
                rank => new.add(ExprNode::Index {
                    base: id,
                    index: IndexSpec::Tuple(vec![0; rank]),
                }),
            };
            survivor_node.insert(b, element);
        }
    }

    // Build each eliminated block's replacement subtree exactly once. This is
    // what makes the rewrite O(1) per elimination instead of O(rows).
    let mut replacement: HashMap<usize, ExprId> = HashMap::new();
    for rec in records {
        let repl = match rec.def {
            SubstDef::Fixed(v) => new.add(ExprNode::Constant(v)),
            SubstDef::Affine {
                source_block,
                coeff,
                offset,
            } => {
                let src = survivor_node[&source_block];
                let mut t = if coeff == 1.0 {
                    src
                } else {
                    let k = new.add(ExprNode::Constant(coeff));
                    new.add(ExprNode::BinaryOp {
                        op: BinOp::Mul,
                        left: k,
                        right: src,
                    })
                };
                if offset != 0.0 {
                    let k = new.add(ExprNode::Constant(offset));
                    t = new.add(ExprNode::BinaryOp {
                        op: BinOp::Add,
                        left: t,
                        right: k,
                    });
                }
                t
            }
            SubstDef::Linear { ref terms, offset } => {
                linear_expr(&mut new, &survivor_node, terms, offset)
            }
        };
        replacement.insert(rec.eliminated_block, repl);
        if let Some(leaf) = block_to_leaf.get(&rec.eliminated_block) {
            map[leaf.0] = Some(repl);
        }
    }

    let mut rewriter = Rewriter {
        old,
        new,
        map,
        block_map,
        replacement: &replacement,
    };

    let objective = rewriter.rewrite(model.objective);
    let (old_leaf_to_block, _, _) = scalar_leaf_maps(model);
    let defs: HashMap<usize, &SubstDef> = records
        .iter()
        .map(|r| (r.eliminated_block, &r.def))
        .collect();
    let mut residuals_dropped = 0usize;
    let mut rows_cancelled = 0usize;
    let mut constraints: Vec<ConstraintRepr> = Vec::with_capacity(model.constraints.len());
    for (ci, c) in model.constraints.iter().enumerate() {
        if let Some(rr) = range_rows.get(&ci) {
            // The row's surviving terms, bounded by the eliminated column's box.
            for (k, &(sense, rhs)) in rr.sides.iter().enumerate() {
                let body = linear_expr(&mut rewriter.new, &survivor_node, &rr.terms, 0.0);
                let name = match (&c.name, rr.sides.len()) {
                    (Some(n), 1) => Some(n.clone()),
                    (Some(n), _) => Some(format!("{n}_ma{k}")),
                    (None, _) => None,
                };
                constraints.push(ConstraintRepr {
                    body,
                    sense,
                    rhs,
                    name,
                });
            }
            continue;
        }
        if drop_rows.contains(&ci) {
            continue;
        }
        let clean = cancelled_row(model, c, &old_leaf_to_block, &defs, block_map, (lb, ub));
        if let Some(clean) = clean {
            if clean.rounded {
                return None;
            }
            residuals_dropped += clean.residuals;
            if clean.terms.is_empty() && clean.satisfied {
                rows_cancelled += 1;
                continue;
            }
            if !clean.terms.is_empty() {
                let body = linear_expr(&mut rewriter.new, &survivor_node, &clean.terms, 0.0);
                constraints.push(ConstraintRepr {
                    body,
                    sense: c.sense,
                    rhs: clean.rhs,
                    name: c.name.clone(),
                });
                continue;
            }
            // A violated constant relation: keep the row as written, so FBBT
            // reports the infeasibility from the model the user can read.
        }
        constraints.push(ConstraintRepr {
            body: rewriter.rewrite(c.body),
            sense: c.sense,
            rhs: c.rhs,
            name: c.name.clone(),
        });
    }

    let mut variables: Vec<VarInfo> = Vec::with_capacity(model.variables.len());
    let mut running = 0usize;
    for (b, slot) in block_map.iter().enumerate() {
        if slot.is_none() {
            continue;
        }
        let mut v = model.variables[b].clone();
        if v.size == 1 && !v.lb.is_empty() && !v.ub.is_empty() {
            v.lb[0] = v.lb[0].max(lb[b]);
            v.ub[0] = v.ub[0].min(ub[b]);
            // The caller accepted this box as feasible up to its tolerance, but it can
            // still come out crossed by round-off (MINLPLib hda: x210 in
            // [3.93, 3.9299999999999997] after a transfer). Left crossed, the reduced
            // model fails `Model.validate` ("lb > ub"); it is one point, so collapse it.
            if v.lb[0] > v.ub[0] {
                let mid = 0.5 * (v.lb[0] + v.ub[0]);
                v.lb[0] = mid;
                v.ub[0] = mid;
            }
        }
        v.offset = running;
        running += v.size;
        variables.push(v);
    }

    let reduced = ModelRepr {
        arena: rewriter.new,
        objective,
        objective_sense: model.objective_sense,
        constraints,
        variables,
        n_vars: running,
    };
    Some((reduced, residuals_dropped, rows_cancelled))
}

/// A kept linear row resolved into surviving columns with its cancellation
/// residuals removed.
struct CleanRow {
    terms: Vec<(usize, f64)>,
    rhs: f64,
    residuals: usize,
    /// With no terms left: whether the constant relation `0 sense rhs` holds.
    satisfied: bool,
    /// A factor of whole numbers, or their constant, is no floating-point number, and what
    /// rounding takes from it may move the row: `2^53·x + y` at `y = x`. Or a factor is
    /// round-off that matters. There is no such row to write.
    rounded: bool,
}

/// Resolve a kept linear row through the eliminations. `None` when the row is
/// not linear, or its parts add up without a loss of digits and a term
/// survives (the row is then rewritten as written). MINLPLib hda: a splitter `a = b + c` with
/// `b = 0.95·a`, `c = 0.05·a` substituted became `(1 - 0.95 - 0.05)·a == 0`,
/// i.e. `4.2e-17·a == 0`, which FBBT read, exactly, as `a = 0`, cutting off
/// every feasible point. Such a residual is what the decimal numbers leave open
/// ([`Parts::open`]), and is dropped; points are verified on the original. Where the
/// column has no bounds the row could move with it, so the pass is not made: it is as
/// wrong to read the residual as it is to drop it. None of 1549 MINLPLib models has one.
///
/// `(3e12 - 2)·x - 3e12·y - 2·z <= -3.5` at `y = x` has the same ratio and is
/// `-2·x - 2·z <= -3.5`: with the term dropped as one, `min z` was certified a
/// unit too high. Hence the second condition, and a row whose parts cancel is
/// written with their exact totals, for no reader adds them up without a loss.
fn cancelled_row(
    model: &ModelRepr,
    c: &ConstraintRepr,
    leaf_to_block: &HashMap<ExprId, usize>,
    defs: &HashMap<usize, &SubstDef>,
    block_map: &[Option<usize>],
    (lb, ub): (&[f64], &[f64]),
) -> Option<CleanRow> {
    let row = linear_row(model, c, leaf_to_block)?;
    if !row.terms.iter().any(|(b, _)| defs.contains_key(b)) {
        return None;
    }
    let mut constant = Parts::of(row.constant, 1.0);
    // Survivor block -> its merged coefficient.
    let mut acc: Vec<(usize, Parts)> = Vec::new();
    let add = |b: usize, by: f64, a: f64, acc: &mut Vec<(usize, Parts)>| {
        if let Some(slot) = acc.iter_mut().find(|(k, _)| *k == b) {
            slot.1.add(by, a);
        } else {
            acc.push((b, Parts::of(by, a)));
        }
    };
    for &(b, cb) in &row.terms {
        match defs.get(&b) {
            None => add(b, cb, 1.0, &mut acc),
            Some(SubstDef::Fixed(v)) => constant.add(cb, *v),
            Some(SubstDef::Affine {
                source_block,
                coeff,
                offset,
            }) => {
                add(*source_block, cb, *coeff, &mut acc);
                constant.add(cb, *offset);
            }
            Some(SubstDef::Linear { terms, offset }) => {
                for &(s, a) in terms {
                    add(s, cb, a, &mut acc);
                }
                constant.add(cb, *offset);
            }
        }
    }
    let mut residuals = 0usize;
    // Whether the parts lose digits when they are added up as written.
    let mut lossy = constant.cancels();
    let tol = FEAS_TOL * (1.0 + constant.size.max(c.rhs.abs()));
    // Taken off before the sum is rounded: `2^53 - (2^53 + 3)` is not -4.
    constant.add(-1.0, c.rhs);
    lossy |= constant.rounds() > RESIDUAL_ROOM;
    let mut rounded = constant.unwritable() && constant.exact.lo.abs() > RESIDUAL_ROOM;
    let mut terms: Vec<(usize, f64)> = Vec::with_capacity(acc.len());
    for (b, parts) in acc {
        let a = parts.factor();
        lossy |= parts.cancels();
        if a == 0.0 {
            continue;
        }
        // Whether `by` times the column may be more than nothing on the box.
        let matters = |by: f64| {
            let v = &model.variables[b];
            let reach = finite_reach(v.lb[0].max(lb[b]), v.ub[0].min(ub[b]));
            by != 0.0 && reach.is_none_or(|r| by.abs() * r > RESIDUAL_ROOM)
        };
        if a.abs() <= CANCEL_REL * parts.size && !matters(a) {
            residuals += 1;
            continue;
        }
        rounded |= a.abs() <= parts.open() || parts.unwritable() && matters(parts.exact.lo);
        // Survivors are renumbered by `block_map`; `linear_expr` takes old ids.
        debug_assert!(block_map[b].is_some(), "a resolved term must be a survivor");
        terms.push((b, a));
    }
    // A row every term of which was fixed away is resolved too, residual or not:
    // left as `(1 - 1) == 0` it reaches the solver as a constant row (#2553: two
    // such rows made a GDP subproblem's infeasibility proof take 5 s, not 1 s).
    if residuals == 0 && !lossy && !rounded && !terms.is_empty() {
        return None;
    }
    let rhs = -constant.number();
    let satisfied = match c.sense {
        ConstraintSense::Eq => rhs.abs() <= tol,
        ConstraintSense::Le => rhs >= -tol,
        ConstraintSense::Ge => rhs <= tol,
    };
    Some(CleanRow {
        terms,
        rhs,
        residuals,
        satisfied,
        rounded,
    })
}

struct Rewriter<'a> {
    old: &'a ExprArena,
    new: ExprArena,
    map: Vec<Option<ExprId>>,
    block_map: &'a [Option<usize>],
    replacement: &'a HashMap<usize, ExprId>,
}

impl Rewriter<'_> {
    /// Iterative post-order rebuild of `root` into the new arena. Does not
    /// assume children carry lower ids than their parents, memoises shared
    /// subexpressions, and drops nodes unreachable from the roots.
    fn rewrite(&mut self, root: ExprId) -> ExprId {
        let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
        while let Some((id, expanded)) = stack.pop() {
            if self.map[id.0].is_some() {
                continue;
            }
            if !expanded {
                stack.push((id, true));
                for ch in children(self.old.get(id)) {
                    if self.map[ch.0].is_none() {
                        stack.push((ch, false));
                    }
                }
                continue;
            }
            let node = self.old.get(id);
            let built = match node {
                ExprNode::Variable {
                    name,
                    index,
                    size,
                    shape,
                } => {
                    if let Some(r) = self.replacement.get(index) {
                        *r
                    } else {
                        let ni = self.block_map[*index]
                            .expect("surviving variable must have a new block index");
                        self.new.add(ExprNode::Variable {
                            name: name.clone(),
                            index: ni,
                            size: *size,
                            shape: shape.clone(),
                        })
                    }
                }
                ExprNode::Constant(v) => self.new.add(ExprNode::Constant(*v)),
                ExprNode::ConstantArray(d, s) => {
                    self.new.add(ExprNode::ConstantArray(d.clone(), s.clone()))
                }
                ExprNode::Parameter { name, value, shape } => self.new.add(ExprNode::Parameter {
                    name: name.clone(),
                    value: value.clone(),
                    shape: shape.clone(),
                }),
                ExprNode::BinaryOp { op, left, right } => {
                    let (l, r) = (self.map[left.0].unwrap(), self.map[right.0].unwrap());
                    self.new.add(ExprNode::BinaryOp {
                        op: *op,
                        left: l,
                        right: r,
                    })
                }
                ExprNode::MatMul { left, right } => {
                    let (l, r) = (self.map[left.0].unwrap(), self.map[right.0].unwrap());
                    self.new.add(ExprNode::MatMul { left: l, right: r })
                }
                ExprNode::UnaryOp { op, operand } => {
                    let o = self.map[operand.0].unwrap();
                    self.new.add(ExprNode::UnaryOp {
                        op: *op,
                        operand: o,
                    })
                }
                ExprNode::Sum { operand, axis } => {
                    let o = self.map[operand.0].unwrap();
                    self.new.add(ExprNode::Sum {
                        operand: o,
                        axis: *axis,
                    })
                }
                ExprNode::FunctionCall { func, args } => {
                    let a: Vec<ExprId> = args.iter().map(|x| self.map[x.0].unwrap()).collect();
                    self.new.add(ExprNode::FunctionCall {
                        func: *func,
                        args: a,
                    })
                }
                ExprNode::Index { base, index } => {
                    let b = self.map[base.0].unwrap();
                    match self.old.get(*base) {
                        // A block of one element, read as `x[0]` everywhere.
                        ExprNode::Variable { index, .. }
                            if self.replacement.contains_key(index) =>
                        {
                            b
                        }
                        _ => self.new.add(ExprNode::Index {
                            base: b,
                            index: index.clone(),
                        }),
                    }
                }
                ExprNode::SumOver { terms } => {
                    let t: Vec<ExprId> = terms.iter().map(|x| self.map[x.0].unwrap()).collect();
                    self.new.add(ExprNode::SumOver { terms: t })
                }
            };
            self.map[id.0] = Some(built);
        }
        self.map[root.0].expect("root must be rebuilt")
    }
}

fn children(node: &ExprNode) -> Vec<ExprId> {
    match node {
        ExprNode::Constant(_)
        | ExprNode::ConstantArray(_, _)
        | ExprNode::Parameter { .. }
        | ExprNode::Variable { .. } => Vec::new(),
        ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
            vec![*left, *right]
        }
        ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => vec![*operand],
        ExprNode::FunctionCall { args, .. } => args.clone(),
        ExprNode::Index { base, .. } => vec![*base],
        ExprNode::SumOver { terms } => terms.clone(),
    }
}

/// Scale `[lo, hi]` by `c`, preserving ordering.
fn scale_interval(c: f64, lo: f64, hi: f64) -> (f64, f64) {
    let a = c * lo;
    let b = c * hi;
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

// ─────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_var(arena: &mut ExprArena, name: &str, idx: usize) -> ExprId {
        arena.add(ExprNode::Variable {
            name: name.to_string(),
            index: idx,
            size: 1,
            shape: vec![],
        })
    }

    fn vinfo(name: &str, lb: f64, ub: f64, ty: VarType) -> VarInfo {
        VarInfo {
            name: name.to_string(),
            var_type: ty,
            offset: 0,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    /// `x[0]` of a fixed `x` of one element became an index into a scalar.
    #[test]
    fn a_block_of_one_element_is_replaced_by_its_element() {
        let mut arena = ExprArena::new();
        let of_shape = |arena: &mut ExprArena, name: &str, index, shape: Vec<usize>| {
            let name = name.into();
            arena.add(ExprNode::Variable {
                name,
                index,
                size: 1,
                shape,
            })
        };
        let x = of_shape(&mut arena, "x", 0, vec![1, 1]);
        let y = of_shape(&mut arena, "y", 1, vec![1]);
        let z = of_shape(&mut arena, "z", 2, vec![]);
        let index = IndexSpec::Tuple(vec![0, 0]);
        let x00 = arena.add(ExprNode::Index { base: x, index });
        let func = crate::expr::MathFunc::Exp;
        let exp = arena.add(ExprNode::FunctionCall {
            func,
            args: vec![x00],
        });
        // `y` is used whole and stays, `x` goes.
        let sum = arena.add(ExprNode::Sum {
            operand: y,
            axis: Some(0),
        });
        let body = lin(&mut arena, &[(1.0, exp), (1.0, z)]);
        let shaped = |name, lb, ub, shape: Vec<usize>| VarInfo {
            shape,
            ..vinfo(name, lb, ub, VarType::Continuous)
        };
        let mut variables = vec![
            shaped("x", 0.5, 0.5, vec![1, 1]),
            shaped("y", 0.25, 0.25, vec![1]),
            shaped("z", -1.0, 4.0, vec![]),
        ];
        (variables.iter_mut().enumerate()).for_each(|(k, v)| v.offset = k);
        let model = ModelRepr {
            arena,
            objective: z,
            objective_sense: ObjectiveSense::Minimize,
            constraints: [body, sum]
                .map(|body| ConstraintRepr {
                    body,
                    sense: ConstraintSense::Le,
                    rhs: 3.0,
                    name: None,
                })
                .to_vec(),
            variables,
            n_vars: 3,
        };
        let opts = SubstOptions {
            bound_fixed: true,
            ..Default::default()
        };
        let (reduced, stats) = substitute_variables_with(&model, opts);
        assert_eq!(stats.variables_eliminated, 1);
        let names: Vec<_> = reduced.variables.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["y", "z"]);
        crate::expand::shapes_of(&reduced.arena).unwrap();
        let value = |m: &ModelRepr, x: &[f64]| m.arena.evaluate(m.constraints[0].body, x);
        let after = value(&reduced, &[0.25, 2.0]);
        assert_eq!(value(&model, &[0.5, 0.25, 2.0]), after);
        assert_eq!(after, 0.5f64.exp() + 2.0);
    }

    /// Build `sum_i coeffs[i] * leaves[i]` as an arena expression.
    fn lin(arena: &mut ExprArena, terms: &[(f64, ExprId)]) -> ExprId {
        let mut acc: Option<ExprId> = None;
        for (c, leaf) in terms {
            let k = arena.add(ExprNode::Constant(*c));
            let t = arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: k,
                right: *leaf,
            });
            acc = Some(match acc {
                None => t,
                Some(a) => arena.add(ExprNode::BinaryOp {
                    op: BinOp::Add,
                    left: a,
                    right: t,
                }),
            });
        }
        acc.expect("at least one term")
    }

    fn finalize(mut variables: Vec<VarInfo>) -> Vec<VarInfo> {
        let mut off = 0;
        for v in variables.iter_mut() {
            v.offset = off;
            off += v.size;
        }
        variables
    }

    /// x0 = 2·x1 + 1, x1 = 3·x2 + 2, x2 = 4·x3 + 3 — a chain of THREE
    /// substitutions — plus one inequality and an objective in which every
    /// chained variable also appears. `aggregate`/`eliminate` reject all three
    /// definitions because each defined variable appears in more than one
    /// expression; this pass must eliminate all three and collapse the chain
    /// onto a single representative.
    fn chain_model() -> ModelRepr {
        let mut arena = ExprArena::new();
        let x: Vec<ExprId> = (0..5)
            .map(|i| scalar_var(&mut arena, &format!("x{i}"), i))
            .collect();
        let e0 = lin(&mut arena, &[(1.0, x[0]), (-2.0, x[1])]);
        let e1 = lin(&mut arena, &[(1.0, x[1]), (-3.0, x[2])]);
        let e2 = lin(&mut arena, &[(1.0, x[2]), (-4.0, x[3])]);
        let ineq = lin(
            &mut arena,
            &[(1.0, x[0]), (1.0, x[1]), (1.0, x[2]), (1.0, x[3])],
        );
        let obj = lin(&mut arena, &[(1.0, x[0]), (1.0, x[4])]);
        let variables = finalize(
            (0..5)
                .map(|i| vinfo(&format!("x{i}"), -1e3, 1e3, VarType::Continuous))
                .collect(),
        );
        ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body: e0,
                    sense: ConstraintSense::Eq,
                    rhs: 1.0,
                    name: None,
                },
                ConstraintRepr {
                    body: e1,
                    sense: ConstraintSense::Eq,
                    rhs: 2.0,
                    name: None,
                },
                ConstraintRepr {
                    body: e2,
                    sense: ConstraintSense::Eq,
                    rhs: 3.0,
                    name: None,
                },
                ConstraintRepr {
                    body: ineq,
                    sense: ConstraintSense::Le,
                    rhs: 100.0,
                    name: None,
                },
            ],
            variables,
            n_vars: 5,
        }
    }

    #[test]
    fn legacy_aggregate_cannot_touch_the_chain_model() {
        // Fails-before evidence: the pre-existing pass eliminates nothing here,
        // because every defined variable also appears in the inequality.
        let m = chain_model();
        let (out, stats) = super::super::aggregate::aggregate_variables(&m);
        assert_eq!(stats.variables_aggregated, 0);
        assert_eq!(out.variables.len(), 5);
    }

    #[test]
    fn chain_of_three_substitutions_collapses_to_one_representative() {
        let m = chain_model();
        let (red, st) = substitute_variables(&m);
        assert_eq!(st.variables_eliminated, 3, "x0, x1 and x2 are determined");
        assert_eq!(st.equalities_dropped, 3);
        assert_eq!(red.variables.len(), 2, "x3 and the unused x4 survive");
        assert_eq!(red.constraints.len(), 1, "only the inequality remains");

        // Every definition must name the SAME surviving representative — that
        // is what "the chain collapsed" means, and it is why postsolve needs no
        // topological order.
        let sources: Vec<usize> = st
            .records
            .iter()
            .map(|r| match r.def {
                SubstDef::Affine { source_block, .. } => source_block,
                SubstDef::Fixed(_) | SubstDef::Linear { .. } => usize::MAX,
            })
            .collect();
        assert_eq!(sources.len(), 3);
        assert!(
            sources.iter().all(|s| *s == sources[0] && *s != usize::MAX),
            "definitions must share one representative, got {sources:?}"
        );
    }

    #[test]
    fn postsolve_inverts_the_chain_exactly() {
        let m = chain_model();
        let (red, st) = substitute_variables(&m);
        for t in [-3.5_f64, 0.0, 2.25, 7.0] {
            let mut x_red = vec![0.0; red.n_vars];
            for (i, v) in red.variables.iter().enumerate() {
                x_red[v.offset] = t + i as f64 * 0.5;
            }
            let full = postsolve_point(&m, &red, &st, &x_red).expect("invertible");
            assert_eq!(full.len(), m.n_vars);
            // Every dropped equality must hold exactly at the lifted point.
            for (k, c) in m.constraints.iter().enumerate() {
                if c.sense != ConstraintSense::Eq {
                    continue;
                }
                let r = m.evaluate_expr(c.body, &full) - c.rhs;
                assert!(r.abs() < 1e-9, "row {k} residual {r} at t={t}");
            }
            // The objective and the surviving inequality body must agree.
            let o_full = m.evaluate_objective(&full);
            let o_red = red.evaluate_objective(&x_red);
            assert!((o_full - o_red).abs() < 1e-9, "{o_full} vs {o_red}");
            let b_full = m.evaluate_expr(m.constraints[3].body, &full);
            let b_red = red.evaluate_expr(red.constraints[0].body, &x_red);
            assert!((b_full - b_red).abs() < 1e-9, "{b_full} vs {b_red}");
        }
    }

    #[test]
    fn cycle_is_rejected_and_its_row_resolves_to_a_tautology() {
        // x0 − x1 = 0, x1 − x2 = 0, x2 − x0 = 0: the third row closes a cycle
        // and defines nothing new. It must be rejected as a definition; kept as a
        // row it resolves to `x0 − x0 = 0`, identically true, and is removed.
        let mut arena = ExprArena::new();
        let x: Vec<ExprId> = (0..3)
            .map(|i| scalar_var(&mut arena, &format!("x{i}"), i))
            .collect();
        let r0 = lin(&mut arena, &[(1.0, x[0]), (-1.0, x[1])]);
        let r1 = lin(&mut arena, &[(1.0, x[1]), (-1.0, x[2])]);
        let r2 = lin(&mut arena, &[(1.0, x[2]), (-1.0, x[0])]);
        let obj = lin(&mut arena, &[(1.0, x[0])]);
        let variables = finalize(
            (0..3)
                .map(|i| vinfo(&format!("x{i}"), -10.0, 10.0, VarType::Continuous))
                .collect(),
        );
        let m = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: [r0, r1, r2]
                .into_iter()
                .map(|body| ConstraintRepr {
                    body,
                    sense: ConstraintSense::Eq,
                    rhs: 0.0,
                    name: None,
                })
                .collect(),
            variables,
            n_vars: 3,
        };
        let (red, st) = substitute_variables(&m);
        assert_eq!(st.variables_eliminated, 2);
        assert_eq!(st.cycles_rejected, 1, "the closing row must be rejected");
        assert_eq!(red.variables.len(), 1);
        assert_eq!(
            st.rows_cancelled, 1,
            "the resolved cycle row is 0 = 0: {st:?}"
        );
        assert!(red.constraints.is_empty());
        // The lift still satisfies all three original rows, for any survivor value.
        let full = postsolve_point(&m, &red, &st, &[4.25]).unwrap();
        assert_eq!(full, vec![4.25, 4.25, 4.25]);
        for c in &m.constraints {
            let resid = m.evaluate_expr(c.body, &full);
            assert!(resid.abs() < 1e-12, "original row residual {resid}");
        }
    }

    #[test]
    fn an_integer_block_goes_only_by_an_integral_map_and_may_be_a_source() {
        // y integer, x continuous, x − 2·y = 1 ⇒ x must go; y = (x − 1)/2 is not
        // integral, so y stays.
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let yv = scalar_var(&mut arena, "y", 1);
        let row = lin(&mut arena, &[(1.0, xv), (-2.0, yv)]);
        let obj = lin(&mut arena, &[(1.0, xv)]);
        let variables = finalize(vec![
            vinfo("x", -100.0, 100.0, VarType::Continuous),
            vinfo("y", 0.0, 10.0, VarType::Integer),
        ]);
        let m = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: row,
                sense: ConstraintSense::Eq,
                rhs: 1.0,
                name: None,
            }],
            variables,
            n_vars: 2,
        };
        let (red, st) = substitute_variables(&m);
        assert_eq!(st.variables_eliminated, 1);
        assert_eq!(st.records[0].eliminated_block, 0, "the continuous x goes");
        assert_eq!(red.variables.len(), 1);
        assert_eq!(red.variables[0].var_type, VarType::Integer);
        let full = postsolve_point(&m, &red, &st, &[3.0]).unwrap();
        assert!(
            (full[0] - 7.0).abs() < 1e-12,
            "x = 2·3 + 1 = 7, got {full:?}"
        );
    }

    /// `2x − y = 1` with `x·x` in a second row: eliminating `x` (the larger pivot)
    /// would put `y` inside the product; `y` occurs only linearly, so `y` goes.
    /// With `y·y` added too, neither may go and the row stays. A fixing `x = 3`
    /// still substitutes into the nonlinear row.
    fn nonlinear_model(square_y: bool, fix_x: bool) -> ModelRepr {
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let yv = scalar_var(&mut arena, "y", 1);
        let def = if fix_x {
            lin(&mut arena, &[(1.0, xv)])
        } else {
            lin(&mut arena, &[(2.0, xv), (-1.0, yv)])
        };
        let xx = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: xv,
            right: xv,
        });
        let other = if square_y {
            arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: yv,
                right: yv,
            })
        } else {
            lin(&mut arena, &[(1.0, yv)])
        };
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: xx,
            right: other,
        });
        let obj = lin(&mut arena, &[(1.0, yv)]);
        let row = |body, sense, rhs| ConstraintRepr {
            body,
            sense,
            rhs,
            name: None,
        };
        ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                row(def, ConstraintSense::Eq, if fix_x { 3.0 } else { 1.0 }),
                row(body, ConstraintSense::Le, 50.0),
            ],
            variables: finalize(vec![
                vinfo("x", -10.0, 10.0, VarType::Continuous),
                vinfo("y", -10.0, 10.0, VarType::Continuous),
            ]),
            n_vars: 2,
        }
    }

    #[test]
    fn a_column_inside_a_nonlinear_term_is_never_eliminated_by_an_affine_map() {
        let m = nonlinear_model(false, false);
        let (red, st) = substitute_variables(&m);
        assert_eq!(st.variables_eliminated, 1);
        assert_eq!(
            st.records[0].eliminated_block, 1,
            "y occurs linearly only, so y goes"
        );
        assert_eq!(red.variables.len(), 1);
        assert_eq!(red.variables[0].name, "x");

        let (red, st) = substitute_variables(&nonlinear_model(true, false));
        assert_eq!(
            st.variables_eliminated, 0,
            "both occur nonlinearly: the row stays"
        );
        assert_eq!(red.constraints.len(), 2);

        let (red, st) = substitute_variables(&nonlinear_model(false, true));
        assert_eq!(
            st.variables_eliminated, 1,
            "a fixing substitutes a constant"
        );
        assert_eq!(st.records[0].eliminated_block, 0);
        assert_eq!(red.variables.len(), 1);
    }

    #[test]
    fn nonlinear_affine_eliminates_a_column_inside_a_nonlinear_term_exactly() {
        // `2x - y = 1`, `x*x + y*y <= 50`: refused by default, eliminated with the
        // option, and the lifted point satisfies the original rows.
        let m = nonlinear_model(true, false);
        assert_eq!(substitute_variables(&m).1.variables_eliminated, 0);
        let opts = SubstOptions {
            nonlinear_affine: true,
            ..Default::default()
        };
        let (red, st) = substitute_variables_with(&m, opts);
        assert_eq!(st.variables_eliminated, 1);
        assert_eq!(red.variables.len(), 1);
        assert_eq!(red.constraints.len(), 1, "the defining row is dropped");
        let full = postsolve_point(&m, &red, &st, &[2.0]).expect("invertible");
        let (x, y) = (full[0], full[1]);
        assert!(
            (2.0 * x - y - 1.0).abs() < 1e-12,
            "defining row holds: {full:?}"
        );
        assert!(x * x + y * y <= 50.0, "nonlinear row holds: {full:?}");
    }

    #[test]
    fn bound_fixed_eliminates_a_column_its_box_fixes_without_a_row() {
        // `y` has `lb == ub == 2`; no equality fixes it. With `bound_fixed` it goes
        // as a constant, and every remaining row and the postsolve see 2.
        let mut m = nonlinear_model(true, false);
        m.variables[1].lb[0] = 2.0;
        m.variables[1].ub[0] = 2.0;
        let opts = SubstOptions {
            bound_fixed: true,
            ..Default::default()
        };
        let (red, st) = substitute_variables_with(&m, opts);
        assert!(
            st.records
                .iter()
                .any(|r| r.eliminated_block == 1 && matches!(r.def, SubstDef::Fixed(v) if v == 2.0)),
            "y fixed to 2 by its bounds: {:?}",
            st.records
        );
        assert!(red.variables.iter().all(|v| v.name != "y"));
        // `2x - 2 = 1` now fixes x too, in the same pass.
        let full = postsolve_point(&m, &red, &st, &vec![0.0; red.n_vars]).expect("invertible");
        assert!(
            (full[1] - 2.0).abs() < 1e-12 && (full[0] - 1.5).abs() < 1e-12,
            "{full:?}"
        );

        // A fractional bound-fixed value on an integer column is left alone.
        let mut mi = nonlinear_model(true, false);
        mi.variables[1].var_type = VarType::Integer;
        mi.variables[1].lb[0] = 2.5;
        mi.variables[1].ub[0] = 2.5;
        let (_, st) = substitute_variables_with(&mi, opts);
        assert!(st.records.iter().all(|r| r.eliminated_block != 1));
    }

    #[test]
    fn empty_transferred_interval_reports_infeasible_and_changes_nothing() {
        // x ∈ [0, 1], y ∈ [5, 6], x − y = 0 has no solution.
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let yv = scalar_var(&mut arena, "y", 1);
        let row = lin(&mut arena, &[(1.0, xv), (-1.0, yv)]);
        let obj = lin(&mut arena, &[(1.0, xv)]);
        let variables = finalize(vec![
            vinfo("x", 0.0, 1.0, VarType::Continuous),
            vinfo("y", 5.0, 6.0, VarType::Continuous),
        ]);
        let m = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: row,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables,
            n_vars: 2,
        };
        let (red, st) = substitute_variables(&m);
        assert!(st.infeasible_detected);
        assert_eq!(st.variables_eliminated, 0);
        assert_eq!(red.variables.len(), 2, "model returned unchanged");
        assert_eq!(red.constraints.len(), 1);
    }

    #[test]
    fn tiny_pivot_is_rejected() {
        // 1e-12·x + 1·y = 1: eliminating y is fine (pivot 1), but the row's
        // pivot on x would be 1e-12 against a row max of 1. Force the bad
        // choice by making y integer, so only x is eliminable.
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let yv = scalar_var(&mut arena, "y", 1);
        let row = lin(&mut arena, &[(1e-12, xv), (1.0, yv)]);
        let obj = lin(&mut arena, &[(1.0, xv)]);
        let variables = finalize(vec![
            vinfo("x", -1e6, 1e6, VarType::Continuous),
            vinfo("y", 0.0, 10.0, VarType::Integer),
        ]);
        let m = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: row,
                sense: ConstraintSense::Eq,
                rhs: 1.0,
                name: None,
            }],
            variables,
            n_vars: 2,
        };
        let (red, st) = substitute_variables(&m);
        assert_eq!(st.variables_eliminated, 0);
        assert_eq!(st.pivots_rejected, 1);
        assert_eq!(red.variables.len(), 2);
    }

    /// #2362 sweep. `0.1 + 0.2 + y + c x = 0.3` with `y` in `[0, 10]`, `x` in
    /// `[0, 10]`: `(x, y) = (0, 0)` satisfies it to 6e-17. Eliminating `y` with the
    /// multiplier `m = -c` moves `y`'s box onto `x` through `(y - q) / m`, where
    /// `q = 0.3 - 0.30000000000000004` is round-off: for a noise `c` that bounds `x`
    /// 5.6e-5 inside its box. A real `c` (the control) is still eliminated.
    #[test]
    fn a_noise_multiplier_never_transfers_a_bound() {
        let mut checked = 0;
        for c in [1e-12, -1e-12, 1e-10, 1e-3] {
            let mut arena = ExprArena::new();
            let xv = scalar_var(&mut arena, "x", 0);
            let yv = scalar_var(&mut arena, "y", 1);
            let terms = lin(&mut arena, &[(1.0, yv), (c, xv)]);
            let k1 = arena.add(ExprNode::Constant(0.1));
            let k2 = arena.add(ExprNode::Constant(0.2));
            let k = arena.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: k1,
                right: k2,
            });
            let row = arena.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: k,
                right: terms,
            });
            let obj = lin(&mut arena, &[(1.0, xv)]);
            let variables = finalize(vec![
                vinfo("x", 0.0, 10.0, VarType::Continuous),
                vinfo("y", 0.0, 10.0, VarType::Continuous),
            ]);
            let m = ModelRepr {
                arena,
                objective: obj,
                objective_sense: ObjectiveSense::Minimize,
                constraints: vec![ConstraintRepr {
                    body: row,
                    sense: ConstraintSense::Eq,
                    rhs: 0.3,
                    name: None,
                }],
                variables,
                n_vars: 2,
            };
            let (red, st) = substitute_variables(&m);
            assert!(!st.infeasible_detected, "c={c}: (0, 0) is feasible");
            if c.abs() <= MIN_PIVOT_ABS {
                assert_eq!(st.variables_eliminated, 0, "c={c}");
            } else {
                assert_eq!(st.variables_eliminated, 1, "control c={c}");
            }
            // x = 0 must survive in whatever model comes back, to the 1e-9 of a
            // feasibility tolerance (the control's transfer is off by 5.6e-14).
            let x = red
                .variables
                .iter()
                .find(|v| v.name == "x")
                .expect("x kept");
            assert!(
                x.lb[0] <= 1e-9 && x.ub[0] >= -1e-9,
                "c={c}: x in [{}, {}]",
                x.lb[0],
                x.ub[0]
            );
            checked += 1;
        }
        assert_eq!(checked, 4);
    }

    #[test]
    fn fixpoint_sweeps_chain_and_postsolve_chain_inverts_them() {
        let m = chain_model();
        let (models, chain) = substitute_to_fixpoint(&m, 4);
        assert_eq!(models.len(), chain.len() + 1);
        assert!(!chain.is_empty());
        let red = models.last().unwrap();
        let x_red: Vec<f64> = (0..red.n_vars).map(|i| 1.5 + i as f64).collect();
        let full = postsolve_chain(&models, &chain, &x_red).expect("invertible");
        assert_eq!(full.len(), m.n_vars);
        for c in m
            .constraints
            .iter()
            .filter(|c| c.sense == ConstraintSense::Eq)
        {
            assert!((m.evaluate_expr(c.body, &full) - c.rhs).abs() < 1e-9);
        }
        assert!((m.evaluate_objective(&full) - red.evaluate_objective(&x_red)).abs() < 1e-9);
    }

    #[test]
    fn fixpoint_keeps_only_the_final_model_whole() {
        let m = chain_model();
        let (models, chain) = substitute_to_fixpoint(&m, 4);
        assert!(!chain.is_empty());
        let (last, earlier) = models.split_last().unwrap();
        for e in earlier {
            assert!(
                e.constraints.is_empty() && e.arena.is_empty(),
                "intermediate held whole"
            );
            assert!(!e.variables.is_empty());
        }
        assert!(!last.constraints.is_empty() || last.n_vars == 0);
    }

    #[test]
    fn an_expired_deadline_runs_no_pass() {
        let m = chain_model();
        let past = crate::clock::Instant::now();
        let (models, chain) = substitute_to_fixpoint_until(&m, 4, Some(past));
        assert!(chain.is_empty());
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].constraints.len(), m.constraints.len());
    }

    #[test]
    fn postsolve_rejects_a_mis_sized_point() {
        let m = chain_model();
        let (red, st) = substitute_variables(&m);
        assert!(postsolve_point(&m, &red, &st, &[1.0]).is_err());
    }
    /// Row `sum(c_i · v_i) <sense> rhs` over scalar leaves.
    fn row(
        arena: &mut ExprArena,
        terms: &[(f64, ExprId)],
        sense: ConstraintSense,
        rhs: f64,
    ) -> ConstraintRepr {
        let body = lin(arena, terms);
        ConstraintRepr {
            body,
            sense,
            rhs,
            name: None,
        }
    }

    #[test]
    fn integer_doubleton_with_integral_map_is_aggregated_and_its_box_rounded() {
        // x, y integer; x − 2·y = 1. y = (x − 1)/2 is fractional, x = 2·y + 1 is
        // not, so x goes (SCIP's integer aggregation) and x ∈ [0, 10] lands on y
        // as [−0.5, 4.5], rounded inward to [0, 4].
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let yv = scalar_var(&mut arena, "y", 1);
        let c = row(
            &mut arena,
            &[(1.0, xv), (-2.0, yv)],
            ConstraintSense::Eq,
            1.0,
        );
        let obj = lin(&mut arena, &[(1.0, xv), (1.0, yv)]);
        let m = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![c],
            variables: finalize(vec![
                vinfo("x", 0.0, 10.0, VarType::Integer),
                vinfo("y", -10.0, 10.0, VarType::Integer),
            ]),
            n_vars: 2,
        };
        let (red, st) = substitute_variables(&m);
        assert_eq!(st.variables_eliminated, 1);
        assert_eq!(st.records[0].eliminated_block, 0);
        assert_eq!(
            st.records[0].def,
            SubstDef::Affine {
                source_block: 1,
                coeff: 2.0,
                offset: 1.0
            }
        );
        assert_eq!((red.variables[0].lb[0], red.variables[0].ub[0]), (0.0, 4.0));
        let full = postsolve_point(&m, &red, &st, &[3.0]).unwrap();
        assert_eq!(full, vec![7.0, 3.0]);
    }

    #[test]
    fn a_fractional_fixing_of_an_integer_keeps_the_row() {
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let c = row(&mut arena, &[(2.0, xv)], ConstraintSense::Eq, 3.0);
        let obj = lin(&mut arena, &[(1.0, xv)]);
        let m = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![c],
            variables: finalize(vec![vinfo("x", 0.0, 10.0, VarType::Integer)]),
            n_vars: 1,
        };
        let (red, st) = substitute_variables(&m);
        assert_eq!(st.variables_eliminated, 0);
        assert_eq!(red.constraints.len(), 1);
    }

    /// `x + y + 2z = 4` with x in no other row; `y − z ≤ 1` keeps y, z in two
    /// rows; objective `x + y` (x linear there, allowed).
    fn singleton_model(
        x_lb: f64,
        x_ub: f64,
        x_coeff: f64,
        x_ty: VarType,
        z_ty: VarType,
    ) -> ModelRepr {
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let yv = scalar_var(&mut arena, "y", 1);
        let zv = scalar_var(&mut arena, "z", 2);
        let c0 = row(
            &mut arena,
            &[(x_coeff, xv), (1.0, yv), (2.0, zv)],
            ConstraintSense::Eq,
            4.0,
        );
        let c1 = row(
            &mut arena,
            &[(1.0, yv), (-1.0, zv)],
            ConstraintSense::Le,
            1.0,
        );
        let obj = lin(&mut arena, &[(1.0, xv), (1.0, yv)]);
        ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![c0, c1],
            variables: finalize(vec![
                vinfo("x", x_lb, x_ub, x_ty),
                vinfo("y", -5.0, 5.0, VarType::Integer),
                vinfo("z", -5.0, 5.0, z_ty),
            ]),
            n_vars: 3,
        }
    }

    #[test]
    fn a_column_singleton_is_multi_aggregated_into_a_ranged_row() {
        let m = singleton_model(0.0, 1.0, 1.0, VarType::Continuous, VarType::Continuous);
        // The doubleton pass has nothing: the equality has three columns.
        assert_eq!(substitute_variables(&m).1.variables_eliminated, 0);
        let (red, st) = multiaggregate_singletons(&m);
        assert_eq!(st.variables_eliminated, 1);
        assert_eq!(
            st.records[0].def,
            SubstDef::Linear {
                terms: vec![(1, -1.0), (2, -2.0)],
                offset: 4.0
            }
        );
        // x ∈ [0, 1] ⇔ y + 2z ∈ [3, 4]; the inequality row is untouched.
        assert_eq!(red.variables.len(), 2);
        assert_eq!(red.constraints.len(), 3);
        let sides: Vec<(ConstraintSense, f64)> = red.constraints[..2]
            .iter()
            .map(|c| (c.sense, c.rhs))
            .collect();
        assert_eq!(
            sides,
            vec![(ConstraintSense::Ge, 3.0), (ConstraintSense::Le, 4.0)]
        );
        // Exact: at a reduced point the objective and every original row agree
        // with the lifted point; x = 4 − y − 2z.
        for (y, z) in [(1.0, 1.25), (2.0, 0.5), (-1.0, 2.0)] {
            let full = postsolve_point(&m, &red, &st, &[y, z]).unwrap();
            assert_eq!(full, vec![4.0 - y - 2.0 * z, y, z]);
            let a = m.evaluate_objective(&full);
            let b = red.evaluate_objective(&[y, z]);
            assert!((a - b).abs() < 1e-12, "objective {a} vs {b}");
            let s = y + 2.0 * z;
            let x_in_box = (0.0..=1.0).contains(&full[0]);
            assert_eq!(x_in_box, (3.0..=4.0).contains(&s));
        }
        // The fixpoint driver runs the pass, and the chain inverts it.
        let (models, chain) = substitute_to_fixpoint(&m, 4);
        assert_eq!(chain.len(), 1);
        let full = postsolve_chain(&models, &chain, &[2.0, 0.5]).unwrap();
        assert_eq!(full, vec![1.0, 2.0, 0.5]);
    }

    /// `x + y + 2 z = 4` with the objective `x + y`, which is `4 - 2 z` without `x`: at least
    /// -6 over the box, and with `x >= l` at least `l - 5`.
    #[test]
    fn a_singleton_that_holds_the_end_of_the_objective_stays_3006() {
        let taken = |l: f64, sense: ObjectiveSense, keep_range: bool| {
            let mut m = singleton_model(l, 9.0, 1.0, VarType::Continuous, VarType::Continuous);
            m.objective_sense = sense;
            let (red, st) = multiaggregate(&m, keep_range);
            assert_eq!(red.variables.len(), 3 - st.variables_eliminated);
            st.variables_eliminated
        };
        let (min, max) = (ObjectiveSense::Minimize, ObjectiveSense::Maximize);
        for (l, sense, kept) in [
            (0.0, min, true),
            (-0.5, min, true),
            (-1.0, min, false),
            (f64::NEG_INFINITY, min, false),
            // Of a maximum the end is `x <= 9`, and 14 is no more than 9 + 5.
            (0.0, max, false),
        ] {
            assert_eq!(taken(l, sense, true), usize::from(!kept), "{l} {sense:?}");
            assert_eq!(taken(l, sense, false), 1);
        }
        // The reduction before a search asks for it where the box can help the relaxation:
        // not in a linear or a convex model.
        let shape = |term: fn(&mut ExprArena, ExprId, ExprId) -> ExprId| {
            let mut m = singleton_model(0.0, 9.0, 1.0, VarType::Continuous, VarType::Continuous);
            m.objective = ExprId(0);
            let body = term(&mut m.arena, ExprId(1), ExprId(2));
            m.constraints[1].body = body;
            m.constraints[1].rhs = 5.0;
            let models = crate::presolve::shrink_model(&m, Default::default()).0;
            assert_eq!(substitute_to_fixpoint(&m, 4).0.last().unwrap().n_vars, 2);
            models.last().unwrap().n_vars
        };
        fn op(a: &mut ExprArena, op: BinOp, left: ExprId, right: ExprId) -> ExprId {
            a.add(ExprNode::BinaryOp { op, left, right })
        }
        assert_eq!(shape(|a, y, z| op(a, BinOp::Mul, y, z)), 3);
        assert_eq!(shape(|a, y, z| op(a, BinOp::Add, y, z)), 2);
        let squares = shape(|a, y, z| {
            let (y, z) = (op(a, BinOp::Mul, y, y), op(a, BinOp::Mul, z, z));
            op(a, BinOp::Add, y, z)
        });
        assert_eq!(squares, 2);
        // A column without a cost holds nothing.
        let mut m = singleton_model(0.0, 9.0, 1.0, VarType::Continuous, VarType::Continuous);
        m.objective = ExprId(1);
        assert_eq!(multiaggregate(&m, true).1.variables_eliminated, 1);
    }

    /// `-(3 x - y / 2) + sum(x, exp(z), 4 y) - 2 x` has `-4 x + 4.5 y`.
    #[test]
    fn the_linear_cost_is_added_up_over_the_whole_objective() {
        let mut m = singleton_model(0.0, 1.0, 1.0, VarType::Continuous, VarType::Continuous);
        let a = &mut m.arena;
        let [x, y, z] = [0, 1, 2].map(ExprId);
        let [two, three, four] = [2.0, 3.0, 4.0].map(|v| a.add(ExprNode::Constant(v)));
        let mut op = |op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
        let (x3, y2) = (op(BinOp::Mul, three, x), op(BinOp::Div, y, two));
        let (y4, x2) = (op(BinOp::Mul, y, four), op(BinOp::Mul, two, x));
        let inner = op(BinOp::Sub, x3, y2);
        let minus = a.add(ExprNode::UnaryOp {
            op: UnOp::Neg,
            operand: inner,
        });
        let e = a.add(ExprNode::FunctionCall {
            func: crate::expr::MathFunc::Exp,
            args: vec![z],
        });
        let sum = a.add(ExprNode::SumOver {
            terms: vec![x, e, y4],
        });
        let mut op = |op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
        let all = op(BinOp::Add, minus, sum);
        m.objective = op(BinOp::Sub, all, x2);
        let (leaves, ..) = scalar_leaf_maps(&m);
        let cost = LinearCost::of(&m, &leaves).0;
        assert_eq!(cost, HashMap::from([(0, -4.0), (1, 4.5)]));
        m.objective_sense = ObjectiveSense::Maximize;
        let cost = LinearCost::of(&m, &leaves).0;
        assert_eq!(cost, HashMap::from([(0, 4.0), (1, -4.5)]));
    }

    #[test]
    fn an_implied_free_singleton_takes_its_row_with_it() {
        let m = singleton_model(
            f64::NEG_INFINITY,
            f64::INFINITY,
            1.0,
            VarType::Continuous,
            VarType::Continuous,
        );
        let (red, st) = multiaggregate_singletons(&m);
        assert_eq!(st.variables_eliminated, 1);
        assert_eq!(st.equalities_dropped, 1);
        assert_eq!(red.constraints.len(), 1);
        let m = singleton_model(-1e20, 1e20, 1.0, VarType::Continuous, VarType::Continuous);
        assert_eq!(
            multiaggregate_singletons(&m).0.constraints.len(),
            1,
            "1e20 is infinite"
        );
    }

    #[test]
    fn multi_aggregation_respects_the_coefficient_ratio_cap() {
        // |a_z| / |a_x| = 2 / 1e-3 = 2000 > MAX_MULTAGGR_QUOT.
        let m = singleton_model(0.0, 1.0, 1e-3, VarType::Continuous, VarType::Continuous);
        let (red, st) = multiaggregate_singletons(&m);
        assert_eq!(st.variables_eliminated, 0);
        assert_eq!(red.constraints.len(), 2);
    }

    #[test]
    fn an_integer_singleton_needs_implied_integrality() {
        // All other columns integer, unit pivot, integral data: x goes.
        let m = singleton_model(0.0, 3.0, 1.0, VarType::Integer, VarType::Integer);
        let (_, st) = multiaggregate_singletons(&m);
        assert_eq!(st.variables_eliminated, 1);
        // A continuous z breaks the implication: x stays.
        let m = singleton_model(0.0, 3.0, 1.0, VarType::Integer, VarType::Continuous);
        assert_eq!(multiaggregate_singletons(&m).1.variables_eliminated, 0);
        // So does a non-unit pivot (y/2 is not integral).
        let m = singleton_model(0.0, 3.0, 2.0, VarType::Integer, VarType::Integer);
        assert_eq!(multiaggregate_singletons(&m).1.variables_eliminated, 0);
    }

    #[test]
    fn a_column_in_two_rows_or_inside_a_nonlinear_term_is_not_multi_aggregated() {
        // y and z each occur in two rows, x in one: only x qualifies; drop x's
        // eligibility by putting it in the inequality too.
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let yv = scalar_var(&mut arena, "y", 1);
        let zv = scalar_var(&mut arena, "z", 2);
        let c0 = row(
            &mut arena,
            &[(1.0, xv), (1.0, yv), (2.0, zv)],
            ConstraintSense::Eq,
            4.0,
        );
        let c1 = row(
            &mut arena,
            &[(1.0, yv), (-1.0, zv), (1.0, xv)],
            ConstraintSense::Le,
            1.0,
        );
        let sq = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: yv,
            right: yv,
        });
        let obj = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: sq,
            right: xv,
        });
        let m = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![c0, c1],
            variables: finalize(vec![
                vinfo("x", 0.0, 1.0, VarType::Continuous),
                vinfo("y", -5.0, 5.0, VarType::Continuous),
                vinfo("z", -5.0, 5.0, VarType::Continuous),
            ]),
            n_vars: 3,
        };
        assert_eq!(multiaggregate_singletons(&m).1.variables_eliminated, 0);
    }
    #[test]
    fn a_box_crossed_by_round_off_collapses_to_a_point() {
        // x = 0.1·y with x in [0.086, 0.086]: y's transferred box is
        // 0.086 · (1 / 0.1) = 0.8599999999999999, one ulp below y's own lower
        // bound 0.86. Accepted as feasible, it must not come out crossed
        // (MINLPLib hda: x210 in [3.93, 3.9299999999999997]).
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let yv = scalar_var(&mut arena, "y", 1);
        let c = row(
            &mut arena,
            &[(1.0, xv), (-0.1, yv)],
            ConstraintSense::Eq,
            0.0,
        );
        let obj = lin(&mut arena, &[(1.0, yv)]);
        let m = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![c],
            variables: finalize(vec![
                vinfo("x", 0.086, 0.086, VarType::Continuous),
                vinfo("y", 0.86, 4.0, VarType::Continuous),
            ]),
            n_vars: 2,
        };
        let (red, st) = substitute_variables(&m);
        assert_eq!(st.variables_eliminated, 1);
        assert!(!st.infeasible_detected);
        let (lo, hi) = (red.variables[0].lb[0], red.variables[0].ub[0]);
        assert!(lo <= hi, "crossed box [{lo}, {hi}]");
        assert!((lo - 0.86).abs() < 1e-12);
    }

    /// The splitter `a = b + c`, `b = 0.95·a`, `c = 0.05·a` (plus `extra` on
    /// the balance row, and `rhs`): after `b` and `c` go, the balance row reads
    /// `(1 - 0.95 - 0.05)·a`, which is 4.2e-17·a in floating point, not zero.
    fn splitter_model(extra: bool, rhs: f64) -> ModelRepr {
        let mut arena = ExprArena::new();
        let av = scalar_var(&mut arena, "a", 0);
        let bv = scalar_var(&mut arena, "b", 1);
        let cv = scalar_var(&mut arena, "c", 2);
        let dv = scalar_var(&mut arena, "d", 3);
        let r1 = row(
            &mut arena,
            &[(1.0, bv), (-0.95, av)],
            ConstraintSense::Eq,
            0.0,
        );
        let r2 = row(
            &mut arena,
            &[(1.0, cv), (-0.05, av)],
            ConstraintSense::Eq,
            0.0,
        );
        let mut bal = vec![(1.0, av), (-1.0, bv), (-1.0, cv)];
        if extra {
            bal.push((1.0, dv));
        }
        let r3 = row(&mut arena, &bal, ConstraintSense::Eq, rhs);
        // `d` also sits in an inequality, so it is not itself a doubleton target.
        let r4 = row(
            &mut arena,
            &[(1.0, dv), (1.0, av)],
            ConstraintSense::Le,
            20.0,
        );
        let obj = lin(&mut arena, &[(-1.0, av), (1.0, dv)]);
        ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![r1, r2, r3, r4],
            variables: finalize(vec![
                vinfo("a", 0.0, 10.0, VarType::Continuous),
                vinfo("b", 0.0, 10.0, VarType::Continuous),
                vinfo("c", 0.0, 10.0, VarType::Continuous),
                vinfo("d", 0.0, 10.0, VarType::Continuous),
            ]),
            n_vars: 4,
        }
    }

    /// `d0 == 0`, `d1 == 1` fix both columns; `d0 + d1 sense rhs` is then a
    /// constant row, and `x` keeps the model nonempty.
    fn all_fixed_row_model(sense: ConstraintSense, rhs: f64) -> ModelRepr {
        let mut arena = ExprArena::new();
        let d0 = scalar_var(&mut arena, "d0", 0);
        let d1 = scalar_var(&mut arena, "d1", 1);
        let xv = scalar_var(&mut arena, "x", 2);
        let r0 = row(&mut arena, &[(1.0, d0)], ConstraintSense::Eq, 0.0);
        let r1 = row(&mut arena, &[(1.0, d1)], ConstraintSense::Eq, 1.0);
        let r2 = row(&mut arena, &[(1.0, d0), (1.0, d1)], sense, rhs);
        let r3 = row(&mut arena, &[(1.0, xv)], ConstraintSense::Le, 3.0);
        let obj = lin(&mut arena, &[(1.0, xv)]);
        ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![r0, r1, r2, r3],
            variables: finalize(vec![
                vinfo("d0", 0.0, 1.0, VarType::Binary),
                vinfo("d1", 0.0, 1.0, VarType::Binary),
                vinfo("x", 0.0, 10.0, VarType::Continuous),
            ]),
            n_vars: 3,
        }
    }

    #[test]
    fn a_row_whose_terms_are_all_fixed_is_removed_when_it_holds() {
        let (red, st) = substitute_variables(&all_fixed_row_model(ConstraintSense::Eq, 1.0));
        assert_eq!(st.residuals_dropped, 0, "{st:?}");
        assert_eq!(st.rows_cancelled, 1, "{st:?}");
        for c in &red.constraints {
            assert!(
                !matches!(red.arena.get(c.body), ExprNode::Constant(_)),
                "a constant row survived"
            );
        }
    }

    #[test]
    fn a_row_whose_terms_are_all_fixed_is_kept_when_it_fails() {
        // `0 + 1 == 2` is infeasible: the row stays, as written, for the solver to see.
        let (_, st) = substitute_variables(&all_fixed_row_model(ConstraintSense::Eq, 2.0));
        assert_eq!(st.rows_cancelled, 0, "{st:?}");
    }

    fn kept_linear_rows(m: &ModelRepr) -> Vec<Vec<f64>> {
        let (l2b, _, _) = scalar_leaf_maps(m);
        m.constraints
            .iter()
            .filter_map(|c| linear_row(m, c, &l2b))
            .map(|r| r.terms.iter().map(|t| t.1).collect())
            .collect()
    }

    /// `a x + b y + c z <= rhs` with `y == x`, and the coefficients of the row that is left.
    fn linked(parts: [f64; 3], rhs: f64, top: f64) -> (Vec<(usize, f64)>, f64, SubstitutionStats) {
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let yv = scalar_var(&mut arena, "y", 1);
        let zv = scalar_var(&mut arena, "z", 2);
        let [a, b, c] = parts;
        let sum = [(a, xv), (b, yv), (c, zv)];
        let r1 = row(&mut arena, &sum, ConstraintSense::Le, rhs);
        let r2 = row(
            &mut arena,
            &[(1.0, yv), (-1.0, xv)],
            ConstraintSense::Eq,
            0.0,
        );
        let m = ModelRepr {
            objective: lin(&mut arena, &[(0.5, zv)]),
            arena,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![r1, r2],
            variables: finalize(vec![
                vinfo("x", 0.0, top, VarType::Integer),
                vinfo("y", 0.0, top, VarType::Integer),
                vinfo("z", -1.0, 3.0, VarType::Integer),
            ]),
            n_vars: 3,
        };
        let (red, st) = substitute_variables(&m);
        let (l2b, _, _) = scalar_leaf_maps(&red);
        let left = linear_row(&red, &red.constraints[0], &l2b).expect("a linear row");
        (left.terms, red.constraints[0].rhs - left.constant, st)
    }

    #[test]
    fn a_small_factor_that_large_ones_leave_is_no_residual() {
        for big in [1e6, 3e12, 1e15, 2f64.powi(52)] {
            // By 2, a part in 1e12 of the parts it comes from and less.
            let (terms, rhs, st) = linked([big - 2.0, -big, -2.0], -3.5, 1.0);
            assert_eq!(terms.iter().map(|t| t.1).collect::<Vec<_>>(), [-2.0, -2.0]);
            assert_eq!((rhs, st.residuals_dropped), (-3.5, 0), "{big}");
            assert_eq!(st.variables_eliminated, 1);
        }
        // `2999999999997.3` has its last digit at 5e-4: what is left is known to that.
        let (terms, _, _) = linked([3e12 - 2.7, -3e12, -2.0], -3.5, 1.0);
        assert!((terms[0].1 + 2.7).abs() < 1e-3, "{terms:?}");
    }

    #[test]
    fn a_factor_that_cannot_be_written_stops_the_pass() {
        // `(2^53 + 1) x`, which floating point has as `2^53 x`.
        let big = 2f64.powi(53);
        let (terms, _, st) = linked([big, 1.0, -2.0], 5.0, 3.0);
        assert_eq!(st.aborted.as_deref(), Some(ROUNDED));
        assert_eq!((terms.len(), st.variables_eliminated), (3, 0));
        // Where the column stays at 0, nothing is lost.
        let (_, _, st) = linked([big, 1.0, -2.0], 5.0, 0.0);
        assert_eq!((st.aborted, st.variables_eliminated), (None, 1));
    }

    /// `2^53·x + 3·y + z <= rhs` with `x = y = 1` by their bounds, or by rows of their own.
    fn constant_of_whole_numbers(rhs: f64, small: f64) -> (Vec<(usize, f64)>, f64, Option<String>) {
        let mut arena = ExprArena::new();
        let vars = ["x", "y", "z"];
        let ids: Vec<ExprId> = (0..3).map(|k| scalar_var(&mut arena, vars[k], k)).collect();
        let sum = [(2f64.powi(53), ids[0]), (small, ids[1]), (1.0, ids[2])];
        let mut constraints = vec![row(&mut arena, &sum, ConstraintSense::Le, rhs)];
        for &v in &ids[..2] {
            constraints.push(row(&mut arena, &[(1.0, v)], ConstraintSense::Eq, 1.0));
        }
        let m = ModelRepr {
            objective: lin(&mut arena, &[(-1.0, ids[2])]),
            arena,
            objective_sense: ObjectiveSense::Minimize,
            constraints,
            variables: finalize(
                vars.iter()
                    .map(|v| vinfo(v, -50.0, 50.0, VarType::Continuous))
                    .collect(),
            ),
            n_vars: 3,
        };
        let (red, st) = substitute_variables(&m);
        let (l2b, _, _) = scalar_leaf_maps(&red);
        let left = linear_row(&red, &red.constraints[0], &l2b).expect("a linear row");
        (
            left.terms,
            red.constraints[0].rhs - left.constant,
            st.aborted,
        )
    }

    #[test]
    fn a_constant_is_taken_off_before_it_is_rounded() {
        let big = 2f64.powi(53);
        for small in [1.0, 3.0, 5.0] {
            // `2^53 + 3` is no floating-point number: rounded first, this was `z <= -4`.
            let (terms, rhs, aborted) = constant_of_whole_numbers(big, small);
            assert_eq!((terms, rhs, aborted), (vec![(0, 1.0)], -small, None));
        }
        // What is left cannot be written either.
        let (terms, _, aborted) = constant_of_whole_numbers(-big, 3.0);
        assert_eq!((terms.len(), aborted.as_deref()), (3, Some(ROUNDED)));
    }

    /// An equality that fixes a column by such a constant: `2^53·x + 3·y + z == 2^53`.
    #[test]
    fn a_column_is_fixed_at_the_exact_difference() {
        let mut arena = ExprArena::new();
        let ids: Vec<ExprId> = (0..3)
            .map(|k| scalar_var(&mut arena, ["x", "y", "z"][k], k))
            .collect();
        let big = 2f64.powi(53);
        let mut constraints: Vec<ConstraintRepr> = ids[..2]
            .iter()
            .map(|&v| row(&mut arena, &[(1.0, v)], ConstraintSense::Eq, 1.0))
            .collect();
        let sum = [(big, ids[0]), (3.0, ids[1]), (big, ids[2])];
        constraints.push(row(&mut arena, &sum, ConstraintSense::Eq, 3.0));
        let m = ModelRepr {
            objective: lin(&mut arena, &[(1.0, ids[2])]),
            arena,
            objective_sense: ObjectiveSense::Minimize,
            constraints,
            variables: finalize(vec![
                vinfo("x", -50.0, 50.0, VarType::Continuous),
                vinfo("y", -50.0, 50.0, VarType::Continuous),
                vinfo("z", -50.0, 50.0, VarType::Continuous),
            ]),
            n_vars: 3,
        };
        let (_, st) = substitute_variables(&m);
        let z = st.records.iter().find(|r| r.eliminated_block == 2);
        assert_eq!(z.expect("z is fixed").def, SubstDef::Fixed(-1.0));
    }

    /// The balance of [`splitter_model`] without a bound on `a`: `4.2e-17·a` may be anything.
    #[test]
    fn a_residual_on_a_column_without_bounds_stops_the_pass() {
        let mut m = splitter_model(true, 1.0);
        for v in &mut m.variables[..3] {
            v.ub[0] = 1e20;
        }
        let (_, st) = substitute_variables(&m);
        assert_eq!(st.aborted.as_deref(), Some(ROUNDED), "{st:?}");
        // One of 1e9 cannot move the row by more than its tolerance.
        for v in &mut m.variables[..3] {
            v.ub[0] = 1e9;
        }
        let (_, st) = substitute_variables(&m);
        assert_eq!((st.aborted, st.residuals_dropped), (None, 1));
    }

    #[test]
    fn a_cancellation_residual_is_dropped_not_read_as_a_fixing() {
        assert_ne!(
            1.0 - 0.95 - 0.05,
            0.0,
            "the premise: the residual is not zero"
        );
        let (red, st) = substitute_variables(&splitter_model(false, 0.0));
        assert_eq!(st.variables_eliminated, 2);
        // Without the rule the balance row survives as `4.2e-17·a == 0`, which
        // FBBT reads as `a = 0`.
        assert_eq!(st.rows_cancelled, 1, "{st:?}");
        assert_eq!(st.residuals_dropped, 1);
        for coeffs in kept_linear_rows(&red) {
            assert!(
                coeffs.iter().all(|a| a.abs() > 1e-6),
                "residual kept: {coeffs:?}"
            );
        }
        assert_eq!(red.constraints.len(), 1, "only the inequality remains");
    }

    #[test]
    fn a_residual_beside_a_live_term_leaves_the_live_term() {
        let (red, st) = substitute_variables(&splitter_model(true, 1.0));
        assert_eq!(st.residuals_dropped, 1, "{st:?}");
        assert_eq!(st.rows_cancelled, 0);
        let rows = kept_linear_rows(&red);
        assert!(
            rows.iter().all(|r| r.iter().all(|a| a.abs() > 1e-6)),
            "{rows:?}"
        );
    }

    #[test]
    fn a_tiny_coefficient_the_model_states_is_kept() {
        // No eliminated column in the row: what the model says stands.
        let mut arena = ExprArena::new();
        let xv = scalar_var(&mut arena, "x", 0);
        let yv = scalar_var(&mut arena, "y", 1);
        let r = row(
            &mut arena,
            &[(1e-17, xv), (1.0, yv)],
            ConstraintSense::Le,
            5.0,
        );
        let r2 = row(
            &mut arena,
            &[(1.0, xv), (2.0, yv)],
            ConstraintSense::Le,
            5.0,
        );
        let obj = lin(&mut arena, &[(1.0, xv)]);
        let m = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![r, r2],
            variables: finalize(vec![
                vinfo("x", 0.0, 1.0, VarType::Continuous),
                vinfo("y", 0.0, 1.0, VarType::Continuous),
            ]),
            n_vars: 2,
        };
        let (_red, st) = substitute_variables(&m);
        assert_eq!(st.residuals_dropped, 0);
        assert_eq!(st.variables_eliminated, 0);
    }
}
