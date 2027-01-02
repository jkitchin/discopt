//! Convex LP-OA branch-and-cut kernel (issue #798).
//!
//! The SCIP/BARON-parity path for the convex MINLP family (`rsyn*`/`syn*`): an LP
//! relaxation at every node, cut into natively (Quesada–Grossmann LP/NLP-based
//! branch-and-cut), rather than an NLP per node. This module owns the node
//! relaxation: the outer-approximation (OA) LP over a box.
//!
//! ## Composite-of-affine convex rows (K1 architecture, entry-experiment-verified)
//!
//! Each convex nonlinear constraint is represented as
//! `g_i(x) = a_i·x + b_i + Σ_t coeff_t·func_t(p_t·x + q_t) ≤ rhs_i`, so the node
//! loop can evaluate `g_i(x)` and `∇g_i(x)` at LP vertices with only closed-form
//! univariate `f`/`f'` — no autodiff engine. The Python producer
//! (`issue798_convex_decompose_probe.py::decompose`) emits exactly this form; the
//! entry experiment verified the reconstruction reproduces the JAX evaluator's
//! value AND gradient to machine precision on all 4 convex panel instances.
//!
//! ## Soundness
//!
//! For a convex `g` and a `≤` row, the first-order linearization at any `x̄`,
//! `g(x̄) + ∇g(x̄)·(x − x̄) ≤ rhs`, is a valid relaxation cut (the tangent of a
//! convex function underestimates it, so every feasible point satisfies it). The
//! per-column convexity of each `coeff_t·func_t(affine)` term (convex func with
//! `coeff ≥ 0`, concave func with `coeff ≤ 0`) is certified UPSTREAM before an
//! instance is routed here — this module assumes the convex certificate, exactly
//! as the Python `_RootLP` root-cut path does. K1 is byte-checked against that
//! reference so any divergence is caught.

use crate::bnb::branching::Pseudocosts;
use crate::bnb::mccormick_patch::least_term;
use crate::bnb::spatial_kernel::{kernel_ns_repair_enabled, ns_bound_with_repair};
use crate::lp::basis::{Basis, BASIC};
use crate::lp::cover::separate_cover_csc;
use crate::lp::crossover::LpView;
use crate::lp::cut_select::select_cuts;
use crate::lp::gomory::{separate_gomory_cols, GomoryCut};
use crate::lp::mir::separate_mir;
use crate::lp::roundoff::{
    add_prod_err, finite_reach, two_prod, two_sum, within_err_ge, NEGLIGIBLE,
};
use crate::lp::simplex::sparse::SparseCols;
use crate::lp::simplex::{
    primal::solve_lp_cols_scaled, solve_lp_warm_scaled_csc, LpStatus, SimplexOptions,
};
use crate::presolve::directed::{add_down, div_down, div_up, mul_down, sub_up};

/// A univariate function admissible in a convex composite row, carrying its own
/// closed-form value and derivative. Extend as new convex-certifiable functions
/// appear; an unknown function makes the Python producer decline the instance
/// (→ NLP-BB fallback), so this enum need only cover what is actually routed here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvexFunc {
    /// Natural logarithm `ln(t)` (concave; appears as `−c·ln(1+x)`, c>0 → convex).
    Log,
    /// Exponential `e^t` (convex).
    Exp,
    /// Square root `sqrt(t)` (concave).
    Sqrt,
    /// `ln(1 + t)` (concave).
    Log1p,
    /// `t²` (convex). Its perspective `s·(a/s)² = a²/s` is quadratic-over-linear,
    /// jointly convex on `s > 0` — the `clay*hfsg` hull shape.
    Sqr,
    /// `e^t - 1` (convex), accurate near `t = 0` (#2780).
    Expm1,
}

impl ConvexFunc {
    /// Evaluate `f(t)`.
    #[inline]
    pub fn eval(self, t: f64) -> f64 {
        match self {
            ConvexFunc::Log => t.ln(),
            ConvexFunc::Exp => t.exp(),
            ConvexFunc::Sqrt => t.sqrt(),
            ConvexFunc::Log1p => t.ln_1p(),
            ConvexFunc::Sqr => t * t,
            ConvexFunc::Expm1 => t.exp_m1(),
        }
    }

    /// Evaluate `(f(t), f'(t))` together — the OA-tangent primitive.
    #[inline]
    pub fn eval_and_deriv(self, t: f64) -> (f64, f64) {
        match self {
            ConvexFunc::Log => (t.ln(), 1.0 / t),
            ConvexFunc::Exp => {
                let e = t.exp();
                (e, e)
            }
            ConvexFunc::Sqrt => {
                let s = t.sqrt();
                (s, 0.5 / s)
            }
            ConvexFunc::Log1p => (t.ln_1p(), 1.0 / (1.0 + t)),
            ConvexFunc::Sqr => (t * t, 2.0 * t),
            ConvexFunc::Expm1 => (t.exp_m1(), t.exp()),
        }
    }
}

/// A sparse affine form `Σ coeffs[k]·x[cols[k]] + cst`.
#[derive(Clone, Debug, Default)]
pub struct Affine {
    /// Column indices of the affine form (need not be sorted or unique on input,
    /// but the producer emits them merged).
    pub cols: Vec<usize>,
    /// Coefficients aligned with `cols`.
    pub coeffs: Vec<f64>,
    /// Constant term.
    pub cst: f64,
}

impl Affine {
    /// Evaluate the affine form at `x`.
    #[inline]
    pub fn eval(&self, x: &[f64]) -> f64 {
        let mut v = self.cst;
        for (c, a) in self.cols.iter().zip(self.coeffs.iter()) {
            v += a * x[*c];
        }
        v
    }
}

/// One composite term of a convex row.
///
/// With `scale = None` this is the plain composite `coeff · func(arg)`.
///
/// With `scale = Some(s)` it is the **perspective** form `coeff · s · func(arg/s)`
/// — the shape produced by hull/`hfsg` reformulations, where `s` is the (smoothed)
/// indicator `0.001 + 0.999·y`. The perspective of a convex `func` is *jointly*
/// convex in `(arg, s)` on `s > 0`, and `arg`/`s` are affine in `x`, so the term is
/// convex in `x` under the same `sign(coeff)·curvature ≥ 0` rule as the plain form.
/// The `s > 0` precondition is NOT checked here: the Python producer
/// (`_convex_kernel.build_convex_spec`) refuses the model unless interval arithmetic
/// proves `s > 0` over the whole box, so every node's box keeps `s` strictly positive.
#[derive(Clone, Debug)]
pub struct CompositeTerm {
    /// Outer coefficient.
    pub coeff: f64,
    /// The univariate function.
    pub func: ConvexFunc,
    /// The affine argument: `p·x + q` (plain) or the perspective numerator (scaled).
    pub arg: Affine,
    /// `Some(s)` selects the perspective form `coeff · s · func(arg/s)`.
    pub scale: Option<Affine>,
}

impl CompositeTerm {
    /// `(value, d/d(arg), d/d(scale))` of this term at `x`.
    ///
    /// Plain: `coeff·f(a)`, so `d/da = coeff·f'(a)` and the scale derivative is 0.
    /// Perspective with `t = a/s`: `coeff·s·f(t)`, so `d/da = coeff·f'(t)` and
    /// `d/ds = coeff·(f(t) − t·f'(t))`.
    #[inline]
    fn value_and_partials(&self, x: &[f64]) -> (f64, f64, f64) {
        let a = self.arg.eval(x);
        match &self.scale {
            None => {
                let (f, fp) = self.func.eval_and_deriv(a);
                (self.coeff * f, self.coeff * fp, 0.0)
            }
            Some(s_aff) => {
                let s = s_aff.eval(x);
                // Guarded by the producer's `s > 0` gate; a non-positive `s` here
                // would mean a violated precondition, so emit NaN and let the
                // caller's finiteness check drop the tangent rather than produce
                // a silently wrong (unsound) cut. NaN must take this branch too —
                // hence the explicit `is_nan`, not a bare `s <= 0.0`.
                if s.is_nan() || s <= 0.0 {
                    return (f64::NAN, f64::NAN, f64::NAN);
                }
                let t = a / s;
                let (f, fp) = self.func.eval_and_deriv(t);
                (
                    self.coeff * s * f,
                    self.coeff * fp,
                    self.coeff * (f - t * fp),
                )
            }
        }
    }
}

/// A convex nonlinear constraint `g(x) = lin·x + b + Σ_t term_t(x) ≤ rhs`, where each
/// term is `coeff·func(arg)` or its perspective `coeff·scale·func(arg/scale)`.
#[derive(Clone, Debug)]
pub struct ConvexRow {
    /// The affine part `lin·x + b`.
    pub lin: Affine,
    /// The composite univariate terms.
    pub terms: Vec<CompositeTerm>,
    /// Right-hand side of the `≤` constraint.
    pub rhs: f64,
}

/// A sparse linear inequality `Σ coeffs[k]·x[cols[k]] ≤ rhs` — the OA cut form.
#[derive(Clone, Debug)]
pub struct LinCut {
    /// Sorted, merged column indices.
    pub cols: Vec<usize>,
    /// Coefficients aligned with `cols`.
    pub coeffs: Vec<f64>,
    /// Right-hand side.
    pub rhs: f64,
}

impl ConvexRow {
    /// Evaluate `g(x)` (the constraint is `g(x) ≤ rhs`).
    pub fn value(&self, x: &[f64]) -> f64 {
        let mut v = self.lin.eval(x);
        for t in &self.terms {
            v += t.value_and_partials(x).0;
        }
        v
    }

    /// The constraint residual `g(x) − rhs` (`≤ 0` iff satisfied).
    #[inline]
    pub fn residual(&self, x: &[f64]) -> f64 {
        self.value(x) - self.rhs
    }

    /// Accumulate `∇g(x)` into a column→coefficient map.
    fn accumulate_gradient(&self, x: &[f64], grad: &mut std::collections::BTreeMap<usize, f64>) {
        for (c, a) in self.lin.cols.iter().zip(self.lin.coeffs.iter()) {
            *grad.entry(*c).or_insert(0.0) += a;
        }
        for t in &self.terms {
            let (_v, d_arg, d_scale) = t.value_and_partials(x);
            for (c, a) in t.arg.cols.iter().zip(t.arg.coeffs.iter()) {
                *grad.entry(*c).or_insert(0.0) += d_arg * a;
            }
            if let Some(s_aff) = &t.scale {
                for (c, a) in s_aff.cols.iter().zip(s_aff.coeffs.iter()) {
                    *grad.entry(*c).or_insert(0.0) += d_scale * a;
                }
            }
        }
    }

    /// `∇g(x)` as a dense vector of length `n`.
    pub fn gradient_dense(&self, x: &[f64], n: usize) -> Vec<f64> {
        let mut map = std::collections::BTreeMap::new();
        self.accumulate_gradient(x, &mut map);
        let mut g = vec![0.0; n];
        for (c, v) in map {
            g[c] = v;
        }
        g
    }

    /// The OA (first-order) tangent cut at `x̄`, valid over the box `[lb, ub]` it
    /// will be used in (the global box for a persisted tangent).
    ///
    /// #2687: the cut is built **term by term**, never as
    /// `rhs − g(x̄) + ∇g(x̄)·x̄`. That difference cancels catastrophically: with
    /// `g = x² + 2²⁷·y − 9` at `x̄ = (3, 2²⁷)` both `g(x̄)` and `∇g·x̄` are about
    /// `2⁵⁴`, the `+18` the cut needs rounds to `+16`, and the row `6x + By ≤ 16`
    /// cut off the optimum `(3, 0)` -- the kernel certified 2 on a maximum of 3.
    ///
    /// Each term `coeff·f(arg)` is underestimated by the supporting line
    /// `coeff·(ŝ·arg + h(ŝ))` with `ŝ = f'(ā)` and the closed-form intercept
    /// `h(ŝ) = f(a*) − ŝ·a*`, `f'(a*) = ŝ` (an infimum for convex `f`, a supremum
    /// for concave `f`; the producer guarantees `coeff` has the matching sign).
    /// That line is valid for ANY slope, so the rounding of `ŝ` itself costs
    /// nothing; only the intercept and the coefficient products round, and both
    /// are bounded: coefficient products and sums carry their EXACT rounding
    /// error (FMA / TwoSum), and the right-hand side is pushed outward by the
    /// intercept error plus `Σ_k err_k·max(|lb_k|, |ub_k|)`. A perspective term
    /// `coeff·s·f(a/s)` (`s > 0`) uses `coeff·(ŝ·a + h(ŝ)·s)`, with the `s`
    /// coefficient rounded toward the valid side.
    ///
    /// Returns `None` when the tangent is ill-defined (non-finite value or slope)
    /// or cannot be certified (an inexactly rounded coefficient on a column with
    /// an infinite bound). Skipping is sound: the LP stays a relaxation and a
    /// vertex that still violates the row is never accepted as an incumbent.
    pub fn oa_tangent(&self, x: &[f64], lb: &[f64], ub: &[f64]) -> Option<LinCut> {
        const U: f64 = f64::EPSILON * 0.5;
        // col -> (coefficient, bound on |exact − coefficient|)
        let mut map: std::collections::BTreeMap<usize, (f64, f64)> =
            std::collections::BTreeMap::new();
        fn add(map: &mut std::collections::BTreeMap<usize, (f64, f64)>, c: usize, v: f64, e: f64) {
            let ent = map.entry(c).or_insert((0.0, 0.0));
            let (s, se) = two_sum(ent.0, v);
            ent.0 = s;
            ent.1 += e + se.abs();
        }
        // Constant part K of the underestimator (cut: Σ c·x ≤ rhs − K), with an
        // absolute error bound `k_err`.
        let mut k_val = self.lin.cst;
        let mut k_err = 0.0f64;
        let k_add = |v: f64, e: f64, k_val: &mut f64, k_err: &mut f64| {
            let (s, se) = two_sum(*k_val, v);
            *k_val = s;
            *k_err += e + se.abs();
        };
        for (c, a) in self.lin.cols.iter().zip(self.lin.coeffs.iter()) {
            add(&mut map, *c, *a, 0.0);
        }
        for t in &self.terms {
            let a_bar = t.arg.eval(x);
            let t_bar = match &t.scale {
                None => a_bar,
                Some(s_aff) => {
                    let s = s_aff.eval(x);
                    if s.is_nan() || s <= 0.0 {
                        return None;
                    }
                    a_bar / s
                }
            };
            let (_f, slope) = t.func.eval_and_deriv(t_bar);
            if !slope.is_finite() || !t_bar.is_finite() {
                return None;
            }
            // Commit to the arg-space slope σ/coeff, where σ = fl(coeff·ŝ) is the
            // coefficient actually emitted; its intercept differs from h(ŝ) by at
            // most |Δŝ|·|a*| (dh/ds = −a*).
            let sigma = t.coeff * slope;
            if !sigma.is_finite() {
                return None;
            }
            let (h, h_err0, a_star) = conj_intercept(t.func, slope)?;
            let h_err = h_err0 + 2.0 * U * slope.abs() * a_star.abs() * 1.01;
            // x-coefficients of σ·arg(x).
            for (c, a) in t.arg.cols.iter().zip(t.arg.coeffs.iter()) {
                let (p, e) = two_prod(sigma, *a);
                add(&mut map, *c, p, e.abs());
            }
            // σ·arg.cst into K.
            {
                let (p, e) = two_prod(sigma, t.arg.cst);
                k_add(p, e.abs(), &mut k_val, &mut k_err);
            }
            let ch_err = t.coeff.abs() * h_err * (1.0 + 4.0 * U);
            let ch = t.coeff * h;
            let ch_err = ch_err + U * ch.abs();
            match &t.scale {
                None => {
                    // coeff·h into K (true value within ch ± ch_err).
                    k_add(ch, ch_err, &mut k_val, &mut k_err);
                }
                Some(s_aff) => {
                    // Coefficient d on s(x) must satisfy d ≤ coeff·h_true (s > 0):
                    // round it DOWN past its error bound.
                    let d = ch - ch_err * (1.0 + 4.0 * U) - f64::MIN_POSITIVE;
                    if !d.is_finite() {
                        return None;
                    }
                    for (c, a) in s_aff.cols.iter().zip(s_aff.coeffs.iter()) {
                        let (p, e) = two_prod(d, *a);
                        add(&mut map, *c, p, e.abs());
                    }
                    let (p, e) = two_prod(d, s_aff.cst);
                    k_add(p, e.abs(), &mut k_val, &mut k_err);
                }
            }
        }
        if !k_val.is_finite() || !k_err.is_finite() {
            return None;
        }
        let mut cols = Vec::with_capacity(map.len());
        let mut coeffs = Vec::with_capacity(map.len());
        let mut slack = k_err;
        for (c, (v, e)) in map {
            if !v.is_finite() || !e.is_finite() {
                return None;
            }
            if e > 0.0 {
                let m = lb
                    .get(c)
                    .copied()
                    .unwrap_or(f64::INFINITY)
                    .abs()
                    .max(ub.get(c).copied().unwrap_or(f64::INFINITY).abs());
                if !m.is_finite() || m >= 1e20 {
                    return None; // inexact coefficient on an unbounded column
                }
                slack += e * m * (1.0 + 4.0 * U);
            }
            if v == 0.0 {
                continue;
            }
            cols.push(c);
            coeffs.push(v);
        }
        let base = self.rhs - k_val;
        let rhs = base + (slack + 2.0 * U * base.abs()) * (1.0 + 8.0 * U) + f64::MIN_POSITIVE;
        if !rhs.is_finite() {
            return None;
        }
        Some(LinCut { cols, coeffs, rhs })
    }
}

/// The intercept `h(ŝ) = f(a*) − ŝ·a*` of the supporting line of slope `ŝ` to
/// `f` (`f'(a*) = ŝ`), an absolute error bound on its floating evaluation, and
/// `a*` itself. `None` when `ŝ` is outside the slope range of `f`.
///
/// The error bounds are deliberately generous (8 units of roundoff per libm
/// call): they only widen a right-hand side by a few ulps.
fn conj_intercept(func: ConvexFunc, s: f64) -> Option<(f64, f64, f64)> {
    const U: f64 = f64::EPSILON * 0.5;
    let out = match func {
        // f = a²: a* = s/2, h = −s²/4.
        ConvexFunc::Sqr => {
            let h = -(s * s) * 0.25;
            (h, 2.0 * U * h.abs(), 0.5 * s)
        }
        // f = eᵃ: a* = ln s, h = s − s·ln s (h(0) = 0, the infimum of eᵃ).
        ConvexFunc::Exp => {
            if s < 0.0 {
                return None;
            }
            if s == 0.0 {
                (0.0, 0.0, 0.0)
            } else {
                let l = s.ln();
                let h = s - s * l;
                (h, 8.0 * U * (s.abs() + (s * l).abs() + h.abs()), l)
            }
        }
        // f = eᵃ − 1: a* = ln s, h = (s − 1) − s·ln s (h(0) = −1, the infimum).
        ConvexFunc::Expm1 => {
            if s < 0.0 {
                return None;
            }
            if s == 0.0 {
                (-1.0, 0.0, 0.0)
            } else {
                let l = s.ln();
                let h = (s - 1.0) - s * l;
                (h, 8.0 * U * (s.abs() + 1.0 + (s * l).abs() + h.abs()), l)
            }
        }
        // f = ln a: a* = 1/s, h = −ln s − 1.
        ConvexFunc::Log => {
            if s <= 0.0 {
                return None;
            }
            let l = s.ln();
            let h = -l - 1.0;
            (h, 8.0 * U * (l.abs() + 1.0 + h.abs()), 1.0 / s)
        }
        // f = √a: a* = 1/(4s²), h = 1/(4s).
        ConvexFunc::Sqrt => {
            if s <= 0.0 {
                return None;
            }
            let h = 0.25 / s;
            (h, 4.0 * U * h.abs(), 0.25 / (s * s))
        }
        // f = ln(1+a): a* = 1/s − 1, h = −ln s − 1 + s.
        ConvexFunc::Log1p => {
            if s <= 0.0 {
                return None;
            }
            let l = s.ln();
            let h = (s - 1.0) - l;
            (
                h,
                8.0 * U * (l.abs() + 1.0 + s.abs() + h.abs()),
                1.0 / s - 1.0,
            )
        }
    };
    if out.0.is_finite() && out.1.is_finite() && out.2.is_finite() {
        Some(out)
    } else {
        None
    }
}

/// A sparse linear row `Σ coeffs·x[cols]  {≤,=}  rhs`.
#[derive(Clone, Debug)]
pub struct LinRow {
    /// Column indices.
    pub cols: Vec<usize>,
    /// Coefficients aligned with `cols`.
    pub coeffs: Vec<f64>,
    /// Right-hand side.
    pub rhs: f64,
}

/// The analyze-once convex-kernel problem (marshaled from Python once per solve).
///
/// Objective sense is carried explicitly: the in-house simplex MINIMIZES, so a
/// `sense_max` model is solved by minimizing `−c·x` and the rigorous safe bound is
/// negated back to a valid UPPER bound on the maximization.
#[derive(Clone, Debug)]
pub struct ConvexKernelSpec {
    /// Structural column count.
    pub n: usize,
    /// Objective coefficients (declared model sense).
    pub c: Vec<f64>,
    /// `true` → maximize `c·x`; `false` → minimize.
    pub sense_max: bool,
    /// Per-column integrality.
    pub integrality: Vec<bool>,
    /// Global column lower bounds.
    pub lb: Vec<f64>,
    /// Global column upper bounds.
    pub ub: Vec<f64>,
    /// Linear `≤` rows.
    pub le_rows: Vec<LinRow>,
    /// Linear `=` rows.
    pub eq_rows: Vec<LinRow>,
    /// Convex nonlinear `≤` rows (outer-approximated by tangents).
    pub nl_rows: Vec<ConvexRow>,
}

/// Result of one convex node's LP-OA relaxation.
#[derive(Clone, Debug)]
pub struct ConvexNodeResult {
    /// LP status of the final OA relaxation solve.
    pub status: LpStatus,
    /// Rigorous dual bound in the MODEL's sense (a valid upper bound for a
    /// maximization, lower bound for a minimization) — the Neumaier–Shcherbina
    /// safe bound, negated for sense. `±inf` when uncertifiable (e.g. a nonzero
    /// reduced cost meets an infinite structural bound) or the relaxation is
    /// infeasible — sound (never fathoms). This is what the tree fathoms on.
    pub bound: f64,
    /// The RAW simplex LP optimum in the model's sense (not directed-rounded).
    /// Diagnostic / byte-check use only — NEVER fathom on this (it can drift above
    /// the true optimum on an ill-conditioned basis). Equals `bound` up to the NS
    /// safety margin when the bound certifies.
    pub raw_bound: f64,
    /// Structural primal point at the final OA vertex (length `n`).
    pub x: Vec<f64>,
    /// Number of OA rounds (LP solves) performed.
    pub oa_rounds: usize,
    /// Number of OA tangent cuts accumulated.
    pub n_tangents: usize,
}

/// What a node's LP hands its children (#2894, [`ConvexTreeConfig::inherit`]): the
/// appended rows that bind at its last vertex (slack nonbasic), and its basis over the
/// base rows and those. A dropped row's slack is basic, so the basis stays square and is
/// still the node's optimal vertex. The rows hold on every child: a tangent is valid over
/// the root box, and a cut over the node's box, which contains the child's.
struct NodeCarry {
    rows: Vec<AsmRow>,
    basis: Basis,
}

/// When a node stops refining its LP (#2894). `usize::MAX` never stops early.
#[derive(Clone, Copy)]
struct StallLimits {
    /// Stop appending tangents after this many LPs in a row that did not move the bound,
    /// while an integer column is still fractional: the node is branched whatever the
    /// tangents say. An integral vertex is always refined to `oa_tol`, since a point is
    /// only accepted (and a leaf only closed by it) on satisfied rows.
    oa: usize,
    /// Stop separating after this many cut rounds in a row that did not move the bound.
    sep: usize,
}

impl StallLimits {
    const NONE: StallLimits = StallLimits {
        oa: usize::MAX,
        sep: usize::MAX,
    };
    /// Below the root with [`ConvexTreeConfig::inherit`].
    const NODE: StallLimits = StallLimits { oa: 1, sep: 1 };
}

/// The relative rise of the LP value that counts as moving the bound ([`StallLimits`]).
const STALL_TOL: f64 = 1e-4;

/// One row of the standard-form assembly, tagged by sense.
#[derive(Clone)]
struct AsmRow {
    cols: Vec<usize>,
    coeffs: Vec<f64>,
    rhs: f64,
    is_eq: bool,
}

/// The Neumaier-Shcherbina bound of the node LP (minimized), `-inf` where the dual proves none.
/// With the repair of the spatial kernel: the slack of a row over an open column is open, and
/// the least rounding in its reduced cost would leave the node without a bound.
#[allow(clippy::too_many_arguments)]
fn node_bound(
    y: &[f64],
    sp: &SparseCols,
    m: usize,
    n_total: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
) -> f64 {
    ns_bound_with_repair(y, sp, m, n_total, c, l, u, b, kernel_ns_repair_enabled())
}

/// Assemble the standard-form node LP `[A | I] z = b` over the box `(lo, hi)`.
///
/// Every row gets an explicit slack: `≤` rows a slack in `[0, cap]` (cap from row
/// min-activity, keeping the Neumaier–Shcherbina term finite — the tanksize
/// certification lesson), `=` rows a slack fixed at `0`. Returns
/// `(sp, m, n_total, b, l, u)`.
fn assemble(
    n_cols: usize,
    lo: &[f64],
    hi: &[f64],
    rows: &[AsmRow],
) -> (SparseCols, usize, usize, Vec<f64>, Vec<f64>, Vec<f64>) {
    let m = rows.len();
    let n_total = n_cols + m;
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_total];
    let mut b = vec![0.0f64; m];
    for (r, row) in rows.iter().enumerate() {
        b[r] = row.rhs;
        for (c, v) in row.cols.iter().zip(row.coeffs.iter()) {
            debug_assert!(*c < n_cols, "row references column out of range");
            cols[*c].push((r, *v));
        }
        cols[n_cols + r].push((r, 1.0)); // slack
    }
    let mut col_ptr = Vec::with_capacity(n_total + 1);
    let mut row_idx = Vec::new();
    let mut vals = Vec::new();
    col_ptr.push(0usize);
    for col in &cols {
        for (r, v) in col {
            row_idx.push(*r);
            vals.push(*v);
        }
        col_ptr.push(row_idx.len());
    }
    let sp = SparseCols::from_csc(col_ptr, row_idx, vals);

    let mut l = lo.to_vec();
    let mut u = hi.to_vec();
    l.extend(std::iter::repeat_n(0.0, m));
    for row in rows.iter() {
        if row.is_eq {
            u.push(0.0); // slack fixed at 0 → equality
            continue;
        }
        // ≤ row: finite slack cap from min-activity (keeps NS bound finite).
        let mut min_act = 0.0f64;
        for (c, v) in row.cols.iter().zip(row.coeffs.iter()) {
            min_act += least_term(*v, l[*c], u[*c]);
        }
        let cap = if min_act.is_finite() {
            (row.rhs - min_act).max(0.0)
        } else {
            1e20
        };
        u.push(cap.min(1e20));
    }
    (sp, m, n_total, b, l, u)
}

impl ConvexKernelSpec {
    /// Solve the LP-OA node relaxation over the box `(lo, hi)` (length `n`):
    /// linear rows + OA tangents refined to OA convergence, solved by the warm
    /// in-house simplex. Returns the rigorous dual bound in the model's sense.
    ///
    /// `oa_tol`: nonlinear-residual tolerance to add a tangent. `max_oa_rounds`:
    /// safety cap on the OA loop. This is the K1 (OA-only) node relaxation — no
    /// integrality separation. See [`solve_node_cut`](Self::solve_node_cut) for K2.
    pub fn solve_node(
        &self,
        lo: &[f64],
        hi: &[f64],
        oa_tol: f64,
        max_oa_rounds: usize,
        opts: &SimplexOptions,
    ) -> ConvexNodeResult {
        self.solve_node_cut_until(lo, hi, oa_tol, max_oa_rounds, 0, opts, None)
    }

    /// [`solve_node`](Self::solve_node) bounded by a wall-clock `deadline`. See
    /// [`solve_node_cut_until`](Self::solve_node_cut_until) for why stopping early is
    /// a refusal rather than an approximation.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_node_until(
        &self,
        lo: &[f64],
        hi: &[f64],
        oa_tol: f64,
        max_oa_rounds: usize,
        opts: &SimplexOptions,
        deadline: Option<crate::clock::Instant>,
    ) -> ConvexNodeResult {
        self.solve_node_cut_until(lo, hi, oa_tol, max_oa_rounds, 0, opts, deadline)
    }

    /// K2: the LP-OA node relaxation WITH in-tree integrality separation. Runs
    /// OA to convergence, then separates GMI + knapsack-cover cuts into the node
    /// LP under efficacy×orthogonality selection, re-converging OA, up to
    /// `max_sep_rounds`. Cuts are node-local (never shared across siblings — the
    /// C-43 lesson) and rewritten over structural columns by substituting the
    /// slacks `s_r = b_r − A_r·x`, so each is a valid inequality for the node's
    /// integer-feasible set.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_node_cut(
        &self,
        lo: &[f64],
        hi: &[f64],
        oa_tol: f64,
        max_oa_rounds: usize,
        max_sep_rounds: usize,
        opts: &SimplexOptions,
    ) -> ConvexNodeResult {
        self.solve_node_cut_until(lo, hi, oa_tol, max_oa_rounds, max_sep_rounds, opts, None)
    }

    /// [`solve_node_cut`](Self::solve_node_cut) bounded by a wall-clock `deadline`.
    ///
    /// A node's OA/separation loop can run up to
    /// `max_oa_rounds·(max_sep_rounds+1)+…` LP re-solves, and until #911 the tree
    /// polled its deadline only BETWEEN nodes — so one slow node overran the whole
    /// budget with nothing to stop it. Measured on `clay0304hfsg`, `solve_convex_tree`
    /// handed `time_limit_s = 30` ran **236.24 s** over 93 nodes (7.9x its limit).
    /// Passing the tree's deadline down lets the loop stop between re-solves.
    ///
    /// Stopping here is a REFUSAL, not an approximation — the same argument that
    /// makes [`appended_row_cap`] sound. The node LP is a relaxation for ANY subset
    /// of tangents and cuts, so a deadline-stopped node returns a valid, merely
    /// weaker dual bound; and a vertex reached without OA convergence still violates
    /// a nonlinear row, so `is_integer_feasible` cannot mistake it for an incumbent.
    /// A weaker node bound can only make the tree's gap check harder to satisfy, so
    /// this can never manufacture a certificate that was not already earned.
    ///
    /// The check sits after at least one completed re-solve, so the returned bound is
    /// always a real LP bound rather than the trivial sentinel.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_node_cut_until(
        &self,
        lo: &[f64],
        hi: &[f64],
        oa_tol: f64,
        max_oa_rounds: usize,
        max_sep_rounds: usize,
        opts: &SimplexOptions,
        deadline: Option<crate::clock::Instant>,
    ) -> ConvexNodeResult {
        self.solve_node_from(
            lo,
            hi,
            oa_tol,
            max_oa_rounds,
            max_sep_rounds,
            opts,
            deadline,
            None,
            StallLimits::NONE,
            0.0,
        )
        .0
    }

    /// [`solve_node_cut_until`](Self::solve_node_cut_until) starting from the rows and
    /// basis of `parent`, with early stops `stall` (`int_tol` says which vertices are
    /// fractional). Also returns what the node hands its own children; `None` when no LP
    /// ended `Optimal`.
    #[allow(clippy::too_many_arguments)]
    fn solve_node_from(
        &self,
        lo: &[f64],
        hi: &[f64],
        oa_tol: f64,
        max_oa_rounds: usize,
        max_sep_rounds: usize,
        opts: &SimplexOptions,
        deadline: Option<crate::clock::Instant>,
        parent: Option<&NodeCarry>,
        stall: StallLimits,
        int_tol: f64,
    ) -> (ConvexNodeResult, Option<NodeCarry>) {
        debug_assert_eq!(lo.len(), self.n);
        debug_assert_eq!(hi.len(), self.n);
        let sign = if self.sense_max { -1.0 } else { 1.0 };
        let trivial = if self.sense_max {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };

        // Base rows: `le` (≤) then `eq` (=). OA tangents and cuts are APPENDED
        // after the base, so structural and base-slack columns never move and the
        // optimal basis carries (extended) across every re-solve — the wall lever.
        let mut rows: Vec<AsmRow> = Vec::with_capacity(self.le_rows.len() + self.eq_rows.len());
        for r in &self.le_rows {
            rows.push(AsmRow {
                cols: r.cols.clone(),
                coeffs: r.coeffs.clone(),
                rhs: r.rhs,
                is_eq: false,
            });
        }
        for r in &self.eq_rows {
            rows.push(AsmRow {
                cols: r.cols.clone(),
                coeffs: r.coeffs.clone(),
                rhs: r.rhs,
                is_eq: true,
            });
        }
        let n_base = rows.len();

        let mut basis: Option<Basis> = None;
        if let Some(carry) = parent {
            rows.extend(carry.rows.iter().cloned());
            basis = Some(carry.basis.clone());
        }
        // LP values (minimize convention) at the last LP and at the last converged OA
        // loop, and how many of each in a row did not move.
        let moved = |prev: Option<f64>, now: f64| {
            prev.is_none_or(|p| now - p > STALL_TOL * p.abs().max(1.0))
        };
        let (mut prev_lp, mut prev_sep) = (None::<f64>, None::<f64>);
        let (mut oa_stalled, mut sep_stalled) = (0usize, 0usize);
        let mut last_x = vec![0.0f64; self.n];
        let mut last_bound = trivial;
        let mut last_raw = trivial;
        let mut oa_rounds = 0usize;
        let mut sep_used = 0usize;
        // Generous safety cap on total (OA + separation) re-solves; normal
        // convergence exits far sooner.
        let iter_cap = max_oa_rounds.max(1) * (max_sep_rounds + 1) + max_sep_rounds + 4;
        let append_cap = appended_row_cap(self.n);

        for _ in 0..iter_cap {
            // Out of time: keep the bound the last re-solve certified and stop. Gated
            // on a completed round so `last_bound` is a real LP bound, never the
            // trivial sentinel.
            if oa_rounds > 0 && crate::clock::over(deadline) {
                break;
            }
            oa_rounds += 1;
            let (sp, m, n_total, b, l, u) = assemble(self.n, lo, hi, &rows);
            let mut c = vec![0.0f64; n_total];
            for (cj, sc) in c.iter_mut().zip(self.c.iter()) {
                *cj = sign * sc;
            }
            // Warm-start from the carried basis (extended so the appended rows'
            // slacks are basic); cold+scaled on the first solve. The warm path
            // equilibrates and falls back to a cold solve when the basis is
            // unusable, so the result is always correct — only faster.
            let mut sol = match &basis {
                Some(bs) => {
                    let ext = extend_basis(bs.clone(), n_total);
                    let lp = LpView {
                        a: &[],
                        m,
                        n: n_total,
                        c: &c,
                        l: &l,
                        u: &u,
                    };
                    solve_lp_warm_scaled_csc(&lp, &b, &ext, opts, &sp)
                }
                None => solve_lp_cols_scaled(sp.clone(), m, n_total, &c, &l, &u, &b, opts),
            };
            // A warm re-optimize that breaks down numerically is re-solved once COLD
            // (#879). The carried basis is what is in doubt after a breakdown — it has
            // been extended once per appended row across the whole OA chain — so the
            // retry discards it rather than re-using it, exactly as the LP layer's own
            // `dense_retry` does. Sound by construction: a `Numerical`/`IterLimit` exit
            // carries no certificate to preserve, so this only ever replaces a failure
            // with the robust path's verdict; a retry that also fails flows on as that
            // failure and still poisons the certificate. Measured on `clay0303hfsg`:
            // without it the tree exits `exhausted` on a dropped subtree, with it the
            // instance certifies.
            if basis.is_some() && matches!(sol.status, LpStatus::Numerical | LpStatus::IterLimit) {
                sol = solve_lp_cols_scaled(sp.clone(), m, n_total, &c, &l, &u, &b, opts);
            }
            if sol.status != LpStatus::Optimal {
                // Sound model-sense sentinel — never falsely survives fathoming.
                let sentinel = match (sol.status, self.sense_max) {
                    (LpStatus::Infeasible, true) => f64::NEG_INFINITY,
                    (LpStatus::Infeasible, false) => f64::INFINITY,
                    (_, true) => f64::INFINITY,
                    (_, false) => f64::NEG_INFINITY,
                };
                return (
                    ConvexNodeResult {
                        status: sol.status,
                        bound: sentinel,
                        raw_bound: sentinel,
                        x: vec![0.0; self.n],
                        oa_rounds,
                        n_tangents: rows.len() - n_base,
                    },
                    None,
                );
            }
            basis = Some(sol.basis.clone());
            last_x.copy_from_slice(&sol.x[..self.n]);
            last_raw = sign * sol.obj;
            last_bound = sign * node_bound(&sol.dual, &sp, m, n_total, &c, &l, &u, &b);

            // 1. OA tangents for violated convex rows at this vertex (append), while
            // the node relaxation is still within its size cap.
            let mut added = false;
            oa_stalled = if moved(prev_lp, sol.obj) {
                0
            } else {
                oa_stalled + 1
            };
            prev_lp = Some(sol.obj);
            let oa_stop = oa_stalled >= stall.oa
                && self
                    .integrality
                    .iter()
                    .zip(&last_x)
                    .any(|(&is_int, &v)| is_int && (v - v.round()).abs() > int_tol);
            if rows.len() - n_base < append_cap && !oa_stop {
                for row in &self.nl_rows {
                    if row.residual(&last_x) > oa_tol {
                        if let Some(cut) = row.oa_tangent(&last_x, &self.lb, &self.ub) {
                            rows.push(AsmRow {
                                cols: cut.cols,
                                coeffs: cut.coeffs,
                                rhs: cut.rhs,
                                is_eq: false,
                            });
                            added = true;
                        }
                    }
                }
            }
            if added {
                continue; // OA not yet converged
            }
            // 2. OA converged (or the size cap stopped it). Separate integrality cuts
            // if budget remains and the relaxation is still within its size cap.
            if sep_used >= max_sep_rounds || rows.len() - n_base >= append_cap {
                break;
            }
            sep_stalled = if moved(prev_sep, sol.obj) {
                0
            } else {
                sep_stalled + 1
            };
            prev_sep = Some(sol.obj);
            if sep_stalled >= stall.sep {
                break;
            }
            oa_stalled = 0;
            sep_used += 1;
            let mut is_int_full = vec![false; n_total];
            is_int_full[..self.n].copy_from_slice(&self.integrality);
            let mut raw = separate_cover_csc(
                &sp,
                n_total,
                m,
                &l,
                &u,
                &b,
                &sol.x,
                self.n,
                &is_int_full,
                self.le_rows.len(),
                opts.tol,
            );
            raw.extend(separate_gomory_cols(
                &sp,
                m,
                n_total,
                &l,
                &u,
                &b,
                &sol.basis,
                &is_int_full,
                opts.tol,
                1e7,
            ));
            // MIR (c-MIR family) over the structural ≤ rows — the lever GMI+cover
            // leave open (measured: closes ~2× more of syn40m's root gap). MIR cuts
            // are structural; express in the standard-form ≥ convention so they
            // flow through select_cuts + substitute_slacks with GMI/cover.
            {
                let mut a_ub: Vec<f64> = Vec::new();
                let mut b_ub: Vec<f64> = Vec::new();
                for row in rows.iter().filter(|r| !r.is_eq) {
                    let mut dense = vec![0.0f64; self.n];
                    for (cc, vv) in row.cols.iter().zip(row.coeffs.iter()) {
                        dense[*cc] = *vv;
                    }
                    a_ub.extend_from_slice(&dense);
                    b_ub.push(row.rhs);
                }
                if !b_ub.is_empty() {
                    for mc in separate_mir(
                        &a_ub,
                        &b_ub,
                        &l[..self.n],
                        &u[..self.n],
                        &self.integrality,
                        &sol.x[..self.n],
                        opts.tol,
                        1e7,
                    ) {
                        let mut coeffs = vec![0.0f64; n_total];
                        for (j, &v) in mc.coeffs.iter().enumerate() {
                            coeffs[j] = -v;
                        }
                        raw.push(GomoryCut {
                            coeffs,
                            rhs: -mc.rhs,
                        });
                    }
                }
            }
            if raw.is_empty() {
                break;
            }
            let selected = select_cuts(raw, &sol.x, 8, 1e-4, 0.90);
            if selected.is_empty() {
                break;
            }
            let mut added_cuts = 0usize;
            for gc in &selected {
                if let Some(lin) = substitute_slacks(gc, &rows, self.n, lo, hi) {
                    rows.push(AsmRow {
                        cols: lin.cols,
                        coeffs: lin.coeffs,
                        rhs: lin.rhs,
                        is_eq: false,
                    });
                    added_cuts += 1;
                }
            }
            if added_cuts == 0 {
                break;
            }
        }

        let n_tangents = rows.len() - n_base;
        let carry = basis.map(|b| self.binding_carry(rows, n_base, b));
        (
            ConvexNodeResult {
                status: LpStatus::Optimal,
                bound: last_bound,
                raw_bound: last_raw,
                x: last_x,
                oa_rounds,
                n_tangents,
            },
            carry,
        )
    }

    /// The [`NodeCarry`] of a node whose last LP ended at `basis`. `rows` may hold rows
    /// appended after that LP; they are not in the basis and are left out.
    fn binding_carry(&self, rows: Vec<AsmRow>, n_base: usize, basis: Basis) -> NodeCarry {
        let m = basis.col_status.len() - self.n;
        // Old column -> new column; `None` for the slack of a dropped row.
        let mut to: Vec<Option<usize>> = (0..self.n).map(Some).collect();
        let mut col_status = basis.col_status[..self.n].to_vec();
        let mut kept = Vec::new();
        for (r, row) in rows.into_iter().enumerate().take(m) {
            let status = basis.col_status[self.n + r];
            if r >= n_base && status == BASIC {
                to.push(None);
                continue;
            }
            to.push(Some(col_status.len()));
            col_status.push(status);
            if r >= n_base {
                kept.push(row);
            }
        }
        NodeCarry {
            rows: kept,
            basis: Basis {
                dse: None,
                col_status,
                basic_vars: basis.basic_vars.iter().filter_map(|&j| to[j]).collect(),
            },
        }
    }
}

/// Cap on the rows a single node may APPEND to its base relaxation (OA tangents
/// plus separated cuts), `max(8·n, 500)`.
///
/// The OA loop appends a tangent for every violated row at every vertex and never
/// removes one, so a row whose curvature blows up near the edge of its domain can
/// grind indefinitely: `clay0303hfsg`'s quadratic perspective `a²/s` at the
/// `s = 0.001` smoothing floor drove one node to **307 OA rounds / 2042 tangents**
/// on 99 structural columns, at which point the factorization broke down
/// (`numerical`, coefficient dynamism `7.3e8`) — the subtree was discarded and the
/// certificate poisoned (#879).
///
/// Stopping is a REFUSAL, not an approximation: the node LP is a relaxation for
/// any subset of tangents, so a capped node returns a valid (merely weaker) dual
/// bound, and a vertex reached without OA convergence still violates a nonlinear
/// row, so `is_integer_feasible` cannot mistake it for an incumbent.
///
/// The multiplier is set from measurement, not taste: over every in-repo instance
/// the kernel routes, the *healthy* ones peak at `2.4·n` appended rows
/// (`syn05m` 47/20, `syn05hfsg` 21/42, `cvxnonsep_psig40r` 2/82), so `8·n` clears
/// them by more than 3×, and the `500` floor keeps small models unconstrained.
fn appended_row_cap(n: usize) -> usize {
    (8 * n).max(500)
}

/// Extend a stored basis to `n_total` columns by making the appended slack
/// columns basic — a valid, dual-repairable warm start after rows/cols were
/// appended (each new column is its row's slack). No-op when already spanning.
fn extend_basis(mut basis: Basis, n_total: usize) -> Basis {
    for j in basis.col_status.len()..n_total {
        basis.col_status.push(BASIC);
        basis.basic_vars.push(j);
    }
    basis
}

/// Rewrite a standard-form cut `Σ coeffs·z ≥ rhs` (z = structural ‖ slacks) over
/// structural columns only, by substituting `s_r = b_r − A_r·x` for each row's
/// slack, then flip to `≤` form for a [`LinRow`]. Returns `None` if the resulting
/// row is empty or non-finite. Sound: `s_r = b_r − A_r·x` is an identity on the
/// feasible region, so the substituted structural cut holds for every
/// integer-feasible `x` the original cut was valid for.
///
/// `lo`/`hi` is the structural box the cut is used in. The substitution cancels: with
/// row entries near `1e10` the coefficients and the right-hand side round by `1e-6` of
/// the cut's own scale, which excluded a feasible point. Once that error can exceed
/// [`NEGLIGIBLE`] over the box, the right-hand side is relaxed by its bound. On a column
/// with no finite bound a coefficient's error has no bound over the box either: the
/// coefficient covers it ([`within_err_ge`]), and the cut is dropped where it cannot, or
/// where it is off by more than [`NEGLIGIBLE`].
fn substitute_slacks(
    gc: &GomoryCut,
    rows: &[AsmRow],
    n_struct: usize,
    lo: &[f64],
    hi: &[f64],
) -> Option<LinRow> {
    use std::collections::BTreeMap;
    let mut acc: BTreeMap<usize, f64> = BTreeMap::new();
    // Structural part (≥ form).
    for (j, &v) in gc.coeffs.iter().take(n_struct).enumerate() {
        if v != 0.0 {
            *acc.entry(j).or_insert(0.0) += v;
        }
    }
    let mut rhs_ge = gc.rhs;
    // Magnitude of everything summed, over the box, and the number of sums.
    let (mut mag, mut n_sub) = (gc.rhs.abs(), 0usize);
    // Rounding committed so far in the coefficient of each open column.
    let mut open_err: BTreeMap<usize, f64> = BTreeMap::new();
    // Slack part: column n_struct + r corresponds to rows[r].
    for (r, row) in rows.iter().enumerate() {
        let cs = gc.coeffs.get(n_struct + r).copied().unwrap_or(0.0);
        if cs == 0.0 {
            continue;
        }
        rhs_ge -= cs * row.rhs;
        mag += (cs * row.rhs).abs();
        n_sub += 1;
        for (c, v) in row.cols.iter().zip(row.coeffs.iter()) {
            let e = add_prod_err(acc.entry(*c).or_insert(0.0), -cs, *v);
            match finite_reach(lo[*c], hi[*c]) {
                Some(reach) => mag += (cs * v).abs() * reach,
                None => *open_err.entry(*c).or_insert(0.0) += e,
            }
        }
    }
    if open_err.values().any(|&e| e > NEGLIGIBLE) {
        crate::profile::incr(crate::profile::Ctr::KernelSubstRoundingDropped);
        return None;
    }
    for (j, e) in open_err {
        let v = acc.entry(j).or_insert(0.0);
        let Some(kept) = within_err_ge(*v, e, (lo[j], hi[j]), &mut rhs_ge) else {
            crate::profile::incr(crate::profile::Ctr::KernelSubstRoundingDropped);
            return None;
        };
        *v = kept;
    }
    if n_sub > 0 {
        // The structural terms enter each coefficient's sum too.
        for (j, &v) in gc.coeffs.iter().take(n_struct).enumerate() {
            mag += v.abs() * finite_reach(lo[j], hi[j]).unwrap_or(0.0);
        }
        let err = f64::EPSILON * (n_sub + 2) as f64 * mag;
        if err > NEGLIGIBLE {
            crate::profile::incr(crate::profile::Ctr::KernelSubstRoundingRelaxed);
            rhs_ge -= err;
        }
    }
    // acc·x ≥ rhs_ge  →  (−acc)·x ≤ −rhs_ge.
    let mut cols = Vec::with_capacity(acc.len());
    let mut coeffs = Vec::with_capacity(acc.len());
    for (c, v) in acc {
        if v == 0.0 || !v.is_finite() {
            if !v.is_finite() {
                return None;
            }
            continue;
        }
        cols.push(c);
        coeffs.push(-v);
    }
    if cols.is_empty() || !rhs_ge.is_finite() {
        return None;
    }
    Some(LinRow {
        cols,
        coeffs,
        rhs: -rhs_ge,
    })
}

// ── K2c: best-bound branch-and-cut tree ──────────────────────────────────────

/// Terminal state of the convex kernel tree. `Optimal` is emitted ONLY when the
/// dual bound has closed onto the incumbent within `gap_tol` — a residual gap
/// yields `Exhausted`/`NodeLimit`/`TimeLimit`, never a falsely-upgraded optimum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvexTreeStatus {
    /// Certified optimal (dual bound closed onto the incumbent).
    Optimal,
    /// Node budget exhausted with a residual gap.
    NodeLimit,
    /// Wall-clock deadline hit with a residual gap.
    TimeLimit,
    /// Tree fully explored but the residual gap did not close to `gap_tol`
    /// (numerical), or no incumbent was found.
    Exhausted,
    /// The root relaxation is infeasible.
    Infeasible,
}

/// Configuration for [`ConvexKernelSpec::solve_tree`].
#[derive(Clone, Debug)]
pub struct ConvexTreeConfig {
    /// Node budget.
    pub max_nodes: usize,
    /// Relative optimality gap tolerance.
    pub gap_tol: f64,
    /// Integrality tolerance.
    pub int_tol: f64,
    /// OA nonlinear-residual tolerance.
    pub oa_tol: f64,
    /// Per-node OA round cap.
    pub max_oa_rounds: usize,
    /// Per-node separation round cap (0 = no in-tree cutting).
    pub max_sep_rounds: usize,
    /// FBBT propagation round cap per node.
    pub fbbt_rounds: usize,
    /// Apply the DOMINATED-COLUMN upper bound (`tighten_dominated_columns`) after
    /// each node's FBBT. Unlike FBBT this is an OPTIMALITY-based reduction (it keeps
    /// an optimal solution, not every feasible point), so it carries its own flag.
    pub dominated_cols: bool,
    /// #2894: a child starts from its parent's binding rows and basis ([`NodeCarry`])
    /// instead of rebuilding its tangents from nothing; below the root a node stops on
    /// stalled tangents ([`StallLimits`]) and separates no cuts of its own (it has the
    /// root's); and among equal bounds the deeper node goes first, on the side its
    /// fraction rounds to. Off is the rebuild at every node.
    pub inherit: bool,
    /// Optional wall-clock deadline.
    pub deadline: Option<crate::clock::Instant>,
    /// Optional known-feasible incumbent objective (model sense) to seed pruning.
    pub initial_incumbent: Option<f64>,
}

impl Default for ConvexTreeConfig {
    fn default() -> Self {
        Self {
            max_nodes: 100_000,
            gap_tol: 1e-4,
            int_tol: 1e-5,
            oa_tol: 1e-6,
            max_oa_rounds: 60,
            max_sep_rounds: 12,
            fbbt_rounds: 20,
            dominated_cols: true,
            inherit: true,
            deadline: None,
            initial_incumbent: None,
        }
    }
}

/// Result of a convex kernel tree solve.
#[derive(Clone, Debug)]
pub struct ConvexTreeResult {
    /// Terminal status.
    pub status: ConvexTreeStatus,
    /// Best feasible objective (model sense), or `None` if none was found.
    pub incumbent: Option<f64>,
    /// Structural point of the incumbent (empty if none).
    pub incumbent_x: Vec<f64>,
    /// Best dual bound in the model sense (upper bound for max, lower for min).
    pub bound: f64,
    /// Nodes processed.
    pub node_count: usize,
    /// `node_count` at which the FIRST incumbent was found (unseeded runs only;
    /// `None` if no incumbent was found or the run was seeded). Measurement-only.
    pub first_incumbent_node: Option<usize>,
    /// Wall-clock seconds from tree start to the first incumbent (unseeded runs
    /// only; `None` otherwise). Measurement-only — never affects search.
    pub first_incumbent_secs: Option<f64>,
    /// Node LPs solved, over every node.
    pub lp_solves: usize,
}

/// A worklist node: the box `(lo, hi)`, the parent's rigorous dual bound, and the
/// branching that created it — `(var, frac_at_parent, is_down)` — used to update
/// pseudocosts once this node's own bound is known.
struct TreeNode {
    key: f64, // best-bound priority: pop the most promising node first (max-heap).
    parent_bound: f64,
    lo: Vec<f64>,
    hi: Vec<f64>,
    branch: Option<(usize, f64, bool)>,
    /// Order among equal `key`s, largest first (see [`ConvexTreeConfig::inherit`]).
    tie: usize,
    depth: usize,
    /// The parent's rows and basis, shared by its two children.
    carry: Option<std::rc::Rc<NodeCarry>>,
}
impl PartialEq for TreeNode {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}
impl Eq for TreeNode {}
impl PartialOrd for TreeNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TreeNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key
            .total_cmp(&other.key)
            .then(self.tie.cmp(&other.tie))
    }
}

impl ConvexKernelSpec {
    /// Interval FBBT over the linear rows (`≤` and `=`, both directions) plus
    /// integer rounding, tightening `(lo, hi)` in place to a fixpoint. Returns
    /// `false` if the box is proven empty. REQUIRED before the node LP: it makes
    /// the structural bounds finite so the Neumaier–Shcherbina safe bound
    /// certifies (an infinite structural bound meeting a roundoff reduced cost
    /// makes NS decline — the K1d finding).
    pub fn propagate_fbbt(&self, lo: &mut [f64], hi: &mut [f64], max_rounds: usize) -> bool {
        // Each pass tightens `a·x ≤ rhs` rows; equalities contribute both `a·x ≤ b`
        // and `−a·x ≤ −b`.
        let apply = |lo: &mut [f64],
                     hi: &mut [f64],
                     cols: &[usize],
                     coeffs: &[f64],
                     rhs: f64|
         -> Option<bool> {
            // Returns Some(changed) or None if the box is proven empty.
            let mut changed = false;
            for (jpos, &j) in cols.iter().enumerate() {
                let aj = coeffs[jpos];
                if aj == 0.0 {
                    continue;
                }
                // rest = Σ_{k≠j} min contribution (a_k>0 → lo, else hi), rounded
                // DOWN so it never exceeds the exact minimum (#1955; the #1537 D
                // treatment `spatial_propagate::tighten_le` already has). Nearest
                // rounding here cut exactly feasible points out of the box.
                let mut rest = 0.0;
                let mut ok = true;
                for (kpos, &k) in cols.iter().enumerate() {
                    if kpos == jpos {
                        continue;
                    }
                    let ak = coeffs[kpos];
                    let v = if ak > 0.0 { lo[k] } else { hi[k] };
                    if !v.is_finite() {
                        ok = false;
                        break;
                    }
                    rest = add_down(rest, mul_down(ak, v));
                }
                if !ok {
                    continue;
                }
                // Upper bound on the residual, divided outward: an upper bound on
                // x_j for a_j > 0, a lower bound for a_j < 0.
                let resid = sub_up(rhs, rest);
                let bnd = if aj > 0.0 {
                    div_up(resid, aj)
                } else {
                    div_down(resid, aj)
                };
                if aj > 0.0 {
                    let nb = if self.integrality[j] {
                        (bnd + 1e-9).floor()
                    } else {
                        bnd
                    };
                    if nb < hi[j] - 1e-9 {
                        hi[j] = nb;
                        changed = true;
                    }
                } else {
                    let nb = if self.integrality[j] {
                        (bnd - 1e-9).ceil()
                    } else {
                        bnd
                    };
                    if nb > lo[j] + 1e-9 {
                        lo[j] = nb;
                        changed = true;
                    }
                }
                if lo[j] > hi[j] + 1e-7 {
                    return None;
                }
            }
            Some(changed)
        };

        for _ in 0..max_rounds.max(1) {
            let mut changed = false;
            for row in &self.le_rows {
                match apply(lo, hi, &row.cols, &row.coeffs, row.rhs) {
                    None => return false,
                    Some(c) => changed |= c,
                }
            }
            for row in &self.eq_rows {
                match apply(lo, hi, &row.cols, &row.coeffs, row.rhs) {
                    None => return false,
                    Some(c) => changed |= c,
                }
                let neg: Vec<f64> = row.coeffs.iter().map(|v| -v).collect();
                match apply(lo, hi, &row.cols, &neg, -row.rhs) {
                    None => return false,
                    Some(c) => changed |= c,
                }
            }
            if !changed {
                break;
            }
        }
        // Final integer rounding on the box.
        for ((lj, hj), &is_int) in lo
            .iter_mut()
            .zip(hi.iter_mut())
            .zip(self.integrality.iter())
        {
            if is_int {
                *lj = (*lj - 1e-9).ceil();
                *hj = (*hj + 1e-9).floor();
                if *lj > *hj + 1e-7 {
                    return false;
                }
            }
        }
        true
    }

    /// Give a finite upper bound to each **dominated cost column** — a column that
    /// is unbounded above and that the problem only ever pushes DOWN (#871/#879).
    ///
    /// FBBT cannot close such a column: it is bounded from below only. `clay0303hfsg`
    /// has six (its fixed-charge cost variables `x81..x86`, objective coefficients
    /// 300/240/100/…). An infinite structural `ub` is what makes the node LP break
    /// down (`numerical`) and the Neumaier–Shcherbina safe bound decline — measured
    /// on `clay0303hfsg` (#879): 12 of 453 nodes exited `numerical`, poisoning the
    /// certificate, and every one of those failures disappears once these six columns
    /// are finite.
    ///
    /// ## Why the bound is valid (this is an OPTIMALITY argument, not FBBT)
    ///
    /// A column `j` qualifies only when ALL of these hold:
    ///
    /// * `hi[j]` is `+∞`;
    /// * its coefficient in the MINIMIZED objective is `> 0` — raising `x_j` strictly
    ///   costs more;
    /// * it appears in NO equality row and in NO nonlinear row — so the only thing
    ///   that can constrain it is a `≤` row;
    /// * every `≤` row containing it has `a_ij < 0`, i.e. reads
    ///   `x_j ≥ (rest − rhs)/(−a_ij)` — the row only ever bounds `x_j` from BELOW;
    /// * each such row's remaining max-activity over the box is finite.
    ///
    /// Then set `U_j = max(lo[j], max_i (maxact_rest_i − rhs_i)/(−a_ij))`. For ANY
    /// feasible point of this node with `x_j > U_j`, lowering `x_j` to `U_j` keeps
    /// every row satisfied (`U_j` is the largest value the rows can require of `x_j`
    /// anywhere in the box) and strictly lowers the objective. So an optimal solution
    /// with `x_j ≤ U_j` always exists: adding `x_j ≤ U_j` leaves the node's optimal
    /// VALUE unchanged, for the LP relaxation and for the node's true subproblem
    /// alike. The dual bound therefore stays valid and fathoming stays correct.
    ///
    /// Note this differs from FBBT in kind: FBBT keeps every feasible point, this
    /// keeps only an optimal one. That is why it is flagged separately
    /// (`ConvexTreeConfig::dominated_cols`) rather than folded into `propagate_fbbt`.
    /// Any incumbent it admits is still genuinely feasible (the reduction only ever
    /// DROPS feasible points, never adds any).
    pub fn tighten_dominated_columns(&self, lo: &[f64], hi: &mut [f64]) -> bool {
        let cand: Vec<usize> = (0..self.n)
            .filter(|&j| hi[j].is_infinite() && hi[j] > 0.0)
            .collect();
        if cand.is_empty() {
            return false;
        }
        // Structural disqualifiers: any appearance in an equality or nonlinear row
        // means the "only pushed down" argument does not hold.
        let mut blocked = vec![false; self.n];
        for row in &self.eq_rows {
            for &c in &row.cols {
                blocked[c] = true;
            }
        }
        for row in &self.nl_rows {
            for &c in &row.lin.cols {
                blocked[c] = true;
            }
            for t in &row.terms {
                for &c in &t.arg.cols {
                    blocked[c] = true;
                }
                if let Some(s) = &t.scale {
                    for &c in &s.cols {
                        blocked[c] = true;
                    }
                }
            }
        }
        // The kernel minimizes `sense·c`, so this is the coefficient that matters.
        let sense = if self.sense_max { -1.0 } else { 1.0 };
        let mut changed = false;
        for j in cand {
            if blocked[j] || sense * self.c[j] <= 0.0 || !lo[j].is_finite() {
                continue;
            }
            let mut ub = lo[j];
            let mut ok = true;
            for row in &self.le_rows {
                let Some(pos) = row.cols.iter().position(|&c| c == j) else {
                    continue;
                };
                let aj = row.coeffs[pos];
                if aj >= 0.0 {
                    ok = false; // this row can bound x_j from ABOVE — argument fails
                    break;
                }
                // max activity of the rest of the row over the box
                let mut maxact = 0.0;
                for (kpos, &k) in row.cols.iter().enumerate() {
                    if kpos == pos {
                        continue;
                    }
                    let ak = row.coeffs[kpos];
                    let v = if ak > 0.0 { hi[k] } else { lo[k] };
                    if !v.is_finite() {
                        ok = false;
                        break;
                    }
                    maxact += ak * v;
                }
                if !ok {
                    break;
                }
                ub = ub.max((maxact - row.rhs) / (-aj));
            }
            if ok && ub.is_finite() {
                // Relative safety margin: the bound must never sit BELOW the value an
                // optimal solution needs, so round it outward past accumulated roundoff.
                let mut cap = ub + 1e-9 * (1.0 + ub.abs());
                // An integer column must keep an integral cap: a fractional one
                // (e.g. `z >= b/2` gives 0.5) is floored by the next FBBT pass,
                // which then cuts off the integer value the rows need (#2726).
                // Rounding UP keeps every row satisfiable at `ceil(U)`.
                if self.integrality[j] {
                    cap = cap.ceil();
                }
                if !cap.is_finite() {
                    continue;
                }
                hi[j] = cap;
                changed = true;
            }
        }
        changed
    }

    /// Is `x` integer-integral on all integer columns AND OA-tight (every convex
    /// row satisfied to `oa_tol`)? Such an LP vertex is genuinely feasible → a
    /// valid incumbent (the minimal LP-NLP-BB primal; K3 adds NLP/rounding).
    fn is_integer_feasible(&self, x: &[f64], int_tol: f64, oa_tol: f64) -> bool {
        for (&is_int, &xj) in self.integrality.iter().zip(x.iter()) {
            if is_int && (xj - xj.round()).abs() > int_tol {
                return false;
            }
        }
        self.nl_rows.iter().all(|r| r.residual(x) <= oa_tol)
    }

    /// `x` with every integer column rounded to its nearest integer -- the point a
    /// tolerance-integral vertex actually CLAIMS (#2727). The objective and the
    /// rows must be judged here, not at the fractional vertex: a binary at `2^-17`
    /// on a `256·b` objective term carries `2^-9` of value the claim does not have.
    fn snap_integers(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(self.integrality.iter())
            .map(|(&xj, &is_int)| if is_int { xj.round() } else { xj })
            .collect()
    }

    /// Is the snapped point `x` feasible for every row (linear `<=`, linear `=`,
    /// convex) and inside the node box `[lo, hi]`? Linear rows use a tolerance
    /// scaled by the row's activity; convex rows use `oa_tol` as the
    /// tolerance-integral check does (#2727).
    fn snapped_point_is_feasible(&self, x: &[f64], lo: &[f64], hi: &[f64], oa_tol: f64) -> bool {
        const LIN_TOL: f64 = 1e-6;
        let row_scale = |r: &LinRow| {
            r.cols
                .iter()
                .zip(r.coeffs.iter())
                .map(|(&c, a)| (a * x[c]).abs())
                .fold(r.rhs.abs(), f64::max)
                .max(1.0)
        };
        let act = |r: &LinRow| -> f64 {
            r.cols
                .iter()
                .zip(r.coeffs.iter())
                .map(|(&c, a)| a * x[c])
                .sum()
        };
        for (j, &xj) in x.iter().enumerate() {
            let tol = 1e-9 * (1.0 + xj.abs());
            if xj < lo[j] - tol || xj > hi[j] + tol {
                return false;
            }
        }
        self.le_rows
            .iter()
            .all(|r| act(r) - r.rhs <= LIN_TOL * row_scale(r))
            && self
                .eq_rows
                .iter()
                .all(|r| (act(r) - r.rhs).abs() <= LIN_TOL * row_scale(r))
            && self.nl_rows.iter().all(|r| r.residual(x) <= oa_tol)
    }

    /// The integer column whose value deviates most from its nearest integer,
    /// counting deviations INSIDE `int_tol` (#2727). Used when a tolerance-integral
    /// vertex's rounded point does not close its node: the remaining fractionality
    /// is what the vertex's bound rests on, so it is what must be branched on.
    /// `None` when every integer column is exactly integral.
    fn most_deviating_integer(&self, x: &[f64]) -> Option<usize> {
        let mut best = 0.0;
        let mut bj = None;
        for (j, (&is_int, &xj)) in self.integrality.iter().zip(x.iter()).enumerate() {
            if is_int {
                let d = (xj - xj.round()).abs();
                if d > best {
                    best = d;
                    bj = Some(j);
                }
            }
        }
        bj
    }

    /// The fractional integer column with the highest pseudocost score (SCIP
    /// product rule); falls back toward most-fractional for unobserved variables
    /// (their default pseudocost makes the score track fractionality). `None` if
    /// all integers are integral.
    fn select_branch(&self, x: &[f64], pcosts: &Pseudocosts, int_tol: f64) -> Option<usize> {
        let mut best = f64::NEG_INFINITY;
        let mut bj = None;
        for (j, (&is_int, &xj)) in self.integrality.iter().zip(x.iter()).enumerate() {
            if is_int {
                let f = xj - xj.floor();
                if f.min(1.0 - f) > int_tol {
                    let s = pcosts.score(j, f);
                    if s > best {
                        best = s;
                        bj = Some(j);
                    }
                }
            }
        }
        bj
    }

    /// The objective `c·x` in the model sense.
    fn objective(&self, x: &[f64]) -> f64 {
        self.c.iter().zip(x.iter()).map(|(c, x)| c * x).sum()
    }

    /// Best-bound LP-OA branch-and-cut over the global box `(lb, hi)`. Best-bound
    /// worklist, per-node FBBT + `solve_node_cut`, sound fathoming on the NS safe
    /// bound, branch on the most-fractional integer. Never reports `Optimal`
    /// unless the dual bound closes onto the incumbent within `gap_tol`.
    pub fn solve_tree(&self, config: &ConvexTreeConfig, opts: &SimplexOptions) -> ConvexTreeResult {
        let start = crate::clock::Instant::now();
        // First-incumbent latency (measurement-only; unseeded runs). Records the
        // node index and wall-clock seconds when the tree first finds an incumbent.
        let seeded = config.initial_incumbent.is_some();
        let mut first_inc: Option<(usize, f64)> = None;
        let sense = if self.sense_max { 1.0 } else { -1.0 };
        // Work in a "maximize sense·bound" convention: priority = sense·bound so
        // the heap always pops the most promising node; incumbent improves when
        // sense·obj increases; fathom when sense·dual ≤ sense·incumbent + gap.
        let worse = f64::NEG_INFINITY; // sense·(worst possible objective)
        let mut inc_sense = config.initial_incumbent.map(|v| sense * v).unwrap_or(worse);
        let mut incumbent_x: Vec<f64> = Vec::new();
        // Pseudocost branching (SCIP product rule) — far fewer nodes than
        // most-fractional. Costs are learned in the tree's own "maximize sense·bound"
        // convention negated to a minimize (lower-bound-rising) convention.
        let mut pcosts = Pseudocosts::new(self.n);
        // Root node over the FBBT-propagated global box.
        let mut root_lo = self.lb.clone();
        let mut root_hi = self.ub.clone();
        if !self.propagate_fbbt(&mut root_lo, &mut root_hi, config.fbbt_rounds) {
            return ConvexTreeResult {
                status: ConvexTreeStatus::Infeasible,
                incumbent: None,
                incumbent_x: Vec::new(),
                bound: worse,
                node_count: 0,
                first_incumbent_node: None,
                first_incumbent_secs: None,
                lp_solves: 0,
            };
        }

        let mut heap = std::collections::BinaryHeap::new();
        heap.push(TreeNode {
            key: f64::INFINITY,
            // The trivial dual bound is the WORST-case objective (−∞ for a min, +∞
            // for a max), which in this loop's "maximize sense·bound" convention is
            // `sense·(∓∞) = +∞` for BOTH senses. Writing `sense * INFINITY` gave −∞
            // for a minimization — the *best* value in the convention — so the root
            // looked already fathomed against any seeded incumbent and the gap check
            // fired on node 0. A seeded `min` then certified the SEED as optimal
            // (measured: seed 9.0 on a spec whose true optimum is 2.5 returned
            // `Optimal, bound=9, nodes=0`). Maximization was correct by accident.
            parent_bound: f64::INFINITY,
            lo: root_lo,
            hi: root_hi,
            branch: None,
            tie: 0,
            depth: 0,
            carry: None,
        });

        let mut node_count = 0usize;
        let mut lp_solves = 0usize;
        let mut status = ConvexTreeStatus::Exhausted;
        // Rigorous reported dual bound: the max dual bound over every node that
        // leaves the tree WITHOUT being branched (fathomed-by-bound, integer-feasible,
        // no-branch-var). Each such node's dual is a valid upper bound on its
        // subtree's optimum, so this is a valid upper bound on the whole problem —
        // and, unlike the frontier max, it never drops below the true optimum when
        // a late (tolerance-feasible) incumbent is accepted. `+= frontier` at the end.
        let mut leaf_dual_sense = f64::NEG_INFINITY;
        // A node that leaves the tree WITHOUT either a certified dual bound or a
        // proof that its box is empty has had its subtree silently discarded — the
        // frontier draining afterwards proves nothing. Certifying optimality on such
        // a run would be a FALSE CERTIFICATE (observed on clay0303hfsg: every node
        // dropped `numerical`, no leaf dual was ever recorded, yet the tree reported
        // `optimal` with the incumbent's own objective standing in for the dual
        // bound and the incumbent itself clamped to ±inf). Poison the certificate.
        let mut uncertified_drop = false;

        while let Some(node) = heap.pop() {
            // Global dual bound = best (largest sense·bound) still on the frontier,
            // including this node.
            // Frontier max (sense convention) — drives the gap-close TERMINATION test.
            let global_dual_sense = node.parent_bound.max(
                heap.iter()
                    .map(|n| n.parent_bound)
                    .fold(f64::NEG_INFINITY, f64::max),
            );

            // Gap check: if the best remaining dual has closed onto the incumbent,
            // the whole tree is certified.
            if inc_sense > worse
                && !uncertified_drop
                && global_dual_sense <= inc_sense + config.gap_tol * inc_sense.abs().max(1.0)
            {
                // Gap closed on the frontier. This certifies the WHOLE problem only
                // if no subtree was silently discarded — an uncertified drop leaves a
                // region with no bound at all, so a closed frontier gap proves nothing.
                status = ConvexTreeStatus::Optimal;
                // #1597: `node` was popped off the frontier but never solved, so
                // the end-of-tree `frontier_max` (taken over `heap`) no longer sees
                // it. Its parent bound is the only bound its subtree has; fold it in
                // here, at every early exit, or the reported bound silently drops
                // the BEST open node — the one the heap pops first. Measured on
                // `cvxnonsep_psig40r` at the deadline: bound 86.9096 reported
                // against the known optimum 86.5451 (a false dual bound).
                leaf_dual_sense = leaf_dual_sense.max(node.parent_bound);
                break;
            }
            if crate::clock::over(config.deadline) {
                status = ConvexTreeStatus::TimeLimit;
                leaf_dual_sense = leaf_dual_sense.max(node.parent_bound);
                break;
            }
            if node_count >= config.max_nodes {
                status = ConvexTreeStatus::NodeLimit;
                leaf_dual_sense = leaf_dual_sense.max(node.parent_bound);
                break;
            }
            // Fathom by parent bound vs incumbent.
            if inc_sense > worse
                && node.parent_bound <= inc_sense + config.gap_tol * inc_sense.abs().max(1.0)
            {
                leaf_dual_sense = leaf_dual_sense.max(node.parent_bound);
                continue;
            }
            node_count += 1;

            // FBBT the child box (root already propagated, but branching added
            // bounds that propagate further).
            let mut lo = node.lo;
            let mut hi = node.hi;
            if !self.propagate_fbbt(&mut lo, &mut hi, config.fbbt_rounds) {
                continue; // empty box → fathom
            }
            // Optimality-based: close any dominated cost column FBBT cannot reach, so
            // the node LP does not break down on an infinite structural bound and its
            // NS safe bound certifies (#871/#879). Re-propagate, since a new finite
            // `ub` feeds FBBT.
            if config.dominated_cols
                && self.tighten_dominated_columns(&lo, &mut hi)
                && !self.propagate_fbbt(&mut lo, &mut hi, config.fbbt_rounds)
            {
                continue; // empty box → fathom
            }

            // Node relaxation: the per-node cold `solve_node_cut`. (The #807 shared
            // persistent-LP route, `DISCOPT_CVX_NATIVELP`, was retired by #2211 on
            // its W2 panel: cert-clean but net-negative wall on the seeded rsyn*
            // panel, 26.2 s ON vs 19.9 s OFF; `docs/dev/native-warmlp-plan.md` §8.
            // The W0 probe, `warmlp_w0_probe`, keeps the shared LP as an instrument.)
            // #911: the node loop gets the tree's deadline, so a single slow node
            // can no longer overrun the whole budget between two deadline polls.
            let below_root = config.inherit && node_count > 1;
            let (r, carry) = self.solve_node_from(
                &lo,
                &hi,
                config.oa_tol,
                config.max_oa_rounds,
                if below_root { 0 } else { config.max_sep_rounds },
                opts,
                config.deadline,
                node.carry.as_deref(),
                if below_root {
                    StallLimits::NODE
                } else {
                    StallLimits::NONE
                },
                config.int_tol,
            );
            let carry = carry.filter(|_| config.inherit).map(std::rc::Rc::new);
            lp_solves += r.oa_rounds;
            // #871: a node that breaks down numerically has proven nothing, so
            // poisoning the certificate is correct -- but premature. The breakdown is
            // caused by the separated pool itself: on clay0303hfsg one node reached
            // 307 OA rounds / 2042 tangents with coefficient dynamism 7.3e8 before the
            // factorization failed. Re-solving the SAME box with `solve_node` (K1,
            // OA-only, no integrality separation) is a *different, weaker* relaxation:
            // every cut dropped can only enlarge the feasible region, so its optimum
            // stays a valid bound in the sense convention -- weaker, never tighter,
            // which is the sound direction. Only if that also fails is the subtree
            // genuinely unexplored.
            //
            // This is #871 step 2's retry-with-fewer-cuts. It is NOT a tolerance tweak:
            // no threshold moves and nothing is relaxed. The thing to avoid is lowering
            // `max_sep_rounds` globally, which would cost separation everywhere it is
            // net-positive.
            // #871: a node that breaks down numerically has proven nothing, so
            // poisoning the certificate is correct -- but premature. The breakdown is
            // caused by the separated pool itself: on clay0303hfsg one node reached
            // 307 OA rounds / 2042 tangents with coefficient dynamism 7.3e8 before the
            // factorization failed. Re-solving the SAME box with `solve_node` (K1,
            // OA-only, no integrality separation) is a *different, weaker* relaxation:
            // every cut dropped can only enlarge the feasible region, so its optimum
            // stays a valid bound in the sense convention -- weaker, never tighter,
            // which is the sound direction. Only if that also fails is the subtree
            // genuinely unexplored.
            //
            // This is #871 step 2's retry-with-fewer-cuts. It is NOT a tolerance tweak:
            // no threshold moves and nothing is relaxed. The thing to avoid is lowering
            // `max_sep_rounds` globally, which would cost separation everywhere it is
            // net-positive.
            //
            // Deliberately scoped to the non-`Optimal` exit. The sibling symptom -- an
            // `Optimal` LP whose Neumaier-Shcherbina bound is `-inf` -- was also tried
            // here and MEASURED to be a no-op: `cvxnonsep_psig40r` returns
            // `exhausted`/`-inf` at node 1 both with and without that retry, because
            // its NS decline is not caused by the separated pool. Unmeasured code does
            // not ship; that face of #871 stays open.
            let r = if matches!(r.status, LpStatus::Optimal | LpStatus::Infeasible) {
                r
            } else {
                let retry = self.solve_node_until(
                    &lo,
                    &hi,
                    config.oa_tol,
                    config.max_oa_rounds,
                    opts,
                    config.deadline,
                );
                lp_solves += retry.oa_rounds;
                retry
            };
            if r.status != LpStatus::Optimal {
                // A PROVEN-infeasible node is a legitimate fathom — its subtree is
                // genuinely empty. Unbounded / numerical / iteration-limit is NOT:
                // the subtree is simply unexplored, so the certificate is poisoned.
                if r.status != LpStatus::Infeasible {
                    uncertified_drop = true;
                    // #1597: the subtree leaves the tree unexplored, so its only
                    // bound is the parent's (valid for every child box). Without
                    // this the reported dual bound is the max over the OTHER
                    // subtrees and can sit above the true optimum.
                    leaf_dual_sense = leaf_dual_sense.max(node.parent_bound);
                }
                continue;
            }
            // Node dual in the sense convention, floored by the parent (rigorous:
            // a child's bound can only be ≤ the parent's in sense convention).
            let node_dual_sense = (sense * r.bound).min(node.parent_bound);
            if node_count == 1 && node.branch.is_none() && node_dual_sense == f64::INFINITY {
                // #1597: the ROOT relaxation solved but its Neumaier–Shcherbina
                // bound declined, so nothing above any leaf is bounded and the
                // tree can certify only if every leaf does. Measured over every
                // MINLPLib instance (<= 2000 vars) the kernel accepts (144 routed),
                // 6 have such a root and NONE certified within a 10 s budget —
                // each burned the whole budget (normcon20r/30r, nsig20r/30r,
                // psig30r, psig40r). The one "optimal" on main (nsig20r) stood on
                // the incumbent-as-bound fallback, which now requires a bounded
                // tree. Give the budget back to the default path instead: no
                // bound, no certificate, and the declined attempt still hands
                // over its incumbent.
                uncertified_drop = true;
                leaf_dual_sense = f64::INFINITY;
                break;
            }
            if !node_dual_sense.is_finite() {
                // Uncertified node bound → cannot fathom on it, but we can still
                // branch to make progress; treat its dual as the parent's.
            }
            // Learn a pseudocost from the branch that created this node. In the
            // minimize (lower-bound-rising) convention the bound is −sense·dual, so
            // the gain of tightening = node.parent_bound − node_dual_sense ≥ 0.
            if let Some((var, frac, is_down)) = node.branch {
                if node_dual_sense.is_finite() && node.parent_bound.is_finite() {
                    pcosts.update(var, -node.parent_bound, -node_dual_sense, frac, is_down);
                }
            }
            // Fathom by node bound.
            if inc_sense > worse
                && node_dual_sense <= inc_sense + config.gap_tol * inc_sense.abs().max(1.0)
            {
                leaf_dual_sense = leaf_dual_sense.max(node_dual_sense);
                continue;
            }

            // Incumbent from an integer-feasible OA-tight vertex. The node's own
            // (rigorous) dual bound is a valid upper bound on this leaf and is
            // recorded so the reported bound never sits below the incumbent.
            //
            // #2727: the vertex is only tolerance-integral, so the incumbent is its
            // ROUNDED point, judged (rows and objective) at that point. The node
            // closes only when that incumbent closes the node's own bound; otherwise
            // the bound rests on the sub-tolerance fractionality, and that column is
            // branched on.
            let mut branch_col: Option<usize> = None;
            if self.is_integer_feasible(&r.x, config.int_tol, config.oa_tol * 10.0) {
                let Some(jdev) = self.most_deviating_integer(&r.x) else {
                    // Exactly integral: the vertex IS its claimed point.
                    leaf_dual_sense = leaf_dual_sense.max(node_dual_sense);
                    let obj_sense = sense * self.objective(&r.x);
                    if obj_sense > inc_sense {
                        inc_sense = obj_sense;
                        incumbent_x = r.x.clone();
                        if !seeded && first_inc.is_none() {
                            first_inc = Some((node_count, start.elapsed().as_secs_f64()));
                        }
                    }
                    continue; // integral node → nothing to branch
                };
                let xr = self.snap_integers(&r.x);
                if self.snapped_point_is_feasible(&xr, &lo, &hi, config.oa_tol * 10.0) {
                    let obj_sense = sense * self.objective(&xr);
                    if obj_sense > inc_sense {
                        inc_sense = obj_sense;
                        incumbent_x = xr;
                        if !seeded && first_inc.is_none() {
                            first_inc = Some((node_count, start.elapsed().as_secs_f64()));
                        }
                    }
                    if node_dual_sense <= inc_sense + config.gap_tol * inc_sense.abs().max(1.0) {
                        leaf_dual_sense = leaf_dual_sense.max(node_dual_sense);
                        continue; // closed by its own rounded point
                    }
                }
                // The rounded point violates a row or leaves this node's gap open:
                // the bound rests on the sub-tolerance fractionality. Branch on it.
                branch_col = Some(jdev);
            }

            // Branch on the highest pseudocost-score fractional integer.
            let Some(j) = branch_col.or_else(|| self.select_branch(&r.x, &pcosts, config.int_tol))
            else {
                leaf_dual_sense = leaf_dual_sense.max(node_dual_sense);
                continue;
            };
            let xj = r.x[j];
            let frac = xj - xj.floor();
            let branch_key = node_dual_sense;
            let depth = node.depth + 1;
            let tie = |up: bool| match config.inherit {
                true => 2 * depth + usize::from(up == (frac > 0.5)),
                false => 0,
            };
            // Down child: x_j ≤ floor(x_j).
            {
                let clo = lo.clone();
                let mut chi = hi.clone();
                chi[j] = xj.floor();
                if clo[j] <= chi[j] + 1e-9 {
                    heap.push(TreeNode {
                        key: branch_key,
                        parent_bound: node_dual_sense,
                        lo: clo,
                        hi: chi,
                        branch: Some((j, frac, true)),
                        tie: tie(false),
                        depth,
                        carry: carry.clone(),
                    });
                }
            }
            // Up child: x_j ≥ ceil(x_j).
            {
                let mut clo = lo;
                let chi = hi;
                clo[j] = xj.ceil();
                if clo[j] <= chi[j] + 1e-9 {
                    heap.push(TreeNode {
                        key: branch_key,
                        parent_bound: node_dual_sense,
                        lo: clo,
                        hi: chi,
                        branch: Some((j, frac, false)),
                        tie: tie(true),
                        depth,
                        carry,
                    });
                }
            }
        }

        if heap.is_empty()
            && status == ConvexTreeStatus::Exhausted
            && inc_sense > worse
            && !uncertified_drop
        {
            // Frontier drained with an incumbent AND every node accounted for:
            // fully certified. With `uncertified_drop` the drain proves nothing.
            status = ConvexTreeStatus::Optimal;
        }
        // Reported dual bound = max over all tree leaves (fathomed/incumbent) AND
        // the nodes still on the frontier at termination — a rigorous upper bound
        // (sense convention) on the true optimum.
        let frontier_max = heap
            .iter()
            .map(|n| n.parent_bound)
            .fold(f64::NEG_INFINITY, f64::max);
        let dual_sense = leaf_dual_sense.max(frontier_max);

        // The incumbent objective from a tolerance-feasible OA vertex can slightly
        // exceed the true optimum (hence the rigorous dual bound). Report it clamped
        // to the dual bound so the certificate stays consistent (bound ≥ incumbent
        // for max / ≤ for min); the incumbent POINT is still returned.
        let incumbent = if inc_sense > worse {
            // Clamp ONLY against a finite dual: `min`-ing against an infinite
            // `dual_sense` would report ±inf as the incumbent objective even though
            // the incumbent POINT is a perfectly ordinary feasible vector.
            Some(
                sense
                    * if dual_sense.is_finite() {
                        inc_sense.min(dual_sense)
                    } else {
                        inc_sense
                    },
            )
        } else {
            None
        };
        let bound = if dual_sense.is_finite() {
            sense * dual_sense
        } else if dual_sense == f64::NEG_INFINITY && inc_sense > worse && !uncertified_drop {
            // `+∞` (sense convention) means some subtree left the tree carrying
            // no bound at all (#1597: an unsolved popped node, or a leaf whose
            // NS bound declined at the root); that is "no bound", never the
            // incumbent.
            // No leaf produced a finite dual, but every node was accounted for, so
            // the incumbent itself is the tight bound. With `uncertified_drop` that
            // reasoning does not hold — report "no bound" rather than pass the
            // incumbent's own objective off as a dual bound.
            sense * inc_sense
        } else {
            sense * f64::INFINITY
        };
        ConvexTreeResult {
            // An Optimal claim needs a bound to stand on: a `+∞` (sense) dual means a
            // subtree is unbounded by anything this tree proved (#1597).
            status: if (incumbent.is_none() || dual_sense == f64::INFINITY)
                && status == ConvexTreeStatus::Optimal
            {
                ConvexTreeStatus::Exhausted
            } else {
                status
            },
            incumbent,
            incumbent_x,
            bound,
            node_count,
            first_incumbent_node: first_inc.map(|(nc, _)| nc),
            first_incumbent_secs: first_inc.map(|(_, s)| s),
            lp_solves,
        }
    }
}

// ===========================================================================
// W0 ENTRY-EXPERIMENT PROBE (#807) — TEMPORARY, reverted after W0 records.
// Measures the core native-warm-LP claim: a SHARED LP (base rows + a growing,
// globally-valid OA-tangent pool with FIXED root-box slack caps) whose optimal
// basis is carried across nodes and dual-warm reoptimized per node via
// bounds-in-place, vs today's per-node cold `solve_node_cut`. No cuts (OA only),
// exactly the W0 scope. NOT wired into any shipped path.
// ===========================================================================

/// Per-node W0 measurement.
#[derive(Clone, Debug, Default)]
pub struct W0NodeStat {
    /// Cold `solve_node_cut(sep=0)` wall, microseconds.
    pub cold_us: f64,
    /// Warm shared-LP node solve (reoptimize + OA-reconverge) wall, microseconds.
    pub warm_us: f64,
    /// Dual-simplex pivots the warm node solve took (summed over OA rounds).
    pub warm_pivots: usize,
    /// |warm bound − cold bound| (model sense) — the parity check.
    pub bound_diff: f64,
    /// Warm solve produced a finite, certifying NS safe bound.
    pub ns_ok: bool,
    /// New tangents the warm path had to append (pool-amortization metric).
    pub new_tangents: usize,
    /// Tangent-pool size entering this node.
    pub pool_before: usize,
    /// This node was a best-bound JUMP (its parent was not the previous node).
    pub is_jump: bool,
    /// Cold node bound (model sense) — the reference.
    pub cold_bound: f64,
    /// Warm node bound (model sense) — checked against the oracle for soundness.
    pub warm_bound: f64,
}

/// The shared-LP prototype for W0: base rows ‖ a growing OA-tangent pool with
/// FIXED root-box slack caps, a carried basis, structural bounds set per node.
struct W0WarmLp {
    n: usize,
    sign: f64,
    rows: Vec<AsmRow>,
    b: Vec<f64>,           // per row: rhs
    age: Vec<u32>,         // per row: rounds non-binding (base rows stay 0, never GC'd)
    n_base: usize,         // base rows never aged/dropped
    last_full_x: Vec<f64>, // last solve's full point (structural ‖ slacks), for aging
    sp: SparseCols,        // cached CSC of `rows`
    dirty: bool,           // rows changed since `sp` last built
    basis: Option<Basis>,
}

impl W0WarmLp {
    fn new(spec: &ConvexKernelSpec) -> Self {
        let sign = if spec.sense_max { -1.0 } else { 1.0 };
        let mut rows: Vec<AsmRow> = Vec::new();
        for r in &spec.le_rows {
            rows.push(AsmRow {
                cols: r.cols.clone(),
                coeffs: r.coeffs.clone(),
                rhs: r.rhs,
                is_eq: false,
            });
        }
        for r in &spec.eq_rows {
            rows.push(AsmRow {
                cols: r.cols.clone(),
                coeffs: r.coeffs.clone(),
                rhs: r.rhs,
                is_eq: true,
            });
        }
        let n_base = rows.len();
        W0WarmLp {
            n: spec.n,
            sign,
            b: rows.iter().map(|r| r.rhs).collect(),
            age: vec![0; n_base],
            n_base,
            last_full_x: Vec::new(),
            rows,
            sp: SparseCols::from_csc(vec![0], Vec::new(), Vec::new()),
            dirty: true,
            basis: None,
        }
    }

    /// SCIP-style tangent aging + GC (#807 W0 re-scope): age each tangent by the
    /// rounds it sits non-binding at the last optimum (reset when it binds), then,
    /// if the tangent pool exceeds `pool_cap`, drop the most-aged non-binding
    /// tangents down to `pool_cap`. Dropping a tangent is SOUND — it only loosens
    /// the (still valid) relaxation, and the OA loop re-derives it if a later node
    /// violates that row. Base rows are never dropped. A drop invalidates the basis
    /// (next solve cold). `pool_cap == 0` disables GC.
    fn age_and_gc(&mut self, tol: f64, pool_cap: usize, max_age: u32) {
        if self.last_full_x.len() < self.n + self.rows.len() {
            return;
        }
        for r in self.n_base..self.rows.len() {
            let slack = self.last_full_x[self.n + r].abs();
            if slack > tol {
                self.age[r] = self.age[r].saturating_add(1);
            } else {
                self.age[r] = 0;
            }
        }
        let n_tan = self.rows.len() - self.n_base;
        if pool_cap == 0 || n_tan <= pool_cap {
            return;
        }
        // Candidates: aged, non-binding tangents; most-aged dropped first.
        let mut drop_idx: Vec<usize> = (self.n_base..self.rows.len())
            .filter(|&r| self.age[r] >= max_age)
            .collect();
        drop_idx.sort_by_key(|&r| std::cmp::Reverse(self.age[r]));
        drop_idx.truncate(n_tan.saturating_sub(pool_cap));
        if drop_idx.is_empty() {
            return;
        }
        let drop: std::collections::HashSet<usize> = drop_idx.into_iter().collect();
        let mut keep_rows = Vec::with_capacity(self.rows.len() - drop.len());
        let mut keep_b = Vec::with_capacity(keep_rows.capacity());
        let mut keep_age = Vec::with_capacity(keep_rows.capacity());
        for (r, row) in self.rows.drain(..).enumerate() {
            if !drop.contains(&r) {
                keep_b.push(self.b[r]);
                keep_age.push(self.age[r]);
                keep_rows.push(row);
            }
        }
        self.rows = keep_rows;
        self.b = keep_b;
        self.age = keep_age;
        self.dirty = true;
        self.basis = None; // dropped rows → carried basis no longer valid
    }

    /// NODE-box slack cap for a row (eq → 0; ≤ → (rhs − min-activity over the
    /// node box)⁺) — matches `assemble`, keeping the NS safe bound finite.
    fn cap_for(&self, row: &AsmRow, lo: &[f64], hi: &[f64]) -> f64 {
        if row.is_eq {
            return 0.0;
        }
        let mut min_act = 0.0f64;
        for (c, v) in row.cols.iter().zip(row.coeffs.iter()) {
            min_act += least_term(*v, lo[*c], hi[*c]);
        }
        if min_act.is_finite() {
            (row.rhs - min_act).clamp(0.0, 1e20)
        } else {
            1e20
        }
    }

    /// Roll node-local cuts (and any post-cut tangents) off the shared LP back to
    /// the post-OA base+tangent `restore` snapshot, restoring its basis so the next
    /// node warm-starts from base+tangents. `None` (infeasible before OA converged)
    /// → keep the tangents grown so far but drop the carried basis (next solve cold).
    fn rollback_cuts(&mut self, restore: Option<(usize, Basis)>) {
        match restore {
            Some((len, basis)) => {
                if self.rows.len() != len {
                    self.rows.truncate(len);
                    self.b.truncate(len);
                    self.age.truncate(len);
                    self.dirty = true;
                }
                self.basis = Some(basis);
            }
            None => {
                self.basis = None;
            }
        }
    }

    /// Rebuild the cached CSC of `[A | I]` from `rows` (structural cols + one
    /// slack per row). Same layout as `assemble`, but slack caps live in `l_u`.
    fn rebuild_sp(&mut self) {
        let m = self.rows.len();
        let n_total = self.n + m;
        let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_total];
        for (r, row) in self.rows.iter().enumerate() {
            for (c, v) in row.cols.iter().zip(row.coeffs.iter()) {
                cols[*c].push((r, *v));
            }
            cols[self.n + r].push((r, 1.0));
        }
        let mut col_ptr = Vec::with_capacity(n_total + 1);
        let mut row_idx = Vec::new();
        let mut vals = Vec::new();
        col_ptr.push(0usize);
        for col in &cols {
            for (r, v) in col {
                row_idx.push(*r);
                vals.push(*v);
            }
            col_ptr.push(row_idx.len());
        }
        self.sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        self.dirty = false;
    }

    /// Full bounds vector: `[lo ‖ hi]` structural, `[0, node-box cap]` per slack.
    fn l_u(&self, lo: &[f64], hi: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let m = self.rows.len();
        let mut l = lo.to_vec();
        let mut u = hi.to_vec();
        l.extend(std::iter::repeat_n(0.0, m));
        for row in &self.rows {
            u.push(self.cap_for(row, lo, hi));
        }
        (l, u)
    }

    /// Solve the node relaxation over `(lo, hi)` on the shared LP, warm from the
    /// carried basis: OA-converge (globally-valid tangents PERSIST), then separate
    /// integrality cuts up to `max_sep_rounds` — but the cuts are **NODE-LOCAL**:
    /// after the node they are ROLLED BACK to the post-OA base+tangent snapshot, so
    /// no cut ever persists into another node (C-43 by construction, exactly like
    /// the shipped `solve_node_cut`). Only the tangent pool carries the warmth
    /// across nodes. Returns `(ConvexNodeResult, pivots, new_tangents)` — `None`
    /// if infeasible.
    #[allow(clippy::too_many_arguments)]
    fn solve_node(
        &mut self,
        spec: &ConvexKernelSpec,
        lo: &[f64],
        hi: &[f64],
        oa_tol: f64,
        max_oa_rounds: usize,
        max_sep_rounds: usize,
        opts: &SimplexOptions,
        deadline: Option<crate::clock::Instant>,
    ) -> Option<(ConvexNodeResult, usize, usize)> {
        let mut pivots = 0usize;
        let mut new_tangents = 0usize;
        let mut last_bound = self.sign * f64::NEG_INFINITY; // placeholder
        let mut last_raw = 0.0f64;
        let mut last_x = vec![0.0f64; self.n];
        let mut oa_rounds = 0usize;
        let mut sep_used = 0usize;
        // Snapshot of the base+tangent state (row count + optimal basis) taken at
        // first OA convergence — the point rolled back to after this node so cuts
        // (and any post-cut tangents) never leak into the next node.
        let mut restore: Option<(usize, Basis)> = None;
        let iter_cap = max_oa_rounds.max(1) * (max_sep_rounds + 1) + max_sep_rounds + 4;
        for _ in 0..iter_cap {
            // #911: same deadline stop as `solve_node_cut_until`, for the same reason
            // and with the same soundness argument (a stopped node returns a weaker
            // but valid bound). Only after a completed round.
            if oa_rounds > 0 && crate::clock::over(deadline) {
                break;
            }
            oa_rounds += 1;
            if self.dirty {
                self.rebuild_sp();
            }
            let m = self.rows.len();
            let n_total = self.n + m;
            let (l, u) = self.l_u(lo, hi);
            let mut c = vec![0.0f64; n_total];
            for (cj, sc) in c.iter_mut().zip(spec.c.iter()) {
                *cj = self.sign * sc;
            }
            let sol = match &self.basis {
                Some(bs) => {
                    let ext = extend_basis(bs.clone(), n_total);
                    let lp = LpView {
                        a: &[],
                        m,
                        n: n_total,
                        c: &c,
                        l: &l,
                        u: &u,
                    };
                    solve_lp_warm_scaled_csc(&lp, &self.b, &ext, opts, &self.sp)
                }
                None => {
                    solve_lp_cols_scaled(self.sp.clone(), m, n_total, &c, &l, &u, &self.b, opts)
                }
            };
            pivots += sol.iters;
            if sol.status != LpStatus::Optimal {
                self.rollback_cuts(restore); // clean base+tangent state for the next node
                return None; // infeasible/unbounded child
            }
            self.basis = Some(sol.basis.clone());
            self.last_full_x = sol.x.clone();
            let x: Vec<f64> = sol.x[..self.n].to_vec();
            last_x.copy_from_slice(&x);
            last_raw = self.sign * sol.obj;
            last_bound =
                self.sign * node_bound(&sol.dual, &self.sp, m, n_total, &c, &l, &u, &self.b);
            // 1. OA tangents for still-violated convex rows (globally valid → persist).
            let mut added = false;
            for row in &spec.nl_rows {
                if row.residual(&x) > oa_tol {
                    if let Some(cut) = row.oa_tangent(&x, &spec.lb, &spec.ub) {
                        self.b.push(cut.rhs);
                        self.rows.push(AsmRow {
                            cols: cut.cols,
                            coeffs: cut.coeffs,
                            rhs: cut.rhs,
                            is_eq: false,
                        });
                        self.age.push(0);
                        self.dirty = true;
                        added = true;
                        new_tangents += 1;
                    }
                }
            }
            if added {
                continue; // OA not yet converged
            }
            // OA converged: snapshot the base+tangent restore point once.
            if restore.is_none() {
                restore = Some((self.rows.len(), sol.basis.clone()));
            }
            // 2. Separate NODE-LOCAL integrality cuts if the budget remains.
            if sep_used >= max_sep_rounds {
                break;
            }
            sep_used += 1;
            let mut is_int_full = vec![false; n_total];
            is_int_full[..self.n].copy_from_slice(&spec.integrality);
            let mut raw = separate_cover_csc(
                &self.sp,
                n_total,
                m,
                &l,
                &u,
                &self.b,
                &sol.x,
                self.n,
                &is_int_full,
                spec.le_rows.len(),
                opts.tol,
            );
            raw.extend(separate_gomory_cols(
                &self.sp,
                m,
                n_total,
                &l,
                &u,
                &self.b,
                &sol.basis,
                &is_int_full,
                opts.tol,
                1e7,
            ));
            {
                let mut a_ub: Vec<f64> = Vec::new();
                let mut b_ub: Vec<f64> = Vec::new();
                for row in self.rows.iter().filter(|r| !r.is_eq) {
                    let mut dense = vec![0.0f64; self.n];
                    for (cc, vv) in row.cols.iter().zip(row.coeffs.iter()) {
                        dense[*cc] = *vv;
                    }
                    a_ub.extend_from_slice(&dense);
                    b_ub.push(row.rhs);
                }
                if !b_ub.is_empty() {
                    for mc in separate_mir(
                        &a_ub,
                        &b_ub,
                        &l[..self.n],
                        &u[..self.n],
                        &spec.integrality,
                        &sol.x[..self.n],
                        opts.tol,
                        1e7,
                    ) {
                        let mut coeffs = vec![0.0f64; n_total];
                        for (j, &v) in mc.coeffs.iter().enumerate() {
                            coeffs[j] = -v;
                        }
                        raw.push(GomoryCut {
                            coeffs,
                            rhs: -mc.rhs,
                        });
                    }
                }
            }
            if raw.is_empty() {
                break;
            }
            let selected = select_cuts(raw, &sol.x, 8, 1e-4, 0.90);
            if selected.is_empty() {
                break;
            }
            let mut added_cuts = 0usize;
            for gc in &selected {
                if let Some(lin) =
                    substitute_slacks(gc, &self.rows, self.n, &l[..self.n], &u[..self.n])
                {
                    self.b.push(lin.rhs);
                    self.rows.push(AsmRow {
                        cols: lin.cols,
                        coeffs: lin.coeffs,
                        rhs: lin.rhs,
                        is_eq: false,
                    });
                    self.age.push(0);
                    self.dirty = true;
                    added_cuts += 1;
                }
            }
            if added_cuts == 0 {
                break;
            }
        }
        let result = ConvexNodeResult {
            status: LpStatus::Optimal,
            bound: last_bound,
            raw_bound: last_raw,
            x: last_x,
            oa_rounds,
            n_tangents: 0,
        };
        // Roll the node-local cuts back off the shared LP; tangents persist.
        self.rollback_cuts(restore);
        Some((result, pivots, new_tangents))
    }
}

/// A worklist node for the W0 mini best-bound tree (parent id → jump detection).
struct W0Node {
    key: f64,
    lo: Vec<f64>,
    hi: Vec<f64>,
    id: u64,
    parent_id: u64,
}
impl PartialEq for W0Node {
    fn eq(&self, o: &Self) -> bool {
        self.key == o.key
    }
}
impl Eq for W0Node {}
impl PartialOrd for W0Node {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for W0Node {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.key.total_cmp(&o.key)
    }
}

impl ConvexKernelSpec {
    /// W0 probe (#807): run a seeded best-bound OA-only mini-tree; at each node
    /// measure today's cold `solve_node_cut(sep=0)` against the shared-LP warm
    /// node solve on identical boxes. Collects up to `max_stats` node stats.
    pub fn warmlp_w0_probe(
        &self,
        config: &ConvexTreeConfig,
        opts: &SimplexOptions,
        max_stats: usize,
        gc_pool_cap: usize,
        gc_max_age: u32,
    ) -> Vec<W0NodeStat> {
        let sense = if self.sense_max { 1.0 } else { -1.0 };
        let inc_sense = config.initial_incumbent.map(|v| sense * v);
        let mut warm = W0WarmLp::new(self);
        let mut pcosts = Pseudocosts::new(self.n);
        let mut stats: Vec<W0NodeStat> = Vec::new();

        let mut root_lo = self.lb.clone();
        let mut root_hi = self.ub.clone();
        if !self.propagate_fbbt(&mut root_lo, &mut root_hi, config.fbbt_rounds) {
            return stats;
        }
        let mut heap = std::collections::BinaryHeap::new();
        let mut next_id = 1u64;
        heap.push(W0Node {
            key: f64::INFINITY,
            lo: root_lo,
            hi: root_hi,
            id: 0,
            parent_id: u64::MAX,
        });
        let mut last_popped = u64::MAX;

        while let Some(node) = heap.pop() {
            if stats.len() >= max_stats {
                break;
            }
            let is_jump = node.parent_id != last_popped;
            last_popped = node.id;
            let mut lo = node.lo;
            let mut hi = node.hi;
            if !self.propagate_fbbt(&mut lo, &mut hi, config.fbbt_rounds) {
                continue;
            }
            // COLD: today's per-node pipeline (OA only).
            let t0 = crate::clock::Instant::now();
            let cold = self.solve_node_cut(&lo, &hi, config.oa_tol, config.max_oa_rounds, 0, opts);
            let cold_us = t0.elapsed().as_secs_f64() * 1e6;
            if cold.status != LpStatus::Optimal {
                continue;
            }
            // WARM: shared-LP bounds-in-place reoptimize.
            let pool_before = warm
                .rows
                .len()
                .saturating_sub(self.le_rows.len() + self.eq_rows.len());
            let t1 = crate::clock::Instant::now();
            // No deadline: this is the W2 A/B probe, which times cold vs warm on the
            // same box and must not have one arm cut short by a clock.
            let warm_res = warm.solve_node(
                self,
                &lo,
                &hi,
                config.oa_tol,
                config.max_oa_rounds,
                0,
                opts,
                None,
            );
            let warm_us = t1.elapsed().as_secs_f64() * 1e6;
            // Tangent aging + GC (bounds the pool for many-nl-row instances).
            warm.age_and_gc(opts.tol.max(1e-7), gc_pool_cap, gc_max_age);
            if let Some((wres, wpivots, wnew)) = warm_res {
                let wbound = wres.bound;
                stats.push(W0NodeStat {
                    cold_us,
                    warm_us,
                    warm_pivots: wpivots,
                    bound_diff: (wbound - cold.bound).abs(),
                    ns_ok: wbound.is_finite(),
                    new_tangents: wnew,
                    pool_before,
                    is_jump,
                    cold_bound: cold.bound,
                    warm_bound: wbound,
                });
            }
            // Drive the tree with the COLD result (realistic boxes).
            let node_dual_sense = sense * cold.bound;
            if let Some(inc) = inc_sense {
                if node_dual_sense <= inc + config.gap_tol * inc.abs().max(1.0) {
                    continue; // fathom
                }
            }
            if self.is_integer_feasible(&cold.x, config.int_tol, config.oa_tol * 10.0) {
                continue;
            }
            let Some(j) = self.select_branch(&cold.x, &pcosts, config.int_tol) else {
                continue;
            };
            let xj = cold.x[j];
            let frac = xj - xj.floor();
            if node_dual_sense.is_finite() {
                pcosts.update(j, -node_dual_sense, -node_dual_sense, frac, true);
            }
            let key = node_dual_sense;
            {
                let clo = lo.clone();
                let mut chi = hi.clone();
                chi[j] = xj.floor();
                if clo[j] <= chi[j] + 1e-9 {
                    heap.push(W0Node {
                        key,
                        lo: clo,
                        hi: chi,
                        id: next_id,
                        parent_id: node.id,
                    });
                    next_id += 1;
                }
            }
            {
                let mut clo = lo;
                let chi = hi;
                clo[j] = xj.ceil();
                if clo[j] <= chi[j] + 1e-9 {
                    heap.push(W0Node {
                        key,
                        lo: clo,
                        hi: chi,
                        id: next_id,
                        parent_id: node.id,
                    });
                    next_id += 1;
                }
            }
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::roundoff::Sum;
    /// A finite box wide enough for every hand-built test row (#2687).
    const WIDE_LB: [f64; 16] = [-1e6; 16];
    const WIDE_UB: [f64; 16] = [1e6; 16];
    use crate::lp::simplex::SimplexOptions;

    /// #1955: with x1 = x2 = x3 = 1 fixed, the row `±x0 + 1e16·x1 − x2 − 1e16·x3 <= rhs`
    /// is exactly satisfiable on all of x0 ∈ [0, 1]. In nearest rounding `1e16 − 1`
    /// ties to `1e16`, so the other-terms minimum came out 1 too large and FBBT cut
    /// the box down to a single endpoint, excluding exactly feasible points.
    fn fbbt_tie_spec(a0: f64, rhs: f64) -> ConvexKernelSpec {
        ConvexKernelSpec {
            n: 4,
            c: vec![-1.0, 0.0, 0.0, 0.0],
            sense_max: false,
            integrality: vec![false; 4],
            lb: vec![0.0, 1.0, 1.0, 1.0],
            ub: vec![1.0, 1.0, 1.0, 1.0],
            le_rows: vec![LinRow {
                cols: vec![0, 1, 2, 3],
                coeffs: vec![a0, 1e16, -1.0, -1e16],
                rhs,
            }],
            eq_rows: vec![],
            nl_rows: vec![],
        }
    }

    /// On a column with no finite bound a coefficient's rounding has no bound, so the cut
    /// is dropped. It is kept when the arithmetic is exact, or the column is bounded.
    #[test]
    fn substituting_slacks_drops_a_cut_that_rounds_on_an_open_column() {
        let cut = GomoryCut {
            coeffs: vec![0.1, 0.5, 0.7],
            rhs: 0.3,
        };
        let sub = |v: f64, hi: f64| {
            let row = AsmRow {
                cols: vec![0, 1],
                coeffs: vec![v, 2.0],
                rhs: 1.0,
                is_eq: false,
            };
            substitute_slacks(&cut, &[row], 2, &[0.0, 0.0], &[hi, 1.0])
        };
        assert!(sub(1e7 / 3.0, 1e20).is_none(), "rounded, open");
        assert!(sub(1e7 / 3.0, 10.0).is_some(), "rounded, bounded");
        assert!(sub(3.0, 1e20).is_some(), "negligible rounding, open");
        let exact = GomoryCut {
            coeffs: vec![1.0, 1.0, 2.0],
            rhs: 1.0,
        };
        let row = AsmRow {
            cols: vec![0, 1],
            coeffs: vec![1e9, 2.0],
            rhs: 1.0,
            is_eq: false,
        };
        assert!(
            substitute_slacks(&exact, &[row], 2, &[0.0; 2], &[1e20, 1.0]).is_some(),
            "exact, open"
        );
    }

    /// Rewriting a cut from slacks to variables must not tighten it at any point, also
    /// when the row entries are so large that the rewritten coefficients round.
    #[test]
    fn substituting_slacks_never_tightens_a_cut_that_rounds() {
        // Column `j` of row `r`, and a multiplier, with full mantissas; deterministic.
        let frac = |k: usize| (k as f64 * 0.618_033_988_749_894_9).fract();
        let (ns, nr) = (12usize, 3usize);
        let mut plain_is_tighter = 0;
        for t in 0..400usize {
            let a = |r: usize, j: usize| 1e5 * (1.0 + frac(t * 37 + r * 13 + j));
            let x: Vec<f64> = (0..ns)
                .map(|j| (1.0 + frac(t * 5 + j)) * if j % 2 == 0 { 1e5 } else { -1e5 })
                .collect();
            let lo: Vec<f64> = x.iter().map(|v| v - 10.0).collect();
            let hi: Vec<f64> = x.iter().map(|v| v + 10.0).collect();
            let b: Vec<f64> = (0..nr).map(|r| 1e3 * frac(t + r * 7)).collect();
            let mut coeffs: Vec<f64> = (0..ns).map(|j| frac(t * 3 + j)).collect();
            coeffs.extend((0..nr).map(|r| 0.1 + frac(t * 11 + r)));
            let cut = GomoryCut { coeffs, rhs: 0.3 };
            let rows: Vec<AsmRow> = (0..nr)
                .map(|r| AsmRow {
                    cols: (0..ns).collect(),
                    coeffs: (0..ns).map(|j| a(r, j)).collect(),
                    rhs: b[r],
                    is_eq: false,
                })
                .collect();
            let lin = substitute_slacks(&cut, &rows, ns, &lo, &hi).expect("kept");
            assert_eq!(lin.cols, (0..ns).collect::<Vec<_>>());
            let out_coeffs: Vec<f64> = lin.coeffs.iter().map(|v| -v).collect();
            let out_rhs = -lin.rhs;
            // `coeffs . (x, s) - rhs` with `s_r = b_r - a_r x`, without rounding.
            let mut orig = Sum::new(-cut.rhs);
            for j in 0..ns {
                orig.add_prod(cut.coeffs[j], x[j]);
            }
            for r in 0..nr {
                let cs = cut.coeffs[ns + r];
                orig.add_prod(cs, b[r]);
                for (j, xj) in x.iter().enumerate() {
                    let (p, e) = two_prod(cs, a(r, j));
                    orig.add_prod(-p, *xj);
                    orig.add_prod(-e, *xj);
                }
            }
            // The rewritten cut may only be slacker at `x`.
            let slacker = |rhs: f64| {
                let mut new = Sum::new(-rhs);
                for (c, v) in out_coeffs.iter().zip(&x) {
                    new.add_prod(*c, *v);
                }
                new.hi - orig.hi
            };
            assert!(slacker(out_rhs) >= -NEGLIGIBLE, "{t}: {}", slacker(out_rhs));
            // The same cut with the plainly computed side, which the relaxation replaced.
            let mut plain = cut.rhs;
            for r in 0..nr {
                plain -= cut.coeffs[ns + r] * b[r];
            }
            plain_is_tighter += usize::from(slacker(plain) < -1e-7);
        }
        assert!(
            plain_is_tighter >= 100,
            "only {plain_is_tighter} rows round"
        );
    }

    #[test]
    fn fbbt_upper_bound_keeps_exactly_feasible_point_1955() {
        // x0 + 1e16 − 1 − 1e16 <= 0  ⇔  x0 <= 1 exactly.
        let spec = fbbt_tie_spec(1.0, 0.0);
        let (mut lo, mut hi) = (spec.lb.clone(), spec.ub.clone());
        assert!(spec.propagate_fbbt(&mut lo, &mut hi, 10));
        assert!(hi[0] >= 1.0, "FBBT cut x0 = 1 out: hi[x0] = {}", hi[0]);
    }

    #[test]
    fn fbbt_lower_bound_keeps_exactly_feasible_point_1955() {
        // −x0 + 1e16 − 1 − 1e16 <= −1  ⇔  x0 >= 0 exactly.
        let spec = fbbt_tie_spec(-1.0, -1.0);
        let (mut lo, mut hi) = (spec.lb.clone(), spec.ub.clone());
        assert!(spec.propagate_fbbt(&mut lo, &mut hi, 10));
        assert!(lo[0] <= 0.0, "FBBT cut x0 = 0 out: lo[x0] = {}", lo[0]);
    }

    const N: usize = 4;

    fn fd_deriv(f: impl Fn(f64) -> f64, t: f64) -> f64 {
        let h = 1e-6 * t.abs().max(1.0);
        (f(t + h) - f(t - h)) / (2.0 * h)
    }

    #[test]
    fn func_values_and_derivs_match_finite_difference() {
        let cases = [
            (ConvexFunc::Log, 2.3),
            (ConvexFunc::Exp, 0.7),
            (ConvexFunc::Sqrt, 3.1),
            (ConvexFunc::Log1p, 1.4),
            (ConvexFunc::Expm1, 0.7),
            (ConvexFunc::Expm1, -1e-9),
            (ConvexFunc::Sqr, -2.5),
            (ConvexFunc::Sqr, 1.75),
        ];
        for (func, t) in cases {
            let (f, fp) = func.eval_and_deriv(t);
            assert!((f - func.eval(t)).abs() < 1e-15, "{func:?} eval mismatch");
            let fp_fd = fd_deriv(|z| func.eval(z), t);
            assert!(
                (fp - fp_fd).abs() < 1e-5,
                "{func:?} deriv {fp} vs fd {fp_fd}"
            );
        }
    }

    #[test]
    fn known_values() {
        assert!((ConvexFunc::Log.eval(1.0)).abs() < 1e-15);
        assert!((ConvexFunc::Exp.eval(0.0) - 1.0).abs() < 1e-15);
        assert!((ConvexFunc::Sqrt.eval(4.0) - 2.0).abs() < 1e-15);
        assert!((ConvexFunc::Log1p.eval(0.0)).abs() < 1e-15);
        assert_eq!(ConvexFunc::Expm1.eval(1e-17), 1e-17);
    }

    /// The panel's row shape: `−c·ln(1 + x0) + x1 + x2 − 1 ≤ 0`.
    fn panel_row() -> ConvexRow {
        ConvexRow {
            lin: Affine {
                cols: vec![1, 2],
                coeffs: vec![1.0, 1.0],
                cst: -1.0,
            },
            terms: vec![CompositeTerm {
                coeff: -1.2,
                func: ConvexFunc::Log,
                arg: Affine {
                    cols: vec![0],
                    coeffs: vec![1.0],
                    cst: 1.0,
                },
                scale: None,
            }],
            rhs: 0.0,
        }
    }

    #[test]
    fn value_and_gradient_are_correct() {
        let row = panel_row();
        let x = [3.0, 0.5, 0.25, 0.0];
        // g = -1.2*ln(1+3) + 0.5 + 0.25 - 1
        let expect = -1.2 * (4.0_f64).ln() + 0.5 + 0.25 - 1.0;
        assert!((row.value(&x) - expect).abs() < 1e-12);
        // ∇g: x0 = -1.2 * 1/(1+x0) = -1.2/4 = -0.3 ; x1 = 1 ; x2 = 1
        let g = row.gradient_dense(&x, N);
        assert!((g[0] - (-0.3)).abs() < 1e-12, "g0={}", g[0]);
        assert!((g[1] - 1.0).abs() < 1e-12);
        assert!((g[2] - 1.0).abs() < 1e-12);
        assert!(g[3].abs() < 1e-12);
    }

    #[test]
    fn gradient_matches_finite_difference_multivar() {
        let row = panel_row();
        let x = [3.0, 0.5, 0.25, 0.0];
        let g = row.gradient_dense(&x, N);
        for j in 0..N {
            let h = 1e-6;
            let mut xp = x;
            let mut xm = x;
            xp[j] += h;
            xm[j] -= h;
            let fd = (row.value(&xp) - row.value(&xm)) / (2.0 * h);
            assert!((g[j] - fd).abs() < 1e-5, "col {j}: {} vs fd {fd}", g[j]);
        }
    }

    /// #2687: `x² + 2²⁷·y ≤ 9` at `x̄ = (3, 2²⁷)`. The old `rhs − g + ∇g·x̄` form
    /// rounded the exact right-hand side 18 down to 16 and cut off `(3, 0)`.
    #[test]
    fn oa_tangent_has_no_cancellation_at_a_large_point() {
        let b = (1u64 << 27) as f64;
        let row = ConvexRow {
            lin: Affine {
                cols: vec![1],
                coeffs: vec![b],
                cst: 0.0,
            },
            terms: vec![CompositeTerm {
                coeff: 1.0,
                func: ConvexFunc::Sqr,
                arg: Affine {
                    cols: vec![0],
                    coeffs: vec![1.0],
                    cst: 0.0,
                },
                scale: None,
            }],
            rhs: 9.0,
        };
        let lb = [0.0, 0.0];
        let ub = [3.0, b];
        let cut = row.oa_tangent(&[3.0, b], &lb, &ub).expect("finite tangent");
        let at = |p: [f64; 2]| -> f64 {
            cut.cols
                .iter()
                .zip(cut.coeffs.iter())
                .map(|(c, a)| a * p[*c])
                .sum()
        };
        assert!(
            at([3.0, 0.0]) <= cut.rhs,
            "cut excludes the optimum: rhs {}",
            cut.rhs
        );
        assert!(cut.rhs >= 18.0 && cut.rhs < 18.0 + 1e-9, "rhs {}", cut.rhs);
        // An inexact coefficient on an unbounded column cannot be certified.
        let row2 = ConvexRow {
            terms: vec![CompositeTerm {
                coeff: 0.1,
                func: ConvexFunc::Exp,
                arg: Affine {
                    cols: vec![0],
                    coeffs: vec![0.3],
                    cst: 0.0,
                },
                scale: None,
            }],
            ..row.clone()
        };
        assert!(row2
            .oa_tangent(&[1.0, 0.0], &[f64::NEG_INFINITY, 0.0], &[f64::INFINITY, b])
            .is_none());
        assert!(row2
            .oa_tangent(&[1.0, 0.0], &[-5.0, 0.0], &[5.0, b])
            .is_some());
    }

    #[test]
    fn oa_tangent_is_valid_and_tight_at_the_point() {
        let row = panel_row();
        let xbar = [3.0, 0.5, 0.25, 0.0];
        let cut = row
            .oa_tangent(&xbar, &WIDE_LB, &WIDE_UB)
            .expect("finite tangent");
        // At x̄ the tangent is exact: a·x̄ == rhs_cut − (g(x̄) − rhs_row).
        let a_dot_xbar: f64 = cut
            .cols
            .iter()
            .zip(cut.coeffs.iter())
            .map(|(c, a)| a * xbar[*c])
            .sum();
        // residual of the cut at x̄ equals the constraint residual g(x̄)-rhs.
        let cut_resid = a_dot_xbar - cut.rhs;
        assert!(
            (cut_resid - row.residual(&xbar)).abs() < 1e-12,
            "cut not tight at x̄"
        );
        // Convex underestimator: the tangent must lie BELOW g everywhere, i.e.
        // for any x, a·x - rhs_cut <= g(x) - rhs_row. Check at random points.
        for k in 0..20 {
            let d = (k as f64) * 0.1;
            let x = [3.0 + d, 0.5 - 0.01 * d, 0.25 + 0.02 * d, d];
            let a_dot_x: f64 = cut
                .cols
                .iter()
                .zip(cut.coeffs.iter())
                .map(|(c, a)| a * x[*c])
                .sum();
            let lhs = a_dot_x - cut.rhs; // tangent residual
            let rhs = row.residual(&x); // true residual
            assert!(
                lhs <= rhs + 1e-9,
                "tangent overestimates g at x={x:?}: {lhs} > {rhs}"
            );
        }
    }

    fn opts() -> SimplexOptions {
        SimplexOptions {
            expel_zero_artificials: true,
            ..Default::default()
        }
    }

    /// K1c: the OA loop converges to the true convex bound. Model:
    /// `max t  s.t.  exp(t) ≤ 5,  t ∈ [0, 10]` → optimum `t* = ln 5 ≈ 1.6094`.
    #[test]
    fn node_oa_loop_converges_to_convex_optimum() {
        let spec = ConvexKernelSpec {
            n: 1,
            c: vec![1.0],
            sense_max: true,
            integrality: vec![false],
            lb: vec![0.0],
            ub: vec![10.0],
            le_rows: vec![],
            eq_rows: vec![],
            nl_rows: vec![ConvexRow {
                lin: Affine::default(),
                terms: vec![CompositeTerm {
                    coeff: 1.0,
                    func: ConvexFunc::Exp,
                    arg: Affine {
                        cols: vec![0],
                        coeffs: vec![1.0],
                        cst: 0.0,
                    },
                    scale: None,
                }],
                rhs: 5.0,
            }],
        };
        let r = spec.solve_node(&[0.0], &[10.0], 1e-9, 60, &opts());
        assert_eq!(r.status, LpStatus::Optimal);
        let truth = 5.0_f64.ln();
        // OA outer-approximates from OUTSIDE → bound is a valid UPPER bound on the
        // max, converging DOWN to truth. Must be ≥ truth (sound) and close.
        assert!(
            r.bound >= truth - 1e-6,
            "bound {} below truth {}",
            r.bound,
            truth
        );
        assert!(
            r.bound <= truth + 1e-4,
            "bound {} not converged to truth {}",
            r.bound,
            truth
        );
        assert!(r.oa_rounds > 1, "OA should take several rounds");
    }

    /// #911: a node's OA loop honours a wall-clock deadline, and stopping early is a
    /// REFUSAL (weaker but valid bound), never a tightening.
    ///
    /// Same `max t s.t. exp(t) ≤ 5` model, which needs several OA rounds. With a
    /// deadline already in the past the loop stops after one completed re-solve; the
    /// bound it returns must still be a valid UPPER bound on the max (≥ truth) and
    /// must be no TIGHTER than the converged one.
    #[test]
    fn node_oa_loop_stops_at_a_deadline_without_tightening_the_bound() {
        let spec = ConvexKernelSpec {
            n: 1,
            c: vec![1.0],
            sense_max: true,
            integrality: vec![false],
            lb: vec![0.0],
            ub: vec![10.0],
            le_rows: vec![],
            eq_rows: vec![],
            nl_rows: vec![ConvexRow {
                lin: Affine::default(),
                terms: vec![CompositeTerm {
                    coeff: 1.0,
                    func: ConvexFunc::Exp,
                    arg: Affine {
                        cols: vec![0],
                        coeffs: vec![1.0],
                        cst: 0.0,
                    },
                    scale: None,
                }],
                rhs: 5.0,
            }],
        };
        let converged = spec.solve_node(&[0.0], &[10.0], 1e-9, 60, &opts());
        assert_eq!(converged.status, LpStatus::Optimal);

        let past = crate::clock::Instant::now() - std::time::Duration::from_secs(1);
        let stopped = spec.solve_node_until(&[0.0], &[10.0], 1e-9, 60, &opts(), Some(past));
        assert_eq!(stopped.status, LpStatus::Optimal);

        // The probe must not pass vacuously: the converged solve really did take more
        // rounds than the stopped one, so the deadline really did cut it short.
        assert_eq!(stopped.oa_rounds, 1, "expected exactly one completed round");
        assert!(
            converged.oa_rounds > stopped.oa_rounds,
            "deadline changed nothing: converged {} vs stopped {} rounds",
            converged.oa_rounds,
            stopped.oa_rounds
        );
        // Sound: still a valid upper bound on the max, and never tighter than the
        // converged bound.
        let truth = 5.0_f64.ln();
        assert!(
            stopped.bound >= truth - 1e-6,
            "stopped bound {} below truth {truth}",
            stopped.bound
        );
        assert!(
            stopped.bound >= converged.bound - 1e-9,
            "stopped bound {} TIGHTER than converged {}",
            stopped.bound,
            converged.bound
        );
    }

    /// #911: `deadline: None` is the pre-existing path, bit-identical. This is the
    /// bound-neutrality half of the change (CLAUDE.md §5, Regime N).
    #[test]
    fn no_deadline_is_bit_identical_to_the_uninstrumented_node() {
        let spec = ConvexKernelSpec {
            n: 2,
            c: vec![1.0, 1.0],
            sense_max: true,
            integrality: vec![true, true],
            lb: vec![0.0, 0.0],
            ub: vec![1.0, 1.0],
            le_rows: vec![LinRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, 1.0],
                rhs: 1.5,
            }],
            eq_rows: vec![],
            nl_rows: vec![],
        };
        let a = spec.solve_node_cut(&[0.0, 0.0], &[1.0, 1.0], 1e-9, 10, 8, &opts());
        let b = spec.solve_node_cut_until(&[0.0, 0.0], &[1.0, 1.0], 1e-9, 10, 8, &opts(), None);
        assert_eq!(a.status, b.status);
        assert_eq!(a.bound.to_bits(), b.bound.to_bits(), "bound drifted");
        assert_eq!(a.raw_bound.to_bits(), b.raw_bound.to_bits());
        assert_eq!(a.oa_rounds, b.oa_rounds);
        assert_eq!(a.n_tangents, b.n_tangents);
    }

    /// K2: in-node separation tightens the LP bound toward the integer hull
    /// WITHOUT cutting any integer-feasible point.
    ///
    /// `max x0+x1  s.t.  x0+x1 ≤ 1.5,  x0,x1 ∈ {0,1}`. LP relaxation optimum 1.5;
    /// integer optimum 1. `{x0,x1}` is a knapsack cover (1+1 > 1.5) → the cover
    /// cut `x0+x1 ≤ 1` closes the LP to exactly the integer hull.
    #[test]
    fn node_separation_tightens_to_integer_hull_soundly() {
        let spec = ConvexKernelSpec {
            n: 2,
            c: vec![1.0, 1.0],
            sense_max: true,
            integrality: vec![true, true],
            lb: vec![0.0, 0.0],
            ub: vec![1.0, 1.0],
            le_rows: vec![LinRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, 1.0],
                rhs: 1.5,
            }],
            eq_rows: vec![],
            nl_rows: vec![],
        };
        // K1 (no separation): the LP relaxation bound is 1.5.
        let r0 = spec.solve_node(&[0.0, 0.0], &[1.0, 1.0], 1e-9, 10, &opts());
        assert_eq!(r0.status, LpStatus::Optimal);
        assert!(
            (r0.bound - 1.5).abs() < 1e-6,
            "no-sep bound {} != 1.5",
            r0.bound
        );
        // K2 (with separation): the cover cut closes it to the integer hull, 1.0.
        let r1 = spec.solve_node_cut(&[0.0, 0.0], &[1.0, 1.0], 1e-9, 10, 8, &opts());
        assert_eq!(r1.status, LpStatus::Optimal);
        // Strictly tighter than the un-cut relaxation ...
        assert!(
            r1.bound < 1.5 - 1e-6,
            "separation did not tighten: {}",
            r1.bound
        );
        // ... reaches the integer hull ...
        assert!(
            r1.bound <= 1.0 + 1e-6,
            "bound {} did not reach hull 1.0",
            r1.bound
        );
        // ... and is SOUND: never below the true integer optimum (a cut that
        // removed an integer-feasible point would push the bound under 1.0).
        assert!(
            r1.bound >= 1.0 - 1e-6,
            "UNSOUND: bound {} < integer optimum 1.0",
            r1.bound
        );
    }

    /// K2c: the tree certifies a small MILP. `max x0+x1 s.t. x0+x1≤1.5,
    /// x∈{0,1}²` → integer optimum 1 (branching + fathoming, no nl rows).
    #[test]
    fn tree_certifies_milp() {
        let spec = ConvexKernelSpec {
            n: 2,
            c: vec![1.0, 1.0],
            sense_max: true,
            integrality: vec![true, true],
            lb: vec![0.0, 0.0],
            ub: vec![1.0, 1.0],
            le_rows: vec![LinRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, 1.0],
                rhs: 1.5,
            }],
            eq_rows: vec![],
            nl_rows: vec![],
        };
        let cfg = ConvexTreeConfig::default();
        let r = spec.solve_tree(&cfg, &opts());
        assert_eq!(r.status, ConvexTreeStatus::Optimal, "status {:?}", r.status);
        let inc = r.incumbent.expect("incumbent");
        assert!((inc - 1.0).abs() < 1e-6, "incumbent {inc} != 1.0");
        // Dual bound is a valid upper bound that closed onto the incumbent.
        assert!(
            r.bound >= inc - 1e-6 && r.bound <= inc + 1e-4,
            "bound {} vs inc {inc}",
            r.bound
        );
    }

    // ── #2727: a tolerance-integral vertex is judged at its rounded point ─────

    /// `x0` continuous in `[0, xub]`, `x1` integer in `[0, kub]`, rows
    /// `x1 − x0 ≤ e` and `x0² ≤ 30`, objective `256·x1 − (256 + 2^-10)·x0`
    /// (negated when `!sense_max`). The LP vertex `(0, e)` with `e = 2^-17 < int_tol`
    /// has value `256·e`; its rounded point `(0, 0)` has value 0; the true optimum
    /// is `(1 − e, 1)` with value `2^-10 + 2^-27` (the issue's reproducer).
    fn rounding_spec(sense_max: bool, kub: f64, xub: f64) -> ConvexKernelSpec {
        let e = 2.0_f64.powi(-17);
        let sgn = if sense_max { 1.0 } else { -1.0 };
        ConvexKernelSpec {
            n: 2,
            c: vec![-sgn * (256.0 + 2.0_f64.powi(-10)), sgn * 256.0],
            sense_max,
            integrality: vec![false, true],
            lb: vec![0.0, 0.0],
            ub: vec![xub, kub],
            le_rows: vec![LinRow {
                cols: vec![1, 0],
                coeffs: vec![1.0, -1.0],
                rhs: e,
            }],
            eq_rows: vec![],
            nl_rows: vec![ConvexRow {
                lin: Affine::default(),
                terms: vec![CompositeTerm {
                    coeff: 1.0,
                    func: ConvexFunc::Sqr,
                    arg: Affine {
                        cols: vec![0],
                        coeffs: vec![1.0],
                        cst: 0.0,
                    },
                    scale: None,
                }],
                rhs: 30.0,
            }],
        }
    }

    fn assert_rounded_certificate(spec: &ConvexKernelSpec) {
        let e = 2.0_f64.powi(-17);
        // Value of 256·k − (256+2^-10)·x at the optimum k = 1, x = 1 − e.
        let truth = 256.0 * e - 2.0_f64.powi(-10) * (1.0 - e);
        let sgn = if spec.sense_max { 1.0 } else { -1.0 };
        let r = spec.solve_tree(&ConvexTreeConfig::default(), &opts());
        assert_eq!(r.status, ConvexTreeStatus::Optimal, "status {:?}", r.status);
        let inc = r.incumbent.expect("incumbent");
        let k = r.incumbent_x[1];
        assert_eq!(
            k,
            k.round(),
            "returned integer coordinate {k} is fractional"
        );
        assert!(
            (inc - spec.objective(&r.incumbent_x)).abs() <= 1e-12,
            "objective {inc} is not the value of the returned point"
        );
        assert!(
            (sgn * inc - truth).abs() < 1e-8,
            "incumbent {} != true optimum {truth}",
            sgn * inc
        );
        assert!(sgn * r.bound >= truth - 1e-9, "unsound bound {}", r.bound);
    }

    #[test]
    fn tree_judges_a_tolerance_integral_vertex_at_its_rounded_point_max() {
        assert_rounded_certificate(&rounding_spec(true, 1.0, 1.0));
    }

    #[test]
    fn tree_judges_a_tolerance_integral_vertex_at_its_rounded_point_min() {
        assert_rounded_certificate(&rounding_spec(false, 1.0, 1.0));
    }

    #[test]
    fn tree_judges_a_tolerance_integral_vertex_at_its_rounded_point_general_int() {
        assert_rounded_certificate(&rounding_spec(true, 5.0, 5.0));
    }

    /// Rounding UP violates a row that FBBT cannot see through:
    /// `max 256·b + x1 + x2  s.t.  b ≤ x1 + x2,  x1 + x2 ≤ 1 − e,  x1, x2 ∈ [0, ½]`,
    /// `x1² ≤ 2`. FBBT on `b ≤ x1 + x2` alone only gives `b ≤ 1`, so the LP vertex
    /// has `b = 1 − e` (within `int_tol`), and `b = 1` violates the first row. The
    /// claimable optimum has `b = 0`, value `1 − e`.
    #[test]
    fn tree_rejects_a_rounded_point_that_violates_a_row() {
        let e = 2.0_f64.powi(-17);
        let spec = ConvexKernelSpec {
            n: 3,
            c: vec![1.0, 1.0, 256.0],
            sense_max: true,
            integrality: vec![false, false, true],
            lb: vec![0.0, 0.0, 0.0],
            ub: vec![0.5, 0.5, 1.0],
            le_rows: vec![
                LinRow {
                    cols: vec![2, 0, 1],
                    coeffs: vec![1.0, -1.0, -1.0],
                    rhs: 0.0,
                },
                LinRow {
                    cols: vec![0, 1],
                    coeffs: vec![1.0, 1.0],
                    rhs: 1.0 - e,
                },
            ],
            eq_rows: vec![],
            nl_rows: vec![ConvexRow {
                lin: Affine::default(),
                terms: vec![CompositeTerm {
                    coeff: 1.0,
                    func: ConvexFunc::Sqr,
                    arg: Affine {
                        cols: vec![0],
                        coeffs: vec![1.0],
                        cst: 0.0,
                    },
                    scale: None,
                }],
                rhs: 2.0,
            }],
        };
        let r = spec.solve_tree(&ConvexTreeConfig::default(), &opts());
        assert_eq!(r.status, ConvexTreeStatus::Optimal, "status {:?}", r.status);
        let inc = r.incumbent.expect("incumbent");
        assert_eq!(
            r.incumbent_x[2], 0.0,
            "b must be 0, got {}",
            r.incumbent_x[2]
        );
        assert!(
            (inc - (1.0 - e)).abs() < 1e-8,
            "incumbent {inc} != {}",
            1.0 - e
        );
        assert!(r.bound >= 1.0 - e - 1e-9, "unsound bound {}", r.bound);
    }

    /// K2c: the tree certifies a small convex MINLP.
    /// `max x + k  s.t.  k ≤ x,  exp(x) ≤ 5,  x∈[0,10] cont, k∈{0..3} int`.
    /// exp(x)≤5 → x ≤ ln5 ≈ 1.6094; k ≤ x → k=1. Optimum ≈ ln5 + 1 ≈ 2.6094.
    #[test]
    fn tree_certifies_convex_minlp() {
        let spec = ConvexKernelSpec {
            n: 2, // x0 = x (cont), x1 = k (int)
            c: vec![1.0, 1.0],
            sense_max: true,
            integrality: vec![false, true],
            lb: vec![0.0, 0.0],
            ub: vec![10.0, 3.0],
            le_rows: vec![LinRow {
                cols: vec![1, 0],
                coeffs: vec![1.0, -1.0], // k − x ≤ 0
                rhs: 0.0,
            }],
            eq_rows: vec![],
            nl_rows: vec![ConvexRow {
                lin: Affine::default(),
                terms: vec![CompositeTerm {
                    coeff: 1.0,
                    func: ConvexFunc::Exp,
                    arg: Affine {
                        cols: vec![0],
                        coeffs: vec![1.0],
                        cst: 0.0,
                    },
                    scale: None,
                }],
                rhs: 5.0,
            }],
        };
        let cfg = ConvexTreeConfig::default();
        let r = spec.solve_tree(&cfg, &opts());
        assert_eq!(r.status, ConvexTreeStatus::Optimal, "status {:?}", r.status);
        let inc = r.incumbent.expect("incumbent");
        let truth = 5.0_f64.ln() + 1.0;
        assert!((inc - truth).abs() < 1e-3, "incumbent {inc} != {truth}");
        // Sound: the dual bound never below the true optimum (it's an UPPER bound).
        assert!(
            r.bound >= truth - 1e-3,
            "UNSOUND dual bound {} < truth {truth}",
            r.bound
        );
        // Certificate invariant (max): the reported dual bound must never sit below
        // the reported incumbent — the bug the production K4 path surfaced when a
        // tolerance-feasible OA-vertex incumbent exceeded the frontier dual.
        assert!(
            r.bound >= inc - 1e-9 * inc.abs().max(1.0),
            "certificate invariant violated: bound {} < incumbent {inc}",
            r.bound
        );
    }

    /// `p` points of the plane, each in one of `k` unit balls (a big-M convex row per
    /// pair), minimizing the summed 1-norm distances between them.
    fn ball_assignment_spec(p: usize, k: usize, seed: u64) -> ConvexKernelSpec {
        let mut seed = seed;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let centers: Vec<[f64; 2]> = (0..k)
            .map(|_| [1.0 + 8.0 * rnd(), 1.0 + 8.0 * rnd()])
            .collect();
        let pairs: Vec<(usize, usize)> = (0..p)
            .flat_map(|a| (a + 1..p).map(move |b| (a, b)))
            .collect();
        // Columns: x (2 per point), y (k per point), d (2 per pair).
        let (y0, d0) = (2 * p, 2 * p + k * p);
        let n = d0 + 2 * pairs.len();
        let mut spec = ConvexKernelSpec {
            n,
            c: (0..n).map(|j| f64::from(u8::from(j >= d0))).collect(),
            sense_max: false,
            integrality: (0..n).map(|j| (y0..d0).contains(&j)).collect(),
            lb: vec![0.0; n],
            ub: (0..n)
                .map(|j| if (y0..d0).contains(&j) { 1.0 } else { 10.0 })
                .collect(),
            le_rows: vec![],
            eq_rows: vec![],
            nl_rows: vec![],
        };
        for i in 0..p {
            spec.eq_rows.push(LinRow {
                cols: (0..k).map(|b| y0 + k * i + b).collect(),
                coeffs: vec![1.0; k],
                rhs: 1.0,
            });
            for (b, ctr) in centers.iter().enumerate() {
                const BIG: f64 = 162.0;
                spec.nl_rows.push(ConvexRow {
                    lin: Affine {
                        cols: vec![y0 + k * i + b],
                        coeffs: vec![BIG],
                        cst: 0.0,
                    },
                    terms: (0..2)
                        .map(|q| CompositeTerm {
                            coeff: 1.0,
                            func: ConvexFunc::Sqr,
                            arg: Affine {
                                cols: vec![2 * i + q],
                                coeffs: vec![1.0],
                                cst: -ctr[q],
                            },
                            scale: None,
                        })
                        .collect(),
                    rhs: 1.0 + BIG,
                });
            }
        }
        for (e, &(a, b)) in pairs.iter().enumerate() {
            for q in 0..2 {
                for sg in [1.0, -1.0] {
                    spec.le_rows.push(LinRow {
                        cols: vec![2 * a + q, 2 * b + q, d0 + 2 * e + q],
                        coeffs: vec![sg, -sg, -1.0],
                        rhs: 0.0,
                    });
                }
            }
        }
        spec
    }

    /// #2894: starting a node from its parent's binding rows and basis changes the work,
    /// not the answer. The oracle enumerates every assignment.
    #[test]
    fn inherited_node_lps_reach_the_enumerated_optimum_with_fewer_lps_2894() {
        let (p, k) = (3usize, 4usize);
        let (mut lps_on, mut lps_off, mut branched) = (0usize, 0usize, 0usize);
        for seed in 1..=12u64 {
            let spec = ball_assignment_spec(p, k, seed);
            let mut truth = f64::INFINITY;
            for code in 0..k.pow(p as u32) {
                let (mut lo, mut hi) = (spec.lb.clone(), spec.ub.clone());
                for i in 0..p {
                    let b = code / k.pow(i as u32) % k;
                    for q in 0..k {
                        let v = f64::from(u8::from(q == b));
                        (lo[2 * p + k * i + q], hi[2 * p + k * i + q]) = (v, v);
                    }
                }
                let r = spec.solve_node(&lo, &hi, 1e-8, 200, &opts());
                assert_eq!(r.status, LpStatus::Optimal);
                truth = truth.min(r.raw_bound);
            }
            let run = |inherit: bool| {
                let cfg = ConvexTreeConfig {
                    inherit,
                    ..ConvexTreeConfig::default()
                };
                let r = spec.solve_tree(&cfg, &opts());
                assert_eq!(r.status, ConvexTreeStatus::Optimal, "seed {seed} {inherit}");
                let inc = r.incumbent.unwrap();
                assert!(
                    (inc - truth).abs() <= 2e-4 * truth.max(1.0),
                    "{inc} vs {truth}"
                );
                assert!(
                    r.bound <= truth + 1e-6 * truth.max(1.0),
                    "{} vs {truth}",
                    r.bound
                );
                r
            };
            let (on, off) = (run(true), run(false));
            lps_on += on.lp_solves;
            lps_off += off.lp_solves;
            branched += usize::from(on.node_count > 1);
        }
        assert!(branched >= 6, "only {branched} trees branched");
        // Measured 1,766 against 3,431; the root, the same in both, is much of either.
        assert!(3 * lps_on < 2 * lps_off, "{lps_on} LPs against {lps_off}");
    }

    /// #2894: what a node hands down is a square basis over the base rows and the
    /// binding ones, and re-solving the same box from it gives the same LP value at once.
    #[test]
    fn a_node_carry_reproduces_the_node_it_came_from_2894() {
        let mut dropped = 0usize;
        for seed in 1..=8u64 {
            let spec = ball_assignment_spec(3, 4, seed);
            let n_base = spec.le_rows.len() + spec.eq_rows.len();
            let solve = |from: Option<&NodeCarry>| {
                spec.solve_node_from(
                    &spec.lb,
                    &spec.ub,
                    1e-6,
                    60,
                    if from.is_some() { 0 } else { 12 },
                    &opts(),
                    None,
                    from,
                    StallLimits::NODE,
                    1e-5,
                )
            };
            let (first, carry) = solve(None);
            let carry = carry.expect("an Optimal node hands down its basis");
            let m = n_base + carry.rows.len();
            assert_eq!(carry.basis.col_status.len(), spec.n + m);
            assert_eq!(carry.basis.basic_vars.len(), m);
            for &j in &carry.basis.basic_vars {
                assert_eq!(carry.basis.col_status[j], BASIC);
            }
            dropped += first.n_tangents - carry.rows.len();
            let (again, _) = solve(Some(&carry));
            assert_eq!(again.status, LpStatus::Optimal);
            assert!(again.raw_bound >= first.raw_bound - 1e-7);
            assert!(again.oa_rounds <= 3, "{} LPs", again.oa_rounds);
        }
        assert!(dropped > 0, "no slack row was dropped");
    }

    /// K1c: a linear-only node reproduces the LP optimum exactly (no OA rounds
    /// beyond the first), and the safe bound is a valid upper bound.
    #[test]
    fn node_linear_only_matches_lp() {
        // max 2·x0 + 3·x1  s.t.  x0 + x1 ≤ 4,  x0,x1 ∈ [0,3]  → x0=1,x1=3, obj=11.
        let spec = ConvexKernelSpec {
            n: 2,
            c: vec![2.0, 3.0],
            sense_max: true,
            integrality: vec![false, false],
            lb: vec![0.0, 0.0],
            ub: vec![3.0, 3.0],
            le_rows: vec![LinRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, 1.0],
                rhs: 4.0,
            }],
            eq_rows: vec![],
            nl_rows: vec![],
        };
        let r = spec.solve_node(&[0.0, 0.0], &[3.0, 3.0], 1e-9, 10, &opts());
        assert_eq!(r.status, LpStatus::Optimal);
        assert!((r.bound - 11.0).abs() < 1e-6, "bound {} != 11", r.bound);
        assert_eq!(r.oa_rounds, 1, "linear node needs one solve");
    }

    // ── perspective terms (#865) ──────────────────────────────────────────────

    /// `syn05hfsg`'s row shape: `g = x1 − s·ln(a/s)` with `a = x0 + s`,
    /// `s = 0.001 + 0.999·x2` — i.e. `−s·ln(1 + x0/s)`, the perspective of the
    /// convex `−ln(1+·)`.
    fn perspective_row() -> ConvexRow {
        let scale = Affine {
            cols: vec![2],
            coeffs: vec![0.999],
            cst: 0.001,
        };
        ConvexRow {
            lin: Affine {
                cols: vec![1],
                coeffs: vec![1.0],
                cst: 0.0,
            },
            terms: vec![CompositeTerm {
                coeff: -1.0,
                func: ConvexFunc::Log,
                // numerator `a = x0 + 1·s`, so `a/s = x0/s + 1`
                arg: Affine {
                    cols: vec![0, 2],
                    coeffs: vec![1.0, 0.999],
                    cst: 0.001,
                },
                scale: Some(scale),
            }],
            rhs: 0.0,
        }
    }

    #[test]
    fn perspective_value_matches_closed_form() {
        let row = perspective_row();
        let x = [3.0, 0.5, 1.0, 0.0]; // s = 1.0
        let expect = 0.5 - 1.0 * (1.0 + 3.0 / 1.0_f64).ln();
        assert!((row.value(&x) - expect).abs() < 1e-12, "{}", row.value(&x));

        let x = [3.0, 0.5, 0.0, 0.0]; // s = 0.001 (the smoothing floor)
        let s = 0.001_f64;
        let expect = 0.5 - s * (1.0 + 3.0 / s).ln();
        assert!((row.value(&x) - expect).abs() < 1e-12, "{}", row.value(&x));
    }

    #[test]
    fn perspective_gradient_matches_finite_difference() {
        let row = perspective_row();
        for x in [
            [3.0, 0.5, 1.0, 0.0],
            [1.5, 0.25, 0.4, 0.0],
            [0.2, 0.0, 0.05, 0.0],
        ] {
            let g = row.gradient_dense(&x, N);
            for j in 0..N {
                let h = 1e-7;
                let (mut xp, mut xm) = (x, x);
                xp[j] += h;
                xm[j] -= h;
                let fd = (row.value(&xp) - row.value(&xm)) / (2.0 * h);
                assert!((g[j] - fd).abs() < 1e-4, "col {j}: {} vs fd {fd}", g[j]);
            }
        }
    }

    #[test]
    fn perspective_oa_tangent_underestimates_everywhere() {
        // The whole soundness argument: the perspective of a convex function is
        // jointly convex on `s > 0`, so its first-order tangent must lie BELOW the
        // row at every point of the box — otherwise the OA relaxation is invalid.
        let row = perspective_row();
        let xbar = [2.0, 0.3, 0.6, 0.0];
        let cut = row
            .oa_tangent(&xbar, &WIDE_LB, &WIDE_UB)
            .expect("finite tangent");
        for i in 0..12 {
            for k in 0..12 {
                let x = [0.05 + 0.9 * (i as f64), 0.3, 0.001 + 0.08 * (k as f64), 0.0];
                let a_dot_x: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.coeffs.iter())
                    .map(|(c, a)| a * x[*c])
                    .sum();
                assert!(
                    a_dot_x - cut.rhs <= row.residual(&x) + 1e-9,
                    "tangent cuts off a feasible point at x={x:?}"
                );
            }
        }
    }

    #[test]
    fn perspective_with_nonpositive_scale_yields_no_tangent() {
        // The producer proves `s > 0` on the box, so this cannot arise in a routed
        // model; if the precondition were ever violated the term must refuse to
        // produce a cut rather than emit a silently wrong one.
        let row = perspective_row();
        let mut bad = row.clone();
        bad.terms[0].scale = Some(Affine {
            cols: vec![2],
            coeffs: vec![1.0],
            cst: 0.0,
        });
        let x = [3.0, 0.5, 0.0, 0.0]; // s = 0
        assert!(!bad.value(&x).is_finite());
        assert!(bad.oa_tangent(&x, &WIDE_LB, &WIDE_UB).is_none());
    }

    #[test]
    fn plain_term_is_unaffected_by_the_perspective_field() {
        // `scale: None` must reproduce the pre-#865 value/gradient exactly.
        let row = panel_row();
        let x = [3.0, 0.5, 0.25, 0.0];
        let expect = -1.2 * (4.0_f64).ln() + 0.5 + 0.25 - 1.0;
        assert!((row.value(&x) - expect).abs() < 1e-15);
        let g = row.gradient_dense(&x, N);
        assert!((g[0] - (-0.3)).abs() < 1e-15);
        assert!((g[2] - 1.0).abs() < 1e-15);
    }

    /// `1e20` is no bound, and `1e-6 * 1e20` no activity: a cap of 1e14 on the slack of
    /// `1e-6 x <= 3` cuts off every `x < -1e20`, which the box holds.
    #[test]
    fn a_row_over_an_open_column_leaves_its_slack_open() {
        for open in [1e20, f64::INFINITY] {
            for (v, lo, hi) in [(1e-6, -open, 5.0), (-1e-6, -5.0, open)] {
                let row = AsmRow {
                    cols: vec![0],
                    coeffs: vec![v],
                    rhs: 3.0,
                    is_eq: false,
                };
                let u = assemble(1, &[lo], &[hi], &[row]).5;
                assert_eq!(u[1], 1e20, "{v} * [{lo}, {hi}]");
            }
        }
    }

    /// The bound of a node with an open slack survives rounding in that slack's reduced cost.
    #[test]
    fn a_node_with_an_open_slack_keeps_its_bound() {
        let row = AsmRow {
            cols: vec![0, 1],
            coeffs: vec![2.0, -1e-3],
            rhs: 8.0,
            is_eq: false,
        };
        let (sp, m, n, b, l, u) = assemble(2, &[1.0, 0.0], &[4.0, 1e20], &[row]);
        assert_eq!(u[2], 1e20);
        // min x0: 1 for every dual, and for one that rounding left on the wrong side.
        for y in [0.0, 1e-17, -1e-17] {
            let bound = node_bound(&[y], &sp, m, n, &[1.0, 0.0, 0.0], &l, &u, &b);
            assert!(bound <= 1.0 && bound > 1.0 - 1e-9, "{y}: {bound}");
        }
    }

    // ── a discarded subtree must never yield a certificate (#871) ─────────────

    /// `min −x0` with `x0 ∈ [0, ∞)` and a binary `x1`: the root LP is UNBOUNDED, so
    /// the node leaves the tree without a dual bound and its subtree is unexplored.
    fn unbounded_root_spec() -> ConvexKernelSpec {
        ConvexKernelSpec {
            n: 2,
            c: vec![-1.0, 0.0],
            sense_max: false,
            integrality: vec![false, true],
            lb: vec![0.0, 0.0],
            ub: vec![f64::INFINITY, 1.0],
            le_rows: vec![],
            eq_rows: vec![],
            nl_rows: vec![],
        }
    }

    /// `min x0+x1 s.t. x0+x1 >= 2.5` — true optimum 2.5. A SEEDED incumbent must
    /// only prune; it must never be certified as the optimum. Before the root
    /// `parent_bound` fix a seed of 9.0 returned `Optimal, bound=9, nodes=0`.
    #[test]
    fn a_seeded_incumbent_is_never_certified_as_the_optimum() {
        let spec = ConvexKernelSpec {
            n: 2,
            c: vec![1.0, 1.0],
            sense_max: false,
            integrality: vec![false, true],
            lb: vec![0.0, 0.0],
            ub: vec![3.0, 1.0],
            le_rows: vec![LinRow {
                cols: vec![0, 1],
                coeffs: vec![-1.0, -1.0],
                rhs: -2.5,
            }],
            eq_rows: vec![],
            nl_rows: vec![],
        };
        for seed in [None, Some(9.0f64)] {
            let cfg = ConvexTreeConfig {
                initial_incumbent: seed,
                ..Default::default()
            };
            let r = spec.solve_tree(&cfg, &SimplexOptions::default());
            assert_eq!(r.status, ConvexTreeStatus::Optimal, "seed={seed:?}");
            assert!(
                (r.incumbent.unwrap() - 2.5).abs() < 1e-6,
                "seed={seed:?} certified {:?}, true optimum is 2.5",
                r.incumbent
            );
            assert!(
                r.node_count >= 1,
                "seed={seed:?} certified without solving a node"
            );
        }
    }

    /// The root LP is UNBOUNDED, so its node leaves the tree with no dual bound and
    /// its subtree is unexplored.
    #[test]
    fn uncertified_node_drop_never_reports_optimal() {
        // Seeded with a known-feasible objective so an incumbent exists: before the
        // #871 fix the drained frontier upgraded Exhausted → Optimal, certifying a
        // tree whose only node had been silently discarded.
        let spec = unbounded_root_spec();
        let config = ConvexTreeConfig {
            initial_incumbent: Some(0.0),
            ..Default::default()
        };
        let res = spec.solve_tree(&config, &SimplexOptions::default());
        assert_ne!(
            res.status,
            ConvexTreeStatus::Optimal,
            "certified optimality on a tree whose node was dropped uncertified"
        );
    }

    #[test]
    fn uncertified_drop_does_not_pass_the_incumbent_off_as_a_dual_bound() {
        let spec = unbounded_root_spec();
        let config = ConvexTreeConfig {
            initial_incumbent: Some(0.0),
            ..Default::default()
        };
        let res = spec.solve_tree(&config, &SimplexOptions::default());
        // Minimization: with no leaf dual the bound must read "no bound" (−∞), not
        // the incumbent's own objective (which would present as a closed gap).
        assert!(
            res.bound == f64::NEG_INFINITY,
            "uncertified run reported bound {} as if it were a dual bound",
            res.bound
        );
        // ...and the incumbent, if any, is a real objective value, never ±∞.
        if let Some(inc) = res.incumbent {
            assert!(inc.is_finite(), "incumbent reported as {inc}");
        }
    }

    #[test]
    fn an_unsolved_popped_node_keeps_its_bound_in_the_report() {
        // #1597: max x0 + x1, x0 + x1 <= 2.5, true optimum 2.5. With max_nodes = 0
        // the root is popped and the tree stops before solving it. The popped
        // node is no longer on the heap, so the report used to fall through to
        // "every node accounted for" and publish the seeded incumbent 2.0 as the
        // dual bound — BELOW the optimum of a max problem, a false bound.
        let spec = ConvexKernelSpec {
            n: 2,
            c: vec![1.0, 1.0],
            sense_max: true,
            integrality: vec![false, true],
            lb: vec![0.0, 0.0],
            ub: vec![3.0, 1.0],
            le_rows: vec![LinRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, 1.0],
                rhs: 2.5,
            }],
            eq_rows: vec![],
            nl_rows: vec![],
        };
        let config = ConvexTreeConfig {
            max_nodes: 0,
            initial_incumbent: Some(2.0),
            ..Default::default()
        };
        let res = spec.solve_tree(&config, &SimplexOptions::default());
        assert_eq!(res.status, ConvexTreeStatus::NodeLimit);
        assert!(
            res.bound >= 2.5 - 1e-9,
            "max-sense bound {} is below the true optimum 2.5",
            res.bound
        );
    }

    #[test]
    fn a_fully_certified_tree_still_certifies() {
        // The guard must be exact: nothing is dropped here, so Optimal must survive.
        let spec = ConvexKernelSpec {
            n: 2,
            c: vec![1.0, 1.0],
            sense_max: true,
            integrality: vec![false, true],
            lb: vec![0.0, 0.0],
            ub: vec![3.0, 1.0],
            le_rows: vec![LinRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, 1.0],
                rhs: 2.5,
            }],
            eq_rows: vec![],
            nl_rows: vec![],
        };
        let res = spec.solve_tree(&ConvexTreeConfig::default(), &SimplexOptions::default());
        assert_eq!(res.status, ConvexTreeStatus::Optimal);
        assert!((res.incumbent.unwrap() - 2.5).abs() < 1e-6);
        assert!(res.bound.is_finite());
    }

    // ── #879: the quadratic perspective a²/s, and the guards that let it certify ──

    /// The `clay*hfsg` row shape: the quadratic perspective `s·(a/s)² = a²/s`
    /// (quadratic-over-linear), with `a = x0`, `s = 0.001 + 0.999·x2`.
    fn sqr_perspective_row() -> ConvexRow {
        ConvexRow {
            lin: Affine {
                cols: vec![1],
                coeffs: vec![-35.0],
                cst: 0.0,
            },
            terms: vec![CompositeTerm {
                coeff: 1.0,
                func: ConvexFunc::Sqr,
                arg: Affine {
                    cols: vec![0],
                    coeffs: vec![1.0],
                    cst: 0.0,
                },
                scale: Some(Affine {
                    cols: vec![2],
                    coeffs: vec![0.999],
                    cst: 0.001,
                }),
            }],
            rhs: 0.0,
        }
    }

    #[test]
    fn sqr_perspective_is_quadratic_over_linear() {
        let row = sqr_perspective_row();
        for x in [
            [3.0, 0.5, 1.0, 0.0],
            [2.0, 1.0, 0.4, 0.0],
            [0.25, 0.1, 0.001, 0.0],
        ] {
            let s = 0.001 + 0.999 * x[2];
            let expect = -35.0 * x[1] + x[0] * x[0] / s;
            assert!(
                (row.value(&x) - expect).abs() <= 1e-9 * expect.abs().max(1.0),
                "value {} != a^2/s {expect}",
                row.value(&x)
            );
        }
    }

    #[test]
    fn sqr_perspective_gradient_matches_finite_difference() {
        let row = sqr_perspective_row();
        for x in [
            [3.0, 0.5, 1.0, 0.0],
            [2.0, 1.0, 0.4, 0.0],
            [0.5, 0.1, 0.2, 0.0],
        ] {
            let g = row.gradient_dense(&x, N);
            for j in 0..N {
                let h = 1e-7;
                let (mut xp, mut xm) = (x, x);
                xp[j] += h;
                xm[j] -= h;
                let fd = (row.value(&xp) - row.value(&xm)) / (2.0 * h);
                assert!((g[j] - fd).abs() < 1e-3, "col {j}: {} vs fd {fd}", g[j]);
            }
        }
    }

    #[test]
    fn sqr_perspective_oa_tangent_underestimates_everywhere() {
        // a²/s is jointly convex on s > 0, so its tangent must lie below the row
        // everywhere in the box — the soundness property the OA relaxation needs,
        // and the property #879 suspected (wrongly) of being violated.
        let row = sqr_perspective_row();
        let xbar = [1.5, 0.4, 0.55, 0.0];
        let cut = row
            .oa_tangent(&xbar, &WIDE_LB, &WIDE_UB)
            .expect("finite tangent");
        for i in 0..14 {
            for k in 0..14 {
                let x = [0.05 + 0.5 * (i as f64), 0.4, 0.001 + 0.07 * (k as f64), 0.0];
                let a_dot_x: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.coeffs.iter())
                    .map(|(c, a)| a * x[*c])
                    .sum();
                assert!(
                    a_dot_x - cut.rhs <= row.residual(&x) + 1e-9,
                    "tangent cuts off a feasible point at x={x:?}"
                );
            }
        }
    }

    #[test]
    fn plain_sqr_value_and_deriv() {
        assert!((ConvexFunc::Sqr.eval(3.0) - 9.0).abs() < 1e-15);
        let (f, fp) = ConvexFunc::Sqr.eval_and_deriv(-2.5);
        assert!((f - 6.25).abs() < 1e-15);
        assert!((fp - (-5.0)).abs() < 1e-15);
    }

    #[test]
    fn appended_row_cap_is_size_derived_with_a_floor() {
        // Small models are unconstrained by the floor; large ones scale with n.
        assert_eq!(appended_row_cap(1), 500);
        assert_eq!(appended_row_cap(62), 500);
        assert_eq!(appended_row_cap(99), 8 * 99);
        assert_eq!(appended_row_cap(1000), 8000);
        // Clears every healthy routed instance's measured peak by >3x (max 2.4·n).
        for n in [20usize, 42, 82, 99] {
            assert!(appended_row_cap(n) as f64 >= 3.0 * 2.4 * n as f64);
        }
    }

    // ── dominated cost columns (#871/#879) ────────────────────────────────────

    /// `min 3·x1  s.t.  −x1 + x0 ≤ 2,  x0 ∈ [0, 5],  x1 ∈ [0, ∞)`.
    /// `x1` is unbounded above, costs 3 per unit, and its only row bounds it from
    /// BELOW (`x1 ≥ x0 − 2`), so `U = (5 − 2)/1 = 3` keeps an optimal solution.
    fn dominated_spec() -> ConvexKernelSpec {
        ConvexKernelSpec {
            n: 2,
            c: vec![0.0, 3.0],
            sense_max: false,
            integrality: vec![false, false],
            lb: vec![0.0, 0.0],
            ub: vec![5.0, f64::INFINITY],
            le_rows: vec![LinRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, -1.0],
                rhs: 2.0,
            }],
            eq_rows: Vec::new(),
            nl_rows: Vec::new(),
        }
    }

    #[test]
    fn dominated_column_gets_a_finite_bound() {
        let spec = dominated_spec();
        let (lo, mut hi) = (spec.lb.clone(), spec.ub.clone());
        assert!(spec.tighten_dominated_columns(&lo, &mut hi));
        assert!(hi[1].is_finite(), "x1 must be closed");
        assert!((hi[1] - 3.0).abs() < 1e-6, "expected U=3, got {}", hi[1]);
        assert_eq!(hi[0], 5.0, "a bounded column must not move");
    }

    #[test]
    fn dominated_column_bound_preserves_the_lp_optimum() {
        let spec = dominated_spec();
        let opts = SimplexOptions::default();
        let before = spec.solve_node(&spec.lb, &spec.ub, 1e-6, 30, &opts);
        let (lo, mut hi) = (spec.lb.clone(), spec.ub.clone());
        spec.tighten_dominated_columns(&lo, &mut hi);
        let after = spec.solve_node(&lo, &hi, 1e-6, 30, &opts);
        assert_eq!(after.status, LpStatus::Optimal);
        // The reduction may only make a previously-uncertifiable bound certify; it
        // must never change a finite optimum.
        if before.raw_bound.is_finite() {
            assert!(
                (before.raw_bound - after.raw_bound).abs() < 1e-6,
                "optimum moved: {} -> {}",
                before.raw_bound,
                after.raw_bound
            );
        }
    }

    #[test]
    fn dominated_column_refuses_when_the_cost_pushes_the_column_up() {
        // A negative minimized cost means raising x1 PAYS, so the argument fails.
        let mut spec = dominated_spec();
        spec.c[1] = -3.0;
        let (lo, mut hi) = (spec.lb.clone(), spec.ub.clone());
        assert!(!spec.tighten_dominated_columns(&lo, &mut hi));
        assert!(hi[1].is_infinite());
    }

    #[test]
    fn dominated_column_refuses_on_an_equality_or_nonlinear_appearance() {
        let mut eq = dominated_spec();
        eq.eq_rows.push(LinRow {
            cols: vec![1],
            coeffs: vec![1.0],
            rhs: 1.0,
        });
        let (lo, mut hi) = (eq.lb.clone(), eq.ub.clone());
        assert!(!eq.tighten_dominated_columns(&lo, &mut hi));

        let mut nl = dominated_spec();
        nl.nl_rows.push(ConvexRow {
            lin: Affine {
                cols: vec![1],
                coeffs: vec![1.0],
                cst: 0.0,
            },
            terms: Vec::new(),
            rhs: 1.0,
        });
        let (lo, mut hi) = (nl.lb.clone(), nl.ub.clone());
        assert!(!nl.tighten_dominated_columns(&lo, &mut hi));
    }

    /// #2726: `b ≤ 2·z`, `b` binary, `z` integer in `[0, ∞)` with positive
    /// minimized cost. The row needs `z ≥ b/2`, so `U = 0.5`; a fractional cap is
    /// floored to 0 by FBBT and cuts off `(b, z) = (1, 1)`. The cap on an integer
    /// column must be `ceil(U) = 1`.
    #[test]
    fn dominated_integer_column_gets_an_integral_cap() {
        let spec = ConvexKernelSpec {
            n: 2,
            c: vec![0.0, 1.0],
            sense_max: false,
            integrality: vec![true, true],
            lb: vec![0.0, 0.0],
            ub: vec![1.0, f64::INFINITY],
            le_rows: vec![LinRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, -2.0],
                rhs: 0.0,
            }],
            eq_rows: Vec::new(),
            nl_rows: Vec::new(),
        };
        let (lo, mut hi) = (spec.lb.clone(), spec.ub.clone());
        assert!(spec.tighten_dominated_columns(&lo, &mut hi));
        assert_eq!(hi[1], 1.0, "integer cap must be ceil(0.5)=1, got {}", hi[1]);
        // A continuous column keeps the (outward-rounded) fractional cap.
        let mut cont = spec.clone();
        cont.integrality[1] = false;
        let (lo, mut hi) = (cont.lb.clone(), cont.ub.clone());
        assert!(cont.tighten_dominated_columns(&lo, &mut hi));
        assert!(hi[1] >= 0.5 && hi[1] < 0.5 + 1e-6, "got {}", hi[1]);
    }

    #[test]
    fn dominated_column_refuses_when_a_row_bounds_it_from_above() {
        // `x1 ≤ 4` (positive coefficient) means the rows do NOT only push it down;
        // the "lower it freely" argument fails and the column must be left alone.
        let mut spec = dominated_spec();
        spec.le_rows.push(LinRow {
            cols: vec![1],
            coeffs: vec![1.0],
            rhs: 4.0,
        });
        let (lo, mut hi) = (spec.lb.clone(), spec.ub.clone());
        assert!(!spec.tighten_dominated_columns(&lo, &mut hi));
        assert!(hi[1].is_infinite());
    }

    /// On a column without an end the coefficient of a cut covers its own rounding (#3054).
    #[test]
    fn cuts_keep_points_far_out() {
        use crate::lp::highs_cutgen::large_bounds::Far;
        let (mut gmi, mut mir, mut kept, mut worst) = (0usize, 0usize, 0usize, 0.0f64);
        for f in Far::some(0..20_000) {
            let cuts = separate_gomory_cols(
                &f.sp, f.m, f.n, &f.l, &f.u, &f.b, &f.basis, &f.is_int, 1e-9, 1e7,
            );
            // `s <= 0` is the slack of a `>=` row, which this kernel states as a `<=` row.
            let rows: Vec<AsmRow> = (f.rows.iter().zip(&f.b))
                .map(|(row, &rhs)| AsmRow {
                    cols: row.iter().map(|e| e.0).collect(),
                    coeffs: row.iter().map(|e| e.1).collect(),
                    rhs,
                    is_eq: false,
                })
                .collect();
            for c in &cuts {
                gmi += 1;
                worst = worst.max(f.misses(&c.coeffs, c.rhs));
                if let Some(c) = substitute_slacks(c, &rows, f.ns, &f.l, &f.u) {
                    kept += 1;
                    let mut ge = vec![0.0; f.ns];
                    for (&j, v) in c.cols.iter().zip(&c.coeffs) {
                        ge[j] = -v;
                    }
                    worst = worst.max(f.misses(&ge, -c.rhs));
                }
            }
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for (i, row) in f.rows.iter().enumerate() {
                let sign = if f.u[f.ns + i] > 0.0 { 1.0 } else { -1.0 };
                let mut dense = vec![0.0; f.ns];
                for &(j, v) in row {
                    dense[j] = sign * v;
                }
                a.extend(dense);
                b.push(sign * f.b[i]);
            }
            // As the kernel gives them, with the end that stands for none.
            let end = |v: &[f64]| -> Vec<f64> {
                v[..f.ns].iter().map(|v| v.clamp(-1e20, 1e20)).collect()
            };
            let (l, u) = (end(&f.l), end(&f.u));
            for c in separate_mir(&a, &b, &l, &u, &f.is_int, &f.x, 1e-9, 1e7) {
                mir += 1;
                let ge: Vec<f64> = c.coeffs.iter().map(|v| -v).collect();
                worst = worst.max(f.misses(&ge, -c.rhs));
            }
        }
        eprintln!("{gmi} Gomory cuts, {kept} over structurals, {mir} MIR, worst {worst:e}");
        assert!(gmi > 200 && kept > 200 && mir > 50, "{gmi} {kept} {mir}");
        assert!(worst <= 1e-9, "a cut is {worst:e} too strong");
    }
}
