//! Feasibility-Based Bound Tightening (FBBT).
//!
//! Implements interval arithmetic and forward/backward propagation
//! through the expression DAG to tighten variable bounds.

use crate::bnb::elementary::Elementary;
use crate::clock::Instant;
use crate::expr::{
    xlogx, BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc,
    ModelRepr, ObjectiveSense, UnOp, VarType, XLOG_FLOOR,
};
use crate::normal;
use crate::presolve::directed::{
    abs_down, abs_up, add_down, add_up, div_down, div_up, lib_down, lib_down_exact0, lib_up,
    lib_up_exact0, mul_down, mul_up, next_down, next_up, powi_down, powi_up, root_down, root_up,
    sqrt_down, sqrt_up, sub_down, sub_up, LIB_ULPS,
};
use std::collections::HashMap;
use std::f64::consts::PI;

/// Feasibility tolerance for declaring a constraint infeasible during FBBT.
///
/// A forward-propagated constraint body that misses its required output bound
/// by less than this is treated as feasible (numerical noise), not as proof of
/// infeasibility. Matches the solver's absolute feasibility tolerance (1e-6)
/// and is deliberately larger than the FBBT convergence tolerance (~1e-8) so
/// that eps-scale residuals from approximate reformulations (e.g. GDP hull
/// perspective forms) cannot fabricate an unsound infeasibility certificate.
pub const FEAS_TOL: f64 = 1e-6;

// ─────────────────────────────────────────────────────────────
// Interval type
// ─────────────────────────────────────────────────────────────

/// A closed interval `[lo, hi]`.
///
/// An interval with `lo > hi` is empty, representing infeasibility.
#[derive(Debug, Clone, Copy)]
pub struct Interval {
    /// Lower bound of the interval.
    pub lo: f64,
    /// Upper bound of the interval.
    pub hi: f64,
}

impl Interval {
    /// Create a new interval.
    pub fn new(lo: f64, hi: f64) -> Self {
        Self { lo, hi }
    }

    /// The entire real line.
    pub fn entire() -> Self {
        Self {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
        }
    }

    /// A point interval `[v, v]`.
    pub fn point(v: f64) -> Self {
        Self { lo: v, hi: v }
    }

    /// An empty interval.
    pub fn empty() -> Self {
        Self {
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
        }
    }

    /// The range covering every `lo` and `hi`, one pair per element of a block.
    ///
    /// A block with no elements gets [`Interval::entire`]. Folding `min`/`max` over
    /// nothing gives `[inf, -inf]`, which every caller reads as "no feasible value":
    /// the per-node kernel then called each node of a model with a zero-size
    /// variable infeasible, and the tree certified its first incumbent.
    pub(crate) fn hull(lo: &[f64], hi: &[f64]) -> Self {
        if lo.is_empty() || hi.is_empty() {
            return Self::entire();
        }
        Self {
            lo: lo.iter().copied().fold(f64::INFINITY, f64::min),
            hi: hi.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }

    /// Width of the interval.
    pub fn width(&self) -> f64 {
        self.hi - self.lo
    }

    /// Whether the interval is *formally* inverted (`lo > hi`), with **zero**
    /// tolerance.
    ///
    /// This is a syntactic predicate, **not** a feasibility verdict. Do not use
    /// it to conclude that a constraint, a node, or a presolve sweep is
    /// infeasible — use [`is_empty_beyond`] for that. It is deliberately *not*
    /// named `is_empty` (#907): under that name it read as a legitimate
    /// emptiness test and was used to fathom B&B nodes and abort presolve
    /// sweeps, so a crossing of 8.5e-14 discarded a live region.
    ///
    /// Legitimate uses are guards where either answer is sound — early-returning
    /// an already-degenerate interval unchanged, or filtering it out of a
    /// candidate list.
    pub fn is_formally_inverted(&self) -> bool {
        self.lo > self.hi
    }

    /// Whether the interval is empty by more than a feasibility tolerance,
    /// i.e. `lo - hi > tol`.
    ///
    /// **This is the only predicate that may be used to conclude
    /// infeasibility.** Approximate reformulations — notably the GDP hull
    /// perspective form `y * f(v / y)` with a clamp `y + eps` — leave eps-scale
    /// (~1e-8) residuals at integer faces. A strict `lo > hi` check mistakes
    /// that numerical noise for infeasibility and can fix a disjunction's
    /// selector incorrectly, producing an unsound bound. A tolerance-aware check
    /// declares infeasibility only when the violation exceeds the feasibility
    /// tolerance.
    ///
    /// The threshold is measured, not assumed. Instrumenting both acting sites
    /// over the in-repo corpus (10,105 predicate evaluations, #907 experiment A)
    /// found the crossing-magnitude distribution degenerate at two points:
    /// rounding noise at 1e-14 absolute / 1e-16 relative, and genuine
    /// infeasibility at exactly 1.0 (binary domain wipeout, `[1.0, 0.0]`) plus
    /// the explicit `[inf, -inf]` sentinel of [`Interval::empty`]. `FEAS_TOL`
    /// sits ~7 orders above the largest noise crossing and ~6 orders below the
    /// smallest genuine one, and nothing was observed in between. Note the
    /// genuine population is unsampled in `(FEAS_TOL, 1.0)`.
    pub fn is_empty_beyond(&self, tol: f64) -> bool {
        self.lo - self.hi > tol
    }

    /// Whether `x` is contained in the interval.
    pub fn contains(&self, x: f64) -> bool {
        x >= self.lo && x <= self.hi
    }

    /// Repair a sub-tolerance inversion in place, returning `true` if it did.
    ///
    /// A crossing of `lo - hi` in `(0, tol]` is two derivations of the same
    /// quantity disagreeing in their last ulps, not an infeasibility. Widen to
    /// `[min(lo, hi), max(lo, hi)]` — the smallest interval containing **both**
    /// endpoints, so whichever derivation was the sound one keeps its endpoint
    /// and no feasible point is cut.
    ///
    /// Widening (not snapping to a midpoint) is the whole point: a midpoint
    /// collapse is *tighter* than at least one sound endpoint and could cut the
    /// optimum. A crossing beyond `tol`, and the explicit `[inf, -inf]` empty
    /// sentinel, are left untouched — they are real verdicts.
    ///
    /// Repairing is the necessary second half of the #907 fix. Declining to
    /// *declare* emptiness is not enough if an inverted interval still escapes
    /// to a consumer: `lo > hi` on an LP column bound reproduces the same false
    /// infeasibility one layer down.
    pub fn repair_if_subtol_inverted(&mut self, tol: f64) -> bool {
        let cross = self.lo - self.hi;
        if cross > 0.0 && cross <= tol {
            let (lo, hi) = (self.lo.min(self.hi), self.lo.max(self.hi));
            self.lo = lo;
            self.hi = hi;
            true
        } else {
            false
        }
    }

    /// Intersect two intervals.
    pub fn intersect(&self, other: &Interval) -> Interval {
        Interval {
            lo: self.lo.max(other.lo),
            hi: self.hi.min(other.hi),
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Interval arithmetic
// ─────────────────────────────────────────────────────────────

// Every endpoint below is rounded OUTWARD (#1504): lower endpoints toward
// -inf, upper toward +inf, via `presolve::directed`. Round-to-nearest endpoints
// are not enclosures, and the backward pass inverts non-Lipschitz functions
// (roots) that amplify an ulp-level inward error into a bound shift of 1e-5 and
// more -- enough to cut the optimum of `b**3 - 2*x0**3 == 5`. Exact results are
// returned unchanged, so integer-valued data does not move.

/// `[a,b] + [c,d] = [a+c, b+d]` (outward-rounded)
pub fn interval_add(a: &Interval, b: &Interval) -> Interval {
    Interval::new(add_down(a.lo, b.lo), add_up(a.hi, b.hi))
}

/// `[a,b] - [c,d] = [a-d, b-c]` (outward-rounded)
pub fn interval_sub(a: &Interval, b: &Interval) -> Interval {
    Interval::new(sub_down(a.lo, b.hi), sub_up(a.hi, b.lo))
}

/// `[a,b] * [c,d]` using all four endpoint products.
///
/// A finite `0` endpoint multiplied by an infinite endpoint yields `0 * ±∞ =
/// NaN` in IEEE-754. By the interval-multiplication convention the product of a
/// zero factor with any interval (including an unbounded one) is `0`, so we map
/// those NaN corner products to `0` (C-22). This keeps `interval_mul` a sound,
/// finite outer enclosure — e.g. `[0,0] * [-∞,∞] = [0,0]` rather than the
/// `[NaN,NaN]` that would silently discard downstream tightening. NaN can arise
/// here *only* from `0 * ±∞`; every other operand pair is finite×finite (never
/// NaN) or a genuine ±∞ product, so the substitution never masks a real value.
pub fn interval_mul(a: &Interval, b: &Interval) -> Interval {
    // Each corner product is rounded down for the lower endpoint and up for the
    // upper one (#1504); `0 * inf = NaN` maps to 0 as before (C-22).
    let nan0 = |p: f64| if p.is_nan() { 0.0 } else { p };
    let lo = nan0(mul_down(a.lo, b.lo))
        .min(nan0(mul_down(a.lo, b.hi)))
        .min(nan0(mul_down(a.hi, b.lo)))
        .min(nan0(mul_down(a.hi, b.hi)));
    let hi = nan0(mul_up(a.lo, b.lo))
        .max(nan0(mul_up(a.lo, b.hi)))
        .max(nan0(mul_up(a.hi, b.lo)))
        .max(nan0(mul_up(a.hi, b.hi)));
    Interval::new(lo, hi)
}

/// Whether any interval in `bounds` is empty by more than `tol`.
///
/// The single sanctioned way for a caller to conclude "this box is infeasible".
/// See [`Interval::is_empty_beyond`] for why the strict `lo > hi` form is not.
pub fn any_empty_beyond(bounds: &[Interval], tol: f64) -> bool {
    bounds.iter().any(|b| b.is_empty_beyond(tol))
}

/// Repair every sub-`tol` inversion in `bounds` in place; returns how many.
///
/// Pair this with [`any_empty_beyond`] at any site that acts on an emptiness
/// verdict: repair first so no inverted interval escapes to a consumer, then
/// test. A non-zero return is a numerical smell worth surfacing — it means some
/// pass produced a formally-empty interval that was pure floating-point noise —
/// so callers thread the count out rather than absorbing it silently.
pub fn repair_subtol_crossings(bounds: &mut [Interval], tol: f64) -> usize {
    bounds
        .iter_mut()
        .map(|b| usize::from(b.repair_if_subtol_inverted(tol)))
        .sum()
}

/// `[a,b] / [c,d]` with division-by-zero handling.
pub fn interval_div(a: &Interval, b: &Interval) -> Interval {
    if b.lo <= 0.0 && b.hi >= 0.0 {
        // Denominator contains zero — result is the entire real line.
        Interval::entire()
    } else {
        // Outward reciprocal, then an outward product (#1504).
        let inv_b = Interval::new(div_down(1.0, b.hi), div_up(1.0, b.lo));
        interval_mul(a, &inv_b)
    }
}

/// Is the #1990 extended product preimage on? `DISCOPT_FBBT_EXTENDED_MUL`,
/// **default ON** since its CLAUDE.md §5 panel (`docs/dev/performance-plan.md` §97);
/// `=0` restores the division-only rule byte-for-byte.
fn extended_mul_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_FBBT_EXTENDED_MUL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| !matches!(v.trim(), "0" | "false" | "False"))
            .unwrap_or(true)
    })
}

/// Bound magnitude at which [`extended_mul_preimage`] reads a cofactor side as
/// unbounded (Python's `_numeric.EFFECTIVE_INF`).
const EXTENDED_MUL_INF: f64 = 1e19;

/// Preimage of one factor of a product (#1990): every `a` in `cur` with
/// `a * b in t` for some `b in other`, as an interval hull, when `other`
/// contains zero.
///
/// `backward_propagate` divides `t / other` only when `other` excludes zero,
/// so `z = a * b` with `z >= 1` and `b in [0, 400]` taught it nothing about
/// `a`, although `a >= 1/400` follows (ex1252a: `x18 = 0.0025 * x9 * x3` at
/// `x18 = 1` never gave `x3 >= 1`, and every node LP bound stayed 0). When `t`
/// excludes zero, `b = 0` is impossible and the quotient is the extended
/// division `t / (other \ {0})`:
///
/// - `t.lo > 0`: `a <= t.lo / other.lo` (if `other.lo < 0`) or `a >= t.lo / other.hi` (if `other.hi > 0`);
/// - `t.hi < 0`: `a >= t.hi / other.lo` (if `other.lo < 0`) or `a <= t.hi / other.hi` (if `other.hi > 0`).
///
/// Each side is a ray; a factor straddling zero gives two rays, whose union is
/// intersected with `cur` before taking the hull. Returns `None` (no
/// tightening) when `t` contains zero, `other` is the point `0` (no `a` exists,
/// but concluding infeasibility is left to the forward pass), or the hull is
/// the whole of `cur`. Rays are rounded outward.
///
/// Sets `one_branch` if there are two rays and one of them misses `cur`.
fn extended_mul_preimage(
    t: &Interval,
    other: &Interval,
    cur: &Interval,
    one_branch: &mut bool,
) -> Option<Interval> {
    if !(t.lo > 0.0 || t.hi < 0.0) || !(other.lo < 0.0 || other.hi > 0.0) {
        return None;
    }
    // A cofactor side at or past the bound sentinel (a free Python column has
    // `ub = 9.999e19`; the LP layer's INF is 1e20) is unbounded: `t / +-inf` is
    // the ray's closed end 0, not `1 / 9.999e19 = 1.0001e-20`, which would cut
    // `a = 1e-25, b = 1e25` from `a * b == 1` (CLAUDE.md: test the bound, not a
    // quotient of it). 1e19 is Python's `_numeric.EFFECTIVE_INF`.
    let end = |num: f64, den: f64, up: bool| {
        if den.abs() >= EXTENDED_MUL_INF {
            0.0
        } else if up {
            div_up(num, den)
        } else {
            div_down(num, den)
        }
    };
    // The ray that a negative part of `other` maps to, and the one a positive
    // part maps to.
    let (neg_ray, pos_ray) = if t.lo > 0.0 {
        (
            (other.lo < 0.0).then(|| Interval::new(f64::NEG_INFINITY, end(t.lo, other.lo, true))),
            (other.hi > 0.0).then(|| Interval::new(end(t.lo, other.hi, false), f64::INFINITY)),
        )
    } else {
        (
            (other.lo < 0.0).then(|| Interval::new(end(t.hi, other.lo, false), f64::INFINITY)),
            (other.hi > 0.0).then(|| Interval::new(f64::NEG_INFINITY, end(t.hi, other.hi, true))),
        )
    };
    let mut hull: Option<Interval> = None;
    let mut missed = false;
    for ray in [neg_ray, pos_ray].into_iter().flatten() {
        let piece = ray.intersect(cur);
        if piece.lo > piece.hi || piece.lo.is_nan() || piece.hi.is_nan() {
            missed = true;
            continue;
        }
        hull = Some(match hull {
            None => piece,
            Some(h) => Interval::new(h.lo.min(piece.lo), h.hi.max(piece.hi)),
        });
    }
    // An empty hull would be an infeasibility proof; declining keeps this a
    // pure tightener and leaves that verdict to the forward pass.
    let h = hull?;
    if h.lo <= cur.lo && h.hi >= cur.hi {
        return None;
    }
    *one_branch |= missed;
    Some(h)
}

/// #1980: an upper bound on every `x >= 0` with `x^p <= y` (`p > 0` non-integer),
/// VERIFIED: the candidate root is stepped up until the forward power's own lower
/// enclosure (`lib_down(r^p)`, the bound [`interval_pow`] uses) reaches `y`, so the
/// true `r^p >= y` and monotonicity gives `x <= r`. `None` if it cannot be shown.
fn frac_root_up(y: f64, p: f64) -> Option<f64> {
    if y == f64::INFINITY {
        return Some(f64::INFINITY);
    }
    if !y.is_finite() || y < 0.0 || p.is_nan() || p <= 0.0 {
        return None;
    }
    if y == 0.0 {
        return Some(0.0);
    }
    let mut r = lib_up(y.powf(1.0 / p));
    for _ in 0..64 {
        if !r.is_finite() {
            return None;
        }
        if lib_down(r.powf(p)) >= y {
            return Some(r);
        }
        r = lib_up(r);
    }
    None
}

/// #1980: a lower bound on every `x >= 0` with `x^p >= y` (`p > 0` non-integer),
/// verified the same way from the other side (`lib_up(r^p) <= y`).
fn frac_root_down(y: f64, p: f64) -> Option<f64> {
    if p.is_nan() || p <= 0.0 || y.is_nan() {
        return None;
    }
    if y <= 0.0 {
        return Some(0.0);
    }
    if !y.is_finite() {
        return None;
    }
    let mut r = lib_down(y.powf(1.0 / p));
    for _ in 0..64 {
        if r <= 0.0 {
            return Some(0.0);
        }
        if lib_up(r.powf(p)) <= y {
            return Some(r);
        }
        r = lib_down(r);
    }
    None
}

/// How a floating-point exponent `e` is treated by the power enclosures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExponentKind {
    /// An exact integer that fits `i64` (`|e| < 2^62`).
    Int(i64),
    /// An exact integer too large for `i64`. Every double with `|e| >= 2^53`
    /// is an even integer, so these are all even. They used to go through
    /// `e.round() as i64`, which saturates: `2^63` became `i64::MAX` (an
    /// *odd* power), `1e19` failed the round-trip test and was treated as a
    /// fractional power (clamping the base to nonnegative), and
    /// `-(2^63)` overflowed `-n` and recursed until the stack blew.
    HugeEven,
    /// Not an integer (or not finite).
    NonInt,
}

/// Classify an exponent; the single integrality test for forward and backward pow.
pub fn classify_exponent(e: f64) -> ExponentKind {
    if !e.is_finite() || e != e.trunc() {
        return ExponentKind::NonInt;
    }
    if e.abs() < 4.611_686_018_427_388e18 {
        ExponentKind::Int(e as i64)
    } else {
        ExponentKind::HugeEven
    }
}

/// `[a,b]^e` for a huge even integer `e` (`|e| >= 2^62`): a function of `|x|`,
/// monotone in `|x|` (increasing for `e > 0`, decreasing for `e < 0`).
fn interval_pow_huge_even(base: &Interval, e: f64) -> Interval {
    let a = interval_abs(base);
    // `powf` is a libm call; widen outward and keep the nonnegative floor.
    let (small, large) = if e > 0.0 { (a.lo, a.hi) } else { (a.hi, a.lo) };
    Interval::new(lib_down(small.powf(e)).max(0.0), lib_up(large.powf(e)))
}

/// `[a,b]^n` for integer exponent.
pub fn interval_pow_int(base: &Interval, n: i64) -> Interval {
    if n == 0 {
        return Interval::point(1.0);
    }
    if n == 1 {
        return *base;
    }
    if n < 0 {
        // `unsigned_abs`, not `-n`: `-i64::MIN` overflows.
        let pos = interval_pow_uint(base, n.unsigned_abs());
        return interval_div(&Interval::point(1.0), &pos);
    }
    interval_pow_uint(base, n as u64)
}

/// `[a,b]^n` for an integer `n >= 2` (`n` of 0 and 1 are handled by the caller).
fn interval_pow_uint(base: &Interval, n: u64) -> Interval {
    if n == 0 {
        return Interval::point(1.0);
    }
    if n == 1 {
        return *base;
    }
    // Directed powers (#1504): `powi` is neither correctly rounded nor directed.
    if n.is_multiple_of(2) {
        // Even power: result is non-negative.
        if base.lo >= 0.0 {
            Interval::new(powi_down(base.lo, n), powi_up(base.hi, n))
        } else if base.hi <= 0.0 {
            Interval::new(powi_down(base.hi, n), powi_up(base.lo, n))
        } else {
            // Interval straddles zero.
            let max_val = powi_up(base.lo.abs().max(base.hi.abs()), n);
            Interval::new(0.0, max_val)
        }
    } else {
        // Odd power: monotone increasing.
        Interval::new(powi_down(base.lo, n), powi_up(base.hi, n))
    }
}

/// `[a,b]^[c,d]` for general power.
pub fn interval_pow(base: &Interval, exp: &Interval) -> Interval {
    // If exponent is a point and integer, use int version.
    // Exact only (#2191 class): an exponent interval `[2, 2 + 1e-13]` is not the
    // point 2, and `x^(3 + 1e-13)` is not `x^3` -- the integer enclosure can
    // exclude the true value (by ~1e7 at x = 1e8), and the integer rule also
    // drops the nonnegative-base domain a non-integer power has.
    if exp.hi == exp.lo {
        match classify_exponent(exp.lo) {
            ExponentKind::Int(n) => return interval_pow_int(base, n),
            ExponentKind::HugeEven => return interval_pow_huge_even(base, exp.lo),
            ExponentKind::NonInt => {}
        }
    }
    // A negative base with a non-point exponent that can take an integer value
    // (an integer variable exponent, `x**n` with `n` in {2, 3}): the power is
    // real there, with either sign. Clamping the base to `[0, 0]` gave
    // `x**n in [0, 0]` for `x in [-2, -1]` and declared `x**n >= 3` infeasible
    // although `(-2)**2 = 4`. Enclose by magnitude: `|x^k| = |x|^k`, so the
    // image lies in `[-U, U]` with `U` the sup of `|x|^[c,d]`.
    if base.lo < 0.0 && exp.hi != exp.lo {
        let has_int = exp.lo.is_finite() && exp.hi.is_finite() && exp.lo.ceil() <= exp.hi.floor();
        if !(exp.lo.is_finite() && exp.hi.is_finite()) || has_int {
            let a = interval_abs(base);
            let mag = interval_pow(&a, exp);
            if !mag.hi.is_finite() || mag.is_formally_inverted() {
                return Interval::entire();
            }
            return Interval::new(-mag.hi, mag.hi);
        }
    }
    // General case: base must be non-negative for real-valued power.
    // Formal inversion (#907): this clamps the base to its non-negative part and
    // asks whether anything survived. Returning `entire()` is the maximally
    // conservative answer, so either verdict is sound; no infeasibility is
    // concluded.
    let b = Interval::new(base.lo.max(0.0), base.hi.max(0.0));
    if b.is_formally_inverted() || b.hi < 0.0 {
        return Interval::entire();
    }
    let vals = [
        b.lo.powf(exp.lo),
        b.lo.powf(exp.hi),
        b.hi.powf(exp.lo),
        b.hi.powf(exp.hi),
    ];
    let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // `powf` is a libm call: widen outward, but never below the true range floor 0. Only a
    // positive power of 0 is 0 exactly; another 0 is an underflow.
    let up = match b.hi == 0.0 && exp.lo > 0.0 {
        true => 0.0,
        false => lib_up(hi),
    };
    Interval::new(lib_down(lo).max(0.0), up)
}

/// `neg([a,b]) = [-b, -a]`
pub fn interval_neg(a: &Interval) -> Interval {
    Interval::new(-a.hi, -a.lo)
}

/// `abs([a,b])`
pub fn interval_abs(a: &Interval) -> Interval {
    if a.lo >= 0.0 {
        *a
    } else if a.hi <= 0.0 {
        Interval::new(-a.hi, -a.lo)
    } else {
        Interval::new(0.0, a.lo.abs().max(a.hi.abs()))
    }
}

/// `exp([a,b]) = [exp(a), exp(b)]`
pub fn interval_exp(a: &Interval) -> Interval {
    Interval::new(exp_down(a.lo), exp_up(a.hi))
}

/// `exp(x)` rounded outward-down; exact at `x == 0` (#1504).
fn exp_down(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        lib_down(x.exp()).max(0.0)
    }
}

/// `exp(x)` rounded outward-up; exact at `x == 0` (#1504).
fn exp_up(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        lib_up(x.exp())
    }
}

/// `ln(x)` rounded outward-down; exact at `x == 1` (#1504).
fn ln_down(x: f64) -> f64 {
    if x == 1.0 {
        0.0
    } else {
        lib_down(x.ln())
    }
}

/// `ln(x)` rounded outward-up; exact at `x == 1` (#1504).
fn ln_up(x: f64) -> f64 {
    if x == 1.0 {
        0.0
    } else {
        lib_up(x.ln())
    }
}

/// `log([a,b]) = [log(a), log(b)]`, with `log(a) = -inf` for `a <= 0`.
pub fn interval_log(a: &Interval) -> Interval {
    if a.hi <= 0.0 {
        return Interval::empty();
    }
    // A nonpositive lower end reaches the pole: the image is unbounded below.
    // It used to be clamped to `f64::MIN_POSITIVE`, which gave a finite floor
    // (`ln(2.2e-308) = -708.4`) to a box containing 0 *and* to a box of
    // subnormals (`ln(1e-320) = -736.8`); a model needing `log(x) <= -709`
    // was declared infeasible. A positive subnormal has a finite logarithm.
    let lo = if a.lo <= 0.0 {
        f64::NEG_INFINITY
    } else {
        ln_down(a.lo)
    };
    Interval::new(lo, ln_up(a.hi))
}

/// `log2([a,b])`
pub fn interval_log2(a: &Interval) -> Interval {
    if a.hi <= 0.0 {
        return Interval::empty();
    }
    // A nonpositive lower end reaches the pole: the image is unbounded below.
    // It used to be clamped to `f64::MIN_POSITIVE`, which gave a finite floor
    // (`ln(2.2e-308) = -708.4`) to a box containing 0 *and* to a box of
    // subnormals (`ln(1e-320) = -736.8`); a model needing `log(x) <= -709`
    // was declared infeasible. A positive subnormal has a finite logarithm.
    let lo = if a.lo <= 0.0 {
        f64::NEG_INFINITY
    } else {
        lib_down_exact0(a.lo.log2())
    };
    Interval::new(lo, lib_up_exact0(a.hi.log2()))
}

/// `log10([a,b])`
pub fn interval_log10(a: &Interval) -> Interval {
    if a.hi <= 0.0 {
        return Interval::empty();
    }
    // A nonpositive lower end reaches the pole: the image is unbounded below.
    // It used to be clamped to `f64::MIN_POSITIVE`, which gave a finite floor
    // (`ln(2.2e-308) = -708.4`) to a box containing 0 *and* to a box of
    // subnormals (`ln(1e-320) = -736.8`); a model needing `log(x) <= -709`
    // was declared infeasible. A positive subnormal has a finite logarithm.
    let lo = if a.lo <= 0.0 {
        f64::NEG_INFINITY
    } else {
        lib_down_exact0(a.lo.log10())
    };
    Interval::new(lo, lib_up_exact0(a.hi.log10()))
}

/// `sqrt([a,b]) = [sqrt(max(a,0)), sqrt(b)]`
pub fn interval_sqrt(a: &Interval) -> Interval {
    if a.hi < 0.0 {
        return Interval::empty();
    }
    Interval::new(sqrt_down(a.lo.max(0.0)), sqrt_up(a.hi))
}

/// `sin([a,b])` with periodicity handling.
pub fn interval_sin(a: &Interval) -> Interval {
    if a.lo == 0.0 && a.hi == 0.0 {
        return Interval::point(0.0);
    }
    if a.width() >= 2.0 * PI {
        return Interval::new(-1.0, 1.0);
    }
    // Normalize to [0, 2*PI) range.
    let lo_norm = a.lo.rem_euclid(2.0 * PI);
    let hi_norm = lo_norm + (a.hi - a.lo);

    let lo_sin = a.lo.sin();
    let hi_sin = a.hi.sin();
    let mut min_val = lo_sin.min(hi_sin);
    let mut max_val = lo_sin.max(hi_sin);

    // Check if interval contains a maximum (pi/2 + 2*k*pi).
    let peak = PI / 2.0;
    if contains_angle(lo_norm, hi_norm, peak) {
        max_val = 1.0;
    }
    // Check if interval contains a minimum (3*pi/2 + 2*k*pi).
    let trough = 3.0 * PI / 2.0;
    if contains_angle(lo_norm, hi_norm, trough) {
        min_val = -1.0;
    }

    // Outward (#1504): the extremum test reduces by a rounded `2*pi`, whose error
    // is absolute at the argument's magnitude, so widen by that and clamp to the
    // true range [-1, 1] (clamping is sound: sin never leaves it).
    let scale = 1.0 + a.lo.abs().max(a.hi.abs());
    Interval::new(
        abs_down(min_val, scale).max(-1.0),
        abs_up(max_val, scale).min(1.0),
    )
}

/// `cos([a,b])` with periodicity handling.
pub fn interval_cos(a: &Interval) -> Interval {
    // cos(x) = sin(x + pi/2). The shift is rounded outward so the shifted interval
    // still contains every true `x + pi/2`; `interval_sin` then widens by the
    // absolute error of the shifted argument's magnitude.
    interval_sin(&Interval::new(
        abs_down(a.lo + PI / 2.0, a.lo),
        abs_up(a.hi + PI / 2.0, a.hi),
    ))
}

/// The `tan` branch `k` whose open interval `((k-1/2)pi, (k+1/2)pi)` provably
/// contains `[a.lo, a.hi]`, or `None` when that cannot be certified.
///
/// Both adjacent poles are enclosed (the double `PI` is not `pi`, and the product
/// rounds), and the box must lie strictly between the enclosures. Choosing the
/// branch by `round(x / PI)` per endpoint is not enough (#1908): the double
/// `pi/2` lies just *below* the real pole, on branch 0, yet `(pi/2) / PI` is
/// exactly `0.5` and rounds to branch 1, so `[pi/2, 2]` -- which straddles the
/// pole -- was treated as one branch and given the inverted image
/// `[1.6e16, -2.19]`.
fn tan_branch(a: &Interval) -> Option<f64> {
    if !(a.lo.is_finite() && a.hi.is_finite()) || a.lo > a.hi {
        return None;
    }
    let k = ((0.5 * a.lo + 0.5 * a.hi) / PI).round();
    // `k -/+ 0.5` is exact for any `|k| < 2^52`; the product's error, plus that
    // of `PI` itself, is under one ulp, well inside `lib_*`'s margin.
    let left_pole_hi = lib_up((k - 0.5) * PI);
    let right_pole_lo = lib_down((k + 0.5) * PI);
    (a.lo > left_pole_hi && a.hi < right_pole_lo).then_some(k)
}

/// `tan([a,b])` with branch handling.
///
/// `tan` is increasing and continuous on each branch `((k-1/2)pi, (k+1/2)pi)`
/// with vertical asymptotes at `(k+1/2)pi`. When `[a,b]` provably lies within a
/// single branch ([`tan_branch`]), `tan` is monotone, so the image is
/// `[tan(a), tan(b)]`. Otherwise the image is unbounded and we return `entire`.
pub fn interval_tan(a: &Interval) -> Interval {
    if tan_branch(a).is_some() {
        Interval::new(lib_down_exact0(a.lo.tan()), lib_up_exact0(a.hi.tan()))
    } else {
        Interval::entire()
    }
}

/// Check if the angle `target` (mod 2*pi) is in [lo_norm, hi_norm].
fn contains_angle(lo_norm: f64, hi_norm: f64, target: f64) -> bool {
    // Check if any 2*k*pi + target falls in [lo_norm, hi_norm].
    let mut t = target;
    while t < lo_norm {
        t += 2.0 * PI;
    }
    t <= hi_norm
}

// ─────────────────────────────────────────────────────────────
// Forward propagation
// ─────────────────────────────────────────────────────────────

/// Push the direct children of `id` onto `out`.
fn push_children(arena: &ExprArena, id: ExprId, out: &mut Vec<ExprId>) {
    match arena.get(id) {
        ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
            out.push(*left);
            out.push(*right);
        }
        ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => out.push(*operand),
        ExprNode::FunctionCall { args, .. } => out.extend(args.iter().copied()),
        ExprNode::Index { base, .. } => out.push(*base),
        ExprNode::SumOver { terms } => out.extend(terms.iter().copied()),
        ExprNode::Variable { .. }
        | ExprNode::Constant(_)
        | ExprNode::ConstantArray(_, _)
        | ExprNode::Parameter { .. } => {}
    }
}

/// Reusable buffers for [`forward_propagate_into`], allocated once per FBBT
/// pass instead of once per constraint.
///
/// This type exists because forward propagation used to evaluate **every node
/// in the arena** for **every constraint**, making one FBBT sweep
/// `O(n_constraints x arena_len)` rather than `O(sum of constraint sizes)`.
/// On a set-covering model with ~900 rows that is ~1e8 interval evaluations
/// per sweep, which is why root probing — five sweeps per probe, two probes
/// per binary — consumed its entire time budget and tightened nothing
/// (measured: probing 60,362 ms, 27,900 work units, 0 bounds tightened).
///
/// The `seen`/`epoch` stamp is what keeps the per-call cost proportional to
/// the subtree: clearing an `O(arena_len)` visited array per constraint would
/// re-introduce the same quadratic, just with a cheaper constant.
#[derive(Debug, Default)]
pub struct FwdScratch {
    bounds: Vec<Interval>,
    seen: Vec<u32>,
    epoch: u32,
    stack: Vec<ExprId>,
    order: Vec<usize>,
}

impl FwdScratch {
    /// An empty scratch buffer; it sizes itself on first use.
    pub fn new() -> Self {
        Self::default()
    }

    /// What the last propagation left, one interval per node of the arena.
    pub fn bounds(&self) -> &[Interval] {
        &self.bounds
    }

    /// Prepare for a propagation over an arena of `n` nodes.
    fn begin(&mut self, n: usize) {
        if self.bounds.len() != n {
            self.bounds = vec![Interval::entire(); n];
            self.seen = vec![0u32; n];
            self.epoch = 0;
        }
        self.epoch = match self.epoch.checked_add(1) {
            Some(e) => e,
            None => {
                // Wrapped. A stale stamp could alias the new epoch and make a
                // node look already-evaluated, so clear before reusing 1.
                self.seen.iter_mut().for_each(|s| *s = 0);
                1
            }
        };
    }

    /// Fill `out` with the variables of the last expression propagated through this
    /// buffer, each once, paired with its interval in `var_bounds`.
    fn snapshot_row_vars(
        &self,
        arena: &ExprArena,
        var_bounds: &[Interval],
        out: &mut Vec<(usize, Interval)>,
    ) {
        out.clear();
        for &i in &self.order {
            if let ExprNode::Variable { index, .. } = arena.get(ExprId(i)) {
                if let Some(b) = var_bounds.get(*index) {
                    out.push((*index, *b));
                }
            }
        }
        out.sort_unstable_by_key(|e| e.0);
        out.dedup_by_key(|e| e.0);
    }
}

/// Forward-propagate interval bounds over the subtree rooted at `id`, reusing
/// `scratch`.
///
/// Returns the whole node-bounds slice, but **only the slots reachable from
/// `id` are written by this call**; every other slot holds whatever the
/// previous call left there. That is sound for the one thing these bounds are
/// used for — [`backward_propagate`] descends from the same `id`, so it reads
/// only that subtree — and it is the difference between `O(arena_len)` and
/// `O(subtree)` per constraint.
///
/// **Do not read a slot outside the subtree of `id`.** If you need bounds for
/// two unrelated expressions, propagate twice; forward propagation is a pure
/// function of `var_bounds`, so the second call cannot disagree with the
/// first. (`polynomial.rs` did read across subtrees, relying on the old
/// whole-arena behaviour, and now calls twice.)
pub fn forward_propagate_into<'a>(
    arena: &ExprArena,
    id: ExprId,
    var_bounds: &[Interval],
    scratch: &'a mut FwdScratch,
) -> &'a [Interval] {
    // Collect the reachable node set. The arena appends children before
    // parents, so ascending index order over that set is a valid topological
    // order — the same order the whole-arena walk used.
    collect_reachable(arena, id, scratch);

    // A reduction (`Sum`, single-argument `Prod`) needs to know how many elements
    // it folds; nothing else does, so the shape pass is paid only by arenas that
    // contain one (#1364, and #1582 for `Prod`).
    let reduce_counts = if scratch
        .order
        .iter()
        .any(|i| is_counted_reduction(arena, ExprId(*i)))
    {
        sum_reduce_counts(arena)
    } else {
        Vec::new()
    };
    eval_collected(arena, var_bounds, scratch, &reduce_counts)
}

/// [`forward_propagate_into`] with the reduction-count table supplied by the
/// caller (from [`reduce_count_table`] on the same arena) instead of rebuilt on
/// every call.
///
/// The table is a function of the arena alone, and a loop that propagates every
/// constraint of one model rebuilt it once per constraint per sweep: on
/// MINLPLib elec200 (an arena with a `Sum`) one FBBT sweep over its 200 rows took
/// 11.5 s, nearly all of it in that rebuild, and the deadline poll between rows
/// could not interrupt a single rebuild (#2469). Only the entries of counted
/// reductions reachable from `id` are read, so passing the whole-arena table
/// gives exactly the result of [`forward_propagate_into`].
pub fn forward_propagate_counted<'a>(
    arena: &ExprArena,
    id: ExprId,
    var_bounds: &[Interval],
    scratch: &'a mut FwdScratch,
    reduce_counts: &[Option<usize>],
) -> &'a [Interval] {
    collect_reachable(arena, id, scratch);
    eval_collected(arena, var_bounds, scratch, reduce_counts)
}

/// Collect the nodes reachable from `id` into `scratch.order`, in topological
/// (ascending index) order.
fn collect_reachable(arena: &ExprArena, id: ExprId, scratch: &mut FwdScratch) {
    scratch.begin(arena.len());
    scratch.order.clear();
    scratch.stack.clear();
    scratch.stack.push(id);
    while let Some(nid) = scratch.stack.pop() {
        let i = nid.0;
        if scratch.seen[i] == scratch.epoch {
            continue;
        }
        scratch.seen[i] = scratch.epoch;
        scratch.order.push(i);
        push_children(arena, nid, &mut scratch.stack);
    }
    scratch.order.sort_unstable();
}

thread_local! {
    static VISITED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// How many nodes of expressions propagation has evaluated on this thread. The difference of
/// two readings is the work in between, the same on every machine (as
/// [`crate::work::lu_tally`]).
pub fn nodes_visited() -> u64 {
    VISITED.get()
}

/// Evaluate the nodes collected in `scratch.order` bottom-up.
fn eval_collected<'a>(
    arena: &ExprArena,
    var_bounds: &[Interval],
    scratch: &'a mut FwdScratch,
    counts: &[Option<usize>],
) -> &'a [Interval] {
    VISITED.set(VISITED.get().wrapping_add(scratch.order.len() as u64));
    for k in 0..scratch.order.len() {
        let i = scratch.order[k];
        let v = eval_node_interval(arena, ExprId(i), var_bounds, &scratch.bounds, counts);
        scratch.bounds[i] = v;
    }
    &scratch.bounds
}

/// Forward-propagate interval bounds from leaves to root.
///
/// Returns a vector of intervals, one per arena node. Nodes outside the
/// subtree rooted at `id` are left at [`Interval::entire`] — see
/// [`forward_propagate_into`], which this wraps, for why that is sound and
/// for the one call site that had to change.
pub fn forward_propagate(arena: &ExprArena, id: ExprId, var_bounds: &[Interval]) -> Vec<Interval> {
    let mut scratch = FwdScratch::new();
    forward_propagate_into(arena, id, var_bounds, &mut scratch);
    scratch.bounds
}

/// The reduction-count table for `arena`, built once: [`sum_reduce_counts`] when
/// the arena holds any counted reduction, else empty.
///
/// This is the table [`forward_propagate_into`] and [`backward_propagate`] each
/// rebuilt on every call (#2469). Forward reads only the entries of counted
/// reductions it reaches; backward reads only `Sum` entries. The table depends on
/// the arena alone, so a caller that propagates many roots of one arena builds it
/// once and passes it to [`forward_propagate_counted`] and
/// [`backward_propagate_counted`], with results identical to the uncounted calls.
pub fn reduce_count_table(arena: &ExprArena) -> Vec<Option<usize>> {
    if (0..arena.len()).any(|i| is_counted_reduction(arena, ExprId(i))) {
        sum_reduce_counts(arena)
    } else {
        Vec::new()
    }
}

/// How many elements each `Sum` node folds, or `None` where it cannot be said.
///
/// `eval_node_interval` carries ONE scalar `Interval` per node, holding the hull
/// over an array node's elements. The enclosure of a reduction is therefore
/// `[n*lo, n*hi]`, and `n` is the only missing piece -- hence this table. Shapes
/// come from `expand::shapes_of`, the single definition of shape inference for
/// this arena; a shape error (a model this arena cannot shape) leaves every entry
/// `None`, which the `Sum` rule reads as "abstain".
///
/// Indexed by node id; nodes that are not a counted reduction (see
/// [`is_counted_reduction`]) are `None` and never read.
///
/// A single-argument `Prod` is the other reduction this table serves: it is the
/// product of ALL of its argument's elements (`expr.rs::reduction_values`), so its
/// enclosure is the `n`-fold independent product of the argument's hull -- not
/// the hull itself, which is what the forward rule returned before #1582.
fn sum_reduce_counts(arena: &ExprArena) -> Vec<Option<usize>> {
    #[cfg(test)]
    REDUCE_TABLE_BUILDS.with(|c| c.set(c.get() + 1));
    let n = arena.len();
    let mut out = vec![None; n];

    // `shapes_of` is all-or-nothing: one node it cannot shape fails the whole
    // arena. That happened on ordinary models while the PyO3 converter collapsed a
    // 1x1 constant array to a scalar `Constant` (`sum(C * x, axis=1)` had an operand
    // of rank 1 and the axis out of range), and letting it disable the rule for every
    // reduction in the arena cost the `discopt.ml` full-space models their
    // certificate (measured: a pinned 1-1-1 sigmoid net went from `optimal` to
    // `feasible`, 55 nodes). So the shape table is an
    // optimization, and `single_element_fold` below is the fallback that does
    // not need it.
    let shapes = crate::expand::shapes_of(arena).ok();

    for (i, slot) in out.iter_mut().enumerate() {
        if let ExprNode::FunctionCall {
            func: MathFunc::Prod,
            args,
        } = arena.get(ExprId(i))
        {
            if args.len() == 1 {
                // Full reduction over every element of the one argument.
                let from_shapes = shapes
                    .as_ref()
                    .map(|sh| sh[args[0].0].iter().product::<usize>());
                *slot = from_shapes.or_else(|| single_element_fold(arena, args[0]));
            }
            continue;
        }
        let ExprNode::Sum { operand, axis } = arena.get(ExprId(i)) else {
            continue;
        };
        let from_shapes = shapes.as_ref().and_then(|sh| {
            let shape = &sh[operand.0];
            match axis {
                // Full reduction: every element folds into one scalar.
                None => Some(shape.iter().product::<usize>().max(1)),
                // Axis reduction: each output element folds that axis's length.
                // An out-of-range axis means this arena lost a length-1
                // dimension; `single_element_fold` answers that case exactly, and
                // guessing a count here would not be sound (over-counting
                // RAISES the lower bound of `[n*lo, n*hi]` when `lo > 0`).
                Some(ax) => shape.get(*ax).copied(),
            }
        });
        *slot = from_shapes.or_else(|| single_element_fold(arena, *operand));
    }
    out
}

/// Whether `id` is a reduction whose interval rule reads a fold count from
/// [`sum_reduce_counts`]: a `Sum`, or a single-argument `Prod`.
fn is_counted_reduction(arena: &ExprArena, id: ExprId) -> bool {
    match arena.get(id) {
        ExprNode::Sum { .. } => true,
        ExprNode::FunctionCall {
            func: MathFunc::Prod,
            args,
        } => args.len() == 1,
        _ => false,
    }
}

/// Sound enclosure of the product of `n` elements, each enclosed by `a`.
///
/// The elements vary independently inside the hull, so the product ranges over
/// the `n`-fold *independent* interval product `a * a * ... * a` -- not `a^n`
/// (which would claim `x0*x1 >= 0` for `x in [-1, 2]^2`), and not `a` itself.
/// Returning `a` is what this code did before #1582, and it is narrow, not
/// conservative: on `p == prod(x)` with `x0, x1 in [1, 2]`, `x2 in [-1, -0.5]`
/// the block hull is `[-1, 2]` and the rule gave `p in [-1, 2]`, while the true
/// range is `[-4, -0.5]` -- an invalid FBBT tightening that cut feasible points.
///
/// Independent interval multiplication is associative (it is the exact set
/// product up to outward rounding), so square-and-multiply evaluates the n-fold
/// product in `O(log n)` multiplications. `None` (unknown fold count) abstains.
fn interval_prod_of(a: Interval, n: Option<usize>) -> Interval {
    match n {
        // The empty product is 1 (`expr.rs` folds `.product()` over no values).
        Some(0) => Interval::point(1.0),
        Some(1) => a,
        None => Interval::entire(),
        Some(mut k) => {
            let mut acc: Option<Interval> = None;
            let mut base = a;
            while k > 0 {
                if k & 1 == 1 {
                    acc = Some(match acc {
                        None => base,
                        Some(r) => interval_mul(&r, &base),
                    });
                }
                k >>= 1;
                if k > 0 {
                    base = interval_mul(&base, &base);
                }
            }
            let r = acc.expect("k >= 2 sets at least one bit");
            if r.lo.is_nan() || r.hi.is_nan() {
                Interval::entire()
            } else {
                r
            }
        }
    }
}

/// `Some(1)` when `id` provably stands for exactly one scalar element.
///
/// A structural walk that needs no shape table: a constant, a size-1 variable or
/// parameter, a full reduction, and any element-wise combination of those are
/// single elements, because broadcasting single elements yields a single element.
/// Anything else answers `None` -- the caller then abstains, which is sound.
/// A wrong `Some(1)` would not be, so every arm here is a case where the node
/// cannot stand for more than one value.
fn single_element_fold(arena: &ExprArena, id: ExprId) -> Option<usize> {
    let single = match arena.get(id) {
        ExprNode::Constant(_) => true,
        ExprNode::ConstantArray(data, _) => data.len() == 1,
        ExprNode::Variable { size, .. } => *size == 1,
        ExprNode::Parameter { shape, .. } => shape.iter().product::<usize>() == 1,
        // A full reduction is one scalar whatever it reduced.
        ExprNode::Sum { axis: None, .. } => true,
        ExprNode::SumOver { terms } => terms
            .iter()
            .all(|t| single_element_fold(arena, *t).is_some()),
        ExprNode::BinaryOp { left, right, .. } => {
            single_element_fold(arena, *left).is_some()
                && single_element_fold(arena, *right).is_some()
        }
        ExprNode::UnaryOp { operand, .. } => single_element_fold(arena, *operand).is_some(),
        ExprNode::FunctionCall { args, .. } => args
            .iter()
            .all(|a| single_element_fold(arena, *a).is_some()),
        _ => false,
    };
    single.then_some(1)
}

/// Sound preimage for one element of a reduction whose sum lies in `sum_bound`.
///
/// Every element of the operand lies in its hull `[lo, hi]`, so
/// `e_i = S - sum_{j != i} e_j` lies in `[L - (n-1)*hi, U - (n-1)*lo]`. `None`
/// means "cannot say" -- an unknown fold count, or an arithmetic that went
/// non-finite -- and the caller then declines to tighten, which is always sound.
fn sum_backward_preimage(
    sum_bound: Interval,
    hull: Interval,
    n: Option<usize>,
) -> Option<Interval> {
    let k = n?;
    if k <= 1 {
        // A one-element fold IS the element: the sum's interval transfers exactly.
        return Some(sum_bound);
    }
    let km1 = (k - 1) as f64;
    // Outward (#1504): the subtraction is where cancellation happens.
    let lo = sub_down(sum_bound.lo, mul_up(km1, hull.hi));
    let hi = sub_up(sum_bound.hi, mul_down(km1, hull.lo));
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return None;
    }
    Some(Interval::new(lo, hi))
}

/// Sound enclosure of a reduction that folds `n` elements, each enclosed by `a`.
///
/// Every element lies in `[a.lo, a.hi]`, so their sum lies in `[n*a.lo, n*a.hi]`.
/// Returning `a` itself -- which this code did until #1364 -- is NOT conservative:
/// it is narrow, an enclosure that does not contain the value. On
/// `out == sum(C * z, axis=1)` with `C = [[-1, -1]]` and `z in [0, 4]^2` it gave
/// `out >= -4` where the true floor is `-8`, an invalid FBBT tightening that cut
/// the optimum out of the box and let the tree certify a false optimum. The
/// Python-side evaluator had the same defect and fixed it in #1158; this is the
/// Rust half.
fn interval_sum_of(a: Interval, n: Option<usize>) -> Interval {
    match n {
        Some(0) => Interval::point(0.0),
        Some(1) => a,
        // `n` unknown: the hull says nothing about how many terms are folded, so
        // abstain rather than guess. Loose is sound; narrow is not.
        None => Interval::entire(),
        Some(k) => {
            let k = k as f64;
            let lo = mul_down(a.lo, k);
            let hi = mul_up(a.hi, k);
            if lo.is_nan() || hi.is_nan() {
                Interval::entire()
            } else {
                Interval::new(lo, hi)
            }
        }
    }
}

/// Compute the interval for a single node given its children's intervals.
fn eval_node_interval(
    arena: &ExprArena,
    id: ExprId,
    var_bounds: &[Interval],
    node_bounds: &[Interval],
    reduce_counts: &[Option<usize>],
) -> Interval {
    match arena.get(id) {
        ExprNode::Constant(v) => Interval::point(*v),
        ExprNode::ConstantArray(data, _) => {
            if data.len() == 1 {
                Interval::point(data[0])
            } else {
                // For arrays, compute the range of all elements.
                Interval::hull(data, data)
            }
        }
        ExprNode::Variable { index, size, .. } => {
            if *size == 1 {
                var_bounds[*index]
            } else {
                // Array variable — union of all element bounds.
                // Typically each element is accessed via Index nodes.
                var_bounds[*index]
            }
        }
        ExprNode::Parameter { value, .. } => {
            if value.len() == 1 {
                Interval::point(value[0])
            } else {
                Interval::hull(value, value)
            }
        }
        ExprNode::BinaryOp { op, left, right } => {
            let l = node_bounds[left.0];
            let r = node_bounds[right.0];
            match op {
                BinOp::Add => interval_add(&l, &r),
                BinOp::Sub => interval_sub(&l, &r),
                BinOp::Mul if square_mul_enabled() && same_scalar_operand(arena, *left, *right) => {
                    interval_pow(&l, &Interval::point(2.0))
                }
                BinOp::Mul => {
                    let generic = interval_mul(&l, &r);
                    if let Some(own) = scaled_entropy_image(arena, *left, *right, node_bounds) {
                        return own.intersect(&generic);
                    }
                    match signed_square_enabled()
                        .then(|| signed_square_match(arena, *left, *right))
                        .flatten()
                    {
                        // #2595: `c * x * |x|`, exact; intersected with the product
                        // rule, so it can only narrow.
                        Some((x, c)) => interval_mul(
                            &signed_square_image(&node_bounds[x.0]),
                            &Interval::point(c),
                        )
                        .intersect(&generic),
                        None => generic,
                    }
                }
                BinOp::Div => interval_div(&l, &r),
                BinOp::Pow => interval_pow(&l, &r),
            }
        }
        ExprNode::UnaryOp { op, operand } => {
            let a = node_bounds[operand.0];
            match op {
                UnOp::Neg => interval_neg(&a),
                UnOp::Abs => interval_abs(&a),
            }
        }
        ExprNode::FunctionCall { func, args } => {
            if args.is_empty() {
                return Interval::entire();
            }
            let a0 = node_bounds[args[0].0];
            match func {
                MathFunc::Exp => interval_exp(&a0),
                MathFunc::Log => interval_log(&a0),
                MathFunc::Log2 => interval_log2(&a0),
                MathFunc::Log10 => interval_log10(&a0),
                MathFunc::Sqrt => interval_sqrt(&a0),
                MathFunc::Sin => interval_sin(&a0),
                MathFunc::Cos => interval_cos(&a0),
                MathFunc::Tan => interval_tan(&a0),
                MathFunc::Atan => {
                    // atan is monotonically increasing, range (-pi/2, pi/2)
                    Interval::new(lib_down_exact0(a0.lo.atan()), lib_up_exact0(a0.hi.atan()))
                }
                MathFunc::Sinh => {
                    // sinh is monotonically increasing
                    Interval::new(lib_down_exact0(a0.lo.sinh()), lib_up_exact0(a0.hi.sinh()))
                }
                MathFunc::Cosh => {
                    // cosh is convex, minimum at 0
                    // (cosh >= 1 always, so the lower endpoint clamps at 1.)
                    if a0.lo >= 0.0 {
                        Interval::new(lib_down(a0.lo.cosh()).max(1.0), lib_up(a0.hi.cosh()))
                    } else if a0.hi <= 0.0 {
                        Interval::new(lib_down(a0.hi.cosh()).max(1.0), lib_up(a0.lo.cosh()))
                    } else {
                        Interval::new(1.0, lib_up(a0.lo.cosh().max(a0.hi.cosh())))
                    }
                }
                MathFunc::Asin => {
                    // asin defined on [-1, 1], monotonically increasing
                    let lo = a0.lo.max(-1.0).asin();
                    let hi = a0.hi.min(1.0).asin();
                    Interval::new(lib_down_exact0(lo), lib_up_exact0(hi))
                }
                MathFunc::Acos => {
                    // acos defined on [-1, 1], monotonically decreasing
                    let lo = a0.hi.min(1.0).acos();
                    let hi = a0.lo.max(-1.0).acos();
                    Interval::new(lib_down_exact0(lo).max(0.0), lib_up_exact0(hi))
                }
                MathFunc::Tanh => {
                    // tanh is monotonically increasing, range (-1, 1)
                    Interval::new(
                        lib_down_exact0(a0.lo.tanh()).max(-1.0),
                        lib_up_exact0(a0.hi.tanh()).min(1.0),
                    )
                }
                MathFunc::Asinh => {
                    // asinh is monotonically increasing on all of R
                    Interval::new(lib_down_exact0(a0.lo.asinh()), lib_up_exact0(a0.hi.asinh()))
                }
                MathFunc::Acosh => {
                    // acosh defined on [1, inf), monotonically increasing. `libm::acosh`, not
                    // `f64::acosh`: std (measured on Rust 1.92) cancels near 1, far outside
                    // the `lib_down`/`lib_up` margin (`tests/libm_ulps.rs`).
                    let lo = libm::acosh(a0.lo.max(1.0));
                    let hi = libm::acosh(a0.hi.max(1.0));
                    Interval::new(lib_down_exact0(lo).max(0.0), lib_up_exact0(hi))
                }
                MathFunc::Atanh => {
                    // atanh is defined on (-1, 1), increasing, and unbounded at
                    // both ends. An endpoint at or past a domain limit maps to
                    // that side's infinity; an interior one is evaluated exactly
                    // and rounded outward. (Clamping to `1 - 1e-12` capped the
                    // image at atanh(1 - 1e-12) ~ 14.2 and declared feasible
                    // models with x in (1 - 1e-12, 1) infeasible, #1908.) An
                    // argument wholly outside the domain gets `entire`: sound,
                    // and it concludes nothing. `libm::atanh`, not `f64::atanh`:
                    // std computes `0.5 * ln_1p(2x / (1 - x))`, which cancels
                    // near -1 (`atanh(-1 + 1e-13)` came out -15.31267 against
                    // the true -15.31322, 1.85e-2 relative at the last double),
                    // far past any ulp widening.
                    if a0.hi <= -1.0 || a0.lo >= 1.0 {
                        Interval::entire()
                    } else {
                        let lo = if a0.lo <= -1.0 {
                            f64::NEG_INFINITY
                        } else {
                            lib_down_exact0(libm::atanh(a0.lo))
                        };
                        let hi = if a0.hi >= 1.0 {
                            f64::INFINITY
                        } else {
                            lib_up_exact0(libm::atanh(a0.hi))
                        };
                        Interval::new(lo, hi)
                    }
                }
                MathFunc::Erf => {
                    // erf is monotonically increasing, range (-1, 1)
                    Interval::new(
                        lib_down_exact0(libm::erf(a0.lo)).max(-1.0),
                        lib_up_exact0(libm::erf(a0.hi)).min(1.0),
                    )
                }
                MathFunc::Custom(op) => {
                    let (lo, hi) = op.range((a0.lo, a0.hi));
                    Interval::new(lo, hi)
                }
                MathFunc::Log1p => {
                    // log1p(x) = ln(1 + x), defined on (-1, inf), increasing.
                    let lo = (a0.lo.max(-1.0)).ln_1p();
                    let hi = (a0.hi.max(-1.0)).ln_1p();
                    Interval::new(lib_down_exact0(lo), lib_up_exact0(hi))
                }
                MathFunc::Expm1 => {
                    // expm1 is monotonically increasing, range (-1, inf).
                    Interval::new(
                        lib_down_exact0(a0.lo.exp_m1()).max(-1.0),
                        lib_up_exact0(a0.hi.exp_m1()),
                    )
                }
                MathFunc::Sigmoid => {
                    // sigmoid is monotonically increasing, range (0, 1)
                    // `0.5 + 0.5*tanh` cancels for very negative x, so its error
                    // is absolute (scale 1), not relative.
                    let sig = |x: f64| 0.5 + 0.5 * (0.5 * x).tanh();
                    Interval::new(
                        abs_down(sig(a0.lo), 1.0).max(0.0),
                        abs_up(sig(a0.hi), 1.0).min(1.0),
                    )
                }
                MathFunc::Softplus => {
                    // softplus is monotonically increasing, range (0, inf)
                    let sp = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
                    Interval::new(lib_down(sp(a0.lo)).max(0.0), lib_up(sp(a0.hi)))
                }
                MathFunc::NormCdf => {
                    let (lo, hi) = Elementary::NormCdf.range(a0.lo, a0.hi);
                    Interval::new(lo, hi)
                }
                MathFunc::LogNormCdf => {
                    let (lo, hi) = Elementary::LogNormCdf.range(a0.lo, a0.hi);
                    Interval::new(lo, hi)
                }
                MathFunc::SignedPower(f) => {
                    let (lo, hi) = f.range(a0.lo, a0.hi);
                    Interval::new(lo, hi)
                }
                MathFunc::Entropy => entropy_interval(&a0),
                MathFunc::Centropy => match args.get(1) {
                    Some(b) => centropy_interval(&a0, &node_bounds[b.0]),
                    None => Interval::new(f64::NEG_INFINITY, f64::INFINITY),
                },
                MathFunc::Atan2 => match args.get(1) {
                    Some(b) => atan2_interval(&a0, &node_bounds[b.0]),
                    None => Interval::entire(),
                },
                MathFunc::Abs => interval_abs(&a0),
                MathFunc::Sign => Interval::new(-1.0, 1.0),
                // Single-argument Min/Max (audited with #1582): returning the
                // argument's hull IS sound here, unlike `Prod`, because the min or
                // max of any set of elements is itself one of those elements and
                // so lies inside their hull. (`expr.rs` evaluates a one-argument
                // Min/Max as `a0`, which is also inside the hull.) The modeling
                // layer never emits one -- `.min()`/`.max()` fold to binary calls.
                MathFunc::Min => args[1..].iter().fold(a0, |m, a| {
                    let t = node_bounds[a.0];
                    Interval::new(m.lo.min(t.lo), m.hi.min(t.hi))
                }),
                MathFunc::Max => args[1..].iter().fold(a0, |m, a| {
                    let t = node_bounds[a.0];
                    Interval::new(m.lo.max(t.lo), m.hi.max(t.hi))
                }),
                MathFunc::Prod => {
                    // Single-arg prod is a FULL REDUCTION over its argument's
                    // elements (`expr.rs::reduction_values`), not the identity:
                    // `a0` is only the hull of those elements. Identity is right
                    // only for a one-element argument, which the fold count
                    // encodes (`Some(1)`). Multi-arg is a product chain of
                    // scalars.
                    if args.len() == 1 {
                        interval_prod_of(a0, reduce_counts.get(id.0).copied().flatten())
                    } else {
                        let mut result = a0;
                        for arg in &args[1..] {
                            result = interval_mul(&result, &node_bounds[arg.0]);
                        }
                        result
                    }
                }
                MathFunc::Norm1 | MathFunc::Norm2 | MathFunc::NormInf | MathFunc::NormP(_) => {
                    // A p-norm is non-negative. The forward pass collapses an
                    // array argument to a single node interval, so a tight
                    // component-wise bound is not available here; return the
                    // sound non-negative enclosure. (Tightening for norms comes
                    // from the McCormick relaxation, not FBBT.)
                    Interval::new(0.0, f64::INFINITY)
                }
            }
        }
        ExprNode::Index { base, .. } => {
            // The interval of an indexed expression is the interval of the base.
            node_bounds[base.0]
        }
        ExprNode::MatMul { .. } => {
            // Conservative bound for matmul.
            Interval::entire()
        }
        ExprNode::Sum { operand, .. } => {
            // A reduction folds `n` elements, each enclosed by the operand's hull,
            // so the sum lies in `[n*lo, n*hi]`. Passing the hull straight through
            // (what this did until #1364) is narrow, not conservative.
            interval_sum_of(
                node_bounds[operand.0],
                reduce_counts.get(id.0).copied().flatten(),
            )
        }
        ExprNode::SumOver { terms } => {
            let mut result = Interval::point(0.0);
            for t in terms {
                result = interval_add(&result, &node_bounds[t.0]);
            }
            result
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Backward propagation
// ─────────────────────────────────────────────────────────────

/// Inverse error function `erf^{-1}(y)` for `y in (-1, 1)`.
///
/// A Winitzki closed-form initial guess refined by Newton iterations against
/// `libm::erf`. It is only a *guess*: near `|y| -> 1` the Newton step divides by
/// a vanishing derivative, so backward propagation never trusts it directly but
/// certifies it through [`increasing_preimage`].
fn erfinv(y: f64) -> f64 {
    use std::f64::consts::PI;
    let a = 0.147_f64;
    let ln = (1.0 - y * y).ln();
    let t1 = 2.0 / (PI * a) + 0.5 * ln;
    let mut x = y.signum() * ((t1 * t1 - ln / a).sqrt() - t1).sqrt();
    // Newton refinement: x <- x - (erf(x) - y) / (2/sqrt(pi) * e^{-x^2}).
    let two_over_sqrt_pi = 2.0 / PI.sqrt();
    for _ in 0..3 {
        let deriv = two_over_sqrt_pi * (-x * x).exp();
        if deriv.abs() < 1e-300 {
            break;
        }
        x -= (libm::erf(x) - y) / deriv;
    }
    x
}

/// A sound enclosure of `{x : f(x) in t}` for a strictly increasing `f` mapping
/// onto the open range `(r_lo, r_hi)` (#1908).
///
/// `inv` is an approximate inverse; it is only a starting guess. `f_up`/`f_down`
/// are outward-rounded upper/lower bounds on `f` -- the same ones the forward
/// image uses. An endpoint is accepted only once it is *verified*: a lower end
/// `x` with `f_up(x) <= t.lo` excludes every smaller argument (`f` is strictly
/// increasing, so `f(x') < f(x) <= t.lo`), and symmetrically for the upper end.
/// A guess that fails is pushed outward by a geometrically growing step.
///
/// Each side whose endpoint reaches a range limit is left unbounded: the
/// preimage of `[c, r_hi]` is `[f^{-1}(c), +inf)`. Clamping that endpoint to
/// `r_hi - 1e-12` first -- what the tanh, atan, sigmoid and erf rules did --
/// imposed a finite bound (`tanh(x) >= 0.5` gave `x <= 14.16`) that cut off
/// every larger feasible point, and so the optimum. A side that cannot be
/// verified (an endpoint past the range, a non-finite guess, no verified point
/// within the step budget) is also left unbounded: looser, never wrong.
fn increasing_preimage(
    t: &Interval,
    r_lo: f64,
    r_hi: f64,
    inv: impl Fn(f64) -> f64,
    f_up: impl Fn(f64) -> f64,
    f_down: impl Fn(f64) -> f64,
) -> Interval {
    // The step starts at a few ulps of the guess and quadruples, so 64 rounds
    // span every finite double before giving up.
    const ROUNDS: usize = 64;
    let lo = if t.lo > r_lo && t.lo < r_hi {
        let mut x = inv(t.lo);
        let mut step = 4.0 * f64::EPSILON * x.abs().max(f64::MIN_POSITIVE);
        let mut verified = f64::NEG_INFINITY;
        for _ in 0..ROUNDS {
            if !x.is_finite() {
                break;
            }
            if f_up(x) <= t.lo {
                verified = x;
                break;
            }
            x -= step;
            step *= 4.0;
        }
        verified
    } else {
        f64::NEG_INFINITY
    };
    let hi = if t.hi < r_hi && t.hi > r_lo {
        let mut x = inv(t.hi);
        let mut step = 4.0 * f64::EPSILON * x.abs().max(f64::MIN_POSITIVE);
        let mut verified = f64::INFINITY;
        for _ in 0..ROUNDS {
            if !x.is_finite() {
                break;
            }
            if f_down(x) >= t.hi {
                verified = x;
                break;
            }
            x += step;
            step *= 4.0;
        }
        verified
    } else {
        f64::INFINITY
    };
    Interval::new(lo, hi)
}

/// #1982: presolve FBBT's sign/domain backward rules (`DISCOPT_FBBT_SIGN_DOMAIN`).
/// **Default ON since 2026-10-26** -- graduated as one bundle with #1979's function
/// domains, #1980's fractional-power inversion and #1981's LP-implied sign: section 5
/// panel over 287 instances, cert-clean (463 checks, 0 false bounds), a bound where
/// none on 8 instances and `launch` certified, 4/4 runs (performance-plan section 92).
/// `=0` opts out.
///
/// The one-sided `Mul` division (a factor touching zero still fixing the other's
/// sign) is deliberately NOT here: it is the retired `DISCOPT_FBBT_ONE_SIDED_DIV`
/// (#1616 -- lost certificates on gancns/waternd1 over its 29 firing instances), and
/// its only measured gain in #1982 was `wallfix`'s root bound.
///
/// * `Pow` with a constant non-integer exponent: the base is `>= 0`, the domain the
///   forward [`interval_pow`] already assumes (it clamps the base).
///
/// Read once per [`backward_propagate`] walk; ON only ever adds tightenings.
pub fn fbbt_sign_domain_enabled() -> bool {
    match std::env::var("DISCOPT_FBBT_SIGN_DOMAIN") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | ""
        ),
    }
}

/// Is `a * a` treated as the square `a^2` (#2491)? `DISCOPT_FBBT_SQUARE_MUL`, **default ON**
/// since its CLAUDE.md §5 panel (`docs/dev/performance-plan.md` §147.3); `=0` restores the
/// two-independent-factors rule. The `.nl` reader writes `x^2` as `x * x`, and as a product
/// of two independent factors neither FBBT pass sees the square: forward, `[-2, 3] * [-2, 3]`
/// is `[-6, 9]` instead of `[0, 9]`; backward, `x * x = 5489` with `x in [8, 86]` stalls at
/// `x >= 5489 / 86 = 63.8` instead of `x >= 74.09` (gastrans Weymouth rows).
/// ON only ever tightens (both images are exact squares, outward-rounded).
pub fn square_mul_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = SQUARE_MUL_FORCE.with(|c| c.get()) {
        return on;
    }
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_FBBT_SQUARE_MUL")
            .ok()
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no" | ""
                )
            })
            .unwrap_or(true)
    })
}

#[cfg(test)]
thread_local! {
    static SQUARE_MUL_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Both operands of a product are the same scalar: one node, or two scalar
/// `Variable` nodes for the same column (#2491).
fn same_scalar_operand(arena: &ExprArena, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    match (arena.get(a), arena.get(b)) {
        (
            ExprNode::Variable {
                index: i, size: 1, ..
            },
            ExprNode::Variable {
                index: j, size: 1, ..
            },
        ) => i == j,
        _ => false,
    }
}

/// Is `x * |x|` (times a constant) propagated as the signed square `c * sign(x) x^2`
/// (#2595)? `DISCOPT_FBBT_SIGNED_SQUARE`, **default OFF** pending its CLAUDE.md §5
/// panel; `=1` opts in. Weymouth rows write `c * |q| * q` (gastrans). As a product of
/// two independent factors, backward `q * |q| in [1, 4]` with `q in [-10, 10]` gives
/// `q in [0.1, 10]`; the signed square is monotone, so its exact preimage is `[1, 2]`.
/// ON only ever tightens: both images are exact and outward-rounded, and the forward
/// image is intersected with the product rule's.
pub fn signed_square_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = SIGNED_SQUARE_FORCE.with(|c| c.get()) {
        return on;
    }
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_FBBT_SIGNED_SQUARE")
            .ok()
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no" | ""
                )
            })
            .unwrap_or(false)
    })
}

#[cfg(test)]
thread_local! {
    static SIGNED_SQUARE_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The operand of `|a|` (`UnOp::Abs` or `MathFunc::Abs`), if `id` is one.
fn abs_operand(arena: &ExprArena, id: ExprId) -> Option<ExprId> {
    match arena.get(id) {
        ExprNode::UnaryOp {
            op: UnOp::Abs,
            operand,
        } => Some(*operand),
        ExprNode::FunctionCall {
            func: MathFunc::Abs,
            args,
        } if args.len() == 1 => Some(args[0]),
        _ => None,
    }
}

/// `(x, c)` when `p * q` is `c * x * |x|` (#2595): one factor is `|x|` or a constant
/// times `|x|` (either order), the other is `x` itself (`same_scalar_operand`).
fn signed_square_match(arena: &ExprArena, p: ExprId, q: ExprId) -> Option<(ExprId, f64)> {
    let scaled_abs = |id: ExprId| -> Option<(ExprId, f64)> {
        if let Some(a) = abs_operand(arena, id) {
            return Some((a, 1.0));
        }
        if let ExprNode::BinaryOp {
            op: BinOp::Mul,
            left,
            right,
        } = arena.get(id)
        {
            for (k, e) in [(*left, *right), (*right, *left)] {
                if let ExprNode::Constant(c) = arena.get(k) {
                    if let Some(a) = abs_operand(arena, e) {
                        return Some((a, *c));
                    }
                }
            }
        }
        None
    };
    for (s, x) in [(p, q), (q, p)] {
        if let Some((a, c)) = scaled_abs(s) {
            if c.is_finite() && c != 0.0 && same_scalar_operand(arena, a, x) {
                return Some((x, c));
            }
        }
    }
    None
}

/// Image of `c * t * ln(t)`, with `ln`, `log2` or `log10`, if `p * q` is that (`p` and `q` in
/// either order, a number before either). The product of the two images reaches down to `-inf`
/// where `t` can be 0, and the function has no value below that. `None` where it is another
/// product, or `t` has no part in the domain.
fn scaled_entropy_image(
    arena: &ExprArena,
    p: ExprId,
    q: ExprId,
    node_bounds: &[Interval],
) -> Option<Interval> {
    if !crate::bnb::mccormick_patch::entropy_forms_enabled() {
        return None;
    }
    let near = |v: f64| Interval::new(next_down(v), next_up(v));
    let (p, q) = (unscaled(arena, p), unscaled(arena, q));
    for ((t, a), (log, b)) in [(p, q), (q, p)] {
        let ExprNode::FunctionCall { func, args } = arena.get(log) else {
            continue;
        };
        let base = match func {
            MathFunc::Log => Interval::point(1.0),
            MathFunc::Log2 => near(std::f64::consts::LN_2),
            MathFunc::Log10 => near(std::f64::consts::LN_10),
            _ => continue,
        };
        let [arg] = args[..] else { continue };
        // `t ln(2 t)` is half of `2 t ln(2 t)`.
        let (own, scale) = unscaled(arena, arg);
        let mut left = SAME_TREE_MAX;
        if (scale.lo <= 0.0 && scale.hi >= 0.0) || !same_tree(arena, own, t, &mut left) {
            continue;
        }
        let of = node_bounds[arg.0];
        if of.lo.is_nan() || of.hi.is_nan() || of.hi <= 0.0 {
            return None;
        }
        let image = entropy_interval(&Interval::new(of.lo.max(0.0), of.hi));
        let c = interval_div(&interval_mul(&a, &b), &interval_mul(&scale, &base));
        return Some(interval_mul(&image, &c));
    }
    None
}

/// Most nodes that [`same_tree`] compares. An affine argument of 30 columns has about 90.
const SAME_TREE_MAX: usize = 256;

/// Whether two scalar expressions are written alike, so that they have one value at every
/// point: a file has the `u` of `u ln(u)` twice. `left` is how many nodes may still be compared.
fn same_tree(arena: &ExprArena, a: ExprId, b: ExprId, left: &mut usize) -> bool {
    if same_scalar_operand(arena, a, b) {
        return true;
    }
    if *left == 0 {
        return false;
    }
    *left -= 1;
    match (arena.get(a), arena.get(b)) {
        (ExprNode::Constant(v), ExprNode::Constant(w)) => v.to_bits() == w.to_bits(),
        (
            ExprNode::BinaryOp { op, left: l, right },
            ExprNode::BinaryOp {
                op: of,
                left: m,
                right: r,
            },
        ) => op == of && same_tree(arena, *l, *m, left) && same_tree(arena, *right, *r, left),
        (
            ExprNode::UnaryOp { op, operand },
            ExprNode::UnaryOp {
                op: of,
                operand: other,
            },
        ) => op == of && same_tree(arena, *operand, *other, left),
        (ExprNode::SumOver { terms }, ExprNode::SumOver { terms: others }) => {
            terms.len() == others.len()
                && (terms.iter().zip(others)).all(|(t, o)| same_tree(arena, *t, *o, left))
        }
        (
            ExprNode::FunctionCall { func, args },
            ExprNode::FunctionCall {
                func: of,
                args: others,
            },
        ) => {
            func == of
                && args.len() == others.len()
                && (args.iter().zip(others)).all(|(t, o)| same_tree(arena, *t, *o, left))
        }
        (
            ExprNode::Index { base, index },
            ExprNode::Index {
                base: other,
                index: at,
            },
        ) => match (arena.get(*base), arena.get(*other)) {
            (ExprNode::Variable { index: i, .. }, ExprNode::Variable { index: j, .. }) => {
                i == j && index == at
            }
            _ => false,
        },
        _ => false,
    }
}

/// `(e, c)` where `id` is `e` times a number in `c`: all the numbers written before `e`.
fn unscaled(arena: &ExprArena, mut id: ExprId) -> (ExprId, Interval) {
    let number = |e: ExprId| match arena.get(e) {
        ExprNode::Constant(v) => Some(Interval::point(*v)),
        _ => None,
    };
    let mut c = Interval::point(1.0);
    loop {
        match arena.get(id) {
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => (id, c) = (*operand, interval_neg(&c)),
            ExprNode::BinaryOp { op, left, right } => match (op, number(*left), number(*right)) {
                (BinOp::Mul, Some(k), None) => (id, c) = (*right, interval_mul(&c, &k)),
                (BinOp::Mul, None, Some(k)) => (id, c) = (*left, interval_mul(&c, &k)),
                (BinOp::Div, None, Some(k)) => (id, c) = (*left, interval_div(&c, &k)),
                _ => return (id, c),
            },
            _ => return (id, c),
        }
    }
}

/// Outward image of `g(x) = x |x|` over `x` (monotone increasing).
fn signed_square_image(x: &Interval) -> Interval {
    Interval::new(mul_down(x.lo, x.lo.abs()), mul_up(x.hi, x.hi.abs()))
}

/// Outward preimage of `s` under `g(x) = x |x|`: `g^-1(s) = sign(s) sqrt(|s|)`,
/// monotone increasing.
fn signed_square_preimage(s: &Interval) -> Interval {
    let down = |v: f64| {
        if v >= 0.0 {
            root_down(v, 2)
        } else {
            -root_up(-v, 2)
        }
    };
    let up = |v: f64| {
        if v >= 0.0 {
            root_up(v, 2)
        } else {
            -root_down(-v, 2)
        }
    };
    Interval::new(down(s.lo), up(s.hi))
}

/// Backward rule for `MathFunc::Abs` (#2491): `DISCOPT_FBBT_FUNC_ABS_BACKWARD`,
/// **default ON** since its CLAUDE.md §5 panel (`performance-plan.md` §147.3); `=0` opts
/// out. `UnOp::Abs` already had a backward rule; the function-call form (what `.nl` and `dm.abs` produce) had none.
/// ON only ever adds tightenings.
pub fn fbbt_func_abs_backward_enabled() -> bool {
    match std::env::var("DISCOPT_FBBT_FUNC_ABS_BACKWARD") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | ""
        ),
    }
}

/// Hull of `{a in cur : |a| in t}`, with `t.lo` clamped at 0 (#2491).
///
/// The preimage is `[-t.hi, -t.lo] U [t.lo, t.hi]`; when `cur` misses one branch
/// the hull is that branch alone, otherwise `[-t.hi, t.hi]` (the `UnOp::Abs`
/// rule). Every bound is a negation or a copy of `t`'s, so no rounding enters.
///
/// Sets `one_branch` where it leaves out one of the two.
fn abs_preimage_hull(t: &Interval, cur: &Interval, one_branch: &mut bool) -> Interval {
    let lo = t.lo.max(0.0);
    let hi = t.hi;
    let full = Interval::new(-hi, hi);
    if lo <= 0.0 {
        return full;
    }
    let neg_hit = cur.lo <= -lo; // cur reaches the negative branch
    let pos_hit = cur.hi >= lo; // cur reaches the positive branch
    *one_branch |= neg_hit != pos_hit;
    match (neg_hit, pos_hit) {
        (true, true) => full,
        (false, true) => Interval::new(lo, hi),
        (true, false) => Interval::new(-hi, -lo),
        // Neither branch meets `cur`: infeasible. Declining to tighten is the
        // conservative direction (as in `backward_propagate_with`'s guard).
        (false, false) => full,
    }
}

#[cfg(test)]
thread_local! {
    /// How many times [`sum_reduce_counts`] ran on this thread (#2469 test probe).
    static REDUCE_TABLE_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// [`fbbt_sign_domain_enabled`] for the walk in progress, set by
    /// [`backward_propagate`] so the recursion need not thread it through.
    static SIGN_DOMAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only override of the environment flag: unit tests run on parallel
    /// threads of one process, so they must not toggle a process-wide variable.
    #[cfg(test)]
    static SIGN_DOMAIN_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// [`fbbt_func_abs_backward_enabled`] for the walk in progress (#2491).
    static FUNC_ABS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    #[cfg(test)]
    static FUNC_ABS_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn func_abs_for_walk() -> bool {
    #[cfg(test)]
    if let Some(on) = FUNC_ABS_FORCE.with(|c| c.get()) {
        return on;
    }
    fbbt_func_abs_backward_enabled()
}

fn sign_domain_for_walk() -> bool {
    #[cfg(test)]
    if let Some(on) = SIGN_DOMAIN_FORCE.with(|c| c.get()) {
        return on;
    }
    fbbt_sign_domain_enabled()
}

/// Backward-propagate an output bound through the expression DAG to
/// tighten variable bounds.
///
/// `output_bound` is the feasible range for the root node `id`.
/// `node_bounds` are the forward-propagated bounds.
/// `var_bounds` is updated in place with tightened bounds.
pub fn backward_propagate(
    arena: &ExprArena,
    id: ExprId,
    output_bound: Interval,
    node_bounds: &[Interval],
    var_bounds: &mut [Interval],
) {
    let prev = SIGN_DOMAIN.with(|c| c.replace(sign_domain_for_walk()));
    let prev_abs = FUNC_ABS.with(|c| c.replace(func_abs_for_walk()));
    // The `Sum` inversion needs each reduction's fold count (#1364). Compute the
    // table ONCE per walk here rather than inside the recursion, and only when the
    // arena actually contains a reduction -- most constraint bodies do not.
    let counts = if (0..arena.len()).any(|i| matches!(arena.get(ExprId(i)), ExprNode::Sum { .. })) {
        sum_reduce_counts(arena)
    } else {
        Vec::new()
    };
    backward_walk(arena, id, output_bound, node_bounds, var_bounds, &counts);
    SIGN_DOMAIN.with(|c| c.set(prev));
    FUNC_ABS.with(|c| c.set(prev_abs));
}

/// [`backward_propagate`] with the reduction-count table supplied by the caller
/// (from [`reduce_count_table`] on the same arena). Identical result; see
/// [`forward_propagate_counted`] for why the per-call rebuild had to go (#2469).
pub fn backward_propagate_counted(
    arena: &ExprArena,
    id: ExprId,
    output_bound: Interval,
    node_bounds: &[Interval],
    var_bounds: &mut [Interval],
    reduce_counts: &[Option<usize>],
) {
    let prev = SIGN_DOMAIN.with(|c| c.replace(sign_domain_for_walk()));
    let prev_abs = FUNC_ABS.with(|c| c.replace(func_abs_for_walk()));
    backward_walk(
        arena,
        id,
        output_bound,
        node_bounds,
        var_bounds,
        reduce_counts,
    );
    SIGN_DOMAIN.with(|c| c.set(prev));
    FUNC_ABS.with(|c| c.set(prev_abs));
}

/// Children of an expression node (the operands its value is computed from).
pub(crate) fn expr_children(node: &ExprNode) -> Vec<ExprId> {
    match node {
        ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
            vec![*left, *right]
        }
        ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => vec![*operand],
        ExprNode::Index { base, .. } => vec![*base],
        ExprNode::FunctionCall { args, .. } => args.clone(),
        ExprNode::SumOver { terms } => terms.clone(),
        ExprNode::Constant(_)
        | ExprNode::ConstantArray(..)
        | ExprNode::Variable { .. }
        | ExprNode::Parameter { .. } => Vec::new(),
    }
}

/// The argument domains a node imposes, `(argument, interval)`: `log` / `log2` /
/// `log10` / `sqrt` / `entropy` and both arguments of `centropy` need a nonnegative
/// argument, `log1p` one `>= -1`, `asin` / `acos` / `atanh` one in `[-1, 1]`, `acosh`
/// one `>= 1`, and a power with a constant non-integer exponent a nonnegative base
/// (#1982 / #1979). `_relax/function_domains.py` `CLOSED_DOMAINS` is the same table.
fn node_domains(arena: &ExprArena, node: &ExprNode) -> [Option<(ExprId, Interval)>; 2] {
    if let ExprNode::FunctionCall {
        func: MathFunc::Centropy,
        args,
    } = node
    {
        let nonneg = |a: &ExprId| (*a, Interval::new(0.0, f64::INFINITY));
        return [args.first().map(nonneg), args.get(1).map(nonneg)];
    }
    [node_domain(arena, node), None]
}

/// [`node_domains`] for the nodes that restrict one argument.
fn node_domain(arena: &ExprArena, node: &ExprNode) -> Option<(ExprId, Interval)> {
    match node {
        ExprNode::FunctionCall { func, args } if !args.is_empty() => match func {
            MathFunc::Log
            | MathFunc::Log2
            | MathFunc::Log10
            | MathFunc::Sqrt
            | MathFunc::Entropy => Some((args[0], Interval::new(0.0, f64::INFINITY))),
            MathFunc::Asin | MathFunc::Acos | MathFunc::Atanh => {
                Some((args[0], Interval::new(-1.0, 1.0)))
            }
            MathFunc::Acosh => Some((args[0], Interval::new(1.0, f64::INFINITY))),
            MathFunc::Log1p => Some((args[0], Interval::new(-1.0, f64::INFINITY))),
            _ => None,
        },
        ExprNode::BinaryOp {
            op: BinOp::Pow,
            left,
            right,
        } => {
            let p = arena.try_constant_value_pub(*right)?;
            (p.is_finite() && p != p.round()).then(|| (*left, Interval::new(0.0, f64::INFINITY)))
        }
        _ => None,
    }
}

/// Whether any node reachable from `root` imposes an argument domain.
pub fn has_function_domain(arena: &ExprArena, root: ExprId) -> bool {
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0) {
            continue;
        }
        let node = arena.get(id);
        if node_domains(arena, node)[0].is_some() {
            return true;
        }
        stack.extend(expr_children(node));
    }
    false
}

/// #1979: impose the argument domain of every `log` / `sqrt` / non-integer power
/// reachable from `root`, whatever its parent's interval. A model is evaluable --
/// and a point optimal -- only where its functions are defined, which is the
/// semantics the forward rules already assume (`interval_pow` clamps the base, the
/// backward `log` maps `(-inf, hi]` to `[0, e^hi]`). Structural, because the
/// ordinary backward walk only reaches a node whose ancestors can be inverted: in
/// `x * log(x)` with `x` free the product is never divided, so `log`'s domain was
/// never applied -- `ex8_5_*`'s objective left every column free and its root LP
/// unbounded. Each domain goes through [`backward_propagate`]'s rules (directed
/// rounding, array references), so it tightens exactly what those rules allow.
/// `node_bounds` must be the forward pass of `root` over `var_bounds`.
pub fn impose_function_domains(
    arena: &ExprArena,
    root: ExprId,
    node_bounds: &[Interval],
    var_bounds: &mut [Interval],
) {
    let counts = reduce_count_table(arena);
    impose_function_domains_counted(arena, root, node_bounds, var_bounds, &counts);
}

/// [`impose_function_domains`] with the reduction-count table supplied by the
/// caller (from [`reduce_count_table`] on the same arena).
pub fn impose_function_domains_counted(
    arena: &ExprArena,
    root: ExprId,
    node_bounds: &[Interval],
    var_bounds: &mut [Interval],
    reduce_counts: &[Option<usize>],
) {
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0) {
            continue;
        }
        let node = arena.get(id);
        for (arg, dom) in node_domains(arena, node).into_iter().flatten() {
            backward_propagate_counted(arena, arg, dom, node_bounds, var_bounds, reduce_counts);
        }
        stack.extend(expr_children(node));
    }
}

/// Sums with more terms than this add up the other terms of each with running sums. The
/// one loop per term of shorter ones is kept for its exact digits; on the 46,000 terms of
/// pedigree_ex1058's objective row it took 9 s a sweep.
const LONG_SUM: usize = 512;

/// For each term, the outward-rounded sums of the lower and of the upper ends of all the
/// others.
fn sums_of_others(terms: &[ExprId], node_bounds: &[Interval]) -> Vec<(f64, f64)> {
    let n = terms.len();
    let mut out = vec![(0.0, 0.0); n];
    for i in (1..n).rev() {
        let b = node_bounds[terms[i].0];
        out[i - 1] = (add_down(out[i].0, b.lo), add_up(out[i].1, b.hi));
    }
    let (mut lo, mut hi) = (0.0, 0.0);
    for (o, t) in out.iter_mut().zip(terms) {
        *o = (add_down(o.0, lo), add_up(o.1, hi));
        let b = node_bounds[t.0];
        (lo, hi) = (add_down(lo, b.lo), add_up(hi, b.hi));
    }
    out
}

/// The box of one backward walk, and what it takes to take the walk back.
struct WalkBox<'a> {
    bounds: &'a mut [Interval],
    /// The variables that were cut, with what they were.
    before: Vec<(usize, Interval)>,
    /// Where a preimage has two branches and only one of them meets the box: the node and
    /// the operand.
    one_branch: Vec<(ExprId, u8)>,
    /// The nodes still to be visited, with what their outputs have to be in.
    left: Vec<(ExprId, Interval)>,
}

impl WalkBox<'_> {
    fn hold(&mut self, v: usize, to: &Interval) {
        let old = self.bounds[v];
        let new = old.intersect(to);
        if new.lo == new.hi && new.lo.is_infinite() {
            // No number is in it, and no one reads it as empty: `log(1 + exp(x)) <= 0` holds
            // from `x = -37` on in floating point, and asks for `x <= log(0)`.
            return;
        }
        if new.lo != old.lo || new.hi != old.hi {
            self.before.push((v, old));
            self.bounds[v] = new;
        }
    }

    fn note(&mut self, id: ExprId, operand: u8, one_branch: bool) {
        if one_branch {
            self.one_branch.push((id, operand));
        }
    }
}

/// [`backward_propagate_with`] from the root of a row, where a branch of a preimage is left
/// out only if the row says so within its tolerance.
///
/// `|x| >= 2` on `[-1, 5]` is `x >= 2`: the branch below misses the box. Where it misses it by a
/// rounding, that jumps over points that are feasible: `0.001 x x + 2 x = 0.250015625` holds at
/// `x = 0.125` but for 1e-17, and with `x <= 0.125` its rows asked for `x >= 0.125000000000001`
/// or `x <= 0`, which left `x = -2000.125` as the certified maximum. As with an integer that a
/// row excludes ([`drop_unconfirmed_integer_cuts`]) and with an empty box (#2538), the row
/// widened by [`FEAS_TOL`] is asked again, and has the word where it still meets the branch.
fn backward_walk(
    arena: &ExprArena,
    id: ExprId,
    output_bound: Interval,
    node_bounds: &[Interval],
    var_bounds: &mut [Interval],
    reduce_counts: &[Option<usize>],
) {
    let mut own = WalkBox {
        bounds: var_bounds,
        before: Vec::new(),
        one_branch: Vec::new(),
        left: Vec::new(),
    };
    backward_propagate_with(
        arena,
        id,
        output_bound,
        node_bounds,
        &mut own,
        reduce_counts,
    );
    if own.one_branch.is_empty() || own.before.is_empty() {
        return;
    }
    let left_out = std::mem::take(&mut own.one_branch);
    let before = std::mem::take(&mut own.before);
    let cut: Vec<Interval> = before.iter().map(|&(v, _)| own.bounds[v]).collect();
    for &(v, old) in before.iter().rev() {
        own.bounds[v] = old;
    }
    let wide = Interval::new(
        sub_down(output_bound.lo, FEAS_TOL),
        add_up(output_bound.hi, FEAS_TOL),
    );
    backward_propagate_with(arena, id, wide, node_bounds, &mut own, reduce_counts);
    if left_out.iter().all(|at| own.one_branch.contains(at)) {
        for (&(v, _), cut) in before.iter().zip(cut) {
            own.bounds[v] = cut;
        }
    }
}

/// Take `output_bound` of node `id` down to the variables below it.
///
/// Depth first with a list of its own: a sum written term by term is as deep as it is long, and
/// one call a node ended the process on a row of 300,000 terms, whose stack was full.
fn backward_propagate_with(
    arena: &ExprArena,
    id: ExprId,
    output_bound: Interval,
    node_bounds: &[Interval],
    var_bounds: &mut WalkBox<'_>,
    reduce_counts: &[Option<usize>],
) {
    let mut left = std::mem::take(&mut var_bounds.left);
    left.push((id, output_bound));
    while let Some((id, bound)) = left.pop() {
        let below = left.len();
        backward_step(
            arena,
            id,
            bound,
            node_bounds,
            var_bounds,
            reduce_counts,
            &mut left,
        );
        left[below..].reverse(); // the first operand next
    }
    var_bounds.left = left;
}

/// One node of [`backward_propagate_with`]: what `output_bound` says of its operands goes to
/// `next`, in the order they are to be visited.
fn backward_step(
    arena: &ExprArena,
    id: ExprId,
    output_bound: Interval,
    node_bounds: &[Interval],
    var_bounds: &mut WalkBox<'_>,
    reduce_counts: &[Option<usize>],
    next: &mut Vec<(ExprId, Interval)>,
) {
    // Intersect the output bound with the forward-propagated bound.
    //
    // Formal inversion is the right test here (#907): bailing out declines to
    // *tighten*, which is the conservative direction — it can only leave the box
    // looser, never cut a feasible point. It is also the guard that stops a
    // noise-inverted interval being written into `var_bounds` and surfacing as a
    // spurious emptiness verdict upstream. No infeasibility is concluded.
    let tightened = output_bound.intersect(&node_bounds[id.0]);
    if tightened.is_formally_inverted() {
        return;
    }

    match arena.get(id) {
        ExprNode::Variable { index, size, .. } => {
            if *size == 1 {
                var_bounds.hold(*index, &tightened);
            }
        }
        ExprNode::BinaryOp { op, left, right } => {
            let l = node_bounds[left.0];
            let r = node_bounds[right.0];
            match op {
                BinOp::Add => {
                    // a + b in [lo, hi]
                    // a in [lo - b_hi, hi - b_lo]
                    // b in [lo - a_hi, hi - a_lo]
                    // Outward-rounded (#1504): this subtraction is where the
                    // terms of a residual cancel, so its rounding error is at
                    // the terms' magnitude, not the result's.
                    let new_l =
                        Interval::new(sub_down(tightened.lo, r.hi), sub_up(tightened.hi, r.lo));
                    let new_r =
                        Interval::new(sub_down(tightened.lo, l.hi), sub_up(tightened.hi, l.lo));
                    next.push((*left, new_l));
                    next.push((*right, new_r));
                }
                BinOp::Sub => {
                    // a - b in [lo, hi]
                    // a in [lo + b_lo, hi + b_hi]
                    // b in [a_lo - hi, a_hi - lo]
                    // Outward-rounded (#1504), see `Add`.
                    let new_l =
                        Interval::new(add_down(tightened.lo, r.lo), add_up(tightened.hi, r.hi));
                    let new_r =
                        Interval::new(sub_down(l.lo, tightened.hi), sub_up(l.hi, tightened.lo));
                    next.push((*left, new_l));
                    next.push((*right, new_r));
                }
                BinOp::Mul if square_mul_enabled() && same_scalar_operand(arena, *left, *right) => {
                    // #2491: `a * a` in [lo, hi] is `a^2`: |a| in [sqrt(max(lo, 0)), sqrt(hi)],
                    // verified outward like the `Pow` even-root branch. As two independent
                    // factors, `a in t / a` stalls at `lo = t.lo / a.hi`.
                    if tightened.hi >= 0.0 {
                        let root = Interval::new(
                            root_down(tightened.lo.max(0.0), 2),
                            root_up(tightened.hi, 2),
                        );
                        let mut one_branch = false;
                        let new = abs_preimage_hull(&root, &l, &mut one_branch);
                        var_bounds.note(id, 0, one_branch);
                        next.push((*left, new));
                    }
                }
                BinOp::Mul
                    if signed_square_enabled()
                        && signed_square_match(arena, *left, *right).is_some() =>
                {
                    // #2595: `c * x * |x|` in T is `x |x|` in T / c, whose exact
                    // preimage is monotone. As two independent factors the product
                    // rule stalls (`q |q| in [1, 4]`, `q in [-10, 10]`: `q >= 0.1`).
                    if let Some((x, c)) = signed_square_match(arena, *left, *right) {
                        let s = interval_div(&tightened, &Interval::point(c));
                        let new = signed_square_preimage(&s);
                        next.push((x, new));
                    }
                }
                BinOp::Mul => {
                    // a * b in [lo, hi]
                    // a in [lo, hi] / b (if b doesn't contain 0)
                    // #1990: a factor whose interval contains zero still
                    // bounds the other when the product excludes zero.
                    let extended = extended_mul_enabled();
                    let mut one_branch = false;
                    let new_l = if r.lo > 0.0 || r.hi < 0.0 {
                        Some(interval_div(&tightened, &r))
                    } else if extended {
                        extended_mul_preimage(&tightened, &r, &l, &mut one_branch)
                    } else {
                        None
                    };
                    var_bounds.note(id, 0, one_branch);
                    if let Some(new_l) = new_l {
                        next.push((*left, new_l));
                    }
                    let mut one_branch = false;
                    let new_r = if l.lo > 0.0 || l.hi < 0.0 {
                        Some(interval_div(&tightened, &l))
                    } else if extended {
                        extended_mul_preimage(&tightened, &l, &r, &mut one_branch)
                    } else {
                        None
                    };
                    var_bounds.note(id, 1, one_branch);
                    if let Some(new_r) = new_r {
                        next.push((*right, new_r));
                    }
                }
                BinOp::Div => {
                    // a / b in [lo, hi]
                    // a in [lo, hi] * b
                    let new_l = interval_mul(&tightened, &r);
                    next.push((*left, new_l));
                    // b in a / [lo, hi] (if [lo,hi] doesn't contain 0)
                    if tightened.lo > 0.0 || tightened.hi < 0.0 {
                        let new_r = interval_div(&l, &tightened);
                        next.push((*right, new_r));
                    }
                }
                BinOp::Pow => {
                    // If exponent is constant integer, we can invert.
                    if let Some(exp_val) = arena.try_constant_value_pub(*right) {
                        // The same integrality test as the forward pass. A huge
                        // even exponent (`|e| >= 2^62`) is neither branch: no
                        // inversion is attempted, which is sound.
                        let kind = classify_exponent(exp_val);
                        let exp_int = match kind {
                            ExponentKind::Int(n) => n,
                            _ => 0,
                        };
                        // #1982: a non-integer power is real-valued only on a
                        // nonnegative base -- the domain `interval_pow` assumes.
                        if kind == ExponentKind::NonInt
                            && exp_val.is_finite()
                            && SIGN_DOMAIN.with(|c| c.get())
                        {
                            // #1980: and for p > 0 the monotone inverse, rounded
                            // outward and verified (`frac_root_*`): `x^0.75 <= U`
                            // gives `x <= U^(4/3)`, which is what pins chakra's
                            // capital chain from its fixed first production.
                            let mut base = Interval::new(0.0, f64::INFINITY);
                            if exp_val > 0.0 {
                                if let (Some(lo), Some(hi)) = (
                                    frac_root_down(tightened.lo.max(0.0), exp_val),
                                    frac_root_up(tightened.hi, exp_val),
                                ) {
                                    base = Interval::new(lo, hi);
                                }
                            }
                            next.push((*left, base));
                        }
                        if matches!(kind, ExponentKind::Int(_)) && exp_int > 0 {
                            // Roots are VERIFIED outward (#1504): `powf(1/n)`
                            // rounds to nearest, so the lower root could land
                            // above the true root and cut it. `root_down` /
                            // `root_up` check the candidate against a directed
                            // power and step outward until it is on the right
                            // side. This is the inversion that amplified an
                            // ulp into `b >= 1.2e-5` in #1504.
                            let n = exp_int as u64;
                            if exp_int % 2 == 1 {
                                // Odd power is monotone: base^n in [lo, hi]
                                // => base in [lo^(1/n), hi^(1/n)], preserving sign.
                                let new_lo = root_down(tightened.lo, n);
                                let new_hi = root_up(tightened.hi, n);
                                let new_base = Interval::new(new_lo, new_hi);
                                next.push((*left, new_base));
                            } else {
                                // Even power: u^n in [lo, hi] with u^n >= 0 always.
                                // |u| in [root_lo, root_hi] where
                                //   root_hi = hi^(1/n), root_lo = max(0, lo)^(1/n).
                                // A negative upper bound on the output is infeasible.
                                if tightened.hi < 0.0 {
                                    next.push((*left, Interval::empty()));
                                    return;
                                }
                                let root_hi = root_up(tightened.hi, n);
                                let root_lo = root_down(tightened.lo.max(0.0), n);
                                // Use the forward base bounds to resolve the sign of u.
                                let new_base = if l.lo >= 0.0 {
                                    // Base known nonnegative: u in [root_lo, root_hi].
                                    Interval::new(root_lo, root_hi)
                                } else if l.hi <= 0.0 {
                                    // Base known nonpositive: u in [-root_hi, -root_lo].
                                    Interval::new(-root_hi, -root_lo)
                                } else {
                                    // Base straddles zero: the feasible set is
                                    // [-root_hi, -root_lo] U [root_lo, root_hi]; we
                                    // soundly relax to the hull [-root_hi, root_hi].
                                    Interval::new(-root_hi, root_hi)
                                };
                                next.push((*left, new_base));
                            }
                        }
                    }
                }
            }
        }
        ExprNode::UnaryOp { op, operand } => {
            match op {
                UnOp::Neg => {
                    // -a in [lo, hi] => a in [-hi, -lo]
                    let new = interval_neg(&tightened);
                    next.push((*operand, new));
                }
                UnOp::Abs => {
                    // |a| in [lo, hi] => a in [-hi, -lo] union [lo, hi]
                    // Conservative: a in [-hi, hi]
                    let new = Interval::new(-tightened.hi, tightened.hi);
                    next.push((*operand, new));
                }
            }
        }
        ExprNode::FunctionCall { func, args } => {
            if args.is_empty() {
                return;
            }
            match func {
                MathFunc::Exp => {
                    // exp(a) in [lo, hi] => a in [log(lo), log(hi)]
                    // Outward-widened libm results (#1504).
                    let new_lo = if tightened.lo > 0.0 {
                        ln_down(tightened.lo)
                    } else {
                        f64::NEG_INFINITY
                    };
                    let new_hi = if tightened.hi > 0.0 {
                        ln_up(tightened.hi)
                    } else {
                        f64::NEG_INFINITY
                    };
                    let new = Interval::new(new_lo, new_hi);
                    next.push((args[0], new));
                }
                MathFunc::Log => {
                    // log(a) in [lo, hi] => a in [exp(lo), exp(hi)]
                    let new = Interval::new(exp_down(tightened.lo), exp_up(tightened.hi));
                    next.push((args[0], new));
                }
                MathFunc::Sqrt => {
                    // sqrt(a) in [lo, hi] => a in [lo^2, hi^2] (lo >= 0)
                    let lo = tightened.lo.max(0.0);
                    let new = Interval::new(mul_down(lo, lo), mul_up(tightened.hi, tightened.hi));
                    next.push((args[0], new));
                }
                MathFunc::Log2 => {
                    // log2(a) in [lo, hi] => a in [2^lo, 2^hi]
                    let new =
                        Interval::new(lib_down(tightened.lo.exp2()), lib_up(tightened.hi.exp2()));
                    next.push((args[0], new));
                }
                MathFunc::Log10 => {
                    // log10(a) in [lo, hi] => a in [10^lo, 10^hi]
                    let new = Interval::new(
                        lib_down(10f64.powf(tightened.lo)),
                        lib_up(10f64.powf(tightened.hi)),
                    );
                    next.push((args[0], new));
                }
                MathFunc::Log1p => {
                    // log1p(a)=ln(1+a) in [lo, hi] => a in [e^lo - 1, e^hi - 1]
                    let new = Interval::new(
                        lib_down(tightened.lo.exp_m1()),
                        lib_up(tightened.hi.exp_m1()),
                    );
                    next.push((args[0], new));
                }
                MathFunc::Expm1 => {
                    // expm1 increasing onto (-1, inf), inverse log1p. An output
                    // bound at or below -1 is the range limit: a lower one says
                    // nothing, an upper one leaves no preimage (as for `Exp`).
                    let inv = |v: f64, widen: fn(f64) -> f64| {
                        if v > -1.0 {
                            widen(v.ln_1p())
                        } else {
                            f64::NEG_INFINITY
                        }
                    };
                    let new = Interval::new(inv(tightened.lo, lib_down), inv(tightened.hi, lib_up));
                    next.push((args[0], new));
                }
                MathFunc::Sinh => {
                    // sinh increasing, inverse asinh.
                    let new =
                        Interval::new(lib_down(tightened.lo.asinh()), lib_up(tightened.hi.asinh()));
                    next.push((args[0], new));
                }
                MathFunc::Asinh => {
                    // asinh increasing, inverse sinh.
                    let new =
                        Interval::new(lib_down(tightened.lo.sinh()), lib_up(tightened.hi.sinh()));
                    next.push((args[0], new));
                }
                MathFunc::Tanh => {
                    // tanh increasing onto (-1, 1), inverse atanh.
                    let pre = increasing_preimage(
                        &tightened,
                        -1.0,
                        1.0,
                        libm::atanh,
                        |x| lib_up(x.tanh()),
                        |x| lib_down(x.tanh()),
                    );
                    next.push((args[0], pre));
                }
                MathFunc::Atanh => {
                    // atanh increasing on (-1, 1), inverse tanh.
                    let new =
                        Interval::new(lib_down(tightened.lo.tanh()), lib_up(tightened.hi.tanh()));
                    next.push((args[0], new));
                }
                MathFunc::Tan => {
                    // tan is monotone within a single branch. If the forward
                    // input interval lies in one branch, invert via atan with
                    // the branch offset: x = atan(y) + k*pi.
                    // The branch must be certified pole-free (#1908); a box that
                    // may straddle a pole has a two-piece preimage, so skip.
                    use std::f64::consts::PI;
                    let inp = node_bounds[args[0].0];
                    if let Some(k) = tan_branch(&inp) {
                        let k_pi = k * PI;
                        // `k_pi` is a rounded multiple of pi: absolute error.
                        let new_lo = abs_down(tightened.lo.atan() + k_pi, k_pi.abs() + PI);
                        let new_hi = abs_up(tightened.hi.atan() + k_pi, k_pi.abs() + PI);
                        next.push((args[0], Interval::new(new_lo, new_hi)));
                    }
                }
                MathFunc::Atan => {
                    // atan increasing onto (-pi/2, pi/2), inverse tan. The double
                    // `FRAC_PI_2` is below the real pi/2, so an endpoint at or past
                    // it is treated as reaching the limit: unbounded, which is the
                    // conservative side.
                    use std::f64::consts::FRAC_PI_2;
                    let pre = increasing_preimage(
                        &tightened,
                        -FRAC_PI_2,
                        FRAC_PI_2,
                        f64::tan,
                        |x| lib_up(x.atan()),
                        |x| lib_down(x.atan()),
                    );
                    next.push((args[0], pre));
                }
                MathFunc::Asin => {
                    // asin increasing onto [-pi/2, pi/2], inverse sin; preimage in [-1, 1].
                    use std::f64::consts::FRAC_PI_2;
                    let lo = lib_down(tightened.lo.clamp(-FRAC_PI_2, FRAC_PI_2).sin());
                    let hi = lib_up(tightened.hi.clamp(-FRAC_PI_2, FRAC_PI_2).sin());
                    next.push((args[0], Interval::new(lo, hi)));
                }
                MathFunc::Acos => {
                    // acos decreasing onto [0, pi], inverse cos; preimage in [-1, 1].
                    use std::f64::consts::PI;
                    let lo_in = tightened.lo.clamp(0.0, PI);
                    let hi_in = tightened.hi.clamp(0.0, PI);
                    // decreasing: a in [cos(hi_in), cos(lo_in)]
                    next.push((
                        args[0],
                        Interval::new(abs_down(hi_in.cos(), 1.0), abs_up(lo_in.cos(), 1.0)),
                    ));
                }
                MathFunc::Acosh => {
                    // acosh increasing onto [0, inf), inverse cosh; preimage in [1, inf).
                    let lo = lib_down(tightened.lo.max(0.0).cosh());
                    let hi = lib_up(tightened.hi.max(0.0).cosh());
                    next.push((args[0], Interval::new(lo, hi)));
                }
                MathFunc::Cosh => {
                    // cosh(a) in [lo, hi] (hi >= 1) is even; conservative symmetric preimage
                    // a in [-acosh(hi), acosh(hi)].
                    let r = lib_up(libm::acosh(tightened.hi.max(1.0)));
                    next.push((args[0], Interval::new(-r, r)));
                }
                MathFunc::Sigmoid => {
                    // sigmoid increasing onto (0, 1), inverse logit a = ln(p/(1-p)).
                    // The bounds on sigmoid are the forward image's: `0.5 +
                    // 0.5*tanh` cancels for very negative x, so absolute error.
                    let sig = |x: f64| 0.5 + 0.5 * (0.5 * x).tanh();
                    let pre = increasing_preimage(
                        &tightened,
                        0.0,
                        1.0,
                        |p: f64| p.ln() - (1.0 - p).ln(),
                        |x| abs_up(sig(x), 1.0),
                        |x| abs_down(sig(x), 1.0),
                    );
                    next.push((args[0], pre));
                }
                MathFunc::Softplus => {
                    // softplus increasing onto (0, inf), inverse a = s + ln(1 - e^{-s}), s > 0.
                    // `ln_1p(-exp(-s))` cancels catastrophically for small s
                    // (relative error ~eps/s in the argument); `-expm1(-s)`
                    // computes `1 - e^{-s}` accurately. An output bound at or
                    // below 0 is the range limit, so that side stays unbounded:
                    // clamping it to `1e-12` turned `softplus(x) >= 0`, which
                    // every x satisfies, into `x >= -27.6` (#1908).
                    let sp = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
                    let pre = increasing_preimage(
                        &tightened,
                        0.0,
                        f64::INFINITY,
                        |s: f64| s + (-(-s).exp_m1()).ln(),
                        |x| lib_up(sp(x)),
                        |x| lib_down(sp(x)).max(0.0),
                    );
                    next.push((args[0], pre));
                }
                MathFunc::Entropy => {
                    // `x*ln(x)` is not monotone: it falls on [0, 1/e] and rises
                    // after. Invert only when the forward input sits inside one
                    // branch; a box straddling 1/e has a preimage that is a
                    // union of two intervals, and the enclosing hull of that
                    // union is the input box itself -- no tightening, so skip
                    // rather than pretend.
                    let inp = node_bounds[args[0].0];
                    if let Some(pre) = entropy_preimage(&inp, &tightened) {
                        next.push((args[0], pre));
                    }
                }
                MathFunc::Centropy => {
                    // `x*ln(x/y)` (#1661): each operand's preimage is projected
                    // with the other operand at its forward box, so each
                    // projection is a superset of the true one.
                    if let [xa, ya] = args[..] {
                        let (xb, yb) = (node_bounds[xa.0], node_bounds[ya.0]);
                        let mut one_branch = false;
                        let px = centropy_x_preimage(&xb, &yb, &tightened, &mut one_branch);
                        var_bounds.note(id, 0, one_branch);
                        if let Some(px) = px {
                            next.push((xa, px));
                        }
                        if let Some(py) = centropy_y_preimage(&xb, &yb, &tightened) {
                            next.push((ya, py));
                        }
                    }
                }
                MathFunc::Erf => {
                    // erf increasing onto (-1, 1); `erfinv` is the guess and the
                    // forward image's bounds on erf verify it.
                    let pre = increasing_preimage(
                        &tightened,
                        -1.0,
                        1.0,
                        erfinv,
                        |x| lib_up(libm::erf(x)),
                        |x| lib_down(libm::erf(x)),
                    );
                    next.push((args[0], pre));
                }
                MathFunc::NormCdf => {
                    let pre = increasing_preimage(
                        &tightened,
                        0.0,
                        1.0,
                        normal::norm_cdf_inverse,
                        |x| lib_up(normal::norm_cdf(x)),
                        |x| lib_down(normal::norm_cdf(x)),
                    );
                    next.push((args[0], pre));
                }
                MathFunc::LogNormCdf => {
                    let pre = increasing_preimage(
                        &tightened,
                        f64::NEG_INFINITY,
                        0.0,
                        normal::log_norm_cdf_inverse,
                        |x| lib_up(normal::log_norm_cdf(x)),
                        |x| lib_down(normal::log_norm_cdf(x)),
                    );
                    next.push((args[0], pre));
                }
                MathFunc::SignedPower(f) => {
                    let pre = increasing_preimage(
                        &tightened,
                        f64::NEG_INFINITY,
                        f64::INFINITY,
                        |y| f.inverse(y),
                        |x| f.range(x, x).1,
                        |x| f.range(x, x).0,
                    );
                    next.push((args[0], pre));
                }
                MathFunc::Sin => {
                    // sin has extrema at pi/2 + k*pi; piece k = [e_k, e_{k+1}] is
                    // increasing for odd k (x = asin(y) + (k+1)*pi) and decreasing
                    // for even k (x = pi - asin(y) + k*pi).
                    let inp = node_bounds[args[0].0];
                    use std::f64::consts::FRAC_PI_2;
                    let pre = trig_piece_preimage(inp, tightened, FRAC_PI_2, |k, ylo, yhi| {
                        let off = k * PI;
                        if k.rem_euclid(2.0) == 1.0 {
                            (
                                ylo.asin() + off + PI,
                                yhi.asin() + off + PI,
                                off.abs() + 2.0 * PI,
                            )
                        } else {
                            (
                                PI - yhi.asin() + off,
                                PI - ylo.asin() + off,
                                off.abs() + 2.0 * PI,
                            )
                        }
                    });
                    if let Some(pre) = pre {
                        next.push((args[0], pre));
                    }
                }
                MathFunc::Cos => {
                    // cos has extrema at k*pi; piece k = [k*pi, (k+1)*pi] is
                    // decreasing for even k (x = acos(y) + k*pi) and increasing for
                    // odd k (x = (k+1)*pi - acos(y)).
                    let inp = node_bounds[args[0].0];
                    let pre = trig_piece_preimage(inp, tightened, 0.0, |k, ylo, yhi| {
                        let off = k * PI;
                        if k.rem_euclid(2.0) == 0.0 {
                            (yhi.acos() + off, ylo.acos() + off, off.abs() + PI)
                        } else {
                            (
                                off + PI - ylo.acos(),
                                off + PI - yhi.acos(),
                                off.abs() + 2.0 * PI,
                            )
                        }
                    });
                    if let Some(pre) = pre {
                        next.push((args[0], pre));
                    }
                }
                MathFunc::Abs if FUNC_ABS.with(|c| c.get()) => {
                    // #2491: `abs` from `.nl` / `dm.abs` arrives as this call, not as
                    // `UnOp::Abs`, and had no backward rule at all, so `16.77*|q| <= 50`
                    // left `q` at its declared box (gastrans velocity rows).
                    let cur = node_bounds[args[0].0];
                    let mut one_branch = false;
                    let new = abs_preimage_hull(&tightened, &cur, &mut one_branch);
                    var_bounds.note(id, 0, one_branch);
                    next.push((args[0], new));
                }
                _ => {
                    // No backward propagation for the remaining functions
                    // (sign, min/max, prod, norm).
                }
            }
        }
        ExprNode::SumOver { terms } => {
            // For a sum t1 + t2 + ... + tn in [lo, hi],
            // each ti in [lo - sum_others_hi, hi - sum_others_lo].
            if terms.len() > LONG_SUM {
                for (t, (others_lo, others_hi)) in
                    terms.iter().zip(sums_of_others(terms, node_bounds))
                {
                    let new = Interval::new(
                        sub_down(tightened.lo, others_hi),
                        sub_up(tightened.hi, others_lo),
                    );
                    next.push((*t, new));
                }
                return;
            }
            for (i, t) in terms.iter().enumerate() {
                // Outward-rounded sums (#1504): the final subtraction is where a
                // residual's terms cancel.
                let mut others_lo = 0.0;
                let mut others_hi = 0.0;
                for (j, s) in terms.iter().enumerate() {
                    if i != j {
                        others_lo = add_down(others_lo, node_bounds[s.0].lo);
                        others_hi = add_up(others_hi, node_bounds[s.0].hi);
                    }
                }
                let new = Interval::new(
                    sub_down(tightened.lo, others_hi),
                    sub_up(tightened.hi, others_lo),
                );
                next.push((*t, new));
            }
        }
        ExprNode::Index { base, .. } => {
            next.push((*base, tightened));
        }
        ExprNode::Sum { operand, .. } => {
            // Handing `tightened` straight to the operand asserts that EVERY element
            // lies in the SUM's interval -- `sum(x) <= 10` implies `x_i <= 10` -- which
            // is false unless every other term is known non-negative. That was the
            // backward half of #1364.
            //
            // The sound inversion uses the operand's own hull. With every element in
            // `[lo, hi]` and the sum in `[L, U]`,
            //     e_i = S - sum_{j != i} e_j  in  [L - (n-1)*hi, U - (n-1)*lo],
            // which collapses to `[L, U]` at `n == 1` (the old rule, where it was
            // right) and stays valid for any wider fold. An unknown `n`, or an
            // arithmetic that goes non-finite, declines to tighten -- the
            // conservative direction.
            let hull = node_bounds[operand.0];
            let preimage =
                sum_backward_preimage(tightened, hull, reduce_counts.get(id.0).copied().flatten());
            if let Some(pre) = preimage {
                next.push((*operand, pre));
            }
        }
        ExprNode::Constant(_)
        | ExprNode::ConstantArray(_, _)
        | ExprNode::Parameter { .. }
        | ExprNode::MatMul { .. } => {}
    }
}

/// Sound backward preimage of `sin`/`cos` over `inp`, given the image `tightened`.
///
/// The function has extrema at `phase + k*pi`, and on piece `k` (between extrema
/// `k` and `k + 1`) it is monotone with the inverse `piece(k, ylo, yhi) ->
/// (lo, hi, scale)`. An extremum computed in f64 is only known to within `err`,
/// so each candidate is classified against the box with that margin:
///
/// * provably interior -- the preimage is a union of intervals: decline;
/// * provably outside -- irrelevant;
/// * within `err` of an endpoint -- *ambiguous*: the strip between the endpoint
///   and the extremum's far error bound may belong to the neighbouring piece, so
///   it is kept whole and hulled with the piece's preimage.
///
/// The piece is read off the midpoint of the box with the ambiguous strips
/// removed, which is at least `err` from every extremum, so the comparison is
/// decided correctly. This replaced an absolute `1e-12` monotonicity slack plus a
/// piece choice from the *untrimmed* midpoint: an extremum within 1e-12 inside
/// an endpoint was accepted as "monotone", the strip beyond it was inverted on
/// the wrong piece and dropped, and `sin(1.570796326794 + 1e-12*n) >= 0.5`
/// tightened `n >= 0` to `n >= 1`, cutting the optimum `n = 0`.
fn trig_piece_preimage(
    inp: Interval,
    tightened: Interval,
    phase: f64,
    piece: impl Fn(f64, f64, f64) -> (f64, f64, f64),
) -> Option<Interval> {
    if !(inp.lo.is_finite() && inp.hi.is_finite()) || inp.hi - inp.lo > PI {
        return None;
    }
    let mag = inp.lo.abs().max(inp.hi.abs()) + 2.0 * PI;
    let err = 8.0 * f64::EPSILON * mag;
    if 8.0 * err >= PI {
        return None;
    }
    let ylo = tightened.lo.clamp(-1.0, 1.0);
    let yhi = tightened.hi.clamp(-1.0, 1.0);
    let k0 = ((inp.lo - phase) / PI).floor() - 1.0;
    let (mut core_lo, mut core_hi) = (inp.lo, inp.hi);
    let (mut strip_lo, mut strip_hi) = (None::<f64>, None::<f64>);
    for i in 0..=5 {
        let e = phase + (k0 + i as f64) * PI;
        if e + err < inp.lo || e - err > inp.hi {
            continue;
        }
        if e - err > inp.lo && e + err < inp.hi {
            return None; // interior extremum: preimage is not one interval
        }
        if (e - inp.lo).abs() <= (e - inp.hi).abs() {
            strip_lo = Some(strip_lo.map_or(e + err, |s: f64| s.max(e + err)));
            core_lo = core_lo.max(e + err);
        } else {
            strip_hi = Some(strip_hi.map_or(e - err, |s: f64| s.min(e - err)));
            core_hi = core_hi.min(e - err);
        }
    }
    if core_lo >= core_hi {
        return None;
    }
    let mid = 0.5 * (core_lo + core_hi);
    let k = ((mid - phase) / PI).floor();
    // `mid` is >= err from every extremum, so `k` must bracket it; check anyway.
    if !(phase + k * PI < mid && mid < phase + (k + 1.0) * PI) {
        return None;
    }
    let (lo, hi, scale) = piece(k, ylo, yhi);
    let mut lo = abs_down(lo, scale);
    let mut hi = abs_up(hi, scale);
    if !(lo.is_finite() && hi.is_finite()) {
        return None;
    }
    if let Some(s) = strip_lo {
        lo = lo.min(inp.lo);
        hi = hi.max(s.min(inp.hi));
    }
    if let Some(s) = strip_hi {
        hi = hi.max(inp.hi);
        lo = lo.min(s.max(inp.lo));
    }
    Some(Interval::new(lo, hi))
}

// ─────────────────────────────────────────────────────────────
// Helper: public constant-value extraction
// ─────────────────────────────────────────────────────────────

impl ExprArena {
    /// Public wrapper for `try_constant_value` (which is private in expr.rs).
    pub fn try_constant_value_pub(&self, id: ExprId) -> Option<f64> {
        match self.get(id) {
            ExprNode::Constant(v) => Some(*v),
            ExprNode::Parameter { value, shape, .. } => {
                if shape.is_empty() || (shape.len() == 1 && shape[0] == 1) {
                    value.first().copied()
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Integrality-aware snapping (binary-indicator propagation)
// ─────────────────────────────────────────────────────────────

/// Integrality margin for snapping FBBT-derived bounds on integer and binary
/// variables. A derived bound must cross an integer by more than this before
/// we round inward, so eps-scale residuals (GDP hull perspective / McCormick
/// noise at integer faces, ~1e-8) cannot fix a variable wrongly and cut off a
/// feasible point. Matches the soundness margin used elsewhere ([`FEAS_TOL`]).
pub(crate) const INTEGRALITY_SNAP_TOL: f64 = FEAS_TOL;

/// Round one FBBT-derived interval inward to integrality.
///
/// For an integer-constrained variable, a continuous lower bound `lo` implies
/// the integer bound `ceil(lo)` and an upper bound `hi` implies `floor(hi)`,
/// since every feasible value is integral. This is always a sound tightening:
/// it can only discard non-integer slack, never a feasible integer point. The
/// `INTEGRALITY_SNAP_TOL` pullback makes it conservative — a bound a hair past
/// an integer is treated as that integer rather than rounded to the next one,
/// so eps-scale residuals can't fix a variable wrongly. `ceil`/`floor` of ±inf
/// stay ±inf, so unbounded sides pass through. An empty input is returned
/// unchanged; a value squeezed to neither 0 nor 1 (for a binary) yields an
/// empty interval — a genuine integer infeasibility the caller detects.
pub(crate) fn snap_integral_interval(iv: Interval) -> Interval {
    // Formal inversion (#907): an already-degenerate interval is returned
    // unchanged rather than fed to `ceil`/`floor`. Pass-through concludes
    // nothing; the caller still applies its own tolerance-aware verdict.
    if iv.is_formally_inverted() {
        return iv;
    }
    Interval::new(
        (iv.lo - INTEGRALITY_SNAP_TOL).ceil(),
        (iv.hi + INTEGRALITY_SNAP_TOL).floor(),
    )
}

/// Undo the integer cuts of one row's exact backward pass that the row widened by
/// [`FEAS_TOL`] does not make too.
///
/// Backward propagation reads the exact rhs, and an inverse function can turn a
/// rounding-size residual into a large bound. On `x**3 + 0.1*y + 0.3*z >= 0.4` the
/// point `x = 0, y = z = 1` misses the row by 5.6e-17 (the double nearest 0.4 is a
/// hair above `0.1 + 0.3`), the cube root of that is 3.8e-6, past
/// [`INTEGRALITY_SNAP_TOL`], and the snap turned it into `x >= 1`: a certified
/// optimum of 1 for `min x`, although `x = 0` is feasible well within the
/// solver's tolerance. Widening the snap tolerance cannot fix that, because the
/// amplification has no bound (`x**k`, `tanh` near 1). The rows are where the
/// tolerance is defined, so the cut is re-derived there, as
/// [`fbbt_sweeps_confirmed`] does for an infeasibility verdict (#2538).
///
/// `row_box` holds the row's variables with their intervals before the pass. A cut
/// that the widened row confirms keeps the exact pass's interval, so a model whose
/// integer cuts are all confirmed propagates exactly as before. The second pass runs
/// only when rounding would exclude an integer the variable still had.
pub(crate) fn drop_unconfirmed_integer_cuts(
    model: &ModelRepr,
    row: &ConstraintRepr,
    row_box: &[(usize, Interval)],
    bounds: &mut [Interval],
    scratch: &mut FwdScratch,
    counts: &[Option<usize>],
) {
    let excludes = |v: usize, prev: &Interval, cur: &Interval| {
        if model.variables[v].var_type == VarType::Continuous {
            return false;
        }
        let (p, c) = (snap_integral_interval(*prev), snap_integral_interval(*cur));
        c.lo > p.lo || c.hi < p.hi
    };
    if !row_box
        .iter()
        .any(|(v, prev)| excludes(*v, prev, &bounds[*v]))
    {
        return;
    }
    let exact: Vec<Interval> = row_box.iter().map(|&(v, _)| bounds[v]).collect();
    for &(v, prev) in row_box {
        bounds[v] = prev;
    }
    let nb = forward_propagate_counted(&model.arena, row.body, bounds, scratch, counts);
    let target = row_output_bound(row.sense, row.rhs, FEAS_TOL);
    backward_propagate_counted(&model.arena, row.body, target, nb, bounds, counts);
    for (&(v, prev), cut) in row_box.iter().zip(exact) {
        let relaxed = bounds[v];
        bounds[v] = cut;
        if !excludes(v, &prev, &cut) {
            continue;
        }
        let (r, c) = (snap_integral_interval(relaxed), snap_integral_interval(cut));
        if r.lo < c.lo {
            bounds[v].lo = relaxed.lo.min(cut.lo);
        }
        if r.hi > c.hi {
            bounds[v].hi = relaxed.hi.max(cut.hi);
        }
    }
}

/// Snap derived bounds to integrality for every integer and binary variable.
///
/// This is what makes FBBT *indicator-aware*. A big-M guard
/// `g(x) ≤ M·(1 − b)` back-propagates an interval onto the binary `b`; snapping
/// that interval to `{0, 1}` fixes `b` whenever the guarded body is forced
/// feasible/infeasible (the backward indicator rule). Once `b` is fixed, the
/// next forward sweep evaluates `M·(1 − b)` exactly, activating or deactivating
/// the guard and tightening the guarded continuous variables (the forward
/// indicator rule).
fn snap_integral_bounds(model: &ModelRepr, var_bounds: &mut [Interval]) {
    for (i, v) in model.variables.iter().enumerate() {
        if v.var_type != VarType::Continuous {
            var_bounds[i] = snap_integral_interval(var_bounds[i]);
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Fixed-point FBBT
// ─────────────────────────────────────────────────────────────

/// Seed a variable BLOCK's FBBT interval from its element-wise bounds.
///
/// The FBBT engine carries **one interval per variable block** (an array
/// variable of `size > 1` is a single `var_bounds` slot). An `Index` node that
/// selects element `k` resolves — in both forward and backward propagation — to
/// this single shared block interval, so the interval must be a valid *outer*
/// bound for **every** element of the block, not any one element's.
///
/// C-31: the previous seed used `v.lb.first()/v.ub.first()` — element 0's bounds
/// — and stamped them onto the whole block. On heterogeneous per-element bounds
/// that interval EXCLUDES feasible points of the other elements: a forward
/// `Index` on element `k != 0` then evaluates against element 0's (wrong)
/// interval, cutting feasible arguments and, on a genuine mismatch, declaring a
/// feasible model infeasible. That collapsed box reaches the certified LP dual
/// bound via `_fbbt_argument_box` (`milp_relaxation.py`), so the envelope built
/// over it can be invalid. Seeding from the element-wise UNION
/// (`min` lower, `max` upper) restores soundness: the block interval then
/// contains every element's feasible interval, so interval arithmetic over it is
/// a superset — FBBT can only *lose* tightening for the block, never cut a
/// feasible point. For a homogeneous block the union equals element 0, so this
/// is a no-op there (no regression for the common case).
pub(crate) fn seed_block_interval(v: &crate::expr::VarInfo) -> Interval {
    Interval::hull(&v.lb, &v.ub)
}

/// Run FBBT to fixed-point on a model with an optional incumbent cutoff.
///
/// When `incumbent_bound` is `Some(bound)`, an additional synthetic constraint
/// is injected: `objective <= bound` (for minimize) or `objective >= bound`
/// (for maximize). This allows FBBT to exploit incumbent information for
/// tighter bounds without LP solves.
///
/// # `bound` is in the MODEL's objective space, not the solver's
///
/// The row is built against `model.objective` under `model.objective_sense`, so
/// `bound` must be the value of the model's *own* objective at the incumbent --
/// `f(x_inc)`, positive-as-written for a maximize. The Python solver, the B&B
/// tree and the LP relaxation rows all carry the objective in the internal
/// *minimization* space (`-f` for a maximize), so a caller holding
/// `tree.incumbent()[1]` must convert before calling in
/// (`discopt.modeling.core.repr_space_cutoff`).
///
/// Passing the internal value for a maximize model builds `f >= -f(x_inc)`,
/// which is *stricter* than valid whenever `f(x_inc) < 0`: it empties boxes that
/// contain the optimum, and because callers consume the empty verdict as a
/// rigorous fathom the tree then certifies a false `optimal` (issue #1373).
///
/// Returns tightened variable bounds (indexed by variable index, not offset).
pub fn fbbt_with_cutoff(
    model: &ModelRepr,
    max_iter: usize,
    tol: f64,
    incumbent_bound: Option<f64>,
) -> Vec<Interval> {
    fbbt_with_cutoff_until(model, max_iter, tol, incumbent_bound, None)
}

/// Number of constraints between deadline polls inside a single FBBT sweep.
/// `Instant::now()` is ~20 ns, so polling every constraint would cost a few
/// milliseconds per sweep on a 100k-row model -- negligible against the propagation
/// itself, but the stride keeps it free on models with many trivial rows.
const FBBT_DEADLINE_POLL_STRIDE: usize = 64;

/// Like [`fbbt_with_cutoff`] but stops once `deadline` passes, returning the bounds
/// tightened so far.
///
/// FBBT is an anytime algorithm: `backward_propagate` only ever *tightens*
/// `var_bounds`, and each constraint's inference is independently valid, so stopping
/// after any prefix of sweeps -- or after any prefix of constraints *within* a sweep
/// -- yields a valid, merely looser box. It is never a fixed point, which FBBT's
/// callers do not require.
///
/// Without this, a single call runs `max_iter` full forward/backward sweeps over
/// every constraint regardless of any budget, and the presolve orchestrator only
/// checks its own budget *between passes*. Two passes overran because of it on
/// `watercontamination0202` (106,711 vars / 107,209 constraints, issue #863), each
/// >90 s against a 7.5 s budget:
///
///   * `fbbt` directly;
///   * `probing`, which polls its deadline once per binary variable but calls `fbbt`
///     twice per binary. That instance has only **7** binaries, so the per-binary
///     poll granularity was ~13 s of unpollable work each -- the poll was there and
///     still could not help.
pub fn fbbt_with_cutoff_until(
    model: &ModelRepr,
    max_iter: usize,
    tol: f64,
    incumbent_bound: Option<f64>,
    deadline: Option<Instant>,
) -> Vec<Interval> {
    let seed: Vec<Interval> = model.variables.iter().map(seed_block_interval).collect();
    let obj_cutoff: Option<(ExprId, Interval)> = incumbent_bound.map(|bound| {
        let output_bound = match model.objective_sense {
            ObjectiveSense::Minimize => Interval::new(f64::NEG_INFINITY, bound),
            ObjectiveSense::Maximize => Interval::new(bound, f64::INFINITY),
        };
        (model.objective, output_bound)
    });
    fbbt_sweeps_confirmed(model, seed, max_iter, tol, obj_cutoff, deadline)
}

/// Run FBBT to fixed-point on a model.
///
/// Returns tightened variable bounds (indexed by variable index, not offset).
pub fn fbbt(model: &ModelRepr, max_iter: usize, tol: f64) -> Vec<Interval> {
    fbbt_until(model, max_iter, tol, None)
}

/// Like [`fbbt`] but stops once `deadline` passes, returning the bounds tightened so
/// far. See [`fbbt_with_cutoff_until`] for why this is sound (FBBT is anytime: it
/// only ever tightens, and each constraint's inference is independently valid) and
/// for the measurement that motivated it (#863).
pub fn fbbt_until(
    model: &ModelRepr,
    max_iter: usize,
    tol: f64,
    deadline: Option<Instant>,
) -> Vec<Interval> {
    // C-31: seed each block from the element-wise union of its bounds (a valid
    // outer bound for every element), NOT element 0 — see `seed_block_interval`.
    let seed: Vec<Interval> = model.variables.iter().map(seed_block_interval).collect();
    fbbt_from_until(model, seed, max_iter, tol, deadline)
}

/// Like [`fbbt_until`] but propagates from the caller's box `seed` (one interval
/// per variable block) instead of the model's declared bounds.
///
/// Probing runs FBBT on the same model with one binary pinned; it used to clone the
/// whole model twice per binary just to write the pinned box into `VarInfo`. This
/// entry point takes the box directly, so the result is identical to
/// `fbbt_until` on such a clone (#2469).
pub fn fbbt_from_until(
    model: &ModelRepr,
    seed: Vec<Interval>,
    max_iter: usize,
    tol: f64,
    deadline: Option<Instant>,
) -> Vec<Interval> {
    debug_assert_eq!(seed.len(), model.variables.len());
    fbbt_sweeps_confirmed(model, seed, max_iter, tol, None, deadline)
}

/// The output interval a constraint row requires of its body, widened by
/// `relax` on each finite side.
///
/// `relax = 0.0` is the exact row (`[rhs, inf)`, `(-inf, rhs]`, `[rhs, rhs]`).
/// `relax > 0` is the row as the solver's feasibility tolerance reads it
/// (#2538): a body within `relax` of its bound is feasible. The widened side is
/// rounded outward, so the interval contains every tolerance-feasible value.
pub(crate) fn row_output_bound(sense: ConstraintSense, rhs: f64, relax: f64) -> Interval {
    if relax == 0.0 {
        return match sense {
            ConstraintSense::Le => Interval::new(f64::NEG_INFINITY, rhs),
            ConstraintSense::Ge => Interval::new(rhs, f64::INFINITY),
            ConstraintSense::Eq => Interval::point(rhs),
        };
    }
    match sense {
        ConstraintSense::Le => Interval::new(f64::NEG_INFINITY, add_up(rhs, relax)),
        ConstraintSense::Ge => Interval::new(sub_down(rhs, relax), f64::INFINITY),
        ConstraintSense::Eq => Interval::new(sub_down(rhs, relax), add_up(rhs, relax)),
    }
}

/// Run the sweep FBBT and, if it proves the box empty, confirm the verdict
/// against the tolerance-relaxed rows before returning it (#2538).
///
/// # Why a verdict needs confirming
///
/// The emptiness test on a row allows [`FEAS_TOL`], but backward propagation
/// tightens against the *exact* rhs. The two do not compose. On a row that is
/// tight at a box corner and only feasible within tolerance (a model that is
/// infeasible in exact arithmetic by, say, 1e-9), each sweep propagates the
/// exact rhs, and with the variable in two terms pulling in opposite directions
/// (`a*y*y - b*y >= rhs`) the cut grows by a factor of about `2*a*u/b` per sweep
/// until the row misses by more than `FEAS_TOL` and the box is declared empty.
/// That is a sound verdict in exact arithmetic, but it certifies `infeasible`
/// on a model whose point the solver's own 1e-6 contract (and `verify_point`)
/// accepts, and an unused integer variable flipped the same model between
/// certified `optimal` and certified `infeasible`.
///
/// The verdict therefore stands only when propagation against the rows widened
/// by [`FEAS_TOL`] (see [`row_output_bound`]) also empties the box, from the
/// same seed. The relaxed propagation is a sound enclosure of every point whose
/// violation is at most `FEAS_TOL`, so it can only prove emptiness when no such
/// point exists in the seed. When it does not confirm, its box is returned: it
/// contains every tolerance-feasible point (and, a fortiori, every exactly
/// feasible one), so it is a valid -- merely looser -- FBBT result.
///
/// Two more strict outcomes are re-derived the same way, because each is a
/// refutation deferred to the next consumer: a box with any formally inverted
/// interval ([`any_formally_inverted`], including a sub-`FEAS_TOL` crossing),
/// and, for a run that hit `max_iter` (its last sweep's cuts were never tested),
/// a box that some row refutes ([`rows_refute`]). Any other
/// strict result -- and any run stopped by the deadline -- is returned
/// unchanged, so this is bound-neutral on every model whose strict FBBT box is
/// neither refuted nor crossed. The third is a box with a bound that grew out of a cut
/// within the tolerance ([`Growth`]): the same as above, but with other points of the row
/// far away, so that the box never became empty. The fourth is a box where a row misses by less
/// than the tolerance everywhere ([`row_missed`]). The objective cutoff row is not relaxed: it is an incumbent bound,
/// not a constraint, and a box whose every point is no better than the
/// incumbent may be fathomed whatever the feasibility tolerance.
fn fbbt_sweeps_confirmed(
    model: &ModelRepr,
    seed: Vec<Interval>,
    max_iter: usize,
    tol: f64,
    obj_cutoff: Option<(ExprId, Interval)>,
    deadline: Option<Instant>,
) -> Vec<Interval> {
    // #2469: one table per call, shared by both runs and the row check.
    let counts = reduce_count_table(&model.arena);
    let (strict, end, grown) = fbbt_sweeps(
        model,
        seed.clone(),
        max_iter,
        tol,
        obj_cutoff,
        deadline,
        0.0,
        &counts,
    );
    let suspect = match end {
        SweepEnd::Refuted => true,
        // Past the deadline there is no budget for a second run; the box is a
        // valid FBBT result of the exact rows, as it always was.
        SweepEnd::Deadline if grown => return seed,
        SweepEnd::Deadline => false,
        SweepEnd::Converged => grown || any_formally_inverted(&strict),
        // Stopped mid-tightening: the last sweep's cuts were never checked.
        SweepEnd::MaxIter => {
            grown || any_formally_inverted(&strict) || rows_refute(model, &strict, &counts)
        }
    };
    if !suspect {
        return strict;
    }
    fbbt_sweeps(
        model, seed, max_iter, tol, obj_cutoff, deadline, FEAS_TOL, &counts,
    )
    .0
}

/// Whether any interval of a box is formally inverted (`lo > hi`), however
/// slightly (#2538).
///
/// Not an emptiness verdict (see [`Interval::is_formally_inverted`]); it is the
/// trigger for re-deriving a *strict* FBBT box against the tolerance-relaxed
/// rows. Exact-rhs propagation that crosses a variable's bounds has, up to
/// rounding, emptied it, and the crossing can sit below [`FEAS_TOL`] while the
/// tolerance-feasible points lie outside both endpoints: measured on
/// `a*y**3 - b*y**2 >= rhs + 1e-12` (a=0.6527, b=0.9285, y <= U=2.912465),
/// root FBBT returned `y` in `[2.91246518, 2.91246483]`, 5.9e-7 below `U`, where
/// every point misses the row by 6.6e-6, and the root presolve certified the
/// model infeasible. A relaxed box encloses every tolerance-feasible point, so a
/// crossing in *it* does mean there is none.
pub(crate) fn any_formally_inverted(bounds: &[Interval]) -> bool {
    bounds.iter().any(Interval::is_formally_inverted)
}

/// Cuts that grow out of one within the tolerance (#2538).
///
/// `100 x y = -50` and `0.001 y - 3 x = 6.00025` hold at `(-2, 0.25)` but for the rounding of
/// the second row, and at `(-8e-5, 6000)`. With `x >= -2` and `y >= 0.25` the first cut of `y`
/// is by 3e-13, and each round of the two rows makes it 24,000 times larger, until only the
/// other point is left: a certified minimum of `x` of -8e-5. A cut that small says nothing, as
/// what it removes is feasible within [`FEAS_TOL`], and nor does what grows from it.
#[derive(Default)]
pub(crate) struct Growth {
    /// By variable and side: the bound before the first cut that small, and the cut.
    first: HashMap<(usize, bool), (f64, f64)>,
}

impl Growth {
    /// A cut so many times the first one has grown. One that settles does not get there: the
    /// steps to a fixed point add up to `1 / (1 - r)` of the first where each is `r` times the
    /// one before.
    const TIMES: f64 = 100.0;

    /// Variable `v` was cut from `old` to `new`.
    pub(crate) fn see(&mut self, v: usize, old: &Interval, new: &Interval) {
        for (upper, old, new) in [(false, old.lo, new.lo), (true, old.hi, new.hi)] {
            let cut = (new - old).abs();
            if cut > 0.0 && cut <= FEAS_TOL * old.abs().max(1.0) {
                self.first.entry((v, upper)).or_insert((old, cut));
            }
        }
    }

    /// Whether a bound of the box grew out of such a cut.
    pub(crate) fn any(&self, bounds: &[Interval]) -> bool {
        self.first.iter().any(|(&(v, upper), &(old, cut))| {
            let now = if upper { bounds[v].hi } else { bounds[v].lo };
            (now - old).abs() > (Self::TIMES * cut).max(FEAS_TOL * old.abs().max(1.0))
        })
    }
}

/// How [`fbbt_sweeps`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SweepEnd {
    /// A sweep moved no bound by `tol` or more.
    Converged,
    /// A row (or the cutoff) was violated beyond [`FEAS_TOL`]; every bound is
    /// [`Interval::empty`].
    Refuted,
    /// `max_iter` sweeps ran without converging.
    MaxIter,
    /// The deadline passed.
    Deadline,
}

/// What a row may miss by in all of a box that is used as it is, relative to a side above 1: a
/// tenth of what the searches allow a row before they call a box empty (`FARKAS_ROBUST_TOL`).
/// The constants of a row can miss by a rounding whatever the box is, as in `hda` of MINLPLib
/// by 1.7e-16, and that says nothing of the cuts.
const MISSED: f64 = 1e-9;

/// Whether a row with these values of its body misses `side`, its exact output interval, in all
/// of the box, by more than [`MISSED`].
///
/// That is no verdict, as the miss may be below [`FEAS_TOL`]. But in a box without a point that
/// keeps the exact rows the cuts say nothing: it is as one with a crossed interval
/// ([`any_formally_inverted`]), though no interval of it has crossed. With `x >= -1`, the row
/// `x + 1.0000000000045521 = log1p(tanh(norm_cdf(6.82 x)))` holds at `-1` but for the last digit
/// of the number, 1.1e-16. The right side is 4.6e-12 there, so that digit is 2.4e-5 of it, and
/// the strict cut is `x >= -0.9999995`. There the right side is still about 0 and the left one
/// 5e-7. A search that allows a row 1e-8 found that box empty, and with it all values near
/// `x = -1`: a certified optimum that was 0.03 off.
pub(crate) fn row_missed(body: &Interval, side: &Interval) -> bool {
    let both = body.intersect(side);
    both.is_empty_beyond(MISSED * both.lo.abs().min(both.hi.abs()).max(1.0))
}

/// Whether some constraint row, forward-evaluated over `bounds`, misses its exact output interval
/// ([`row_missed`]), or some bound is itself empty beyond [`FEAS_TOL`] (#2538).
///
/// A propagation that stops before its fixed point (an iteration or visit cap)
/// returns cuts that no row was checked against. Against the exact rhs those
/// cuts can leave a box that is not empty yet holds no point within tolerance
/// of feasibility, which the next consumer then refutes. Engines run this on
/// such a box and, when it is true, re-derive it against the relaxed rows.
///
/// This is a cheap necessary test, not a consistency proof: interval
/// dependency (`y` twice in `a*y*y - b*y`) can hide a miss that one more
/// backward sweep would expose. `counts` is [`reduce_count_table`] of the
/// model's arena.
pub(crate) fn rows_refute(
    model: &ModelRepr,
    bounds: &[Interval],
    counts: &[Option<usize>],
) -> bool {
    if any_empty_beyond(bounds, FEAS_TOL) {
        return true;
    }
    let mut scratch = FwdScratch::new();
    model.constraints.iter().any(|c| {
        let nb = forward_propagate_counted(&model.arena, c.body, bounds, &mut scratch, counts);
        row_missed(&nb[c.body.0], &row_output_bound(c.sense, c.rhs, 0.0))
    })
}

/// The sweep FBBT kernel shared by [`fbbt_with_cutoff_until`] and
/// [`fbbt_from_until`]: up to `max_iter` forward/backward sweeps over every
/// constraint (and the optional objective cutoff row), from `seed`.
///
/// `relax` widens each constraint's output interval for backward propagation
/// (see [`row_output_bound`]); `0.0` is the exact row. The emptiness test is
/// the same either way: the forward body against the *exact* row, allowing
/// [`FEAS_TOL`]. Returns the box, or every bound set to [`Interval::empty`] once
/// a row is violated beyond `FEAS_TOL`; and whether a bound of it is a [`Growth`] or a row was
/// missed in all of a box ([`row_missed`]).
#[allow(clippy::too_many_arguments)]
fn fbbt_sweeps(
    model: &ModelRepr,
    seed: Vec<Interval>,
    max_iter: usize,
    tol: f64,
    obj_cutoff: Option<(ExprId, Interval)>,
    deadline: Option<Instant>,
    relax: f64,
    counts: &[Option<usize>],
) -> (Vec<Interval>, SweepEnd, bool) {
    let n_vars = model.variables.len();
    let mut var_bounds = seed;
    let mut growth = Growth::default();
    // Whether a row missed in all of a box ([`row_missed`]). It does then in all smaller ones.
    let mut missed = false;
    // One buffer for the whole call, not one per constraint per sweep.
    let mut scratch = FwdScratch::new();
    // Rows already widened by `relax` need no second look at their integer cuts.
    let check_integers = relax == 0.0
        && model
            .variables
            .iter()
            .any(|v| v.var_type != VarType::Continuous);
    let mut row_box: Vec<(usize, Interval)> = Vec::new();
    // #1979: the bodies (and objective) holding a function with a domain.
    let domain_roots: Vec<ExprId> = if sign_domain_for_walk() {
        model
            .constraints
            .iter()
            .map(|c| c.body)
            .chain(std::iter::once(model.objective))
            .filter(|&r| has_function_domain(&model.arena, r))
            .collect()
    } else {
        Vec::new()
    };

    for _ in 0..max_iter {
        if crate::clock::over(deadline) {
            let grown = missed || growth.any(&var_bounds);
            return (var_bounds, SweepEnd::Deadline, grown);
        }
        let old_bounds = var_bounds.clone();

        for (ci, constr) in model.constraints.iter().enumerate() {
            // A single sweep over a 100k-row model is itself far longer than a tight
            // budget, so poll within the sweep as well (#863).
            if ci % FBBT_DEADLINE_POLL_STRIDE == 0 && crate::clock::over(deadline) {
                let grown = missed || growth.any(&var_bounds);
                return (var_bounds, SweepEnd::Deadline, grown);
            }
            forward_propagate_counted(&model.arena, constr.body, &var_bounds, &mut scratch, counts);
            if check_integers {
                scratch.snapshot_row_vars(&model.arena, &var_bounds, &mut row_box);
            }
            let node_bounds: &[Interval] = &scratch.bounds;

            // Check feasibility: if the forward bound is incompatible with the
            // constraint beyond the feasibility tolerance, the box is empty.
            let output_bound = row_output_bound(constr.sense, constr.rhs, 0.0);
            let body_bound = node_bounds[constr.body.0];
            if body_bound
                .intersect(&output_bound)
                .is_empty_beyond(FEAS_TOL)
            {
                for b in &mut var_bounds {
                    *b = Interval::empty();
                }
                return (var_bounds, SweepEnd::Refuted, false);
            }
            missed |= relax == 0.0 && row_missed(&body_bound, &output_bound);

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
                &mut var_bounds,
                counts,
            );
            if check_integers {
                drop_unconfirmed_integer_cuts(
                    model,
                    constr,
                    &row_box,
                    &mut var_bounds,
                    &mut scratch,
                    counts,
                );
            }
        }

        // Propagate the objective cutoff constraint.
        if let Some((obj_expr, ref cutoff_bound)) = obj_cutoff {
            let node_bounds = forward_propagate_counted(
                &model.arena,
                obj_expr,
                &var_bounds,
                &mut scratch,
                counts,
            );
            let obj_bound = node_bounds[obj_expr.0];
            if obj_bound.intersect(cutoff_bound).is_empty_beyond(FEAS_TOL) {
                for b in &mut var_bounds {
                    *b = Interval::empty();
                }
                return (var_bounds, SweepEnd::Refuted, false);
            }
            backward_propagate_counted(
                &model.arena,
                obj_expr,
                *cutoff_bound,
                node_bounds,
                &mut var_bounds,
                counts,
            );
        }

        // #1979: function domains of every body and the objective (flag-gated;
        // `domain_roots` is empty when the flag is off).
        for &root in &domain_roots {
            let nb =
                forward_propagate_counted(&model.arena, root, &var_bounds, &mut scratch, counts);
            impose_function_domains_counted(&model.arena, root, nb, &mut var_bounds, counts);
        }

        // Snap derived bounds to integrality (indicator-aware propagation).
        // Done before the convergence check so a freshly-fixed binary is fed
        // back into the next forward sweep within this same call.
        snap_integral_bounds(model, &mut var_bounds);

        let mut max_change = 0.0_f64;
        for i in 0..n_vars {
            let dlo = (var_bounds[i].lo - old_bounds[i].lo).abs();
            let dhi = (var_bounds[i].hi - old_bounds[i].hi).abs();
            max_change = max_change.max(dlo).max(dhi);
            if relax == 0.0 {
                growth.see(i, &old_bounds[i], &var_bounds[i]);
            }
        }
        if max_change < tol {
            let grown = missed || growth.any(&var_bounds);
            return (var_bounds, SweepEnd::Converged, grown);
        }
    }

    let grown = missed || growth.any(&var_bounds);
    (var_bounds, SweepEnd::MaxIter, grown)
}

/// The #2538 model, shared by the FBBT, fixed-point and probing tests.
#[cfg(test)]
pub(crate) mod issue_2538 {
    use crate::expr::*;

    /// `a*y*y - b*y` at `y = U`, the row's tight corner.
    pub const A: f64 = 5.0;
    pub const B: f64 = 0.53;
    pub const U: f64 = 3.83;

    /// `A*y*y - B*y + k*w >= (A*U*U - B*U) + d`, `y` in `[0.76, U]`, and a
    /// second variable `w` of type `w_type` in `[0, w_ub]` (unused when
    /// `k == 0`). With `k == 0` the only candidate is `y = U`, where the row
    /// misses by `d` (in doubles); for `0 < d <= 1e-6` that point is feasible
    /// within the 1e-6 tolerance and infeasible in exact arithmetic.
    pub fn model(d: f64, w_type: VarType, w_ub: f64, k: f64) -> ModelRepr {
        let mut arena = ExprArena::new();
        let y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let w = arena.add(ExprNode::Variable {
            name: "w".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let ca = arena.add(ExprNode::Constant(A));
        let cb = arena.add(ExprNode::Constant(B));
        let yy = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: y,
            right: y,
        });
        let t1 = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: ca,
            right: yy,
        });
        let t2 = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: cb,
            right: y,
        });
        let mut body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: t1,
            right: t2,
        });
        if k != 0.0 {
            let ck = arena.add(ExprNode::Constant(k));
            let kw = arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: ck,
                right: w,
            });
            body = arena.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: body,
                right: kw,
            });
        }
        let var = |name: &str, index: usize, var_type: VarType, lo: f64, hi: f64| VarInfo {
            name: name.into(),
            var_type,
            offset: index,
            size: 1,
            shape: vec![],
            lb: vec![lo],
            ub: vec![hi],
        };
        ModelRepr {
            arena,
            objective: y,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Ge,
                rhs: (A * U * U - B * U) + d,
                name: Some("c2538".into()),
            }],
            variables: vec![
                var("y", 0, VarType::Continuous, 0.76, U),
                var("w", 1, w_type, 0.0, w_ub),
            ],
            n_vars: 2,
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────
// entropy(x) = x*ln(x): interval rules
// ─────────────────────────────────────────────────────────────

/// Minimizer of `x*ln(x)`.
const ENTROPY_ARGMIN: f64 = 0.367_879_441_171_442_33; // 1/e
/// Minimum value of `x*ln(x)`, `-1/e`.
const ENTROPY_MIN: f64 = -0.367_879_441_171_442_33;

/// Outward margin on an inverted `entropy` endpoint, absorbing the rounding of
/// `x*ln(x)` in the bisection below. Applied to the *preimage*, so it can only
/// widen the interval -- never cut a feasible point out of the box.
const ENTROPY_INV_MARGIN: f64 = 1e-9;

/// Forward interval enclosure of `entropy([lo, hi])`.
///
/// Mirrors `_relax/convexity/interval.py::entropy` up to the `XLOG_FLOOR` clamp
/// and this module's usual absence of outward rounding, including the
/// continuous extension `f(0) = 0` that makes a site-fraction box starting at 0
/// enclose finitely (#1242). `lo < 0` is outside the domain and abstains.
///
/// "Exactly" would be too strong, in two ways, and a differential test written
/// against that word would report both as bugs:
///
/// 1. This rule computes through [`expr::xlogx`], which floors its argument at
///    `XLOG_FLOOR = 1e-300`; the Python rule uses the exact continuous
///    extension with no floor. They agree at 0 and everywhere at or above
///    1e-300, and differ on `x` in `(0, 1e-300)` -- at `x = 1e-310` this
///    returns `1e-310*ln(1e-300)`, about 2.4e-309 ABOVE the true image.
/// 2. The Python rule rounds its endpoints outward; this one does not. That is
///    the convention throughout this module (`interval_exp`, `interval_log`,
///    `interval_sqrt`, ... are all bare `Interval::new`), not something new
///    here, but it does mean the Python enclosure is ~1 ULP wider on each side.
fn entropy_interval(a: &Interval) -> Interval {
    if a.lo < 0.0 {
        return Interval::new(f64::NEG_INFINITY, f64::INFINITY);
    }
    let f_lo = xlogx(a.lo);
    let f_hi = xlogx(a.hi);
    let lo = if a.lo <= ENTROPY_ARGMIN && a.hi >= ENTROPY_ARGMIN {
        ENTROPY_MIN
    } else {
        f_lo.min(f_hi)
    };
    // Outward (#1504): `xlogx` is a libm composite, and `ENTROPY_MIN` is -1/e
    // rounded to nearest.
    Interval::new(lib_down(lo), lib_up(f_lo.max(f_hi)))
}

/// Outward enclosure of `x*ln(x/y)` at one point of its domain (`x >= 0`,
/// `y > 0`, both finite), as `(lo, hi)`.
///
/// The error is absolute at scale `x`: `ln` of a ratio carrying a relative
/// rounding error `u` is off by about `u`, times `x`, plus `ln`'s own relative
/// error on `|ln(x/y)|`. `abs_down`/`abs_up` widen by `LIB_ULPS * eps * (|v| +
/// scale)`, so `scale = 4x` covers the quotient, the log, and the product. When
/// the quotient leaves the normal range (`x/y` under- or overflows) the log is
/// taken as `ln x - ln y`, whose error scales with `x*(|ln x| + |ln y|)`.
fn centropy_point(x: f64, y: f64) -> (f64, f64) {
    if x == 0.0 {
        return (0.0, 0.0); // the limit, exactly
    }
    let q = x / y;
    let (l, scale) = if q.is_normal() {
        (q.ln(), 4.0 * x)
    } else {
        let (lx, ly) = (x.ln(), y.ln());
        (lx - ly, 4.0 * x * (1.0 + lx.abs() + ly.abs()))
    };
    let v = x * l;
    (abs_down(v, scale), abs_up(v, scale))
}

/// Forward enclosure of `centropy(x, y) = x*ln(x/y)` over the box `a x b` (#1661).
///
/// On `x >= 0, y > 0` the function is decreasing in `y` (`d/dy = -x/y <= 0`)
/// and convex in `x`, so over the box
///
/// * the maximum is at `y = b.lo` and an endpoint of `a`;
/// * the minimum is at `y = b.hi`: `-b.hi/e` when the minimizer `x = b.hi/e`
///   lies in `a`, else the smaller endpoint value. `-b.hi/e` is also the
///   unconstrained minimum over `x >= 0`, so taking it when the minimizer is
///   only *near* `a` is still a valid lower bound -- the membership test is
///   widened rather than risk misclassifying by a rounding.
///
/// Outside the domain, or with an unbounded operand, the enclosure is the
/// whole line: sound, and the honest answer.
fn centropy_interval(a: &Interval, b: &Interval) -> Interval {
    let whole = Interval::new(f64::NEG_INFINITY, f64::INFINITY);
    let finite = a.lo.is_finite() && a.hi.is_finite() && b.lo.is_finite() && b.hi.is_finite();
    if !finite || a.lo < 0.0 || b.lo <= 0.0 || a.lo > a.hi || b.lo > b.hi {
        return whole;
    }
    let (_, hi_l) = centropy_point(a.lo, b.lo);
    let (_, hi_h) = centropy_point(a.hi, b.lo);
    let hi = hi_l.max(hi_h);
    let argmin = b.hi * ENTROPY_ARGMIN;
    let near = 8.0 * f64::EPSILON * argmin;
    let lo = if a.lo <= argmin + near && a.hi >= argmin - near {
        lib_down(-argmin)
    } else {
        let (lo_l, _) = centropy_point(a.lo, b.hi);
        let (lo_h, _) = centropy_point(a.hi, b.hi);
        lo_l.min(lo_h)
    };
    if lo.is_nan() || hi.is_nan() {
        return whole;
    }
    Interval::new(lo, hi)
}

/// The angles `atan2(y, x)` of the points of a box. Where that is on one side of the origin, away
/// from the jump at `y = 0, x < 0`, the ends are at corners: a ray from the origin that only
/// touches a box does so at a corner.
pub(crate) fn atan2_interval(y: &Interval, x: &Interval) -> Interval {
    let (mut lo, mut hi) = (-std::f64::consts::PI, std::f64::consts::PI);
    if (x.lo > 0.0 || y.lo > 0.0 || y.hi < 0.0) && y.lo <= y.hi && x.lo <= x.hi {
        let corners = [(y.lo, x.lo), (y.lo, x.hi), (y.hi, x.lo), (y.hi, x.hi)];
        let angles = corners.map(|(y, x)| y.atan2(x));
        lo = angles.into_iter().fold(f64::INFINITY, f64::min);
        hi = angles.into_iter().fold(f64::NEG_INFINITY, f64::max);
    }
    Interval::new(lib_down_exact0(lo), lib_up_exact0(hi))
}

/// Whether `x*ln(x/y)` is defined on the whole box with finite bounds.
fn centropy_box_ok(a: &Interval, b: &Interval) -> bool {
    a.lo.is_finite()
        && a.hi.is_finite()
        && b.lo.is_finite()
        && b.hi.is_finite()
        && a.lo >= 0.0
        && b.lo > 0.0
        && a.lo <= a.hi
        && b.lo <= b.hi
}

/// Absolute error bound on `xlogx(t)` for `t <= tmax`, used to shift a bisection
/// target outward so the inverted endpoint cannot land inside the true preimage.
/// `1e-290` covers the `XLOG_FLOOR` clamp below `t = 1e-300`.
fn xlogx_err_scale(tmax: f64) -> f64 {
    4.0 * tmax * (1.0 + tmax.max(XLOG_FLOOR).ln().abs()) + 1e-290
}

/// Bracket margin for classifying a box against the minimizer `1/e`.
const CENTROPY_BRANCH_TOL: f64 = 1e-12;

/// `x`-projection of `{(x, y) in a x b : centropy(x, y) in out}` (#1661).
///
/// With `t = x/y`, `centropy(x, y) = y*h(t)` for `h(t) = t*ln(t)`. Because the
/// function decreases in `y`, `x` is feasible iff `f(x, b.hi) <= out.hi` and
/// `f(x, b.lo) >= out.lo`:
///
/// * `h(x/b.hi) <= out.hi/b.hi` is a sublevel set of the convex `h`: an
///   interval, bounded on each side by the inverse on that monotone branch;
/// * `h(x/b.lo) >= out.lo/b.lo` is a superlevel set: the complement of an
///   interval, which bounds `x` only when one of its two pieces misses `a`.
///
/// Each bisection target is shifted outward by the error bound of `xlogx`, so
/// the root it returns lies outside the true preimage, and the back-scaling to
/// `x` is rounded outward. `None` when nothing tightens or the box is off the
/// domain.
///
/// Sets `one_branch` where one of two pieces misses the box.
fn centropy_x_preimage(
    a: &Interval,
    b: &Interval,
    out: &Interval,
    one_branch: &mut bool,
) -> Option<Interval> {
    if !centropy_box_ok(a, b) || out.lo.is_nan() || out.hi.is_nan() {
        return None;
    }
    let (mut lo, mut hi) = (a.lo, a.hi);
    let argmin_lo = ENTROPY_ARGMIN * (1.0 - CENTROPY_BRANCH_TOL);
    let argmin_hi = ENTROPY_ARGMIN * (1.0 + CENTROPY_BRANCH_TOL);
    if out.hi.is_finite() {
        let yh = b.hi;
        let (tlo, thi) = (a.lo / yh, a.hi / yh);
        let c = abs_up(out.hi / yh, xlogx_err_scale(lib_up(thi)));
        if c < ENTROPY_MIN * (1.0 + CENTROPY_BRANCH_TOL) {
            return None; // empty preimage: report nothing, let emptiness surface elsewhere
        }
        if thi > argmin_lo {
            // Sublevel set's right end, on the increasing branch.
            let inp = Interval::new(tlo.max(argmin_lo), thi);
            let t2 = entropy_inv(c, &inp, true)?;
            hi = hi.min(lib_up(lib_up(t2 + ENTROPY_INV_MARGIN) * yh));
        }
        if tlo < argmin_hi {
            // Left end, on the decreasing branch.
            let inp = Interval::new(tlo, thi.min(argmin_hi));
            let t1 = entropy_inv(c, &inp, false)?;
            lo = lo.max(lib_down(lib_down(t1 - ENTROPY_INV_MARGIN).max(0.0) * yh));
        }
    }
    if out.lo.is_finite() {
        let yl = b.lo;
        let (tlo, thi) = (a.lo / yl, a.hi / yl);
        let scale = xlogx_err_scale(lib_up(thi));
        let d = abs_down(out.lo / yl, scale);
        if d > ENTROPY_MIN * (1.0 - CENTROPY_BRANCH_TOL) {
            // `{h >= d}` = `[0, s1] u [s2, inf)` with s1 < 1/e < s2. A piece that
            // misses the box drops out; the other bounds `x`.
            // `[0, s1]` meets the box iff `tlo <= s1`, i.e. `tlo` is left of 1/e
            // and `h(tlo) >= d`; `[s2, inf)` meets it iff `thi >= s2`. Decided on
            // values rounded up, so a piece is dropped only when it surely
            // misses (s1 can sit far closer to 1/e than the branch tolerance).
            let left_empty = tlo >= argmin_hi || abs_up(xlogx(tlo), scale) < d;
            let right_empty = thi <= argmin_lo || abs_up(xlogx(thi), scale) < d;
            if left_empty && right_empty {
                return None; // empty preimage
            }
            *one_branch |= left_empty != right_empty;
            if left_empty {
                let inp = Interval::new(tlo.max(argmin_lo), thi);
                let s2 = entropy_inv(d, &inp, true)?;
                lo = lo.max(lib_down(lib_down(s2 - ENTROPY_INV_MARGIN).max(0.0) * yl));
            } else if right_empty {
                let inp = Interval::new(tlo, thi.min(argmin_hi));
                let s1 = entropy_inv(d, &inp, false)?;
                hi = hi.min(lib_up(lib_up(s1 + ENTROPY_INV_MARGIN) * yl));
            }
        }
    }
    if lo > a.lo || hi < a.hi {
        Some(Interval::new(lo, hi))
    } else {
        None
    }
}

/// `x*exp(-c/x)`, the `y` at which `centropy(x, y) = c`, rounded outward in the
/// direction `up`.
///
/// `up = true` bounds `{y : f(x, y) >= c}` from above, `up = false` bounds
/// `{y : f(x, y) <= c}` from below. At `x = 0` the value is `0` for every `y`,
/// so the answer is all-or-nothing rather than the `x -> 0` limit (which would
/// be wrong at `c = 0`, where it is `0` but every `y` qualifies): `+inf` when
/// every `y` qualifies (`up`) or none does (`!up`), else `0`.
fn centropy_y_root(x: f64, c: f64, up: bool) -> f64 {
    if x == 0.0 {
        let all = if up { c <= 0.0 } else { c >= 0.0 };
        return if all == up { f64::INFINITY } else { 0.0 };
    }
    let z = -c / x;
    let v = x * z.exp();
    // `z` carries a relative error of ~1 ulp, which `exp` turns into a relative
    // error of `|z|` ulps; `exp` and the product add a few more.
    let rel = LIB_ULPS * f64::EPSILON * (2.0 + z.abs());
    if up {
        next_up(v + rel * v.abs())
    } else {
        next_down(v - rel * v.abs()).max(0.0)
    }
}

/// `y`-projection of `{(x, y) in a x b : centropy(x, y) in out}` (#1661).
///
/// For fixed `x > 0`, `centropy` falls monotonically in `y`, so
/// `f <= out.hi` iff `y >= g(x; out.hi)` and `f >= out.lo` iff
/// `y <= g(x; out.lo)` with `g(x; c) = x*exp(-c/x)`. Projecting over `x` in `a`
/// takes the minimum of the first and the maximum of the second. `g(.; c)` is
/// increasing for `c >= 0`; for `c < 0` it falls to its minimum `-c*e` at
/// `x = -c` and rises after, so its maximum is at an endpoint.
fn centropy_y_preimage(a: &Interval, b: &Interval, out: &Interval) -> Option<Interval> {
    if !centropy_box_ok(a, b) || out.lo.is_nan() || out.hi.is_nan() {
        return None;
    }
    let (mut lo, mut hi) = (b.lo, b.hi);
    if out.hi.is_finite() {
        let c = out.hi;
        let xs = if c >= 0.0 {
            a.lo
        } else {
            (-c).clamp(a.lo, a.hi)
        };
        let g = centropy_y_root(xs, c, false);
        if g.is_finite() {
            lo = lo.max(g);
        }
    }
    if out.lo.is_finite() {
        let c = out.lo;
        // Increasing for `c > 0`, unimodal-down for `c < 0`, and `x = 0` is a
        // jump at `c <= 0`: the endpoint maximum covers all three.
        let g = centropy_y_root(a.lo, c, true).max(centropy_y_root(a.hi, c, true));
        if g.is_finite() {
            hi = hi.min(g);
        }
    }
    if lo > b.lo || hi < b.hi {
        Some(Interval::new(lo, hi))
    } else {
        None
    }
}

/// Preimage of `out` under `entropy`, restricted to the forward box `inp`.
///
/// Returns `None` when no sound tightening is available: `inp` outside the
/// domain, or straddling the minimizer `1/e` (where the preimage is a union of
/// two intervals whose hull is `inp` itself).
fn entropy_preimage(inp: &Interval, out: &Interval) -> Option<Interval> {
    if inp.lo < 0.0 || !inp.lo.is_finite() || !inp.hi.is_finite() || inp.lo > inp.hi {
        return None;
    }
    if inp.hi <= ENTROPY_ARGMIN {
        // Decreasing branch: f(lo) >= f(hi), so the preimage of [out.lo, out.hi]
        // is [f^-1(out.hi), f^-1(out.lo)] with the decreasing inverse.
        let lo = entropy_inv(out.hi, inp, false)?;
        let hi = entropy_inv(out.lo, inp, false)?;
        Some(Interval::new(
            lo - ENTROPY_INV_MARGIN,
            hi + ENTROPY_INV_MARGIN,
        ))
    } else if inp.lo >= ENTROPY_ARGMIN {
        // Increasing branch.
        let lo = entropy_inv(out.lo, inp, true)?;
        let hi = entropy_inv(out.hi, inp, true)?;
        Some(Interval::new(
            lo - ENTROPY_INV_MARGIN,
            hi + ENTROPY_INV_MARGIN,
        ))
    } else {
        None
    }
}

/// Solve `xlogx(t) = y` for `t` in the monotone box `inp`, by bisection.
///
/// `increasing` says which branch `inp` lies on. A target outside
/// `entropy(inp)` is clamped to the nearer endpoint of `inp`, which is the
/// correct preimage endpoint for a monotone function on a closed box.
///
/// Bisection is used rather than a Lambert-W: the root is bracketed by
/// construction, every iteration keeps the bracket, and 200 halvings drive it
/// to the last representable digit -- a rigorous enclosure, not a fitted
/// approximation. The caller widens by [`ENTROPY_INV_MARGIN`] on top.
fn entropy_inv(y: f64, inp: &Interval, increasing: bool) -> Option<f64> {
    if y.is_nan() {
        return None;
    }
    let (mut a, mut b) = (inp.lo, inp.hi);
    let (fa, fb) = (xlogx(a), xlogx(b));
    // Endpoint values bracket the whole attainable range on a monotone branch.
    let (ylo, yhi) = if increasing { (fa, fb) } else { (fb, fa) };
    if y <= ylo {
        return Some(if increasing { a } else { b });
    }
    if y >= yhi {
        return Some(if increasing { b } else { a });
    }
    for _ in 0..200 {
        let mid = 0.5 * (a + b);
        if mid <= a || mid >= b {
            break; // adjacent floats: bracket is as tight as f64 allows
        }
        let fm = xlogx(mid);
        let go_right = if increasing { fm < y } else { fm > y };
        if go_right {
            a = mid;
        } else {
            b = mid;
        }
    }
    // Either endpoint of the final bracket is within one ulp of the root; the
    // caller's outward margin covers the difference.
    Some(0.5 * (a + b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::*;

    // -- Interval arithmetic tests --

    /// The interval of `x` was `[-inf, -inf]`, which a reduced model had as its bounds, and what
    /// was built on that model raised.
    #[test]
    fn a_bound_is_a_number() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let exp = |arena: &mut ExprArena, arg| {
            let args = vec![arg];
            arena.add(ExprNode::FunctionCall {
                func: MathFunc::Exp,
                args,
            })
        };
        let body = exp(&mut arena, x);
        let node_bounds = forward_propagate(&arena, body, &[Interval::new(f64::NEG_INFINITY, 4.0)]);
        let mut bounds = [Interval::new(f64::NEG_INFINITY, 4.0)];
        let most = Interval::new(f64::NEG_INFINITY, 0.0);
        backward_propagate(&arena, body, most, &node_bounds, &mut bounds);
        assert!(bounds[0].hi > f64::NEG_INFINITY, "{:?}", bounds[0]);
    }

    #[test]
    fn test_interval_add() {
        let a = Interval::new(1.0, 3.0);
        let b = Interval::new(2.0, 5.0);
        let r = interval_add(&a, &b);
        assert!((r.lo - 3.0).abs() < 1e-15);
        assert!((r.hi - 8.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_sub() {
        let a = Interval::new(1.0, 3.0);
        let b = Interval::new(2.0, 5.0);
        let r = interval_sub(&a, &b);
        assert!((r.lo - (-4.0)).abs() < 1e-15);
        assert!((r.hi - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_mul_positive() {
        let a = Interval::new(2.0, 3.0);
        let b = Interval::new(4.0, 5.0);
        let r = interval_mul(&a, &b);
        assert!((r.lo - 8.0).abs() < 1e-15);
        assert!((r.hi - 15.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_mul_mixed() {
        let a = Interval::new(-2.0, 3.0);
        let b = Interval::new(-1.0, 4.0);
        let r = interval_mul(&a, &b);
        assert!((r.lo - (-8.0)).abs() < 1e-15);
        assert!((r.hi - 12.0).abs() < 1e-15);
    }

    #[test]
    fn c22_interval_mul_zero_times_entire_is_zero() {
        // C-22: [0,0] * [-inf, inf]. Each corner product is 0 * (±inf) = NaN.
        // Before the fix, f64::min/max propagate NaN and the result is [NaN, NaN]
        // — a "lost tightening" bug (any variable intersected with a NaN interval
        // keeps its stale bound). By the interval convention 0 * anything = 0, so
        // the sound, informative enclosure is [0, 0].
        let a = Interval::point(0.0);
        let b = Interval::entire();
        let r = interval_mul(&a, &b);
        assert!(!r.lo.is_nan() && !r.hi.is_nan(), "result must not be NaN");
        assert_eq!(r.lo, 0.0);
        assert_eq!(r.hi, 0.0);
    }

    #[test]
    fn c22_interval_mul_never_nan_and_encloses_true_product() {
        // C-22 property test: over a grid of intervals including infinite
        // endpoints and zero-width [0,0] factors, interval_mul must (a) never
        // produce NaN endpoints and (b) contain the true product of every pair
        // of representative points drawn from the two intervals (rigorous
        // outer enclosure). A NaN endpoint fails containment silently, so we
        // check both explicitly.
        let ninf = f64::NEG_INFINITY;
        let pinf = f64::INFINITY;
        let bounds = [ninf, -3.0, -1.0, 0.0, 1.0, 2.5, pinf];
        for &alo in &bounds {
            for &ahi in &bounds {
                if alo > ahi {
                    continue;
                }
                for &blo in &bounds {
                    for &bhi in &bounds {
                        if blo > bhi {
                            continue;
                        }
                        let a = Interval::new(alo, ahi);
                        let b = Interval::new(blo, bhi);
                        let r = interval_mul(&a, &b);
                        assert!(
                            !r.lo.is_nan() && !r.hi.is_nan(),
                            "interval_mul({a:?}, {b:?}) produced NaN: {r:?}"
                        );
                        assert!(r.lo <= r.hi, "interval_mul({a:?}, {b:?}) => {r:?}");
                        // Containment: probe *finite* points from each factor and
                        // require the product lies within the result interval.
                        // A finite point drawn from an unbounded factor is still
                        // a member of that interval, so its product must be
                        // enclosed. (Degenerate point-at-infinity intervals like
                        // [-inf,-inf] have no finite members and are excluded by
                        // finite_probes returning empty.)
                        let a_pts = finite_probes(alo, ahi);
                        let b_pts = finite_probes(blo, bhi);
                        for &x in &a_pts {
                            for &y in &b_pts {
                                let p = x * y;
                                assert!(
                                    p >= r.lo - 1e-6 && p <= r.hi + 1e-6,
                                    "product {p} of {x}*{y} escaped {r:?} \
                                     for a={a:?} b={b:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Genuine finite members of `[lo, hi]` used as containment witnesses in
    /// the C-22 property test. Every returned value satisfies `lo <= v <= hi`.
    /// Unbounded sides are probed with a large finite magnitude (still a member);
    /// a degenerate point-at-infinity interval (e.g. `[-inf,-inf]`) has no finite
    /// members and returns empty.
    fn finite_probes(lo: f64, hi: f64) -> Vec<f64> {
        let mut pts = Vec::new();
        if lo.is_finite() {
            pts.push(lo);
        } else if lo == f64::NEG_INFINITY && hi > f64::NEG_INFINITY {
            // A large-magnitude negative member, but never above hi.
            let cap = if hi.is_finite() { hi } else { 1e6 };
            pts.push((-1e6_f64).min(cap));
        }
        if hi.is_finite() {
            pts.push(hi);
        } else if hi == f64::INFINITY && lo < f64::INFINITY {
            // A large-magnitude positive member, but never below lo.
            let floor = if lo.is_finite() { lo } else { -1e6 };
            pts.push((1e6_f64).max(floor));
        }
        if lo.is_finite() && hi.is_finite() && (hi - lo).abs() > 1e-15 {
            pts.push(lo + (hi - lo) * 0.5);
        }
        // Include 0 when it is a member — exercises the 0 * ±∞ corner.
        if lo <= 0.0 && hi >= 0.0 {
            pts.push(0.0);
        }
        pts
    }

    #[test]
    fn test_interval_div_no_zero() {
        let a = Interval::new(6.0, 12.0);
        let b = Interval::new(2.0, 3.0);
        let r = interval_div(&a, &b);
        assert!((r.lo - 2.0).abs() < 1e-15);
        assert!((r.hi - 6.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_div_contains_zero() {
        let a = Interval::new(1.0, 2.0);
        let b = Interval::new(-1.0, 1.0);
        let r = interval_div(&a, &b);
        assert!(r.lo.is_infinite() && r.lo < 0.0);
        assert!(r.hi.is_infinite() && r.hi > 0.0);
    }

    #[test]
    fn test_interval_pow_even() {
        // [-2, 3]^2 = [0, 9]
        let a = Interval::new(-2.0, 3.0);
        let r = interval_pow_int(&a, 2);
        assert!((r.lo - 0.0).abs() < 1e-15);
        assert!((r.hi - 9.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_pow_odd() {
        // [-2, 3]^3 = [-8, 27]
        let a = Interval::new(-2.0, 3.0);
        let r = interval_pow_int(&a, 3);
        assert!((r.lo - (-8.0)).abs() < 1e-15);
        assert!((r.hi - 27.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_neg() {
        let a = Interval::new(1.0, 5.0);
        let r = interval_neg(&a);
        assert!((r.lo - (-5.0)).abs() < 1e-15);
        assert!((r.hi - (-1.0)).abs() < 1e-15);
    }

    #[test]
    fn test_interval_abs_positive() {
        let a = Interval::new(2.0, 5.0);
        let r = interval_abs(&a);
        assert!((r.lo - 2.0).abs() < 1e-15);
        assert!((r.hi - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_abs_negative() {
        let a = Interval::new(-5.0, -2.0);
        let r = interval_abs(&a);
        assert!((r.lo - 2.0).abs() < 1e-15);
        assert!((r.hi - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_abs_mixed() {
        let a = Interval::new(-3.0, 5.0);
        let r = interval_abs(&a);
        assert!((r.lo - 0.0).abs() < 1e-15);
        assert!((r.hi - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_exp() {
        let a = Interval::new(0.0, 1.0);
        let r = interval_exp(&a);
        assert!((r.lo - 1.0).abs() < 1e-14);
        assert!((r.hi - 1.0_f64.exp()).abs() < 1e-14);
    }

    #[test]
    fn test_interval_log() {
        let a = Interval::new(1.0, 10.0);
        let r = interval_log(&a);
        assert!((r.lo - 0.0).abs() < 1e-14);
        assert!((r.hi - 10.0_f64.ln()).abs() < 1e-14);
    }

    #[test]
    fn test_interval_sqrt() {
        let a = Interval::new(4.0, 16.0);
        let r = interval_sqrt(&a);
        assert!((r.lo - 2.0).abs() < 1e-14);
        assert!((r.hi - 4.0).abs() < 1e-14);
    }

    #[test]
    fn test_interval_sin_small() {
        let a = Interval::new(0.0, PI / 2.0);
        let r = interval_sin(&a);
        assert!((r.lo - 0.0).abs() < 1e-14);
        assert!((r.hi - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_interval_sin_full() {
        let a = Interval::new(0.0, 2.0 * PI);
        let r = interval_sin(&a);
        assert!((r.lo - (-1.0)).abs() < 1e-14);
        assert!((r.hi - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_interval_cos() {
        let a = Interval::new(0.0, PI);
        let r = interval_cos(&a);
        assert!((r.lo - (-1.0)).abs() < 1e-14);
        assert!((r.hi - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_interval_empty() {
        let a = Interval::empty();
        assert!(a.is_formally_inverted());
        assert!(!a.contains(0.0));
    }

    #[test]
    fn test_interval_contains() {
        let a = Interval::new(1.0, 5.0);
        assert!(a.contains(3.0));
        assert!(a.contains(1.0));
        assert!(a.contains(5.0));
        assert!(!a.contains(0.0));
        assert!(!a.contains(6.0));
    }

    #[test]
    fn test_interval_width() {
        let a = Interval::new(1.0, 5.0);
        assert!((a.width() - 4.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_intersect() {
        let a = Interval::new(1.0, 5.0);
        let b = Interval::new(3.0, 7.0);
        let r = a.intersect(&b);
        assert!((r.lo - 3.0).abs() < 1e-15);
        assert!((r.hi - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_intersect_empty() {
        let a = Interval::new(1.0, 3.0);
        let b = Interval::new(5.0, 7.0);
        let r = a.intersect(&b);
        assert!(r.is_formally_inverted());
    }

    // -- Forward propagation tests --

    fn make_simple_add_model() -> (ExprArena, ExprId) {
        let mut arena = ExprArena::new();
        // x (index 0) + y (index 1)
        let _x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let _y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: ExprId(0),
            right: ExprId(1),
        });
        (arena, sum)
    }

    #[test]
    fn test_forward_propagate_add() {
        let (arena, sum) = make_simple_add_model();
        let var_bounds = vec![Interval::new(1.0, 3.0), Interval::new(2.0, 5.0)];
        let bounds = forward_propagate(&arena, sum, &var_bounds);
        let result = bounds[sum.0];
        assert!((result.lo - 3.0).abs() < 1e-15);
        assert!((result.hi - 8.0).abs() < 1e-15);
    }

    #[test]
    fn test_forward_propagate_exp() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let exp_x = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![x],
        });
        let var_bounds = vec![Interval::new(0.0, 1.0)];
        let bounds = forward_propagate(&arena, exp_x, &var_bounds);
        let result = bounds[exp_x.0];
        assert!((result.lo - 1.0).abs() < 1e-14);
        assert!((result.hi - 1.0_f64.exp()).abs() < 1e-14);
    }

    // -- subtree-restricted forward propagation (the O(rows x arena) fix) --

    /// Reference implementation: the whole-arena walk that `forward_propagate`
    /// used to be. Every subtree-restricted result must agree with this on the
    /// subtree it evaluated.
    fn forward_propagate_whole_arena(arena: &ExprArena, var_bounds: &[Interval]) -> Vec<Interval> {
        let n = arena.len();
        let mut bounds = vec![Interval::entire(); n];
        let counts = sum_reduce_counts(arena);
        for i in 0..n {
            bounds[i] = eval_node_interval(arena, ExprId(i), var_bounds, &bounds, &counts);
        }
        bounds
    }

    /// Three unrelated expressions in one arena, so a subtree walk provably
    /// skips work: `x*y`, `exp(z)`, `x + z`.
    fn make_three_tree_arena() -> (ExprArena, Vec<ExprId>) {
        let mut arena = ExprArena::new();
        let v = |a: &mut ExprArena, name: &str, index: usize| {
            a.add(ExprNode::Variable {
                name: name.into(),
                index,
                size: 1,
                shape: vec![],
            })
        };
        let x = v(&mut arena, "x", 0);
        let y = v(&mut arena, "y", 1);
        let z = v(&mut arena, "z", 2);
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: y,
        });
        let expz = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![z],
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: z,
        });
        (arena, vec![prod, expz, sum])
    }

    #[test]
    fn subtree_propagation_agrees_with_the_whole_arena_walk() {
        let (arena, roots) = make_three_tree_arena();
        let var_bounds = vec![
            Interval::new(1.0, 3.0),
            Interval::new(2.0, 5.0),
            Interval::new(0.0, 1.0),
        ];
        let reference = forward_propagate_whole_arena(&arena, &var_bounds);

        let mut checked = 0usize;
        let mut scratch = FwdScratch::new();
        for &root in &roots {
            let got = forward_propagate_into(&arena, root, &var_bounds, &mut scratch);
            // Every node reachable from `root` must match the reference exactly.
            let mut stack = vec![root];
            let mut seen = std::collections::HashSet::new();
            while let Some(nid) = stack.pop() {
                if !seen.insert(nid.0) {
                    continue;
                }
                assert_eq!(
                    got[nid.0].lo, reference[nid.0].lo,
                    "lo differs at node {} under root {}",
                    nid.0, root.0
                );
                assert_eq!(
                    got[nid.0].hi, reference[nid.0].hi,
                    "hi differs at node {} under root {}",
                    nid.0, root.0
                );
                checked += 1;
                push_children(&arena, nid, &mut stack);
            }
        }
        // Anti-vacuity (CLAUDE.md section 6): a walk that visited nothing would
        // pass every assertion above.
        // 3 nodes under x*y + 2 under exp(z) + 3 under x+z.
        assert!(checked >= 8, "comparisons executed: {checked}");
    }

    #[test]
    fn the_fresh_vec_wrapper_leaves_other_subtrees_entire() {
        let (arena, roots) = make_three_tree_arena();
        let var_bounds = vec![
            Interval::new(1.0, 3.0),
            Interval::new(2.0, 5.0),
            Interval::new(0.0, 1.0),
        ];
        // Propagate only `exp(z)`. `x*y` shares no node with it.
        let bounds = forward_propagate(&arena, roots[1], &var_bounds);
        assert_eq!(bounds[roots[1].0].lo, 1.0);
        let prod = bounds[roots[0].0];
        assert!(
            prod.lo == f64::NEG_INFINITY && prod.hi == f64::INFINITY,
            "an unvisited root must stay entire, got {prod:?}"
        );
    }

    #[test]
    fn propagation_evaluates_only_the_subtree() {
        // The whole point of the change. `exp(z)` is 2 nodes out of 6; the old
        // implementation evaluated all 6 for it, and did so once per
        // constraint per sweep.
        let (arena, roots) = make_three_tree_arena();
        assert_eq!(arena.len(), 6, "arena shape changed; update this test");
        let var_bounds = vec![
            Interval::new(1.0, 3.0),
            Interval::new(2.0, 5.0),
            Interval::new(0.0, 1.0),
        ];
        let mut scratch = FwdScratch::new();
        forward_propagate_into(&arena, roots[1], &var_bounds, &mut scratch);
        assert_eq!(
            scratch.order.len(),
            2,
            "expected exp(z) and z, evaluated {:?}",
            scratch.order
        );
        forward_propagate_into(&arena, roots[0], &var_bounds, &mut scratch);
        assert_eq!(scratch.order.len(), 3, "expected x*y, x, y");
    }

    #[test]
    fn a_reused_scratch_does_not_leak_a_stale_epoch() {
        // The stamp is what keeps the per-call cost proportional to the
        // subtree. If a stale stamp aliased the current epoch, nodes would be
        // silently skipped and read back at their previous values.
        let (arena, roots) = make_three_tree_arena();
        let mut scratch = FwdScratch::new();
        let tight = vec![
            Interval::new(1.0, 1.0),
            Interval::new(2.0, 2.0),
            Interval::new(0.0, 0.0),
        ];
        let loose = vec![
            Interval::new(1.0, 3.0),
            Interval::new(2.0, 5.0),
            Interval::new(0.0, 1.0),
        ];
        let mut checked = 0usize;
        for _ in 0..3 {
            let b = forward_propagate_into(&arena, roots[0], &tight, &mut scratch);
            assert_eq!((b[roots[0].0].lo, b[roots[0].0].hi), (2.0, 2.0));
            checked += 1;
            let b = forward_propagate_into(&arena, roots[0], &loose, &mut scratch);
            assert_eq!((b[roots[0].0].lo, b[roots[0].0].hi), (2.0, 15.0));
            checked += 1;
        }
        assert_eq!(checked, 6, "assertions executed: {checked}");
    }

    // -- FBBT tests --

    fn make_linear_model() -> ModelRepr {
        // x + y <= 10, x in [0, 100], y in [0, 100]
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
        // Objective: x (dummy)
        ModelRepr {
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
                    ub: vec![100.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![100.0],
                },
            ],
            n_vars: 2,
        }
    }

    #[test]
    fn test_fbbt_linear_bound_tightening() {
        let model = make_linear_model();
        let bounds = fbbt(&model, 10, 1e-8);
        // x + y <= 10 with x >= 0, y >= 0
        // => x_ub should be tightened to 10 (when y = 0)
        // => y_ub should be tightened to 10 (when x = 0)
        assert!((bounds[0].lo - 0.0).abs() < 1e-10);
        assert!((bounds[0].hi - 10.0).abs() < 1e-10);
        assert!((bounds[1].lo - 0.0).abs() < 1e-10);
        assert!((bounds[1].hi - 10.0).abs() < 1e-10);
    }

    /// Running sums against a loop per term: valid, and as tight up to rounding.
    #[test]
    fn the_sums_of_the_other_terms_hold() {
        let n = 700;
        let end = |i: usize, k: usize| ((i * k) % 97) as f64 / 7.0 - 6.0;
        let mut bounds: Vec<Interval> = (0..n)
            .map(|i| Interval::new(end(i, 31), end(i, 31) + end(i, 17).abs()))
            .collect();
        bounds[5].lo = f64::NEG_INFINITY;
        let terms: Vec<ExprId> = (0..n).map(ExprId).collect();
        let sums = sums_of_others(&terms, &bounds);
        for (i, &(lo, hi)) in sums.iter().enumerate() {
            let others = (0..n).filter(|&j| j != i).map(|j| bounds[j]);
            let (a, b) = others.fold((0.0, 0.0), |s, b| (s.0 + b.lo, s.1 + b.hi));
            assert!(b <= hi + 1e-9 && hi - b < 1e-9, "{i}: {hi} against {b}");
            assert!(
                lo == a || (lo <= a + 1e-9 && a - lo < 1e-9),
                "{i}: {lo} {a}"
            );
        }
    }

    #[test]
    fn fbbt_until_honors_past_deadline() {
        // FBBT runs `max_iter` full forward/backward sweeps over every constraint and
        // the presolve orchestrator only checks its time budget BETWEEN passes, so a
        // single call overran a 7.5 s budget by >12x on watercontamination0202 -- both
        // directly as the `fbbt` pass and indirectly through `probing`, which calls
        // FBBT twice per binary and could only poll between binaries (#863).
        //
        // With the deadline already past, no propagation may happen: the returned
        // bounds must be the declared box. That is sound -- FBBT is anytime and only
        // ever tightens, so an untightened box is valid, merely looser.
        let model = make_linear_model();
        let tightened = fbbt_until(&model, 10, 1e-8, None);
        assert!(
            (tightened[0].hi - 10.0).abs() < 1e-10,
            "control must tighten"
        );

        let past = crate::clock::Instant::now();
        let bailed = fbbt_until(&model, 10, 1e-8, Some(past));
        assert!(
            (bailed[0].hi - 100.0).abs() < 1e-10,
            "fbbt must bail before propagating once the deadline has passed; got {:?}",
            bailed[0]
        );
        assert!((bailed[1].hi - 100.0).abs() < 1e-10);
        // Still a valid enclosure of the tightened box.
        assert!(bailed[0].lo <= tightened[0].lo && bailed[0].hi >= tightened[0].hi);
        assert!(bailed[1].lo <= tightened[1].lo && bailed[1].hi >= tightened[1].hi);
    }

    #[test]
    fn fbbt_until_with_a_future_deadline_matches_no_deadline() {
        // The poll must be the ONLY difference: a deadline far in the future has to
        // give bit-identical bounds, or every presolve result silently changed.
        let model = make_linear_model();
        let a = fbbt_until(&model, 10, 1e-8, None);
        let future = crate::clock::Instant::now() + std::time::Duration::from_secs(3600);
        let b = fbbt_until(&model, 10, 1e-8, Some(future));
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.lo, y.lo, "var {i} lo differs");
            assert_eq!(x.hi, y.hi, "var {i} hi differs");
        }
    }

    #[test]
    fn fbbt_with_cutoff_until_honors_past_deadline() {
        let model = make_linear_model();
        let tightened = fbbt_with_cutoff_until(&model, 10, 1e-8, None, None);
        assert!(
            (tightened[0].hi - 10.0).abs() < 1e-10,
            "control must tighten"
        );

        let past = crate::clock::Instant::now();
        let bailed = fbbt_with_cutoff_until(&model, 10, 1e-8, None, Some(past));
        assert!((bailed[0].hi - 100.0).abs() < 1e-10);
        assert!((bailed[1].hi - 100.0).abs() < 1e-10);

        // And a future deadline is indistinguishable from none.
        let future = crate::clock::Instant::now() + std::time::Duration::from_secs(3600);
        let same = fbbt_with_cutoff_until(&model, 10, 1e-8, None, Some(future));
        for (x, y) in tightened.iter().zip(same.iter()) {
            assert_eq!(x.lo, y.lo);
            assert_eq!(x.hi, y.hi);
        }
    }

    #[test]
    fn test_fbbt_exp_bound_tightening() {
        // exp(x) <= 10 with x in [0, 100]
        // => x_ub should be tightened to ln(10) ≈ 2.302
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let exp_x = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![x],
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: exp_x,
                sense: ConstraintSense::Le,
                rhs: 10.0,
                name: Some("c1".into()),
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![100.0],
            }],
            n_vars: 1,
        };
        let bounds = fbbt(&model, 10, 1e-8);
        assert!((bounds[0].lo - 0.0).abs() < 1e-10);
        assert!((bounds[0].hi - 10.0_f64.ln()).abs() < 1e-8);
    }

    #[test]
    fn test_fbbt_equality_constraint() {
        // x + y = 5, x in [0, 10], y in [0, 10]
        // => x in [0, 5], y in [0, 5]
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
                sense: ConstraintSense::Eq,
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
                    var_type: VarType::Continuous,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![10.0],
                },
            ],
            n_vars: 2,
        };
        let bounds = fbbt(&model, 10, 1e-8);
        assert!((bounds[0].lo - 0.0).abs() < 1e-10);
        assert!((bounds[0].hi - 5.0).abs() < 1e-10);
        assert!((bounds[1].lo - 0.0).abs() < 1e-10);
        assert!((bounds[1].hi - 5.0).abs() < 1e-10);
    }

    /// `c_b * b**p - c_x * x0**q == rhs` with `b` of type `b_type` in `[0, b_ub]`
    /// and `x0` continuous in `[x_lo, x_hi]` (issue #1504).
    #[allow(clippy::too_many_arguments)]
    fn make_1504_model(
        b_type: VarType,
        b_ub: f64,
        p: f64,
        q: f64,
        c_b: f64,
        c_x: f64,
        rhs: f64,
        x_lo: f64,
        x_hi: f64,
    ) -> ModelRepr {
        let mut arena = ExprArena::new();
        let x0 = arena.add(ExprNode::Variable {
            name: "x0".into(),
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
        let cp = arena.add(ExprNode::Constant(p));
        let cq = arena.add(ExprNode::Constant(q));
        let bp = arena.add(ExprNode::BinaryOp {
            op: BinOp::Pow,
            left: b,
            right: cp,
        });
        let xq = arena.add(ExprNode::BinaryOp {
            op: BinOp::Pow,
            left: x0,
            right: cq,
        });
        let kb = arena.add(ExprNode::Constant(c_b));
        let kx = arena.add(ExprNode::Constant(c_x));
        let tb = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: kb,
            right: bp,
        });
        let tx = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: kx,
            right: xq,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: tb,
            right: tx,
        });
        ModelRepr {
            arena,
            objective: b,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs,
                name: Some("c1504".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x0".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![x_lo],
                    ub: vec![x_hi],
                },
                VarInfo {
                    name: "b".into(),
                    var_type: b_type,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![b_ub],
                },
            ],
            n_vars: 2,
        }
    }

    /// #1504: `b**3 - 2*x0**3 == 5`, `x0 in [-2, 0]`. The feasible point `b = 0`,
    /// `x0 = -cbrt(2.5)` must survive FBBT. Before the fix the backward cube root
    /// through `x0**3` rounded inward, the forward pass then saw a residual of
    /// `+1.776e-15` on `b**3`, and the cube-root inverse lifted `b` to
    /// `1.2110908904786693e-05` -- which the integrality snap turned into `b = 1`.
    #[test]
    fn fbbt_1504_root_roundoff_never_cuts_a_feasible_integer() {
        let mut checked = 0usize;
        // Binary b: must keep b = 0.
        let m = make_1504_model(VarType::Binary, 1.0, 3.0, 3.0, 1.0, 2.0, 5.0, -2.0, 0.0);
        let bounds = fbbt(&m, 20, 1e-9);
        assert_eq!(bounds[1].lo, 0.0, "binary b lifted off 0: {:?}", bounds[1]);
        // The true root must stay inside x0's box.
        let root = -(2.5f64.cbrt());
        assert!(
            bounds[0].lo <= root && root <= bounds[0].hi,
            "{:?}",
            bounds[0]
        );
        checked += 2;
        // Continuous b: the derived lower bound must be <= 0 (the true infimum).
        let m = make_1504_model(VarType::Continuous, 1.0, 3.0, 3.0, 1.0, 2.0, 5.0, -2.0, 0.0);
        let bounds = fbbt(&m, 20, 1e-9);
        assert!(bounds[1].lo <= 0.0, "continuous b lb = {:e}", bounds[1].lo);
        checked += 1;
        // A small sweep: c_b*y**p - c_x*x0**q == R with the integer y = 0 feasible
        // whenever -R/c_x has a real q-th root in the x0 box.
        for &r in &[2.0f64, 3.0, 5.0, 6.0, 7.0, 9.0] {
            for &p in &[2.0, 3.0] {
                for &q in &[2.0, 3.0] {
                    // y = 0 feasible iff c_x * x0^q == -R for some x0 in [-2, 2].
                    let c_x = -1.0;
                    let root_mag = if q == 2.0 { r.sqrt() } else { r.cbrt() };
                    if root_mag > 2.0 {
                        continue;
                    }
                    let m = make_1504_model(VarType::Integer, 3.0, p, q, 0.5, c_x, r, -2.0, 2.0);
                    let bounds = fbbt(&m, 20, 1e-9);
                    assert!(
                        bounds[1].lo <= 0.0,
                        "R={r} p={p} q={q}: y lb {:?} excludes the feasible y = 0",
                        bounds[1]
                    );
                    assert!(
                        bounds[0].lo <= root_mag && root_mag <= bounds[0].hi,
                        "R={r} p={p} q={q}: x0 box {:?} excludes root {root_mag:e}",
                        bounds[0]
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 10, "comparisons executed: {checked}");
    }

    /// `x**3 + 0.1*y + 0.3*z >= 0.4`, x integer in [0, 5], y and z binary.
    fn make_tight_decimal_model(rhs: f64) -> ModelRepr {
        let mut arena = ExprArena::new();
        let mut vars = Vec::new();
        for (i, (n, t, ub)) in [
            ("x", VarType::Integer, 5.0),
            ("y", VarType::Binary, 1.0),
            ("z", VarType::Binary, 1.0),
        ]
        .into_iter()
        .enumerate()
        {
            arena.add(ExprNode::Variable {
                name: n.into(),
                index: i,
                size: 1,
                shape: vec![],
            });
            vars.push(VarInfo {
                name: n.into(),
                var_type: t,
                offset: i,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![ub],
            });
        }
        let three = arena.add(ExprNode::Constant(3.0));
        let (a, b) = (
            arena.add(ExprNode::Constant(0.1)),
            arena.add(ExprNode::Constant(0.3)),
        );
        let mut bin = |op, left, right| arena.add(ExprNode::BinaryOp { op, left, right });
        let cube = bin(BinOp::Pow, ExprId(0), three);
        let ay = bin(BinOp::Mul, a, ExprId(1));
        let bz = bin(BinOp::Mul, b, ExprId(2));
        let s = bin(BinOp::Add, cube, ay);
        let body = bin(BinOp::Add, s, bz);
        ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Ge,
                rhs,
                name: None,
            }],
            variables: vars,
            n_vars: 3,
        }
    }

    /// A rounding-size residual must not become an integer cut through the cube
    /// root, in the sweep engine or the watch-list one; a real gap still must.
    #[test]
    fn integer_cut_needs_the_widened_row_to_agree() {
        use crate::presolve::fbbt_fp::{fbbt_fixed_point, FbbtFpOptions};
        for (rhs, want) in [(0.4, 0.0), (0.4 + 5e-7, 0.0), (0.5, 1.0), (1.5, 2.0)] {
            let m = make_tight_decimal_model(rhs);
            assert_eq!(fbbt(&m, 20, 1e-9)[0].lo, want, "sweep, rhs={rhs}");
            let mut b: Vec<Interval> = m.variables.iter().map(seed_block_interval).collect();
            let stats = fbbt_fixed_point(&m, &mut b, FbbtFpOptions::default());
            assert!(!stats.infeasible);
            assert_eq!(b[0].lo, want, "fixed point, rhs={rhs}");
        }
    }

    /// #2538: a row tight at a box corner and feasible only within the 1e-6
    /// tolerance (`d` in (0, 1e-6]) was declared empty. The emptiness test allows
    /// `FEAS_TOL` but backward propagation used the exact rhs, and with `y` in two
    /// opposing terms the cut grew ~72x per sweep until the row missed by more
    /// than `FEAS_TOL`. The verdict must now survive the tolerance-relaxed rows,
    /// and a miss well beyond the tolerance must still be refuted.
    #[test]
    fn fbbt_2538_tolerance_feasible_corner_is_not_refuted() {
        use super::issue_2538::{model, U};
        let mut checked = 0usize;
        for &d in &[0.0, 1e-12, 1e-11, 1e-9, 1e-7, 5e-7] {
            let m = model(d, VarType::Integer, 2.0, 0.0);
            for (label, bounds) in [
                ("fbbt", fbbt(&m, 20, 1e-9)),
                ("fbbt_with_cutoff", fbbt_with_cutoff(&m, 20, 1e-9, None)),
            ] {
                assert!(
                    !any_empty_beyond(&bounds, FEAS_TOL),
                    "{label} d={d:e}: refuted a tolerance-feasible model: {bounds:?}"
                );
                assert!(
                    bounds[0].contains(U),
                    "{label} d={d:e}: y box {:?} excludes the tolerance-feasible y = U",
                    bounds[0]
                );
                checked += 1;
            }
        }
        // A miss beyond the tolerance is still a proof.
        for &d in &[2e-6, 1e-4, 1.0] {
            let m = model(d, VarType::Integer, 2.0, 0.0);
            assert!(any_empty_beyond(&fbbt(&m, 20, 1e-9), FEAS_TOL), "d={d:e}");
            assert!(
                any_empty_beyond(&fbbt_with_cutoff(&m, 20, 1e-9, None), FEAS_TOL),
                "d={d:e}"
            );
            checked += 1;
        }
        assert!(checked >= 15, "comparisons executed: {checked}");
    }

    /// #2538, bound-neutrality: a model FBBT does not refute gets exactly the
    /// strict result, with no relaxed run.
    #[test]
    fn fbbt_2538_unrefuted_box_is_the_strict_box() {
        use super::issue_2538::model;
        let m = model(-0.5, VarType::Integer, 2.0, 0.0);
        let seed: Vec<Interval> = m.variables.iter().map(seed_block_interval).collect();
        let counts = reduce_count_table(&m.arena);
        let (strict, ..) = fbbt_sweeps(&m, seed, 20, 1e-9, None, None, 0.0, &counts);
        let got = fbbt(&m, 20, 1e-9);
        assert!(strict[0].lo > 0.76, "the row tightened nothing: {strict:?}");
        for (a, b) in strict.iter().zip(&got) {
            assert_eq!(
                (a.lo.to_bits(), a.hi.to_bits()),
                (b.lo.to_bits(), b.hi.to_bits())
            );
        }
    }

    #[test]
    fn row_output_bound_widens_outward_and_is_exact_at_zero() {
        let r = 1.0 / 3.0;
        let e = row_output_bound(ConstraintSense::Eq, r, 0.0);
        assert_eq!((e.lo, e.hi), (r, r));
        let g = row_output_bound(ConstraintSense::Ge, r, FEAS_TOL);
        assert!(g.lo <= r - FEAS_TOL && g.hi == f64::INFINITY);
        let l = row_output_bound(ConstraintSense::Le, r, FEAS_TOL);
        assert!(l.hi >= r + FEAS_TOL && l.lo == f64::NEG_INFINITY);
        let q = row_output_bound(ConstraintSense::Eq, r, FEAS_TOL);
        assert!(q.lo <= r - FEAS_TOL && q.hi >= r + FEAS_TOL);
    }

    #[test]
    fn test_fbbt_mul_constraint() {
        // 2*x <= 10, x in [0, 100]
        // => x_ub should be tightened to 5
        let mut arena = ExprArena::new();
        let c2 = arena.add(ExprNode::Constant(2.0));
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c2,
            right: x,
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(1),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: prod,
                sense: ConstraintSense::Le,
                rhs: 10.0,
                name: Some("c1".into()),
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![100.0],
            }],
            n_vars: 1,
        };
        let bounds = fbbt(&model, 10, 1e-8);
        assert!((bounds[0].lo - 0.0).abs() < 1e-10);
        assert!((bounds[0].hi - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_fbbt_ge_constraint() {
        // x >= 5, x in [0, 100]
        // => x_lb should be tightened to 5
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: x,
                sense: ConstraintSense::Ge,
                rhs: 5.0,
                name: Some("c1".into()),
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![100.0],
            }],
            n_vars: 1,
        };
        let bounds = fbbt(&model, 10, 1e-8);
        assert!((bounds[0].lo - 5.0).abs() < 1e-10);
        assert!((bounds[0].hi - 100.0).abs() < 1e-10);
    }

    #[test]
    fn test_fbbt_sqrt_constraint() {
        // sqrt(x) <= 3, x in [0, 100]
        // => x_ub should be tightened to 9
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let sqrt_x = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Sqrt,
            args: vec![x],
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sqrt_x,
                sense: ConstraintSense::Le,
                rhs: 3.0,
                name: Some("c1".into()),
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![100.0],
            }],
            n_vars: 1,
        };
        let bounds = fbbt(&model, 10, 1e-8);
        assert!((bounds[0].lo - 0.0).abs() < 1e-10);
        assert!((bounds[0].hi - 9.0).abs() < 1e-8);
    }

    #[test]
    fn test_fbbt_convergence_one_iteration() {
        // Simple enough that one iteration suffices.
        let model = make_linear_model();
        let bounds = fbbt(&model, 1, 1e-8);
        assert!((bounds[0].hi - 10.0).abs() < 1e-10);
        assert!((bounds[1].hi - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_fbbt_sum_over() {
        // x + y + z <= 15, all in [0, 100]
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
        let z = arena.add(ExprNode::Variable {
            name: "z".into(),
            index: 2,
            size: 1,
            shape: vec![],
        });
        let sum = arena.add(ExprNode::SumOver {
            terms: vec![x, y, z],
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 15.0,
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
                    ub: vec![100.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![100.0],
                },
                VarInfo {
                    name: "z".into(),
                    var_type: VarType::Continuous,
                    offset: 2,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![100.0],
                },
            ],
            n_vars: 3,
        };
        let bounds = fbbt(&model, 10, 1e-8);
        // Each variable should be tightened to [0, 15].
        for b in &bounds {
            assert!((b.lo - 0.0).abs() < 1e-10);
            assert!((b.hi - 15.0).abs() < 1e-10);
        }
    }

    // -- fbbt_with_cutoff tests --

    #[test]
    fn test_fbbt_with_cutoff_basic_tightening() {
        // min x s.t. x + y <= 10, x in [0,100], y in [0,100]
        // With cutoff=7: objective x <= 7
        // => x in [0, 7], y in [0, 10]
        let model = make_linear_model();
        let bounds = fbbt_with_cutoff(&model, 10, 1e-8, Some(7.0));
        assert!((bounds[0].lo - 0.0).abs() < 1e-10);
        assert!((bounds[0].hi - 7.0).abs() < 1e-10);
        assert!((bounds[1].lo - 0.0).abs() < 1e-10);
        assert!((bounds[1].hi - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_fbbt_with_cutoff_none_matches_fbbt() {
        // None cutoff should match plain fbbt
        let model = make_linear_model();
        let bounds_plain = fbbt(&model, 10, 1e-8);
        let bounds_cutoff = fbbt_with_cutoff(&model, 10, 1e-8, None);
        for (a, b) in bounds_plain.iter().zip(bounds_cutoff.iter()) {
            assert!((a.lo - b.lo).abs() < 1e-14);
            assert!((a.hi - b.hi).abs() < 1e-14);
        }
    }

    #[test]
    fn test_fbbt_with_cutoff_infeasibility() {
        // min x s.t. x + y <= 10, x >= 0, y >= 0
        // With cutoff=-1 (x <= -1), infeasible since x >= 0
        let model = make_linear_model();
        let bounds = fbbt_with_cutoff(&model, 10, 1e-8, Some(-1.0));
        for b in &bounds {
            assert!(
                b.is_formally_inverted(),
                "Expected infeasible (empty bounds)"
            );
        }
    }

    #[test]
    fn test_fbbt_with_cutoff_maximize() {
        // max x s.t. x + y <= 10, x in [0,100], y in [0,100]
        // With cutoff=3: objective x >= 3 => x in [3, 10]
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
            objective: ExprId(0), // x
            objective_sense: ObjectiveSense::Maximize,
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
                    ub: vec![100.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![100.0],
                },
            ],
            n_vars: 2,
        };
        let bounds = fbbt_with_cutoff(&model, 10, 1e-8, Some(3.0));
        assert!((bounds[0].lo - 3.0).abs() < 1e-10);
        assert!((bounds[0].hi - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_fbbt_with_cutoff_nonlinear_obj() {
        // min exp(x) s.t. x in [-10, 10]
        // With cutoff=e^2 (~7.389): exp(x) <= e^2 => x <= 2
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let exp_x = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![x],
        });
        let model = ModelRepr {
            arena,
            objective: exp_x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![-10.0],
                ub: vec![10.0],
            }],
            n_vars: 1,
        };
        let cutoff = 2.0_f64.exp(); // e^2
        let bounds = fbbt_with_cutoff(&model, 10, 1e-8, Some(cutoff));
        assert!((bounds[0].lo - (-10.0)).abs() < 1e-8);
        assert!((bounds[0].hi - 2.0).abs() < 1e-8);
    }

    #[test]
    fn test_fbbt_with_cutoff_even_power_straddling_base() {
        // min (1 - x)^2 over x in [-4, 11]. The base (1 - x) straddles zero
        // (forward range [-10, 5]), so the even-power backward rule must still
        // invert the cutoff: (1-x)^2 <= 0.01 => |1-x| <= 0.1 => x in [0.9, 1.1].
        // This is the Rosenbrock-style shifted-square pattern: without the fix
        // the box never collapses and certification is pathologically slow.
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let one = arena.add(ExprNode::Constant(1.0));
        let diff = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: one,
            right: x,
        });
        let two = arena.add(ExprNode::Constant(2.0));
        let sq = arena.add(ExprNode::BinaryOp {
            op: BinOp::Pow,
            left: diff,
            right: two,
        });
        let model = ModelRepr {
            arena,
            objective: sq,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![-4.0],
                ub: vec![11.0],
            }],
            n_vars: 1,
        };
        let bounds = fbbt_with_cutoff(&model, 10, 1e-8, Some(0.01));
        assert!(
            (bounds[0].lo - 0.9).abs() < 1e-6,
            "expected lo ~0.9, got {}",
            bounds[0].lo
        );
        assert!(
            (bounds[0].hi - 1.1).abs() < 1e-6,
            "expected hi ~1.1, got {}",
            bounds[0].hi
        );
    }

    #[test]
    fn test_backward_even_power_negative_base() {
        // For a known-nonpositive base, u^2 in [4, 9] => u in [-3, -2].
        // Model: objective = x^2, x in [-5, -1] (so base x is nonpositive),
        // cutoff 9 => x^2 <= 9 => x in [-3, -1] (intersect with forward [-5,-1]).
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let two = arena.add(ExprNode::Constant(2.0));
        let sq = arena.add(ExprNode::BinaryOp {
            op: BinOp::Pow,
            left: x,
            right: two,
        });
        let model = ModelRepr {
            arena,
            objective: sq,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![-5.0],
                ub: vec![-1.0],
            }],
            n_vars: 1,
        };
        let bounds = fbbt_with_cutoff(&model, 10, 1e-8, Some(9.0));
        assert!(
            (bounds[0].lo - (-3.0)).abs() < 1e-6,
            "expected lo ~-3, got {}",
            bounds[0].lo
        );
        assert!(
            (bounds[0].hi - (-1.0)).abs() < 1e-6,
            "expected hi ~-1, got {}",
            bounds[0].hi
        );
    }

    // -- #2195: a near-integer exponent is not an integer exponent --

    /// `2 + 0.9e-12`: within the old 1e-12 integrality tolerance of 2.
    const P_2195: f64 = 2.0 + 0.9e-12;

    #[test]
    fn test_2195_interval_pow_near_integer_exponent_contains_true_value() {
        let base = Interval::new(1.0, 1e7);
        let r = interval_pow(&base, &Interval::point(P_2195));
        let truth = 1e7f64.powf(P_2195); // 1e14 + 1450.9
        assert!(truth > 1e14 + 725.0, "fixture: 1e7^p = {truth}");
        assert!(
            r.lo <= 1.0 && r.hi >= truth,
            "{r:?} must contain [1, {truth}]"
        );
        // An exactly-integer point exponent still takes the integer path.
        let sq = interval_pow(&Interval::new(-2.0, 3.0), &Interval::point(2.0));
        assert!(
            sq.lo == 0.0 && sq.hi >= 9.0 && sq.hi < 9.0 + 1e-12,
            "{sq:?}"
        );
    }

    /// `x^p >= 1e14 + 725` with `x` in `[1, ub]`: `x = 1e7` is feasible
    /// (`1e7^p = 1e14 + 1450.9`), so neither FBBT pass may cut it off.
    fn near_int_pow_ge(ub: f64, sign_domain: bool) -> Vec<Interval> {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let p = arena.add(ExprNode::Constant(P_2195));
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Pow,
            left: x,
            right: p,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Ge,
                rhs: 1e14 + 725.0,
                name: None,
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![1.0],
                ub: vec![ub],
            }],
            n_vars: 1,
        };
        SIGN_DOMAIN_FORCE.with(|c| c.set(Some(sign_domain)));
        let out = fbbt(&model, 20, 1e-9);
        SIGN_DOMAIN_FORCE.with(|c| c.set(None));
        out
    }

    #[test]
    fn test_2195_forward_near_integer_pow_not_infeasible() {
        // ub = 1e7: the old forward pass bounded x^p by 1e7^2 = 1e14 < rhs.
        for on in [false, true] {
            let b = near_int_pow_ge(1e7, on);
            assert!(
                b[0].lo <= 1e7 && b[0].hi >= 1e7,
                "sign_domain={on}: x = 1e7 is feasible, got {:?}",
                b[0]
            );
        }
    }

    #[test]
    fn test_2195_backward_near_integer_pow_keeps_feasible_point() {
        // ub = 1e7 + 1 keeps the forward pass feasible either way; the old
        // backward pass inverted x^2 and raised lo to sqrt(rhs) ~ 1e7 + 3.6e-5,
        // above the feasible x = 1e7. The true root is ~ 1e7 - 3.6e-5.
        for on in [false, true] {
            let b = near_int_pow_ge(1e7 + 1.0, on);
            assert!(
                b[0].lo <= 1e7 && b[0].hi >= 1e7,
                "sign_domain={on}: x = 1e7 is feasible, got {:?}",
                b[0]
            );
        }
        // With the sign-domain rules on, the fractional inversion still
        // tightens: lo is raised far above 1, to just below the true root.
        let b = near_int_pow_ge(1e7 + 1.0, true);
        assert!(
            b[0].lo > 1e7 - 1.0,
            "expected a tight lower bound, got {:?}",
            b[0]
        );
    }

    // -- feasibility-tolerance regression tests (issue #27a) --

    #[test]
    fn test_is_empty_beyond_tolerance() {
        // An eps-scale inverted interval is empty in the strict sense but
        // feasible within tolerance — it must not be treated as infeasible.
        let eps = Interval::new(1.0, 1.0 - 1e-9);
        assert!(eps.is_formally_inverted());
        assert!(!eps.is_empty_beyond(FEAS_TOL));

        // A genuinely inverted interval is empty beyond tolerance.
        let real = Interval::new(1.0, 0.9);
        assert!(real.is_formally_inverted());
        assert!(real.is_empty_beyond(FEAS_TOL));

        // The canonical empty interval is empty beyond any finite tolerance.
        assert!(Interval::empty().is_empty_beyond(FEAS_TOL));
    }

    // -- sub-tolerance crossing repair (issue #907) --

    #[test]
    fn test_repair_widens_subtol_crossing_without_cutting_either_endpoint() {
        // The exact crossing measured on `heatexch_gen3` var4 on the default
        // path: two derivations of the same fixed value disagreeing by 8.5e-14.
        let mut iv = Interval::new(226.7, 226.699_999_999_999_9);
        assert!(iv.is_formally_inverted());
        assert!(iv.repair_if_subtol_inverted(FEAS_TOL));

        // Repair must WIDEN to contain both endpoints. A midpoint collapse
        // would be tighter than one sound endpoint and could cut the optimum.
        assert!(!iv.is_formally_inverted());
        assert!(iv.contains(226.7), "repair cut the upper derivation");
        assert!(
            iv.contains(226.699_999_999_999_9),
            "repair cut the lower one"
        );
        assert_eq!(iv.lo, 226.699_999_999_999_9);
        assert_eq!(iv.hi, 226.7);
    }

    /// ANTI-PERMISSIVENESS CONTROL. Repair must not launder a real infeasibility
    /// into a feasible box. Without this the fix would be the tolerance-tweak
    /// CLAUDE.md §3 forbids rather than a correctness fix.
    #[test]
    fn test_repair_leaves_genuine_and_sentinel_emptiness_alone() {
        // A crossing beyond FEAS_TOL is a real verdict — untouched.
        let mut real = Interval::new(1.0, 0.9);
        assert!(!real.repair_if_subtol_inverted(FEAS_TOL));
        assert!(real.is_empty_beyond(FEAS_TOL));

        // The exact genuine population observed at the in-tree site: a binary
        // whose domain was wiped out, `[1.0, 0.0]`, crossing exactly 1.0.
        let mut binary = Interval::new(1.0, 0.0);
        assert!(!binary.repair_if_subtol_inverted(FEAS_TOL));
        assert!(binary.is_empty_beyond(FEAS_TOL));

        // The explicit `[inf, -inf]` sentinel survives any finite tolerance.
        let mut sentinel = Interval::empty();
        assert!(!sentinel.repair_if_subtol_inverted(FEAS_TOL));
        assert!(sentinel.is_empty_beyond(FEAS_TOL));

        // A well-formed interval is not disturbed.
        let mut ok = Interval::new(0.0, 1.0);
        assert!(!ok.repair_if_subtol_inverted(FEAS_TOL));
        assert_eq!((ok.lo, ok.hi), (0.0, 1.0));
    }

    #[test]
    fn test_slice_helpers_count_and_verdict() {
        let mut bounds = vec![
            Interval::new(0.0, 1.0),                     // fine
            Interval::new(226.7, 226.699_999_999_999_9), // noise
            Interval::new(5.0, 5.0 - 1e-12),             // noise
        ];
        // Verdict BEFORE repair: no genuine emptiness present.
        assert!(!any_empty_beyond(&bounds, FEAS_TOL));
        assert_eq!(repair_subtol_crossings(&mut bounds, FEAS_TOL), 2);
        assert!(bounds.iter().all(|b| !b.is_formally_inverted()));
        // Idempotent: a second pass repairs nothing.
        assert_eq!(repair_subtol_crossings(&mut bounds, FEAS_TOL), 0);

        // ANTI-PERMISSIVENESS: a genuine crossing still reports empty, and
        // repair declines to touch it.
        bounds.push(Interval::new(1.0, 0.0));
        assert_eq!(repair_subtol_crossings(&mut bounds, FEAS_TOL), 0);
        assert!(any_empty_beyond(&bounds, FEAS_TOL));
    }

    /// Build a one-variable model `x` fixed to `[0, 0]` with a single `x >= rhs`
    /// constraint. With `rhs` a small positive number the constraint is violated
    /// by exactly `rhs` — the shape of a GDP hull perspective residual at an
    /// integer face.
    fn make_eps_violated_model(rhs: f64) -> ModelRepr {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: x,
                sense: ConstraintSense::Ge,
                rhs,
                name: Some("c1".into()),
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![0.0],
            }],
            n_vars: 1,
        }
    }

    #[test]
    fn test_fbbt_eps_violation_not_infeasible() {
        // x = 0, constraint x >= 1e-9. The body misses the bound by 1e-9, well
        // within the feasibility tolerance: FBBT must NOT collapse all bounds to
        // empty (which would fabricate an unsound infeasibility certificate).
        let model = make_eps_violated_model(1e-9);
        let bounds = fbbt(&model, 5, 1e-8);
        assert!(
            bounds[0].lo.is_finite() && bounds[0].hi.is_finite(),
            "eps-scale violation must not be treated as infeasible"
        );
        // The variable stays pinned near its fixed value, not blown up to empty.
        assert!(bounds[0].lo <= 1e-6 && bounds[0].hi >= -1e-6);
    }

    #[test]
    fn test_fbbt_real_violation_is_infeasible() {
        // x = 0, constraint x >= 0.5. The violation (0.5) exceeds the feasibility
        // tolerance, so FBBT must still detect infeasibility and empty the bounds.
        let model = make_eps_violated_model(0.5);
        let bounds = fbbt(&model, 5, 1e-8);
        assert!(
            bounds.iter().all(|b| b.is_formally_inverted()),
            "a violation beyond the feasibility tolerance must be infeasible"
        );
    }

    // ── Integrality-aware (binary-indicator) propagation ──────────

    fn scalar(arena: &mut ExprArena, name: &str, index: usize) -> ExprId {
        arena.add(ExprNode::Variable {
            name: name.into(),
            index,
            size: 1,
            shape: vec![],
        })
    }

    fn ivar(name: &str, vt: VarType, lb: f64, ub: f64) -> VarInfo {
        VarInfo {
            name: name.into(),
            var_type: vt,
            offset: 0,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    /// Build `x - coeff*b ≤ 0` with x continuous and b binary.
    /// With coeff = M this is the big-M guard `x ≤ M·b`.
    fn make_indicator_model(x_lb: f64, x_ub: f64, coeff: f64) -> ModelRepr {
        let mut arena = ExprArena::new();
        let x = scalar(&mut arena, "x", 0);
        let b = scalar(&mut arena, "b", 1);
        let c = arena.add(ExprNode::Constant(coeff));
        let mb = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c,
            right: b,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: x,
            right: mb,
        });
        ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 0.0,
                name: Some("guard".into()),
            }],
            variables: vec![
                ivar("x", VarType::Continuous, x_lb, x_ub),
                ivar("b", VarType::Binary, 0.0, 1.0),
            ],
            n_vars: 2,
        }
    }

    #[test]
    fn test_indicator_backward_infers_binary() {
        // Guard x ≤ 10·b, with branching already forcing x ∈ [3, 10].
        // Then b ≥ x/10 ≥ 0.3, and since b ∈ {0,1}, b must be 1.
        let model = make_indicator_model(3.0, 10.0, 10.0);
        let bounds = fbbt(&model, 8, 1e-9);
        assert!(!bounds.iter().any(|b| b.is_formally_inverted()));
        assert!(
            (bounds[1].lo - 1.0).abs() < 1e-9 && (bounds[1].hi - 1.0).abs() < 1e-9,
            "binary should be inferred = 1, got {:?}",
            bounds[1]
        );
    }

    #[test]
    fn test_indicator_forward_activates_guard() {
        // Guard x ≤ 10·b with b fixed to 0 (e.g. by branching). The guard then
        // forces x ≤ 0; combined with x ≥ 0 this pins x to 0.
        let mut model = make_indicator_model(0.0, 10.0, 10.0);
        model.variables[1].lb = vec![0.0];
        model.variables[1].ub = vec![0.0]; // b = 0
        let bounds = fbbt(&model, 8, 1e-9);
        assert!(!bounds.iter().any(|b| b.is_formally_inverted()));
        assert!(
            bounds[0].hi <= 1e-6,
            "deactivated guard should force x ≤ 0, got {:?}",
            bounds[0]
        );
    }

    #[test]
    fn test_indicator_infeasible_when_binary_squeezed_out() {
        // A binary forced to the fractional value 0.5 has no integer realisation:
        // snapping yields the empty interval [1, 0], a genuine infeasibility.
        let mut arena = ExprArena::new();
        let b = scalar(&mut arena, "b", 0);
        let model = ModelRepr {
            arena,
            objective: b,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: b,
                sense: ConstraintSense::Eq,
                rhs: 0.5,
                name: Some("pin".into()),
            }],
            variables: vec![ivar("b", VarType::Binary, 0.0, 1.0)],
            n_vars: 1,
        };
        let bounds = fbbt(&model, 8, 1e-9);
        assert!(
            bounds.iter().any(|b| b.is_formally_inverted()),
            "a binary squeezed to neither 0 nor 1 must be infeasible, got {:?}",
            bounds
        );
    }

    #[test]
    fn test_integer_bounds_snapped_inward() {
        // A general integer variable: 3·n ∈ [7, 17] ⇒ n ∈ [2.33, 5.67],
        // which snaps to the integer hull [3, 5].
        let mut arena = ExprArena::new();
        let n = scalar(&mut arena, "n", 0);
        let c = arena.add(ExprNode::Constant(3.0));
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c,
            right: n,
        });
        let model = ModelRepr {
            arena,
            objective: n,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body,
                    sense: ConstraintSense::Ge,
                    rhs: 7.0,
                    name: Some("lo".into()),
                },
                ConstraintRepr {
                    body,
                    sense: ConstraintSense::Le,
                    rhs: 17.0,
                    name: Some("hi".into()),
                },
            ],
            variables: vec![ivar("n", VarType::Integer, 0.0, 100.0)],
            n_vars: 1,
        };
        let bounds = fbbt(&model, 8, 1e-9);
        assert!((bounds[0].lo - 3.0).abs() < 1e-9, "lo {:?}", bounds[0]);
        assert!((bounds[0].hi - 5.0).abs() < 1e-9, "hi {:?}", bounds[0]);
    }

    #[test]
    fn test_eps_residual_does_not_fix_binary() {
        // Guard x ≤ 1e-9·b with x ∈ [0, 0]. Backward leaves b only an eps-scale
        // lower bound; the integrality pullback must NOT fix b to 1 — doing so
        // would wrongly eliminate the b = 0 disjunct and yield an unsound bound.
        let model = make_indicator_model(0.0, 0.0, 1e-9);
        let bounds = fbbt(&model, 8, 1e-9);
        assert!(!bounds.iter().any(|b| b.is_formally_inverted()));
        assert!(
            bounds[1].lo <= 1e-9 && bounds[1].hi >= 1.0 - 1e-9,
            "eps residual must leave the binary free, got {:?}",
            bounds[1]
        );
    }

    // ── C-31 (=TG-1) — FBBT array-block seeding (FIXED) ──
    //
    // `fbbt()` carries ONE `Interval` per variable *block*, and `eval_node_interval`
    // resolves every `Index{base,col}` node to that single shared block interval
    // (the column is ignored). The old seed used `v.lb.first()`/`v.ub.first()` —
    // element 0's bounds — so an array variable with heterogeneous per-element
    // bounds had element 0's (tighter) bounds illegally propagated onto every
    // other element, cutting feasible points and (on a genuine mismatch) declaring
    // a feasible model infeasible. FIX (`seed_block_interval`): seed each block
    // from the element-wise UNION [min lb, max ub], a valid outer bound for every
    // element — so the block interval never excludes a feasible argument. These
    // two tests assert the FIXED behaviour (no feasible cut; no false infeasible);
    // they FAIL on the pre-fix element-0 seed. See also the Python-side consumer
    // test `test_c31_fbbt_argument_box_envelope_contains_feasible` which pins the
    // certified-LP-relaxation reach (`_fbbt_argument_box` / `milp_relaxation.py`).

    /// Build a single continuous array variable block `x` of `size` with the given
    /// element-wise bounds, plus a constraint on element `col`: `x[col] {sense} rhs`.
    fn array_var_model(
        lb: Vec<f64>,
        ub: Vec<f64>,
        col: usize,
        sense: ConstraintSense,
        rhs: f64,
    ) -> ModelRepr {
        let size = lb.len();
        let mut arena = ExprArena::new();
        let xvar = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size,
            shape: vec![size],
        });
        let idx = arena.add(ExprNode::Index {
            base: xvar,
            index: IndexSpec::Scalar(col),
        });
        ModelRepr {
            arena,
            objective: idx,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: idx,
                sense,
                rhs,
                name: Some("c".into()),
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size,
                shape: vec![size],
                lb,
                ub,
            }],
            n_vars: size,
        }
    }

    #[test]
    fn c31_array_block_seeds_from_element_union_not_element0() {
        // x is a length-2 continuous array with heterogeneous per-element bounds:
        // lb=[8,0], ub=[10,10]. Element 1 is genuinely free in [0,10]. Constraint
        // touches element 1 trivially: `x[1] >= 0` (always satisfiable). The old
        // C-31 collapse seeded the whole block from element 0 → [8,10], erasing
        // the feasible region x[1] ∈ [0,8). The fix seeds each block from the
        // element-wise UNION [min lb, max ub] = [0,10], a valid outer bound for
        // every element, so the feasible region is preserved.
        let model = array_var_model(
            vec![8.0, 0.0],
            vec![10.0, 10.0],
            1,
            ConstraintSense::Ge,
            0.0,
        );
        let bounds = fbbt(&model, 8, 1e-9);
        // One interval per BLOCK (n_vars here = variables.len() == 1).
        assert_eq!(
            bounds.len(),
            1,
            "fbbt returns one interval per block, not per element"
        );
        // C-31 FIXED: the block interval must be the element-wise union outer
        // bound, so its lower bound is element 1's 0.0 — NOT element-0's 8.0.
        // A lower bound above 0.0 would cut the feasible region x[1] ∈ [0,8).
        assert!(
            bounds[0].lo <= 0.0 + 1e-9,
            "C-31: block must not collapse to element-0 lb=8; feasible x[1]∈[0,8) \
             would be cut. got {:?}",
            bounds[0]
        );
        assert!(
            bounds[0].hi >= 10.0 - 1e-9,
            "C-31: block upper bound must cover every element (10.0), got {:?}",
            bounds[0]
        );
    }

    #[test]
    fn c31_heterogeneous_block_no_false_infeasible() {
        // x length-2: lb=[5,0], ub=[5,3]. Element 0 is fixed at 5; element 1 is
        // free in [0,3]. Constraint `x[1] <= 3` is trivially satisfiable
        // (x=[5, 0..3] is feasible), so FBBT must NOT report infeasible.
        // The old C-31 collapse seeded the block from element 0 → [5,5]; the
        // Index on element 1 resolved to [5,5]; intersecting with (-inf,3] was
        // empty → false infeasible. The union seed [0,5] intersected with
        // (-inf,3] is [0,3] → feasible.
        let model = array_var_model(vec![5.0, 0.0], vec![5.0, 3.0], 1, ConstraintSense::Le, 3.0);
        let bounds = fbbt(&model, 8, 1e-9);
        // C-31 FIXED: a feasible model must NOT be reported infeasible.
        // "FBBT never reports feasible as infeasible."
        assert!(
            !bounds.iter().any(|b| b.is_formally_inverted()),
            "C-31: feasible model x=[5, 0..3] must not be declared infeasible, \
             got {:?}",
            bounds
        );
    }
}

#[cfg(test)]
mod entropy_tests {
    use super::*;

    /// Reference `x*ln(x)` sampled densely over a box; used to prove the
    /// analytic enclosure actually contains the function (#1242).
    fn sampled_range(lo: f64, hi: f64) -> (f64, f64) {
        let n = 20_001;
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for i in 0..n {
            let t = lo + (hi - lo) * (i as f64) / ((n - 1) as f64);
            let v = xlogx(t);
            mn = mn.min(v);
            mx = mx.max(v);
        }
        (mn, mx)
    }

    #[test]
    fn entropy_value_at_zero_is_the_limit() {
        assert_eq!(xlogx(0.0), 0.0);
        assert_eq!(xlogx(1.0), 0.0);
        assert!((xlogx(std::f64::consts::E.recip()) + std::f64::consts::E.recip()).abs() < 1e-15);
        assert!(xlogx(-0.5).is_nan(), "x < 0 is outside the domain");
        // The clamp keeps a denormal argument finite rather than -inf * 0.
        assert!(xlogx(1e-320).is_finite());
    }

    #[test]
    fn entropy_interval_is_exact_on_closed_domain() {
        // (lo, hi, expected lo, expected hi)
        let cases: &[(f64, f64, f64, f64)] = &[
            // u < 1/e: decreasing branch, so [f(u), f(0)] = [u ln u, 0].
            (0.0, 0.2, 0.2 * 0.2_f64.ln(), 0.0),
            // u == 1/e: the minimizer is the right endpoint.
            (0.0, ENTROPY_ARGMIN, ENTROPY_MIN, 0.0),
            // u > 1/e: interior minimum, max at an endpoint (both are 0 here).
            (0.0, 1.0, ENTROPY_MIN, 0.0),
            // u > 1: max at the right endpoint.
            (0.0, 2.0, ENTROPY_MIN, 2.0 * 2.0_f64.ln()),
            // strictly-interior box, minimizer inside.
            (0.1, 0.9, ENTROPY_MIN, 0.9 * 0.9_f64.ln()),
            // strictly-increasing box: both endpoints past the minimizer.
            (0.5, 0.9, 0.5 * 0.5_f64.ln(), 0.9 * 0.9_f64.ln()),
        ];
        let mut checked = 0usize;
        for &(lo, hi, elo, ehi) in cases {
            let got = entropy_interval(&Interval::new(lo, hi));
            assert!(
                (got.lo - elo).abs() < 1e-12 && (got.hi - ehi).abs() < 1e-12,
                "entropy([{lo}, {hi}]) = [{}, {}], expected [{elo}, {ehi}]",
                got.lo,
                got.hi
            );
            // And it really encloses the function, not just the formula.
            let (smn, smx) = sampled_range(lo, hi);
            assert!(
                got.lo <= smn + 1e-12 && got.hi >= smx - 1e-12,
                "entropy([{lo}, {hi}]) = [{}, {}] does not enclose sampled [{smn}, {smx}]",
                got.lo,
                got.hi
            );
            checked += 1;
        }
        assert_eq!(checked, cases.len(), "probe executed no comparisons");
    }

    #[test]
    fn entropy_interval_abstains_below_zero() {
        let got = entropy_interval(&Interval::new(-0.1, 1.0));
        assert_eq!(got.lo, f64::NEG_INFINITY);
        assert_eq!(got.hi, f64::INFINITY);
    }

    #[test]
    fn entropy_preimage_is_sound_on_each_branch() {
        // Decreasing branch [0, 1/e]: require entropy(x) <= -0.2.
        //
        // f(x) = -0.2 has roots at 0.07865836 and 0.77169097 (re-derived with
        // brentq on each side of the minimizer). An earlier version of this
        // comment quoted ~0.0712 and ~0.3070, which solve nothing nearby --
        // f(0.0712) = -0.1881, f(0.3070) = -0.3625 -- and then argued from the
        // fake second root that "both roots are below 1/e". They are not: the
        // real one is 0.7717. The branch is still unambiguous here, for the
        // other reason -- 0.7717 lies OUTSIDE `inp`, so on [0, 1/e] the
        // constraint f(x) <= -0.2 is exactly x >= 0.07865836, and the expected
        // preimage is [0.07865836, 1/e].
        let inp = Interval::new(0.0, ENTROPY_ARGMIN);
        let out = Interval::new(f64::NEG_INFINITY, -0.2);
        let pre = entropy_preimage(&inp, &out).expect("decreasing branch inverts");
        // Every point of `inp` with f(x) <= -0.2 must survive.
        let mut kept = 0usize;
        for i in 0..=10_000 {
            let x = inp.lo + (inp.hi - inp.lo) * (i as f64) / 10_000.0;
            if xlogx(x) <= -0.2 {
                assert!(
                    x >= pre.lo && x <= pre.hi,
                    "feasible x={x} cut out by preimage [{}, {}]",
                    pre.lo,
                    pre.hi
                );
                kept += 1;
            }
        }
        assert!(kept > 0, "probe found no feasible points to check");
        // ...and it must be a real tightening. Without this, every assertion
        // above is satisfied by `pre == inp` (or anything wider), so the arm
        // would pass against an `entropy_preimage` that hands the input box
        // straight back -- sound, and a complete no-op. Only the increasing
        // arm below had this check.
        assert!(
            pre.lo > inp.lo,
            "decreasing branch did not tighten: {pre:?}"
        );
        assert!(
            (pre.lo - 0.078_658_360_286_855_77).abs() < 1e-6,
            "decreasing branch cut at the wrong root: {pre:?}"
        );

        // Increasing branch [1/e, 3].
        let inp = Interval::new(ENTROPY_ARGMIN, 3.0);
        let out = Interval::new(f64::NEG_INFINITY, 1.0);
        let pre = entropy_preimage(&inp, &out).expect("increasing branch inverts");
        let mut kept2 = 0usize;
        for i in 0..=10_000 {
            let x = inp.lo + (inp.hi - inp.lo) * (i as f64) / 10_000.0;
            if xlogx(x) <= 1.0 {
                assert!(
                    x >= pre.lo && x <= pre.hi,
                    "feasible x={x} cut out by preimage [{}, {}]",
                    pre.lo,
                    pre.hi
                );
                kept2 += 1;
            }
        }
        assert!(kept2 > 0, "probe found no feasible points to check");
        // It must also be a real tightening, not the input box back.
        assert!(pre.hi < 3.0, "increasing branch did not tighten: {pre:?}");
    }

    #[test]
    fn entropy_preimage_skips_a_box_straddling_the_minimizer() {
        // The preimage there is a union of two intervals whose hull is the
        // input box; returning it would be sound but useless, and returning
        // one branch would be UNSOUND. Skip is the only correct answer.
        let inp = Interval::new(0.0, 1.0);
        let out = Interval::new(f64::NEG_INFINITY, -0.2);
        assert!(entropy_preimage(&inp, &out).is_none());
    }

    #[test]
    fn entropy_forward_fbbt_bounds_a_variable_expression() {
        let mut arena = ExprArena::new();
        let x = arena.intern(ExprNode::Variable {
            name: "y".to_string(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let e = arena.intern(ExprNode::FunctionCall {
            func: MathFunc::Entropy,
            args: vec![x],
        });
        let var_bounds = vec![Interval::new(0.0, 1.0)];
        let node_bounds = forward_propagate(&arena, e, &var_bounds);
        let got = node_bounds[e.0];
        assert!(
            (got.lo - ENTROPY_MIN).abs() < 1e-12 && got.hi.abs() < 1e-12,
            "forward FBBT gave [{}, {}], expected [-1/e, 0]",
            got.lo,
            got.hi
        );
    }

    #[test]
    fn angles_of_a_box_are_enclosed() {
        let ends = [-1e6, -3.0, -0.4, -1e-9, 0.0, 1e-9, 0.7, 2.0, 1e6];
        let (mut checked, mut narrow) = (0usize, 0usize);
        for (i, &yl) in ends.iter().enumerate() {
            for &yh in &ends[i..] {
                for (j, &xl) in ends.iter().enumerate() {
                    for &xh in &ends[j..] {
                        let r = atan2_interval(&Interval::new(yl, yh), &Interval::new(xl, xh));
                        for a in 0..=10 {
                            for b in 0..=10 {
                                let y = (yl + (yh - yl) * f64::from(a) / 10.0).min(yh);
                                let x = (xl + (xh - xl) * f64::from(b) / 10.0).min(xh);
                                let v = crate::expr::atan2(y, x);
                                assert!(r.lo <= v && v <= r.hi, "{v} at {y}, {x} is not in {r:?}");
                                checked += 1;
                            }
                        }
                        if xl > 0.0 || yl > 0.0 || yh < 0.0 {
                            let corners = [(yl, xl), (yl, xh), (yh, xl), (yh, xh)];
                            let met = |end: f64| {
                                let at = |&(y, x): &(f64, f64)| (y.atan2(x) - end).abs() < 1e-14;
                                corners.iter().any(at)
                            };
                            assert!(met(r.lo) && met(r.hi), "{r:?}");
                            narrow += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 200_000 && narrow > 1000, "{checked} {narrow}");
        let (up, all) = (Interval::new(2.0, f64::INFINITY), Interval::entire());
        let r = atan2_interval(&up, &all);
        assert!(r.lo <= 0.0 && r.lo > -1e-14 && (r.hi - std::f64::consts::PI).abs() < 1e-14);
    }

    // -- centropy x*ln(x/y) (#1661) --

    #[test]
    fn centropy_interval_encloses_sampled_values() {
        // Sample every box on a grid (including x = 0, degenerate boxes, and
        // boxes straddling and missing the minimizer y/e) at 41x41 points and
        // require each true value inside the enclosure. Also require the
        // enclosure to be tight: within 1e-9 relative of the sampled hull's
        // ends where the extremum is a sampled corner.
        let xs = [0.0, 1e-300, 1e-9, 0.01, 0.2, 0.3679, 0.5, 1.0, 3.0, 1e6];
        let ys = [1e-300, 1e-9, 0.01, 0.5, 1.0, 2.0, 1e6];
        let mut checked = 0usize;
        for (i, &xl) in xs.iter().enumerate() {
            for &xh in &xs[i..] {
                for (j, &yl) in ys.iter().enumerate() {
                    for &yh in &ys[j..] {
                        let r = centropy_interval(&Interval::new(xl, xh), &Interval::new(yl, yh));
                        assert!(r.lo <= r.hi, "empty enclosure {r:?}");
                        for a in 0..=40 {
                            let x = xl + (xh - xl) * (a as f64) / 40.0;
                            for b in 0..=40 {
                                let y = yl + (yh - yl) * (b as f64) / 40.0;
                                let v = crate::expr::centropy(x, y);
                                if !v.is_finite() {
                                    continue; // overflowed corner: enclosure is +inf
                                }
                                assert!(
                                    r.lo <= v && v <= r.hi,
                                    "x={x:e} y={y:e} v={v:e} not in [{:e}, {:e}]",
                                    r.lo,
                                    r.hi
                                );
                                checked += 1;
                            }
                        }
                        // Corner extremes are attained, so the ends are tight.
                        let top = crate::expr::centropy(xl, yl).max(crate::expr::centropy(xh, yl));
                        if top.is_finite() {
                            assert!(r.hi - top <= 1e-9 * (1.0 + top.abs()) * (1.0 + xh));
                        }
                    }
                }
            }
        }
        assert!(checked > 100_000, "only {checked} samples executed");
    }

    #[test]
    fn centropy_interval_minimum_at_interior_argmin() {
        // x in [0, 1], y = 1: min is -1/e at x = 1/e, max is 0.
        let r = centropy_interval(&Interval::new(0.0, 1.0), &Interval::new(1.0, 1.0));
        assert!((r.lo - ENTROPY_MIN).abs() < 1e-14 && r.lo <= ENTROPY_MIN);
        assert!(r.hi >= 0.0 && r.hi < 1e-14);
        // x in [1, 2], y in [1, 2]: decreasing in y, increasing in x here.
        let r = centropy_interval(&Interval::new(1.0, 2.0), &Interval::new(1.0, 2.0));
        assert!(r.lo <= -2.0f64.ln() && r.lo > -2.0f64.ln() - 1e-12);
        assert!(r.hi >= 2.0 * 2.0f64.ln() && r.hi < 2.0 * 2.0f64.ln() + 1e-12);
    }

    #[test]
    fn centropy_interval_abstains_off_domain_or_unbounded() {
        let whole = |r: Interval| r.lo == f64::NEG_INFINITY && r.hi == f64::INFINITY;
        let one = Interval::new(1.0, 2.0);
        assert!(whole(centropy_interval(&Interval::new(-1.0, 1.0), &one)));
        assert!(whole(centropy_interval(&one, &Interval::new(0.0, 1.0))));
        assert!(whole(centropy_interval(&one, &Interval::new(-1.0, 1.0))));
        assert!(whole(centropy_interval(
            &Interval::new(0.0, f64::INFINITY),
            &one
        )));
        assert!(whole(centropy_interval(
            &one,
            &Interval::new(1.0, f64::INFINITY)
        )));
    }

    #[test]
    fn centropy_preimages_keep_every_sampled_feasible_point() {
        // For each box and each output window cut from the sampled range, every
        // sampled (x, y) whose value lies in the window must survive both
        // projections. Windows are cut at sampled values, so points sit exactly
        // on the window edges -- where an unsound inversion would cut them.
        let xs = [0.0, 1e-8, 0.05, 0.3, 0.3679, 0.37, 1.0, 2.5, 40.0];
        let ys = [1e-6, 0.1, 0.9, 1.0, 3.0, 100.0];
        let n = 24;
        let (mut checked, mut tightened) = (0usize, 0usize);
        for (i, &xl) in xs.iter().enumerate() {
            for &xh in &xs[i..] {
                for (j, &yl) in ys.iter().enumerate() {
                    for &yh in &ys[j..] {
                        let (a, b) = (Interval::new(xl, xh), Interval::new(yl, yh));
                        let mut pts = Vec::new();
                        for p in 0..=n {
                            let x = (xl + (xh - xl) * (p as f64) / (n as f64)).min(xh);
                            for q in 0..=n {
                                let y = (yl + (yh - yl) * (q as f64) / (n as f64)).min(yh);
                                pts.push((x, y, crate::expr::centropy(x, y)));
                            }
                        }
                        let mut vals: Vec<f64> = pts.iter().map(|t| t.2).collect();
                        vals.sort_by(|u, v| u.partial_cmp(v).unwrap());
                        let k = vals.len();
                        let cuts = [0, k / 10, k / 3, k / 2, 2 * k / 3, 9 * k / 10, k - 1];
                        for &l in &cuts {
                            for &h in &cuts {
                                if h < l {
                                    continue;
                                }
                                for out in [
                                    Interval::new(vals[l], vals[h]),
                                    Interval::new(f64::NEG_INFINITY, vals[h]),
                                    Interval::new(vals[l], f64::INFINITY),
                                ] {
                                    let px = centropy_x_preimage(&a, &b, &out, &mut false);
                                    let py = centropy_y_preimage(&a, &b, &out);
                                    tightened += px.is_some() as usize + py.is_some() as usize;
                                    let px = px.unwrap_or(a);
                                    let py = py.unwrap_or(b);
                                    for &(x, y, v) in &pts {
                                        if v < out.lo || v > out.hi {
                                            continue;
                                        }
                                        assert!(
                                            px.lo <= x && x <= px.hi && py.lo <= y && y <= py.hi,
                                            "cut ({x:e}, {y:e}) f={v:e} out=[{:e}, {:e}] \
                                             box x[{xl:e},{xh:e}] y[{yl:e},{yh:e}] \
                                             px=[{:e},{:e}] py=[{:e},{:e}]",
                                            out.lo,
                                            out.hi,
                                            px.lo,
                                            px.hi,
                                            py.lo,
                                            py.hi
                                        );
                                        checked += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            checked > 1_000_000,
            "only {checked} feasible samples executed"
        );
        assert!(tightened > 1_000, "only {tightened} projections tightened");
    }

    #[test]
    fn centropy_preimages_tighten_a_known_case() {
        // x*ln(x/y) <= 0 with y in [1, 2] forces x <= y <= 2 for x in [0, 10];
        let a = Interval::new(0.0, 10.0);
        let b = Interval::new(1.0, 2.0);
        let px = centropy_x_preimage(&a, &b, &Interval::new(f64::NEG_INFINITY, 0.0), &mut false)
            .unwrap();
        assert!(px.hi >= 2.0 && px.hi < 2.0 + 1e-6, "{px:?}");
        // f >= -0.1 with x in [0, 1]: at x = 0 every y qualifies -> no bound.
        assert!(centropy_y_preimage(
            &Interval::new(0.0, 1.0),
            &Interval::new(1e-3, 5.0),
            &Interval::new(-0.1, f64::INFINITY),
        )
        .is_none());
        // f <= -0.3 with x in [0.1, 1]: y >= min x*exp(0.3/x) = 0.3*e at x = 0.3.
        let py = centropy_y_preimage(
            &Interval::new(0.1, 1.0),
            &Interval::new(1e-3, 5.0),
            &Interval::new(f64::NEG_INFINITY, -0.3),
        )
        .unwrap();
        let want = 0.3 * std::f64::consts::E;
        assert!(py.lo <= want && py.lo > want - 1e-12, "{py:?}");
    }

    #[test]
    fn centropy_forward_fbbt_bounds_a_two_argument_call() {
        let mut arena = ExprArena::new();
        let x = arena.intern(ExprNode::Variable {
            name: "x".to_string(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.intern(ExprNode::Variable {
            name: "y".to_string(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let e = arena.intern(ExprNode::FunctionCall {
            func: MathFunc::Centropy,
            args: vec![x, y],
        });
        let var_bounds = vec![Interval::new(0.0, 1.0), Interval::new(1.0, 1.0)];
        let node_bounds = forward_propagate(&arena, e, &var_bounds);
        let got = node_bounds[e.0];
        assert!(
            (got.lo - ENTROPY_MIN).abs() < 1e-12 && got.hi.abs() < 1e-12,
            "forward FBBT gave [{}, {}], expected [-1/e, 0]",
            got.lo,
            got.hi
        );
    }

    /// The third argument of a `min` or `max` counts, in the value and in the range. Both
    /// used to stop at the second, so the range left out the true value.
    #[test]
    fn min_and_max_read_every_argument() {
        for (func, at) in [(MathFunc::Max, 5.0), (MathFunc::Min, -4.0)] {
            let mut arena = ExprArena::new();
            let args: Vec<ExprId> = (0..3)
                .map(|index| {
                    arena.add(ExprNode::Variable {
                        name: format!("x{index}"),
                        index,
                        size: 1,
                        shape: vec![],
                    })
                })
                .collect();
            let e = arena.add(ExprNode::FunctionCall { func, args });
            assert_eq!(arena.evaluate(e, &[0.0, 1.0, at]), at);
            let unit = Interval::new(0.0, 1.0);
            let bounds = [unit, unit, Interval::new(at - 1.0, at)];
            let got = forward_propagate(&arena, e, &bounds)[e.0];
            assert!(got.lo <= at && at <= got.hi, "{got:?} misses {at}");
        }
    }
}

#[cfg(test)]
mod min_distance_fixture_tests {
    //! Regression fixtures kept from the retired `DISCOPT_FBBT_EVEN_POW_HOLE`
    //! (#1521; measurement in `docs/dev/flag-retirement-audit.md`): minimum
    //! distance rows `Σ (x_a - x_b)^2 >= rhs`, written as `^2` and as the
    //! self-product `(x_a - x_b)*(x_a - x_b)` (shared and copied difference node)
    //! that real MINLPLib instances use. FBBT must never cut a feasible point of
    //! them, whatever it infers.
    use super::*;
    use crate::expr::*;

    #[derive(Clone, Copy, Debug)]
    enum SqForm {
        Pow,
        MulShared,
        MulCopy,
    }

    fn var(arena: &mut ExprArena, i: usize) -> ExprId {
        arena.add(ExprNode::Variable {
            name: format!("x{i}"),
            index: i,
            size: 1,
            shape: vec![],
        })
    }

    fn min_distance_model(
        form: SqForm,
        pairs: &[(usize, usize)],
        rhs: f64,
        lb: &[f64],
        ub: &[f64],
    ) -> ModelRepr {
        let mut arena = ExprArena::new();
        let vars: Vec<ExprId> = (0..lb.len()).map(|i| var(&mut arena, i)).collect();
        let two = arena.add(ExprNode::Constant(2.0));
        let mut body: Option<ExprId> = None;
        for &(a, b) in pairs {
            let diff = |arena: &mut ExprArena| {
                arena.add(ExprNode::BinaryOp {
                    op: BinOp::Sub,
                    left: vars[a],
                    right: vars[b],
                })
            };
            let d = diff(&mut arena);
            let (op, right) = match form {
                SqForm::Pow => (BinOp::Pow, two),
                SqForm::MulShared => (BinOp::Mul, d),
                SqForm::MulCopy => (BinOp::Mul, diff(&mut arena)),
            };
            let sq = arena.add(ExprNode::BinaryOp { op, left: d, right });
            body = Some(match body {
                None => sq,
                Some(acc) => arena.add(ExprNode::BinaryOp {
                    op: BinOp::Add,
                    left: acc,
                    right: sq,
                }),
            });
        }
        ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: body.unwrap(),
                sense: ConstraintSense::Ge,
                rhs,
                name: None,
            }],
            variables: (0..lb.len())
                .map(|i| VarInfo {
                    name: format!("x{i}"),
                    var_type: VarType::Continuous,
                    offset: i,
                    size: 1,
                    shape: vec![],
                    lb: vec![lb[i]],
                    ub: vec![ub[i]],
                })
                .collect(),
            n_vars: lb.len(),
        }
    }

    /// Random min-distance boxes in all three forms: no sampled feasible point
    /// leaves the FBBT box and no feasible box is declared empty. Ends with
    /// executed-assertion counts per form (CLAUDE.md §6).
    #[test]
    fn min_distance_rows_never_cut_a_feasible_point() {
        for form in [SqForm::Pow, SqForm::MulShared, SqForm::MulCopy] {
            let mut s: u64 = 0x9e3779b97f4a7c15;
            let mut next = move || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64) / ((1u64 << 53) as f64)
            };
            let mut feasible_checked = 0usize;
            for _ in 0..400 {
                let d = 1 + (next() * 3.0) as usize;
                let n = 2 * d;
                let mut lb = vec![0.0; n];
                let mut ub = vec![0.0; n];
                for i in 0..n {
                    let c = next() * 4.0 - 2.0;
                    let w = 0.05 + next() * 2.0;
                    lb[i] = c - w * next();
                    ub[i] = c + w * next();
                }
                let pairs: Vec<(usize, usize)> = (0..d).map(|k| (k, d + k)).collect();
                let rhs = next() * 2.0;
                let got = fbbt(&min_distance_model(form, &pairs, rhs, &lb, &ub), 50, 1e-9);
                let empty = got.iter().any(|b| b.lo > b.hi);
                for _ in 0..300 {
                    let x: Vec<f64> = (0..n).map(|i| lb[i] + next() * (ub[i] - lb[i])).collect();
                    let lhs: f64 = pairs.iter().map(|&(a, b)| (x[a] - x[b]).powi(2)).sum();
                    if lhs < rhs {
                        continue;
                    }
                    assert!(
                        !empty,
                        "{form:?}: declared infeasible but {x:?} is feasible"
                    );
                    for i in 0..n {
                        assert!(
                            x[i] >= got[i].lo - 1e-9 && x[i] <= got[i].hi + 1e-9,
                            "{form:?}: feasible {x:?} cut at x{i}: {:?}",
                            got[i]
                        );
                    }
                    feasible_checked += 1;
                }
            }
            println!("min_distance[{form:?}]: feasible_checked={feasible_checked}");
            assert!(feasible_checked > 1000, "{form:?}: probe did not fire");
        }
    }
}

/// #1582: a single-argument `Prod` over an ARRAY is the product of all its
/// elements, not the identity on the argument's hull.
#[cfg(test)]
mod prod_reduction_tests {
    use super::*;
    use crate::expr::*;

    /// `p - prod(x) == 0` with `x` a block of `lb.len()` elements and `p` scalar.
    fn prod_model(lb: &[f64], ub: &[f64], p_lb: f64, p_ub: f64) -> ModelRepr {
        let n = lb.len();
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: n,
            shape: vec![n],
        });
        let p = arena.add(ExprNode::Variable {
            name: "p".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let prod = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Prod,
            args: vec![x],
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: p,
            right: prod,
        });
        ModelRepr {
            arena,
            objective: p,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: Some("c".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: n,
                    shape: vec![n],
                    lb: lb.to_vec(),
                    ub: ub.to_vec(),
                },
                VarInfo {
                    name: "p".into(),
                    var_type: VarType::Continuous,
                    offset: n,
                    size: 1,
                    shape: vec![],
                    lb: vec![p_lb],
                    ub: vec![p_ub],
                },
            ],
            n_vars: n + 1,
        }
    }

    /// The reviewer's repro: the true `p` range is `[-4, -0.5]`; the identity rule
    /// returned the block hull `[-1, 2]` and cut every `p < -1`.
    #[test]
    fn prod_of_array_is_not_identity() {
        let m = prod_model(&[1.0, 1.0, -1.0], &[2.0, 2.0, -0.5], -10.0, 10.0);
        let b = fbbt(&m, 20, 1e-9);
        assert!(
            b[1].lo <= -4.0 && b[1].hi >= -0.5,
            "p bound {:?} does not contain the true range [-4, -0.5]",
            b[1]
        );
    }

    #[test]
    fn interval_prod_of_counts() {
        let a = Interval::new(-1.0, 2.0);
        let one = interval_prod_of(a, Some(0));
        assert!(one.lo == 1.0 && one.hi == 1.0);
        let same = interval_prod_of(a, Some(1));
        assert!(same.lo == a.lo && same.hi == a.hi);
        // Independent product, not a^2 (which would be [0, 4]).
        let two = interval_prod_of(a, Some(2));
        assert!(two.lo <= -2.0 && two.hi >= 4.0, "{two:?}");
        assert!(two.lo >= -2.0 - 1e-12 && two.hi <= 4.0 + 1e-12, "{two:?}");
        let three = interval_prod_of(a, Some(3));
        assert!(three.lo <= -4.0 && three.hi >= 8.0, "{three:?}");
        assert!(
            three.lo >= -4.0 - 1e-12 && three.hi <= 8.0 + 1e-12,
            "{three:?}"
        );
        let e = interval_prod_of(a, None);
        assert!(e.lo == f64::NEG_INFINITY && e.hi == f64::INFINITY);
        // Square-and-multiply encloses the linear fold for every k.
        let b = Interval::new(-0.7, 1.3);
        for k in 2..40usize {
            let mut lin = b;
            for _ in 1..k {
                lin = interval_mul(&lin, &b);
            }
            let fast = interval_prod_of(b, Some(k));
            assert!(fast.lo <= lin.lo + 1e-12 * lin.lo.abs().max(1.0), "k={k}");
            assert!(fast.hi >= lin.hi - 1e-12 * lin.hi.abs().max(1.0), "k={k}");
        }
    }

    /// Feasible-point sampling: no point with `p = prod(x)` inside random boxes
    /// may be cut, and an executed-check count proves the probe fired.
    #[test]
    fn prod_fbbt_never_cuts_a_feasible_point() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut checks = 0usize;
        for _ in 0..400 {
            let n = 2 + (next() * 4.0) as usize; // 2..=5 elements
            let lb: Vec<f64> = (0..n).map(|_| -3.0 + 6.0 * next()).collect();
            let ub: Vec<f64> = lb.iter().map(|l| l + 3.0 * next()).collect();
            let m = prod_model(&lb, &ub, -50.0, 50.0);
            let b = fbbt(&m, 20, 1e-9);
            for _ in 0..20 {
                let x: Vec<f64> = (0..n).map(|i| lb[i] + next() * (ub[i] - lb[i])).collect();
                let p: f64 = x.iter().product();
                if p.abs() > 50.0 {
                    continue;
                }
                assert!(
                    b.iter().all(|iv| iv.lo <= iv.hi),
                    "declared infeasible but x={x:?}, p={p} is feasible"
                );
                assert!(
                    p >= b[1].lo - 1e-9 && p <= b[1].hi + 1e-9,
                    "feasible p={p} (x={x:?}) cut: p bound {:?}",
                    b[1]
                );
                let hull = b[0];
                assert!(
                    x.iter()
                        .all(|xi| *xi >= hull.lo - 1e-9 && *xi <= hull.hi + 1e-9),
                    "feasible x={x:?} cut from block hull {hull:?}"
                );
                checks += 1;
            }
        }
        println!("prod_fbbt sampling: executed checks={checks}");
        assert!(checks > 2000, "probe did not fire: {checks} checks");
    }

    /// A one-element argument keeps the identity rule, which is right there.
    #[test]
    fn prod_of_scalar_is_identity() {
        let m = prod_model(&[-2.0], &[3.0], -10.0, 10.0);
        let b = fbbt(&m, 20, 1e-9);
        assert!(
            (b[1].lo + 2.0).abs() < 1e-12 && (b[1].hi - 3.0).abs() < 1e-12,
            "{:?}",
            b[1]
        );
    }
}

/// #1908: inverse/limit rules of the unary FBBT. Each test checks the exact
/// failure the issue reported, then samples points to show no feasible
/// argument is cut.
#[cfg(test)]
mod tests_1908 {
    use super::*;
    use crate::expr::*;
    use crate::signed_power::SignedPower;
    use std::f64::consts::FRAC_PI_2;

    /// Backward-propagate `func(x) in out` on `x in [lo, hi]`; the new box of x.
    fn unary_preimage(func: MathFunc, lo: f64, hi: f64, out: Interval) -> Interval {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let f = arena.add(ExprNode::FunctionCall {
            func,
            args: vec![x],
        });
        let box0 = vec![Interval::new(lo, hi)];
        let nb = forward_propagate(&arena, f, &box0);
        let mut vb = box0.clone();
        backward_propagate(&arena, f, out, &nb, &mut vb);
        vb[0]
    }

    fn unary_image(func: MathFunc, lo: f64, hi: f64) -> Interval {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let f = arena.add(ExprNode::FunctionCall {
            func,
            args: vec![x],
        });
        forward_propagate(&arena, f, &[Interval::new(lo, hi)])[f.0]
    }

    fn is_entire(i: Interval) -> bool {
        i.lo == f64::NEG_INFINITY && i.hi == f64::INFINITY
    }

    fn sigmoid(x: f64) -> f64 {
        0.5 + 0.5 * (0.5 * x).tanh()
    }

    fn softplus(x: f64) -> f64 {
        x.max(0.0) + (-x.abs()).exp().ln_1p()
    }

    /// Deterministic uniform draws in [0, 1).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn output_at_the_range_limit_leaves_that_side_unbounded() {
        // tanh(x) >= 0.5 on [0, 50]: x = 45 is feasible; the clamp gave x <= 14.16.
        let t = unary_preimage(MathFunc::Tanh, 0.0, 50.0, Interval::new(0.5, f64::INFINITY));
        assert_eq!(t.hi, 50.0, "{t:?}");
        assert!(
            t.lo <= 0.5f64.atanh() && t.lo > 0.5f64.atanh() - 1e-12,
            "{t:?}"
        );

        let s = unary_preimage(
            MathFunc::Sigmoid,
            0.0,
            50.0,
            Interval::new(0.6, f64::INFINITY),
        );
        let logit = (0.6f64 / 0.4).ln();
        assert_eq!(s.hi, 50.0, "{s:?}");
        assert!(s.lo <= logit && s.lo > logit - 1e-12, "{s:?}");

        let e = unary_preimage(MathFunc::Erf, 0.0, 50.0, Interval::new(0.5, f64::INFINITY));
        assert_eq!(e.hi, 50.0, "{e:?}");
        let erfinv_half = 0.476_936_276_204_469_9;
        assert!(e.lo <= erfinv_half && e.lo > erfinv_half - 1e-12, "{e:?}");

        // atan(x) <= 2 holds everywhere (2 > pi/2); the clamp gave x <= ~1e12.
        let a = unary_preimage(
            MathFunc::Atan,
            0.0,
            1e13,
            Interval::new(f64::NEG_INFINITY, 2.0),
        );
        assert_eq!(a.hi, 1e13, "{a:?}");

        // softplus(x) >= 0 holds everywhere; the clamp gave x >= -27.6.
        let p = unary_preimage(
            MathFunc::Softplus,
            -50.0,
            50.0,
            Interval::new(0.0, f64::INFINITY),
        );
        assert_eq!(p.lo, -50.0, "{p:?}");
    }

    #[test]
    fn increasing_inverses_never_cut_a_sampled_feasible_point() {
        type F = fn(f64) -> f64;
        let signed = |p| MathFunc::SignedPower(SignedPower::new(p).unwrap());
        let cases: [(MathFunc, F, f64); 11] = [
            (MathFunc::Expm1, f64::exp_m1, 60.0),
            (MathFunc::Tanh, f64::tanh, 40.0),
            (MathFunc::Atan, f64::atan, 1e17),
            (MathFunc::Sigmoid, sigmoid, 60.0),
            (MathFunc::Erf, libm::erf, 8.0),
            (MathFunc::Softplus, softplus, 60.0),
            (MathFunc::NormCdf, normal::norm_cdf, 37.0),
            (MathFunc::LogNormCdf, normal::log_norm_cdf, 38.0),
            (MathFunc::LogNormCdf, normal::log_norm_cdf, 1e6),
            (signed(2.0), |t| t * t.abs(), 1e6),
            (signed(0.5), |t| t.signum() * t.abs().sqrt(), 1e6),
        ];
        let mut rng = Lcg(1908);
        let mut checks = 0usize;
        for (func, f, span) in cases {
            for _ in 0..400 {
                // Arguments spread on a log scale so both the interior and the
                // saturated tails (where the old clamps cut) are hit.
                let mag = span.powf(rng.next());
                let x = if func == MathFunc::Softplus || rng.next() < 0.5 {
                    mag * if rng.next() < 0.5 { -1.0 } else { 1.0 }
                } else {
                    mag
                };
                let y = f(x);
                // An output band around f(x), at most a few ulps wide on each
                // side, so the inverse has to be tight to be sound.
                let w = 4.0 * f64::EPSILON * y.abs().max(f64::MIN_POSITIVE);
                let out = match (rng.next() * 3.0) as u32 {
                    0 => Interval::new(y - w, f64::INFINITY),
                    1 => Interval::new(f64::NEG_INFINITY, y + w),
                    _ => Interval::new(y - w, y + w),
                };
                let (lo, hi) = (-span.max(1.0) * 2.0, span.max(1.0) * 2.0);
                let pre = unary_preimage(func, lo, hi, out);
                assert!(
                    pre.lo <= x && x <= pre.hi,
                    "{func:?}: x={x:e} f(x)={y:e} out={out:?} cut, preimage {pre:?}"
                );
                checks += 1;
            }
        }
        assert_eq!(checks, 4400);
    }

    #[test]
    fn expm1_keeps_its_digits_near_zero() {
        // #2780: `exp(1e-8) - 1` is off by 6e-9 relative; the image must be the
        // correctly computed one, a few ulps wide, on either side of zero.
        for x in [1e-8f64, -1e-8, 1e-17, -1e-17, 1e-300] {
            let r = unary_image(MathFunc::Expm1, x, x);
            let y = x.exp_m1();
            assert!(r.lo <= y && y <= r.hi, "{x:e}: {r:?}");
            assert!(r.hi - r.lo <= 1e-14 * x.abs(), "{x:e}: {r:?}");
        }
        // The range limit -1: attained by no x, so it cuts nothing from below.
        let r = unary_image(MathFunc::Expm1, -1e3, 0.0);
        assert_eq!(r.lo, -1.0);
        let p = unary_preimage(
            MathFunc::Expm1,
            -50.0,
            50.0,
            Interval::new(-1.0, f64::INFINITY),
        );
        assert_eq!((p.lo, p.hi), (-50.0, 50.0));
    }

    #[test]
    fn atanh_image_is_unbounded_at_the_domain_edges() {
        // x in [0.9, 1 - 1e-14] and x = tanh(14.5) is inside: the image must
        // reach atanh(tanh(14.5)) ~ 14.5, not stop at atanh(1 - 1e-12) ~ 14.16.
        let r = unary_image(MathFunc::Atanh, 0.9, 1.0 - 1e-14);
        assert!(r.hi >= (1.0f64 - 1e-14).atanh(), "{r:?}");
        assert!(r.hi > 16.0, "{r:?}");
        let up = unary_image(MathFunc::Atanh, 0.5, 1.0);
        assert_eq!(up.hi, f64::INFINITY);
        let down = unary_image(MathFunc::Atanh, -1.0, 0.0);
        assert_eq!(down.lo, f64::NEG_INFINITY);
        // Near -1 the old clamp overestimated the lower end.
        let near = unary_image(MathFunc::Atanh, -1.0 + 1e-14, 0.0);
        assert!(near.lo <= (-1.0f64 + 1e-14).atanh(), "{near:?}");
    }

    #[test]
    fn tan_box_across_a_pole_is_unbounded() {
        // The double pi/2 sits below the real pole, so [pi/2, 2] straddles it.
        assert!(is_entire(interval_tan(&Interval::new(FRAC_PI_2, 2.0))));
        assert!(is_entire(interval_tan(&Interval::new(1.57, 2.0))));
        assert!(is_entire(interval_tan(&Interval::new(-FRAC_PI_2, 0.0))));
        // ...and backward propagation does not tighten through it.
        let b = unary_preimage(
            MathFunc::Tan,
            FRAC_PI_2,
            2.0,
            Interval::new(f64::NEG_INFINITY, -1.0),
        );
        assert_eq!((b.lo, b.hi), (FRAC_PI_2, 2.0));
        // A box certifiably inside one branch still tightens soundly.
        let c = unary_preimage(
            MathFunc::Tan,
            1.6,
            2.0,
            Interval::new(f64::NEG_INFINITY, -10.0),
        );
        let edge = std::f64::consts::PI - 10f64.atan();
        assert!(c.lo == 1.6 && c.hi >= edge && c.hi < edge + 1e-9, "{c:?}");
    }

    #[test]
    fn tan_image_contains_sampled_points() {
        let mut rng = Lcg(19081);
        let mut checks = 0usize;
        for _ in 0..3000 {
            let a = (rng.next() - 0.5) * 40.0;
            // Widths from 1e-12 to ~4, so many boxes end within ulps of a pole.
            let b = a + 4.0 * 1e-12f64.powf(rng.next());
            let img = interval_tan(&Interval::new(a, b));
            assert!(img.lo <= img.hi, "inverted image {img:?} on [{a}, {b}]");
            for k in 0..=4 {
                let p = a + (b - a) * (k as f64) / 4.0;
                let v = p.tan();
                assert!(img.lo <= v && v <= img.hi, "tan({p}) = {v} outside {img:?}");
                checks += 1;
            }
        }
        // Boxes starting at the double of each pole, the case that used to invert.
        for k in -6i32..=6 {
            let pole = (k as f64 + 0.5) * std::f64::consts::PI;
            for lo in [pole, pole.next_up(), pole.next_down()] {
                let img = interval_tan(&Interval::new(lo, lo + 0.3));
                assert!(img.lo <= img.hi, "inverted image {img:?} at {lo}");
                let v = lo.tan();
                assert!(
                    img.lo <= v && v <= img.hi,
                    "tan({lo}) = {v} outside {img:?}"
                );
                checks += 1;
            }
        }
        assert_eq!(checks, 15_000 + 39);
    }
}

#[cfg(test)]
mod tests_1990 {
    use super::*;

    fn iv(lo: f64, hi: f64) -> Interval {
        Interval::new(lo, hi)
    }

    /// The ex1252a row `x18 = 0.0025*x9*x3` at `x18 = 1`, `0.0025*x9 in [0, 1]`,
    /// `x3 in [0, 3]`: `x3 >= 1` and `0.0025*x9 >= 1/3`.
    #[test]
    fn product_bounds_a_factor_whose_cofactor_touches_zero() {
        let x3 =
            extended_mul_preimage(&iv(1.0, 1.0), &iv(0.0, 1.0), &iv(0.0, 3.0), &mut false).unwrap();
        assert!(
            x3.lo <= 1.0 && x3.lo > 1.0 - 1e-12 && x3.hi == 3.0,
            "{x3:?}"
        );
        let s =
            extended_mul_preimage(&iv(1.0, 1.0), &iv(0.0, 3.0), &iv(0.0, 1.0), &mut false).unwrap();
        assert!(
            s.lo <= 1.0 / 3.0 && s.lo > 1.0 / 3.0 - 1e-12 && s.hi == 1.0,
            "{s:?}"
        );
    }

    #[test]
    fn signs_and_straddling_cofactor() {
        // a*b in [2, 5], b in [-4, 0], a in [-10, 10]  ->  a <= 2/(-4) = -0.5.
        let a = extended_mul_preimage(&iv(2.0, 5.0), &iv(-4.0, 0.0), &iv(-10.0, 10.0), &mut false)
            .unwrap();
        assert!(
            a.lo == -10.0 && a.hi >= -0.5 && a.hi < -0.5 + 1e-12,
            "{a:?}"
        );
        // a*b in [-5, -2], b in [0, 4]  ->  a <= -0.5.
        let a = extended_mul_preimage(&iv(-5.0, -2.0), &iv(0.0, 4.0), &iv(-10.0, 10.0), &mut false)
            .unwrap();
        assert!(
            a.lo == -10.0 && a.hi >= -0.5 && a.hi < -0.5 + 1e-12,
            "{a:?}"
        );
        // a*b in [2, 5], b in [-1, 4], a in [-1, 10]: rays (-inf, -2] and [0.5, inf);
        // the first misses a's box, so a >= 0.5.
        let a = extended_mul_preimage(&iv(2.0, 5.0), &iv(-1.0, 4.0), &iv(-1.0, 10.0), &mut false)
            .unwrap();
        assert!(a.lo <= 0.5 && a.lo > 0.5 - 1e-12 && a.hi == 10.0, "{a:?}");
        // Both rays meet a's box: the hull is the box, so nothing is returned.
        assert!(
            extended_mul_preimage(&iv(2.0, 5.0), &iv(-1.0, 4.0), &iv(-3.0, 10.0), &mut false)
                .is_none()
        );
    }

    /// A sentinel-sized cofactor side is unbounded: `x * y == 1`, `y in [0, 9.999e19]`
    /// gives `x >= 0` exactly, not `x >= 1 / 9.999e19` (which cuts `x = 1e-25`).
    #[test]
    fn a_sentinel_cofactor_side_is_unbounded() {
        let free = iv(-9.999e19, 9.999e19);
        let x =
            extended_mul_preimage(&iv(1.0, 1.0), &iv(0.0, 9.999e19), &free, &mut false).unwrap();
        assert_eq!((x.lo, x.hi), (0.0, 9.999e19), "{x:?}");
        let x = extended_mul_preimage(&iv(1.0, 1.0), &iv(-1e20, 0.0), &free, &mut false).unwrap();
        assert_eq!((x.lo, x.hi), (-9.999e19, 0.0), "{x:?}");
        let x = extended_mul_preimage(&iv(-3.0, -1.0), &iv(0.0, 1e20), &free, &mut false).unwrap();
        assert_eq!((x.lo, x.hi), (-9.999e19, 0.0), "{x:?}");
    }

    #[test]
    fn declines_when_nothing_follows() {
        // The product may be zero.
        assert!(
            extended_mul_preimage(&iv(0.0, 1.0), &iv(0.0, 1.0), &iv(0.0, 3.0), &mut false)
                .is_none()
        );
        assert!(
            extended_mul_preimage(&iv(-1.0, 1.0), &iv(0.0, 1.0), &iv(0.0, 3.0), &mut false)
                .is_none()
        );
        // The cofactor is the point 0: no a exists, but that verdict is not ours.
        assert!(
            extended_mul_preimage(&iv(1.0, 1.0), &iv(0.0, 0.0), &iv(0.0, 3.0), &mut false)
                .is_none()
        );
        // The cofactor is unbounded: a >= 1/inf = 0 is already a's box.
        assert!(extended_mul_preimage(
            &iv(1.0, 1.0),
            &iv(0.0, f64::INFINITY),
            &iv(0.0, 3.0),
            &mut false
        )
        .is_none());
    }

    /// Soundness by sampling: every (a, b) in the boxes with a*b in t keeps a inside
    /// the returned interval. A deterministic LCG keeps the test reproducible.
    #[test]
    fn preimage_never_cuts_a_feasible_point() {
        let mut state: u64 = 0x1990;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let (mut executed, mut tightened) = (0usize, 0usize);
        for _ in 0..400 {
            let mut pick = |w: f64| (next() - 0.5) * w;
            let (bl, bh) = {
                let (p, q) = (pick(8.0), pick(8.0));
                // Make the cofactor contain zero, the only case the preimage handles.
                (p.min(q).min(0.0), p.max(q).max(0.0))
            };
            let (al, ah) = {
                let (p, q) = (pick(8.0), pick(8.0));
                (p.min(q), p.max(q))
            };
            let (tl, th) = {
                let (p, q) = (pick(10.0), pick(10.0));
                (p.min(q), p.max(q))
            };
            let Some(out) =
                extended_mul_preimage(&iv(tl, th), &iv(bl, bh), &iv(al, ah), &mut false)
            else {
                continue;
            };
            tightened += 1;
            for i in 0..=40 {
                for j in 0..=40 {
                    let a = al + (ah - al) * i as f64 / 40.0;
                    let b = bl + (bh - bl) * j as f64 / 40.0;
                    if a * b >= tl && a * b <= th {
                        executed += 1;
                        assert!(
                            a >= out.lo && a <= out.hi,
                            "cut a={a} (b={b}, t=[{tl},{th}], b in [{bl},{bh}]) -> {out:?}"
                        );
                    }
                }
            }
        }
        assert!(
            tightened >= 50 && executed >= 1000,
            "{tightened} tightenings, {executed} checks"
        );
    }
}

#[cfg(test)]
mod tests_1982 {
    //! #1982: presolve FBBT's sign / domain backward rules (`DISCOPT_FBBT_SIGN_DOMAIN`).
    use super::*;
    use crate::expr::{ConstraintRepr, VarInfo};

    /// FBBT of one constraint `body == rhs` over `x0, x1` with the given boxes, the
    /// flag forced `on` for this thread only.
    fn fbbt_1982(
        build: impl Fn(&mut ExprArena, ExprId, ExprId) -> ExprId,
        rhs: f64,
        x0: (f64, f64),
        x1: (f64, f64),
        on: bool,
    ) -> Vec<Interval> {
        let mut arena = ExprArena::new();
        let v0 = arena.add(ExprNode::Variable {
            name: "x0".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let v1 = arena.add(ExprNode::Variable {
            name: "x1".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let body = build(&mut arena, v0, v1);
        let var = |name: &str, offset: usize, b: (f64, f64)| VarInfo {
            name: name.into(),
            var_type: VarType::Continuous,
            offset,
            size: 1,
            shape: vec![],
            lb: vec![b.0],
            ub: vec![b.1],
        };
        let model = ModelRepr {
            arena,
            objective: v0,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs,
                name: None,
            }],
            variables: vec![var("x0", 0, x0), var("x1", 1, x1)],
            n_vars: 2,
        };
        SIGN_DOMAIN_FORCE.with(|c| c.set(Some(on)));
        let out = fbbt(&model, 20, 1e-9);
        SIGN_DOMAIN_FORCE.with(|c| c.set(None));
        out
    }

    fn mul(a: &mut ExprArena, x: ExprId, y: ExprId) -> ExprId {
        a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: y,
        })
    }

    fn pow_minus(p: f64) -> impl Fn(&mut ExprArena, ExprId, ExprId) -> ExprId {
        // x1 - x0**p  (== 0)
        move |a: &mut ExprArena, x0: ExprId, x1: ExprId| {
            let c = a.add(ExprNode::Constant(p));
            let pw = a.add(ExprNode::BinaryOp {
                op: BinOp::Pow,
                left: x0,
                right: c,
            });
            a.add(ExprNode::BinaryOp {
                op: BinOp::Sub,
                left: x1,
                right: pw,
            })
        }
    }

    const FREE: (f64, f64) = (-9.999e19, 9.999e19);

    /// `wallfix`'s row: `x0 * x1 == 1`, `x1 >= 0`, `x0` free. Dividing by a factor
    /// that merely touches zero is the retired `DISCOPT_FBBT_ONE_SIDED_DIV` (#1616),
    /// so the sign/domain rules must leave every such product box exactly as OFF
    /// does -- including when the product excludes 0 or the partner straddles it.
    #[test]
    fn fbbt_1982_does_not_revive_the_one_sided_product_division() {
        let cases = [
            (1.0, (0.0, 9.999e19)),
            (1.0, (0.0, 4.0)),
            (-2.0, (-4.0, 0.0)),
            (0.0, (0.0, 4.0)),
            (1.0, (-1.0, 4.0)),
        ];
        for (rhs, partner) in cases {
            let off = fbbt_1982(mul, rhs, FREE, partner, false);
            let on = fbbt_1982(mul, rhs, FREE, partner, true);
            assert_eq!(
                (off[0].lo, off[0].hi),
                (on[0].lo, on[0].hi),
                "rhs {rhs} {partner:?}"
            );
        }
        assert_eq!(cases.len(), 5);
    }

    /// `x1 == x0 ** 0.75`: a non-integer power is real-valued only on `x0 >= 0`.
    /// Integer exponents are untouched (`x0 ** 3` keeps its negative branch).
    #[test]
    fn fbbt_1982_non_integer_power_domain() {
        let off = fbbt_1982(pow_minus(0.75), 0.0, (-5.0, 5.0), (0.0, 10.0), false);
        assert_eq!(off[0].lo, -5.0, "control: OFF keeps x0 >= -5: {:?}", off[0]);
        let on = fbbt_1982(pow_minus(0.75), 0.0, (-5.0, 5.0), (0.0, 10.0), true);
        assert_eq!(on[0].lo, 0.0, "ON: x0 ** 0.75 needs x0 >= 0: {:?}", on[0]);
        let neg_p = fbbt_1982(pow_minus(-0.5), 0.0, (-5.0, 5.0), (0.0, 10.0), true);
        assert_eq!(neg_p[0].lo, 0.0, "x0 ** -0.5 needs x0 >= 0: {:?}", neg_p[0]);
        let cube = fbbt_1982(pow_minus(3.0), 0.0, (-5.0, 5.0), (-200.0, 200.0), true);
        assert_eq!(
            cube[0].lo, -5.0,
            "an odd integer power keeps x0 < 0: {:?}",
            cube[0]
        );
    }

    /// #1979: `x0 * log(x0)` -- the product's other factor `x0` is free, so the
    /// ordinary backward walk never divides and never reaches `log`; the
    /// structural domain pass still imposes `x0 >= 0`, in a constraint body AND
    /// when the term lives only in the objective.
    #[test]
    fn fbbt_1979_function_domain_reaches_a_log_inside_a_product() {
        let xlogx = |a: &mut ExprArena, x0: ExprId, x1: ExprId| {
            let lg = a.add(ExprNode::FunctionCall {
                func: MathFunc::Log,
                args: vec![x0],
            });
            let p = a.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: x0,
                right: lg,
            });
            a.add(ExprNode::BinaryOp {
                op: BinOp::Sub,
                left: p,
                right: x1,
            })
        };
        let off = fbbt_1982(xlogx, 0.0, FREE, FREE, false);
        assert_eq!(
            off[0].lo, -9.999e19,
            "control: OFF leaves x0 free: {:?}",
            off[0]
        );
        let on = fbbt_1982(xlogx, 0.0, FREE, FREE, true);
        assert_eq!(on[0].lo, 0.0, "ON: log needs x0 >= 0: {:?}", on[0]);

        // The same term in the objective only, no constraint touching x0.
        let mut arena = ExprArena::new();
        let v0 = arena.add(ExprNode::Variable {
            name: "x0".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let lg = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Log,
            args: vec![v0],
        });
        let obj = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: v0,
            right: lg,
        });
        let model = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![],
            variables: vec![VarInfo {
                name: "x0".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![FREE.0],
                ub: vec![FREE.1],
            }],
            n_vars: 1,
        };
        SIGN_DOMAIN_FORCE.with(|c| c.set(Some(true)));
        let b = fbbt(&model, 20, 1e-9);
        SIGN_DOMAIN_FORCE.with(|c| c.set(None));
        assert_eq!(
            b[0].lo, 0.0,
            "objective-only log still needs x0 >= 0: {:?}",
            b[0]
        );
    }

    /// #1980: the verified fractional roots are on the right side of the true root
    /// (checked against the forward enclosure) and within a few ulps of it.
    #[test]
    fn fbbt_1980_fractional_roots_are_verified_and_tight() {
        let mut checked = 0usize;
        for &p in &[0.75, 0.1, 0.5, 1.5, 2.5, 1.0 / 3.0] {
            for &y in &[1e-12, 0.3, 1.0, 4.275, 1e6, 1e15] {
                let up = frac_root_up(y, p).expect("upper root");
                let dn = frac_root_down(y, p).expect("lower root");
                let exact = y.powf(1.0 / p);
                assert!(dn <= exact && exact <= up, "p={p} y={y}: {dn} {exact} {up}");
                assert!(lib_down(up.powf(p)) >= y, "upper root not verified");
                assert!(lib_up(dn.powf(p)) <= y, "lower root not verified");
                assert!(
                    (up - dn) <= 1e-12 * exact.max(1e-300) + 1e-300,
                    "loose: {dn} {up}"
                );
                checked += 1;
            }
        }
        assert_eq!(frac_root_up(f64::INFINITY, 0.75), Some(f64::INFINITY));
        assert_eq!(frac_root_down(0.0, 0.75), Some(0.0));
        assert_eq!(checked, 36);
    }

    /// chakra's first production row: `0.5609 * x0^0.75 == 4.275`, `x0 in [1, inf)`.
    /// OFF the non-integer power is never inverted and `x0` stays open; ON it is
    /// pinned to `(4.275 / 0.5609)^(4/3)`.
    #[test]
    fn fbbt_1980_fractional_power_is_inverted() {
        let build = |a: &mut ExprArena, x0: ExprId, _x1: ExprId| {
            let p = a.add(ExprNode::Constant(0.75));
            let pw = a.add(ExprNode::BinaryOp {
                op: BinOp::Pow,
                left: x0,
                right: p,
            });
            let c = a.add(ExprNode::Constant(0.560877056310648));
            a.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: c,
                right: pw,
            })
        };
        let off = fbbt_1982(build, 4.275, (1.0, 9.999e19), (0.0, 1.0), false);
        assert_eq!(
            off[0].hi, 9.999e19,
            "control: OFF leaves x0 open: {:?}",
            off[0]
        );
        let on = fbbt_1982(build, 4.275, (1.0, 9.999e19), (0.0, 1.0), true);
        let exact = (4.275f64 / 0.560877056310648).powf(4.0 / 3.0);
        assert!(
            on[0].lo <= exact && exact <= on[0].hi,
            "{:?} vs {exact}",
            on[0]
        );
        assert!(
            on[0].hi - on[0].lo < 1e-9 * exact,
            "not pinned: {:?}",
            on[0]
        );
    }
}

#[cfg(test)]
mod tests_near_integer_pow {
    //! #2191 class: `interval_pow` collapsed an exponent within 1e-12 of an
    //! integer (and an exponent interval narrower than 1e-12) to that integer.
    use super::*;

    #[test]
    fn near_integer_point_exponent_encloses_true_value() {
        let p = 3.0 + 2f64.powi(-40);
        let base = Interval::new(1.0, 1e8);
        let enc = interval_pow(&base, &Interval::new(p, p));
        let truth = 1e8f64.powf(p); // ~1e24 * (1 + 1.7e-11): above 1e24 by ~1.7e13
        assert!(truth > 1e24 + 1e12);
        assert!(enc.hi >= truth, "hi {} excludes x^p = {}", enc.hi, truth);
        // ... and a non-integer power keeps its nonnegative-base domain.
        let neg = interval_pow(&Interval::new(-2.0, 2.0), &Interval::new(p, p));
        assert!(
            neg.lo >= 0.0,
            "x^{p} over [-2, 2] took the odd-power rule: {:?}",
            neg
        );
    }

    #[test]
    fn narrow_exponent_interval_is_not_a_point() {
        let e = Interval::new(2.0, 2.0 + 2f64.powi(-44));
        let enc = interval_pow(&Interval::new(1.0, 1e8), &e);
        let truth = 1e8f64.powf(e.hi);
        assert!(enc.hi >= truth, "hi {} excludes x^e.hi = {}", enc.hi, truth);
    }

    #[test]
    fn exact_integer_exponent_keeps_integer_rule() {
        // x^3 over a sign-straddling base still uses the odd-power rule.
        let enc = interval_pow(&Interval::new(-2.0, 2.0), &Interval::new(3.0, 3.0));
        assert!(enc.lo <= -8.0 && enc.hi >= 8.0, "{:?}", enc);
    }
}

#[cfg(test)]
mod tests_adversarial_2026_11 {
    //! Enclosure misses found by mpmath-referenced fuzzing (2026-11-07).
    use super::*;

    #[test]
    fn log_family_of_subnormal_and_zero_is_unbounded_or_exact() {
        // ln(1e-320) = -736.83; the old MIN_POSITIVE clamp gave a floor of -708.4.
        let r = interval_log(&Interval::new(1e-320, 1e-300));
        assert!(r.lo <= -736.8, "{r:?}");
        let r = interval_log2(&Interval::new(1e-320, 1e-300));
        assert!(r.lo <= -1029.8, "{r:?}");
        let r = interval_log10(&Interval::new(1e-320, 1e-300));
        assert!(r.lo <= -320.0, "{r:?}");
        // A box containing 0 reaches the pole.
        for r in [
            interval_log(&Interval::new(0.0, 1.0)),
            interval_log2(&Interval::new(0.0, 1.0)),
            interval_log10(&Interval::new(-1.0, 1.0)),
        ] {
            assert_eq!(r.lo, f64::NEG_INFINITY, "{r:?}");
        }
    }

    #[test]
    fn atanh_near_minus_one_encloses_true_value() {
        // mpmath, 50 digits.
        let cases = [
            (-0.999_f64, -3.800_201_167_250_199_587_f64),
            (-1.0 + 1e-13, -15.313_221_246_314_329_389),
            (
                f64::from_bits((-1.0f64).to_bits() - 1),
                -18.714_973_875_118_523_327,
            ),
        ];
        for (x, truth) in cases {
            let mut arena = ExprArena::new();
            let v = arena.add(ExprNode::Variable {
                name: "x".into(),
                index: 0,
                size: 1,
                shape: vec![],
            });
            let f = arena.add(ExprNode::FunctionCall {
                func: MathFunc::Atanh,
                args: vec![v],
            });
            let r = forward_propagate(&arena, f, &[Interval::new(x, x)])[f.0];
            assert!(
                r.lo <= truth && truth <= r.hi,
                "atanh({x}) = {truth} not in {r:?}"
            );
        }
    }

    #[test]
    fn acosh_near_one_encloses_true_value() {
        // From `tests/data/libm_reference.txt`: x, then acosh(x) rounded down, so the
        // true value lies in [lo, next double). `f64::acosh` on Rust 1.92 misses each
        // of these by more than the margin.
        let cases = [
            (0x3ff000011cbe0f2b_u64, 0x3f57dd27324dfece_u64),
            (0x3ff000002deb80cf, 0x3f432aa7d971b586),
            (0x3ff00000015e0771, 0x3f1a75679447cae7),
            (0x3ff000994a4946c7, 0x3f91825c71109833),
        ];
        for (xb, lob) in cases {
            let (x, lo) = (f64::from_bits(xb), f64::from_bits(lob));
            let hi = f64::from_bits(lob + 1);
            let mut arena = ExprArena::new();
            let v = arena.add(ExprNode::Variable {
                name: "x".into(),
                index: 0,
                size: 1,
                shape: vec![],
            });
            let f = arena.add(ExprNode::FunctionCall {
                func: MathFunc::Acosh,
                args: vec![v],
            });
            let r = forward_propagate(&arena, f, &[Interval::new(x, x)])[f.0];
            assert!(
                r.lo <= lo && hi <= r.hi,
                "acosh({x:e}) in [{lo:e}, {hi:e}] not in {r:?}"
            );
        }
    }

    #[test]
    fn huge_integer_exponents_are_even_and_do_not_overflow() {
        let base = Interval::new(-1.0, -0.5);
        for e in [2f64.powi(62), 2f64.powi(63), 1e19, 1e300] {
            assert_eq!(classify_exponent(e), ExponentKind::HugeEven);
            let r = interval_pow(&base, &Interval::point(e));
            // (-1)^e = 1 for an even e; the image is [~0, 1].
            assert!(r.lo >= 0.0 && r.hi >= 1.0, "x^{e}: {r:?}");
            let r = interval_pow(&base, &Interval::point(-e));
            // (-1)^-e = 1, (-0.5)^-e = inf.
            assert!(r.lo <= 1.0 && r.hi == f64::INFINITY, "x^-{e}: {r:?}");
        }
        // -(2^63) used to overflow `-n` and recurse until the stack blew.
        let r = interval_pow_int(&base, i64::MIN);
        assert!(r.lo <= 1.0, "{r:?}");
        assert_eq!(classify_exponent(3.0), ExponentKind::Int(3));
        assert_eq!(classify_exponent(3.5), ExponentKind::NonInt);
        assert_eq!(classify_exponent(f64::INFINITY), ExponentKind::NonInt);
    }

    #[test]
    fn negative_base_with_integer_valued_exponent_interval() {
        // x in [-2, -1], n in [2, 3]: (-2)^2 = 4 and (-2)^3 = -8 are both real.
        let r = interval_pow(&Interval::new(-2.0, -1.0), &Interval::new(2.0, 3.0));
        assert!(r.lo <= -8.0 && r.hi >= 4.0, "{r:?}");
        // An exponent interval holding no integer keeps the nonnegative-base domain.
        let r = interval_pow(&Interval::new(-2.0, 4.0), &Interval::new(2.2, 2.8));
        assert!(r.lo >= 0.0, "{r:?}");
    }
}

#[cfg(test)]
mod tests_trig_backward {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    fn sin_pre(lo: f64, hi: f64, ylo: f64, yhi: f64) -> Option<Interval> {
        trig_piece_preimage(
            Interval::new(lo, hi),
            Interval::new(ylo, yhi),
            FRAC_PI_2,
            |k, ylo, yhi| {
                let off = k * PI;
                if k.rem_euclid(2.0) == 1.0 {
                    (
                        ylo.asin() + off + PI,
                        yhi.asin() + off + PI,
                        off.abs() + 2.0 * PI,
                    )
                } else {
                    (
                        PI - yhi.asin() + off,
                        PI - ylo.asin() + off,
                        off.abs() + 2.0 * PI,
                    )
                }
            },
        )
    }

    fn cos_pre(lo: f64, hi: f64, ylo: f64, yhi: f64) -> Option<Interval> {
        trig_piece_preimage(
            Interval::new(lo, hi),
            Interval::new(ylo, yhi),
            0.0,
            |k, ylo, yhi| {
                let off = k * PI;
                if k.rem_euclid(2.0) == 0.0 {
                    (yhi.acos() + off, ylo.acos() + off, off.abs() + PI)
                } else {
                    (
                        off + PI - ylo.acos(),
                        off + PI - yhi.acos(),
                        off.abs() + 2.0 * PI,
                    )
                }
            },
        )
    }

    /// The adversarial case: an extremum 9e-13 inside the lower endpoint. The old
    /// 1e-12 slack called the box monotone, inverted it on the wrong piece and
    /// dropped `[TH0, pi/2]`, which is feasible (`sin(TH0) = 1 - 4e-25`). The
    /// extremum is now provably interior, so the rule declines.
    #[test]
    fn extremum_just_inside_an_endpoint_is_not_monotone() {
        let th0 = 1.570796326794;
        for ylo in [0.5, -1.0] {
            assert!(sin_pre(th0, th0 + 1e-9, ylo, 1.0).is_none());
        }
        assert!(cos_pre(3.141592653589, 3.141592653589 + 1e-9, -1.0, 1.0).is_none());
        assert!(sin_pre(FRAC_PI_2 - 1e-9, FRAC_PI_2 + 1e-13, 0.5, 1.0).is_none());
    }

    /// An extremum within its rounding error of an endpoint is ambiguous: the
    /// strip on the far side is kept whole and the rest still tightens.
    #[test]
    fn ambiguous_extremum_at_an_endpoint_keeps_the_strip() {
        // The real pi/2 is 6e-17 above FRAC_PI_2.
        let p = sin_pre(FRAC_PI_2 - 1e-9, FRAC_PI_2, 0.5, 1.0).expect("keeps");
        assert!(p.hi >= FRAC_PI_2 && p.lo <= FRAC_PI_2 - 1e-9, "{:?}", p);
        let p = sin_pre(FRAC_PI_2, FRAC_PI_2 + 1e-9, 0.5, 1.0).expect("keeps");
        assert!(p.lo <= FRAC_PI_2 && p.hi >= FRAC_PI_2 + 1e-9, "{:?}", p);
        let p = cos_pre(PI, PI + 1e-9, -1.0, -0.5).expect("keeps");
        assert!(p.lo <= PI && p.hi >= PI + 1e-9, "{:?}", p);
    }

    #[test]
    fn monotone_boxes_still_tighten() {
        let p = sin_pre(0.1, 1.0, 0.5, 1.0).unwrap();
        assert!(
            (p.lo - 0.5f64.asin()).abs() < 1e-12 && p.hi >= 1.0,
            "{:?}",
            p
        );
        let p = sin_pre(2.0, 3.0, 0.0, 0.5).unwrap();
        assert!(
            (p.lo - (PI - 0.5f64.asin())).abs() < 1e-12 && p.hi >= 3.0,
            "{:?}",
            p
        );
        let p = cos_pre(0.5, 3.0, -1.0, 0.0).unwrap();
        assert!((p.lo - FRAC_PI_2).abs() < 1e-12 && p.hi >= 3.0, "{:?}", p);
        let p = cos_pre(-3.0, -0.5, -1.0, 0.0).unwrap();
        assert!((p.hi + FRAC_PI_2).abs() < 1e-12 && p.lo <= -3.0, "{:?}", p);
        // Shifted by whole periods.
        let s = 200.0 * PI;
        let p = sin_pre(s + 0.1, s + 1.0, 0.5, 1.0).unwrap();
        assert!((p.lo - (s + 0.5f64.asin())).abs() < 1e-9, "{:?}", p);
        // An extremum at an endpoint: the strip is kept, the far side tightens.
        let p = sin_pre(FRAC_PI_2, 2.0, 0.99, 1.0).unwrap();
        assert!(
            p.lo <= FRAC_PI_2 && (p.hi - (PI - 0.99f64.asin())).abs() < 1e-12,
            "{:?}",
            p
        );
    }

    #[test]
    fn non_monotone_boxes_decline() {
        assert!(sin_pre(1.0, 2.0, 0.5, 1.0).is_none()); // pi/2 interior
        assert!(cos_pre(-0.5, 0.5, 0.5, 1.0).is_none()); // 0 interior
        assert!(sin_pre(0.0, PI + 1e-6, 0.5, 1.0).is_none()); // wider than pi
        assert!(sin_pre(f64::NEG_INFINITY, 0.0, 0.5, 1.0).is_none());
        assert!(sin_pre(1e17, 1e17 + 1.0, 0.5, 1.0).is_none()); // extrema unresolvable
    }

    /// Every sampled point whose sine/cosine lies in the image interval is kept.
    #[test]
    fn sampled_feasible_points_are_never_cut() {
        let mut state: u64 = 0x9E3779B97F4A7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut checks = 0usize;
        for case in 0..4000 {
            // Boxes clustered near extrema (offsets down to 1e-15) and at random.
            let k = (next() * 40.0 - 20.0).floor();
            let phase = if case % 2 == 0 { FRAC_PI_2 } else { 0.0 };
            let e = phase + k * PI;
            let near = 10f64.powf(-15.0 + 14.0 * next()) * if next() < 0.5 { -1.0 } else { 1.0 };
            let lo = if case % 3 == 0 {
                e + near
            } else {
                e + next() * 6.0 - 3.0
            };
            let hi = lo + 10f64.powf(-12.0 + 12.5 * next());
            let a = next() * 2.0 - 1.0;
            let b = next() * 2.0 - 1.0;
            let (ylo, yhi) = (a.min(b), a.max(b));
            let pre = if phase != 0.0 {
                sin_pre(lo, hi, ylo, yhi)
            } else {
                cos_pre(lo, hi, ylo, yhi)
            };
            let Some(pre) = pre else { continue };
            for i in 0..=64 {
                let x = lo + (hi - lo) * (i as f64) / 64.0;
                let x = x.clamp(lo, hi);
                let y = if phase != 0.0 { x.sin() } else { x.cos() };
                // Clearly inside the image (f64 sin/cos err by about an ulp).
                if y > ylo + 1e-15 && y < yhi - 1e-15 {
                    assert!(
                        pre.lo <= x && x <= pre.hi,
                        "cut x={x:e} box=[{lo:e},{hi:e}] y in [{ylo},{yhi}] pre={pre:?}"
                    );
                    checks += 1;
                }
            }
        }
        assert!(checks > 20000, "only {checks} checks executed");
    }
}

#[cfg(test)]
mod reduce_table_tests {
    use super::*;
    use crate::expr::*;

    /// 40 rows `k*x + sum(y) <= 40 + k` over a scalar `x` and a 3-element `y`.
    fn sum_model() -> ModelRepr {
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
            size: 3,
            shape: vec![3],
        });
        let sy = arena.add(ExprNode::Sum {
            operand: y,
            axis: None,
        });
        let mut constraints = Vec::new();
        for k in 1..=40 {
            let c = arena.add(ExprNode::Constant(k as f64));
            let kx = arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: c,
                right: x,
            });
            let body = arena.add(ExprNode::BinaryOp {
                op: BinOp::Add,
                left: kx,
                right: sy,
            });
            constraints.push(ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 40.0 + k as f64,
                name: None,
            });
        }
        ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints,
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![100.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    offset: 1,
                    size: 3,
                    shape: vec![3],
                    lb: vec![1.0; 3],
                    ub: vec![50.0; 3],
                },
            ],
            n_vars: 4,
        }
    }

    /// #2469: one FBBT call builds the reduction-count table once, not once per
    /// propagated row (elec200: 11.5 s per sweep, nearly all of it rebuilding the
    /// table), and the result equals the per-row-rebuild propagation it replaced.
    #[test]
    fn fbbt_builds_reduce_table_once_and_matches_per_row_rebuild() {
        let model = sum_model();
        let iters = 3;
        REDUCE_TABLE_BUILDS.with(|c| c.set(0));
        let got = fbbt_until(&model, iters, 0.0, None);
        let builds = REDUCE_TABLE_BUILDS.with(|c| c.get());
        assert_eq!(builds, 1, "table rebuilt {builds} times in one FBBT call");

        // Reference: the same sweeps through the uncounted entry points, which
        // rebuild the table on every call.
        let mut vb: Vec<Interval> = model.variables.iter().map(seed_block_interval).collect();
        let mut scratch = FwdScratch::new();
        REDUCE_TABLE_BUILDS.with(|c| c.set(0));
        for _ in 0..iters {
            for c in &model.constraints {
                let nb = forward_propagate_into(&model.arena, c.body, &vb, &mut scratch);
                let out = Interval::new(f64::NEG_INFINITY, c.rhs);
                backward_propagate(&model.arena, c.body, out, nb, &mut vb);
            }
            snap_integral_bounds(&model, &mut vb);
        }
        // Anti-vacuity: the reference really did rebuild per call, and the
        // propagation tightened something.
        assert_eq!(REDUCE_TABLE_BUILDS.with(|c| c.get()), 2 * 40 * iters);
        assert!(got[0].hi < 100.0, "{:?}", got[0]);
        for (a, b) in got.iter().zip(&vb) {
            assert_eq!(
                (a.lo.to_bits(), a.hi.to_bits()),
                (b.lo.to_bits(), b.hi.to_bits())
            );
        }
    }

    /// `c * abs(x) <sense> rhs` with `x` in `[lb, ub]`, abs as the function call
    /// `.nl` and `dm.abs` produce (#2491).
    fn func_abs_row(
        c: f64,
        sense: ConstraintSense,
        rhs: f64,
        lb: f64,
        ub: f64,
        on: bool,
    ) -> Interval {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let a = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Abs,
            args: vec![x],
        });
        let k = arena.add(ExprNode::Constant(c));
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: k,
            right: a,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense,
                rhs,
                name: None,
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![lb],
                ub: vec![ub],
            }],
            n_vars: 1,
        };
        FUNC_ABS_FORCE.with(|f| f.set(Some(on)));
        let out = fbbt(&model, 20, 1e-9);
        FUNC_ABS_FORCE.with(|f| f.set(None));
        out[0]
    }

    #[test]
    fn test_2491_func_abs_backward_upper() {
        // 16.77 |x| <= 50 => |x| <= 2.9815...: the gastrans velocity-row shape.
        let off = func_abs_row(16.77, ConstraintSense::Le, 50.0, -1e4, 1e4, false);
        assert!(
            off.lo == -1e4 && off.hi == 1e4,
            "OFF must be byte-identical: {off:?}"
        );
        let on = func_abs_row(16.77, ConstraintSense::Le, 50.0, -1e4, 1e4, true);
        let r = 50.0 / 16.77;
        assert!(on.hi >= r && on.hi < r + 1e-9, "{on:?}");
        assert!(on.lo <= -r && on.lo > -r - 1e-9, "{on:?}");
    }

    #[test]
    fn test_2491_func_abs_backward_lower_branch() {
        // |x| >= 2 with x in [-1, 10]: the negative branch [-inf, -2] misses the
        // box, so x >= 2. With x in [-10, 10] both branches meet it: no change.
        let one = func_abs_row(1.0, ConstraintSense::Ge, 2.0, -1.0, 10.0, true);
        assert!(
            one.lo >= 2.0 - 1e-12 && one.lo <= 2.0 && one.hi == 10.0,
            "{one:?}"
        );
        let neg = func_abs_row(1.0, ConstraintSense::Ge, 2.0, -10.0, 1.0, true);
        assert!(
            neg.hi <= -2.0 + 1e-12 && neg.hi >= -2.0 && neg.lo == -10.0,
            "{neg:?}"
        );
        let both = func_abs_row(1.0, ConstraintSense::Ge, 2.0, -10.0, 10.0, true);
        assert!(both.lo == -10.0 && both.hi == 10.0, "{both:?}");
    }

    #[test]
    fn test_2491_abs_preimage_hull_never_cuts_a_preimage_point() {
        // Every a in cur with |a| in t lies in the hull (sampled, deterministic LCG).
        let mut seed: u64 = 0x2491;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 20.0 - 10.0
        };
        let mut checked = 0usize;
        for _ in 0..2000 {
            let (p, q) = (rnd(), rnd());
            let t = Interval::new(p.min(q).max(-1.0), p.max(q).max(0.0));
            let (u, v) = (rnd(), rnd());
            let cur = Interval::new(u.min(v), u.max(v));
            let h = abs_preimage_hull(&t, &cur, &mut false);
            for j in 0..=50 {
                let a = cur.lo + (cur.hi - cur.lo) * (j as f64) / 50.0;
                if a.abs() >= t.lo && a.abs() <= t.hi {
                    assert!(
                        h.lo <= a && a <= h.hi,
                        "t={t:?} cur={cur:?} a={a} hull={h:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000, "probe barely fired: {checked}");
    }

    /// `x * x + c <sense> rhs` with `x` in `[lb, ub]`, the product written as `.nl` writes it.
    fn mul_square_row(sense: ConstraintSense, rhs: f64, lb: f64, ub: f64, on: bool) -> Interval {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let x2 = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: x2,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense,
                rhs,
                name: None,
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![lb],
                ub: vec![ub],
            }],
            n_vars: 1,
        };
        SQUARE_MUL_FORCE.with(|f| f.set(Some(on)));
        let out = fbbt(&model, 50, 1e-12);
        SQUARE_MUL_FORCE.with(|f| f.set(None));
        out[0]
    }

    /// `lo <= c * x * |x| <= hi` (shape 0: `(c * |x|) * x`, 1: `x * |x|` with c = 1,
    /// 2: `x * (|x| * c)` with `MathFunc::Abs`) on `x in [xl, xu]`, FBBT with the
    /// signed-square rule forced (#2595). Returns x's box (`None`: proved empty).
    fn signed_square_row(
        shape: u8,
        c: f64,
        lo: f64,
        hi: f64,
        xl: f64,
        xu: f64,
        on: bool,
    ) -> Interval {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let body = match shape {
            0 => {
                let a = arena.add(ExprNode::UnaryOp {
                    op: UnOp::Abs,
                    operand: x,
                });
                let k = arena.add(ExprNode::Constant(c));
                let ca = arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: k,
                    right: a,
                });
                arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: ca,
                    right: x,
                })
            }
            1 => {
                let a = arena.add(ExprNode::UnaryOp {
                    op: UnOp::Abs,
                    operand: x,
                });
                arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: x,
                    right: a,
                })
            }
            _ => {
                let a = arena.add(ExprNode::FunctionCall {
                    func: MathFunc::Abs,
                    args: vec![x],
                });
                let k = arena.add(ExprNode::Constant(c));
                let ac = arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: a,
                    right: k,
                });
                arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: x,
                    right: ac,
                })
            }
        };
        let mut cons = vec![];
        for (sense, rhs) in [(ConstraintSense::Ge, lo), (ConstraintSense::Le, hi)] {
            if rhs.is_finite() {
                cons.push(ConstraintRepr {
                    body,
                    sense,
                    rhs,
                    name: None,
                });
            }
        }
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: cons,
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![xl],
                ub: vec![xu],
            }],
            n_vars: 1,
        };
        SIGNED_SQUARE_FORCE.with(|f| f.set(Some(on)));
        let out = fbbt(&model, 50, 1e-12);
        SIGNED_SQUARE_FORCE.with(|f| f.set(None));
        out[0]
    }

    /// `s = c t ln(d t)`, in the ways to write it: every value of the function is in the box of
    /// `s`, which has an end where the factors as two intervals give none.
    #[test]
    fn a_scaled_entropy_has_its_own_range() {
        let build = |shape: usize, (c, d): (f64, f64), (xl, xu): (f64, f64)| {
            let mut arena = ExprArena::new();
            for index in 0..2 {
                arena.add(ExprNode::Variable {
                    name: format!("x{index}"),
                    index,
                    size: 1,
                    shape: vec![],
                });
            }
            let (t, s) = (ExprId(0), ExprId(1));
            let k = arena.add(ExprNode::Constant(c));
            let by = arena.add(ExprNode::Constant(1.0 / c));
            let own = arena.add(ExprNode::Constant(d));
            let mut two = |op, left, right| arena.add(ExprNode::BinaryOp { op, left, right });
            let arg = if d == 1.0 { t } else { two(BinOp::Mul, own, t) };
            let before = match shape % 4 {
                0 => two(BinOp::Mul, k, t),
                1 => two(BinOp::Mul, t, k),
                2 => two(BinOp::Div, t, by),
                _ => t,
            };
            let func = [MathFunc::Log, MathFunc::Log2, MathFunc::Log10][shape / 4];
            let args = vec![arg];
            let log = arena.add(ExprNode::FunctionCall { func, args });
            let mut two = |op, left, right| arena.add(ExprNode::BinaryOp { op, left, right });
            let body = match shape % 4 {
                3 => {
                    let log = two(BinOp::Mul, log, k);
                    two(BinOp::Mul, log, before)
                }
                _ => two(BinOp::Mul, before, log),
            };
            let row = two(BinOp::Sub, body, s);
            let var = |j: usize, lb: f64, ub: f64| VarInfo {
                name: format!("x{j}"),
                var_type: VarType::Continuous,
                offset: j,
                size: 1,
                shape: vec![],
                lb: vec![lb],
                ub: vec![ub],
            };
            let model = ModelRepr {
                arena,
                objective: t,
                objective_sense: ObjectiveSense::Minimize,
                constraints: vec![ConstraintRepr {
                    body: row,
                    sense: ConstraintSense::Eq,
                    rhs: 0.0,
                    name: None,
                }],
                variables: vec![var(0, xl, xu), var(1, f64::NEG_INFINITY, f64::INFINITY)],
                n_vars: 2,
            };
            (fbbt(&model, 20, 1e-9)[1], model, body)
        };
        let (mut checked, mut closed) = (0, 0);
        for shape in 0..12 {
            for (c, d) in [
                (1.0, 1.0),
                (1.2, 1.0),
                (-0.3, 2.0),
                (700.0, 1e-3),
                (-1e-9, 1.0),
            ] {
                for (xl, xu) in [
                    (0.0, 5.0),
                    (0.0, f64::INFINITY),
                    (f64::NEG_INFINITY, 0.25),
                    (-3.0, 1e4),
                    (0.4, 0.5),
                ] {
                    let (s, model, body) = build(shape, (c, d), (xl, xu));
                    // `t ln t` is at least `-1 / e`.
                    let end = if c > 0.0 { s.lo } else { -s.hi };
                    assert!(end.is_finite(), "{shape} {c} {d} {xl}..{xu}: {s:?}");
                    let base = [1.0, 2.0f64.ln(), 10.0f64.ln()][shape / 4];
                    let least = -(c / d / base).abs() / std::f64::consts::E;
                    assert!(end >= least * (1.0 + 1e-9), "{s:?} for {least}");
                    closed += 1;
                    for k in 0..=200 {
                        let (l, u) = (xl.max(0.0), xu.min(1e6));
                        let near = (f64::from(k) / 200.0).powi(if k % 2 == 0 { 1 } else { 9 });
                        let t = l + (u - l) * near;
                        let v = model.arena.evaluate(body, &[t, 0.0]);
                        if t > 0.0 && v.is_finite() {
                            assert!(s.lo <= v && v <= s.hi, "{v} at {t} is not in {s:?}");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 10_000 && closed == 300, "{checked} {closed}");
    }

    /// As in a file, where the `u` of `1.7 u ln(u)` is written twice.
    #[test]
    fn an_entropy_of_a_sum_that_is_written_twice_has_its_own_range() {
        let least = |ours: (f64, f64), logs: (f64, f64), vector: bool| {
            let mut arena = ExprArena::new();
            let mut column = |arena: &mut ExprArena, j: usize| match vector {
                true => {
                    let base = arena.add(ExprNode::Variable {
                        name: "x".into(),
                        index: 0,
                        size: 2,
                        shape: vec![2],
                    });
                    let index = IndexSpec::Scalar(j);
                    arena.add(ExprNode::Index { base, index })
                }
                false => arena.add(ExprNode::Variable {
                    name: format!("x{j}"),
                    index: j,
                    size: 1,
                    shape: vec![],
                }),
            };
            let mut sum = |arena: &mut ExprArena, (a, b): (f64, f64)| {
                let (x, y) = (column(arena, 0), column(arena, 1));
                let (a, b) = (
                    arena.add(ExprNode::Constant(a)),
                    arena.add(ExprNode::Constant(b)),
                );
                let (op, left, right) = (BinOp::Mul, a, y);
                let y = arena.add(ExprNode::BinaryOp { op, left, right });
                let terms = vec![x, y, b];
                arena.add(ExprNode::SumOver { terms })
            };
            let (u, v) = (sum(&mut arena, ours), sum(&mut arena, logs));
            assert_ne!(u, v);
            let (func, args) = (MathFunc::Log, vec![v]);
            let log = arena.add(ExprNode::FunctionCall { func, args });
            let c = arena.add(ExprNode::Constant(1.7));
            let (op, left, right) = (BinOp::Mul, c, u);
            let left = arena.add(ExprNode::BinaryOp { op, left, right });
            let right = log;
            let body = arena.add(ExprNode::BinaryOp { op, left, right });
            let open = vec![Interval::entire(); 2];
            forward_propagate(&arena, body, &open)[body.0].lo
        };
        let (ours, near) = ((-2.0, 0.4), (-2.0, next_up(0.4)));
        for vector in [false, true] {
            let lo = least(ours, ours, vector);
            assert!((lo + 1.7 * (-1.0f64).exp()).abs() < 1e-12, "{lo}");
            assert_eq!(least(ours, near, vector), f64::NEG_INFINITY);
        }
    }

    #[test]
    fn test_2595_signed_square_exact_preimage() {
        // x|x| in [1, 4], x in [-10, 10]: exact preimage [1, 2]; the product rule
        // stalls at x >= 0.1.
        let off = signed_square_row(1, 1.0, 1.0, 4.0, -10.0, 10.0, false);
        assert!(
            off.lo < 0.5,
            "OFF control: the stall this fixes, got {off:?}"
        );
        let on = signed_square_row(1, 1.0, 1.0, 4.0, -10.0, 10.0, true);
        assert!(
            on.lo <= 1.0 && on.lo > 1.0 - 1e-9 && on.hi >= 2.0 && on.hi < 2.0 + 1e-9,
            "{on:?}"
        );
        // Negative side, scaled, MathFunc::Abs: -2 x|x| in [2, 8] => x|x| in [-4, -1] => [-2, -1].
        let neg = signed_square_row(2, -2.0, 2.0, 8.0, -10.0, 10.0, true);
        assert!(
            neg.lo <= -2.0 && neg.lo > -2.0 - 1e-9 && neg.hi >= -1.0 && neg.hi < -1.0 + 1e-9,
            "{neg:?}"
        );
        // Straddling: 0.5 x|x| in [-2, 8] => x|x| in [-4, 16] => [-2, 4].
        let st = signed_square_row(0, 0.5, -2.0, 8.0, -10.0, 10.0, true);
        assert!(
            st.lo <= -2.0 && st.lo > -2.0 - 1e-9 && st.hi >= 4.0 && st.hi < 4.0 + 1e-9,
            "{st:?}"
        );
    }

    #[test]
    fn test_2595_signed_square_sound_by_sampling() {
        // Every sampled feasible x stays inside the ON box, over shapes, signs and boxes;
        // the ON box is never wider than the OFF box.
        let mut checked = 0usize;
        let cs = [0.37, -1.9, 3.1e-5, 1.0];
        let boxes = [(-10.0, 10.0), (-3.0, 0.5), (0.2, 7.0), (-8.0, -0.1)];
        for shape in 0..3u8 {
            for &c in &cs {
                let c = if shape == 1 { 1.0 } else { c };
                for &(xl, xu) in &boxes {
                    for &(fa, fb) in &[(0.1, 0.4), (0.45, 0.55), (0.0, 0.9)] {
                        // A row band taken from the image of two points of the box.
                        let g = |t: f64| c * t * t.abs();
                        let (a, b) = (xl + fa * (xu - xl), xl + fb * (xu - xl));
                        let (lo, hi) = (g(a).min(g(b)), g(a).max(g(b)));
                        let on = signed_square_row(shape, c, lo, hi, xl, xu, true);
                        let off = signed_square_row(shape, c, lo, hi, xl, xu, false);
                        assert!(
                            on.lo >= off.lo - 1e-12 && on.hi <= off.hi + 1e-12,
                            "{on:?} {off:?}"
                        );
                        for k in 0..=400 {
                            let t = xl + (xu - xl) * (k as f64) / 400.0;
                            let v = g(t);
                            if v >= lo && v <= hi {
                                assert!(
                                    t >= on.lo && t <= on.hi,
                                    "x={t} cut: {on:?} shape {shape} c {c}"
                                );
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 1000, "probe fired {checked} times");
    }

    #[test]
    fn test_2491_mul_square_backward_does_not_stall() {
        // x*x == 5489 on [8, 86]: the product rule stalls at 5489/86; the square gives sqrt.
        let off = mul_square_row(ConstraintSense::Eq, 5489.0, 8.0, 86.0, false);
        assert!(
            off.lo < 64.0,
            "OFF control: the stall this fixes, got {off:?}"
        );
        let on = mul_square_row(ConstraintSense::Eq, 5489.0, 8.0, 86.0, true);
        let r = 5489f64.sqrt();
        assert!(
            on.lo <= r && on.lo > r - 1e-9 && on.hi >= r && on.hi < r + 1e-9,
            "{on:?}"
        );
    }

    #[test]
    fn test_2491_mul_square_straddling_box() {
        // x*x <= 4 on [-10, 10] => [-2, 2]; x*x >= 4 on [-1, 10] => [2, 10] (one branch);
        // x*x >= 4 on [-10, 10] keeps the box (both branches meet it).
        let le = mul_square_row(ConstraintSense::Le, 4.0, -10.0, 10.0, true);
        assert!(
            le.lo <= -2.0 && le.lo > -2.0 - 1e-12 && le.hi >= 2.0 && le.hi < 2.0 + 1e-12,
            "{le:?}"
        );
        let one = mul_square_row(ConstraintSense::Ge, 4.0, -1.0, 10.0, true);
        assert!(
            one.lo <= 2.0 && one.lo > 2.0 - 1e-12 && one.hi == 10.0,
            "{one:?}"
        );
        let both = mul_square_row(ConstraintSense::Ge, 4.0, -10.0, 10.0, true);
        assert!(both.lo == -10.0 && both.hi == 10.0, "{both:?}");
        // x*x <= -1 has no point; ON must not tighten to a wrong non-empty box either.
        let neg = mul_square_row(ConstraintSense::Le, -1.0, -3.0, 3.0, true);
        assert!(neg.lo >= -3.0 && neg.hi <= 3.0, "{neg:?}");
    }

    #[test]
    fn test_2491_mul_square_never_cuts_a_feasible_point() {
        // Sampled: every x in the box with x*x in [lo, hi] survives the ON pass.
        let mut seed: u64 = 0x5a5a;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 20.0 - 10.0
        };
        let mut checked = 0usize;
        for _ in 0..400 {
            let (u, v, w) = (rnd(), rnd(), rnd().abs() * 5.0);
            let (lb, ub) = (u.min(v), u.max(v));
            let sense = if checked % 2 == 0 {
                ConstraintSense::Le
            } else {
                ConstraintSense::Ge
            };
            let b = mul_square_row(sense, w, lb, ub, true);
            for j in 0..=40 {
                let x = (lb + (ub - lb) * (j as f64) / 40.0).clamp(lb, ub);
                let ok = match sense {
                    ConstraintSense::Le => x * x <= w,
                    _ => x * x >= w,
                };
                if ok {
                    assert!(
                        b.lo <= x && x <= b.hi,
                        "x={x} lb={lb} ub={ub} w={w} {sense:?} -> {b:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 2000, "probe barely fired: {checked}");
    }
}

/// Points that rows keep but for the rounding of their numbers, next to others far away.
#[cfg(test)]
mod tests_cut_by_rounding {
    use super::super::fbbt_fp::{fbbt_fixed_point, FbbtFpOptions};
    use super::super::probe_worklist::WorklistCtx;
    use super::*;
    use crate::expr::{ObjectiveSense, VarInfo};

    /// `sum c * product of the listed variables = b` for each row.
    type Rows<'a> = &'a [(&'a [(f64, &'a [usize])], f64)];

    fn model(rows: Rows, abs: bool, bounds: &[(f64, f64)]) -> ModelRepr {
        let mut arena = ExprArena::new();
        let vars: Vec<ExprId> = (0..bounds.len())
            .map(|j| {
                arena.add(ExprNode::Variable {
                    name: format!("x{j}"),
                    index: j,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        let mut constraints = Vec::new();
        for (terms, rhs) in rows {
            let terms = (terms.iter())
                .map(|(c, of)| {
                    let mut t = arena.add(ExprNode::Constant(*c));
                    for &j in *of {
                        let right = if abs {
                            arena.add(ExprNode::FunctionCall {
                                func: MathFunc::Abs,
                                args: vec![vars[j]],
                            })
                        } else {
                            vars[j]
                        };
                        t = arena.add(ExprNode::BinaryOp {
                            op: BinOp::Mul,
                            left: t,
                            right,
                        });
                    }
                    t
                })
                .collect();
            constraints.push(ConstraintRepr {
                body: arena.add(ExprNode::SumOver { terms }),
                sense: ConstraintSense::Eq,
                rhs: *rhs,
                name: None,
            });
        }
        let variables = (bounds.iter().enumerate())
            .map(|(j, &(lo, hi))| VarInfo {
                name: format!("x{j}"),
                var_type: VarType::Continuous,
                offset: j,
                size: 1,
                shape: vec![],
                lb: vec![lo],
                ub: vec![hi],
            })
            .collect();
        ModelRepr {
            objective: vars[0],
            arena,
            objective_sense: ObjectiveSense::Minimize,
            constraints,
            variables,
            n_vars: bounds.len(),
        }
    }

    /// The box by each of the three ways to propagate.
    fn boxes(m: &ModelRepr) -> [Vec<Interval>; 3] {
        let seed: Vec<Interval> = (m.variables.iter())
            .map(|v| Interval::new(v.lb[0], v.ub[0]))
            .collect();
        let (mut queue, mut probe) = (seed.clone(), seed.clone());
        fbbt_fixed_point(m, &mut queue, FbbtFpOptions::default());
        WorklistCtx::new(m, 1000, 1e-9).propagate_all_confirmed(&seed, &mut probe, None);
        [fbbt(m, 20, 1e-8), queue, probe]
    }

    fn holds(b: &[Interval], x: &[f64]) -> bool {
        (b.iter().zip(x)).all(|(b, &x)| b.lo - 1e-9 <= x && x <= b.hi + 1e-9)
    }

    #[test]
    fn a_branch_that_misses_the_box_by_rounding_stays() {
        // `0.001 x x + 2 x = 0.250015625` at 0.125 and near -2000.1. Only the second was left.
        let row: Rows = &[(&[(1e-3, &[0, 0]), (2.0, &[0])], 0.250015625)];
        for b in boxes(&model(row, false, &[(f64::NEG_INFINITY, 0.125)])) {
            assert!(holds(&b, &[0.125]), "{b:?}");
        }
        // `3 |x| = 0.3` with `x <= 0.1`: 0.3 / 3 is less than the double 0.1.
        let row: Rows = &[(&[(3.0, &[0])], 0.3)];
        let end = 0.3f64 / 3.0;
        let end = end.next_down().next_down();
        for b in boxes(&model(row, true, &[(-5.0, end)])) {
            assert!(holds(&b, &[end]) && holds(&b, &[-end]), "{b:?}");
        }
        // Where the row is clear about it, the branch goes.
        for b in boxes(&model(row, true, &[(-5.0, 0.09)])) {
            assert!(b[0].hi < -0.0999 && b[0].lo > -0.1001, "{b:?}");
        }
    }

    #[test]
    fn a_cut_does_not_grow_out_of_rounding() {
        // Two rows that hold at (-2, 0.25), and at (-8e-5, 6000).
        let rows: Rows = &[
            (&[(100.0, &[0, 1])], -50.0),
            (&[(-3.0, &[0]), (1e-3, &[1])], 6.00025),
        ];
        let m = model(rows, false, &[(-2.0, 2.0), (0.25, f64::INFINITY)]);
        let mut checked = 0;
        for b in boxes(&m) {
            assert!(holds(&b, &[-2.0, 0.25]), "{b:?}");
            assert!(holds(&b, &[-0.5 / 6000.0, 6000.0]), "{b:?}");
            // And still propagates.
            assert!(b[0].hi <= 1e-6 && b[1].hi < 6001.0, "{b:?}");
            checked += 1;
        }
        assert_eq!(checked, 3);
        // The first point well outside the box: only the other is left.
        let m = model(rows, false, &[(-1.9, 2.0), (0.25, f64::INFINITY)]);
        for b in boxes(&m) {
            assert!(b[0].lo > -1e-4 && b[1].lo > 5999.0, "{b:?}");
        }
    }

    #[test]
    fn a_cut_that_empties_a_row_by_less_than_the_tolerance_is_taken_back() {
        // `x - 2e-10 y = -1 + 2e-10` and `x = y` hold at -1, but for the last digit of the side.
        // That digit is 5.5e-7 of `y`. With `x` and `y` up by that much, each point misses the
        // first row by it, which was no empty box to this and is one to a search.
        let side = (-1.0 + 2e-10f64).next_down();
        let rows: Rows = &[
            (&[(1.0, &[0]), (-2e-10, &[1])], side),
            (&[(1.0, &[0]), (-1.0, &[1])], 0.0),
        ];
        let m = model(rows, false, &[(-1.0, 2.0), (-1.0, 1e10)]);
        for b in boxes(&m) {
            assert!(holds(&b, &[-1.0, -1.0]), "{b:?}");
            assert!(b[1].hi < 3.0, "{b:?}"); // and still propagates
        }
    }

    #[test]
    fn a_row_that_misses_by_rounding_alone_makes_no_box_wider() {
        // `x = 1 - 1.1e-16` with `x` fixed at 1 misses in any box. `|y| = 0` has 0 alone, and 1e-6
        // too where a row may miss by that.
        let rows: Rows = &[(&[(1.0, &[0])], 1f64.next_down()), (&[(1.0, &[1])], 0.0)];
        for b in boxes(&model(rows, true, &[(1.0, 1.0), (-1.0, 1.0)])) {
            assert!(b[1].hi < 1e-9 && b[1].lo > -1e-9, "{b:?}");
        }
    }

    #[test]
    fn growth_is_not_what_settles() {
        let at = |lo: f64| Interval::new(lo, 9.0);
        let steps = |first: f64, times: f64| {
            let (mut g, mut x, mut step) = (Growth::default(), 1.0, first);
            for _ in 0..12 {
                g.see(0, &at(x), &at(x + step));
                x += step;
                step *= times;
            }
            g.any(&[at(x)])
        };
        assert!(steps(1e-13, 10.0) && steps(1e-13, 50.0));
        assert!(!steps(1e-7, 0.9) && !steps(1e-13, 1.1) && !steps(0.1, 0.5));
        // A fixing, or an end that comes from infinity, is no small cut.
        let mut g = Growth::default();
        g.see(0, &Interval::new(f64::NEG_INFINITY, 9.0), &at(1.0));
        g.see(0, &at(1.0), &at(5.0));
        assert!(!g.any(&[at(5.0)]));
    }
}
