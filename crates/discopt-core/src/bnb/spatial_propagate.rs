//! Per-node FBBT fixpoint propagation for the native spatial B&B kernel
//! (issue #764 → C2, entry experiment GO 2026-07-19).
//!
//! The SCIP mechanism trace proved tanksize's dual bound climbs via cheap,
//! cutoff-coupled *nonlinear constraint propagation* (38k domain reductions; OBBT
//! and cuts near-irrelevant), and the C2 entry experiment reproduced it on the real
//! instance with a clean dose-response: propagation off → bound frozen at 0.838
//! forever; strict-sign reverse division → 0.891 hard stall (discopt's known FBBT
//! stall); adding the **extended zero-touching reverse division** → 0.956 @3000
//! nodes and still climbing. This module is the Rust port of that validated
//! propagator, run per node BEFORE the LP — replacing the ~95-probe OBBT sweep as
//! the default tightening.
//!
//! What it propagates, to a fixpoint (all interval-arithmetic, **zero LP solves**):
//! * the objective cutoff `cᵀx <= incumbent` (when an incumbent exists) — the
//!   coupling that lets the incumbent shrink boxes;
//! * every fixed linear row `Σ a_j x_j <= b` (standard activity-based tightening);
//! * every affine-form product `w = A·B` — forward (interval product) and reverse
//!   (interval division), including the one-sided **extended division** when a
//!   factor's interval touches zero (`G ∈ [0, g_hi]`, `w >= w_lo > 0` forces
//!   `G > 0` and `F >= w_lo / g_hi`) — the load-bearing case on boxes whose
//!   variables sit at 0, where strict-sign division is blocked;
//! * the fixed-width terms (bilinear / monomial / affine-square / sqrt), forward
//!   and (guarded, monotone) reverse;
//! * integer rounding.
//!
//! Soundness: every tightening step is a valid interval deduction whose endpoint
//! arithmetic is **directed** (outward-rounded, `presolve::directed`, #1504 /
//! #1537 D), then additionally relaxed by a small `EPS`-scaled margin;
//! infeasibility is declared only when a violation exceeds a conservative
//! tolerance. Skipping any step is always sound (the box just stays looser), so all
//! guarded cases degrade gracefully.
//!
//! #2826: "valid" means valid for every point the solver ACCEPTS as feasible, not only
//! for points that satisfy each row exactly. Every row and every term relation is
//! therefore relaxed by `FARKAS_ROBUST_TOL` BEFORE anything is deduced from it (see
//! [`propagation_robust_enabled`]), so a point that holds each of them to that
//! tolerance stays in the box through any number of steps. A margin on the
//! deduced bound cannot give that: once the box has shaved such a point, the next
//! deduction starts from a box that does not hold it, and the miss compounds.
//!
//! #1537 D: the `EPS * (1 + |cap|)` margin alone is NOT an enclosure. It is relative
//! to the *result*, while the rounding error of an activity sum is relative to the
//! largest *term*: a row whose ~1e14-magnitude products cancel to a ~3e9 bound lost
//! ~10 units, and an exact-rational audit of 200,000 random rows found 3,125
//! feasible points cut. Every endpoint below is now computed in directed rounding,
//! so the margin is extra slack rather than the only guard.

use crate::bnb::mccormick_patch::{
    clip_form_interval, domain_clip_enabled, Univariate, NO_FORM_RANGE,
};
use crate::bnb::spatial_kernel::{
    pad_bound, propagation_robust_enabled, BlfTerm, EnvTerm, FixedRow, SpatialKernelSpec,
    FARKAS_ROBUST_TOL,
};
use crate::presolve::directed::{
    add_down, add_up, div_down, div_up, lib_down, lib_up, mul_down, mul_up, next_down, powi_down,
    powi_up, root_down, root_up, sqrt_down, sqrt_up, sub_down, sub_up,
};

/// Relative tolerance below which a bound crossing counts as real infeasibility.
const INFEAS_TOL: f64 = 1e-7;
/// Change-detection / outward-relaxation epsilon (relative).
const EPS: f64 = 1e-9;

/// The relative relaxation of every row and term: [`FARKAS_ROBUST_TOL`], or 0 with the
/// rule off.
pub(crate) fn propagation_tol() -> f64 {
    if propagation_robust_enabled() {
        FARKAS_ROBUST_TOL
    } else {
        0.0
    }
}

#[inline]
fn rel(v: f64) -> f64 {
    1.0 + v.abs()
}

/// Lower `hi[j]` to `cap` (outward-guarded). True iff a real change was applied.
#[inline]
fn cap_hi(hi: &mut [f64], j: usize, cap: f64) -> bool {
    if !cap.is_finite() {
        return false;
    }
    let guarded = cap + EPS * rel(cap);
    // An infinite `hi[j]` (a free column, #2011) is tightened by any finite cap;
    // the relative test below would compare against `inf - inf = NaN`.
    if hi[j] == f64::INFINITY || guarded < hi[j] - EPS * rel(hi[j]) {
        hi[j] = guarded;
        true
    } else {
        false
    }
}

/// Raise `lo[j]` to `cap` (outward-guarded). True iff a real change was applied.
#[inline]
fn raise_lo(lo: &mut [f64], j: usize, cap: f64) -> bool {
    if !cap.is_finite() {
        return false;
    }
    let guarded = cap - EPS * rel(cap);
    if lo[j] == f64::NEG_INFINITY || guarded > lo[j] + EPS * rel(lo[j]) {
        lo[j] = guarded;
        true
    } else {
        false
    }
}

/// Propagate `Σ coeffs[k]·x[cols[k]] <= rhs`. `None` = proven infeasible.
fn tighten_le(
    cols: &[usize],
    coeffs: &[f64],
    rhs: f64,
    lo: &mut [f64],
    hi: &mut [f64],
) -> Option<bool> {
    // Minimum activity, rounded DOWN (#1537 D): a lower bound on the exact minimum
    // activity, so neither the infeasibility test nor a residual built from it can
    // exceed what exact arithmetic gives.
    //
    // A term whose bound is infinite (a free column, #2011) is left out of `tot` and
    // counted. With exactly one such term, `tot` is a lower bound on the min activity
    // of all the OTHERS, so that one column is bounded by `rhs - tot` (the standard
    // single-infinite-contributor deduction); with two or more nothing follows. This
    // is what gives a free linear column the finite bound the node LP's safe bound
    // needs. Every all-finite row takes the unchanged path below.
    let mut tot = 0.0f64;
    let mut n_inf = 0usize;
    let mut inf_k = 0usize;
    for (k, &c) in coeffs.iter().enumerate() {
        if c == 0.0 {
            continue;
        }
        let j = cols[k];
        let m = if c > 0.0 {
            mul_down(c, lo[j])
        } else {
            mul_down(c, hi[j])
        };
        if m.is_finite() {
            tot = add_down(tot, m);
        } else {
            n_inf += 1;
            inf_k = k;
        }
    }
    if !tot.is_finite() {
        return Some(false); // overflow: no deduction possible, not a proof
    }
    if n_inf > 0 {
        let c = coeffs[inf_k];
        if n_inf > 1 || c.abs() < 1e-12 {
            return Some(false); // an unbounded activity: no deduction, not a proof
        }
        let j = cols[inf_k];
        let resid = sub_up(rhs, tot);
        return Some(if c > 0.0 {
            cap_hi(hi, j, div_up(resid, c))
        } else {
            raise_lo(lo, j, div_down(resid, c))
        });
    }
    if tot > rhs + INFEAS_TOL * rel(rhs) {
        return None;
    }
    let mut changed = false;
    for (k, &c) in coeffs.iter().enumerate() {
        if c.abs() < 1e-12 {
            continue;
        }
        let j = cols[k];
        // Lower bound on the OTHER terms' min activity: tot_down - (this term, up).
        let mk_up = if c > 0.0 {
            mul_up(c, lo[j])
        } else {
            mul_up(c, hi[j])
        };
        let others = sub_down(tot, mk_up);
        // Upper bound on the residual `rhs - others`, then divide outward.
        let resid = sub_up(rhs, others);
        if c > 0.0 {
            changed |= cap_hi(hi, j, div_up(resid, c));
        } else {
            // c < 0: x_j >= resid / c, which falls as resid grows.
            changed |= raise_lo(lo, j, div_down(resid, c));
        }
    }
    Some(changed)
}

/// Interval enclosure of `cst + Σ coeffs·x[cols]` (directed rounding, #1537 D).
fn form_interval(cols: &[usize], coeffs: &[f64], cst: f64, lo: &[f64], hi: &[f64]) -> (f64, f64) {
    let mut l = cst;
    let mut h = cst;
    for (k, &c) in coeffs.iter().enumerate() {
        let j = cols[k];
        if c >= 0.0 {
            l = add_down(l, mul_down(c, lo[j]));
            h = add_up(h, mul_up(c, hi[j]));
        } else {
            l = add_down(l, mul_down(c, hi[j]));
            h = add_up(h, mul_up(c, lo[j]));
        }
    }
    (l, h)
}

/// Push `form ∈ [tlo, thi]` back onto the form's columns (two `<=` propagations).
fn tighten_form_to(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    tlo: f64,
    thi: f64,
    lo: &mut [f64],
    hi: &mut [f64],
) -> Option<bool> {
    let mut changed = false;
    // Each rhs is rounded OUTWARD (#1537 D): `thi - cst` up, `tlo - cst` down.
    if thi.is_finite() {
        changed |= tighten_le(cols, coeffs, sub_up(thi, cst), lo, hi)?;
    }
    if tlo.is_finite() {
        let neg: Vec<f64> = coeffs.iter().map(|c| -c).collect();
        changed |= tighten_le(cols, &neg, -sub_down(tlo, cst), lo, hi)?;
    }
    Some(changed)
}

/// Reverse-divide `w ∈ [w_lo, w_hi]` by the OTHER factor `G ∈ [g_lo, g_hi]` to get an
/// interval for the target factor `F = w / G`; `None` when no sound deduction exists.
///
/// Covers strict-sign full division plus the one-sided extended cases when `G`
/// touches zero (the entry experiment's load-bearing ingredient): e.g.
/// `G ∈ [0, g_hi]`, `w_lo > 0` ⇒ `G > 0` and `F >= w_lo / g_hi` (no finite upper —
/// `G → 0⁺`); mirrored for the other sign combinations.
///
/// #1537 D: the sign tests are exact (`0.0`), not a `1e-12` band. The band treated
/// `G ∈ [-5e-13, 1]` as `[0, 1]` and deduced `F >= w_lo / g_hi`, cutting the
/// feasible `F = -4e12, G = -3e-13`. Quotients are rounded outward.
fn reverse_div(w_lo: f64, w_hi: f64, g_lo: f64, g_hi: f64) -> Option<(f64, f64)> {
    if g_lo > 0.0 || g_hi < 0.0 {
        // 0 not in [g_lo, g_hi]: full interval division.
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (a, b) in [(w_lo, g_lo), (w_lo, g_hi), (w_hi, g_lo), (w_hi, g_hi)] {
            let (ql, qh) = (div_down(a, b), div_up(a, b));
            if ql.is_nan() || qh.is_nan() {
                return None;
            }
            lo = lo.min(ql);
            hi = hi.max(qh);
        }
        return Some((lo, hi));
    }
    if g_lo == 0.0 && g_hi > 0.0 {
        // G in [0, g_hi] (touching zero from above).
        if w_lo > 0.0 {
            return Some((div_down(w_lo, g_hi), f64::INFINITY)); // F > 0, F >= w_lo/g_hi
        }
        if w_hi < 0.0 {
            return Some((f64::NEG_INFINITY, div_up(w_hi, g_hi))); // F < 0, F <= w_hi/g_hi
        }
    }
    if g_hi == 0.0 && g_lo < 0.0 {
        // G in [g_lo, 0] (touching zero from below).
        if w_lo > 0.0 {
            return Some((f64::NEG_INFINITY, div_up(w_lo, g_lo))); // F < 0
        }
        if w_hi < 0.0 {
            return Some((div_down(w_hi, g_lo), f64::INFINITY)); // F > 0
        }
    }
    None
}

/// One product `w = A·B` (affine forms): forward + reverse. `None` = infeasible.
#[allow(clippy::too_many_arguments)]
fn propagate_product(
    a_cols: &[usize],
    a_coeffs: &[f64],
    a_const: f64,
    b_cols: &[usize],
    b_coeffs: &[f64],
    b_const: f64,
    w: usize,
    ranges: [(f64, f64); 2],
    tol: f64,
    lo: &mut [f64],
    hi: &mut [f64],
) -> Option<bool> {
    // #2472: each form's enclosure clipped to the range a fixed row places on it.
    let (a_lo, a_hi) =
        clip_form_interval(form_interval(a_cols, a_coeffs, a_const, lo, hi), ranges[0]);
    let (b_lo, b_hi) =
        clip_form_interval(form_interval(b_cols, b_coeffs, b_const, lo, hi), ranges[1]);
    let mut changed = false;
    // Forward: w ∈ [A]·[B]. An open end still leaves a range: `x y >= 100` for `x >= 1000`
    // and `y >= 0.1` (#2925). `0 * inf` is NaN and skipped: where the range has a limit
    // there, another corner has it too. Not beside an end past [`FAR`], which stands for an
    // open one: it is a coefficient of the node's rows, and with a range on `w` next to it
    // `min x exp(x) + ...` over a free `x` took 31 times the pivots and lost its proof.
    let ends = [a_lo, a_hi, b_lo, b_hi];
    let finite = ends.iter().all(|v| v.is_finite());
    let near = |v: &f64| v.is_infinite() || v.abs() < FAR;
    let half_open = || crate::bnb::mccormick_patch::half_open_range_enabled();
    if finite || (ends.iter().all(near) && half_open()) {
        let (mut plo, mut phi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (x, y) in [(a_lo, b_lo), (a_lo, b_hi), (a_hi, b_lo), (a_hi, b_hi)] {
            let (pl, ph) = (mul_down(x, y), mul_up(x, y));
            if !pl.is_nan() && !ph.is_nan() {
                plo = plo.min(pl);
                phi = phi.max(ph);
            }
        }
        if plo <= phi {
            changed |= raise_lo(lo, w, pad_bound(plo, -1.0, tol));
            changed |= cap_hi(hi, w, pad_bound(phi, 1.0, tol));
        }
    }
    if lo[w] > hi[w] + INFEAS_TOL * rel(hi[w]) {
        return None;
    }
    // Reverse onto A from w / [B]. The product A·B is `w` to `tol` (#2826), and the
    // relaxation comes before the division: a small divisor scales it with `w`.
    if let Some((qlo, qhi)) = reverse_div(
        pad_bound(lo[w], -1.0, tol),
        pad_bound(hi[w], 1.0, tol),
        b_lo,
        b_hi,
    ) {
        changed |= tighten_form_to(a_cols, a_coeffs, a_const, qlo, qhi, lo, hi)?;
    }
    // Reverse onto B from w / [A].
    if let Some((qlo, qhi)) = reverse_div(
        pad_bound(lo[w], -1.0, tol),
        pad_bound(hi[w], 1.0, tol),
        a_lo,
        a_hi,
    ) {
        changed |= tighten_form_to(b_cols, b_coeffs, b_const, qlo, qhi, lo, hi)?;
    }
    Some(changed)
}

/// `w = t^2` with `t = cst + sum coeffs[k]*x[cols[k]]`: forward the exact square
/// range onto `w`, then push `|t| <= sqrt(w_hi)` (and, for a sign-definite `t`, the
/// lower root) back onto the form's columns. Shared by [`EnvTerm::AffineSquare`]
/// (one column) and a square [`BlfTerm`] (several). `None` = infeasible box.
#[allow(clippy::too_many_arguments)]
fn propagate_square(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    w: usize,
    (range, exact_roots): ((f64, f64), bool),
    tol: f64,
    lo: &mut [f64],
    hi: &mut [f64],
) -> Option<bool> {
    let mut changed = false;
    // #2472: clipped to the range a fixed row places on the form; a sign the row
    // fixes then gets the lower root in the reverse step below.
    let (t_lo, t_hi) = clip_form_interval(form_interval(cols, coeffs, cst, lo, hi), range);
    // Forward (exact square range).
    let (flo, fhi) = if t_lo >= 0.0 {
        (mul_down(t_lo, t_lo), mul_up(t_hi, t_hi))
    } else if t_hi <= 0.0 {
        (mul_down(t_hi, t_hi), mul_up(t_lo, t_lo))
    } else {
        (0.0, mul_up(t_lo, t_lo).max(mul_up(t_hi, t_hi)))
    };
    changed |= raise_lo(lo, w, pad_bound(flo, -1.0, tol));
    changed |= cap_hi(hi, w, pad_bound(fhi, 1.0, tol));
    if hi[w] < -INFEAS_TOL {
        return None;
    }
    if lo[w] > hi[w] + INFEAS_TOL * rel(hi[w]) {
        return None;
    }
    // Reverse: |t| <= sqrt(w_hi); sign-definite t also gets the lower root.
    let r = sqrt_up(pad_bound(hi[w], 1.0, tol).max(0.0));
    let (mut nlo, mut nhi) = (-r, r);
    let rl = sqrt_down(pad_bound(lo[w], -1.0, tol).max(0.0));
    if t_lo >= 0.0 {
        nlo = nlo.max(rl);
    } else if t_hi <= 0.0 {
        nhi = nhi.min(-rl);
    } else if exact_roots && rl > 0.0 {
        // #2472: `t^2 >= rl^2` excludes `(-rl, rl)`; an enclosure that misses one
        // branch keeps the other (a row range widened by its slack ends at +1e-9).
        if t_hi < rl {
            nhi = nhi.min(-rl);
        } else if t_lo > -rl {
            nlo = nlo.max(rl);
        }
    }
    changed |= tighten_form_to(cols, coeffs, cst, nlo, nhi, lo, hi)?;
    Some(changed)
}

/// `DISCOPT_KERNEL_UNI_REVERSE` (#2893): carry a bound on `w = f(t)` back onto `t`
/// for the univariate atoms ([`uni_preimage`]). Default ON since its panel
/// (performance-plan section 231); `=0` opts out. Read once.
pub(crate) fn uni_reverse_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        let raw = std::env::var("DISCOPT_KERNEL_UNI_REVERSE").unwrap_or_default();
        parse_uni_reverse(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The parse table behind [`uni_reverse_enabled`]; garbage is refused.
fn parse_uni_reverse(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!(
            "DISCOPT_KERNEL_UNI_REVERSE={raw:?}: want 1/true/yes/on or 0/false/no/off"
        )),
    }
}

/// Whether `atom` is monotone on the part of `[t_lo, t_hi]` inside its domain, and in
/// which direction (`true` = nondecreasing). `None`: not monotone there, no deduction.
fn uni_direction(atom: Univariate, t_lo: f64, t_hi: f64) -> Option<bool> {
    match atom {
        Univariate::Sqrt
        | Univariate::Exp
        | Univariate::Expm1
        | Univariate::Tanh
        | Univariate::Log
        | Univariate::Log10
        | Univariate::Log2
        | Univariate::SignedPower(_) => Some(true),
        Univariate::ScaledExp(c) if c != 0.0 => Some(c > 0.0),
        Univariate::Elementary(e) => e.rises(),
        Univariate::Pow(p) if p.is_finite() && p != 0.0 => {
            if p.fract() != 0.0 || t_lo >= 0.0 {
                // A non-integer power is real on `t >= 0` only.
                return Some(p > 0.0);
            }
            let even = p % 2.0 == 0.0;
            if t_hi <= 0.0 {
                Some((p > 0.0) != even)
            } else if p > 0.0 && !even {
                Some(true)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// A floating-point estimate of the `t` with `atom(t) = y` on the branch the box is on;
/// not trusted by [`uni_preimage`], which verifies it. NaN or infinite where none.
fn uni_inverse_estimate(atom: Univariate, y: f64, t_hi: f64) -> f64 {
    match atom {
        Univariate::Sqrt if y >= 0.0 => y * y,
        Univariate::Exp => y.ln(),
        Univariate::ScaledExp(c) => (y / c).ln(),
        Univariate::Expm1 => y.ln_1p(),
        Univariate::Elementary(e) => e.inverse(y),
        Univariate::SignedPower(f) => f.inverse(y),
        Univariate::Tanh => y.atanh(),
        Univariate::Log => y.exp(),
        Univariate::Log10 => 10f64.powf(y),
        Univariate::Log2 => y.exp2(),
        Univariate::Pow(p) => {
            let r = y.abs().powf(1.0 / p);
            let odd = p.fract() == 0.0 && p % 2.0 != 0.0;
            if odd {
                r.copysign(y)
            } else if y < 0.0 {
                f64::NAN
            } else if p.fract() == 0.0 && t_hi <= 0.0 {
                -r
            } else {
                r
            }
        }
        _ => f64::NAN,
    }
}

/// #2893: an interval holding every `t` of the box `[t_lo, t_hi]` with
/// `atom(t) in [w_lo, w_hi]`; an end with no deduction is that of the atom's domain.
///
/// The closed-form inverse only proposes an end `T`. It is used after a FORWARD
/// evaluation, rounded outward by the libm margin, proves `atom(T)` at or past the
/// bound on `w`: by monotonicity no `t` beyond `T` then satisfies it. A `T` that fails
/// is moved outward by a doubling step and tried again, and dropped if it never passes.
fn uni_preimage(atom: Univariate, w_lo: f64, w_hi: f64, t_lo: f64, t_hi: f64) -> (f64, f64) {
    let domain = atom.domain();
    let Some(increasing) = uni_direction(atom, t_lo, t_hi) else {
        return domain;
    };
    // `above`: prove `atom(T) >= y`; else prove `atom(T) <= y`.
    let end = |y: f64, above: bool, outward: f64| -> Option<f64> {
        let t0 = uni_inverse_estimate(atom, y, t_hi);
        if !y.is_finite() || !t0.is_finite() {
            return None;
        }
        let mut step = 4.0 * f64::EPSILON * t0.abs().max(1e-300);
        for _ in 0..32 {
            let t = t0 + outward * step;
            // A power other than an odd positive one is monotone on each side of 0 only,
            // so a proof at `T` covers the box only from the box's own side.
            let branch = match atom {
                Univariate::Pow(p) if p < 0.0 || p % 2.0 != 1.0 => {
                    if p.fract() != 0.0 || t_lo >= 0.0 {
                        t > 0.0
                    } else {
                        t < 0.0
                    }
                }
                _ => true,
            };
            let v = atom.f(t);
            if !branch || !v.is_finite() {
                return None;
            }
            if (above && lib_down(v) >= y) || (!above && lib_up(v) <= y) {
                return Some(t);
            }
            step *= 2.0;
        }
        None
    };
    let (lo, hi) = if increasing {
        (end(w_lo, false, -1.0), end(w_hi, true, 1.0))
    } else {
        (end(w_hi, true, -1.0), end(w_lo, false, 1.0))
    };
    (lo.unwrap_or(domain.0), hi.unwrap_or(domain.1))
}

/// The reverse step of `w = atom(cst + sum coeffs*x[cols])`: the range of `w`, relaxed by
/// `tol` (#2826) as every other term's, pushed back onto the form. `None` = empty box.
#[allow(clippy::too_many_arguments)]
fn reverse_univariate(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    w: usize,
    atom: Univariate,
    tol: f64,
    lo: &mut [f64],
    hi: &mut [f64],
) -> Option<bool> {
    let (t_lo, t_hi) = form_interval(cols, coeffs, cst, lo, hi);
    let (w_lo, w_hi) = (pad_bound(lo[w], -1.0, tol), pad_bound(hi[w], 1.0, tol));
    if domain_clip_enabled() && pole_out_of_range(atom, (w_lo, w_hi), (t_lo, t_hi)) {
        return None;
    }
    let (nlo, nhi) = uni_preimage(atom, w_lo, w_hi, t_lo, t_hi);
    tighten_form_to(cols, coeffs, cst, nlo, nhi, lo, hi)
}

/// Whether `t` straddles the pole of a negative power that has no value in `w` on either side
/// of it (#2942).
///
/// `1 / t` is not monotone over the pole, so [`uni_preimage`] says nothing. But a range of `w`
/// with a finite end keeps `t` off it: `-0.2 <= 1 / t <= 0.7` holds nowhere in a small box
/// around 0, and that box was split without end.
///
/// The range of `t` that is left on a wider box is not used: with it the root bound of
/// `4stufen` was 0.9% worse (it ends at 3e-6, where the envelope has slopes of 1e11).
fn pole_out_of_range(atom: Univariate, w: (f64, f64), t: (f64, f64)) -> bool {
    let misses = |side| {
        let image = crate::bnb::spatial_build::atom_range(atom, side);
        image.0 > w.1 || image.1 < w.0
    };
    let pole = matches!(atom, Univariate::Pow(p) if p < 0.0 && p.fract() == 0.0);
    pole && t.0 < 0.0 && t.1 > 0.0 && misses((t.0, 0.0)) && misses((0.0, t.1))
}

/// One fixed-width term: forward + guarded reverse. `None` = infeasible.
fn propagate_env_term(t: &EnvTerm, tol: f64, lo: &mut [f64], hi: &mut [f64]) -> Option<bool> {
    let mut changed = false;
    match *t {
        EnvTerm::Bilinear { i, j, w } => {
            changed |= propagate_product(
                &[i],
                &[1.0],
                0.0,
                &[j],
                &[1.0],
                0.0,
                w,
                [NO_FORM_RANGE; 2],
                tol,
                lo,
                hi,
            )?;
        }
        EnvTerm::Monomial { i, s, p, .. } => {
            // Sign-definite boxes only (the engine's registration precondition;
            // branching only shrinks boxes so it is preserved). Straddling: skip.
            // `p >= 2` is the registration contract; anything else is skipped (sound).
            if p >= 2 && (lo[i] >= 0.0 || hi[i] <= 0.0) {
                let pu = p as u64;
                // Forward: monotone on a sign-definite box (matches
                // monomial_aux_bounds), endpoints in directed rounding (#1537 D).
                let (flo, fhi) = if lo[i] >= 0.0 || p % 2 == 1 {
                    // x^p nondecreasing on this box.
                    (powi_down(lo[i], pu), powi_up(hi[i], pu))
                } else {
                    // hi[i] <= 0 and even p: nonincreasing.
                    (powi_down(hi[i], pu), powi_up(lo[i], pu))
                };
                changed |= raise_lo(lo, s, pad_bound(flo, -1.0, tol));
                changed |= cap_hi(hi, s, pad_bound(fhi, 1.0, tol));
                if lo[s] > hi[s] + INFEAS_TOL * rel(hi[s]) {
                    return None;
                }
                // Reverse: x = s^(1/p), monotone per regime. Verified directed
                // roots (`root_down`/`root_up`, #1504) replace a bare `powf(1/p)`.
                let (s_lo, s_hi) = (pad_bound(lo[s], -1.0, tol), pad_bound(hi[s], 1.0, tol));
                if p % 2 == 1 {
                    changed |= raise_lo(lo, i, root_down(s_lo, pu));
                    changed |= cap_hi(hi, i, root_up(s_hi, pu));
                } else if lo[i] >= 0.0 {
                    let s_lo = s_lo.max(0.0);
                    if hi[s] < -INFEAS_TOL {
                        return None;
                    }
                    changed |= raise_lo(lo, i, root_down(s_lo, pu));
                    changed |= cap_hi(hi, i, root_up(s_hi.max(0.0), pu));
                } else {
                    // hi[i] <= 0, even p: x in [-s_hi^(1/p), -s_lo^(1/p)].
                    let s_lo = s_lo.max(0.0);
                    if hi[s] < -INFEAS_TOL {
                        return None;
                    }
                    changed |= raise_lo(lo, i, -root_up(s_hi.max(0.0), pu));
                    changed |= cap_hi(hi, i, -root_down(s_lo, pu));
                }
            }
        }
        EnvTerm::AffineSquare { j, w, coeff, cst } => {
            changed |=
                propagate_square(&[j], &[coeff], cst, w, (NO_FORM_RANGE, false), tol, lo, hi)?;
        }
        EnvTerm::Sqrt { x, w, coeff, cst } => {
            // arg = coeff*x + cst >= 0; w = sqrt(arg) >= 0.
            let (arg_lo, arg_hi) = form_interval(&[x], &[coeff], cst, lo, hi);
            if arg_hi < -INFEAS_TOL {
                return None;
            }
            let alo = arg_lo.max(0.0);
            let ahi = arg_hi.max(0.0);
            changed |= raise_lo(lo, w, pad_bound(sqrt_down(alo), -1.0, tol));
            changed |= cap_hi(hi, w, pad_bound(sqrt_up(ahi), 1.0, tol));
            if lo[w] > hi[w] + INFEAS_TOL * rel(hi[w]) {
                return None;
            }
            // Reverse: arg ∈ [w_lo^2, w_hi^2] (w >= 0, monotone) and arg >= 0.
            let wl = pad_bound(lo[w], -1.0, tol).max(0.0);
            let wh = pad_bound(hi[w], 1.0, tol).max(0.0);
            let (al, ah) = (mul_down(wl, wl), mul_up(wh, wh));
            changed |= tighten_form_to(&[x], &[coeff], cst, al, ah, lo, hi)?;
        }
        EnvTerm::AffinePow {
            x,
            w,
            coeff,
            cst,
            p,
        } => {
            // #2142: the closed-form aux enclosure, outward widened (the same one
            // `assemble_node_lp` intersects into the aux bounds), then the reverse
            // step (#2893, [`uni_reverse_enabled`]).
            let (flo, fhi) =
                crate::bnb::mccormick_patch::affine_pow_aux_bounds(coeff, cst, lo[x], hi[x], p);
            if flo.is_finite() {
                changed |= raise_lo(lo, w, pad_bound(flo, -1.0, tol));
            }
            if fhi.is_finite() {
                changed |= cap_hi(hi, w, pad_bound(fhi, 1.0, tol));
            }
            if lo[w] > hi[w] + INFEAS_TOL * rel(hi[w]) {
                return None;
            }
            if uni_reverse_enabled() {
                changed |=
                    reverse_univariate(&[x], &[coeff], cst, w, Univariate::Pow(p), tol, lo, hi)?;
            }
        }
        EnvTerm::AffineAbs {
            x, w, coeff, cst, ..
        } => {
            // #2421: FORWARD only, as for AffinePow -- the outward-widened image of
            // the base box. The fixed rows `w >= +-t` carry the reverse direction.
            let (flo, fhi) =
                crate::bnb::mccormick_patch::affine_abs_aux_bounds(coeff, cst, lo[x], hi[x]);
            changed |= raise_lo(lo, w, pad_bound(flo, -1.0, tol));
            if fhi.is_finite() {
                changed |= cap_hi(hi, w, pad_bound(fhi, 1.0, tol));
            }
            if lo[w] > hi[w] + INFEAS_TOL * rel(hi[w]) {
                return None;
            }
        }
    }
    Some(changed)
}

/// Run the FBBT fixpoint over the spec's structure on the node box `(lo, hi)`
/// (length `n_cols`), with an optional objective cutoff `cᵀx <= cutoff`.
///
/// Returns `false` when the box is **proven empty** under the cutoff — i.e. the
/// region contains no feasible point with objective `<= cutoff` (or no feasible
/// point at all when `cutoff` is `None`); the caller may fathom it with region
/// lower bound `cutoff` (or `+inf`). Returns `true` otherwise, with `(lo, hi)`
/// tightened in place (tighten-only, outward-guarded).
pub fn propagate_spec_fixpoint(
    spec: &SpatialKernelSpec,
    lo: &mut [f64],
    hi: &mut [f64],
    cutoff: Option<f64>,
    max_rounds: usize,
) -> bool {
    propagate_spec_fixpoint_with_proofs(spec, lo, hi, cutoff, max_rounds, None)
}

/// Learned dual-proof rows propagated alongside the spec (#2142,
/// [`crate::bnb::dual_proof`]), with per-row usefulness bookkeeping.
#[derive(Debug)]
pub struct ProofRows<'a> {
    /// Globally valid `<=` rows (each a nonnegative aggregation of valid rows).
    pub rows: &'a [FixedRow],
    /// Per row: whether it tightened a bound or proved the box empty this call.
    pub hits: Vec<bool>,
    /// Bound changes made by proof rows.
    pub n_tightenings: usize,
    /// A proof row proved the box empty.
    pub fathomed: bool,
}

impl<'a> ProofRows<'a> {
    /// Wrap `rows` with fresh bookkeeping.
    pub fn new(rows: &'a [FixedRow]) -> Self {
        Self {
            rows,
            hits: vec![false; rows.len()],
            n_tightenings: 0,
            fathomed: false,
        }
    }
}

/// [`propagate_spec_fixpoint`] that also propagates `proofs` (after the fixed rows,
/// every round). `None` is exactly [`propagate_spec_fixpoint`].
pub fn propagate_spec_fixpoint_with_proofs(
    spec: &SpatialKernelSpec,
    lo: &mut [f64],
    hi: &mut [f64],
    cutoff: Option<f64>,
    max_rounds: usize,
    proofs: Option<&mut ProofRows<'_>>,
) -> bool {
    propagate_spec_fixpoint_tol(spec, lo, hi, cutoff, max_rounds, proofs, propagation_tol())
}

/// [`propagate_spec_fixpoint_with_proofs`] with every row and term relaxed by the
/// relative `tol` (#2826). A point of the box that holds each fixed row, each proof row
/// and each term to `tol * max(1, |rhs|)` and meets the cutoff is in the box returned.
fn propagate_spec_fixpoint_tol(
    spec: &SpatialKernelSpec,
    lo: &mut [f64],
    hi: &mut [f64],
    cutoff: Option<f64>,
    max_rounds: usize,
    proofs: Option<&mut ProofRows<'_>>,
    tol: f64,
) -> bool {
    // #2011: the LP layer's infinity is the `1e20` sentinel, which interval
    // arithmetic would read as a finite bound -- a product `a * 1e20` with `|a| < 1`
    // is an ordinary number and its sum cancels smaller terms (CLAUDE.md, Key
    // Constraints). Propagate over real infinities and hand the sentinel back.
    let mut had_sentinel = false;
    for j in 0..lo.len().min(hi.len()) {
        if lo[j] <= -SENTINEL {
            lo[j] = f64::NEG_INFINITY;
            had_sentinel = true;
        }
        if hi[j] >= SENTINEL {
            hi[j] = f64::INFINITY;
            had_sentinel = true;
        }
    }
    let live = propagate_fixpoint_rounds(spec, lo, hi, cutoff, max_rounds, proofs, tol);
    if had_sentinel {
        for j in 0..lo.len().min(hi.len()) {
            if lo[j] == f64::NEG_INFINITY {
                lo[j] = -SENTINEL;
            }
            if hi[j] == f64::INFINITY {
                hi[j] = SENTINEL;
                // A lower end past the sentinel does not cross an open upper one, nor
                // meet it: `[1e20, 1e20]` reads as a column fixed at 1e20.
                lo[j] = lo[j].min(next_down(SENTINEL));
            }
            if lo[j] == -SENTINEL {
                hi[j] = hi[j].max(-next_down(SENTINEL));
            }
        }
    }
    live
}

/// The LP layer's infinite bound (`1e20`, never `f64::INFINITY`).
const SENTINEL: f64 = 1e20;
/// A bound from here on is no bound to the interior-point method either
/// (`finite_bound_threshold` in `solvers/lp_pounce.py`).
const FAR: f64 = 1e15;

fn propagate_fixpoint_rounds(
    spec: &SpatialKernelSpec,
    lo: &mut [f64],
    hi: &mut [f64],
    cutoff: Option<f64>,
    max_rounds: usize,
    mut proofs: Option<&mut ProofRows<'_>>,
    tol: f64,
) -> bool {
    // Objective-cutoff row support, built once. Every nonzero term is kept (#1955):
    // dropping a tiny `c_j` without accounting for `c_j·x_j` can make the row prove a
    // non-empty node empty when `|x_j|` is large. `tighten_le` already counts tiny
    // terms in the activity and only skips dividing by them.
    let (obj_cols, obj_coeffs): (Vec<usize>, Vec<f64>) = spec
        .c
        .iter()
        .enumerate()
        .filter(|(_, &c)| c != 0.0)
        .map(|(j, &c)| (j, c))
        .unzip();

    for _ in 0..max_rounds {
        let mut changed = false;
        // 1. cutoff row (a requirement on the objective, not a row of the model: exact).
        if let Some(cut) = cutoff {
            match tighten_le(&obj_cols, &obj_coeffs, cut, lo, hi) {
                None => return false,
                Some(c) => changed |= c,
            }
        }
        // 2. fixed linear rows.
        for fr in &spec.fixed_rows {
            match tighten_le(&fr.cols, &fr.coeffs, pad_bound(fr.rhs, 1.0, tol), lo, hi) {
                None => return false,
                Some(c) => changed |= c,
            }
        }
        // 2b. learned dual-proof rows (#2142; none unless the tree learned some). Their
        //     right-hand sides already carry the tolerance of the rows they aggregate.
        if let Some(p) = proofs.as_deref_mut() {
            for (k, pr) in p.rows.iter().enumerate() {
                match tighten_le(&pr.cols, &pr.coeffs, pr.rhs, lo, hi) {
                    None => {
                        p.hits[k] = true;
                        p.fathomed = true;
                        return false;
                    }
                    Some(true) => {
                        p.hits[k] = true;
                        p.n_tightenings += 1;
                        changed = true;
                    }
                    Some(false) => {}
                }
            }
        }
        // 3. affine-form products.
        for t in &spec.blf_terms {
            let BlfTerm {
                a_cols,
                a_coeffs,
                a_const,
                b_cols,
                b_coeffs,
                b_const,
                w,
                square,
                form_ranges,
                clip_by_aux,
            } = t;
            if *square {
                match propagate_square(
                    a_cols,
                    a_coeffs,
                    *a_const,
                    *w,
                    (form_ranges[0], *clip_by_aux),
                    tol,
                    lo,
                    hi,
                ) {
                    None => return false,
                    Some(c) => changed |= c,
                }
                continue;
            }
            match propagate_product(
                a_cols,
                a_coeffs,
                *a_const,
                b_cols,
                b_coeffs,
                *b_const,
                *w,
                *form_ranges,
                tol,
                lo,
                hi,
            ) {
                None => return false,
                Some(c) => changed |= c,
            }
        }
        // 3b. #2421 univariate atoms of an affine form: the closed-form aux enclosure
        //     `assemble_node_lp` also intersects, then the reverse step (#2893).
        for t in &spec.uni_terms {
            let (t_lo, t_hi) = t.t_interval(lo, hi);
            let (flo, fhi) =
                crate::bnb::mccormick_patch::univariate_t_aux_bounds(t_lo, t_hi, t.atom);
            if flo.is_finite() {
                changed |= raise_lo(lo, t.w, pad_bound(flo, -1.0, tol));
            }
            if fhi.is_finite() {
                changed |= cap_hi(hi, t.w, pad_bound(fhi, 1.0, tol));
            }
            if lo[t.w] > hi[t.w] + INFEAS_TOL * rel(hi[t.w]) {
                return false;
            }
            if uni_reverse_enabled() {
                match reverse_univariate(&t.cols, &t.coeffs, t.cst, t.w, t.atom, tol, lo, hi) {
                    None => return false,
                    Some(c) => changed |= c,
                }
            }
        }
        // 4. fixed-width terms.
        for t in &spec.terms {
            match propagate_env_term(t, tol, lo, hi) {
                None => return false,
                Some(c) => changed |= c,
            }
        }
        // 4b. columns that are 0 wherever another is.
        for &(x, c, r) in &spec.zeros {
            if lo[x] >= c && hi[x] <= c && (lo[r] < 0.0 || hi[r] > 0.0) {
                (lo[r], hi[r]) = (lo[r].max(0.0), hi[r].min(0.0));
                changed = true;
            }
            // And where the other is not 0, an integer is not there. It never is where `c` is
            // none, as an end from `implied_bounds` with its room can be: `c + 1` would then
            // cut off the integer next to `c`.
            let whole = spec.integrality[x] && c.fract() == 0.0;
            if whole && (lo[r] > 1e-9 || hi[r] < -1e-9) {
                if lo[x] == c {
                    lo[x] = c + 1.0;
                    changed = true;
                } else if hi[x] == c {
                    hi[x] = c - 1.0;
                    changed = true;
                }
            }
        }
        // 5. integer rounding.
        for (j, &is_int) in spec.integrality.iter().enumerate() {
            if !is_int {
                continue;
            }
            let nl = (lo[j] - 1e-6).ceil();
            let nh = (hi[j] + 1e-6).floor();
            if nl > lo[j] + EPS {
                lo[j] = nl;
                changed = true;
            }
            if nh < hi[j] - EPS {
                hi[j] = nh;
                changed = true;
            }
            if lo[j] > hi[j] + 1e-9 {
                return false;
            }
        }
        // Round-level empty-box scan.
        for j in 0..spec.n_cols {
            if lo[j] > hi[j] + INFEAS_TOL * rel(hi[j]) {
                return false;
            }
        }
        if !changed {
            break;
        }
    }
    order_crossed_box(lo, hi)
}

/// Make a box whose edges crossed by round-off a valid box again, outward (#1917).
///
/// Every tightening here is outward-guarded, but the empty-box tests accept a
/// crossing up to `INFEAS_TOL` (relative) as round-off, and an OBBT edge can cross
/// a node edge by an ulp. Such a box reaches consumers that require `lo <= hi` --
/// `f64::clamp` panics on it (measured: GDPlib `cstr` big-M with `run_obbt`,
/// `min = 1.0, max = 0.9999999999999996`), and an LP with `l > u` is a different
/// problem. A crossing within the tolerance is therefore **widened** to
/// `[min(lo, hi), max(lo, hi)]`, which contains both edges; it is never collapsed
/// inward onto one of them. A crossing beyond the tolerance is real emptiness and
/// returns `false` (the caller fathoms), exactly as the round-level scan does.
pub fn order_crossed_box(lo: &mut [f64], hi: &mut [f64]) -> bool {
    for j in 0..lo.len().min(hi.len()) {
        if lo[j] > hi[j] {
            if lo[j] > hi[j] + INFEAS_TOL * rel(hi[j]) {
                return false;
            }
            std::mem::swap(&mut lo[j], &mut hi[j]);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::elementary::Elementary;
    use crate::bnb::spatial_kernel::FixedRow;
    use crate::signed_power::SignedPower;

    /// #1917: a crossing within round-off is widened outward to contain both edges
    /// (never collapsed onto one), a real crossing is emptiness, and an ordered box
    /// is untouched.
    #[test]
    fn order_crossed_box_widens_roundoff_and_rejects_real_crossings_1917() {
        let mut lo = vec![1.0, 0.0, -2.0];
        let mut hi = vec![0.9999999999999996, 3.0, -2.0];
        assert!(order_crossed_box(&mut lo, &mut hi));
        assert_eq!(lo, vec![0.9999999999999996, 0.0, -2.0]);
        assert_eq!(hi, vec![1.0, 3.0, -2.0]);
        for j in 0..3 {
            assert!(lo[j] <= hi[j]);
        }
        // 1e-3 past the edge is not round-off at INFEAS_TOL = 1e-7.
        let mut lo = vec![1.0];
        let mut hi = vec![0.999];
        assert!(!order_crossed_box(&mut lo, &mut hi));
    }

    /// #1955: c = [1, −2^-40], x ∈ [1, 2], y fixed at 2^41, cutoff 0. cᵀx = x − 2 <= 0
    /// on the whole box, so the region is not empty. Filtering `|c| > 1e-12` dropped
    /// the −2 term and turned the row into x <= 0, which "proved" the box empty.
    #[test]
    fn cutoff_row_keeps_tiny_nonzero_term_1955() {
        let y = 2f64.powi(41);
        let spec = SpatialKernelSpec {
            n_cols: 2,
            n_orig: 2,
            c: vec![1.0, -(2f64.powi(-40))],
            integrality: vec![false; 2],
            global_lo: vec![1.0, y],
            global_hi: vec![2.0, y],
            fixed_rows: vec![],
            terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        let (mut lo, mut hi) = (vec![1.0, y], vec![2.0, y]);
        assert!(propagate_spec_fixpoint(
            &spec,
            &mut lo,
            &mut hi,
            Some(0.0),
            10
        ));
        assert!(
            lo[0] <= 1.0 && hi[0] >= 2.0,
            "cutoff row cut x: [{}, {}]",
            lo[0],
            hi[0]
        );
    }

    fn empty_spec(n_cols: usize) -> SpatialKernelSpec {
        SpatialKernelSpec {
            n_cols,
            n_orig: n_cols,
            c: vec![0.0; n_cols],
            integrality: vec![false; n_cols],
            global_lo: vec![0.0; n_cols],
            global_hi: vec![10.0; n_cols],
            fixed_rows: vec![],
            terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    /// #2925: a product keeps a range where a factor has an open end, no sampled product
    /// leaves it, and the ends that have one are found.
    #[test]
    fn a_product_with_an_open_factor_has_a_range_2925() {
        let mut spec = empty_spec(3);
        spec.terms = vec![EnvTerm::Bilinear { i: 0, j: 1, w: 2 }];
        let inf = 1e20;
        let ends = [
            (-inf, inf),
            (0.0, inf),
            (3.0, inf),
            (-2.0, inf),
            (-inf, 0.0),
            (-inf, -3.0),
            (-inf, 2.0),
            (0.0, 0.0),
            (0.5, 4.0),
            (-1.0, 4.0),
            (-4.0, -0.5),
        ];
        let (mut sampled, mut closed) = (0, 0);
        for a in ends {
            for b in ends {
                let (mut lo, mut hi) = (vec![a.0, b.0, -inf], vec![a.1, b.1, inf]);
                assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 5));
                closed += usize::from(lo[2] > -inf) + usize::from(hi[2] < inf);
                let at = |k: i32| f64::from(k.signum()) * (f64::from(k.abs()) / 3.0).exp_m1();
                for (x, y) in (-40..=40).flat_map(|i| (-40..=40).map(move |j| (at(i), at(j)))) {
                    if a.0 <= x && x <= a.1 && b.0 <= y && y <= b.1 {
                        let w = x * y;
                        let kept = lo[0] <= x && x <= hi[0] && lo[1] <= y && y <= hi[1];
                        assert!(kept && lo[2] <= w && w <= hi[2], "{a:?} {b:?}: {x} {y}");
                        sampled += 1;
                    }
                }
            }
        }
        assert!(sampled > 100_000, "{sampled}");
        assert!(closed > 60, "{closed}");
        // `x >= 1000`, `0.1 <= y <= 100`, as in MINLPLib chenery.
        let (mut lo, mut hi) = (vec![1000.0, 0.1, 0.0], vec![inf, 100.0, inf]);
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 5));
        assert!((99.99..=100.0).contains(&lo[2]), "{}", lo[2]);
        // So the product cannot be 50.
        let (mut lo, mut hi) = (vec![1000.0, 0.1, 0.0], vec![inf, 100.0, 50.0]);
        assert!(!propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 5));
        // Where an end stands for an open one, the product stays as it is.
        let (mut lo, mut hi) = (vec![1000.0, 0.1, -inf], vec![inf, 9.999e19, inf]);
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 5));
        assert_eq!((lo[2], hi[2]), (-inf, inf));
    }

    /// #2011: a free column carries the `1e20` sentinel. A row in which it is the
    /// only unbounded term bounds it; a row with two unbounded terms deduces
    /// nothing; and a bound never derived stays the sentinel, not a number.
    #[test]
    fn free_column_sentinel_single_infinite_contributor_2011() {
        // y - x <= 0 and x - y <= 1, x in [0, 2], y free  =>  y in [-1, 2].
        let mut spec = empty_spec(2);
        spec.fixed_rows = vec![
            FixedRow {
                cols: vec![0, 1],
                coeffs: vec![-1.0, 1.0],
                rhs: 0.0,
            },
            FixedRow {
                cols: vec![0, 1],
                coeffs: vec![1.0, -1.0],
                rhs: 1.0,
            },
        ];
        let mut lo = vec![0.0, -1e20];
        let mut hi = vec![2.0, 1e20];
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
        assert!((2.0..2.0 + 1e-6).contains(&hi[1]), "y hi {}", hi[1]);
        assert!((-1.0 - 1e-6..=-1.0).contains(&lo[1]), "y lo {}", lo[1]);
        assert!(
            lo[0] <= 0.0 && hi[0] >= 2.0,
            "x cut: [{}, {}]",
            lo[0],
            hi[0]
        );

        // y + z <= 0 with both free: nothing follows, and the sentinel comes back.
        let mut spec = empty_spec(2);
        spec.fixed_rows = vec![FixedRow {
            cols: vec![0, 1],
            coeffs: vec![1.0, 1.0],
            rhs: 0.0,
        }];
        let mut lo = vec![-1e20, -1e20];
        let mut hi = vec![1e20, 1e20];
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
        assert_eq!((lo, hi), (vec![-1e20, -1e20], vec![1e20, 1e20]));
    }

    /// #2011, the CLAUDE.md sentinel hazard: `0.5 * -1e20` is an ordinary number,
    /// and a row summed with it absorbs the small terms. Read as a finite bound, the
    /// row `x + 0.5*y <= 1` with `x >= 0.001` gave `y <= ~16,386` (the 0.001 lost to
    /// cancellation, the residual rounded outward by an ulp of 5e19). Over a real
    /// infinity the residual is exact: `y <= 1.998`, and x is never cut.
    #[test]
    fn sentinel_is_not_read_as_a_finite_bound_2011() {
        let mut spec = empty_spec(2);
        spec.fixed_rows = vec![FixedRow {
            cols: vec![0, 1],
            coeffs: vec![1.0, 0.5],
            rhs: 1.0,
        }];
        let mut lo = vec![0.001, -1e20];
        let mut hi = vec![3.0, 1e20];
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
        assert_eq!((lo[0], hi[0]), (0.001, 3.0), "x was cut");
        assert!(hi[1] >= 1.998 && hi[1] < 1.998 + 1e-6, "y hi {}", hi[1]);
        assert_eq!(lo[1], -1e20);
    }

    #[test]
    fn linear_row_tightens_activity() {
        // x + y <= 3, x >= 2  =>  y <= 1.
        let mut spec = empty_spec(2);
        spec.fixed_rows = vec![FixedRow {
            cols: vec![0, 1],
            coeffs: vec![1.0, 1.0],
            rhs: 3.0,
        }];
        let mut lo = vec![2.0, 0.0];
        let mut hi = vec![10.0, 10.0];
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
        assert!(hi[1] <= 1.0 + 1e-6, "y hi {} not tightened to 1", hi[1]);
        assert!(hi[0] <= 3.0 + 1e-6, "x hi {} not tightened to 3", hi[0]);
    }

    /// Column 1 is 0 wherever column 0 is, and with a row that needs it above 0 nothing is
    /// left there.
    #[test]
    fn a_column_is_zero_where_another_is() {
        let mut spec = empty_spec(3);
        spec.zeros = vec![(0, 0.0, 1)];
        let ends = |spec: &SpatialKernelSpec, first: f64| {
            let (mut lo, mut hi) = (vec![0.0; 3], vec![first, 0.5, 1.0]);
            propagate_spec_fixpoint(spec, &mut lo, &mut hi, None, 10).then_some(hi)
        };
        assert_eq!(ends(&spec, 0.0), Some(vec![0.0, 0.0, 1.0]));
        assert_eq!(ends(&spec, 1e-9), Some(vec![1e-9, 0.5, 1.0]));
        spec.fixed_rows = vec![FixedRow {
            cols: vec![1],
            coeffs: vec![-1.0],
            rhs: -0.1,
        }];
        assert_eq!(ends(&spec, 0.0), None);
        assert!(ends(&spec, 1.0).is_some());
        // At another value, and for a column below 0.
        spec.zeros = vec![(0, 1.0, 1)];
        spec.fixed_rows = vec![];
        for (first, second) in [(1.0, 0.0), (0.0, -2.0)] {
            let (mut lo, mut hi) = (vec![first, -2.0, 0.0], vec![1.0, 0.0, 1.0]);
            assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
            assert_eq!(lo, vec![first, second, 0.0]);
        }
        // The other way round for an integer: `r <= -1` leaves it not at 1, nor `r >= 1` at 0.
        spec.integrality[0] = true;
        spec.zeros = vec![(0, 1.0, 1), (0, 0.0, 2)];
        let ends = |second: f64, third: f64| {
            let (mut lo, mut hi) = (vec![0.0, -2.0, third], vec![1.0, second, 1.0]);
            propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10).then_some((lo[0], hi[0]))
        };
        assert_eq!(ends(0.0, 0.0), Some((0.0, 1.0)));
        assert_eq!(ends(-1.0, 0.0), Some((0.0, 0.0)));
        assert_eq!(ends(0.0, 0.5), Some((1.0, 1.0)));
        assert_eq!(ends(-1.0, 0.5), None);
        // An end with room is no integer, and the one next to it stays: 2 here, from below and
        // from above.
        for (c, range) in [
            (1.999999998, (1.999999998, 5.0)),
            (2.000000002, (0.0, 2.000000002)),
        ] {
            spec.zeros = vec![(0, c, 1)];
            let (mut lo, mut hi) = (vec![range.0, -2.0, 0.0], vec![range.1, -1.0, 1.0]);
            assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
            assert_eq!(
                (lo[0], hi[0]),
                (range.0.ceil().min(2.0), range.1.floor()),
                "{c}"
            );
        }
    }

    #[test]
    fn product_forward_and_strict_reverse() {
        // w = x*y, x in [1,2], y in [1,3], w capped at 2  =>  y <= 2.
        let mut spec = empty_spec(3);
        spec.blf_terms = vec![BlfTerm {
            a_cols: vec![0],
            a_coeffs: vec![1.0],
            a_const: 0.0,
            b_cols: vec![1],
            b_coeffs: vec![1.0],
            b_const: 0.0,
            w: 2,
            square: false,
            form_ranges: [crate::bnb::mccormick_patch::NO_FORM_RANGE; 2],
            clip_by_aux: false,
        }];
        let mut lo = vec![1.0, 1.0, 0.0];
        let mut hi = vec![2.0, 3.0, 2.0];
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
        assert!(lo[2] >= 1.0 - 1e-6, "w lo {} (forward)", lo[2]);
        assert!(hi[1] <= 2.0 + 1e-6, "y hi {} (reverse w/x)", hi[1]);
    }

    /// A square `BlfTerm` (`w = (x0 - x1)^2`) propagates as a square, not as the
    /// product of two independent copies of the form: forward `w >= 0` on a
    /// straddling `t` (the product rule would give `w >= -4`), reverse `|t| <= 1`.
    #[test]
    fn square_blf_term_propagates_as_a_square() {
        let mut spec = empty_spec(3);
        spec.blf_terms = vec![BlfTerm {
            a_cols: vec![0, 1],
            a_coeffs: vec![1.0, -1.0],
            a_const: 0.0,
            b_cols: vec![0, 1],
            b_coeffs: vec![1.0, -1.0],
            b_const: 0.0,
            w: 2,
            square: true,
            form_ranges: [crate::bnb::mccormick_patch::NO_FORM_RANGE; 2],
            clip_by_aux: false,
        }];
        let mut lo = vec![0.0, 0.0, -10.0];
        let mut hi = vec![4.0, 1.0, 1.0];
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
        // `raise_lo` rounds outward by `EPS`, so the floor lands just below 0.
        assert!(lo[2] >= -1e-6, "w lo {} (square forward)", lo[2]);
        assert!(
            hi[0] <= 2.0 + 1e-6,
            "x0 hi {} (reverse |x0 - x1| <= 1)",
            hi[0]
        );
        // w <= -1 is infeasible for a square.
        let (mut lo, mut hi) = (vec![0.0, 0.0, -10.0], vec![4.0, 1.0, -1.0]);
        assert!(!propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
    }

    /// The entry experiment's load-bearing case: factors touching zero block the
    /// strict-sign reverse; the extended one-sided division still deduces.
    #[test]
    fn product_extended_zero_touching_reverse() {
        // w = x*y, x in [0,2], y in [0,3], w >= 1  =>  x >= 1/3, y >= 1/2.
        let mut spec = empty_spec(3);
        spec.blf_terms = vec![BlfTerm {
            a_cols: vec![0],
            a_coeffs: vec![1.0],
            a_const: 0.0,
            b_cols: vec![1],
            b_coeffs: vec![1.0],
            b_const: 0.0,
            w: 2,
            square: false,
            form_ranges: [crate::bnb::mccormick_patch::NO_FORM_RANGE; 2],
            clip_by_aux: false,
        }];
        let mut lo = vec![0.0, 0.0, 1.0];
        let mut hi = vec![2.0, 3.0, 6.0];
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
        assert!(
            lo[0] >= 1.0 / 3.0 - 1e-6,
            "x lo {} (extended reverse)",
            lo[0]
        );
        assert!(lo[1] >= 0.5 - 1e-6, "y lo {} (extended reverse)", lo[1]);
    }

    #[test]
    fn sqrt_forward_and_reverse() {
        // w = sqrt(x), x in [1,9], w capped at 2  =>  x <= 4; and w in [1,3] forward.
        let mut spec = empty_spec(2);
        spec.terms = vec![EnvTerm::Sqrt {
            x: 0,
            w: 1,
            coeff: 1.0,
            cst: 0.0,
        }];
        let mut lo = vec![1.0, 0.0];
        let mut hi = vec![9.0, 2.0];
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
        assert!(lo[1] >= 1.0 - 1e-6, "w lo {} (forward)", lo[1]);
        assert!(hi[0] <= 4.0 + 1e-5, "x hi {} (reverse)", hi[0]);
    }

    #[test]
    fn cutoff_proves_region_empty() {
        // min x with cutoff 1, but x >= 2 (via -x <= -2): no point with x <= 1.
        let mut spec = empty_spec(1);
        spec.c = vec![1.0];
        spec.fixed_rows = vec![FixedRow {
            cols: vec![0],
            coeffs: vec![-1.0],
            rhs: -2.0,
        }];
        let mut lo = vec![0.0];
        let mut hi = vec![10.0];
        assert!(!propagate_spec_fixpoint(
            &spec,
            &mut lo,
            &mut hi,
            Some(1.0),
            10
        ));
    }

    /// The tanksize chain in miniature: cutoff tightens the objective variable, a
    /// linear row ties it to a product output, reverse division tightens the
    /// operands — the coupled deduction no single step makes alone.
    #[test]
    fn cutoff_chains_through_linear_row_into_product() {
        // cols: x0 (obj), x1, x2, w=x1*x2 (col 3). Rows: w - x0 <= 0 (w <= x0).
        // cutoff x0 <= 2 => w <= 2; x1 in [1,4], x2 in [1,4] => forward w >= 1;
        // reverse: x1 <= 2/1 = 2, x2 <= 2.
        let mut spec = empty_spec(4);
        spec.c = vec![1.0, 0.0, 0.0, 0.0];
        spec.fixed_rows = vec![FixedRow {
            cols: vec![3, 0],
            coeffs: vec![1.0, -1.0],
            rhs: 0.0,
        }];
        spec.blf_terms = vec![BlfTerm {
            a_cols: vec![1],
            a_coeffs: vec![1.0],
            a_const: 0.0,
            b_cols: vec![2],
            b_coeffs: vec![1.0],
            b_const: 0.0,
            w: 3,
            square: false,
            form_ranges: [crate::bnb::mccormick_patch::NO_FORM_RANGE; 2],
            clip_by_aux: false,
        }];
        let mut lo = vec![0.0, 1.0, 1.0, 0.0];
        let mut hi = vec![10.0, 4.0, 4.0, 100.0];
        assert!(propagate_spec_fixpoint(
            &spec,
            &mut lo,
            &mut hi,
            Some(2.0),
            15
        ));
        assert!(hi[0] <= 2.0 + 1e-6, "obj hi {}", hi[0]);
        assert!(hi[3] <= 2.0 + 1e-5, "w hi {} (via linear row)", hi[3]);
        assert!(
            hi[1] <= 2.0 + 1e-4,
            "x1 hi {} (via reverse division)",
            hi[1]
        );
        assert!(
            hi[2] <= 2.0 + 1e-4,
            "x2 hi {} (via reverse division)",
            hi[2]
        );
    }

    /// Tighten-only + outward guard: propagation never widens and never crosses.
    #[test]
    fn tighten_only_and_never_widens() {
        let mut spec = empty_spec(3);
        spec.blf_terms = vec![BlfTerm {
            a_cols: vec![0],
            a_coeffs: vec![1.0],
            a_const: 0.0,
            b_cols: vec![1],
            b_coeffs: vec![1.0],
            b_const: 0.0,
            w: 2,
            square: false,
            form_ranges: [crate::bnb::mccormick_patch::NO_FORM_RANGE; 2],
            clip_by_aux: false,
        }];
        let lo0 = vec![0.5, 0.5, 0.0];
        let hi0 = vec![1.5, 1.5, 5.0];
        let mut lo = lo0.clone();
        let mut hi = hi0.clone();
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
        for j in 0..3 {
            assert!(lo[j] >= lo0[j] - 1e-9, "lo[{j}] widened");
            assert!(hi[j] <= hi0[j] + 1e-9, "hi[{j}] widened");
            assert!(lo[j] <= hi[j] + 1e-9, "crossed at {j}");
        }
        // The true point (1, 1, 1) must survive (w = x*y feasible).
        assert!(lo[0] <= 1.0 && hi[0] >= 1.0);
        assert!(lo[2] <= 1.0 + 1e-9 && hi[2] >= 1.0 - 1e-9);
    }

    /// #1537 D witness (exact-arithmetic audit, `probe_sp.py`, 3,125 of 200,000
    /// random rows cut a feasible point). The row's min activity is a sum of
    /// ~1e14-magnitude products; computing it in round-to-nearest and then taking
    /// `tot - mk` loses up to ~10 units, far past the `EPS * (1 + |cap|)` guard. The
    /// point below is feasible in exact rational arithmetic over the float data
    /// (all other columns at their min-activity bound, `x1 = 3415692969.048031…`,
    /// which makes the row hold with equality) yet the round-to-nearest code raised
    /// `lo[1]` to 3415692979.69 -- above `hi[1]`, so the box was declared EMPTY.
    #[test]
    fn issue_1537_linear_row_cancellation_never_cuts_a_feasible_point() {
        let mut spec = empty_spec(5);
        spec.fixed_rows = vec![FixedRow {
            cols: vec![0, 1, 2, 3, 4],
            coeffs: vec![
                0.01135996348320167,
                -0.0022948358799420505,
                -341.5045393785568,
                -0.029260775192544688,
                0.17995108280856198,
            ],
            rhs: -198764520876410.22,
        }];
        let lo0 = vec![
            132255245420.08032,
            3415688466.6468506,
            582286247020.8639,
            -305079229649.1662,
            435975525363.2826,
        ];
        let hi0 = vec![
            132255245500.33266,
            3415692969.404494,
            582286247020.8845,
            -305079229649.02423,
            435975525404.30225,
        ];
        let mut lo = lo0.clone();
        let mut hi = hi0.clone();
        // Exact x1 of the feasible point is 3415692969.048031...; this float is
        // below it, so a valid box must keep lo[1] <= it.
        let x1_feasible_floor = 3415692969.04803_f64;
        assert!(
            propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10),
            "box with an exactly feasible point declared empty (lo1={}, hi1={})",
            lo[1],
            hi[1]
        );
        assert!(
            lo[1] <= x1_feasible_floor,
            "lo[1] = {} cuts the feasible x1 = 3415692969.048031",
            lo[1]
        );
    }

    /// #1537 D witness: `reverse_div` treated a factor in `[-5e-13, 1]` as if it
    /// were `[0, 1]` (a hard-coded 1e-12 "touching zero" band), deducing `x >= 1`
    /// from `w = x*y >= 1`. The point `x = -4e12, y = -3e-13, w = x*y ~ 1.2` is
    /// feasible and was cut.
    #[test]
    fn issue_1537_reverse_division_respects_a_slightly_negative_factor() {
        let mut spec = empty_spec(3);
        spec.blf_terms = vec![BlfTerm {
            a_cols: vec![0],
            a_coeffs: vec![1.0],
            a_const: 0.0,
            b_cols: vec![1],
            b_coeffs: vec![1.0],
            b_const: 0.0,
            w: 2,
            square: false,
            form_ranges: [crate::bnb::mccormick_patch::NO_FORM_RANGE; 2],
            clip_by_aux: false,
        }];
        let (x, y) = (-4e12_f64, -3e-13_f64);
        let w = x * y; // ~1.2, inside [1, 2]
        let mut lo = vec![-1e13, -5e-13, 1.0];
        let mut hi = vec![10.0, 1.0, 2.0];
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 10));
        for (j, v) in [x, y, w].into_iter().enumerate() {
            assert!(
                lo[j] <= v && v <= hi[j],
                "feasible point coordinate {j} = {v} cut by [{}, {}]",
                lo[j],
                hi[j]
            );
        }
    }

    #[test]
    fn integer_rounding_applies() {
        let mut spec = empty_spec(1);
        spec.integrality = vec![true];
        let mut lo = vec![0.3];
        let mut hi = vec![2.7];
        assert!(propagate_spec_fixpoint(&spec, &mut lo, &mut hi, None, 5));
        assert!((lo[0] - 1.0).abs() < 1e-9 && (hi[0] - 2.0).abs() < 1e-9);
    }

    fn fixed_row(cols: &[usize], coeffs: &[f64], rhs: f64) -> FixedRow {
        FixedRow {
            cols: cols.to_vec(),
            coeffs: coeffs.to_vec(),
            rhs,
        }
    }

    /// Propagate `spec`'s own box at `tol`; the box, or `None` when "proved" empty.
    fn propagate_at(spec: &SpatialKernelSpec, tol: f64) -> Option<(Vec<f64>, Vec<f64>)> {
        let (mut lo, mut hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        propagate_spec_fixpoint_tol(spec, &mut lo, &mut hi, None, 20, None, tol).then_some((lo, hi))
    }

    fn holds(p: &[f64], lo: &[f64], hi: &[f64]) -> bool {
        (0..p.len()).all(|j| lo[j] <= p[j] && p[j] <= hi[j])
    }

    /// #2826: a miss of 5e-9 in one row, carried through a row with a coefficient of
    /// 100, is a crossing of 5e-7. Propagation deduced it from the exact rows and
    /// called the box empty, though `(5e-9, 5e-7)` holds every row to 5e-9.
    #[test]
    fn row_miss_within_tolerance_is_not_amplified_into_emptiness_2826() {
        let mut spec = empty_spec(2);
        spec.fixed_rows = vec![
            fixed_row(&[0], &[1.0], 0.0),            // x0 <= 0
            fixed_row(&[0, 1], &[-100.0, 1.0], 0.0), // x1 <= 100 x0
            fixed_row(&[1], &[-1.0], -5e-7),         // x1 >= 5e-7
        ];
        assert!(propagate_at(&spec, 0.0).is_none(), "the defect");
        let (lo, hi) = propagate_at(&spec, FARKAS_ROBUST_TOL).expect("not empty");
        assert!(holds(&[5e-9, 5e-7], &lo, &hi), "{lo:?} {hi:?}");
        // The relaxation is the tolerance times the coefficients, no more.
        assert!(hi[0] <= 2e-8 && hi[1] <= 2e-6, "{hi:?}");
        // A box empty beyond the tolerance is still proved empty.
        spec.fixed_rows[2].rhs = -1e-3;
        assert!(propagate_at(&spec, FARKAS_ROBUST_TOL).is_none());
    }

    /// #2826, the reverse step of a product: `w` misses `x0 * x1` by 5e-9 and the
    /// divisor is 0.01, so the exact step moved `x0` by 5e-7.
    #[test]
    fn product_miss_within_tolerance_is_not_amplified_into_emptiness_2826() {
        let mut spec = empty_spec(3);
        spec.global_lo = vec![5e-7, 0.01, 0.0];
        spec.global_hi = vec![1.0, 1.0, 0.0];
        spec.terms = vec![EnvTerm::Bilinear { i: 0, j: 1, w: 2 }];
        assert!(propagate_at(&spec, 0.0).is_none(), "the defect");
        let (lo, hi) = propagate_at(&spec, FARKAS_ROBUST_TOL).expect("not empty");
        assert!(holds(&[5e-7, 0.01, 0.0], &lo, &hi), "{lo:?} {hi:?}");
        spec.global_lo[0] = 1e-3;
        assert!(propagate_at(&spec, FARKAS_ROBUST_TOL).is_none());
    }

    /// #2826, feasible-point sampling (CLAUDE.md section 5): random specs of rows,
    /// products, squares, powers, roots and absolute values (all but the
    /// `AffinePow` and univariate atoms, whose reverse step has its own sampling test,
    /// `uni_preimage_keeps_every_argument_2893`), with a point that holds each to 0.9 of the
    /// tolerance and a box with edges at or near the point. The point must stay in the
    /// box. With exact deductions (`tol = 0`) it is lost on many of the same specs,
    /// so the sampling does exercise the defect.
    #[test]
    fn propagation_keeps_every_point_feasible_to_tolerance_2826() {
        use crate::bnb::spatial_kernel::attach_form_row_ranges;
        let mut state = 0x2826_u64;
        let mut rnd = move || {
            // splitmix64
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        const N: usize = 5;
        let (mut kept, mut lost_exact, mut empty_exact) = (0usize, 0usize, 0usize);
        for _ in 0..3000 {
            // Values from 1e-6 to 1, either sign: small divisors amplify.
            let mut p: Vec<f64> = (0..N)
                .map(|_| 10f64.powf(-6.0 * rnd()) * if rnd() < 0.5 { -1.0 } else { 1.0 })
                .collect();
            let mut terms = vec![];
            let mut blf_terms = vec![];
            for _ in 0..4 {
                let w = p.len();
                let i = (rnd() * N as f64) as usize;
                let j = (rnd() * N as f64) as usize;
                let (coeff, cst) = (2.0 * rnd() - 1.0, 2.0 * rnd() - 1.0);
                let arg = coeff * p[i] + cst;
                let b_arg = p[i] - p[j];
                let value = match (rnd() * 7.0) as usize {
                    0 => {
                        terms.push(EnvTerm::Bilinear { i, j, w });
                        p[i] * p[j]
                    }
                    1 => {
                        let n = 2 + (rnd() * 3.0) as i32;
                        terms.push(EnvTerm::Monomial {
                            i,
                            s: w,
                            p: n,
                            hold_big: false,
                        });
                        p[i].powi(n)
                    }
                    2 => {
                        terms.push(EnvTerm::AffineSquare {
                            j: i,
                            w,
                            coeff,
                            cst,
                        });
                        arg * arg
                    }
                    3 if arg >= 0.0 => {
                        terms.push(EnvTerm::Sqrt {
                            x: i,
                            w,
                            coeff,
                            cst,
                        });
                        arg.sqrt()
                    }
                    4 => {
                        terms.push(EnvTerm::AffineAbs {
                            x: i,
                            w,
                            coeff,
                            cst,
                        });
                        arg.abs()
                    }
                    k => {
                        // `(x_i - x_j)^2`, or `(x_i - x_j) * (coeff x_i + cst)`.
                        let square = k == 5 && i != j;
                        if i == j {
                            terms.push(EnvTerm::Bilinear { i, j, w });
                            p[i] * p[i]
                        } else {
                            blf_terms.push(BlfTerm {
                                a_cols: vec![i, j],
                                a_coeffs: vec![1.0, -1.0],
                                a_const: 0.0,
                                b_cols: if square { vec![i, j] } else { vec![i] },
                                b_coeffs: if square { vec![1.0, -1.0] } else { vec![coeff] },
                                b_const: if square { 0.0 } else { cst },
                                w,
                                square,
                                form_ranges: [NO_FORM_RANGE; 2],
                                clip_by_aux: false,
                            });
                            b_arg * if square { b_arg } else { arg }
                        }
                    }
                };
                p.push(value + 0.9 * FARKAS_ROBUST_TOL * (2.0 * rnd() - 1.0));
            }
            let n = p.len();
            let mut spec = empty_spec(n);
            spec.terms = terms;
            spec.blf_terms = blf_terms;
            for _ in 0..6 {
                let i = (rnd() * n as f64) as usize;
                let j = (i + 1 + (rnd() * (n - 1) as f64) as usize) % n;
                // Half the rows are orderings, which `attach_form_row_ranges` reads.
                let sign = if rnd() < 0.5 { 1.0 } else { -1.0 };
                let (ci, cj) = if rnd() < 0.5 {
                    (sign, -sign)
                } else {
                    (sign * 10f64.powf(2.0 * rnd()), 2.0 * rnd() - 1.0)
                };
                let rhs = ci * p[i] + cj * p[j] - 0.9 * FARKAS_ROBUST_TOL * rnd();
                spec.fixed_rows.push(fixed_row(&[i, j], &[ci, cj], rhs));
            }
            for (j, &v) in p.iter().enumerate() {
                let mut edge = || {
                    if rnd() < 0.5 {
                        0.0
                    } else {
                        10f64.powf(-9.0 * rnd())
                    }
                };
                spec.global_lo[j] = v - edge();
                spec.global_hi[j] = v + edge();
            }
            // Attached at the crate's row tolerance, so meaningful for the robust arm
            // only while the switch is on (it is, unless the test run opts out).
            if propagation_robust_enabled() {
                attach_form_row_ranges(&mut spec);
            }
            let (lo, hi) = propagate_at(&spec, FARKAS_ROBUST_TOL).expect("a point is in the box");
            assert!(holds(&p, &lo, &hi), "{p:?} left {lo:?} {hi:?} on {spec:?}");
            kept += 1;
            match propagate_at(&spec, 0.0) {
                None => empty_exact += 1,
                Some((lo, hi)) if !holds(&p, &lo, &hi) => lost_exact += 1,
                Some(_) => {}
            }
        }
        assert_eq!(kept, 3000);
        assert!(
            empty_exact > 0 && lost_exact > 0,
            "the sampling never hit the defect: {empty_exact} emptied, {lost_exact} cut"
        );
        println!("kept {kept}; exact deductions emptied {empty_exact}, cut {lost_exact}");
    }

    /// Every atom [`uni_preimage`] inverts, with an argument range it is monotone on.
    fn monotone_atoms() -> Vec<(Univariate, f64, f64)> {
        let signed = |p| Univariate::SignedPower(SignedPower::new(p).unwrap());
        vec![
            (Univariate::Sqrt, 0.0, 50.0),
            (Univariate::Exp, -20.0, 20.0),
            (Univariate::Expm1, -20.0, 20.0),
            (Univariate::ScaledExp(-3.5), -10.0, 10.0),
            (Univariate::ScaledExp(2e-3), -10.0, 10.0),
            (Univariate::Log, 1e-6, 1e4),
            (Univariate::Log10, 1e-6, 1e4),
            (Univariate::Log2, 1e-6, 1e4),
            (Univariate::Tanh, -25.0, 25.0),
            (Univariate::Pow(-1.0), 1e-3, 1e3),
            (Univariate::Pow(-1.0), -1e3, -1e-3),
            (Univariate::Pow(-2.0), -1e2, -1e-2),
            (Univariate::Pow(2.0), -1e3, 0.0),
            (Univariate::Pow(2.0), 0.0, 1e3),
            (Univariate::Pow(3.0), -1e2, 1e2),
            (Univariate::Pow(0.6), 0.0, 1e3),
            (Univariate::Pow(-1.7), 1e-2, 1e2),
            (Univariate::Elementary(Elementary::NormCdf), -37.0, 5.0),
            (Univariate::Elementary(Elementary::LogNormCdf), -1e3, 9.0),
            (signed(1.852), -1e2, 1e2),
            (signed(0.4), -1e2, 1e2),
        ]
    }

    /// #2893 feasible-point sampling (CLAUDE.md section 5): the preimage of a range of
    /// `w` holding `f(t)` holds `t`, also when `f(t)` is an end of the range (where any
    /// inward rounding shows), and it is not vacuous.
    #[test]
    fn uni_preimage_keeps_every_argument_2893() {
        let mut state = 0x2893_u64;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut checked, mut finite) = (0usize, 0usize);
        for (atom, a, b) in monotone_atoms() {
            for k in 0..4000 {
                let t = a + (b - a) * unit();
                let y = atom.f(t);
                assert!(y.is_finite());
                let d = unit() * (1.0 + y.abs());
                let (w_lo, w_hi) = match k % 3 {
                    0 => (y, y + d),
                    1 => (y - d, y),
                    _ => (y, y),
                };
                let (l, h) = uni_preimage(atom, w_lo, w_hi, a, b);
                assert!(
                    l <= t && t <= h,
                    "{atom:?} t={t:e} w=[{w_lo:e},{w_hi:e}] -> [{l:e},{h:e}]"
                );
                checked += 1;
                finite += usize::from(l.is_finite() || h.is_finite());
            }
        }
        assert_eq!(checked, 21 * 4000);
        assert!(finite > checked * 9 / 10, "vacuous: {finite}/{checked}");
    }

    /// #2942: a box around the pole is dropped only if no `t` in it has a power in the range
    /// of `w`, and one that a finite range keeps `t` off is dropped.
    #[test]
    fn a_box_around_a_pole_is_dropped_only_when_empty_2942() {
        let (mut empty, mut held) = (0usize, 0usize);
        for p in [-1.0, -2.0, -3.0, -4.0] {
            let atom = Univariate::Pow(p);
            for t in [(-1e-9, 1e-9), (-1.8, 4.0), (-1e3, 0.3), (-0.01, 50.0)] {
                for w in [
                    (-0.2, 0.7),
                    (0.1, 5.0),
                    (-3.0, -0.5),
                    (-1e4, 1e4),
                    (2.0, 2.0),
                ] {
                    // Even steps, and the ends of the range themselves.
                    let mut points: Vec<f64> = (0..=2000)
                        .map(|k| t.0 + (t.1 - t.0) * k as f64 / 2000.0)
                        .collect();
                    for y in [w.0, w.1] {
                        let end = f64::powf(f64::abs(y), 1.0 / p);
                        points.extend([end, -end]);
                    }
                    let some = points.into_iter().any(|x| {
                        let v = atom.f(x);
                        t.0 <= x && x <= t.1 && v.is_finite() && w.0 <= v && v <= w.1
                    });
                    let dropped = pole_out_of_range(atom, w, t);
                    assert!(!(some && dropped), "{atom:?} {t:?} {w:?}");
                    empty += usize::from(dropped);
                    held += usize::from(some);
                }
            }
        }
        assert!(empty >= 16 && held >= 16, "{empty} {held}");
        let out = |p, w, t| pole_out_of_range(Univariate::Pow(p), w, t);
        assert!(out(-1.0, (-0.2, 0.7), (-1e-9, 1e-9)));
        assert!(!out(-1.0, (-0.2, 0.7), (-1.8, 4.0)));
        // One side of the pole, or no pole.
        assert!(!out(-1.0, (-0.2, 0.7), (0.0, 1e-9)));
        assert!(!out(2.0, (-0.2, -0.1), (-1.0, 1.0)));
    }

    /// #2893: no deduction where the atom is not monotone or the range says nothing.
    #[test]
    fn uni_preimage_abstains_2893() {
        let open = (f64::NEG_INFINITY, f64::INFINITY);
        assert_eq!(uni_preimage(Univariate::Sin, 0.0, 0.5, 0.0, 6.0), open);
        assert_eq!(
            uni_preimage(Univariate::Pow(-1.0), 0.5, 2.0, -1.0, 1.0),
            open
        );
        assert_eq!(
            uni_preimage(Univariate::Pow(2.0), 1.0, 4.0, -9.0, 9.0),
            open
        );
        assert_eq!(
            uni_preimage(Univariate::Exp, -1.0, f64::INFINITY, -5.0, 5.0),
            open
        );
        assert_eq!(uni_preimage(Univariate::Tanh, -1.0, 1.0, -50.0, 50.0), open);
    }

    /// Where `w` says nothing, the argument is still held to the function's domain.
    #[test]
    fn an_argument_is_held_to_the_domain() {
        use crate::bnb::elementary::Elementary::{Atanh, Log1p};
        let inf = f64::INFINITY;
        for (atom, want) in [
            (Univariate::Log, (0.0, inf)),
            (Univariate::Sqrt, (0.0, inf)),
            (Univariate::XLogX, (0.0, inf)),
            (Univariate::Pow(-0.5), (0.0, inf)),
            (Univariate::Pow(-1.0), (-inf, inf)),
            (Univariate::Elementary(Log1p), (-1.0, inf)),
            (Univariate::Elementary(Atanh), (-1.0, 1.0)),
        ] {
            assert_eq!(uni_preimage(atom, -inf, inf, -9.0, 9.0), want, "{atom:?}");
        }
        let held = |hi: f64| {
            let (mut lo, mut hi) = (vec![-5.0, -50.0], vec![hi, 50.0]);
            let log = Univariate::Log;
            reverse_univariate(&[0], &[2.0], 0.0, 1, log, 1e-8, &mut lo, &mut hi).map(|_| lo[0])
        };
        assert!((-1e-8..=0.0).contains(&held(5.0).unwrap()));
        assert_eq!(held(-1.0), None);
    }

    /// #2893: a cap on `w = exp(2 x0)` reaches `x0`, through the form's coefficient.
    #[test]
    fn reverse_univariate_reaches_the_argument_2893() {
        let (mut lo, mut hi) = (vec![-5.0, 1.0], vec![5.0, 4.0]);
        reverse_univariate(
            &[0],
            &[2.0],
            0.0,
            1,
            Univariate::Exp,
            1e-8,
            &mut lo,
            &mut hi,
        )
        .expect("not empty");
        assert!((lo[0] - 0.0).abs() < 1e-7 && lo[0] <= 0.0);
        assert!((hi[0] - 2f64.ln()).abs() < 1e-7 && hi[0] >= 2f64.ln());
        // A range of `w` the box of `x0` cannot reach is an empty box.
        let (mut lo, mut hi) = (vec![3.0, 1.0], vec![5.0, 4.0]);
        assert!(reverse_univariate(
            &[0],
            &[2.0],
            0.0,
            1,
            Univariate::Exp,
            1e-8,
            &mut lo,
            &mut hi
        )
        .is_none());
    }
}
