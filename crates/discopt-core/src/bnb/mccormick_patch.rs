//! Closed-form McCormick envelope patching for the native spatial B&B node kernel
//! (issue #764, C1 build-order item 1).
//!
//! Across a spatial-B&B tree the lifted-relaxation LP *structure* is identical for
//! every node box — only the McCormick envelope rows and the auxiliary-variable
//! bounds depend on the box. The Python `incremental_mccormick.py` engine exploits
//! this: build the structure once, then per node recompute only the box-dependent
//! rows in closed form (~0.1 ms) instead of re-walking the expression DAG. This
//! module is the Rust port of that closed-form math, so the per-node envelope patch
//! can run inside the native node loop with no Python boundary crossing.
//!
//! Current coverage — the term families the Python `_patch` dispatches on, plus the
//! univariate `sqrt` atom `tanksize` needs:
//!
//!   * bilinear products `w = x_i * x_j` (`_bilinear_rows`, 4 McCormick rows);
//!   * integer powers `s = x_i^p` on a sign-definite box (`_monomial_rows`, the
//!     secant + tangents at `li`, the box midpoint, and `ui` — 4 rows; `p = 2` is
//!     the plain square);
//!   * affine squares `w = (a*x_j + c)^2` (`_affine_square_rows`, 4 rows);
//!   * univariate `sqrt` (`_emit_1d`, secant + 3 tangents; the concave case).
//!
//! Subsequent increments extend the univariate path to general fractional-power /
//! log / exp atoms and to trilinear products.
//!
//! CRITICAL — bound-neutrality: the formulas here mirror the functions
//! `IncrementalMcCormickLP._patch` calls (`_bilinear_rows`, `_monomial_rows`,
//! `_affine_square_rows` and their aux-bound helpers) *byte-for-byte*, so the ported
//! patcher reproduces the trusted cold build row-for-row. In particular the square
//! path is the **4-row** monomial form (with the box-midpoint tangent that the
//! uniform engine's `_emit_1d` emits), NOT the textbook 3-row square envelope — the
//! cold build uses the tighter midpoint-tangent hull, so a 3-row port would produce
//! a weaker bound and fail the neutrality gate. The `#[cfg(test)]` fixtures below
//! pin exact numeric equality against the Python reference.
//!
//! Row convention: every row is an inequality `sum(coeffs[k] * x[cols[k]]) <= rhs`,
//! i.e. the `A x <= b` form the LP solver consumes.
//!
//! OUTWARD ROUNDING (issue #956) — the invariant every generator here must hold is
//!
//! > for every `x` in the box, the point `(x, f(x))` satisfies every emitted row
//! > and lies inside the auxiliary column's own bounds.
//!
//! In exact arithmetic the closed forms below hold it by construction. In f64 they
//! do not: an envelope rhs is a *cancelling* combination of box-endpoint quantities
//! (`slope*x0 - f(x0)`), and the auxiliary bound is an independent rounding of the
//! same quantity, so at the box corner the two disagree by ~1 ulp of the row's
//! magnitude. That is an absolute residual no LP feasibility tolerance absorbs once
//! the magnitude is large. Measured worst violations of an *exactly feasible* point,
//! by a random sweep over these generators: `1.3e-1` (affine square), `2.0e-3`
//! (affine-form product), `1.2e-4` (square), `9.5e-7` (bilinear), `6.4e1` (cubic) —
//! and a cubic lift needs a box of only `~5e3` to cut its own graph by `6.1e-5`. The
//! node LP then has no feasible point at all and the simplex returns `Numerical` —
//! 49 % of `nvs20`'s node LPs, and over half of `ex1252`'s under the #707 reform
//! flags.
//!
//! So every rhs is relaxed **outward** by an ulp-scaled guard computed from the
//! magnitudes of the terms that formed it, and every auxiliary bound is widened
//! outward by the matching guard. A flat epsilon cannot do this job — the
//! magnitudes here span `1e-12` to `1e18`. This mirrors what `spatial_propagate`'s
//! header already documents for every bound it writes; the row generators simply
//! never had the equivalent.
//!
//! Direction matters for soundness: the guard only ever *loosens* the relaxation
//! (a larger rhs admits more points, a wider aux box admits more points), so it can
//! never cut a feasible point and never produce a bound above the true optimum. Its
//! cost is `~3.6e-15` relative on every bound — below every tolerance the solver
//! reasons with (abs `1e-6`, rel `1e-4`, integrality `1e-5`).

use crate::bnb::elementary::Elementary;
use crate::operator::OperatorId;
use crate::presolve::fbbt;
use crate::signed_power::SignedPower;

/// A single envelope inequality `sum(coeffs[k] * x[cols[k]]) <= rhs`.
///
/// Bilinear rows touch 3 columns `(x_i, x_j, w)`; monomial/affine-square rows touch
/// 2 `(x_i, s)`. Fixed small inline storage keeps the hot per-node patch
/// allocation-free.
#[derive(Clone, Copy, Debug)]
pub struct EnvRow {
    /// Column indices touched by this row (first `nnz` entries are meaningful).
    pub cols: [usize; 3],
    /// Row coefficients aligned with `cols` (first `nnz` entries are meaningful).
    pub coeffs: [f64; 3],
    /// Number of used entries in `cols`/`coeffs` (2 for 1-D terms, 3 for bilinear).
    pub nnz: usize,
    /// Right-hand side `b` of the inequality `sum(coeffs*x) <= rhs`.
    pub rhs: f64,
}

impl EnvRow {
    /// Evaluate `sum(coeffs*x) - rhs` (the row slack; `<= 0` iff satisfied).
    pub fn residual(&self, x: &[f64]) -> f64 {
        let mut s = -self.rhs;
        for k in 0..self.nnz {
            s += self.coeffs[k] * x[self.cols[k]];
        }
        s
    }
}

/// The LP layer's infinity sentinel (`lp/simplex/primal.rs::INF`). A bound at or
/// beyond it means "unbounded", not "this large" — it must never scale a guard
/// (`1e20 * ULP_GUARD` would be a `3.6e5` relaxation, not a rounding repair).
const INF_SENTINEL: f64 = 1e20;

/// Size of the outward-rounding guard, in `f64::EPSILON` units of the row's term
/// magnitude (issue #956).
///
/// Sized from measurement, not taste: sweeping all four generators over ten orders
/// of magnitude, the worst violation of an exactly feasible point `(x, f(x))` was
/// **1.9 ulp** of the row's term magnitude. 16 ulp is that worst case with an ~8x
/// margin. The price is a `3.6e-15` relative loosening of every envelope.
const ULP_GUARD: f64 = 16.0 * f64::EPSILON;

/// Whether the outward rounding is applied (issue #956).
///
/// **Default ON since 2026-08-09**, graduated on the §5 panel; `=0` is the
/// opt-out and restores the legacy generators bit-for-bit.
///
/// It shipped default-OFF first, on a measurement that read as "cert-clean but
/// harmful" (6/6 decisive instances regressing in 3/3 interleaved replicates, and
/// an `ex1252`-under-#707-reform undecided fraction going 55.3 % -> 81.7 %). Both
/// halves of that were re-measured after the T3′ fix and neither survives:
///
/// * The regression signal was **noise**. The same harness, run with two builds
///   that execute *identical* code, produces win/loss splits up to 5/7 and bound
///   spreads of 0.1–0.7 % at `time_limit=20`. Re-run now: 3 identical, 1 win, 2
///   unresolved, 2 "regressions" at 2/3 — all inside that floor. Corpus-wide, ON
///   vs OFF over 119 instances is cert-clean (0 false bounds, 0 false objectives,
///   0 false infeasibles) and the one certification difference does not reproduce
///   in 6/6 replicates.
/// * The undecided-fraction evidence is **no longer measurable**: `ex1252` under
///   the reform flags does not route through the native kernel any more, and
///   across the 21 corpus instances that do, `n_undecided` is **0 in both arms**.
///
/// What remains is a demonstrated soundness defect — the unguarded generators cut
/// the exactly-feasible point `(x, f(x))` out of their own envelope, which is a
/// route to a false bound — repaired at a cost that is not measurable above noise.
/// CLAUDE.md §1 decides that case: correctness first. Read once.
pub(crate) fn outward_rounding_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DISCOPT_ENVELOPE_OUTWARD_ROUND")
            .ok()
            .map(|v| !matches!(v.trim(), "0" | "false" | "False"))
            .unwrap_or(true)
    })
}

/// Magnitude of a quantity for guard sizing; non-finite contributes **zero**.
///
/// Note this does NOT clamp at [`INF_SENTINEL`]. A *derived* value may legitimately
/// exceed it — `x^3` over a box reaching `9e6` encloses `7.3e20`, whose ulp is
/// `1.3e5` — and zeroing it left exactly that value unguarded, which is the defect
/// #956 is about. The sentinel means "this BOX is unbounded", so it is tested on the
/// box endpoints only, by [`box_finite`]. Matches `outward_rounding.bounded_mag`.
#[inline]
pub fn bounded_mag(v: f64) -> f64 {
    if v.is_finite() {
        v.abs()
    } else {
        0.0
    }
}

/// Whether a BOX endpoint is a real bound rather than the infinity sentinel.
///
/// On an unbounded box a *relative* guard has no meaning and scaling by `1e20` (or
/// by an `f` image of it) would swamp the relaxation, so the guard there degrades
/// to its absolute floor — exactly the pre-#956 behaviour, never a regression.
#[inline]
fn box_finite(v: f64) -> bool {
    v.is_finite() && v.abs() < INF_SENTINEL
}

/// The least value of `c * x` over `[lo, hi]`, minus infinity where the side it is at is open.
///
/// The sentinel is no number: `1e-6 * 1e20` is an ordinary 1e14. As the end of a row's activity
/// that capped the slack, and `min x` with `x^4 >= 5` was cut off at -1e14 and proved optimal
/// there.
#[inline]
pub fn least_term(c: f64, lo: f64, hi: f64) -> f64 {
    let end = if c > 0.0 { lo } else { hi };
    if box_finite(end) {
        c * end
    } else {
        f64::NEG_INFINITY
    }
}

/// The outward slack for a row rhs / bound whose terms have total magnitude
/// `mag_sum` (issue #956). Always `>= 0`, so adding it to a `<=` rhs (or to the
/// high side of a bound, negated on the low side) can only ever *relax*.
///
/// `max(1.0)` floors the guard at [`ULP_GUARD`] absolute so a row whose magnitudes
/// are all sub-unit still gets its own last-bit repaired.
#[inline]
pub fn outward_slack(mag_sum: f64) -> f64 {
    if !outward_rounding_enabled() {
        return 0.0;
    }
    ULP_GUARD * mag_sum.max(1.0)
}

/// `rhs` loosened by `slack` — returning `rhs` UNTOUCHED when `slack` is zero.
///
/// The guard-off path must be *byte*-identical, not merely value-identical, and a
/// plain `rhs + 0.0` is not: `-0.0 + 0.0` is `+0.0`, so the no-op add clears the
/// sign bit of every negative-zero rhs. The LP cannot see that (`-0.0 == 0.0`), but
/// `relaxation_fingerprint` hashes the matrix bytes and the claim baseline gates on
/// that hash — with `DISCOPT_ENVELOPE_OUTWARD_ROUND=0` the add alone moved 34 of 66
/// corpus instances' fingerprints. Matches `outward_rounding.relaxed_rhs` in Python.
#[inline]
pub fn relaxed_rhs(rhs: f64, slack: f64) -> f64 {
    if slack == 0.0 {
        rhs
    } else {
        rhs + slack
    }
}

/// Widen `[lo, hi]` outward (issue #956), each end sized by ITS OWN magnitude, so
/// a value the box maps to can never fall outside its own auxiliary bounds by a
/// rounding.
///
/// Sizing both ends by the interval's larger end makes the guard on the small end
/// wildly coarse: the aux enclosure of `x^5` over `[-18.3, -0.64]` is
/// `[-2.06e6, -0.106]`, where a guard scaled by `2.06e6` moves the upper end by
/// `7.3e-9` — a `7e-8` RELATIVE widening of a quantity only wrong by an ulp of its
/// own size. Per-end sizing is both tighter and the correct model of where the
/// rounding happened. Matches `outward_rounding.widen` in Python.
#[inline]
fn widen(lo: f64, hi: f64) -> (f64, f64) {
    (
        relaxed_rhs(lo, -outward_slack(bounded_mag(lo))),
        relaxed_rhs(hi, outward_slack(bounded_mag(hi))),
    )
}

/// Outward slack for a 1-D envelope row of `w = f(t)`, `t = form + cst` (#956).
///
/// `dfdt` is the row's slope in `t` (a tangent's `f'(t0)`, or the secant slope);
/// `[t_lo, t_hi]` is the box in `t`-space and `f_lo`/`f_hi` are `f` at its
/// endpoints. Every atom relaxed this way is monotone or convex over the box, so
/// `max(|f_lo|, |f_hi|)` bounds `|w|` — the midpoint tangent included.
///
/// MUST stay term-for-term identical to `outward_rounding.envelope_1d_slack` in
/// Python: the cold build, the incremental patch and this kernel have to emit the
/// same guarded row, and `IncrementalMcCormickLP._validate` compares rhs values
/// rounded to 6 decimals ABSOLUTELY, which a divergent guard would break on any
/// large-magnitude row. Computed in `t`-space (not the base variable's) because
/// that is where the cancellation happens and where all three share intermediates.
#[inline]
fn envelope_1d_slack(
    dfdt: f64,
    t_lo: f64,
    t_hi: f64,
    f_lo: f64,
    f_hi: f64,
    cst: f64,
    rhs: f64,
) -> f64 {
    if !(box_finite(t_lo) && box_finite(t_hi)) {
        return outward_slack(0.0); // unbounded box: absolute floor only
    }
    let d = bounded_mag(dfdt);
    let tmag = bounded_mag(t_lo).max(bounded_mag(t_hi));
    let fmag = bounded_mag(f_lo).max(bounded_mag(f_hi));
    outward_slack(d * tmag + d * bounded_mag(cst) + fmag + bounded_mag(rhs))
}

/// Outward slack for a McCormick row of `w = A*B` over the two forms' enclosures
/// (#956). `coef_a`/`coef_b` are the row's multipliers on `A`/`B`; the forms'
/// constants are folded into `rhs` by the emitters, so they are added back here.
///
/// MUST stay identical to `outward_rounding.envelope_product_slack` in Python —
/// see [`envelope_1d_slack`] for why.
#[allow(clippy::too_many_arguments)]
#[inline]
fn envelope_product_slack(
    coef_a: f64,
    coef_b: f64,
    a_lo: f64,
    a_hi: f64,
    b_lo: f64,
    b_hi: f64,
    a_const: f64,
    b_const: f64,
    rhs: f64,
) -> f64 {
    outward_slack(envelope_product_mag(
        coef_a, coef_b, a_lo, a_hi, b_lo, b_hi, a_const, b_const, rhs,
    ))
}

/// The term magnitude [`envelope_product_slack`] sizes its guard from; `0.0` on an
/// unbounded form enclosure (the guard then degrades to its absolute floor).
#[allow(clippy::too_many_arguments)]
#[inline]
fn envelope_product_mag(
    coef_a: f64,
    coef_b: f64,
    a_lo: f64,
    a_hi: f64,
    b_lo: f64,
    b_hi: f64,
    a_const: f64,
    b_const: f64,
    rhs: f64,
) -> f64 {
    if !(box_finite(a_lo) && box_finite(a_hi) && box_finite(b_lo) && box_finite(b_hi)) {
        return 0.0; // unbounded form enclosure: absolute floor only
    }
    let (ca, cb) = (bounded_mag(coef_a), bounded_mag(coef_b));
    let amag = bounded_mag(a_lo).max(bounded_mag(a_hi));
    let bmag = bounded_mag(b_lo).max(bounded_mag(b_hi));
    let wmag = bounded_mag(a_lo * b_lo)
        .max(bounded_mag(a_lo * b_hi))
        .max(bounded_mag(a_hi * b_lo))
        .max(bounded_mag(a_hi * b_hi));
    ca * amag
        + ca * bounded_mag(a_const)
        + cb * bmag
        + cb * bounded_mag(b_const)
        + wmag
        + bounded_mag(rhs)
}

/// The 4 McCormick inequalities for `w = x_i * x_j` over `[li,ui] x [lj,uj]`.
///
/// Mirrors `incremental_mccormick._bilinear_rows`, each tuple
/// `(coeff_on_i, coeff_on_j, coeff_on_w, rhs)` of a `... <= rhs` row:
/// ```text
///   ( lj,  li, -1, li*lj)   # w >= lj*xi + li*xj - li*lj
///   ( uj,  ui, -1, ui*uj)   # w >= uj*xi + ui*xj - ui*uj
///   (-uj, -li,  1, -li*uj)  # w <= uj*xi + li*xj - li*uj
///   (-lj, -ui,  1, -ui*lj)  # w <= lj*xi + ui*xj - ui*lj
/// ```
#[inline]
pub fn bilinear_rows(
    i: usize,
    j: usize,
    w: usize,
    li: f64,
    ui: f64,
    lj: f64,
    uj: f64,
) -> [EnvRow; 4] {
    // #956: the point (x_i, x_j, x_i*x_j) must satisfy every row it is on. `coef_a`
    // / `coef_b` are the row's multipliers on the two factors, which is what sizes
    // the guard — the same shape `_emit_mccormick` and `_bilinear_rows` use.
    let row = |ci: f64, cj: f64, cw: f64, rhs: f64, ca: f64, cb: f64| EnvRow {
        cols: [i, j, w],
        coeffs: [ci, cj, cw],
        nnz: 3,
        rhs: rhs + envelope_product_slack(ca, cb, li, ui, lj, uj, 0.0, 0.0, rhs),
    };
    [
        row(lj, li, -1.0, li * lj, lj, li),
        row(uj, ui, -1.0, ui * uj, uj, ui),
        row(-uj, -li, 1.0, -li * uj, uj, li),
        row(-lj, -ui, 1.0, -ui * lj, lj, ui),
    ]
}

/// #2421: tangent point of the line through `(endpoint, endpoint^p)` touching
/// `t^p`, odd `p >= 3` -- a port of `uniform_relax._odd_power_tangent_point`,
/// branch for branch (`t ** p` is `powf`, as CPython's float power is C `pow`).
///
/// `None` ONLY when the tangency is certified beyond the box (the secant is then
/// the exact facet). Otherwise the bisection's bracket end on `h(0)`'s side, the
/// one nearer 0: a smaller slope keeps either facet on its valid side, so the
/// rounding only loosens it; `0.0` when `endpoint^p` underflows.
pub fn odd_power_tangent_point(p: i32, endpoint: f64, lo: f64, hi: f64) -> Option<f64> {
    let pf = p as f64;
    let h = |t: f64| (pf - 1.0) * t.powf(pf) - pf * endpoint * t.powf(pf - 1.0) + endpoint.powf(pf);
    let h0 = endpoint.powf(pf);
    if h0 == 0.0 {
        return Some(0.0);
    }
    let mut far = if endpoint < 0.0 { hi } else { lo };
    let h_far = h(far);
    if h_far == 0.0 {
        return Some(far);
    }
    if (h_far > 0.0) == (h0 > 0.0) {
        return None;
    }
    if endpoint.abs() < far.abs() {
        let h_mid = h(-endpoint);
        if h_mid == 0.0 {
            return Some(-endpoint);
        }
        if (h_mid > 0.0) != (h0 > 0.0) {
            far = -endpoint;
        }
    }
    let mut near = 0.0f64;
    for _ in 0..200 {
        let m = 0.5 * (near + far);
        if m == near || m == far {
            break;
        }
        let hm = h(m);
        if hm == 0.0 {
            return Some(m);
        }
        if (hm > 0.0) == (h0 > 0.0) {
            near = m;
        } else {
            far = m;
        }
    }
    Some(near)
}

/// #2421: the two facets of `uniform_relax._emit_odd_power_hull` for `w = t^p`,
/// odd `p >= 3`, over a sign-straddling `[t_lo, t_hi]` (`t_lo < 0 < t_hi`): the
/// underestimator from `(t_lo, t_lo^p)` and the overestimator from `(t_hi, t_hi^p)`
/// (Liberti & Pantelides 2003). Each is `(k, cw, rhs)` for the row
/// `cw*w + k*(t - cst) <= rhs` over a base `t = cst + form`, rhs guarded outward as
/// the cold build's `_line`. `None` off that case (the caller falls back).
pub fn odd_power_hull_facets(
    p: i32,
    t_lo: f64,
    t_hi: f64,
    cst: f64,
) -> Option<[(f64, f64, f64); 2]> {
    if p < 3 || p % 2 == 0 || !(t_lo < 0.0 && 0.0 < t_hi) || !(py_finite(t_lo) && py_finite(t_hi)) {
        return None;
    }
    let pf = p as f64;
    let (flo, fhi) = (t_lo.powf(pf), t_hi.powf(pf));
    let secant = (fhi - flo) / (t_hi - t_lo);
    let slope = |tp: Option<f64>| match tp {
        Some(t) => pf * t.powf(pf - 1.0),
        None => secant,
    };
    // `_line(m, t0, ft0, under)`: sign = -1 under, +1 over;
    // row `sign*w - sign*m*form <= sign*(ft0 - m*t0 + m*cst)`.
    let line = |m: f64, t0: f64, ft0: f64, sign: f64| {
        let rhs = sign * (ft0 - m * t0 + m * cst);
        (
            -sign * m,
            sign,
            relaxed_rhs(rhs, envelope_1d_slack(m, t_lo, t_hi, flo, fhi, cst, rhs)),
        )
    };
    let m_u = slope(odd_power_tangent_point(p, t_lo, t_lo, t_hi));
    let m_o = slope(odd_power_tangent_point(p, t_hi, t_lo, t_hi));
    Some([line(m_u, t_lo, flo, -1.0), line(m_o, t_hi, fhi, 1.0)])
}

/// The 4 envelope rows for `s = x_i^p` over `[li,ui]`
/// (secant + tangents at `li`, the box midpoint, and `ui`). Mirrors
/// `incremental_mccormick._monomial_rows`; `p = 2` is the plain square.
///
/// On a sign-definite box `x^p` is monotone and single-convexity: convex when `p`
/// is even or `li >= 0`; concave when `p` is odd and `ui <= 0`. Convex → the three
/// tangents underestimate and the secant overestimates; concave → the roles flip.
/// Matches the uniform engine's `_emit_1d` (3-tangent hull incl. the midpoint) so
/// the patch reproduces the cold build row-for-row.
///
/// Each row is `(coeff_on_x, coeff_on_s, rhs)`, columns `(i, s)`.
#[inline]
pub fn monomial_rows(i: usize, s: usize, li: f64, ui: f64, p: i32) -> [EnvRow; 4] {
    let mid = 0.5 * (li + ui);
    let fl = li.powi(p);
    let fm = mid.powi(p);
    let fu = ui.powi(p);
    let pf = p as f64;
    let dfl = pf * li.powi(p - 1);
    let dfm = pf * mid.powi(p - 1);
    let dfu = pf * ui.powi(p - 1);
    // Degenerate box (variable pinned by integer branching, li == ui): the secant
    // slope is 0/0; fall back to the endpoint derivative so the "secant" collapses
    // to the tangent at the pinned point. Guarded on EXACT zero width only — for any
    // positive width the true secant is the sound convex overestimator.
    let slope = if ui <= li { dfl } else { (fu - fl) / (ui - li) };
    // Odd `p` on a SIGN-STRADDLING box: `x^p` is S-shaped there, so neither the
    // convex nor the concave 4-row hull is valid (the concave branch this used to
    // fall into made the node LP INFEASIBLE -- a silently pruned optimum). #2421:
    // emit the cold build's two-piece hull (`_emit_odd_power_hull`) in the first two
    // slots and leave the other two vacuous `0 <= 0` (the cold build holds a tangent
    // placeholder there). Where the hull does not apply (`p == 1`, a non-finite
    // box), all four are vacuous: sound, merely loose.
    if p % 2 == 1 && li < 0.0 && ui > 0.0 {
        let vacuous = EnvRow {
            cols: [i, s, 0],
            coeffs: [0.0, 0.0, 0.0],
            nnz: 0,
            rhs: 0.0,
        };
        let mut rows = [vacuous; 4];
        if let Some(facets) = odd_power_hull_facets(p, li, ui, 0.0) {
            for (slot, &(k, cw, rhs)) in facets.iter().enumerate() {
                if py_finite(rhs) && py_finite(k) {
                    rows[slot] = EnvRow {
                        cols: [i, s, 0],
                        coeffs: [k, cw, 0.0],
                        nnz: 2,
                        rhs,
                    };
                }
            }
        }
        return rows;
    }
    let convex = (p % 2 == 0) || (li >= 0.0);
    // #956: the tangent-at-`ui` rhs is `f'(ui)*ui - f(ui)`, a cancelling subtraction
    // of two same-signed quantities; at `x = ui` it disagrees with `ui^p` by ~1 ulp
    // of `f'(ui)*ui`. Guard by the magnitudes that form the row.
    // The base is the bare variable, so `t == x` and `cst == 0`.
    let row = |cx: f64, cs: f64, rhs: f64, d: f64| EnvRow {
        cols: [i, s, 0],
        coeffs: [cx, cs, 0.0],
        nnz: 2,
        rhs: relaxed_rhs(rhs, envelope_1d_slack(d, li, ui, fl, fu, 0.0, rhs)),
    };
    if convex {
        [
            row(dfl, -1.0, dfl * li - fl, dfl), // tangent at li: s >= f'(li)(x-li)+f(li)
            row(dfm, -1.0, dfm * mid - fm, dfm), // tangent at midpoint
            row(dfu, -1.0, dfu * ui - fu, dfu), // tangent at ui
            row(-slope, 1.0, fl - slope * li, slope), // secant (overestimator): s <= ...
        ]
    } else {
        [
            row(-dfl, 1.0, fl - dfl * li, dfl), // tangent at li (overestimator): s <= ...
            row(-dfm, 1.0, fm - dfm * mid, dfm), // tangent at midpoint
            row(-dfu, 1.0, fu - dfu * ui, dfu), // tangent at ui
            row(slope, -1.0, slope * li - fl, slope), // secant (underestimator): s >= ...
        ]
    }
}

/// [`monomial_rows`] with every row whose payload reaches the cold build's `_BIG`
/// (1e19) emitted vacuous, as the cold build drops it (`_Builder.add_row`) and as
/// `univariate_form_rows` already does, rather than handing the LP a row with 1e21
/// coefficients (`x**8` over `[-1e3, 1e3]`). Dropping a row only loosens the
/// relaxation. Used by the kernel under `DISCOPT_KERNEL_BLF_HOLD`.
pub fn monomial_rows_dropping_big(i: usize, s: usize, li: f64, ui: f64, p: i32) -> [EnvRow; 4] {
    let mut rows = monomial_rows(i, s, li, ui, p);
    for r in rows.iter_mut() {
        let ok = py_finite(r.rhs) && r.coeffs[..r.nnz].iter().all(|&c| py_finite(c));
        if !ok {
            *r = EnvRow {
                cols: [i, s, 0],
                coeffs: [0.0, 0.0, 0.0],
                nnz: 0,
                rhs: 0.0,
            };
        }
    }
    rows
}

/// The 4 envelope rows for `w = (coeff*x + const)^2` over `x in [li,ui]` (secant +
/// tangents at `t_lo`, the midpoint, `t_hi`, where `t = coeff*x + const`). `t^2` is
/// convex for every `t` (no sign gating). Mirrors `_affine_square_rows`; each row is
/// `(coeff_on_x, coeff_on_w, rhs)`, columns `(j, w)`.
#[inline]
pub fn affine_square_rows(
    j: usize,
    w: usize,
    coeff: f64,
    cst: f64,
    li: f64,
    ui: f64,
) -> [EnvRow; 4] {
    let tl = coeff * li + cst;
    let tu = coeff * ui + cst;
    let (t_lo, t_hi) = if tl <= tu { (tl, tu) } else { (tu, tl) };
    let mid = 0.5 * (t_lo + t_hi);
    // t_hi + t_lo == (t_hi^2 - t_lo^2)/(t_hi - t_lo); at a degenerate base box it
    // already equals 2*t_lo == f'(t_lo), so no divide-by-zero guard is needed.
    let slope = t_hi + t_lo;
    let a = t_lo * t_lo - slope * t_lo;
    // #956: outward guard in `t`-space, matching `_emit_1d` / `_affine_square_rows`
    // term for term (`t` is itself a rounded affine image of `x`, so the squares
    // forming these rhs values carry the base box's magnitude twice over).
    let (f_lo, f_hi) = (t_lo * t_lo, t_hi * t_hi);
    let row = |cx: f64, cw: f64, rhs: f64, d: f64| EnvRow {
        cols: [j, w, 0],
        coeffs: [cx, cw, 0.0],
        nnz: 2,
        rhs: relaxed_rhs(rhs, envelope_1d_slack(d, t_lo, t_hi, f_lo, f_hi, cst, rhs)),
    };
    [
        row(-slope * coeff, 1.0, a + slope * cst, slope), // secant (overestimator)
        row(
            2.0 * t_lo * coeff,
            -1.0,
            f_lo - 2.0 * t_lo * cst,
            2.0 * t_lo,
        ), // tangent @ t_lo
        row(
            2.0 * mid * coeff,
            -1.0,
            mid * mid - 2.0 * mid * cst,
            2.0 * mid,
        ), // tangent @ mid
        row(
            2.0 * t_hi * coeff,
            -1.0,
            f_hi - 2.0 * t_hi * cst,
            2.0 * t_hi,
        ), // tangent @ t_hi
    ]
}

/// Minimum base-box width below which the 1-D envelope collapses to the aux
/// interval floor (matches `uniform_relax._MIN_WIDTH`).
pub const MIN_WIDTH: f64 = 1e-12;

/// A univariate atom `w = f(t)` with `t = coeff*x + const`, relaxed by its exact
/// two-sided 1-D envelope (secant + tangents). The variants carry their own
/// curvature and closed-form `f`/`f'`; extend this enum to widen coverage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Univariate {
    /// `f(t) = sqrt(t)` — concave on `t >= 0` (the coverage `tanksize` needs).
    Sqrt,
    /// `f(t) = t^p` for a constant real `p` (#2142 registered integer `p < 0`, the
    /// hull eps-perspective's `1/yhat`; #2421 adds any real `p` under
    /// `DISCOPT_KERNEL_REAL_POW`), mirroring `uniform_relax._factor_value` /
    /// `_build_power` -> `_emit_1d` with `_pow_curv`'s curvature verdict. An
    /// integer `p` is carried exactly (every `i32` is an `f64`).
    Pow(f64),
    /// #2421: `f(t) = exp(t)`, convex everywhere (`_UNIVARIATE_FN["exp"]`).
    Exp,
    /// #2421: `f(t) = ln(t)`, concave on `t > 0` (`_UNIVARIATE_FN["log"]`).
    Log,
    /// #2421: `f(t) = log10(t)`, concave on `t > 0`.
    Log10,
    /// #2421: `f(t) = log2(t)`, concave on `t > 0`.
    Log2,
    /// #2421: `f(t) = c * exp(t)`, `c != 0` -- the log-space band's
    /// `w = coef * exp(s)` (`_emit_logspace_band`): convex for `c > 0`, concave
    /// for `c < 0`.
    ScaledExp(f64),
    /// #2421: `f(t) = sin(t)`. Convex where `sin <= 0` on the whole box, concave
    /// where `sin >= 0` (`_curv_sin`: `sin'' = -sin`), from the sound interval
    /// enclosure; no verdict (no row) on a box where `sin` changes sign.
    Sin,
    /// #2421: `f(t) = cos(t)`, as `Sin` with `cos'' = -cos` (`_curv_cos`).
    Cos,
    /// #2421 (`DISCOPT_KERNEL_XLOGX`): `f(t) = t ln t` on `t >= 0`, convex, with the
    /// continuous extension `f(0) = 0` and `f'(0) = -inf` (the vertical tangent the
    /// cold build drops): `uniform_relax._xlogx` / `_xlogx_prime`, the entropy atom
    /// `_build_product` recognizes in `x*log(x)`.
    XLogX,
    /// #2421 (`DISCOPT_KERNEL_ABS_FORM`): `f(t) = |t|` of an affine form over any
    /// columns, as `uniform_relax._build_abs` relaxes it: the two tangents
    /// `w >= +-t` are box-independent fixed rows, and the one box-dependent row is
    /// the secant (`_emit_abs_secant`), which [`univariate_form_rows`] emits alone.
    Abs,
    /// #2420: `f(t) = tanh(t)` -- concave on `t >= 0`, convex on `t <= 0`, no
    /// verdict on a box straddling 0 (`_curv_by_sign(False)`).
    Tanh,
    /// #2610: the error function -- concave on `t >= 0`, convex on `t <= 0`, as `Tanh`.
    Erf,
    /// #2610: a function the caller supplies. Its own estimators, where it gives any,
    /// are the envelope; no curvature is assumed.
    Custom(OperatorId),
    /// #2780: `f(t) = exp(t) - 1`, convex everywhere, evaluated without the
    /// cancellation near `t = 0` (`_UNIVARIATE_FN["expm1"]`).
    Expm1,
    /// #2610: a function with at most one inflection per branch.
    Elementary(Elementary),
    /// `f(t) = sign(t) |t|^p`. [`SignedPower::line`] gives its envelope on any box, also on one
    /// with the inflection at 0 inside.
    SignedPower(SignedPower),
}

/// Whether the exponent `p` is an integer (`float(p).is_integer()` in Python).
#[inline]
fn pow_is_int(p: f64) -> bool {
    p.is_finite() && p.fract() == 0.0
}

/// Curvature of a univariate atom over its (sign-definite) box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curv {
    /// Convex: secant overestimates, tangents underestimate.
    Convex,
    /// Concave: secant underestimates, tangents overestimate.
    Concave,
}

impl Univariate {
    /// The atom's curvature over the box `[t_lo, t_hi]`; `None` mirrors
    /// `_pow_curv`'s abstention (no envelope row is sound, aux floor only).
    pub fn curvature(&self, t_lo: f64, t_hi: f64) -> Option<Curv> {
        match *self {
            Univariate::Sqrt | Univariate::Log | Univariate::Log10 | Univariate::Log2 => {
                Some(Curv::Concave)
            }
            Univariate::Exp | Univariate::Expm1 | Univariate::XLogX | Univariate::Abs => {
                Some(Curv::Convex)
            }
            Univariate::Custom(_) => None,
            Univariate::Elementary(e) => e.curvature(t_lo, t_hi),
            Univariate::SignedPower(f) => f.curvature(t_lo, t_hi),
            Univariate::Tanh | Univariate::Erf => {
                if t_lo >= 0.0 {
                    Some(Curv::Concave)
                } else if t_hi <= 0.0 {
                    Some(Curv::Convex)
                } else {
                    None // straddles the inflection at 0
                }
            }
            Univariate::Sin | Univariate::Cos => {
                if !(t_lo.is_finite() && t_hi.is_finite()) || t_lo > t_hi {
                    return None;
                }
                let box_ = fbbt::Interval::new(t_lo, t_hi);
                let enc = if matches!(*self, Univariate::Sin) {
                    fbbt::interval_sin(&box_)
                } else {
                    fbbt::interval_cos(&box_)
                };
                // f'' = -f: f <= 0 on the box is convex, f >= 0 concave.
                if enc.hi <= 0.0 {
                    Some(Curv::Convex)
                } else if enc.lo >= 0.0 {
                    Some(Curv::Concave)
                } else {
                    None
                }
            }
            Univariate::ScaledExp(c) => {
                if c > 0.0 {
                    Some(Curv::Convex)
                } else if c < 0.0 {
                    Some(Curv::Concave)
                } else {
                    None
                }
            }
            Univariate::Pow(pf) => {
                // `_pow_curv`, branch for branch.
                let is_int = pow_is_int(pf);
                if is_int && pf > 0.0 && (pf % 2.0) == 0.0 {
                    return Some(Curv::Convex);
                }
                if pf < 0.0 && t_lo <= 0.0 && 0.0 <= t_hi {
                    return None;
                }
                if t_lo < 0.0 && 0.0 < t_hi {
                    return None;
                }
                if t_hi <= 0.0 && !is_int {
                    // Negative base, fractional power: not real.
                    return None;
                }
                let mut mid = 0.5 * (t_lo + t_hi);
                if mid == 0.0 {
                    mid = if t_hi != 0.0 { t_hi } else { t_lo };
                }
                if mid == 0.0 {
                    return None;
                }
                let fpp = pf * (pf - 1.0) * mid.powf(pf - 2.0);
                if !fpp.is_finite() {
                    return None;
                }
                if fpp > 0.0 {
                    Some(Curv::Convex)
                } else if fpp < 0.0 {
                    Some(Curv::Concave)
                } else {
                    None
                }
            }
        }
    }

    /// Where the atom is defined, ends included even where it is infinite there.
    pub fn domain(&self) -> (f64, f64) {
        match *self {
            Univariate::Sqrt
            | Univariate::Log
            | Univariate::Log10
            | Univariate::Log2
            | Univariate::XLogX => (0.0, f64::INFINITY),
            Univariate::Pow(p) if p.is_finite() && p.fract() != 0.0 => (0.0, f64::INFINITY),
            Univariate::Elementary(e) => e.domain(),
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    /// Evaluate `f(t)`.
    pub fn f(&self, t: f64) -> f64 {
        match *self {
            Univariate::Sqrt => t.sqrt(),
            // `float(t) ** e` in Python. `0.0 ** -1` is `inf` here where Python
            // raises; both decline (the finiteness checks in `univariate_rows`).
            Univariate::Pow(p) => t.powf(p),
            Univariate::Exp => t.exp(),
            // `coef * math.exp(float(t))`.
            Univariate::ScaledExp(c) => c * t.exp(),
            Univariate::Log => t.ln(),
            Univariate::Log10 => t.log10(),
            Univariate::Log2 => t.log2(),
            Univariate::Sin => t.sin(),
            Univariate::Cos => t.cos(),
            // `_xlogx`: `0` at the closed edge, `t * math.log(t)` elsewhere (NaN for
            // `t < 0`, where Python raises; both emit no row).
            Univariate::XLogX => {
                if t == 0.0 {
                    0.0
                } else {
                    t * t.ln()
                }
            }
            Univariate::Abs => t.abs(),
            Univariate::Tanh => t.tanh(),
            Univariate::Erf => libm::erf(t),
            Univariate::Custom(op) => op.get().value(t),
            Univariate::Expm1 => t.exp_m1(),
            Univariate::Elementary(e) => e.f(t),
            Univariate::SignedPower(f) => f.value(t),
        }
    }

    /// Evaluate `f'(t)`.
    pub fn fp(&self, t: f64) -> f64 {
        match *self {
            Univariate::Sqrt => 0.5 / t.sqrt(),
            // `_pow_deriv` (#1118): at `t == 0` with `p < 1` the limit is taken, not
            // divided: `+inf` for `0 < p < 1` (a vertical tangent), `NaN` for
            // `p <= 0` (a pole). Both fail `py_finite`, so the row is vacuous, as
            // `_tangent_row` drops it. Elsewhere it is the bare exponentiation.
            Univariate::Pow(p) => {
                if t == 0.0 && p < 1.0 {
                    if p > 0.0 {
                        f64::INFINITY
                    } else {
                        f64::NAN
                    }
                } else {
                    p * t.powf(p - 1.0)
                }
            }
            Univariate::Exp | Univariate::Expm1 => t.exp(),
            // The band passes `f` as its own derivative.
            Univariate::ScaledExp(c) => c * t.exp(),
            // `1/t`, `1/(t ln 10)`, `1/(t ln 2)` -- the `_UNIVARIATE_FN` lambdas.
            Univariate::Log => 1.0 / t,
            Univariate::Log10 => 1.0 / (t * std::f64::consts::LN_10),
            Univariate::Log2 => 1.0 / (t * std::f64::consts::LN_2),
            // `np.cos`, `-np.sin` (`_UNIVARIATE_FN["sin"/"cos"]`).
            Univariate::Sin => t.cos(),
            Univariate::Cos => -t.sin(),
            // `_xlogx_prime`: `-inf` at `t == 0`, `math.log(t) + 1.0` elsewhere.
            Univariate::XLogX => {
                if t == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    t.ln() + 1.0
                }
            }
            // A subgradient; only the secant is ever built from `Abs`.
            Univariate::Abs => {
                if t > 0.0 {
                    1.0
                } else if t < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            Univariate::Custom(op) => op.get().derivative(t),
            Univariate::Elementary(e) => e.fp(t),
            Univariate::SignedPower(f) => f.derivative(t),
            Univariate::Erf => std::f64::consts::FRAC_2_SQRT_PI * (-t * t).exp(),
            // `1 - tanh(t)**2` (`_UNIVARIATE_FN["tanh"]`).
            Univariate::Tanh => {
                let th = t.tanh();
                1.0 - th * th
            }
        }
    }
}

/// #2421: the interval of the affine form `cst + Σ coeffs[k]*x[cols[k]]` over the
/// box `(lo, hi)`, each endpoint rounded outward (`presolve::directed`). The `t`
/// box a [`univariate_form_rows`] term's envelope is built on.
pub fn affine_form_interval(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    lo: &[f64],
    hi: &[f64],
) -> (f64, f64) {
    use crate::presolve::directed::{add_down, add_up, mul_down, mul_up};
    let mut l = cst;
    let mut h = cst;
    for (&j, &c) in cols.iter().zip(coeffs.iter()) {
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

/// `DISCOPT_KERNEL_HALF_OPEN_RANGE` (#2610): give `w = atom(t)` its range when one or
/// both ends of `t` are infinite, and (#2925) propagate `w = A B` where a factor has such an
/// end. Default ON (performance-plan sections 259 and 274); `0` leaves `w` free there, as
/// before.
pub(crate) fn half_open_range_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_KERNEL_HALF_OPEN_RANGE") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" => true,
            "0" => false,
            other => panic!("DISCOPT_KERNEL_HALF_OPEN_RANGE={other:?} is not recognized (0|1)"),
        },
    })
}

/// `DISCOPT_DOMAIN_CLIP` (#2942): relax an atom of a form over the part of the form's
/// range where it has a value. Default ON (performance-plan section 277); `0` gives it no
/// envelope and no range on a box that reaches past the edge, as before.
pub(crate) fn domain_clip_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_DOMAIN_CLIP") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" => true,
            "0" => false,
            other => panic!("DISCOPT_DOMAIN_CLIP={other:?} is not recognized (0|1)"),
        },
    })
}

/// `DISCOPT_POWER_RANGE` (#2948): a whole power over a box with 0 inside gets its own range.
/// Default ON (performance-plan section 280); `0` gives it the product of its factors as
/// intervals, as before: `[-54, 81]` and not `[0, 81]` for `x^4` over `[-2, 3]`. Python reads the
/// same switch (`convexity/interval.py`): the builders of both must give the same problem.
pub(crate) fn power_range_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_POWER_RANGE") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" => true,
            "0" => false,
            other => panic!("DISCOPT_POWER_RANGE={other:?} is not recognized (0|1)"),
        },
    })
}

/// `DISCOPT_ENTROPY_FORMS`: `t ln t` is seen where a factor stands before it, as in
/// `1.2 * x * ln(x)`, which is read `(1.2 x) ln(x)`; `x ln(x / s)` is convex for `s >= 0` and not
/// only for `s > 0`; and propagation gives `t ln t` its own range, `-1/e` and up. Default ON
/// (performance-plan section 284); `0` restores the product of two unrelated factors, which has
/// no lower bound where `t` can be 0. Python reads the same switch (`canonical_expr.py`).
pub(crate) fn entropy_forms_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_ENTROPY_FORMS") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" => true,
            "0" => false,
            other => panic!("DISCOPT_ENTROPY_FORMS={other:?} is not recognized (0|1)"),
        },
    })
}

/// #2421: aux bounds of `w = atom(t)` for `t in [t_lo, t_hi]`, outward widened.
/// `(-inf, inf)` where the image is not finite or `t` leaves the atom's domain;
/// the caller intersects only finite ends.
pub fn univariate_t_aux_bounds(t_lo: f64, t_hi: f64, atom: Univariate) -> (f64, f64) {
    let half_open = t_lo < t_hi && (t_lo == f64::NEG_INFINITY || t_hi == f64::INFINITY);
    if half_open && half_open_range_enabled() {
        // An open end still leaves a range: `1 / t <= 1e-6` for `t >= 1e6`.
        return crate::bnb::spatial_build::atom_range(atom, (t_lo, t_hi));
    }
    if let Univariate::Pow(p) = atom {
        return affine_pow_aux_bounds(1.0, 0.0, t_lo, t_hi, p);
    }
    if let Univariate::Custom(op) = atom {
        return op.range((t_lo, t_hi));
    }
    if let Univariate::Elementary(e) = atom {
        return e.range(t_lo, t_hi);
    }
    if let Univariate::SignedPower(f) = atom {
        return f.range(t_lo, t_hi);
    }
    let open = (f64::NEG_INFINITY, f64::INFINITY);
    if !(t_lo.is_finite() && t_hi.is_finite()) || t_lo > t_hi {
        return open;
    }
    // Not monotone: the sound interval enclosure (``[-1, 1]`` past a period).
    match atom {
        Univariate::Sin => {
            let e = fbbt::interval_sin(&fbbt::Interval::new(t_lo, t_hi));
            return (e.lo, e.hi);
        }
        Univariate::Cos => {
            let e = fbbt::interval_cos(&fbbt::Interval::new(t_lo, t_hi));
            return (e.lo, e.hi);
        }
        _ => {}
    }
    if let Univariate::Abs = atom {
        // Not monotone: `0` inside a straddling box, else the endpoints'.
        let (fa, fb) = (t_lo.abs(), t_hi.abs());
        let lo = if t_lo <= 0.0 && 0.0 <= t_hi {
            0.0
        } else {
            fa.min(fb)
        };
        let (lo, hi) = widen(lo, fa.max(fb));
        return (lo.max(0.0), hi);
    }
    if let Univariate::XLogX = atom {
        // Not monotone: decreasing on `[0, 1/e]`, increasing after, minimum `-1/e`.
        if t_lo < 0.0 {
            return open;
        }
        let (fa, fb) = (atom.f(t_lo), atom.f(t_hi));
        if !(fa.is_finite() && fb.is_finite()) {
            return open;
        }
        let inv_e = (-1.0f64).exp();
        let lo = if t_lo <= inv_e && inv_e <= t_hi {
            -inv_e
        } else {
            fa.min(fb)
        };
        return widen(lo, fa.max(fb));
    }
    let dom_lo = match atom {
        Univariate::Sqrt => t_lo >= 0.0,
        Univariate::Log | Univariate::Log10 | Univariate::Log2 => t_lo > 0.0,
        _ => true,
    };
    if !dom_lo {
        // Up to the edge, where the logarithm falls without end, it still has its largest value.
        if t_lo == 0.0 && t_hi > 0.0 && domain_clip_enabled() {
            return crate::bnb::spatial_build::atom_range(atom, (t_lo, t_hi));
        }
        return open;
    }
    // Every atom here is monotone on its domain: the image is the endpoints'.
    let (fa, fb) = (atom.f(t_lo), atom.f(t_hi));
    if !(fa.is_finite() && fb.is_finite()) {
        return open;
    }
    let (lo, hi) = widen(fa.min(fb), fa.max(fb));
    match atom {
        // Nonnegative atoms stay nonnegative after the outward widening.
        Univariate::Sqrt | Univariate::Exp => (lo.max(0.0), hi),
        Univariate::ScaledExp(c) if c > 0.0 => (lo.max(0.0), hi),
        Univariate::ScaledExp(_) => (lo, hi.min(0.0)),
        Univariate::Tanh | Univariate::Erf => (lo.max(-1.0), hi.min(1.0)),
        Univariate::Expm1 => (lo.max(-1.0), hi),
        _ => (lo, hi),
    }
}

/// #2421: the `_emit_1d` envelope of `w = atom(t)`, `t = cst + Σ coeffs·x[cols]`
/// over the base interval `[t_lo, t_hi]` (from [`affine_form_interval`]): secant +
/// tangents at `t_lo`, the midpoint and `t_hi`, in that order, pushed onto `out`
/// as `(cols, coeffs, rhs)` `<=` rows over `cols ∪ {w}`. The generalization of
/// [`univariate_rows`] (one column) to the multi-column and auxiliary-column bases
/// `_build_univariate_call` / `_build_power` / `_factor_value` relax.
///
/// Every slot mirrors the cold build's guard (the `Pow` path of
/// [`univariate_rows`]): a row whose rhs or a coefficient fails [`py_finite`], or a
/// tangent whose `f`/`f'` does, is pushed EMPTY (`0 <= 0`) -- the cold build drops
/// it (a #2421 tangent placeholder). No rows at all (`false`) on a degenerate or
/// non-finite base box, or with no curvature verdict, as `_emit_1d` returns
/// `tight = False` there.
#[allow(clippy::too_many_arguments)]
pub fn univariate_form_rows(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    w: usize,
    t_lo: f64,
    t_hi: f64,
    atom: Univariate,
    out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>,
) -> bool {
    let width = t_hi - t_lo;
    if !(py_finite(t_lo) && py_finite(t_hi)) || width.is_nan() || width < MIN_WIDTH {
        return false;
    }
    if let Univariate::Abs = atom {
        // `_emit_abs_secant`: `w - slope*t <= a`, closed forms without cancellation.
        let (slope, a) = if t_lo >= 0.0 {
            (1.0, 0.0)
        } else if t_hi <= 0.0 {
            (-1.0, 0.0)
        } else {
            ((t_hi + t_lo) / width, -2.0 * t_hi * t_lo / width)
        };
        let rhs0 = a + slope * cst;
        let rhs = relaxed_rhs(
            rhs0,
            envelope_1d_slack(slope, t_lo, t_hi, t_lo.abs(), t_hi.abs(), cst, rhs0),
        );
        let mut rc = vec![w];
        let mut rv = vec![1.0];
        for (&j, &c) in cols.iter().zip(coeffs.iter()) {
            rc.push(j);
            rv.push(-slope * c);
        }
        if py_finite(rhs) && rv.iter().all(|&v| py_finite(v)) {
            out.push((rc, rv, rhs));
        } else {
            out.push((Vec::new(), Vec::new(), 0.0));
        }
        return true;
    }
    let flo = atom.f(t_lo);
    let fhi = atom.f(t_hi);
    if let Univariate::Custom(_) | Univariate::SignedPower(_) = atom {
        // The lines of an operator are the caller's word, and valid only if they are:
        // `crate::operator` says so to the caller, and compares each with the values it knows.
        // `-w + slope*t <= -constant` from below, `w - slope*t <= constant` from above.
        let held = match atom {
            Univariate::Custom(op) => Some(op.get()),
            _ => None,
        };
        let line = |below: bool, at: f64| match (&held, atom) {
            (Some(op), _) => op.line(below, t_lo, t_hi, at),
            (None, Univariate::SignedPower(f)) => f.line(below, t_lo, t_hi, at),
            (None, _) => None,
        };
        for at in [t_lo, 0.5 * (t_lo + t_hi), t_hi] {
            let sides = [(-1.0, line(true, at)), (1.0, line(false, at))];
            for (s, line) in sides {
                let Some((slope, constant)) = line else {
                    continue;
                };
                let rhs = s * (constant + slope * cst);
                let rhs = relaxed_rhs(
                    rhs,
                    envelope_1d_slack(slope, t_lo, t_hi, flo, fhi, cst, constant),
                );
                let mut rc = vec![w];
                let mut rv = vec![s];
                for (&j, &a) in cols.iter().zip(coeffs) {
                    rc.push(j);
                    rv.push(-s * slope * a);
                }
                if py_finite(rhs) && rv.iter().all(|&v| py_finite(v)) {
                    out.push((rc, rv, rhs));
                }
            }
        }
        return true;
    }
    if !(py_finite(flo) && py_finite(fhi)) {
        return false;
    }
    let s = match atom.curvature(t_lo, t_hi) {
        Some(Curv::Convex) => 1.0,
        Some(Curv::Concave) => -1.0,
        None => {
            // An odd integer power of a straddling base: the two-piece hull in the
            // first two slots and two empty rows, as `_build_power` emits it (#2421).
            let Univariate::Pow(pf) = atom else {
                return false;
            };
            if !(pow_is_int(pf) && pf >= 3.0 && pf <= i32::MAX as f64) {
                return false;
            }
            let Some(facets) = odd_power_hull_facets(pf as i32, t_lo, t_hi, cst) else {
                return false;
            };
            for &(k, cw, rhs) in facets.iter() {
                let mut rc = vec![w];
                let mut rv = vec![cw];
                for (&j, &a) in cols.iter().zip(coeffs.iter()) {
                    rc.push(j);
                    rv.push(k * a);
                }
                if py_finite(rhs) && rv.iter().all(|&v| py_finite(v)) {
                    out.push((rc, rv, rhs));
                } else {
                    out.push((Vec::new(), Vec::new(), 0.0));
                }
            }
            out.push((Vec::new(), Vec::new(), 0.0));
            out.push((Vec::new(), Vec::new(), 0.0));
            return true;
        }
    };
    let slope = (fhi - flo) / width;
    let mid = 0.5 * (t_lo + t_hi);
    // One row `cw*w + k*(Σ coeffs·x) <= rhs`, or an empty row where the cold build
    // drops it.
    let push = |k: f64, cw: f64, rhs: f64, d: f64, out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>| {
        let rhs = relaxed_rhs(rhs, envelope_1d_slack(d, t_lo, t_hi, flo, fhi, cst, rhs));
        let mut rc = Vec::with_capacity(cols.len() + 1);
        let mut rv = Vec::with_capacity(cols.len() + 1);
        rc.push(w);
        rv.push(cw);
        for (&j, &a) in cols.iter().zip(coeffs.iter()) {
            debug_assert_ne!(j, w, "a term's base form cannot hold its own aux");
            rc.push(j);
            rv.push(k * a);
        }
        if py_finite(rhs) && rv.iter().all(|&v| py_finite(v)) {
            out.push((rc, rv, rhs));
        } else {
            out.push((Vec::new(), Vec::new(), 0.0));
        }
    };
    // secant: s*w <= s*(flo + slope*(t - t_lo)).
    let a = flo - slope * t_lo;
    push(-s * slope, s, s * (a + slope * cst), slope, out);
    for t0 in [t_lo, mid, t_hi] {
        let g = atom.f(t0);
        let gp = atom.fp(t0);
        if !(py_finite(g) && py_finite(gp)) {
            out.push((Vec::new(), Vec::new(), 0.0));
            continue;
        }
        let intercept = g - gp * t0;
        push(s * gp, -s, -s * intercept - s * gp * cst, gp, out);
    }
    true
}

/// The exact two-sided 1-D envelope of `w = atom(coeff*x + const)` over
/// `x in [x_lo, x_hi]` — secant + tangents at `t_lo`, the box midpoint, and `t_hi`
/// (`t = coeff*x + const`). Mirrors `uniform_relax._emit_1d` row-for-row (same
/// secant/tangent construction, same sign convention per curvature, same
/// `(secant, tan@lo, tan@mid, tan@hi)` order).
///
/// Returns `None` — matching `_emit_1d`'s `tight = False` — when the base box is
/// degenerate/unbounded (`width < MIN_WIDTH`) or `f` is non-finite on the box
/// (e.g. `sqrt` of a negative endpoint); the caller then relies on the aux
/// interval bound alone. Each row is `(coeff_on_x, coeff_on_w, rhs)`, cols `(x, w)`.
#[inline]
pub fn univariate_rows(
    x: usize,
    w: usize,
    coeff: f64,
    cst: f64,
    x_lo: f64,
    x_hi: f64,
    atom: Univariate,
) -> Option<[EnvRow; 4]> {
    let ta = coeff * x_lo + cst;
    let tb = coeff * x_hi + cst;
    let (t_lo, t_hi) = if ta <= tb { (ta, tb) } else { (tb, ta) };
    let rows = univariate_rows_t(t_lo, t_hi, cst, atom, is_guarded(atom))?;
    let vacuous = EnvRow {
        cols: [x, w, 0],
        coeffs: [0.0, 0.0, 0.0],
        nnz: 0,
        rhs: 0.0,
    };
    let guarded = is_guarded(atom);
    Some(rows.map(|r| match r {
        None => vacuous,
        Some(r) => {
            let row = EnvRow {
                cols: [x, w, 0],
                coeffs: [r.dt * coeff, r.cw, 0.0],
                nnz: 2,
                rhs: r.rhs,
            };
            if !guarded || (py_finite(row.rhs) && row.coeffs[..2].iter().all(|&c| py_finite(c))) {
                row
            } else {
                vacuous
            }
        }
    }))
}

/// One `_emit_1d` row in `t`-space: `dt * t + cw * w <= rhs`, before `t` is
/// expanded over the argument's columns. `rhs` already carries the #956 guard and
/// the argument's constant.
#[derive(Clone, Copy, Debug)]
struct TRow {
    dt: f64,
    cw: f64,
    rhs: f64,
}

/// `Sqrt` rows pass through unguarded (as validated); every other atom mirrors
/// `_Builder.add_row`'s drop of a non-finite or `>= _BIG` coefficient / rhs.
#[inline]
fn is_guarded(atom: Univariate) -> bool {
    !matches!(atom, Univariate::Sqrt)
}

/// The `t`-space core of [`univariate_rows`] / [`univariate_form_rows`]: the four
/// `_emit_1d` rows of `w = atom(t)` over `t in [t_lo, t_hi]`, `t = form + cst`.
/// A `None` slot is a tangent `_tangent_row` does not emit (`f`/`f'` at its point
/// fails `_finite`; guarded atoms only). `None` overall mirrors `tight = False`.
#[inline]
fn univariate_rows_t(
    t_lo: f64,
    t_hi: f64,
    cst: f64,
    atom: Univariate,
    guarded: bool,
) -> Option<[Option<TRow>; 4]> {
    let width = t_hi - t_lo;
    if !t_lo.is_finite() || !t_hi.is_finite() || width < MIN_WIDTH {
        return None;
    }
    let flo = atom.f(t_lo);
    let fhi = atom.f(t_hi);
    if !flo.is_finite() || !fhi.is_finite() {
        return None;
    }
    // `_emit_1d` declines unless `_finite(lo, hi)` and `_finite(flo, fhi)`, where
    // `_finite` is `isfinite and |v| < _BIG (1e19)`. A power's endpoint value is
    // the one quantity here that reaches that range on a box the kernel visits
    // (`1/t` with `t_lo = 1e-20`), so `Pow` mirrors the full rule, as do the #2420
    // atoms (`exp(t)` reaches it at `t ~ 43.7`). `Sqrt` keeps the plain finiteness
    // test it was validated with (#2142 leaves that path as-is).
    if guarded && !(py_finite(t_lo) && py_finite(t_hi) && py_finite(flo) && py_finite(fhi)) {
        return None;
    }
    let slope = (fhi - flo) / width;
    let mid = 0.5 * (t_lo + t_hi);
    // sign = +1 for convex, -1 for concave (mirrors _emit_1d's ±1.0 dispatch).
    let s = match atom.curvature(t_lo, t_hi)? {
        Curv::Convex => 1.0,
        Curv::Concave => -1.0,
    };
    // #956: same outward guard as the other generators, in `t`-space — `f` is
    // monotone or single-curvature on the box, so `|w| <= max(|flo|, |fhi|)`
    // bounds the magnitudes the guard is sized by (as in Python).
    let row = |dt: f64, cw: f64, rhs: f64, d: f64| TRow {
        dt,
        cw,
        rhs: relaxed_rhs(rhs, envelope_1d_slack(d, t_lo, t_hi, flo, fhi, cst, rhs)),
    };
    // secant: sign*w <= sign*(flo + slope*(t - t_lo)); intercept a = flo - slope*t_lo.
    let a = flo - slope * t_lo;
    let secant = Some(row(-s * slope, s, s * (a + slope * cst), slope));
    // tangent at t0: sign*w >= sign*(f(t0) + f'(t0)*(t - t0)).
    // #2142: `_tangent_row` emits nothing when `f`/`f'` at the tangent point fails
    // `_finite`; the callers turn that slot into a VACUOUS row (`0 <= 0`), so the
    // term keeps its 4 slots. `Sqrt` rows pass through unguarded, as before.
    let tangent = |t0: f64| {
        let g = atom.f(t0);
        let gp = atom.fp(t0);
        if guarded && !(py_finite(g) && py_finite(gp)) {
            return None;
        }
        // #2423: a VERTICAL tangent (`sqrt` at `t = 0`: `f'(0) = +inf`) does not
        // exist; the row it would give is an infinite coefficient with a NaN rhs
        // (#1111). `_emit_1d` drops it and holds its slot; the vacuous slot mirrors
        // that for the unguarded atoms too.
        if !(g.is_finite() && gp.is_finite()) {
            return None;
        }
        let intercept = g - gp * t0;
        Some(row(s * gp, -s, -s * intercept - s * gp * cst, gp))
    };
    Some([secant, tangent(t_lo), tangent(mid), tangent(t_hi)])
}

/// The enclosure of `t**p` (`p < 0`) over a base box `[t_lo, t_hi]` that contains
/// the pole `t = 0`: one-sided where the function is monotone on each side, as
/// `uniform_relax._neg_pow_touching_zero` (#1979) gives it for a box with 0 as one
/// closed edge. The finite end is rounded outward.
/// - non-integer `p`: `t**p` is real only for `t > 0`, so over the domain the image
///   is `[t_hi**p, +inf)` when `t_hi > 0` (a point with `t <= 0` is infeasible). This
///   also covers an outward-rounded `t_lo = -tiny` from [`affine_form_interval`].
/// - integer `p`: `[t_hi**p, +inf)` on `[0, t_hi]`; on `[t_lo, 0]` `[t_lo**p, +inf)`
///   (even) or `(-inf, t_lo**p]` (odd); straddling, `[max(|t_lo|, t_hi)**p, +inf)`
///   for an even `p` (`|t|**p` decreases in `|t|`) and open for an odd one.
///
/// `DISCOPT_KERNEL_POLE_AUX` (#2421, `performance-plan.md` section 123.7): without a
/// lower bound here, a node box whose operand still reaches the pole keeps the aux
/// unbounded at every depth and is never pruned (a 100,000-node spin on
/// `(x + y)**-0.5 <= z` with the optimum next to the pole).
fn neg_pow_pole_bounds(t_lo: f64, t_hi: f64, p: f64, is_int: bool) -> (f64, f64) {
    let open = (f64::NEG_INFINITY, f64::INFINITY);
    let down = |v: f64| {
        if v.is_finite() {
            widen(v, v).0
        } else {
            f64::NAN
        }
    };
    let up = |v: f64| {
        if v.is_finite() {
            widen(v, v).1
        } else {
            f64::NAN
        }
    };
    let (lo, hi) = if !is_int {
        if t_hi > 0.0 {
            (down(t_hi.powf(p)).max(0.0), f64::INFINITY)
        } else {
            return open;
        }
    } else {
        let even = (p % 2.0) == 0.0;
        if t_lo == 0.0 && t_hi > 0.0 {
            (down(t_hi.powf(p)), f64::INFINITY)
        } else if t_hi == 0.0 && t_lo < 0.0 {
            if even {
                (down(t_lo.powf(p)), f64::INFINITY)
            } else {
                (f64::NEG_INFINITY, up(t_lo.powf(p)))
            }
        } else if even && t_lo < 0.0 && t_hi > 0.0 {
            (down((-t_lo).max(t_hi).powf(p)), f64::INFINITY)
        } else {
            return open;
        }
    };
    if lo.is_nan() || hi.is_nan() {
        return open;
    }
    (lo, hi)
}

/// #2142: aux bounds of `w = (coeff*x + cst)^p` over `x in [x_lo, x_hi]`, mirroring
/// `_pow_bounds` (the interval power, outward-widened). A negative power of a box
/// that holds 0 is one-sided where that is sound ([`neg_pow_pole_bounds`]); the
/// producer admits such a box only under `DISCOPT_KERNEL_POLE_AUX`.
///
/// #2421: a non-integer `p` is real only on `t >= 0`, where `t^p` is monotone, so
/// the range is the image of the base-box endpoints. A box reaching `t < 0` is open
/// (`_pow_bounds` returns `(-inf, inf)` for any `lo <= 0` there; the endpoint image
/// is kept for `t_lo == 0`, which is exact and finite for `p > 0`).
#[inline]
pub fn affine_pow_aux_bounds(coeff: f64, cst: f64, x_lo: f64, x_hi: f64, p: f64) -> (f64, f64) {
    let ta = coeff * x_lo + cst;
    let tb = coeff * x_hi + cst;
    let (t_lo, t_hi) = if ta <= tb { (ta, tb) } else { (tb, ta) };
    pow_aux_bounds_t(t_lo, t_hi, p)
}

/// The `t`-space core of [`affine_pow_aux_bounds`]: the outward-widened interval
/// power of `[t_lo, t_hi]` (`t_lo <= t_hi`), `(-inf, inf)` when it is not finite
/// or a negative power's box holds the pole.
#[inline]
pub fn pow_aux_bounds_t(t_lo: f64, t_hi: f64, p: f64) -> (f64, f64) {
    if !t_lo.is_finite() || !t_hi.is_finite() {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let is_int = pow_is_int(p);
    if p < 0.0 && t_lo <= 0.0 && 0.0 <= t_hi {
        return neg_pow_pole_bounds(t_lo, t_hi, p, is_int);
    }
    if !is_int && t_lo < 0.0 {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let (flo, fhi) = (t_lo.powf(p), t_hi.powf(p));
    let (lo, hi) = if is_int && p > 0.0 && (p % 2.0) == 0.0 && t_lo < 0.0 && 0.0 < t_hi {
        (0.0, flo.max(fhi))
    } else {
        (flo.min(fhi), flo.max(fhi))
    };
    if !lo.is_finite() || !hi.is_finite() {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let (lo, hi) = widen(lo, hi);
    // A power of a nonnegative base is nonnegative, exactly (#1981's rule in
    // `_pow_bounds`); the outward widening must not step below 0 for a
    // non-integer `p`, whose base is `>= 0` here.
    if !is_int {
        return (lo.max(0.0), hi);
    }
    (lo, hi)
}

/// #2421: the secant of `w = |coeff*x + cst|` over `x in [x_lo, x_hi]`, the one
/// box-dependent row of the abs hull (`w >= +-t` are box-independent and stay fixed
/// rows). Mirrors `uniform_relax._emit_abs_secant` row for row: the cancellation-free
/// closed forms (`slope = (hi + lo)/width`, `a = -2*hi*lo/width` when the box
/// straddles 0; `(+-1, 0)` when it does not) and the same outward slack. Vacuous
/// (`0 <= 0`) where the cold build emits no row: a non-`_finite` or narrower than
/// `MIN_WIDTH` base box, or a coefficient/rhs that `_Builder.add_row` drops. Row:
/// `w - slope*coeff*x <= a + slope*cst`, cols `(x, w)`.
#[inline]
pub fn affine_abs_secant_row(
    x: usize,
    w: usize,
    coeff: f64,
    cst: f64,
    x_lo: f64,
    x_hi: f64,
) -> EnvRow {
    let vacuous = EnvRow {
        cols: [x, w, 0],
        coeffs: [0.0, 0.0, 0.0],
        nnz: 0,
        rhs: 0.0,
    };
    let ta = coeff * x_lo + cst;
    let tb = coeff * x_hi + cst;
    let (t_lo, t_hi) = if ta <= tb { (ta, tb) } else { (tb, ta) };
    if !(py_finite(t_lo) && py_finite(t_hi)) || (t_hi - t_lo) < MIN_WIDTH {
        return vacuous;
    }
    let width = t_hi - t_lo;
    let (slope, a) = if t_lo >= 0.0 {
        (1.0, 0.0)
    } else if t_hi <= 0.0 {
        (-1.0, 0.0)
    } else {
        ((t_hi + t_lo) / width, -2.0 * t_hi * t_lo / width)
    };
    let rhs0 = a + slope * cst;
    let rhs = relaxed_rhs(
        rhs0,
        envelope_1d_slack(slope, t_lo, t_hi, t_lo.abs(), t_hi.abs(), cst, rhs0),
    );
    let cx = -slope * coeff;
    if !(py_finite(rhs) && py_finite(cx)) {
        return vacuous;
    }
    EnvRow {
        cols: [x, w, 0],
        coeffs: [cx, 1.0, 0.0],
        nnz: 2,
        rhs,
    }
}

/// #2421: aux bounds of `w = |coeff*x + cst|`, the exact image of the base box,
/// outward-widened: `[0, max]` when the box straddles 0, else the endpoints' hull.
#[inline]
pub fn affine_abs_aux_bounds(coeff: f64, cst: f64, x_lo: f64, x_hi: f64) -> (f64, f64) {
    let ta = coeff * x_lo + cst;
    let tb = coeff * x_hi + cst;
    let (t_lo, t_hi) = if ta <= tb { (ta, tb) } else { (tb, ta) };
    if !t_lo.is_finite() || !t_hi.is_finite() {
        return (0.0, f64::INFINITY);
    }
    let (lo, hi) = if t_lo <= 0.0 && 0.0 <= t_hi {
        (0.0, t_lo.abs().max(t_hi.abs()))
    } else {
        (t_lo.abs().min(t_hi.abs()), t_lo.abs().max(t_hi.abs()))
    };
    let (wl, wh) = widen(lo, hi);
    (wl.max(0.0), wh)
}

/// Auxiliary-variable bounds for `w = sqrt(coeff*x + const)` over `x in [x_lo,x_hi]`
/// (sqrt is monotone increasing on `t >= 0`, so the aux range is the image of the
/// base-box endpoints). Returns `None` if the base box dips below 0 (sqrt undefined).
#[inline]
pub fn sqrt_aux_bounds(coeff: f64, cst: f64, x_lo: f64, x_hi: f64) -> Option<(f64, f64)> {
    let ta = coeff * x_lo + cst;
    let tb = coeff * x_hi + cst;
    let (t_lo, t_hi) = if ta <= tb { (ta, tb) } else { (tb, ta) };
    if t_lo < 0.0 {
        return None;
    }
    let (lo, hi) = (t_lo.sqrt(), t_hi.sqrt());
    Some(widen(lo, hi))
}

/// Auxiliary-variable bounds for `w = x_i * x_j` — the min/max over the box corners.
/// Mirrors `_bilinear_aux_bounds`.
#[inline]
pub fn bilinear_aux_bounds(li: f64, ui: f64, lj: f64, uj: f64) -> (f64, f64) {
    let c = [li * lj, li * uj, ui * lj, ui * uj];
    let mut lo = c[0];
    let mut hi = c[0];
    for &v in &c[1..] {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    // #956: widened outward so the corner product can never fall outside the
    // auxiliary column's own bounds by a rounding — the disagreement between a row
    // and this bound is precisely what made the node LP unsolvable.
    widen(lo, hi)
}

/// Auxiliary-variable bounds for `s = x_i^p` over `[li,ui]`. Mirrors
/// `_monomial_aux_bounds` — which is itself pinned to `Interval.__pow__`, because the
/// cold build takes this column's bounds from `evaluate_interval`.
///
/// The endpoint min/max this used to return is only the range of `x^p` when the box
/// is SIGN-DEFINITE. Branching splits a straddling root box on an interior point, so
/// a node box that straddles zero reaches here routinely, and there the endpoint form
/// is UNSOUND: over `[-10, 10]`, `x^2` was given `[100, 100]`, and
/// `assemble_node_lp` intersects that tighten-only into the aux column — cutting off
/// every point with `|x| < 10`, the true optimum included. Measured before this fix:
/// 72 of 90 straddling probe boxes cut their own pinned feasible point, and
/// `mathopt4` returned a certified `optimal` bound of 2.49e-4 on a model whose
/// optimum is 0.
///
/// It is the range of `x^p`: at the two ends, and for an even `p` down to 0 where 0 is
/// inside ([`power_range_enabled`]). It must be what `Interval.__pow__` gives, and not merely sound, for this path
/// to be bound-neutral against the cold build: change them together.
///
/// A non-finite endpoint cannot be reproduced by the closed form (`0 * inf` is `NaN`,
/// and `Interval` outward-rounds after every step); the producer declines an infinite
/// root box and branching only shrinks boxes, so this is unreachable — return the
/// non-tightening `(-inf, inf)` rather than a `NaN` that would silently disable
/// fathoming.
#[inline]
pub fn monomial_aux_bounds(li: f64, ui: f64, p: i32) -> (f64, f64) {
    if !li.is_finite() || !ui.is_finite() {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    if p == 2 {
        return square_aux_bounds(li, ui);
    }
    if li <= 0.0 && ui >= 0.0 && !power_range_enabled() {
        return product_aux_bounds(li, ui, p);
    }
    let at = |x: f64| (1..p).fold(x, |r, _| r * x);
    let (mut lo, mut hi) = (at(li), at(ui));
    if p % 2 == 0 {
        let least = if li <= 0.0 && ui >= 0.0 {
            0.0
        } else {
            lo.min(hi)
        };
        (lo, hi) = (least, lo.max(hi));
    }
    // #956: widened outward (see `bilinear_aux_bounds`).
    widen(lo, hi)
}

/// Those of the product of `p` intervals `[li, ui]`: [`monomial_aux_bounds`] without
/// [`power_range_enabled`].
fn product_aux_bounds(li: f64, ui: f64, p: i32) -> (f64, f64) {
    let (lo, hi) = (1..p).fold((li, ui), |(lo, hi), _| {
        let c = [lo * li, lo * ui, hi * li, hi * ui];
        let ends = |f: fn(f64, f64) -> f64| c[1..].iter().fold(c[0], |a, &b| f(a, b));
        (ends(f64::min), ends(f64::max))
    });
    // #956: widened outward (see `bilinear_aux_bounds`).
    widen(lo, hi)
}

/// Auxiliary-variable bounds for the squared base `t^2` over `t in [t_lo,t_hi]`
/// (0 if the base straddles zero). Mirrors `_square_aux_bounds`.
#[inline]
pub fn square_aux_bounds(t_lo: f64, t_hi: f64) -> (f64, f64) {
    let (lo, hi) = if t_lo >= 0.0 {
        (t_lo * t_lo, t_hi * t_hi)
    } else if t_hi <= 0.0 {
        (t_hi * t_hi, t_lo * t_lo)
    } else {
        (0.0, (t_lo * t_lo).max(t_hi * t_hi))
    };
    // #956: widened outward (see `bilinear_aux_bounds`). `t` reaching an endpoint is
    // itself a rounded affine image of `x`, so even the monotone side can miss.
    widen(lo, hi)
}

/// Auxiliary-variable bounds for `w = (coeff*x + const)^2` over `x in [li,ui]`.
/// Mirrors `_affine_square_aux_bounds`.
#[inline]
pub fn affine_square_aux_bounds(coeff: f64, cst: f64, li: f64, ui: f64) -> (f64, f64) {
    let tl = coeff * li + cst;
    let tu = coeff * ui + cst;
    let (t_lo, t_hi) = if tl <= tu { (tl, tu) } else { (tu, tl) };
    square_aux_bounds(t_lo, t_hi)
}

/// Auxiliary-variable bounds for `w = (const + sum coeffs[k]*x[cols[k]])^2` over the
/// node box: [`square_aux_bounds`] of the form's [`linform_interval`].
#[inline]
pub fn linform_square_aux_bounds(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    box_lo: &[f64],
    box_hi: &[f64],
) -> (f64, f64) {
    let (t_lo, t_hi) = linform_interval(cols, coeffs, cst, box_lo, box_hi);
    square_aux_bounds(t_lo, t_hi)
}

/// The 4 envelope rows of `w = t^2` with `t = const + sum coeffs[k]*x[cols[k]]` an
/// affine form over several columns (`(x0 - x2)^2`), over the node box. Mirrors
/// `uniform_relax._emit_1d` for a convex `p = 2` power: the secant over
/// `[t_lo, t_hi]` (the form's [`linform_interval`]) and the tangents at `t_lo`, the
/// midpoint and `t_hi`, each a `t`-space row `ct*t + cw*w <= r` mapped onto the
/// form's columns (`ct*coeffs[k]` on `cols[k]`, rhs `r - ct*const`). This is
/// [`affine_square_rows`] with a form in place of one column, and uses its secant
/// slope `t_lo + t_hi`, the closed form of the build's `(f_hi - f_lo)/width`.
///
/// Like `_emit_1d`, nothing is emitted on a base box narrower than [`MIN_WIDTH`] or
/// with a non-finite end (the aux bounds then carry `w`), and like
/// `_Builder.add_row`, a row whose rhs or a coefficient fails [`py_finite`] is
/// dropped.
#[allow(clippy::too_many_arguments)]
pub fn linform_square_rows(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    w: usize,
    box_lo: &[f64],
    box_hi: &[f64],
    out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>,
) {
    let (t_lo, t_hi) = linform_interval(cols, coeffs, cst, box_lo, box_hi);
    linform_square_rows_on(cols, coeffs, cst, w, (t_lo, t_hi), out);
}

/// [`linform_square_rows`] over a given enclosure `(t_lo, t_hi)` of the form (#2472:
/// the box interval clipped to a fixed row's range on the same form). The secant is
/// valid for every `t` in the enclosure, so the enclosure must contain the form's
/// value at every feasible point of the node.
pub fn linform_square_rows_on(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    w: usize,
    (t_lo, t_hi): (f64, f64),
    out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>,
) {
    if !(py_finite(t_lo) && py_finite(t_hi)) || t_hi - t_lo < MIN_WIDTH {
        return;
    }
    let mid = 0.5 * (t_lo + t_hi);
    let slope = t_hi + t_lo;
    let (f_lo, f_hi) = (t_lo * t_lo, t_hi * t_hi);
    let a = f_lo - slope * t_lo;
    // (ct, cw, t-space rhs, derivative for the #956 guard), in `_emit_1d`'s order.
    let specs = [
        (-slope, 1.0, a, slope),
        // Tangent at t0: -w + 2*t0*t <= t0^2 (`-intercept` of `t0^2 + 2*t0*(t - t0)`).
        (2.0 * t_lo, -1.0, f_lo, 2.0 * t_lo),
        (2.0 * mid, -1.0, mid * mid, 2.0 * mid),
        (2.0 * t_hi, -1.0, f_hi, 2.0 * t_hi),
    ];
    for (ct, cw, r, d) in specs {
        let mut rc: Vec<usize> = Vec::with_capacity(cols.len() + 1);
        let mut rv: Vec<f64> = Vec::with_capacity(cols.len() + 1);
        rc.push(w);
        rv.push(cw);
        for (k, &c) in coeffs.iter().enumerate() {
            rc.push(cols[k]);
            rv.push(ct * c);
        }
        let rhs = r - ct * cst;
        let rhs = relaxed_rhs(rhs, envelope_1d_slack(d, t_lo, t_hi, f_lo, f_hi, cst, rhs));
        if !py_finite(rhs) || rv.iter().any(|&v| !py_finite(v)) {
            continue;
        }
        out.push((rc, rv, rhs));
    }
}

/// Interval `[lo, hi]` of the linear form `const + sum(coeffs[k]*x[cols[k]])` over the
/// node box `(box_lo, box_hi)` — the standard interval enclosure (a positive coeff
/// takes the low/high endpoint, a negative coeff flips them).
#[inline]
pub fn linform_interval(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    box_lo: &[f64],
    box_hi: &[f64],
) -> (f64, f64) {
    let mut lo = cst;
    let mut hi = cst;
    for (k, &c) in coeffs.iter().enumerate() {
        let j = cols[k];
        if c >= 0.0 {
            lo += c * box_lo[j];
            hi += c * box_hi[j];
        } else {
            lo += c * box_hi[j];
            hi += c * box_lo[j];
        }
    }
    (lo, hi)
}

/// #2420: [`linform_interval`] rounded OUTWARD, for the univariate atoms of an
/// affine form. Every product and sum in the plain evaluation errs by at most half
/// an ulp of a value bounded by `S = |cst| + sum |a_k| max(|lo_k|, |hi_k|)`, so
/// `2 (n + 1) eps S` plus one ulp step covers the accumulated rounding. This is the
/// kernel's counterpart of `_Builder.bounds`, whose interval evaluation also rounds
/// outward: a curvature verdict or an aux enclosure read off an inward-rounded
/// range could miss an inflection or an endpoint by an ulp. Non-finite in, as is.
pub fn linform_interval_outward(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    box_lo: &[f64],
    box_hi: &[f64],
) -> (f64, f64) {
    use crate::presolve::directed::{next_down, next_up};
    let (lo, hi) = linform_interval(cols, coeffs, cst, box_lo, box_hi);
    if !(lo.is_finite() && hi.is_finite()) {
        return (lo, hi);
    }
    let mut mag = cst.abs();
    for (k, &c) in coeffs.iter().enumerate() {
        let j = cols[k];
        mag += c.abs() * box_lo[j].abs().max(box_hi[j].abs());
    }
    let slack = 2.0 * (coeffs.len() as f64 + 1.0) * f64::EPSILON * mag;
    (next_down(lo - slack), next_up(hi + slack))
}

/// No range from a fixed row: [`clip_form_interval`] leaves the interval as it is.
pub const NO_FORM_RANGE: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

/// #2472: a form's box enclosure intersected with a range a fixed row places on the
/// same form. An empty intersection (the node holds no point the row admits) keeps
/// the box enclosure: the node is then infeasible, which propagation proves; an
/// envelope over the box is still valid for it.
#[inline]
pub fn clip_form_interval((lo, hi): (f64, f64), (rlo, rhi): (f64, f64)) -> (f64, f64) {
    let (l, h) = (lo.max(rlo), hi.min(rhi));
    if l <= h {
        (l, h)
    } else {
        (lo, hi)
    }
}

/// The (up to) 4 McCormick rows for `w = A * B`, where `A` and `B` are affine forms
/// `A = a_const + sum a_coeffs[k]*x[a_cols[k]]` and likewise `B`, over the node box.
/// Mirrors `uniform_relax._emit_mccormick` byte-for-byte: with `A`/`B` interval
/// enclosures `[aL,aH]`/`[bL,bH]` the rows are
/// ```text
///   w >= bL*A + aL*B - aL*bL ,  w >= bH*A + aH*B - aH*bH
///   w <= bL*A + aH*B - aH*bL ,  w <= bH*A + aL*B - aL*bH
/// ```
/// (a row is skipped when an endpoint product is non-finite — the aux interval floor
/// stands). Each emitted row is pushed to `out` as `(cols, coeffs, rhs)` of a
/// `sum(coeffs*x) <= rhs` inequality, with coefficients on shared columns merged (so
/// `x_i*(x_i+…)` folds its two `x_i` contributions). This generalizes
/// [`bilinear_rows`] (both forms single bare columns) to the variable × linear-form
/// and linear-form × linear-form products the factorable engine emits.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_linform_rows(
    a_cols: &[usize],
    a_coeffs: &[f64],
    a_const: f64,
    b_cols: &[usize],
    b_coeffs: &[f64],
    b_const: f64,
    w: usize,
    box_lo: &[f64],
    box_hi: &[f64],
    out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>,
) {
    let a = linform_interval(a_cols, a_coeffs, a_const, box_lo, box_hi);
    let b = linform_interval(b_cols, b_coeffs, b_const, box_lo, box_hi);
    bilinear_linform_rows_on(
        a_cols, a_coeffs, a_const, b_cols, b_coeffs, b_const, w, a, b, out,
    );
}

/// [`bilinear_linform_rows`] over given enclosures of `A` and `B` (#2472). Each must
/// contain its form's value at every feasible point of the node.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_linform_rows_on(
    a_cols: &[usize],
    a_coeffs: &[f64],
    a_const: f64,
    b_cols: &[usize],
    b_coeffs: &[f64],
    b_const: f64,
    w: usize,
    a: (f64, f64),
    b: (f64, f64),
    out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>,
) {
    let rows = bilinear_linform_row_outcomes(
        a_cols,
        a_coeffs,
        a_const,
        b_cols,
        b_coeffs,
        b_const,
        w,
        a,
        b,
        outward_rounding_enabled(),
    );
    for r in rows {
        if let LinformRow::Row(cols, coeffs, rhs) = r {
            out.push((cols, coeffs, rhs));
        }
    }
}

/// What became of one of the 4 McCormick rows of `w = A*B` (#2469).
///
/// The cold build (`uniform_relax._emit_mccormick`) treats the two ways a row can
/// be lost differently, so they are reported apart: a row whose *spec* (factor
/// bounds, or their product) is not [`py_finite`] may hold a kernel slot, while a
/// row whose finished payload is not usable is a plain `_Builder.add_row` drop.
#[derive(Debug, Clone, PartialEq)]
pub enum LinformRow {
    /// `coef_a`, `coef_b` or `cc` failed [`py_finite`]: no row was built.
    SpecSkipped,
    /// The row was built but its rhs or a coefficient failed [`py_finite`].
    Dropped,
    /// A usable `cols . coeffs <= rhs` row (zero coefficients kept).
    Row(Vec<usize>, Vec<f64>, f64),
}

/// The 4 McCormick rows of `w = A*B`, `A = a_const + a_coeffs . x[a_cols]` (and
/// `B` likewise), over the given factor enclosures `[a_lo, a_hi]`, `[b_lo, b_hi]`.
///
/// The core of [`bilinear_linform_rows`], which computes the enclosures from a box;
/// the cold build passes the interval-evaluated ones instead. Every float is
/// computed in the order `_emit_mccormick` used, so the rows are bit-identical to
/// that Python loop. `guard` is `outward_rounding.outward_rounding_enabled()`,
/// passed in so the Python build and this core cannot read the switch differently.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_linform_row_outcomes(
    a_cols: &[usize],
    a_coeffs: &[f64],
    a_const: f64,
    b_cols: &[usize],
    b_coeffs: &[f64],
    b_const: f64,
    w: usize,
    (a_lo, a_hi): (f64, f64),
    (b_lo, b_hi): (f64, f64),
    guard: bool,
) -> [LinformRow; 4] {
    // (coef_a, coef_b, cc, sign) — identical order/values to `_emit_mccormick`.
    let specs = [
        (b_lo, a_lo, -a_lo * b_lo, 1.0f64),
        (b_hi, a_hi, -a_hi * b_hi, 1.0),
        (b_lo, a_hi, -a_hi * b_lo, -1.0),
        (b_hi, a_lo, -a_lo * b_hi, -1.0),
    ];
    specs.map(|(coef_a, coef_b, cc, sign)| {
        // #2142: mirror `uniform_relax._finite` (finite AND |v| < _BIG = 1e19), so
        // the kernel skips exactly the rows `_emit_mccormick` skips on a box whose
        // partial-product enclosures reach 1e19 (the hull eps-perspective's
        // `yc^-1` chains). Every quantity tested is a product of box endpoints, so
        // on a spec admitted with no skipped row at its root box it never fires.
        if !(py_finite(coef_a) && py_finite(coef_b) && py_finite(cc)) {
            return LinformRow::SpecSkipped;
        }
        // Accumulate coefficients per column (a and b may share columns), plus w.
        // Column order in the emitted row: w, then a's columns, then any new b cols.
        let mut cols: Vec<usize> = Vec::with_capacity(1 + a_cols.len() + b_cols.len());
        let mut coeffs: Vec<f64> = Vec::with_capacity(cols.capacity());
        let idx_of = |cols: &mut Vec<usize>, coeffs: &mut Vec<f64>, col: usize| -> usize {
            if let Some(p) = cols.iter().position(|&c| c == col) {
                p
            } else {
                cols.push(col);
                coeffs.push(0.0);
                cols.len() - 1
            }
        };
        let pw = idx_of(&mut cols, &mut coeffs, w);
        coeffs[pw] += -sign;
        for (k, &ac) in a_coeffs.iter().enumerate() {
            let p = idx_of(&mut cols, &mut coeffs, a_cols[k]);
            coeffs[p] += sign * coef_a * ac;
        }
        for (k, &bc) in b_coeffs.iter().enumerate() {
            let p = idx_of(&mut cols, &mut coeffs, b_cols[k]);
            coeffs[p] += sign * coef_b * bc;
        }
        let rhs = -sign * (cc + coef_a * a_const + coef_b * b_const);
        // #956: outward guard sized from the two forms' enclosures — the exact
        // shape `_emit_mccormick` uses, so the cold build and this kernel emit the
        // same guarded row.
        let slack = if guard {
            ULP_GUARD
                * envelope_product_mag(
                    coef_a, coef_b, a_lo, a_hi, b_lo, b_hi, a_const, b_const, rhs,
                )
                .max(1.0)
        } else {
            0.0
        };
        let rhs = relaxed_rhs(rhs, slack);
        // #2142: mirror `_Builder.add_row`, which drops a row whose rhs or any
        // coefficient is non-finite or reaches `_BIG`.
        if !py_finite(rhs) || coeffs.iter().any(|&c| !py_finite(c)) {
            return LinformRow::Dropped;
        }
        LinformRow::Row(cols, coeffs, rhs)
    })
}

/// `uniform_relax._finite`: finite and strictly below the build's `_BIG = 1e19`.
#[inline]
pub fn py_finite(v: f64) -> bool {
    v.is_finite() && v.abs() < 1e19
}

/// Auxiliary bounds for `w = A * B` — the interval product of the two forms'
/// enclosures over the box. Mirrors `_interval_mul(interval(A), interval(B))`.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_linform_aux_bounds(
    a_cols: &[usize],
    a_coeffs: &[f64],
    a_const: f64,
    b_cols: &[usize],
    b_coeffs: &[f64],
    b_const: f64,
    box_lo: &[f64],
    box_hi: &[f64],
) -> (f64, f64) {
    let a = linform_interval(a_cols, a_coeffs, a_const, box_lo, box_hi);
    let b = linform_interval(b_cols, b_coeffs, b_const, box_lo, box_hi);
    bilinear_interval_aux_bounds(a, b)
}

/// [`bilinear_linform_aux_bounds`] of given enclosures of `A` and `B` (#2472).
pub fn bilinear_interval_aux_bounds(
    (a_lo, a_hi): (f64, f64),
    (b_lo, b_hi): (f64, f64),
) -> (f64, f64) {
    let p = [a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi];
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for v in p {
        if v.is_nan() {
            continue;
        }
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if lo > hi {
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        // #956: widened outward (see `bilinear_aux_bounds`).
        widen(lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::elementary::Elementary::{LogNormCdf, NormCdf};

    /// The rows of a signed power hold on its graph, also with 0 inside the box, and there each
    /// side comes near the graph: no split is needed to get an envelope.
    #[test]
    fn a_signed_power_has_rows_on_every_box() {
        let boxes = [
            (-3.0, 2.0),
            (-0.1, 9.0),
            (-40.0, 0.5),
            (0.0, 4.0),
            (-4.0, 0.0),
            (1.0, 2.0),
        ];
        let mut checked = 0;
        for p in [0.4, 0.9, 1.1, 1.852, 2.0, 5.0] {
            let atom = Univariate::SignedPower(SignedPower::new(p).unwrap());
            for (lo, hi) in boxes {
                // `w = atom(2 x - y)` with `2 x - y` in the box.
                let mut rows = Vec::new();
                let form = ([0, 1], [2.0, -1.0]);
                assert!(univariate_form_rows(
                    &form.0, &form.1, 0.0, 2, lo, hi, atom, &mut rows
                ));
                assert_eq!(rows.len(), 6, "p {p} [{lo}, {hi}]");
                let mut least = [f64::INFINITY; 2];
                for k in 0..=400 {
                    let t = lo + (hi - lo) * f64::from(k) / 400.0;
                    let x = [0.5 * t + 0.35, 0.7, atom.f(t)];
                    for (i, (cols, coeffs, rhs)) in rows.iter().enumerate() {
                        let act: f64 = cols.iter().zip(coeffs).map(|(&j, c)| c * x[j]).sum();
                        assert!(
                            act <= rhs + 1e-12 * (1.0 + act.abs()),
                            "p {p} [{lo}, {hi}] {t}"
                        );
                        least[i % 2] = least[i % 2].min(rhs - act);
                        checked += 1;
                    }
                }
                let size = atom.f(hi) - atom.f(lo);
                assert!(
                    least.iter().all(|l| *l <= 1e-2 * size),
                    "p {p} [{lo}, {hi}] {least:?}"
                );
            }
        }
        assert_eq!(checked, 6 * 6 * 6 * 401);
    }

    /// Every value over a half-open argument is in its range, and the range closes in
    /// where the function does.
    #[test]
    fn half_open_arguments_have_ranges() {
        use Univariate::*;
        let inf = f64::INFINITY;
        let atoms = [
            Sqrt,
            Exp,
            Expm1,
            Log,
            Log2,
            Log10,
            Tanh,
            Erf,
            Abs,
            XLogX,
            Sin,
            Cos,
            ScaledExp(2.0),
            ScaledExp(-3.0),
            Pow(-1.0),
            Pow(-2.0),
            Pow(0.5),
            Pow(-0.5),
            Pow(2.0),
            Pow(3.0),
            Pow(0.0),
        ];
        let mut checked = 0;
        for atom in atoms {
            for (lo, hi) in [
                (-inf, inf),
                (2.0, inf),
                (0.0, inf),
                (-1.0, inf),
                (-inf, -2.0),
            ] {
                let (a, b) = univariate_t_aux_bounds(lo, hi, atom);
                for k in -300..=300 {
                    let t = f64::from(k).signum() * (f64::from(k).abs() / 20.0).exp_m1();
                    let v = atom.f(t);
                    if lo <= t && t <= hi && v.is_finite() {
                        assert!(a <= v && v <= b, "{atom:?} [{lo}, {hi}]: f({t}) = {v}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 10_000, "{checked}");
        assert!(univariate_t_aux_bounds(1e6, inf, Pow(-1.0)).1 <= 1.1e-6);
        assert!(univariate_t_aux_bounds(-inf, -50.0, Exp).1 <= 1e-20);
        use crate::bnb::elementary::Elementary as E;
        for e in [E::Sigmoid, E::Softplus] {
            assert!(univariate_t_aux_bounds(-800.0, -750.0, Elementary(e)).1 > 0.0);
        }
        assert!(univariate_t_aux_bounds(3.0, inf, Sqrt).0 > 1.7);
    }

    fn lsq_residual(row: &(Vec<usize>, Vec<f64>, f64), x: &[f64]) -> f64 {
        row.0
            .iter()
            .zip(&row.1)
            .map(|(&j, &v)| v * x[j])
            .sum::<f64>()
            - row.2
    }

    /// A one-column form gives exactly `affine_square_rows`' rows (same order, same
    /// coefficients and rhs): the multi-column rows are that envelope, generalised.
    #[test]
    fn linform_square_rows_match_affine_square_rows_on_one_column() {
        let (lo, hi) = (vec![-1.5, 0.0], vec![2.5, 0.0]);
        for &(coeff, cst) in &[(1.0, 0.0), (-2.0, 0.75), (0.5, -3.0)] {
            let mut got = Vec::new();
            linform_square_rows(&[0], &[coeff], cst, 1, &lo, &hi, &mut got);
            let want = affine_square_rows(0, 1, coeff, cst, lo[0], hi[0]);
            assert_eq!(got.len(), 4);
            for (g, w) in got.iter().zip(want.iter()) {
                assert_eq!(g.0, vec![1, 0]);
                assert_eq!(g.1[0], w.coeffs[1]);
                assert!((g.1[1] - w.coeffs[0]).abs() <= 1e-15 * w.coeffs[0].abs().max(1.0));
                assert!(
                    (g.2 - w.rhs).abs() <= 1e-12 * w.rhs.abs().max(1.0),
                    "{g:?} {w:?}"
                );
            }
        }
    }

    /// Every row holds at every grid point of the box with `w = (x0 - 2*x2 + 1)^2`
    /// (soundness), the secant is tight at the form's interval ends, and the aux
    /// bounds contain the square's range. Counts its checks (CLAUDE.md §6).
    #[test]
    fn linform_square_rows_are_valid_on_a_grid() {
        let (cols, coeffs, cst) = ([0usize, 2], [1.0, -2.0], 1.0);
        let lo = vec![-1.0, 0.0, 0.5, 0.0];
        let hi = vec![3.0, 0.0, 2.0, 0.0];
        let mut rows = Vec::new();
        linform_square_rows(&cols, &coeffs, cst, 3, &lo, &hi, &mut rows);
        assert_eq!(rows.len(), 4);
        let (wlo, whi) = linform_square_aux_bounds(&cols, &coeffs, cst, &lo, &hi);
        let mut checks = 0usize;
        for a in 0..=40 {
            for b in 0..=40 {
                let x0 = lo[0] + (hi[0] - lo[0]) * a as f64 / 40.0;
                let x2 = lo[2] + (hi[2] - lo[2]) * b as f64 / 40.0;
                let t = x0 - 2.0 * x2 + 1.0;
                let x = [x0, 0.0, x2, t * t];
                for r in &rows {
                    assert!(lsq_residual(r, &x) <= 1e-9, "{r:?} violated at {x:?}");
                    checks += 1;
                }
                assert!(wlo <= t * t && t * t <= whi);
            }
        }
        assert!(checks > 6000, "{checks}");
        // t ranges over [-4, 3]: the secant is tight at both ends.
        let secant = &rows[0];
        for (x0, x2) in [(-1.0, 2.0), (3.0, 0.5)] {
            let t: f64 = x0 - 2.0 * x2 + 1.0;
            let x = [x0, 0.0, x2, t * t];
            assert!(lsq_residual(secant, &x).abs() <= 1e-9);
        }
    }

    /// A zero-width or unbounded form emits no rows (`_emit_1d`'s `_MIN_WIDTH`
    /// skip); `w` is then carried by its aux bounds alone.
    #[test]
    fn linform_square_rows_skip_degenerate_and_unbounded_forms() {
        let mut rows = Vec::new();
        linform_square_rows(
            &[0, 1],
            &[1.0, -1.0],
            0.0,
            2,
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &mut rows,
        );
        assert!(rows.is_empty());
        linform_square_rows(
            &[0, 1],
            &[1.0, -1.0],
            0.0,
            2,
            &[0.0, 0.0, 0.0],
            &[f64::INFINITY, 1.0, 0.0],
            &mut rows,
        );
        assert!(rows.is_empty());
        let (wlo, whi) =
            linform_square_aux_bounds(&[0, 1], &[1.0, -1.0], 0.0, &[0.0; 3], &[0.0; 3]);
        assert!(wlo <= 0.0 && 0.0 <= whi && whi < 1e-9);
    }

    fn sat(row: &EnvRow, x: &[f64], tol: f64) -> bool {
        row.residual(x) <= tol
    }

    /// Assert the #956 guard is the shipped default (ON) before an invariant test
    /// leans on it.
    ///
    /// This replaces a `static AtomicBool` seam that forced the guard on. All of
    /// `discopt-core`'s unit tests compile into ONE binary and share process state,
    /// so that store leaked into every later-scheduled test and silently made
    /// `DISCOPT_ENVELOPE_OUTWARD_ROUND=0` a no-op for them — a negative control that
    /// measures nothing (CLAUDE.md §6). Now that the guard ships ON there is nothing
    /// to force; a run that opts out simply skips, loudly, instead of pretending.
    fn guard_on() {
        if !super::outward_rounding_enabled() {
            panic!(
                "this test asserts the #956 guard's invariant and the guard is off; \
                 unset DISCOPT_ENVELOPE_OUTWARD_ROUND to run it"
            );
        }
    }

    /// Assert an auxiliary bound pair reproduces the Python reference, allowing the
    /// #956 outward guard: the widened box must CONTAIN the reference and differ
    /// from it by at most the ulp-scaled guard, on the outward side only.
    fn assert_aux_widened(got: (f64, f64), expect: (f64, f64)) {
        let g = outward_slack(expect.0.abs().max(expect.1.abs()));
        assert!(
            got.0 <= expect.0 && got.0 >= expect.0 - g - 1e-15,
            "aux lo {} not an outward rounding of {} (guard {g:e})",
            got.0,
            expect.0
        );
        assert!(
            got.1 >= expect.1 && got.1 <= expect.1 + g + 1e-15,
            "aux hi {} not an outward rounding of {} (guard {g:e})",
            got.1,
            expect.1
        );
    }

    // Compare an EnvRow's (coeffs..., rhs) against a Python-reference tuple.
    fn assert_row_eq(r: &EnvRow, expect_coeffs: &[f64], expect_rhs: f64) {
        assert_eq!(r.nnz, expect_coeffs.len(), "nnz mismatch");
        for k in 0..r.nnz {
            assert!(
                (r.coeffs[k] - expect_coeffs[k]).abs() < 1e-12,
                "coeff[{k}] {} != {}",
                r.coeffs[k],
                expect_coeffs[k]
            );
        }
        // Coefficients are still exact; the rhs carries the #956 outward guard, so it
        // must reproduce the reference from the OUTWARD side only, by at most an
        // ulp-scaled amount (`1e-13` relative dominates the guard on these fixtures).
        let tol = 1e-12 + 1e-13 * expect_rhs.abs();
        assert!(
            r.rhs >= expect_rhs - 1e-12,
            "rhs {} moved INWARD of the reference {}",
            r.rhs,
            expect_rhs
        );
        assert!(
            r.rhs <= expect_rhs + tol,
            "rhs {} != {} (beyond the outward guard {tol:e})",
            r.rhs,
            expect_rhs
        );
    }

    // --- Differential fixtures: EXACT numeric equality vs the Python reference
    //     (generated from incremental_mccormick's _bilinear_rows / _monomial_rows /
    //     _affine_square_rows). This is the bound-neutrality gate at the formula
    //     level: the ported patcher must reproduce the cold build row-for-row. ---

    #[test]
    fn bilinear_matches_python_reference() {
        // _bilinear_rows(0,1,2,-1,3,2,5)
        let rows = bilinear_rows(0, 1, 2, -1.0, 3.0, 2.0, 5.0);
        assert_row_eq(&rows[0], &[2.0, -1.0, -1.0], -2.0);
        assert_row_eq(&rows[1], &[5.0, 3.0, -1.0], 15.0);
        assert_row_eq(&rows[2], &[-5.0, 1.0, 1.0], 5.0);
        assert_row_eq(&rows[3], &[-2.0, -3.0, 1.0], -6.0);
        assert_aux_widened(bilinear_aux_bounds(-1.0, 3.0, 2.0, 5.0), (-5.0, 15.0));
    }

    #[test]
    fn monomial_p2_matches_python_reference() {
        // _monomial_rows(-2,3,2)  (the plain square, 4-row midpoint-tangent form)
        let rows = monomial_rows(0, 1, -2.0, 3.0, 2);
        assert_row_eq(&rows[0], &[-4.0, -1.0], 4.0);
        assert_row_eq(&rows[1], &[1.0, -1.0], 0.25);
        assert_row_eq(&rows[2], &[6.0, -1.0], 9.0);
        assert_row_eq(&rows[3], &[-1.0, 1.0], 6.0);
        // `[-2, 3]` STRADDLES zero, so the aux enclosure of `x^2` is `[0, 9]`, not the
        // endpoint range `[4, 9]`. This line asserted `(4.0, 9.0)` — it encoded the
        // defect it was named after checking, and `_monomial_aux_bounds(-2, 3, 2)`
        // returns `(-3.55e-15, 9.0)`. The old bound pinned the aux column above every
        // `|x| < 2`, which `assemble_node_lp` intersects tighten-only into the column.
        assert_aux_widened(monomial_aux_bounds(-2.0, 3.0, 2), (0.0, 9.0));
    }

    #[test]
    fn monomial_p3_matches_python_reference() {
        // _monomial_rows(1,4,3) — convex (li>=0)
        let rows = monomial_rows(0, 1, 1.0, 4.0, 3);
        assert_row_eq(&rows[0], &[3.0, -1.0], 2.0);
        assert_row_eq(&rows[1], &[18.75, -1.0], 31.25);
        assert_row_eq(&rows[2], &[48.0, -1.0], 128.0);
        assert_row_eq(&rows[3], &[-21.0, 1.0], -20.0);
        assert_aux_widened(monomial_aux_bounds(1.0, 4.0, 3), (1.0, 64.0));
    }

    #[test]
    fn monomial_p3_negative_box_matches_python_reference() {
        // _monomial_rows(-4,-1,3) — concave (p odd, ui<=0): roles flip
        let rows = monomial_rows(0, 1, -4.0, -1.0, 3);
        assert_row_eq(&rows[0], &[-48.0, 1.0], 128.0);
        assert_row_eq(&rows[1], &[-18.75, 1.0], 31.25);
        assert_row_eq(&rows[2], &[-3.0, 1.0], 2.0);
        assert_row_eq(&rows[3], &[21.0, -1.0], -20.0);
    }

    #[test]
    fn monomial_degenerate_box_matches_python_reference() {
        // _monomial_rows(2,2,2) — pinned variable: secant collapses to endpoint tangent
        let rows = monomial_rows(0, 1, 2.0, 2.0, 2);
        assert_row_eq(&rows[0], &[4.0, -1.0], 4.0);
        assert_row_eq(&rows[1], &[4.0, -1.0], 4.0);
        assert_row_eq(&rows[2], &[4.0, -1.0], 4.0);
        assert_row_eq(&rows[3], &[-4.0, 1.0], -4.0);
    }

    #[test]
    fn affine_square_matches_python_reference() {
        // _affine_square_rows(2,-1,-2,3)
        let rows = affine_square_rows(0, 1, 2.0, -1.0, -2.0, 3.0);
        assert_row_eq(&rows[0], &[0.0, 1.0], 25.0);
        assert_row_eq(&rows[1], &[-20.0, -1.0], 15.0);
        assert_row_eq(&rows[2], &[0.0, -1.0], 0.0);
        assert_row_eq(&rows[3], &[20.0, -1.0], 35.0);
        assert_aux_widened(affine_square_aux_bounds(2.0, -1.0, -2.0, 3.0), (0.0, 25.0));
    }

    #[test]
    fn sqrt_bare_matches_emit_1d_reference() {
        // _emit_1d(sqrt, t=x, [1,4], concave): bare sqrt(x), col x=0, col w=1.
        let rows = univariate_rows(0, 1, 1.0, 0.0, 1.0, 4.0, Univariate::Sqrt).unwrap();
        assert_row_eq(&rows[0], &[0.333333333333, -1.0], -0.666666666667); // secant
        assert_row_eq(&rows[1], &[-0.5, 1.0], 0.5); // tangent @ t_lo=1
        assert_row_eq(&rows[2], &[-0.316227766017, 1.0], 0.790569415042); // tangent @ mid=2.5
        assert_row_eq(&rows[3], &[-0.25, 1.0], 1.0); // tangent @ t_hi=4
        assert_aux_widened(sqrt_aux_bounds(1.0, 0.0, 1.0, 4.0).unwrap(), (1.0, 2.0));
    }

    #[test]
    fn sqrt_affine_matches_emit_1d_reference() {
        // _emit_1d(sqrt, t=2x+1, x in [1,4] -> t in [3,9], concave).
        let rows = univariate_rows(0, 1, 2.0, 1.0, 1.0, 4.0, Univariate::Sqrt).unwrap();
        assert_row_eq(&rows[0], &[0.422649730810, -1.0], -1.309401076759); // secant
        assert_row_eq(&rows[1], &[-0.577350269190, 1.0], 1.154700538379); // tangent @ t_lo=3
        assert_row_eq(&rows[2], &[-0.408248290464, 1.0], 1.428869016624); // tangent @ mid=6
        assert_row_eq(&rows[3], &[-0.333333333333, 1.0], 1.666666666667); // tangent @ t_hi=9
    }

    /// Degenerate/undefined boxes yield no tight rows (aux floor only), matching
    /// `_emit_1d`'s `tight = False` return.
    #[test]
    fn sqrt_degenerate_or_undefined_yields_none() {
        // pinned base box (width 0)
        assert!(univariate_rows(0, 1, 1.0, 0.0, 2.0, 2.0, Univariate::Sqrt).is_none());
        // base dips below zero -> sqrt undefined at the low endpoint
        assert!(univariate_rows(0, 1, 1.0, 0.0, -1.0, 4.0, Univariate::Sqrt).is_none());
        assert!(sqrt_aux_bounds(1.0, 0.0, -1.0, 4.0).is_none());
    }

    /// #2423: `sqrt` on a box whose base reaches `t = 0` has no tangent there
    /// (`f'(0) = +inf`); the slot is the vacuous `0 <= 0` row `_emit_1d` holds,
    /// not an infinite coefficient with a NaN rhs. The other three rows are the
    /// ordinary secant and tangents and stay valid on the box.
    #[test]
    fn sqrt_vertical_tangent_at_zero_is_vacuous() {
        let rows = univariate_rows(0, 1, 1.0, 0.0, 0.0, 4.0, Univariate::Sqrt).unwrap();
        assert_eq!(rows[1].nnz, 0, "tangent at t = 0 must be the vacuous slot");
        assert_eq!(rows[1].rhs, 0.0);
        assert_row_eq(&rows[0], &[0.5, -1.0], 0.0); // secant w >= t/2
        assert_row_eq(&rows[3], &[-0.25, 1.0], 1.0); // tangent @ t_hi=4
        for r in [&rows[0], &rows[2], &rows[3]] {
            assert!(r.coeffs.iter().chain([&r.rhs]).all(|v| v.is_finite()));
            for a in 0..=40 {
                let t = 4.0 * (a as f64) / 40.0;
                let lhs = r.coeffs[0] * t + r.coeffs[1] * t.sqrt();
                assert!(
                    lhs <= r.rhs + 1e-12,
                    "row {r:?} cuts (t, sqrt t) at t = {t}"
                );
            }
        }
    }

    /// Concave sqrt hull validly contains w = sqrt(t) over the box, and the secant
    /// underestimates while the tangents overestimate.
    #[test]
    fn sqrt_hull_valid_and_two_sided() {
        let (coeff, cst, x_lo, x_hi) = (2.0, 1.0, 1.0, 4.0);
        let rows = univariate_rows(0, 1, coeff, cst, x_lo, x_hi, Univariate::Sqrt).unwrap();
        let n = 20;
        for a in 0..=n {
            let xi = x_lo + (x_hi - x_lo) * (a as f64) / (n as f64);
            let w = (coeff * xi + cst).sqrt();
            let x = [xi, w];
            for r in &rows {
                assert!(
                    sat(r, &x, 1e-9),
                    "sqrt true point {xi} cut: residual {}",
                    r.residual(&x)
                );
            }
        }
    }

    // --- #2420: the kind-5 atoms vs the Python `_emit_1d` reference. ----------
    //
    // Each fixture is the row block `build_uniform_relaxation(skip_separable_floor,
    // skip_convex_lift)` emits for `w == f(coeff*x + cst)` on the stated box,
    // printed with `repr` (guard included); order secant, tangent @ t_lo, @ mid,
    // @ t_hi. Coefficients `(x, w)`. Checked to 1e-12 relative: the libm `exp`/
    // `ln`/`tanh` may differ from numpy's in the last bit.

    /// The form path widens the argument interval outward before taking the image,
    /// so its aux enclosure holds the Python one and exceeds it only by rounding.
    fn assert_aux_encloses(got: (f64, f64), expect: (f64, f64)) {
        let tol = |v: f64| 1e-13 * (1.0 + v.abs());
        assert!(
            got.0 <= expect.0 && got.0 >= expect.0 - tol(expect.0),
            "aux lo {} vs {}",
            got.0,
            expect.0
        );
        assert!(
            got.1 >= expect.1 && got.1 <= expect.1 + tol(expect.1),
            "aux hi {} vs {}",
            got.1,
            expect.1
        );
    }

    /// Aux enclosure of `atom(t)` over a form's box, `None` when both ends are
    /// open (the atom undefined on part of the box). Adapts #2420's form tests to
    /// [`univariate_t_aux_bounds`] (the merge kept #2421's API).
    fn univariate_form_aux_bounds(
        atom: Univariate,
        cols: &[usize],
        coeffs: &[f64],
        cst: f64,
        lo: &[f64],
        hi: &[f64],
    ) -> Option<(f64, f64)> {
        let (t_lo, t_hi) = affine_form_interval(cols, coeffs, cst, lo, hi);
        let (a, b) = univariate_t_aux_bounds(t_lo, t_hi, atom);
        (a.is_finite() || b.is_finite()).then_some((a, b))
    }

    /// [`univariate_form_rows`] over a box of the form's columns, its non-vacuous
    /// rows only (#2420's form tests read the rows a box emits).
    #[allow(clippy::too_many_arguments)]
    fn form_rows_box(
        cols: &[usize],
        coeffs: &[f64],
        cst: f64,
        w: usize,
        lo: &[f64],
        hi: &[f64],
        atom: Univariate,
        out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>,
    ) {
        let (t_lo, t_hi) = affine_form_interval(cols, coeffs, cst, lo, hi);
        let mut all = Vec::new();
        univariate_form_rows(cols, coeffs, cst, w, t_lo, t_hi, atom, &mut all);
        // Rows sorted by column (#2421 emits `w` first, #2420 last).
        out.extend(
            all.into_iter()
                .filter(|(c, _, _)| !c.is_empty())
                .map(|(c, v, r)| {
                    let mut z: Vec<(usize, f64)> = c.into_iter().zip(v).collect();
                    z.sort_by_key(|&(j, _)| j);
                    let (c, v): (Vec<usize>, Vec<f64>) = z.into_iter().unzip();
                    (c, v, r)
                }),
        );
    }

    /// Single-column aux enclosure through the form API.
    fn aux1(atom: Univariate, coeff: f64, cst: f64, lo: f64, hi: f64) -> Option<(f64, f64)> {
        univariate_form_aux_bounds(atom, &[0], &[coeff], cst, &[lo], &[hi])
    }

    /// The form rows of a one-column form are the single-column rows (vacuous
    /// slots omitted), to rounding.
    #[test]
    fn form_rows_of_one_column_are_the_univariate_rows() {
        let cases = [
            (Univariate::Exp, 2.0, 1.0, 0.0, 1.0),
            (Univariate::Log, -1.5, 9.0, 0.5, 3.0),
            (Univariate::XLogX, 1.0, 0.0, 0.0, 1.0),
            (Univariate::Tanh, 0.5, -2.0, -6.0, 3.0),
            (Univariate::Exp, 1.0, 0.0, 0.0, 50.0),
        ];
        let mut n = 0;
        for (atom, c, k, lo, hi) in cases {
            let mut out = Vec::new();
            form_rows_box(&[0], &[c], k, 1, &[lo], &[hi], atom, &mut out);
            let single: Vec<EnvRow> = univariate_rows(0, 1, c, k, lo, hi, atom)
                .map(|r| r.into_iter().filter(|r| r.nnz > 0).collect())
                .unwrap_or_default();
            assert_eq!(out.len(), single.len(), "{atom:?}");
            // The form path relaxes over the OUTWARD-rounded argument interval, so
            // its rows agree with the single-column rows to rounding, not bits.
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs()));
            for (f, r) in out.iter().zip(single.iter()) {
                assert_eq!(f.0, vec![0, 1]);
                assert!(
                    close(f.1[0], r.coeffs[0]),
                    "{atom:?} {} vs {}",
                    f.1[0],
                    r.coeffs[0]
                );
                assert!(close(f.1[1], r.coeffs[1]), "{atom:?}");
                assert!(close(f.2, r.rhs), "{atom:?} rhs {} vs {}", f.2, r.rhs);
                n += 1;
            }
        }
        assert!(n >= 12, "compared only {n} rows");
    }

    /// `log(x0 + 2 x1)` and `xlogx(3 - x0 + x1)`: every form row holds at points of
    /// the graph over a 2-D grid, and the aux enclosure contains every value.
    #[test]
    fn form_rows_hold_on_a_two_column_grid() {
        let cases = [
            (Univariate::Log, [1.0, 2.0], 0.0, [0.5, 0.1], [2.0, 3.0]),
            (Univariate::XLogX, [-1.0, 1.0], 3.0, [0.0, 0.0], [2.0, 4.0]),
            (Univariate::Exp, [0.5, -0.25], 1.0, [-3.0, -2.0], [4.0, 6.0]),
            (Univariate::Tanh, [1.0, 1.0], 0.0, [0.1, 0.2], [1.5, 2.5]),
        ];
        let mut n_checked = 0;
        for (atom, a, k, lo, hi) in cases {
            let mut out = Vec::new();
            form_rows_box(&[0, 1], &a, k, 2, &lo, &hi, atom, &mut out);
            assert_eq!(out.len(), 4, "{atom:?} emitted {} rows", out.len());
            let (alo, ahi) = univariate_form_aux_bounds(atom, &[0, 1], &a, k, &lo, &hi).unwrap();
            for i in 0..=40 {
                for j in 0..=40 {
                    let x0 = lo[0] + (hi[0] - lo[0]) * (i as f64) / 40.0;
                    let x1 = lo[1] + (hi[1] - lo[1]) * (j as f64) / 40.0;
                    let wv = atom.f(k + a[0] * x0 + a[1] * x1);
                    let pt = [x0, x1, wv];
                    for (rc, rv, rhs) in &out {
                        let lhs: f64 = rc.iter().zip(rv).map(|(&c, &v)| v * pt[c]).sum();
                        assert!(lhs <= *rhs, "{atom:?} cuts ({x0}, {x1}): {lhs} > {rhs}");
                        n_checked += 1;
                    }
                    assert!(alo <= wv && wv <= ahi, "{atom:?} aux misses {wv}");
                }
            }
        }
        assert!(n_checked > 20_000, "checked only {n_checked}");
    }

    #[test]
    fn exp_affine_matches_emit_1d_reference() {
        let rows = univariate_rows(0, 1, 2.0, 1.0, 0.0, 1.0, Univariate::Exp).unwrap();
        assert_row_rel(&rows[0], &[-17.367255094728634, 1.0], 2.7182818284592507);
        assert_row_rel(&rows[1], &[5.43656365691809, -1.0], -2.718281828458926);
        assert_row_rel(
            &rows[2],
            &[14.778112197861306, -1.0],
            1.7991567815624276e-13,
        );
        assert_row_rel(&rows[3], &[40.17107384637537, -1.0], 20.085536923188137);
        assert_aux_encloses(
            aux1(Univariate::Exp, 2.0, 1.0, 0.0, 1.0).unwrap(),
            (2.7182818284590446, 20.08553692318769),
        );
    }

    #[test]
    fn log_affine_matches_emit_1d_reference() {
        let rows = univariate_rows(0, 1, 2.0, 1.0, 1.0, 4.0, Univariate::Log).unwrap();
        assert_row_rel(&rows[0], &[0.3662040962227031, -1.0], -0.7324081924453897);
        assert_row_rel(&rows[1], &[-0.6666666666666667, 1.0], 0.43194562200146414);
        assert_row_rel(&rows[2], &[-0.33333333333333326, 1.0], 0.9584261358947391);
        assert_row_rel(&rows[3], &[-0.22222222222222213, 1.0], 1.3083356884473472);
        assert_aux_encloses(
            aux1(Univariate::Log, 2.0, 1.0, 1.0, 4.0).unwrap(),
            (1.0986122886681093, 2.19722457733622),
        );
    }

    #[test]
    fn xlogx_matches_emit_1d_reference() {
        // `dm.xlogx(x)`, x in [0.1, 2]: the box holds the minimum at 1/e.
        let rows = univariate_rows(0, 1, 1.0, 0.0, 0.1, 2.0, Univariate::XLogX).unwrap();
        assert_row_rel(&rows[0], &[-0.8508173002206817, 1.0], -0.3153402393214606);
        assert_row_rel(&rows[1], &[-1.3025850929940455, -1.0], 0.10000000000001454);
        assert_row_rel(&rows[2], &[1.0487901641694322, -1.0], 1.0500000000000165);
        assert_row_rel(&rows[3], &[1.6931471805599454, -1.0], 2.000000000000024);
        assert_aux_encloses(
            aux1(Univariate::XLogX, 1.0, 0.0, 0.1, 2.0).unwrap(),
            (-0.3678794411714427, 1.3862943611198921),
        );
    }

    #[test]
    fn tanh_both_signs_match_emit_1d_reference() {
        let rows = univariate_rows(0, 1, 1.0, 0.0, 0.5, 2.0, Univariate::Tanh).unwrap();
        assert_row_rel(&rows[0], &[0.3346069485438714, -1.0], -0.2948136829880672);
        assert_row_rel(&rows[1], &[-0.7864477329659274, 1.0], 0.06889329077705529);
        assert_row_rel(&rows[2], &[-0.28041486618043265, 1.0], 0.4977650572319792);
        assert_row_rel(&rows[3], &[-0.07065082485316443, 1.0], 0.8227259303694949);
        let rows = univariate_rows(0, 1, 2.0, 0.0, -1.0, -0.25, Univariate::Tanh).unwrap();
        assert_row_rel(&rows[0], &[-0.6692138970877427, 1.0], -0.29481368298806715);
        assert_row_rel(&rows[1], &[0.1413016497063284, -1.0], 0.8227259303694954);
        assert_row_rel(&rows[2], &[0.5608297323608649, -1.0], 0.4977650572319795);
        assert_row_rel(&rows[3], &[1.572895465931855, -1.0], 0.06889329077705529);
        assert_aux_encloses(
            aux1(Univariate::Tanh, 2.0, 0.0, -1.0, -0.25).unwrap(),
            (-0.964027580075818, -0.46211715726000924),
        );
    }

    /// sin/cos: the curvature verdict is read off the sound enclosure of `-f`
    /// (`_curv_sin`/`_curv_cos`), the aux bound is that enclosure. Fixtures printed
    /// from the Python build of `sin(x)` / `cos(2x + 1)`.
    #[test]
    fn sin_cos_match_emit_1d_reference() {
        let rows = univariate_rows(0, 1, 1.0, 0.0, 0.2, 2.5, Univariate::Sin).unwrap();
        assert_row_rel(&rows[0], &[0.17382731013430233, -1.0], -0.1639038687681965);
        assert_row_rel(&rows[1], &[-0.9800665778412416, 1.0], 0.002656015226823726);
        assert_row_rel(&rows[2], &[-0.2190066870930415, 1.0], 0.6800643302510595);
        assert_row_rel(&rows[3], &[0.8011436155469337, 1.0], 2.6013311829713093);
        assert_aux_encloses(
            aux1(Univariate::Sin, 1.0, 0.0, 0.2, 2.5).unwrap(),
            (0.19866933079506122, 1.0),
        );
        let rows = univariate_rows(0, 1, 2.0, 1.0, 0.5, 1.4, Univariate::Cos).unwrap();
        assert_row_rel(&rows[0], &[0.416467639296971, 1.0], -0.20791301689864963);
        assert_row_rel(&rows[1], &[-1.8185948536513636, -1.0], -0.4931505902785194);
        assert_row_rel(&rows[2], &[-0.47849865842796396, -1.0], 0.5163844396430336);
        assert_row_rel(&rows[3], &[1.2237157818854392, -1.0], 2.5041698065540534);
        let rows = univariate_rows(0, 1, 1.0, 0.0, 3.5, 6.0, Univariate::Sin).unwrap();
        assert_row_rel(&rows[0], &[-0.02854709179627759, 1.0], -0.45069804897658783);
        assert_row_rel(&rows[1], &[-0.9364566872907963, -1.0], -2.9268151778281357);
        assert_row_rel(&rows[2], &[0.03760215288797655, -1.0], 1.1779030151932728);
        assert_row_rel(&rows[3], &[0.960170286650366, -1.0], 6.040437218101165);
        // Straddling a zero of sin: no verdict, no rows.
        assert!(univariate_rows(0, 1, 1.0, 0.0, 2.0, 4.0, Univariate::Sin).is_none());
        // The enclosure holds both extrema it straddles.
        let e = fbbt::interval_sin(&fbbt::Interval::new(-0.5, 7.0));
        assert_eq!((e.lo, e.hi), (-1.0, 1.0));
    }

    /// Where `_emit_1d` emits nothing (no curvature verdict, a degenerate box, an
    /// endpoint outside the domain or past `_BIG`), so does the kernel; and the
    /// aux enclosure refuses a box that reaches out of the atom's domain, which
    /// `UniTerm::t_interval` has cut off by then.
    #[test]
    fn kind5_atoms_decline_where_emit_1d_does() {
        // tanh straddling its inflection: `_curv_by_sign` abstains.
        assert!(univariate_rows(0, 1, 1.0, 0.0, -1.0, 2.0, Univariate::Tanh).is_none());
        // log / xlogx below their domain; log at the pole.
        assert!(univariate_rows(0, 1, 1.0, 0.0, -1.0, 2.0, Univariate::Log).is_none());
        assert!(univariate_rows(0, 1, 1.0, 0.0, 0.0, 2.0, Univariate::Log).is_none());
        assert!(univariate_rows(0, 1, 1.0, 0.0, -1.0, 2.0, Univariate::XLogX).is_none());
        // exp(50) > _BIG = 1e19: `_finite(flo, fhi)` fails.
        assert!(univariate_rows(0, 1, 1.0, 0.0, 0.0, 50.0, Univariate::Exp).is_none());
        // pinned box.
        assert!(univariate_rows(0, 1, 1.0, 0.0, 2.0, 2.0, Univariate::Exp).is_none());
        // The logarithm has no least value on `[0, 2]`, but a largest one (#2942).
        let (lo, hi) = aux1(Univariate::Log, 1.0, 0.0, 0.0, 2.0).unwrap();
        assert!(lo == f64::NEG_INFINITY && hi >= 2f64.ln() && hi < 2f64.ln() + 1e-12);
        assert!(aux1(Univariate::XLogX, 1.0, 0.0, -0.5, 2.0).is_none());
        // A half-open box has no rows, but it has a range (#2610).
        let (lo, hi) = aux1(Univariate::Exp, 1.0, 0.0, f64::NEG_INFINITY, 1.0).unwrap();
        assert!(lo == 0.0 && (hi - 1f64.exp()).abs() < 1e-12);
    }

    /// xlogx on a box starting at its closed edge 0: the secant through (0, 0)
    /// stands and the vertical tangent at 0 is a vacuous row (`_tangent_row` drops
    /// it, `_xlogx_prime(0) = -inf`).
    #[test]
    fn xlogx_vertical_tangent_at_zero_is_vacuous() {
        let rows = univariate_rows(0, 1, 1.0, 0.0, 0.0, 1.0, Univariate::XLogX).unwrap();
        assert_eq!(rows[1].nnz, 0);
        assert_eq!(rows[1].rhs, 0.0);
        assert_eq!(rows[0].nnz, 2);
        assert_eq!(rows[2].nnz, 2);
        assert_eq!(rows[3].nnz, 2);
    }

    /// Soundness on a grid of boxes: no row cuts a point of the graph, and the aux
    /// enclosure holds every value, for each atom over boxes of both signs, wide
    /// and narrow, and with large magnitudes (the #956 guard's regime).
    #[test]
    fn kind5_hull_and_aux_contain_the_graph() {
        let signed = |p| Univariate::SignedPower(SignedPower::new(p).unwrap());
        let boxes: [(Univariate, f64, f64, f64, f64); 25] = [
            (Univariate::Exp, 1.0, 0.0, -3.0, 2.0),
            (Univariate::Exp, -0.5, 2.0, -40.0, 10.0),
            (Univariate::Exp, 1.0, 0.0, 30.0, 43.0),
            (Univariate::Log, 1.0, 0.0, 1e-7, 0.5),
            (Univariate::Log, 3.0, -1.0, 1.0, 1e6),
            (Univariate::XLogX, 1.0, 0.0, 1e-7, 0.5),
            (Univariate::XLogX, 1.0, 0.0, 0.2, 40.0),
            (Univariate::XLogX, -2.0, 5.0, 0.0, 2.4),
            (Univariate::Tanh, 1.0, 0.0, 0.0, 5.0),
            (Univariate::Erf, 1.0, 0.0, 0.0, 5.0),
            (Univariate::Erf, 0.7, 1.0, -9.0, -2.0),
            (Univariate::Tanh, 1.0, 0.0, -9.0, -1e-3),
            (Univariate::Tanh, 0.1, 3.0, -20.0, 100.0),
            (Univariate::Tanh, 1.0, 0.0, 1e-9, 2e-9),
            (Univariate::Sin, 1.0, 0.0, 0.1, 3.0),
            (Univariate::Sin, -2.0, 1.0, 1.0, 2.5),
            (Univariate::Cos, 1.0, 0.0, -1.5, 1.5),
            (Univariate::Cos, 0.5, 100.0, -3.0, 3.0),
            (Univariate::Elementary(NormCdf), 1.0, 0.0, -38.0, 0.0),
            (Univariate::Elementary(NormCdf), 1.0, 0.0, 0.0, 9.0),
            (Univariate::Elementary(LogNormCdf), 1.0, 0.0, -38.0, 9.0),
            (Univariate::Elementary(LogNormCdf), 2.0, -1e3, -1e3, 400.0),
            (signed(1.852), 1.0, 0.0, 0.0, 9.0),
            (signed(1.852), -2.0, 1.0, 0.5, 40.0),
            (signed(0.4), 1.0, 0.0, 1e-3, 9.0),
        ];
        let mut n_checked = 0;
        for &(atom, coeff, cst, li, ui) in &boxes {
            let rows = univariate_rows(0, 1, coeff, cst, li, ui, atom);
            let aux = aux1(atom, coeff, cst, li, ui);
            let n = 400;
            for a in 0..=n {
                let xi = li + (ui - li) * (a as f64) / (n as f64);
                let w = atom.f(coeff * xi + cst);
                assert!(w.is_finite(), "{atom:?} at {xi}");
                let x = [xi, w];
                if let Some(rows) = rows {
                    for r in &rows {
                        assert!(
                            r.residual(&x) <= 0.0,
                            "{atom:?} [{li}, {ui}] true point {xi} cut: residual {}",
                            r.residual(&x)
                        );
                        n_checked += 1;
                    }
                }
                let (lo, hi) = aux.expect("aux enclosure on a finite in-domain box");
                assert!(
                    lo <= w && w <= hi,
                    "{atom:?} aux [{lo}, {hi}] misses {w} at {xi}"
                );
            }
        }
        assert!(n_checked > 10_000, "the grid checked only {n_checked} rows");
    }

    /// #2420 composition: every `UniTerm` power / sqrt row over a form `t = a*x +
    /// cst` holds at every point of the box with `w = f(t)` -- including the
    /// odd-power S-hull on boxes straddling 0, and negative powers away from the
    /// pole. Boxes are in `x`; `a < 0` flips the form.
    #[test]
    fn form_power_and_sqrt_rows_contain_the_graph() {
        let atoms = [
            Univariate::Pow(2.0),
            Univariate::Pow(3.0),
            Univariate::Pow(4.0),
            Univariate::Pow(5.0),
            Univariate::Pow(-1.0),
            Univariate::Pow(-2.0),
            Univariate::Pow(-3.0),
            Univariate::Sqrt,
        ];
        let forms = [(1.0, 0.0), (-2.0, 0.5), (0.5, -1.25)];
        let boxes = [
            (-3.0, 2.0),
            (-0.7, 4.1),
            (0.3, 5.0),
            (-6.0, -0.2),
            (1e-3, 1e3),
        ];
        let (mut checks, mut hull_boxes) = (0usize, 0usize);
        for &atom in &atoms {
            for &(a, cst) in &forms {
                for &(lo, hi) in &boxes {
                    let mut rows = Vec::new();
                    form_rows_box(&[0], &[a], cst, 1, &[lo, 0.0], &[hi, 0.0], atom, &mut rows);
                    let (ta, tb) = (a * lo + cst, a * hi + cst);
                    if let Univariate::Pow(p) = atom {
                        if p >= 3.0 && p % 2.0 == 1.0 && ta.min(tb) < 0.0 && 0.0 < ta.max(tb) {
                            assert_eq!(rows.len(), 2, "{atom:?} {a} {cst} {lo} {hi}");
                            hull_boxes += 1;
                        }
                    }
                    for k in 0..=400 {
                        let x = lo + (hi - lo) * (k as f64) / 400.0;
                        let t = a * x + cst;
                        let w = atom.f(t);
                        if !w.is_finite() {
                            continue;
                        }
                        for (rc, rv, rhs) in &rows {
                            let pt = [x, w];
                            let lhs: f64 = rc.iter().zip(rv).map(|(&c, &v)| v * pt[c]).sum();
                            let tol = 1e-9 * (1.0 + rhs.abs() + w.abs());
                            assert!(
                                lhs <= rhs + tol,
                                "{atom:?} a={a} cst={cst} [{lo},{hi}] x={x}"
                            );
                            checks += 1;
                        }
                    }
                }
            }
        }
        assert!(hull_boxes >= 6, "{hull_boxes}");
        assert!(checks > 50_000, "{checks}");
    }

    /// #2420: the `t`-space odd hull with a constant only shifts the right-hand
    /// side (`odd_power_hull_facets`, `(k, cw, rhs)` with `k = -sign * m`).
    #[test]
    fn odd_power_hull_t_with_a_constant_shifts_the_rhs_only() {
        let (lo, hi, p) = (-1.5, 2.25, 3);
        let [u0, o0] = odd_power_hull_facets(p, lo, hi, 0.0).unwrap();
        let [u1, o1] = odd_power_hull_facets(p, lo, hi, 0.75).unwrap();
        assert_eq!((u0.0, u0.1, o0.0, o0.1), (u1.0, u1.1, o1.0, o1.1));
        // rhs = sign * (ft0 - m t0 + m cst): the constant moves it by -k * cst, up
        // to the #956 outward guard.
        assert!((u1.2 - u0.2 - (-u0.0) * 0.75).abs() < 1e-9);
        assert!((o1.2 - o0.2 - (-o0.0) * 0.75).abs() < 1e-9);
    }

    // --- #2142: `Univariate::Pow` vs the Python `_emit_1d` reference. -----------
    //
    // Reference rows produced by `uniform_relax._emit_1d` with `_pow_curv`'s verdict
    // and `f = t**p`, `f' = p*t**(p-1)` (the exact lambdas `_factor_value` passes),
    // printed with `repr` so the values are the build's own doubles, guard included.
    // Row order is `_emit_1d`'s: secant, tangent @ t_lo, @ mid, @ t_hi.

    /// Relative-tolerance row check for fixtures whose magnitudes reach 1e16, where
    /// `assert_row_eq`'s absolute coefficient tolerance would be meaningless.
    fn assert_row_rel(r: &EnvRow, expect_coeffs: &[f64], expect_rhs: f64) {
        assert_eq!(r.nnz, expect_coeffs.len(), "nnz mismatch");
        for k in 0..r.nnz {
            let tol = 1e-12 * (1.0 + expect_coeffs[k].abs());
            assert!(
                (r.coeffs[k] - expect_coeffs[k]).abs() <= tol,
                "coeff[{k}] {} != {}",
                r.coeffs[k],
                expect_coeffs[k]
            );
        }
        let tol = 1e-12 * (1.0 + expect_rhs.abs());
        assert!(
            (r.rhs - expect_rhs).abs() <= tol,
            "rhs {} != {expect_rhs}",
            r.rhs
        );
    }

    #[test]
    fn pow_neg1_bare_matches_emit_1d_reference() {
        // t = x over [1, 4]: convex, decreasing.
        let rows = univariate_rows(0, 1, 1.0, 0.0, 1.0, 4.0, Univariate::Pow(-1.0)).unwrap();
        assert_row_eq(&rows[0], &[0.25, 1.0], 1.2500000000000115);
        assert_row_eq(&rows[1], &[-1.0, -1.0], -1.9999999999999751);
        assert_row_eq(&rows[2], &[-0.16, -1.0], -0.7999999999999914);
        assert_row_eq(&rows[3], &[-0.0625, -1.0], -0.4999999999999938);
        assert_aux_widened(
            affine_pow_aux_bounds(1.0, 0.0, 1.0, 4.0, -1.0),
            (0.24999999999999994, 1.0000000000000004),
        );
    }

    #[test]
    fn pow_neg1_affine_matches_emit_1d_reference() {
        // t = 2x + 1, x in [1, 4] -> t in [3, 9].
        let rows = univariate_rows(0, 1, 2.0, 1.0, 1.0, 4.0, Univariate::Pow(-1.0)).unwrap();
        assert_row_eq(&rows[0], &[0.07407407407407407, 1.0], 0.4074074074074113);
        assert_row_eq(&rows[1], &[-0.2222222222222222, -1.0], -0.5555555555555485);
        assert_row_eq(
            &rows[2],
            &[-0.05555555555555555, -1.0],
            -0.30555555555555197,
        );
        assert_row_eq(
            &rows[3],
            &[-0.024691358024691357, -1.0],
            -0.20987654320987298,
        );
    }

    /// The hull eps-perspective's own atom, `1/yc` with `yc = 0.99999999*y + 1e-8`
    /// (cstr-hull, #2142), on a sub-box and on the full `y in [0, 1]` box.
    #[test]
    fn pow_neg1_eps_perspective_matches_emit_1d_reference() {
        let (c, k) = (0.99999999, 1e-8);
        let rows = univariate_rows(0, 1, c, k, 0.25, 1.0, Univariate::Pow(-1.0)).unwrap();
        assert_row_rel(&rows[0], &[3.999999840000004, 1.0], 4.999999840000051);
        assert_row_rel(&rows[1], &[-15.99999888000005, -1.0], -7.999999599999917);
        assert_row_rel(&rows[2], &[-2.5599999436800007, -1.0], -3.199999955199966);
        assert_row_rel(&rows[3], &[-0.99999999, -1.0], -1.9999999899999752);
        let rows = univariate_rows(0, 1, c, k, 0.0, 1.0, Univariate::Pow(-1.0)).unwrap();
        assert_row_rel(&rows[0], &[99999999.0, 1.0], 100000000.00000107);
        assert_row_rel(&rows[1], &[-9999999900000000.0, -1.0], -99999964.47286214);
        assert_row_rel(&rows[2], &[-3.9999998800000025, -1.0], -3.999999564728605);
        assert_row_rel(&rows[3], &[-0.99999999, -1.0], -1.9999996347286215);
    }

    /// A negative base flips the curvature (`1/t` is concave on `t < 0`) and with it
    /// every row's sign, as `_pow_curv` does.
    #[test]
    fn pow_neg1_negative_base_is_concave() {
        // t = -x, x in [1, 4] -> t in [-4, -1].
        assert_eq!(
            Univariate::Pow(-1.0).curvature(-4.0, -1.0),
            Some(Curv::Concave)
        );
        let rows = univariate_rows(0, 1, -1.0, 0.0, 1.0, 4.0, Univariate::Pow(-1.0)).unwrap();
        assert_row_eq(&rows[0], &[0.25, -1.0], 1.2500000000000115);
        assert_row_eq(&rows[1], &[-0.0625, 1.0], -0.4999999999999938);
        assert_row_eq(&rows[2], &[-0.16, 1.0], -0.7999999999999914);
        assert_row_eq(&rows[3], &[-1.0, 1.0], -1.9999999999999751);
        assert_aux_widened(
            affine_pow_aux_bounds(-1.0, 0.0, 1.0, 4.0, -1.0),
            (-1.0000000000000004, -0.24999999999999994),
        );
    }

    #[test]
    fn pow_neg2_matches_emit_1d_reference() {
        let rows = univariate_rows(0, 1, 1.0, 0.0, 1.0, 4.0, Univariate::Pow(-2.0)).unwrap();
        assert_row_eq(&rows[0], &[0.3125, 1.0], 1.3125000000000127);
        assert_row_eq(&rows[1], &[-2.0, -1.0], -2.9999999999999574);
        assert_row_eq(&rows[2], &[-0.128, -1.0], -0.47999999999999293);
        assert_row_eq(&rows[3], &[-0.03125, -1.0], -0.18749999999999534);
        assert_aux_widened(
            affine_pow_aux_bounds(1.0, 0.0, 1.0, 4.0, -2.0),
            (0.06249999999999997, 1.0000000000000007),
        );
    }

    /// `_tangent_row` emits nothing when `f'(t0)` reaches `_BIG` (`1/t` at
    /// `t = 1e-12` has slope `-1e24`): the cold build has 3 rows there. The kernel
    /// keeps the slot as a VACUOUS row, which is the same LP.
    #[test]
    fn pow_neg1_tangent_past_big_is_vacuous_like_the_cold_build() {
        let rows = univariate_rows(0, 1, 1.0, 0.0, 1e-12, 1.0, Univariate::Pow(-1.0)).unwrap();
        assert_row_rel(&rows[0], &[1000000000000.0, 1.0], 1000000000001.0106);
        assert_eq!(
            rows[1].nnz, 0,
            "tangent @ t_lo must be dropped (f' = -1e24)"
        );
        assert_eq!(rows[1].rhs, 0.0);
        assert_row_rel(&rows[2], &[-3.9999999999919993, -1.0], -3.9964472863171707);
        assert_row_rel(&rows[3], &[-1.0, -1.0], -1.9964472863211888);
        // `_emit_1d` declines outright once an endpoint VALUE reaches `_BIG`.
        assert!(univariate_rows(0, 1, 1.0, 0.0, 1e-20, 1.0, Univariate::Pow(-1.0)).is_none());
    }

    /// No envelope where `_pow_curv` abstains (a negative power of a box touching
    /// or holding the pole) or the box is degenerate; the aux enclosure is open
    /// there, except on the side a closed pole edge bounds.
    #[test]
    fn pow_neg_pole_or_degenerate_yields_none() {
        assert!(univariate_rows(0, 1, 1.0, 0.0, -1.0, 2.0, Univariate::Pow(-1.0)).is_none());
        assert!(univariate_rows(0, 1, 1.0, 0.0, 0.0, 2.0, Univariate::Pow(-1.0)).is_none());
        assert!(univariate_rows(0, 1, 1.0, 0.0, -2.0, 0.0, Univariate::Pow(-2.0)).is_none());
        assert!(univariate_rows(0, 1, 1.0, 0.0, 2.0, 2.0, Univariate::Pow(-1.0)).is_none());
        assert_eq!(Univariate::Pow(-1.0).curvature(-1.0, 2.0), None);
        let open = (f64::NEG_INFINITY, f64::INFINITY);
        assert_eq!(affine_pow_aux_bounds(1.0, 0.0, -1.0, 2.0, -1.0), open);
        // 0 as one closed edge: `[2**-1, +inf)`, rounded outward, as
        // `_neg_pow_touching_zero` gives it (`DISCOPT_KERNEL_POLE_AUX`).
        let (lo, hi) = affine_pow_aux_bounds(1.0, 0.0, 0.0, 2.0, -1.0);
        assert!(
            lo <= 0.5 && lo > 0.5 - 1e-12 && hi == f64::INFINITY,
            "[{lo}, {hi}]"
        );
        assert_eq!(
            affine_pow_aux_bounds(1.0, 0.0, 1.0, f64::INFINITY, -1.0),
            open
        );
    }

    /// #2421: a real exponent. The envelope and aux bounds contain every true point
    /// `(x, t(x)^p)` on grids over sign-definite base boxes (concave `0 < p < 1`,
    /// convex `p > 1` and `p < 0`, a scaled/shifted and a reversed base), each row
    /// is tight somewhere on the box (the secant at both ends, each tangent at its
    /// point), and the curvature matches `_pow_curv`.
    #[test]
    fn real_pow_rows_are_valid_and_tight_on_a_grid() {
        let cases: [(f64, f64, f64, f64, f64); 7] = [
            (1.0, 0.0, 0.5, 9.0, 0.6),
            (1.0, 0.0, 1.0, 40.0, 1.0 / 3.0),
            (2.0, 1.0, 0.0, 4.0, 1.5),
            (-1.0, 10.0, 1.0, 8.0, 0.75),
            (1.0, 0.0, 0.2, 3.0, -0.5),
            (0.5, 1.0, 0.0, 6.0, -1.3),
            (1.0, 0.0, 1e-3, 1e3, 2.7),
        ];
        let n = 200;
        let mut checked = 0usize;
        for &(coeff, cst, li, ui, p) in &cases {
            let rows = univariate_rows(0, 1, coeff, cst, li, ui, Univariate::Pow(p)).unwrap();
            let (alo, ahi) = affine_pow_aux_bounds(coeff, cst, li, ui, p);
            assert!(alo.is_finite() && ahi.is_finite(), "p={p}: open aux bounds");
            let mut tight = [f64::INFINITY; 4];
            for k in 0..=n {
                let x = li + (ui - li) * (k as f64) / (n as f64);
                let w = (coeff * x + cst).powf(p);
                for (ri, r) in rows.iter().enumerate() {
                    let res = r.residual(&[x, w]);
                    assert!(
                        res <= 0.0,
                        "pow p={p} t={coeff}x+{cst}: true point x={x} cut by {res:e}"
                    );
                    tight[ri] = tight[ri].min(-res);
                    checked += 1;
                }
                assert!(w >= alo && w <= ahi, "pow {w} outside aux [{alo},{ahi}]");
                checked += 1;
            }
            // Every row touches the graph on the grid (it is an envelope, not just a
            // valid inequality). The midpoint tangent touches at the box midpoint,
            // which the even grid hits.
            for (ri, g) in tight.iter().enumerate() {
                assert!(
                    *g <= 1e-6 * (1.0 + ahi.abs()),
                    "p={p}: row {ri} never within {g:e} of the graph"
                );
            }
        }
        assert_eq!(checked, 7 * 201 * 5, "probe did not fire as expected");
    }

    /// #2421: `sin` / `cos` rows are valid on a grid over a box of one curvature,
    /// their aux bounds enclose the graph, and a box across a zero of the atom gets
    /// no row (no curvature verdict, as `_curv_sin` / `_curv_cos`).
    #[test]
    fn sin_cos_rows_are_valid_and_abstain_across_a_sign_change() {
        // t = x0 - x1 with x1 in [0, 0.5]; x0 picks a box inside one sign of
        // sin / cos (a verdict) or across a zero (no verdict, no row).
        let cols = [0usize, 1];
        let coeffs = [1.0, -1.0];
        let n = 30;
        let mut checked = 0usize;
        let mut abstained = 0usize;
        for (atom, x0_lo, x0_hi, expect) in [
            (Univariate::Sin, 0.6, 2.5, true), // t in [0.1, 2.5]: sin > 0, concave
            (Univariate::Sin, 3.8, 5.9, true), // t in [3.3, 5.9]: sin < 0, convex
            (Univariate::Sin, 2.0, 4.0, false), // crosses pi
            (Univariate::Cos, -0.9, 1.3, true), // t in [-1.4, 1.3]: cos > 0, concave
            (Univariate::Cos, 2.2, 4.5, true), // t in [1.7, 4.5]: cos < 0, convex
            (Univariate::Cos, 1.0, 2.5, false), // crosses pi/2
        ] {
            let (lo, hi) = ([x0_lo, 0.0, -2.0], [x0_hi, 0.5, 2.0]);
            let (t_lo, t_hi) = affine_form_interval(&cols, &coeffs, 0.0, &lo, &hi);
            let mut rows = Vec::new();
            let ok = univariate_form_rows(&cols, &coeffs, 0.0, 2, t_lo, t_hi, atom, &mut rows);
            assert_eq!(ok, expect, "{atom:?} on [{t_lo}, {t_hi}]");
            if !ok {
                assert!(rows.is_empty());
                abstained += 1;
                continue;
            }
            assert_eq!(rows.len(), 4);
            let (alo, ahi) = univariate_t_aux_bounds(t_lo, t_hi, atom);
            for a in 0..=n {
                for b in 0..=n {
                    let x0 = x0_lo + (x0_hi - x0_lo) * a as f64 / n as f64;
                    let x1 = 0.5 * b as f64 / n as f64;
                    let w = atom.f(x0 - x1);
                    let v = [x0, x1, w];
                    for (ri, (rc, rv, rhs)) in rows.iter().enumerate() {
                        let act: f64 = rc.iter().zip(rv.iter()).map(|(&c, &k)| k * v[c]).sum();
                        assert!(act - rhs <= 0.0, "{atom:?} row {ri}: ({x0},{x1}) cut");
                        checked += 1;
                    }
                    assert!(w >= alo && w <= ahi, "{atom:?}: {w} outside [{alo},{ahi}]");
                }
            }
        }
        assert_eq!(checked, 4 * 31 * 31 * 4);
        assert_eq!(abstained, 2);
        // The aux bounds of a box with a peak reach it.
        let (_, hi) = univariate_t_aux_bounds(1.0, 2.0, Univariate::Sin);
        assert!(hi >= 1.0);
        let (lo, _) = univariate_t_aux_bounds(3.0, 3.5, Univariate::Cos);
        assert!(lo <= -1.0);
    }

    /// #2421: the affine-form generator is valid at every point of a 2-D grid for
    /// every atom it covers, its aux bounds enclose the graph, and every non-empty
    /// row touches the graph somewhere on the grid (an envelope, not just a valid
    /// inequality).
    #[test]
    fn univariate_form_rows_are_valid_on_a_2d_grid() {
        // t = 0.5 + 2*x0 - x1 over x0 in [1, 3], x1 in [0, 2]: t in [0.5, 6.5].
        let cols = [0usize, 1];
        let coeffs = [2.0, -1.0];
        let cst = 0.5;
        let (lo, hi) = ([1.0, 0.0, 0.0], [3.0, 2.0, 0.0]);
        let atoms = [
            Univariate::Exp,
            Univariate::Expm1,
            Univariate::Log,
            Univariate::Log10,
            Univariate::Log2,
            Univariate::Sqrt,
            Univariate::Pow(2.0),
            Univariate::Pow(3.0),
            Univariate::Pow(0.6),
            Univariate::Pow(-1.0),
            Univariate::ScaledExp(2.5),
            Univariate::ScaledExp(-0.3),
        ];
        let n = 40;
        let mut checked = 0usize;
        for atom in atoms {
            let (t_lo, t_hi) = affine_form_interval(&cols, &coeffs, cst, &lo, &hi);
            assert!(t_lo <= 0.5 && t_hi >= 6.5 && t_hi - t_lo < 6.0 + 1e-9);
            let mut rows = Vec::new();
            assert!(univariate_form_rows(
                &cols, &coeffs, cst, 2, t_lo, t_hi, atom, &mut rows
            ));
            assert_eq!(rows.len(), 4);
            assert!(
                rows.iter().all(|r| r.0.len() == 3),
                "{atom:?}: an empty row"
            );
            let (alo, ahi) = univariate_t_aux_bounds(t_lo, t_hi, atom);
            let mut tight = [f64::INFINITY; 4];
            for a in 0..=n {
                for b in 0..=n {
                    let x0 = 1.0 + 2.0 * a as f64 / n as f64;
                    let x1 = 2.0 * b as f64 / n as f64;
                    let w = atom.f(cst + 2.0 * x0 - x1);
                    let v = [x0, x1, w];
                    for (ri, (rc, rv, rhs)) in rows.iter().enumerate() {
                        let act: f64 = rc.iter().zip(rv.iter()).map(|(&c, &k)| k * v[c]).sum();
                        let res = act - rhs;
                        assert!(res <= 0.0, "{atom:?} row {ri}: ({x0},{x1}) cut by {res:e}");
                        tight[ri] = tight[ri].min(-res);
                        checked += 1;
                    }
                    assert!(w >= alo && w <= ahi, "{atom:?}: {w} outside [{alo},{ahi}]");
                }
            }
            for (ri, g) in tight.iter().enumerate() {
                assert!(
                    *g <= 1e-6 * (1.0 + ahi.abs()),
                    "{atom:?}: row {ri} {g:e} off"
                );
            }
        }
        assert_eq!(
            checked,
            atoms.len() * 41 * 41 * 4,
            "probe did not fire as expected"
        );
    }

    /// `XLogX` (`t ln t`, the entropy atom): the rows never cut a true point, the
    /// aux enclosure holds the interior minimum `-1/e`, and on a base touching the
    /// closed edge `t = 0` (where `f' = -inf`) the tangent there is an empty row,
    /// as the cold build drops it.
    #[test]
    fn xlogx_rows_and_bounds_contain_every_true_point() {
        guard_on();
        let mut checked = 0usize;
        for &(t_lo, t_hi, edge) in &[(0.2, 2.5, false), (0.0, 3.0, true), (1.0, 7.0, false)] {
            let mut rows = Vec::new();
            assert!(univariate_form_rows(
                &[0],
                &[1.0],
                0.0,
                1,
                t_lo,
                t_hi,
                Univariate::XLogX,
                &mut rows
            ));
            assert_eq!(rows.len(), 4);
            let empty = rows.iter().filter(|r| r.0.is_empty()).count();
            assert_eq!(
                empty,
                usize::from(edge),
                "[{t_lo}, {t_hi}]: {empty} empty rows"
            );
            let (alo, ahi) = univariate_t_aux_bounds(t_lo, t_hi, Univariate::XLogX);
            let inv_e = (-1.0f64).exp();
            if t_lo <= inv_e && inv_e <= t_hi {
                assert!(alo <= -inv_e);
            }
            for k in 0..=200 {
                let t = t_lo + (t_hi - t_lo) * k as f64 / 200.0;
                let w = Univariate::XLogX.f(t);
                assert!(w >= alo && w <= ahi, "{w} outside [{alo}, {ahi}]");
                let v = [t, w];
                for (rc, rv, rhs) in &rows {
                    let act: f64 = rc.iter().zip(rv.iter()).map(|(&c, &a)| a * v[c]).sum();
                    assert!(act <= *rhs, "t = {t}: row cut by {:e}", act - rhs);
                    checked += 1;
                }
            }
        }
        assert!(checked > 0, "probe did not fire");
        // A base below 0 is outside the domain: no rows, an open enclosure.
        let mut rows = Vec::new();
        assert!(!univariate_form_rows(
            &[0],
            &[1.0],
            0.0,
            1,
            -1.0,
            2.0,
            Univariate::XLogX,
            &mut rows
        ));
        let (alo, ahi) = univariate_t_aux_bounds(-1.0, 2.0, Univariate::XLogX);
        assert!(alo == f64::NEG_INFINITY && ahi == f64::INFINITY);
    }

    /// `Abs` of a two-column form: one secant row, equal to the one-column
    /// `affine_abs_secant_row` on the same `t` interval, never cutting a true point;
    /// the enclosure is `[0, max |t|]` on a straddling box.
    #[test]
    fn abs_form_row_is_the_secant_and_contains_every_true_point() {
        guard_on();
        // t = 0.5 + x0 - x1 over x0 in [-1, 2], x1 in [0, 3]: t in [-2.5, 2.5].
        let (cols, coeffs, cst) = ([0usize, 1], [1.0, -1.0], 0.5);
        let (lo, hi) = ([-1.0, 0.0, 0.0], [2.0, 3.0, 0.0]);
        let (t_lo, t_hi) = affine_form_interval(&cols, &coeffs, cst, &lo, &hi);
        let mut rows = Vec::new();
        assert!(univariate_form_rows(
            &cols,
            &coeffs,
            cst,
            2,
            t_lo,
            t_hi,
            Univariate::Abs,
            &mut rows
        ));
        assert_eq!(rows.len(), 1);
        // Same slope and rhs as the one-column term over the same t interval.
        // `t = 1*y + 0.5` over `y in [t_lo - 0.5, t_hi - 0.5]`: same t box, same const.
        let one = affine_abs_secant_row(0, 1, 1.0, cst, t_lo - cst, t_hi - cst);
        assert_eq!(rows[0].2, one.rhs);
        assert_eq!(rows[0].1[1], one.coeffs[0]);
        let (alo, ahi) = univariate_t_aux_bounds(t_lo, t_hi, Univariate::Abs);
        assert!(alo <= 0.0 && alo >= -1e-12 && ahi >= 2.5);
        let mut checked = 0usize;
        for a in 0..=30 {
            for b in 0..=30 {
                let x0 = -1.0 + 3.0 * a as f64 / 30.0;
                let x1 = 3.0 * b as f64 / 30.0;
                let w = (cst + x0 - x1).abs();
                let v = [x0, x1, w];
                let (rc, rv, rhs) = &rows[0];
                let act: f64 = rc.iter().zip(rv.iter()).map(|(&c, &k)| k * v[c]).sum();
                assert!(act <= *rhs, "({x0}, {x1}) cut by {:e}", act - rhs);
                assert!(w >= alo && w <= ahi);
                checked += 1;
            }
        }
        assert_eq!(checked, 31 * 31);
    }

    /// #2421: on a one-column form the generator reproduces `univariate_rows`'s
    /// `Pow` rows (same coefficients, same guarded rhs), and a vertical tangent is
    /// an empty row in the same slot.
    #[test]
    fn univariate_form_rows_match_the_single_column_generator() {
        let mut compared = 0usize;
        for &(coeff, cst, li, ui, p) in &[
            (1.0, 0.0, 0.5, 9.0, 0.6),
            (2.0, 1.0, 0.0, 4.0, 1.5),
            (-1.0, 10.0, 1.0, 8.0, -1.0),
            (1.0, 0.0, 0.0, 9.0, 0.6),
        ] {
            let one = univariate_rows(0, 1, coeff, cst, li, ui, Univariate::Pow(p)).unwrap();
            let (ta, tb) = (coeff * li + cst, coeff * ui + cst);
            let (t_lo, t_hi) = (ta.min(tb), ta.max(tb));
            let mut rows = Vec::new();
            assert!(univariate_form_rows(
                &[0],
                &[coeff],
                cst,
                1,
                t_lo,
                t_hi,
                Univariate::Pow(p),
                &mut rows
            ));
            for (r1, (rc, rv, rhs)) in one.iter().zip(rows.iter()) {
                if r1.nnz == 0 {
                    assert!(rc.is_empty(), "p={p}: vacuous slot not empty");
                } else {
                    assert_eq!(rc, &vec![1usize, 0]);
                    assert_eq!(rv[0], r1.coeffs[1], "p={p}: w coefficient");
                    assert_eq!(rv[1], r1.coeffs[0], "p={p}: x coefficient");
                    assert_eq!(*rhs, r1.rhs, "p={p}: rhs");
                }
                compared += 1;
            }
        }
        assert_eq!(compared, 16);
    }

    /// #2421: `Univariate::Pow` curvature mirrors `_pow_curv` for real exponents,
    /// and a fractional power of a base reaching below 0 has no envelope and an
    /// open aux (the producer declines such a root box; a sub-box of an admitted
    /// root box never reaches one).
    #[test]
    fn real_pow_curvature_and_domain() {
        assert_eq!(
            Univariate::Pow(0.6).curvature(0.0, 4.0),
            Some(Curv::Concave)
        );
        assert_eq!(Univariate::Pow(1.5).curvature(0.0, 4.0), Some(Curv::Convex));
        assert_eq!(
            Univariate::Pow(-0.5).curvature(1.0, 4.0),
            Some(Curv::Convex)
        );
        assert_eq!(Univariate::Pow(0.6).curvature(-1.0, 4.0), None);
        assert_eq!(Univariate::Pow(0.6).curvature(-4.0, -1.0), None);
        assert_eq!(Univariate::Pow(-0.5).curvature(0.0, 4.0), None);
        // Integer exponents keep their #2142 verdicts.
        assert_eq!(
            Univariate::Pow(2.0).curvature(-1.0, 4.0),
            Some(Curv::Convex)
        );
        assert_eq!(
            Univariate::Pow(3.0).curvature(-4.0, -1.0),
            Some(Curv::Concave)
        );
        assert_eq!(
            Univariate::Pow(-1.0).curvature(-4.0, -1.0),
            Some(Curv::Concave)
        );
        assert!(univariate_rows(0, 1, 1.0, 0.0, -1.0, 4.0, Univariate::Pow(0.6)).is_none());
        let open = (f64::NEG_INFINITY, f64::INFINITY);
        assert_eq!(affine_pow_aux_bounds(1.0, 0.0, -1.0, 4.0, 0.6), open);
        assert_eq!(affine_pow_aux_bounds(1.0, 0.0, -4.0, -1.0, 0.6), open);
        // `t_lo == 0` is in the domain of a positive fractional power: finite,
        // nonnegative bounds.
        let (lo, hi) = affine_pow_aux_bounds(1.0, 0.0, 0.0, 4.0, 0.5);
        assert!(lo == 0.0 && hi >= 2.0 && hi < 2.0 + 1e-9, "[{lo}, {hi}]");
    }

    /// #2421: at `t_lo == 0` the tangent of `t^p` (`0 < p < 1`) is vertical. The
    /// cold build drops it (`_pow_deriv` gives `+inf`, failing `_finite`) and holds
    /// a placeholder; the kernel emits a vacuous row in the same slot and keeps the
    /// secant and the other two tangents, which stay valid.
    #[test]
    fn real_pow_vertical_tangent_at_zero_is_vacuous() {
        let rows = univariate_rows(0, 1, 1.0, 0.0, 0.0, 4.0, Univariate::Pow(0.6)).unwrap();
        // Order: secant, tangent @ t_lo, @ mid, @ t_hi.
        assert_eq!(rows[1].nnz, 0, "tangent at 0 must be vacuous");
        assert_eq!(rows[1].rhs, 0.0);
        for (k, r) in rows.iter().enumerate() {
            if k != 1 {
                assert_eq!(r.nnz, 2, "row {k} must be kept");
            }
        }
        let mut checked = 0;
        for k in 0..=100 {
            let x = 4.0 * (k as f64) / 100.0;
            for r in &rows {
                assert!(r.residual(&[x, x.powf(0.6)]) <= 0.0);
                checked += 1;
            }
        }
        assert_eq!(checked, 404);
        // `p >= 1` has a finite slope at 0: all four rows are real.
        let rows = univariate_rows(0, 1, 1.0, 0.0, 0.0, 4.0, Univariate::Pow(1.5)).unwrap();
        assert!(rows.iter().all(|r| r.nnz == 2));
        // A degenerate base box has no rows (the cold build holds 4 placeholders).
        assert!(univariate_rows(0, 1, 1.0, 0.0, 2.0, 2.0, Univariate::Pow(0.6)).is_none());
    }

    /// The power envelope and aux bounds contain every true point `(x, t(x)^p)` of
    /// the box, on boxes from the eps-perspective's `[1e-8, 1]` to ordinary ones.
    #[test]
    fn pow_hull_contains_the_graph() {
        let cases: [(f64, f64, f64, f64, f64); 5] = [
            (0.99999999, 1e-8, 0.0, 1.0, -1.0),
            (0.99999999, 1e-8, 0.3, 0.9, -1.0),
            (2.0, 1.0, 1.0, 4.0, -1.0),
            (-1.5, -0.5, 0.2, 3.0, -1.0),
            (1.0, 0.0, 0.5, 6.0, -3.0),
        ];
        let n = 64;
        let mut checked = 0usize;
        for &(coeff, cst, li, ui, p) in &cases {
            let rows = univariate_rows(0, 1, coeff, cst, li, ui, Univariate::Pow(p)).unwrap();
            let (alo, ahi) = affine_pow_aux_bounds(coeff, cst, li, ui, p);
            for k in 0..=n {
                let x = li + (ui - li) * (k as f64) / (n as f64);
                let w = (coeff * x + cst).powf(p);
                for r in &rows {
                    let res = r.residual(&[x, w]);
                    assert!(
                        res <= 0.0,
                        "pow p={p} t={coeff}x+{cst}: true point x={x} cut by {res:e}"
                    );
                    checked += 1;
                }
                assert!(w >= alo && w <= ahi, "pow {w} outside aux [{alo},{ahi}]");
                checked += 1;
            }
        }
        assert_eq!(checked, 5 * 65 * 5, "probe did not fire as expected");
    }

    /// #2142: `bilinear_linform_rows` skips a McCormick row exactly where
    /// `_emit_mccormick` does -- any of `coef_a`, `coef_b`, `cc` failing `_finite`
    /// (`|v| >= 1e19`), not only a non-finite one.
    #[test]
    fn bilinear_linform_skips_rows_past_big_like_emit_mccormick() {
        // w = x0*x1, x0, x1 in [1, 1e10]: only (aH, bH) has cc = -1e20.
        let lo = vec![1.0, 1.0, 0.0];
        let hi = vec![1e10, 1e10, 0.0];
        let mut out = Vec::new();
        bilinear_linform_rows(&[0], &[1.0], 0.0, &[1], &[1.0], 0.0, 2, &lo, &hi, &mut out);
        assert_eq!(out.len(), 3, "the cc = -1e20 row must be skipped");
        assert!(out
            .iter()
            .all(|(_, c, r)| c.iter().all(|v| v.abs() < 1e19) && r.abs() < 1e19));
        // A factor bound at 2e19 kills the rows whose `coef_b` is `aH` (and their cc).
        let hi = vec![2e19, 2.0, 0.0];
        let mut out = Vec::new();
        bilinear_linform_rows(&[0], &[1.0], 0.0, &[1], &[1.0], 0.0, 2, &lo, &hi, &mut out);
        assert_eq!(
            out.len(),
            2,
            "only the two rows scaled by aL survive the 2e19 bound"
        );
        // Below `_BIG` nothing changes: 4 rows.
        let hi = vec![1e9, 1e9, 0.0];
        let mut out = Vec::new();
        bilinear_linform_rows(&[0], &[1.0], 0.0, &[1], &[1.0], 0.0, 2, &lo, &hi, &mut out);
        assert_eq!(out.len(), 4);
    }

    // --- Envelope validity / geometry (belt-and-braces over the fixture equality). ---

    /// McCormick is valid at the four box corners: w = x_i*x_j satisfies every row.
    #[test]
    fn bilinear_exact_at_corners() {
        let (li, ui, lj, uj) = (-1.0, 3.0, 2.0, 5.0);
        let rows = bilinear_rows(0, 1, 2, li, ui, lj, uj);
        for &(xi, xj) in &[(li, lj), (li, uj), (ui, lj), (ui, uj)] {
            let x = [xi, xj, xi * xj];
            for r in &rows {
                assert!(
                    sat(r, &x, 1e-9),
                    "corner ({xi},{xj}) residual {}",
                    r.residual(&x)
                );
            }
        }
    }

    /// The true bilinear surface is inside the hull: over a grid, w=x_i*x_j is never
    /// cut by any of the 4 rows.
    #[test]
    fn bilinear_hull_contains_true_product() {
        let (li, ui, lj, uj) = (-2.0, 4.0, -3.0, 1.5);
        let rows = bilinear_rows(0, 1, 2, li, ui, lj, uj);
        let n = 11;
        for a in 0..=n {
            for b in 0..=n {
                let xi = li + (ui - li) * (a as f64) / (n as f64);
                let xj = lj + (uj - lj) * (b as f64) / (n as f64);
                let x = [xi, xj, xi * xj];
                for r in &rows {
                    assert!(
                        sat(r, &x, 1e-9),
                        "true product cut: residual {}",
                        r.residual(&x)
                    );
                }
            }
        }
    }

    /// The relaxation is a strict OUTER approximation at the box centre (nonzero gap).
    #[test]
    fn bilinear_has_gap_at_center() {
        let (li, ui, lj, uj) = (0.0, 2.0, 0.0, 2.0);
        let rows = bilinear_rows(0, 1, 2, li, ui, lj, uj);
        let (xi, xj) = (1.0, 1.0); // true product = 1, admissible w spans [0,2]
        let x_low = [xi, xj, 0.0];
        let x_high = [xi, xj, 2.0];
        for r in &rows {
            assert!(sat(r, &x_low, 1e-9) && sat(r, &x_high, 1e-9));
        }
    }

    /// The 4-row monomial hull (p=2) validly contains s=x^2 over a straddling box and
    /// is exact at li/mid/ui.
    #[test]
    fn monomial_p2_valid_and_exact_at_tangent_points() {
        let (li, ui) = (-2.0, 3.0);
        let rows = monomial_rows(0, 1, li, ui, 2);
        let mid = 0.5 * (li + ui);
        for &xi in &[li, mid, ui] {
            let x = [xi, xi * xi];
            for r in &rows {
                assert!(sat(r, &x, 1e-9), "tangent point {xi} violated");
            }
        }
        let n = 20;
        for a in 0..=n {
            let xi = li + (ui - li) * (a as f64) / (n as f64);
            let x = [xi, xi * xi];
            for r in &rows {
                assert!(sat(r, &x, 1e-9), "square true point {xi} cut");
            }
        }
    }

    /// Affine-square hull validly contains (coeff*x+const)^2 over the box.
    #[test]
    fn affine_square_valid_on_grid() {
        let (coeff, cst, li, ui) = (2.0, -1.0, -2.0, 3.0);
        let rows = affine_square_rows(0, 1, coeff, cst, li, ui);
        let n = 20;
        for a in 0..=n {
            let xi = li + (ui - li) * (a as f64) / (n as f64);
            let t = coeff * xi + cst;
            let x = [xi, t * t];
            for r in &rows {
                assert!(sat(r, &x, 1e-9), "affine-square true point {xi} cut");
            }
        }
    }

    // Compare a variable-width row (cols, coeffs, rhs) against a Python-reference
    // map {col: coeff} + rhs (order-independent).
    fn assert_wide_row(
        row: &(Vec<usize>, Vec<f64>, f64),
        expect: &[(usize, f64)],
        expect_rhs: f64,
    ) {
        let (cols, coeffs, rhs) = row;
        let mut got: Vec<(usize, f64)> = cols
            .iter()
            .zip(coeffs.iter())
            .filter(|(_, &c)| c.abs() > 1e-12)
            .map(|(&j, &c)| (j, c))
            .collect();
        got.sort_by_key(|(j, _)| *j);
        let mut exp: Vec<(usize, f64)> = expect.to_vec();
        exp.sort_by_key(|(j, _)| *j);
        assert_eq!(got.len(), exp.len(), "col count: {got:?} vs {exp:?}");
        for ((gj, gc), (ej, ec)) in got.iter().zip(exp.iter()) {
            assert_eq!(gj, ej, "col mismatch");
            assert!((gc - ec).abs() < 1e-9, "coeff {gc} != {ec} at col {gj}");
        }
        assert!((rhs - expect_rhs).abs() < 1e-9, "rhs {rhs} != {expect_rhs}");
    }

    /// EXACT match to `_emit_mccormick` for a variable × linear-form product
    /// `w = x0 * (1.7 x1 + 0.4 x2 + 0.5)` over x0∈[1,3], x1∈[2,5], x2∈[-1,4].
    #[test]
    fn bilinear_linform_matches_emit_mccormick_var_times_form() {
        // box (only the referenced columns matter; w=9 needs the arrays long enough).
        let lo = vec![1.0, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let hi = vec![3.0, 5.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut out = Vec::new();
        bilinear_linform_rows(
            &[0],
            &[1.0],
            0.0,
            &[1, 2],
            &[1.7, 0.4],
            0.5,
            9,
            &lo,
            &hi,
            &mut out,
        );
        assert_eq!(out.len(), 4);
        assert_wide_row(&out[0], &[(0, 3.5), (1, 1.7), (2, 0.4), (9, -1.0)], 3.0);
        assert_wide_row(&out[1], &[(0, 10.6), (1, 5.1), (2, 1.2), (9, -1.0)], 30.3);
        assert_wide_row(&out[2], &[(0, -3.5), (1, -5.1), (2, -1.2), (9, 1.0)], -9.0);
        assert_wide_row(
            &out[3],
            &[(0, -10.6), (1, -1.7), (2, -0.4), (9, 1.0)],
            -10.1,
        );
        // aux bounds = interval(A)*interval(B) = [1,3]*[3.5,10.6] = [3.5, 31.8].
        let (alo, ahi) =
            bilinear_linform_aux_bounds(&[0], &[1.0], 0.0, &[1, 2], &[1.7, 0.4], 0.5, &lo, &hi);
        assert!((alo - 3.5).abs() < 1e-9 && (ahi - 31.8).abs() < 1e-9);
    }

    /// Shared-column merge: `w = x0 * (x0 + x1)` — the two x0 contributions fold into
    /// one coefficient. Matches `_emit_mccormick`.
    #[test]
    fn bilinear_linform_merges_shared_columns() {
        let lo = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let hi = vec![2.0, 3.0, 0.0, 0.0, 0.0, 0.0];
        let mut out = Vec::new();
        bilinear_linform_rows(
            &[0],
            &[1.0],
            0.0,
            &[0, 1],
            &[1.0, 1.0],
            0.0,
            5,
            &lo,
            &hi,
            &mut out,
        );
        assert_eq!(out.len(), 4);
        assert_wide_row(&out[0], &[(0, 2.0), (1, 1.0), (5, -1.0)], 1.0);
        assert_wide_row(&out[1], &[(0, 7.0), (1, 2.0), (5, -1.0)], 10.0);
        assert_wide_row(&out[2], &[(0, -3.0), (1, -2.0), (5, 1.0)], -2.0);
        assert_wide_row(&out[3], &[(0, -6.0), (1, -1.0), (5, 1.0)], -5.0);
    }

    /// A single-column × single-column linform product reproduces `bilinear_rows`
    /// (the general path subsumes the special one).
    #[test]
    fn bilinear_linform_reduces_to_bilinear_rows() {
        let lo = vec![-1.0, 2.0, 0.0];
        let hi = vec![3.0, 5.0, 0.0];
        let special = bilinear_rows(0, 1, 2, -1.0, 3.0, 2.0, 5.0);
        let mut general = Vec::new();
        bilinear_linform_rows(
            &[0],
            &[1.0],
            0.0,
            &[1],
            &[1.0],
            0.0,
            2,
            &lo,
            &hi,
            &mut general,
        );
        assert_eq!(general.len(), 4);
        // Same SET of rows (the McCormick hull) — `_emit_mccormick` emits the two
        // over-rows in the opposite order to `_bilinear_rows`, so match set-wise: each
        // special row is reproduced by some general row.
        let norm = |cols: &[usize], coeffs: &[f64], rhs: f64| -> Vec<(usize, i64)> {
            let mut v: Vec<(usize, i64)> = cols
                .iter()
                .zip(coeffs.iter())
                .filter(|(_, &c)| c.abs() > 1e-12)
                .map(|(&j, &c)| (j, (c * 1e6).round() as i64))
                .collect();
            v.push((usize::MAX, (rhs * 1e6).round() as i64));
            v.sort();
            v
        };
        let gset: Vec<_> = general.iter().map(|(c, k, r)| norm(c, k, *r)).collect();
        for s in &special {
            let key = norm(&s.cols[..s.nnz], &s.coeffs[..s.nnz], s.rhs);
            assert!(
                gset.contains(&key),
                "special row {key:?} not in general set"
            );
        }
    }

    // --- #956: outward rounding. The invariant is that a point ON the graph of the
    //     relaxed function is in the relaxation. The witnesses below are boxes found
    //     by a magnitude sweep (`probe956_witness.py`) where the UNGUARDED
    //     generators cut that point by far more than any LP feasibility tolerance;
    //     each test names the residual it used to produce.
    //
    //     These tests assert the shipped default. Running the suite with
    //     `DISCOPT_ENVELOPE_OUTWARD_ROUND=0` selects the legacy unguarded generators
    //     and they FAIL — that opt-out is the before/after demonstration, not a
    //     supported configuration to be green in.

    /// A point on the graph of the relaxed function is never cut, at magnitudes
    /// where the unguarded rows cut it by 1.2e-4 (square) / 6.4e1 (cubic).
    #[test]
    fn monomial_rows_drop_a_payload_past_big_like_the_cold_build() {
        guard_on();
        // x**8 over [-1e3, 1e3]: the endpoint tangents and the secant carry 8e21 /
        // 1e24 and the cold build drops them; the midpoint tangent (s >= 0) stays.
        let rows = monomial_rows_dropping_big(0, 1, -1e3, 1e3, 8);
        let kept: Vec<_> = rows.iter().filter(|r| r.nnz > 0).collect();
        assert_eq!(kept.len(), 1);
        for r in &rows {
            assert!(r.coeffs.iter().all(|c| c.abs() < 1e19) && r.rhs.abs() < 1e19);
        }
        let mut checked = 0usize;
        for k in 0..=64 {
            let x = -1e3 + 2e3 * (k as f64) / 64.0;
            for r in &rows {
                assert!(r.residual(&[x, x.powi(8)]) <= 1e-6 * (1.0 + x.powi(8)));
                checked += 1;
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn monomial_rows_never_cut_the_true_point_at_large_magnitude() {
        guard_on();
        let cases = [
            (66784.5398643343f64, 770432.1452594515f64, 2i32),
            (766768.5864777878, 825273.9822479703, 3),
            (0.0, 2950.7, 3),
        ];
        let mut checked = 0usize;
        for &(li, ui, p) in &cases {
            let rows = monomial_rows(0, 1, li, ui, p);
            let (alo, ahi) = monomial_aux_bounds(li, ui, p);
            let n = 64;
            for k in 0..=n {
                let x = li + (ui - li) * (k as f64) / (n as f64);
                let s = x.powi(p);
                for r in &rows {
                    let res = r.residual(&[x, s]);
                    assert!(
                        res <= 0.0,
                        "p={p} box [{li},{ui}]: true point x={x} cut by {res:e}"
                    );
                    checked += 1;
                }
                assert!(
                    s >= alo && s <= ahi,
                    "p={p} box [{li},{ui}]: f({x}) = {s} outside aux bounds [{alo},{ahi}]"
                );
                checked += 1;
            }
        }
        assert_eq!(
            checked,
            cases.len() * 65 * 5,
            "probe did not fire as expected"
        );
    }

    /// Same invariant for the bilinear hull (unguarded residual 9.5e-7 at a corner of
    /// this box) — checked at the corners, where the rows are tight, and on a grid.
    #[test]
    fn bilinear_rows_never_cut_the_true_product_at_large_magnitude() {
        guard_on();
        let (li, ui) = (-72367.88703192568f64, 89055.82553869025f64);
        let (lj, uj) = (-72619.82005656551f64, 98196.62997065719f64);
        let rows = bilinear_rows(0, 1, 2, li, ui, lj, uj);
        let (alo, ahi) = bilinear_aux_bounds(li, ui, lj, uj);
        let mut checked = 0usize;
        let n = 24;
        for a in 0..=n {
            for b in 0..=n {
                let xi = li + (ui - li) * (a as f64) / (n as f64);
                let xj = lj + (uj - lj) * (b as f64) / (n as f64);
                let w = xi * xj;
                for r in &rows {
                    let res = r.residual(&[xi, xj, w]);
                    assert!(res <= 0.0, "true product ({xi},{xj}) cut by {res:e}");
                    checked += 1;
                }
                assert!(
                    w >= alo && w <= ahi,
                    "product {w} outside aux [{alo},{ahi}]"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 25 * 25 * 5, "probe did not fire as expected");
    }

    /// Same invariant for the affine-square hull (unguarded residual 9.0e-5 here) and
    /// for the concave `sqrt` hull (unguarded 9.1e-13 — the smallest of the families,
    /// since `sqrt` compresses its argument's magnitude rather than expanding it).
    #[test]
    fn affine_square_and_sqrt_rows_never_cut_the_true_point_at_large_magnitude() {
        guard_on();
        let mut checked = 0usize;

        let (coeff, cst) = (-78584.27778155846f64, 79795.31365347138f64);
        let (li, ui) = (-0.37087115568115436f64, 16.77735521273895f64);
        let rows = affine_square_rows(0, 1, coeff, cst, li, ui);
        let (alo, ahi) = affine_square_aux_bounds(coeff, cst, li, ui);
        let n = 64;
        for k in 0..=n {
            let x = li + (ui - li) * (k as f64) / (n as f64);
            let t = coeff * x + cst;
            let w = t * t;
            for r in &rows {
                let res = r.residual(&[x, w]);
                assert!(res <= 0.0, "affine-square true point x={x} cut by {res:e}");
                checked += 1;
            }
            assert!(w >= alo && w <= ahi, "square {w} outside aux [{alo},{ahi}]");
            checked += 1;
        }

        let (coeff, cst) = (720802.2240007615f64, 359958.2913327332f64);
        let (li, ui) = (9.070106771272291f64, 23.092166581992302f64);
        let rows = univariate_rows(0, 1, coeff, cst, li, ui, Univariate::Sqrt).unwrap();
        let (alo, ahi) = sqrt_aux_bounds(coeff, cst, li, ui).unwrap();
        for k in 0..=n {
            let x = li + (ui - li) * (k as f64) / (n as f64);
            let w = (coeff * x + cst).sqrt();
            for r in &rows {
                let res = r.residual(&[x, w]);
                assert!(res <= 0.0, "sqrt true point x={x} cut by {res:e}");
                checked += 1;
            }
            assert!(w >= alo && w <= ahi, "sqrt {w} outside aux [{alo},{ahi}]");
            checked += 1;
        }

        assert_eq!(checked, 2 * 65 * 5, "probe did not fire as expected");
    }

    /// The affine-form product path holds the same invariant: `w = A*B` evaluated at
    /// a box corner satisfies every emitted row and sits inside the aux interval
    /// (unguarded residual 2.0e-3 on this box).
    #[test]
    fn bilinear_linform_rows_never_cut_the_true_product_at_large_magnitude() {
        guard_on();
        // A = 1.7 x0 - 930.5, B = 4.3e4 x1 + 2.9e4 x2 - 1.1e5, over a large box.
        let lo = vec![-53219.7031f64, -8123.1177, 4471.3399];
        let hi = vec![91733.5297f64, 66021.8813, 77913.2231];
        let (a_cols, a_coeffs, a_const) = (vec![0usize], vec![1.7f64], -930.5f64);
        let (b_cols, b_coeffs, b_const) = (vec![1usize, 2], vec![4.3e4f64, 2.9e4], -1.1e5f64);
        // Column 3 is `w`; give it the sentinel box the kernel starts it with.
        let mut box_lo = lo.clone();
        let mut box_hi = hi.clone();
        box_lo.push(-1e20);
        box_hi.push(1e20);
        let mut out = Vec::new();
        bilinear_linform_rows(
            &a_cols, &a_coeffs, a_const, &b_cols, &b_coeffs, b_const, 3, &box_lo, &box_hi, &mut out,
        );
        let (alo, ahi) = bilinear_linform_aux_bounds(
            &a_cols, &a_coeffs, a_const, &b_cols, &b_coeffs, b_const, &box_lo, &box_hi,
        );
        let mut checked = 0usize;
        let n = 4;
        for i0 in 0..=n {
            for i1 in 0..=n {
                for i2 in 0..=n {
                    let x0 = lo[0] + (hi[0] - lo[0]) * (i0 as f64) / (n as f64);
                    let x1 = lo[1] + (hi[1] - lo[1]) * (i1 as f64) / (n as f64);
                    let x2 = lo[2] + (hi[2] - lo[2]) * (i2 as f64) / (n as f64);
                    let av = a_const + 1.7 * x0;
                    let bv = b_const + 4.3e4 * x1 + 2.9e4 * x2;
                    let w = av * bv;
                    let pt = [x0, x1, x2, w];
                    for (cols, coeffs, rhs) in &out {
                        let mut act = -rhs;
                        for (k, &c) in coeffs.iter().enumerate() {
                            act += c * pt[cols[k]];
                        }
                        assert!(act <= 0.0, "A*B true point cut by {act:e}");
                        checked += 1;
                    }
                    assert!(w >= alo && w <= ahi, "A*B {w} outside aux [{alo},{ahi}]");
                    checked += 1;
                }
            }
        }
        assert_eq!(out.len(), 4);
        assert_eq!(checked, 125 * 5, "probe did not fire as expected");
    }

    /// The guard is a bounded OUTWARD relaxation, never an inward one: each emitted
    /// rhs is `>=` the exact closed form and exceeds it by at most the ulp-scaled
    /// guard. This is the differential bound test at the formula level — the
    /// relaxation can only get looser, and only by `~1e-14` relative.
    #[test]
    fn guard_is_outward_and_bounded() {
        guard_on();
        let (li, ui, p) = (766768.5864777878f64, 825273.9822479703f64, 3i32);
        let (fl, fu) = (li.powi(p), ui.powi(p));
        let mid = 0.5 * (li + ui);
        let (fm, pf) = (mid.powi(p), p as f64);
        let (dfl, dfm, dfu) = (
            pf * li.powi(p - 1),
            pf * mid.powi(p - 1),
            pf * ui.powi(p - 1),
        );
        let slope = (fu - fl) / (ui - li);
        // The exact (unguarded) closed forms, in the same operation order.
        let exact = [
            dfl * li - fl,
            dfm * mid - fm,
            dfu * ui - fu,
            fl - slope * li,
        ];
        let rows = monomial_rows(0, 1, li, ui, p);
        let xmax = ui.abs();
        let fmax = fu.abs();
        let mut checked = 0usize;
        for (r, &e) in rows.iter().zip(exact.iter()) {
            let delta = r.rhs - e;
            // `rhs + guard` is itself rounded, so the realized delta can differ from
            // the computed guard by up to an ulp of `rhs` (here 256).
            let allowed =
                outward_slack(r.coeffs[0].abs() * xmax + fmax + e.abs()) + f64::EPSILON * e.abs();
            assert!(
                delta >= 0.0,
                "rhs moved INWARD by {delta:e} — cuts the hull"
            );
            assert!(
                delta <= allowed,
                "rhs relaxed by {delta:e}, more than the guard {allowed:e}"
            );
            // Relative cost of the guard on a 1e18-magnitude row stays at ulp scale.
            assert!(
                delta <= 1e-13 * e.abs(),
                "guard is not ulp-scaled: {delta:e}"
            );
            checked += 1;
        }
        assert_eq!(checked, 4, "probe did not fire as expected");
    }

    #[test]
    fn aux_bounds_match_corners() {
        assert_aux_widened(bilinear_aux_bounds(-1.0, 3.0, 2.0, 5.0), (-5.0, 15.0));
        assert_aux_widened(bilinear_aux_bounds(-2.0, 4.0, -3.0, 1.5), (-12.0, 6.0));
        assert_aux_widened(square_aux_bounds(-2.0, 3.0), (0.0, 9.0));
        assert_aux_widened(square_aux_bounds(1.0, 4.0), (1.0, 16.0));
        assert_aux_widened(square_aux_bounds(-4.0, -1.0), (1.0, 16.0));
    }
}

/// Regression: the monomial aux bounds and envelope rows must stay sound on a
/// SIGN-STRADDLING box. Branching splits a straddling root on an interior point, so
/// these boxes reach the kernel at every node; the endpoint-min/max aux form that
/// used to live here cut the true optimum out and produced a certified-`optimal`
/// false bound on `mathopt4` (2.49e-4 against a true optimum of 0).
#[cfg(test)]
mod monomial_straddle_tests {
    use super::*;

    /// The aux enclosure must contain `x^p` for every `x` in the box.
    #[test]
    fn monomial_aux_bounds_encloses_the_whole_straddling_box() {
        let boxes = [
            (-10.0, 10.0),
            (-10.0, 9.272_727_272_727_275),
            (-2.0, 5.0),
            (-0.5, 3.0),
        ];
        let mut checks = 0usize;
        for &(li, ui) in &boxes {
            for p in 2..=6i32 {
                let (lo, hi) = monomial_aux_bounds(li, ui, p);
                for k in 0..=100 {
                    let x = li + (ui - li) * (k as f64) / 100.0;
                    let v = x.powi(p);
                    assert!(
                        v >= lo - 1e-9 && v <= hi + 1e-9,
                        "x={x} x^{p}={v} outside aux bounds [{lo}, {hi}] for box [{li}, {ui}]"
                    );
                    checks += 1;
                }
            }
        }
        assert!(checks > 0, "probe executed no comparisons");
    }

    /// With 0 inside, a power has its own range and not that of the product of its factors as
    /// intervals: `[-54, 81]` and `[-18, 27]` for the first two.
    #[test]
    fn monomial_aux_bounds_are_the_range_of_the_power() {
        let cases = [
            (-2.0, 3.0, 4, 0.0, 81.0),
            (-2.0, 3.0, 3, -8.0, 27.0),
            (-3.0, 2.0, 5, -243.0, 32.0),
            (0.0, 2.0, 4, 0.0, 16.0),
            (-2.0, 0.0, 6, 0.0, 64.0),
        ];
        for (li, ui, p, lo, hi) in cases {
            assert_eq!(
                monomial_aux_bounds(li, ui, p),
                widen(lo, hi),
                "[{li}, {ui}]^{p}"
            );
        }
    }

    /// The range without `DISCOPT_POWER_RANGE`.
    #[test]
    fn product_aux_bounds_are_those_of_the_factors() {
        assert_eq!(product_aux_bounds(-2.0, 3.0, 4), widen(-54.0, 81.0));
        assert_eq!(product_aux_bounds(-2.0, 3.0, 3), widen(-18.0, 27.0));
        assert_eq!(product_aux_bounds(-3.0, 2.0, 5), widen(-243.0, 162.0));
        // Without 0 inside they are the same to the bit.
        for (li, ui) in [(1.1, 7.3), (-7.3, -1.1)] {
            for p in 3..=8 {
                assert_eq!(
                    product_aux_bounds(li, ui, p),
                    monomial_aux_bounds(li, ui, p)
                );
            }
        }
    }

    /// Sign-definite boxes are unchanged: the repeated-product form collapses to the
    /// endpoint range there, so this stays bound-NEUTRAL for every box that already
    /// worked (CLAUDE.md §5).
    #[test]
    fn monomial_aux_bounds_are_bound_neutral_on_sign_definite_boxes() {
        let mut checks = 0usize;
        for &(li, ui) in &[(1.0, 7.0), (-7.0, -1.0), (0.0, 3.5), (-4.0, 0.0)] {
            for p in 2..=6i32 {
                let (lo, hi) = monomial_aux_bounds(li, ui, p);
                let (a, b) = (li.powi(p), ui.powi(p));
                let (elo, ehi) = if a <= b { widen(a, b) } else { widen(b, a) };
                assert!(
                    (lo - elo).abs() <= 1e-9 * elo.abs().max(1.0)
                        && (hi - ehi).abs() <= 1e-9 * ehi.abs().max(1.0),
                    "box [{li},{ui}] p={p}: got [{lo},{hi}] want [{elo},{ehi}]"
                );
                checks += 1;
            }
        }
        assert_eq!(checks, 20, "probe executed no comparisons");
    }

    /// A non-finite endpoint must not produce a NaN bound: `NaN <= incumbent` is
    /// always false, which silently disables fathoming (C-36 / #723).
    #[test]
    fn monomial_aux_bounds_do_not_return_nan_on_an_infinite_box() {
        let mut checks = 0usize;
        for &(li, ui) in &[
            (f64::NEG_INFINITY, 0.0),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
        ] {
            for p in 2..=5i32 {
                let (lo, hi) = monomial_aux_bounds(li, ui, p);
                assert!(
                    !lo.is_nan() && !hi.is_nan(),
                    "NaN aux bound for [{li},{ui}]^{p}"
                );
                assert!(lo <= hi, "inverted aux bound for [{li},{ui}]^{p}");
                checks += 1;
            }
        }
        assert_eq!(checks, 12, "probe executed no comparisons");
    }

    /// Odd `p` on a straddling box is S-shaped: neither 4-row hull is valid (the
    /// concave branch made the node LP infeasible, i.e. silently fathomed the
    /// optimum). #2421: the two-piece hull fills the first two slots and admits
    /// every true point; the other two stay vacuous.
    #[test]
    fn odd_power_on_a_straddling_box_emits_the_two_piece_hull() {
        let mut checks = 0usize;
        for &(li, ui) in &[(-10.0, 10.0), (-0.5, 3.0), (-2.0, 5.0), (-3.0, 0.4)] {
            for p in [3i32, 5, 7] {
                let rows = monomial_rows(0, 1, li, ui, p);
                assert_eq!(rows[0].nnz, 2, "[{li},{ui}]^{p}: no underestimator");
                assert_eq!(rows[1].nnz, 2, "[{li},{ui}]^{p}: no overestimator");
                assert_eq!((rows[2].nnz, rows[3].nnz), (0, 0));
                let (mut touch_u, mut touch_o) = (f64::INFINITY, f64::INFINITY);
                for k in 0..=400 {
                    let x = li + (ui - li) * (k as f64) / 400.0;
                    let s = x.powi(p);
                    for (ri, r) in rows.iter().enumerate() {
                        let res = r.residual(&[x, s]);
                        assert!(res <= 0.0, "[{li},{ui}]^{p} row {ri} cuts x={x} by {res:e}");
                        if ri == 0 {
                            touch_u = touch_u.min(-res);
                        } else if ri == 1 {
                            touch_o = touch_o.min(-res);
                        }
                        checks += 1;
                    }
                }
                // Each facet passes through its own endpoint of the graph.
                let tol = 1e-6 * (1.0 + li.abs().max(ui.abs()).powi(p));
                assert!(
                    touch_u <= tol && touch_o <= tol,
                    "[{li},{ui}]^{p}: not a facet"
                );
            }
        }
        assert_eq!(checks, 4 * 3 * 401 * 4, "probe executed no comparisons");
    }

    /// #2421: the Rust tangent point is the Python one's port; on boxes where the
    /// tangency is inside, the facet touches the graph at that point.
    #[test]
    fn odd_power_tangent_point_matches_the_closed_form() {
        // For t^3 the tangent from (e, e^3) touches at t = -e/2 (h = (t - e)^2 (2t + e)).
        let mut checks = 0usize;
        for &e in &[-1.0f64, -0.37, -5.0] {
            let t = odd_power_tangent_point(3, e, e, 10.0).unwrap();
            assert!(
                (t - (-e / 2.0)).abs() <= 1e-12 * (1.0 + e.abs()),
                "e={e}: t={t}"
            );
            assert!(t <= -e / 2.0, "e={e}: bracket end not on the near side");
            checks += 1;
        }
        // Far end inside the tangency: certified secant.
        assert_eq!(odd_power_tangent_point(3, -1.0, -1.0, 0.25), None);
        assert_eq!(checks, 3);
    }

    /// Even `p` still gets the real convex hull on a straddling box (`x^p` is convex
    /// on all of R, #861) — the vacuous guard must not swallow it.
    #[test]
    fn even_power_on_a_straddling_box_keeps_its_convex_hull() {
        let mut checks = 0usize;
        for p in [2i32, 4, 6] {
            let rows = monomial_rows(0, 1, -2.0, 5.0, p);
            assert!(rows.iter().all(|r| r.nnz == 2), "even p={p} lost its rows");
            // Every row must admit the true point (x, x^p) across the box.
            for k in 0..=50 {
                let x = -2.0 + 7.0 * (k as f64) / 50.0;
                let s = x.powi(p);
                for r in rows.iter() {
                    let act = r.coeffs[0] * x + r.coeffs[1] * s;
                    assert!(act <= r.rhs + 1e-6, "row cuts (x={x}, x^{p}={s})");
                    checks += 1;
                }
            }
        }
        assert!(checks > 0, "probe executed no comparisons");
    }

    #[test]
    fn abs_secant_contains_the_graph_and_mirrors_emit_abs_secant() {
        // #2421: the secant is valid on every sampled graph point of the box, is
        // `w <= t` / `w <= -t` on a sign-definite box and the chord through both
        // endpoint images when the box straddles 0.
        let mut checked = 0usize;
        for &(coeff, cst, li, ui) in &[
            (1.0, 0.0, -1000.0, 1000.0),
            (1.0, 0.0, -1e15, 0.05),
            (2.0, -3.0, 0.5, 4.0),
            (-0.5, 1.0, -2.0, 10.0),
            (1.0, 0.0, -3.0, -1.0),
        ] {
            let r = affine_abs_secant_row(0, 1, coeff, cst, li, ui);
            assert_eq!(r.nnz, 2);
            let (alo, ahi) = affine_abs_aux_bounds(coeff, cst, li, ui);
            for k in 0..=200 {
                let xv = li + (ui - li) * (k as f64) / 200.0;
                let wv = (coeff * xv + cst).abs();
                let lhs = r.coeffs[0] * xv + r.coeffs[1] * wv;
                assert!(
                    lhs <= r.rhs + 1e-9 * (1.0 + r.rhs.abs()),
                    "abs secant cuts ({xv},{wv})"
                );
                assert!(wv >= alo && wv <= ahi, "abs {wv} outside aux [{alo},{ahi}]");
                checked += 1;
            }
        }
        assert_eq!(checked, 5 * 201);
        // Sign-definite boxes: the secant is the line itself.
        let r = affine_abs_secant_row(0, 1, 1.0, 0.0, 1.0, 4.0);
        assert_eq!((r.coeffs[0], r.coeffs[1]), (-1.0, 1.0));
        let r = affine_abs_secant_row(0, 1, 1.0, 0.0, -4.0, -1.0);
        assert_eq!((r.coeffs[0], r.coeffs[1]), (1.0, 1.0));
        // Symmetric straddle: slope 0, the row is w <= hi (the cold build's {w: 1}).
        let r = affine_abs_secant_row(0, 1, 1.0, 0.0, -1000.0, 1000.0);
        assert_eq!(r.coeffs[0], 0.0);
        assert!(r.rhs >= 1000.0 && r.rhs < 1000.0 * (1.0 + 1e-9));
        // Degenerate / non-_finite boxes: vacuous, as `_emit_abs_secant` emits none.
        assert_eq!(affine_abs_secant_row(0, 1, 1.0, 0.0, 2.0, 2.0).nnz, 0);
        assert_eq!(affine_abs_secant_row(0, 1, 1.0, 0.0, -1e20, 1.0).nnz, 0);
        assert_eq!(affine_abs_aux_bounds(1.0, 0.0, -2.0, 3.0).0, 0.0);
    }

    // --- DISCOPT_KERNEL_TRILINEAR: a trilinear product `w = x*y*z` is lowered by the
    //     cold build (`uniform_relax._fold_product`) to two McCormick products, an
    //     intermediate `t = x*y` and `w = t*z`; the kernel regenerates each as a
    //     `BlfTerm` through `bilinear_linform_rows`. ---

    /// Columns of the trilinear fixture: x, y, z, then `w` (the trilinear aux, col 3)
    /// and the intermediate `t = x*y` (col 4), the build's own layout.
    const TRI_ROOT_LO: [f64; 5] = [-1.0, 0.5, -2.0, -12.000000000000004, -3.0];
    const TRI_ROOT_HI: [f64; 5] = [2.0, 3.0, -0.5, 6.000000000000002, 6.0];

    /// The two products' rows on a box, in the build's order (`t` first).
    fn trilinear_chain_rows(lo: &[f64], hi: &[f64]) -> Vec<(Vec<usize>, Vec<f64>, f64)> {
        let mut out = Vec::new();
        bilinear_linform_rows(&[0], &[1.0], 0.0, &[1], &[1.0], 0.0, 4, lo, hi, &mut out);
        bilinear_linform_rows(&[4], &[1.0], 0.0, &[2], &[1.0], 0.0, 3, lo, hi, &mut out);
        out
    }

    /// Root rows = the cold build's rows for `min x*y*z + x` over
    /// `x in [-1, 2], y in [0.5, 3], z in [-2, -0.5]`, EXACTLY (the build's
    /// `rel.model._A_ub` / `_b_ub` printed with `repr`, guard included), so the
    /// kernel's root relaxation of a trilinear term is the Python one.
    #[test]
    fn trilinear_chain_matches_python_reference() {
        assert!(
            super::outward_rounding_enabled(),
            "the #956 guard is off; the fixture assumes it"
        );
        let rows = trilinear_chain_rows(&TRI_ROOT_LO, &TRI_ROOT_HI);
        // (col, coeff) sorted by column, rhs -- the build's rows 0..8.
        let expect: [(&[(usize, f64)], f64); 8] = [
            (&[(0, 0.5), (1, -1.0), (4, -1.0)], -0.4999999999999627),
            (&[(0, 3.0), (1, 2.0), (4, -1.0)], 6.000000000000085),
            (&[(0, -0.5), (1, -2.0), (4, 1.0)], -0.9999999999999503),
            (&[(0, -3.0), (1, 1.0), (4, 1.0)], 3.000000000000064),
            (&[(2, -3.0), (3, -1.0), (4, -2.0)], 6.000000000000128),
            (&[(2, 6.0), (3, -1.0), (4, -0.5)], -2.9999999999998934),
            (&[(2, -6.0), (3, 1.0), (4, 2.0)], 12.00000000000017),
            (&[(2, 3.0), (3, 1.0), (4, 0.5)], -1.49999999999992),
        ];
        assert_eq!(rows.len(), expect.len());
        for ((cols, coeffs, rhs), (want, want_rhs)) in rows.iter().zip(expect.iter()) {
            let mut got: Vec<(usize, f64)> =
                cols.iter().copied().zip(coeffs.iter().copied()).collect();
            got.sort_by_key(|&(c, _)| c);
            assert_eq!(got.as_slice(), *want);
            assert_eq!(*rhs, *want_rhs);
        }
        // The root aux enclosures are the build's column bounds (guard included).
        let (tl, th) = bilinear_linform_aux_bounds(
            &[0],
            &[1.0],
            0.0,
            &[1],
            &[1.0],
            0.0,
            &TRI_ROOT_LO,
            &TRI_ROOT_HI,
        );
        assert!(tl <= -3.0 && th >= 6.0 && tl > -3.0 - 1e-12 && th < 6.0 + 1e-12);
    }

    /// Every row of the chain is valid on every sub-box: sampled sub-boxes of the
    /// root, with `t`'s box either re-derived from the sub-box (the kernel's
    /// propagation) or left at the root (propagation off), never cut a true point
    /// `(x, y, z, x*y*z, x*y)`, and `w`'s enclosure over `t`'s box holds it.
    #[test]
    fn trilinear_chain_rows_never_cut_a_true_point_on_any_sub_box() {
        assert!(
            super::outward_rounding_enabled(),
            "the #956 guard is off; the fixture assumes it"
        );
        let mut seed: u64 = 0x2b99_2f0e_1d3c_4a57;
        let mut unif = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mut checked = 0usize;
        for case in 0..200 {
            let mut lo = TRI_ROOT_LO.to_vec();
            let mut hi = TRI_ROOT_HI.to_vec();
            for k in 0..3 {
                let (a, b) = (unif(), unif());
                let (a, b) = if a <= b { (a, b) } else { (b, a) };
                let w = TRI_ROOT_HI[k] - TRI_ROOT_LO[k];
                lo[k] = TRI_ROOT_LO[k] + a * w;
                hi[k] = TRI_ROOT_LO[k] + b * w;
            }
            if case % 2 == 0 {
                // Propagated: t's box from the sub-box, then w's from t and z.
                let (tl, th) =
                    bilinear_linform_aux_bounds(&[0], &[1.0], 0.0, &[1], &[1.0], 0.0, &lo, &hi);
                lo[4] = tl.max(TRI_ROOT_LO[4]);
                hi[4] = th.min(TRI_ROOT_HI[4]);
                let (wl, wh) =
                    bilinear_linform_aux_bounds(&[4], &[1.0], 0.0, &[2], &[1.0], 0.0, &lo, &hi);
                lo[3] = wl.max(TRI_ROOT_LO[3]);
                hi[3] = wh.min(TRI_ROOT_HI[3]);
            }
            let rows = trilinear_chain_rows(&lo, &hi);
            assert_eq!(rows.len(), 8, "a finite box emits every row");
            for _ in 0..50 {
                let x = lo[0] + unif() * (hi[0] - lo[0]);
                let y = lo[1] + unif() * (hi[1] - lo[1]);
                let z = lo[2] + unif() * (hi[2] - lo[2]);
                let t = x * y;
                let w = t * z;
                assert!(
                    t >= lo[4] && t <= hi[4],
                    "t = {t} outside [{}, {}]",
                    lo[4],
                    hi[4]
                );
                assert!(
                    w >= lo[3] && w <= hi[3],
                    "w = {w} outside [{}, {}]",
                    lo[3],
                    hi[3]
                );
                let pt = [x, y, z, w, t];
                for (cols, coeffs, rhs) in &rows {
                    let mut act = -rhs;
                    for (k, &c) in coeffs.iter().enumerate() {
                        act += c * pt[cols[k]];
                    }
                    assert!(act <= 0.0, "case {case}: true point cut by {act:e}");
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 200 * 50 * 8, "probe did not fire as expected");
    }

    /// `DISCOPT_KERNEL_POLE_AUX`: the one-sided enclosure of `t**p` (`p < 0`) over a
    /// base box holding the pole contains `t**p` at every real point of the box, and
    /// is finite on the side the monotone branch bounds.
    #[test]
    fn neg_pow_pole_bounds_contain_every_true_point() {
        let boxes = [
            (0.0, 2.0),
            (0.0, 1e-6),
            (-1e-16, 0.5),
            (-3.0, 0.0),
            (-2.0, 5.0),
            (-0.25, 0.1),
        ];
        let mut checked = 0usize;
        let mut finite_side = 0usize;
        for &p in &[-0.5, -1.5, -1.0, -2.0, -3.0, -4.0] {
            for &(a, b) in &boxes {
                let (lo, hi) = affine_pow_aux_bounds(1.0, 0.0, a, b, p);
                assert!(lo <= hi);
                if lo.is_finite() || hi.is_finite() {
                    finite_side += 1;
                }
                for k in 0..=400 {
                    let t = a + (b - a) * (k as f64) / 400.0;
                    let v = t.powf(p);
                    if t == 0.0 || !v.is_finite() {
                        continue; // the pole, or no real value (t < 0, fractional p)
                    }
                    assert!(
                        lo <= v && v <= hi,
                        "p={p} box=[{a},{b}] t={t}: {v} not in [{lo},{hi}]"
                    );
                    checked += 1;
                }
            }
        }
        // (0, 2) and (0, 1e-6) for all six; (-1e-16, 0.5) and (-0.25, 0.1) for the
        // two fractional; (-3, 0) and (-2, 5) for the even and odd integers as stated.
        assert!(
            finite_side >= 6 * 2 + 2 * 2 + 4 + 2,
            "finite sides: {finite_side}"
        );
        assert!(checked > 10_000, "probe did not fire: {checked}");
        // The corner case of the spin: `(x + y)**-0.5` with `x + y` in `[0, 2e-4]`.
        let (lo, hi) = affine_pow_aux_bounds(1.0, 0.0, 0.0, 2e-4, -0.5);
        assert!(lo > 70.0 && hi == f64::INFINITY, "[{lo}, {hi}]");
    }
}
