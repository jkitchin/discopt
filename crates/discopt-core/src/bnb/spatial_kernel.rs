//! Native spatial-B&B node kernel (issue #764, C1 build-order item 4, core).
//!
//! The item-4 centerpiece: run a spatial-B&B *node* end-to-end inside
//! `discopt-core` — patch the box-dependent McCormick envelopes ([`mccormick_patch`]),
//! assemble the node LP, warm-solve it, and run the in-kernel OBBT sweep
//! ([`obbt_sweep`]) — with no Python boundary crossing. The measured payoff
//! (`issue-764-native-node-kernel-scope.md`, entry experiment step 2): the
//! Python/JAX node of the time (before #1873 took JAX off the solve path) was
//! ~1352 ms on `tanksize`, and ~99.99 % of that was orchestration a native loop
//! removes, for a conservative ~9×.
//!
//! Python hands the *box-independent* structure over once as a [`SpatialKernelSpec`]
//! — the fixed linear rows, the objective, the column count / integrality / global
//! bounds, and per-lifted-term envelope descriptors ([`EnvTerm`]). Rust regenerates
//! every box-dependent envelope row + auxiliary bound in closed form per node. This
//! module is the Rust side of that contract; the PyO3 surface and the tree loop are
//! follow-on increments that compose [`solve_spatial_node`].
//!
//! Column layout: `0..n_orig` are the original (branchable) variables the node box
//! applies to; `n_orig..n_cols` are the lifted auxiliaries (`w = xᵢxⱼ`, `s = xᵢ^p`,
//! …) whose bounds are derived per box. Standard form assembled for the simplex is
//! `[A | I] z = b` with one slack per `<=` row.

use crate::bnb::mccormick_patch as mc;
use crate::bnb::obbt_sweep::{bound_by_nudged_cost, obbt_probe_sweep, ObbtSweepResult};
use crate::debug::{Column, Own, LIFTED_TEXT};
use crate::lp::basis::Basis;
use crate::lp::simplex::dual::solve_lp_dual_routes_csc;
use crate::lp::simplex::farkas_exact::{farkas_exact_open_by, farkas_exact_open_enabled};
use crate::lp::simplex::persistent::completed_start;
use crate::lp::simplex::recession::{Program, SECOND_LOOK};
use crate::lp::simplex::refine::{ns_safe_bound_csc, scaled_dual_for_open_columns_csc};
use crate::lp::simplex::sparse::SparseCols;
use crate::lp::simplex::{
    dual::solve_lp_warm_csc, primal::solve_lp_cols_scaled, LpStatus, SimplexOptions,
};
use crate::text::{univariate, Text};

/// A box-independent linear constraint row `sum(coeffs[k] * x[cols[k]]) <= rhs`
/// (senses are normalized to `<=` by the Python producer; an `==` row is two `<=`).
#[derive(Clone, Debug, PartialEq)]
pub struct FixedRow {
    /// Structural column indices touched by this row.
    pub cols: Vec<usize>,
    /// Coefficients aligned with `cols`.
    pub coeffs: Vec<f64>,
    /// Right-hand side of the `<= rhs` inequality.
    pub rhs: f64,
}

/// One lifted term whose McCormick envelope rows + auxiliary-variable bounds are
/// regenerated per node box. Each variant names its operand column(s) and its
/// output (auxiliary) column, and delegates to [`mccormick_patch`] for the math.
#[derive(Clone, Copy, Debug)]
pub enum EnvTerm {
    /// `w = x_i * x_j` — 4 McCormick rows.
    Bilinear {
        /// First operand column.
        i: usize,
        /// Second operand column.
        j: usize,
        /// Output (auxiliary) column `w`.
        w: usize,
    },
    /// `s = x_i^p` on a sign-definite box — 4 rows (secant + 3 tangents).
    Monomial {
        /// Operand column.
        i: usize,
        /// Output column `s`.
        s: usize,
        /// Integer power `p >= 2`.
        p: i32,
        /// `DISCOPT_KERNEL_BLF_HOLD`: a row whose payload reaches `_BIG` is emitted
        /// empty (`mc::monomial_rows_dropping_big`), matching the cold build the
        /// producer admitted the model against.
        ///
        /// Carried in the spec (`monomial_hold_big`), never read from the
        /// environment here. It used to be a process-wide `OnceLock` over the env var
        /// while the producer re-reads it per solve, so a process whose first
        /// kernel solve ran under `=0` kept emitting the full rows for every later
        /// solve the producer had admitted under the default: measured, a
        /// `test_1236_cheap_first_lift_gate` nvs14 solve followed by
        /// `test_kernel_obj_floor` turned that test's `optimal` in 328 nodes into
        /// `node_limit` at 20,000 (the intermittent Linux CI failure).
        hold_big: bool,
    },
    /// `w = (coeff*x_j + cst)^2` — 4 rows.
    AffineSquare {
        /// Operand column.
        j: usize,
        /// Output column `w`.
        w: usize,
        /// Affine coefficient.
        coeff: f64,
        /// Affine constant.
        cst: f64,
    },
    /// `w = sqrt(coeff*x + cst)` — the concave univariate envelope (4 rows, or the
    /// aux-floor only when degenerate/undefined).
    Sqrt {
        /// Operand column.
        x: usize,
        /// Output column `w`.
        w: usize,
        /// Affine coefficient inside the sqrt.
        coeff: f64,
        /// Affine constant inside the sqrt.
        cst: f64,
    },
    /// #2142: `w = (coeff*x + cst)^p` — the `_emit_1d` envelope of a 1-D power atom
    /// over an affine single-column base: 4 rows, some of them vacuous where the
    /// cold build drops the row, or none (aux floor only) on a degenerate box or one
    /// with no curvature verdict. The producer registers integer `p < 0` (#2142)
    /// and, under `DISCOPT_KERNEL_REAL_POW`, any real `p` of a `_build_power` atom
    /// (#2421).
    AffinePow {
        /// Operand column.
        x: usize,
        /// Output column `w`.
        w: usize,
        /// Affine coefficient.
        coeff: f64,
        /// Affine constant.
        cst: f64,
        /// Exponent (an integer is carried exactly).
        p: f64,
    },
    /// #2421: `w = |coeff*x + cst|` -- the secant only (1 row, vacuous where the
    /// cold build drops it); `w >= +-t` are box-independent fixed rows.
    AffineAbs {
        /// Operand column.
        x: usize,
        /// Output column `w`.
        w: usize,
        /// Affine coefficient.
        coeff: f64,
        /// Affine constant.
        cst: f64,
    },
}

impl EnvTerm {
    /// The auxiliary (output) column this term defines.
    pub fn aux_col(&self) -> usize {
        match *self {
            EnvTerm::Bilinear { w, .. } => w,
            EnvTerm::Monomial { s, .. } => s,
            EnvTerm::AffineSquare { w, .. } => w,
            EnvTerm::Sqrt { w, .. } => w,
            EnvTerm::AffinePow { w, .. } => w,
            EnvTerm::AffineAbs { w, .. } => w,
        }
    }

    /// Closed-form auxiliary-variable bounds over the node box `(lo, hi)` (indexed
    /// by structural column). `None` for `Sqrt` on a base box that dips below 0.
    fn aux_bounds(&self, lo: &[f64], hi: &[f64]) -> Option<(f64, f64)> {
        Some(match *self {
            EnvTerm::Bilinear { i, j, .. } => mc::bilinear_aux_bounds(lo[i], hi[i], lo[j], hi[j]),
            EnvTerm::Monomial { i, p, .. } => mc::monomial_aux_bounds(lo[i], hi[i], p),
            EnvTerm::AffineSquare { j, coeff, cst, .. } => {
                mc::affine_square_aux_bounds(coeff, cst, lo[j], hi[j])
            }
            EnvTerm::Sqrt { x, coeff, cst, .. } => {
                return mc::sqrt_aux_bounds(coeff, cst, lo[x], hi[x])
            }
            EnvTerm::AffinePow {
                x, coeff, cst, p, ..
            } => mc::affine_pow_aux_bounds(coeff, cst, lo[x], hi[x], p),
            EnvTerm::AffineAbs { x, coeff, cst, .. } => {
                mc::affine_abs_aux_bounds(coeff, cst, lo[x], hi[x])
            }
        })
    }

    /// Generate this term's envelope rows over the node box, pushing each as
    /// `(cols, coeffs, rhs)` (a `<= rhs` row) onto `out`.
    fn push_rows(&self, lo: &[f64], hi: &[f64], out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>) {
        let emit = |rows: &[mc::EnvRow], out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>| {
            for r in rows {
                out.push((r.cols[..r.nnz].to_vec(), r.coeffs[..r.nnz].to_vec(), r.rhs));
            }
        };
        match *self {
            EnvTerm::Bilinear { i, j, w } => {
                emit(&mc::bilinear_rows(i, j, w, lo[i], hi[i], lo[j], hi[j]), out)
            }
            EnvTerm::Monomial { i, s, p, hold_big } => {
                if hold_big {
                    emit(&mc::monomial_rows_dropping_big(i, s, lo[i], hi[i], p), out)
                } else {
                    emit(&mc::monomial_rows(i, s, lo[i], hi[i], p), out)
                }
            }
            EnvTerm::AffineSquare { j, w, coeff, cst } => {
                emit(&mc::affine_square_rows(j, w, coeff, cst, lo[j], hi[j]), out)
            }
            EnvTerm::Sqrt { x, w, coeff, cst } => {
                if let Some(rows) =
                    mc::univariate_rows(x, w, coeff, cst, lo[x], hi[x], mc::Univariate::Sqrt)
                {
                    emit(&rows, out);
                }
                // else: degenerate/undefined base box -> aux-floor only, no rows.
            }
            EnvTerm::AffinePow {
                x,
                w,
                coeff,
                cst,
                p,
            } => {
                if let Some(rows) =
                    mc::univariate_rows(x, w, coeff, cst, lo[x], hi[x], mc::Univariate::Pow(p))
                {
                    emit(&rows, out);
                }
            }
            EnvTerm::AffineAbs { x, w, coeff, cst } => emit(
                &[mc::affine_abs_secant_row(x, w, coeff, cst, lo[x], hi[x])],
                out,
            ),
        }
    }
}

/// A product of two affine forms `w = A * B`, `A = a_const + Σ a_coeffs·x[a_cols]`
/// and likewise `B`, relaxed by the general McCormick envelope
/// ([`mccormick_patch::bilinear_linform_rows`]). This is the variable × linear-form /
/// linear-form × linear-form product the factorable engine emits when a bilinear
/// factor is a linear combination it did not lift to its own column
/// (`_emit_mccormick`); its envelope rows span all of `a_cols ∪ b_cols ∪ {w}`, so —
/// unlike the fixed-width [`EnvTerm`] variants — it carries variable-length forms.
#[derive(Clone, Debug)]
pub struct BlfTerm {
    /// Columns of the first affine form `A`.
    pub a_cols: Vec<usize>,
    /// Coefficients of `A`, aligned with `a_cols`.
    pub a_coeffs: Vec<f64>,
    /// Constant term of `A`.
    pub a_const: f64,
    /// Columns of the second affine form `B`.
    pub b_cols: Vec<usize>,
    /// Coefficients of `B`, aligned with `b_cols`.
    pub b_coeffs: Vec<f64>,
    /// Constant term of `B`.
    pub b_const: f64,
    /// Output (auxiliary) column `w = A * B`.
    pub w: usize,
    /// `w = A^2`: the producer sets `A == B` and asks for the square's exact 1-D
    /// envelope (secant + tangents at `t_lo`, mid, `t_hi` of `t = A`,
    /// [`mccormick_patch::linform_square_rows`]) and the `[0, max]` aux range,
    /// mirroring `uniform_relax._build_power`'s `_emit_1d` rows for the square of a
    /// multi-column affine form. `false` is the McCormick product.
    pub square: bool,
    /// #2472: ranges fixed rows place on `A` (`[0]`) and `B` (`[1]`), set by
    /// [`attach_form_row_ranges`]; [`mc::NO_FORM_RANGE`] when none (the default,
    /// and always with `SpatialTreeConfig::form_row_range` off).
    pub form_ranges: [(f64, f64); 2],
    /// #2472: for a square, also clip `A`'s enclosure by the inverse of the aux
    /// box (`|A| <= sqrt(w_hi)`, and `|A| >= sqrt(w_lo)` on the sign `A` keeps), the
    /// node-LP mirror of the reverse step `spatial_propagate::propagate_square`
    /// already takes. Set by [`attach_form_row_ranges`]; `false` by default.
    pub clip_by_aux: bool,
}

impl BlfTerm {
    /// The box enclosures of `A` and `B`, each clipped to its `form_ranges` entry.
    pub fn form_intervals(&self, lo: &[f64], hi: &[f64]) -> [(f64, f64); 2] {
        let a = mc::linform_interval(&self.a_cols, &self.a_coeffs, self.a_const, lo, hi);
        let b = mc::linform_interval(&self.b_cols, &self.b_coeffs, self.b_const, lo, hi);
        let mut a = mc::clip_form_interval(a, self.form_ranges[0]);
        if self.square && self.clip_by_aux {
            a = mc::clip_form_interval(a, square_root_range(a, lo[self.w], hi[self.w]));
        }
        [a, mc::clip_form_interval(b, self.form_ranges[1])]
    }
}

/// #2472: the range `t = A` keeps given `w = t^2` in `[w_lo, w_hi]` and `t`'s
/// enclosure `(t_lo, t_hi)`: `|t| <= sqrt(w_hi)`, and of the two branches
/// `t <= -sqrt(w_lo)`, `t >= sqrt(w_lo)` the one the enclosure does not exclude. Roots are widened outward by a few ulps, so the range
/// contains every exact root; a non-finite `w` bound leaves that side open.
fn square_root_range((t_lo, t_hi): (f64, f64), w_lo: f64, w_hi: f64) -> (f64, f64) {
    const UP: f64 = 1.0 + 8.0 * f64::EPSILON;
    const DOWN: f64 = 1.0 - 8.0 * f64::EPSILON;
    let (mut lo, mut hi) = mc::NO_FORM_RANGE;
    if w_hi.is_finite() && w_hi >= 0.0 {
        let r = w_hi.sqrt() * UP;
        lo = -r;
        hi = r;
    }
    if w_lo.is_finite() && w_lo > 0.0 {
        // `t^2 >= w_lo` leaves `t <= -rl` or `t >= rl`; an enclosure that misses
        // one branch keeps the other (no sign test: a row range widened by its
        // slack ends at +1e-9, not 0).
        let rl = w_lo.sqrt() * DOWN;
        if t_hi < rl {
            hi = hi.min(-rl);
        } else if t_lo > -rl {
            lo = lo.max(rl);
        }
    }
    (lo, hi)
}

/// #2472: `t_lo <= cst + coeffs . x[cols] <= t_hi` as `<=` rows, each side only
/// where it is tighter than the form's box enclosure and finite. Widened outward by
/// `1e-12 (1 + |v|)` for the rounding of the enclosure.
fn push_form_enclosure_rows(
    cols: &[usize],
    coeffs: &[f64],
    cst: f64,
    (t_lo, t_hi): (f64, f64),
    lo: &[f64],
    hi: &[f64],
    out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>,
) {
    let (b_lo, b_hi) = mc::linform_interval(cols, coeffs, cst, lo, hi);
    if t_hi < b_hi && mc::py_finite(t_hi) {
        let rhs = t_hi - cst + 1e-12 * (1.0 + t_hi.abs());
        out.push((cols.to_vec(), coeffs.to_vec(), rhs));
    }
    if t_lo > b_lo && mc::py_finite(t_lo) {
        let rhs = cst - t_lo + 1e-12 * (1.0 + t_lo.abs());
        out.push((cols.to_vec(), coeffs.iter().map(|v| -v).collect(), rhs));
    }
}

/// `form` merged by column (summing repeated entries), zero entries dropped, sorted.
pub(super) fn merged_form(cols: &[usize], coeffs: &[f64]) -> Vec<(usize, f64)> {
    let mut m: Vec<(usize, f64)> = Vec::with_capacity(cols.len());
    for (&c, &v) in cols.iter().zip(coeffs) {
        match m.iter_mut().find(|(k, _)| *k == c) {
            Some(e) => e.1 += v,
            None => m.push((c, v)),
        }
    }
    m.retain(|&(_, v)| v != 0.0);
    m.sort_unstable_by_key(|&(c, _)| c);
    m
}

/// #2472 (`SpatialTreeConfig::form_row_range`): for every affine-form operand of a
/// [`BlfTerm`] over two or more columns, the range a fixed row places on that same
/// linear form. A row `sum r_k x_k <= rhs` whose columns are the form's and whose
/// coefficients are a common multiple `a_k = lam * r_k` of the form's bounds the form
/// `t = cst + sum a_k x_k` by `t <= cst + lam * rhs` (`lam > 0`) or `t >= cst + lam *
/// rhs` (`lam < 0`); an equality is two such rows and bounds both sides. Sound: every
/// feasible point satisfies every fixed row. Each bound is widened outward by `1e-9
/// (1 + |bound|)` for the rounding of `lam * rhs`, plus `|lam|` times the tolerance a
/// point may miss the row by (#2826, `propagation_tol`), and a multiple is accepted only
/// when every ratio agrees to `1e-12` relative. An operand that is also the argument of an
/// atom has the range of the atom's domain (#2942). Returns how many terms got a range.
pub fn attach_form_row_ranges(spec: &mut SpatialKernelSpec) -> usize {
    use std::collections::HashMap;
    let mut by_cols: HashMap<Vec<usize>, Vec<(Vec<f64>, f64)>> = HashMap::new();
    for fr in &spec.fixed_rows {
        let m = merged_form(&fr.cols, &fr.coeffs);
        if m.len() < 2 || !fr.rhs.is_finite() {
            continue;
        }
        let (cols, coeffs): (Vec<usize>, Vec<f64>) = m.into_iter().unzip();
        by_cols.entry(cols).or_default().push((coeffs, fr.rhs));
    }
    // The arguments of atoms with a domain, which no point leaves by any tolerance: at an end
    // of 0 the product with an open factor (`t log t`) has a bound, and just past it none.
    type Argument = (Vec<f64>, f64, (f64, f64));
    let mut arguments: HashMap<Vec<usize>, Vec<Argument>> = HashMap::new();
    for t in &spec.uni_terms {
        let domain = t.atom.domain();
        if domain != mc::NO_FORM_RANGE && mc::domain_clip_enabled() {
            let (cols, coeffs) = merged_form(&t.cols, &t.coeffs).into_iter().unzip();
            let own = arguments.entry(cols).or_default();
            own.push((coeffs, t.cst, domain));
        }
    }
    let row_tol = crate::bnb::spatial_propagate::propagation_tol();
    let mut n_attached = 0usize;
    for t in &mut spec.blf_terms {
        let forms = [
            (&t.a_cols, &t.a_coeffs, t.a_const),
            (&t.b_cols, &t.b_coeffs, t.b_const),
        ];
        let mut ranges = [mc::NO_FORM_RANGE; 2];
        for (side, (cols, coeffs, cst)) in forms.into_iter().enumerate() {
            let m = merged_form(cols, coeffs);
            if m.len() < 2 || !cst.is_finite() {
                continue;
            }
            let (fcols, fco): (Vec<usize>, Vec<f64>) = m.into_iter().unzip();
            let (mut lo, mut hi) = mc::NO_FORM_RANGE;
            for (rco, rhs) in by_cols.get(&fcols).into_iter().flatten() {
                let lam = fco[0] / rco[0];
                if !lam.is_finite() || lam == 0.0 {
                    continue;
                }
                let proportional = fco.iter().zip(rco).all(|(&a, &r)| {
                    (a - lam * r).abs() <= 1e-12 * a.abs().max(lam.abs() * r.abs())
                });
                if !proportional {
                    continue;
                }
                let bound = cst + lam * rhs;
                if !bound.is_finite() {
                    continue;
                }
                let slack = 1e-9 * (1.0 + bound.abs()) + lam.abs() * row_tol * rhs.abs().max(1.0);
                if lam > 0.0 {
                    hi = hi.min(bound + slack);
                } else {
                    lo = lo.max(bound - slack);
                }
            }
            for (own, c, (least, most)) in arguments.get(&fcols).into_iter().flatten() {
                if (own, *c) == (&fco, cst) {
                    (lo, hi) = (lo.max(*least), hi.min(*most));
                }
            }
            ranges[side] = (lo, hi);
        }
        if ranges != [mc::NO_FORM_RANGE; 2] {
            n_attached += 1;
        }
        t.form_ranges = ranges;
        t.clip_by_aux = t.square;
    }
    n_attached
}

/// #2421: a univariate atom of an affine form, `w = atom(t)` with
/// `t = cst + Σ coeffs·x[cols]` over any structural columns (originals or
/// auxiliaries), relaxed per box by [`mccormick_patch::univariate_form_rows`] --
/// the `_emit_1d` envelope of an atom whose base is not one original column
/// (`log(x0 + x1)`, `exp(aux)`, `(x0 - x1)**2`).
#[derive(Clone, Debug)]
pub struct UniTerm {
    /// Columns of the base form.
    pub cols: Vec<usize>,
    /// Coefficients of the base form, aligned with `cols`.
    pub coeffs: Vec<f64>,
    /// Constant of the base form.
    pub cst: f64,
    /// Output (auxiliary) column `w`.
    pub w: usize,
    /// The atom.
    pub atom: mc::Univariate,
    /// #2420 composition: when the tree picks `w` to split, split the widest
    /// column of the argument instead (recursively, through a `UniTerm` whose
    /// output that column is). Forward propagation carries an argument's split
    /// to `w`; nothing carries a split of `w` back to the argument, so a tree
    /// that keeps splitting a wide atom output (`_fr * t^6` on ex8_1_2, with
    /// `t = 10.8 - 4.2 cos x`) narrows `w` and never `x`.
    pub branch_through: bool,
}

impl UniTerm {
    /// The argument `t` at the point `x`.
    pub fn arg(&self, x: &[f64]) -> f64 {
        self.cst
            + self
                .cols
                .iter()
                .zip(self.coeffs.iter())
                .map(|(&c, &a)| a * x[c])
                .sum::<f64>()
    }

    /// The base form's interval over the box (outward rounded), less what lies outside the
    /// domain of the atom ([`mc::Univariate::domain`]). All of it where nothing is left: that such a
    /// box is empty is for the domain's own rows to say. Of a box that only touches the edge the
    /// edge is left, `[0, 0]` for `log` over `[-1, 0]`, where the atom may have no value: the
    /// callers leave out a bound or a row that is not finite.
    ///
    /// The box of `x0` and `x1` cannot follow the line `x0 + x1 + 4 = 0`, so boxes on it reach
    /// past the edge of `log(x0 + x1 + 4)` however small they are. The atom said nothing
    /// there, and the bound stood still (#2942).
    pub fn t_interval(&self, lo: &[f64], hi: &[f64]) -> (f64, f64) {
        let (l, h) = mc::affine_form_interval(&self.cols, &self.coeffs, self.cst, lo, hi);
        let (least, most) = self.atom.domain();
        if (l < least || h > most) && l <= most && h >= least && mc::domain_clip_enabled() {
            return (l.max(least), h.min(most));
        }
        (l, h)
    }

    /// `atom(t)` at the point `x`; `None` where it is not finite. A base form a
    /// rounding error below a domain edge of 0 is read at the edge (#2430,
    /// `spatial_tree::snap_domain_edge`).
    pub fn true_value(&self, x: &[f64]) -> Option<f64> {
        let t = self.arg(x);
        let mut v = self.atom.f(t);
        if !v.is_finite() {
            let scale: f64 = self.coeffs.iter().map(|a| a.abs()).sum();
            v = self.atom.f(crate::bnb::spatial_tree::snap_domain_edge(
                t, scale, self.cst,
            ));
        }
        v.is_finite().then_some(v)
    }
}

/// #2421 (`DISCOPT_KERNEL_NORM_OA`): `w = ||u(x)||_2`, the Euclidean norm of affine
/// forms `u_i = a_i . x + b_i` (a lifted `sqrt(sum c_i L_i**2)` with `c_i > 0`,
/// `u_i = sqrt(c_i) L_i`). The default build lifts it to an exact convex OA aux;
/// the kernel's atom rows (`sqrt` secant over the sum of squares) are looser.
///
/// Rows, regenerated per box: `w >= g . u(x)` for unit directions `g`. Each is valid
/// on every point, by Cauchy-Schwarz (`g . u <= ||g|| ||u|| <= ||u||`), so no
/// function value enters it and the box only chooses where it is tight: the
/// direction of `u` at the box center, and at each corner of the box of `u`
/// (`d <= 3`), else `+-e_i`. The count is fixed per term (an undefined direction
/// pushes an empty row), so the row layout does not depend on the box.
#[derive(Clone, Debug)]
pub struct NormTerm {
    /// Output column `w`.
    pub w: usize,
    /// The forms `u_i`: `(cols, coeffs, cst)`.
    pub forms: Vec<(Vec<usize>, Vec<f64>, f64)>,
}

/// Directions past which a term uses `+-e_i` instead of the corners of the `u` box.
const NORM_CORNER_MAX_DIM: usize = 3;

impl NormTerm {
    /// Rows this term pushes per box (constant).
    pub fn n_rows(&self) -> usize {
        let d = self.forms.len();
        if d <= NORM_CORNER_MAX_DIM {
            1 + (1usize << d)
        } else {
            1 + 2 * d
        }
    }

    fn u_at(&self, x: &[f64]) -> Vec<f64> {
        self.forms
            .iter()
            .map(|(c, a, b)| b + c.iter().zip(a).map(|(&j, &v)| v * x[j]).sum::<f64>())
            .collect()
    }

    /// `||u(x)||` at a point; `None` where it is not finite.
    pub fn true_value(&self, x: &[f64]) -> Option<f64> {
        let v = self.u_at(x).iter().map(|t| t * t).sum::<f64>().sqrt();
        v.is_finite().then_some(v)
    }

    /// Outward enclosure of `||u||` over the box: per form, the smallest and largest
    /// `|u_i|` on its interval.
    pub fn aux_bounds(&self, lo: &[f64], hi: &[f64]) -> (f64, f64) {
        let (mut s_lo, mut s_hi) = (0.0f64, 0.0f64);
        for (c, a, b) in &self.forms {
            let (l, h) = mc::affine_form_interval(c, a, *b, lo, hi);
            let near = if l > 0.0 {
                l
            } else if h < 0.0 {
                -h
            } else {
                0.0
            };
            let far = l.abs().max(h.abs());
            s_lo += near * near;
            s_hi += far * far;
        }
        let w_lo = s_lo.sqrt() * (1.0 - 1e-12);
        let w_hi = s_hi.sqrt() * (1.0 + 1e-12);
        (
            if w_lo.is_finite() { w_lo.max(0.0) } else { 0.0 },
            if w_hi.is_finite() {
                w_hi
            } else {
                f64::INFINITY
            },
        )
    }

    /// One row `-w + g . u(x) <= 0` per direction, with the rounding of its
    /// coefficients relaxed outward over the box; empty where the direction or the
    /// slack is not finite.
    pub fn push_rows(&self, lo: &[f64], hi: &[f64], out: &mut Vec<(Vec<usize>, Vec<f64>, f64)>) {
        let d = self.forms.len();
        let mut dirs: Vec<Vec<f64>> = Vec::with_capacity(self.n_rows());
        let center: Option<Vec<f64>> = {
            let mut xc = lo.to_vec();
            let mut ok = true;
            for (c, _, _) in &self.forms {
                for &j in c {
                    let m = 0.5 * (lo[j] + hi[j]);
                    ok &= m.is_finite();
                    xc[j] = m;
                }
            }
            ok.then(|| self.u_at(&xc))
        };
        dirs.push(center.unwrap_or_else(|| vec![f64::NAN; d]));
        if d <= NORM_CORNER_MAX_DIM {
            let iv: Vec<(f64, f64)> = self
                .forms
                .iter()
                .map(|(c, a, b)| mc::affine_form_interval(c, a, *b, lo, hi))
                .collect();
            for mask in 0..(1usize << d) {
                dirs.push(
                    (0..d)
                        .map(|i| if mask >> i & 1 == 1 { iv[i].1 } else { iv[i].0 })
                        .collect(),
                );
            }
        } else {
            for i in 0..d {
                for s in [1.0, -1.0] {
                    let mut e = vec![0.0; d];
                    e[i] = s;
                    dirs.push(e);
                }
            }
        }
        for v in dirs {
            out.push(
                self.direction_row(&v, lo, hi)
                    .unwrap_or((Vec::new(), Vec::new(), 0.0)),
            );
        }
    }

    /// The tangent at the LP point `x`: `w >= g . u` with `g = u(x)/||u(x)||`, when
    /// `x` violates it by more than `tol (1 + ||u(x)||)`. Its rounding slack is
    /// sized over `(glo, ghi)`, the spec's global bounds, so the row is valid on
    /// every box (a cut may be handed to any descendant and aggregated by dual
    /// proofs). Returns the row and its violation.
    pub fn separate(
        &self,
        x: &[f64],
        glo: &[f64],
        ghi: &[f64],
        tol: f64,
    ) -> Option<(FixedRow, f64)> {
        let u = self.u_at(x);
        let n = u.iter().map(|t| t * t).sum::<f64>().sqrt();
        if !n.is_finite() || x[self.w] >= n - tol * (1.0 + n) {
            return None;
        }
        let (cols, coeffs, rhs) = self.direction_row(&u, glo, ghi)?;
        let act: f64 = cols.iter().zip(&coeffs).map(|(&j, &c)| c * x[j]).sum();
        let viol = act - rhs;
        (viol > tol * (1.0 + n)).then_some((FixedRow { cols, coeffs, rhs }, viol))
    }

    fn direction_row(
        &self,
        v: &[f64],
        lo: &[f64],
        hi: &[f64],
    ) -> Option<(Vec<usize>, Vec<f64>, f64)> {
        let n = v.iter().map(|t| t * t).sum::<f64>().sqrt();
        if !(n.is_finite() && n > 0.0) {
            return None;
        }
        // `||g|| <= 1` after rounding: the computed norm and each quotient are within
        // a few ulps, so a 1e-12 shrink leaves the direction strictly inside the ball.
        let shrink = (1.0 - 1e-12) / n;
        let g: Vec<f64> = v.iter().map(|t| t * shrink).collect();
        let mut cols: Vec<usize> = vec![self.w];
        let mut coeffs: Vec<f64> = vec![-1.0];
        let mut rhs = 0.0f64;
        let mut mag = 0.0f64;
        for (gi, (c, a, b)) in g.iter().zip(&self.forms) {
            rhs -= gi * b;
            mag += (gi * b).abs();
            for (&j, &aj) in c.iter().zip(a) {
                let v = gi * aj;
                match cols.iter().position(|&k| k == j) {
                    Some(p) => coeffs[p] += v,
                    None => {
                        cols.push(j);
                        coeffs.push(v);
                    }
                }
            }
        }
        for (&j, &v) in cols.iter().zip(&coeffs).skip(1) {
            mag += v.abs() * lo[j].abs().max(hi[j].abs());
        }
        // Each coefficient and the constant carry at most a few roundings per term;
        // relax the right-hand side by a margin far above that (sound: it only
        // loosens the row).
        let slack = 1e-12 * (1.0 + mag);
        let rhs = rhs + slack;
        (rhs.is_finite() && coeffs.iter().all(|c| c.is_finite())).then_some((cols, coeffs, rhs))
    }
}

/// The box-independent structure Python hands to the native kernel once per solve.
#[derive(Clone, Debug)]
pub struct SpatialKernelSpec {
    /// Total structural columns (original + lifted auxiliaries).
    pub n_cols: usize,
    /// Number of original (branchable) variables; the node box applies to `0..n_orig`.
    pub n_orig: usize,
    /// Objective `min cᵀx` over the structural columns, length `n_cols`.
    pub c: Vec<f64>,
    /// Integrality flag per structural column, length `n_cols`.
    pub integrality: Vec<bool>,
    /// Global lower/upper bounds per structural column, length `n_cols`.
    pub global_lo: Vec<f64>,
    /// Global upper bounds per structural column, length `n_cols`.
    pub global_hi: Vec<f64>,
    /// Box-independent linear constraint rows (`<= rhs`).
    pub fixed_rows: Vec<FixedRow>,
    /// Fixed-width lifted-term envelope descriptors.
    pub terms: Vec<EnvTerm>,
    /// Affine-form product terms `w = A*B` (variable-width envelopes).
    pub blf_terms: Vec<BlfTerm>,
    /// #2421: univariate atoms of an affine form (variable-width envelopes).
    pub uni_terms: Vec<UniTerm>,
    /// #2421: Euclidean norms of affine forms (rows regenerated per box).
    pub norm_terms: Vec<NormTerm>,
    /// Pairs of columns, neither negative, of which one is 0. The tree splits one that its
    /// point misses into `x_i <= 0` and `x_j <= 0` ([`crate::bnb::complement`]). Empty but
    /// for a model with such rows.
    pub complements: Vec<crate::bnb::complement::Complement>,
    /// Columns `(x, c, r)` for which `r` is 0 wherever `x` is `c`
    /// ([`crate::bnb::point_check::Completion::with_zeros`]). Only propagation reads them.
    pub zeros: Vec<crate::bnb::point_check::Zero>,
    /// Structural columns to probe with OBBT (empty disables the sweep).
    pub obbt_candidates: Vec<usize>,
    /// #1869 (c): separable polynomial floor on the objective, applied per node as
    /// `max(LP bound, floor)`. `None` when the objective has no such minorant.
    pub obj_floor: Option<crate::bnb::obj_floor::ObjFloor>,
}

impl SpatialKernelSpec {
    /// The function each lifted column stands for, in the `names` of the original ones.
    pub(crate) fn lifted(&self, names: &[String]) -> Vec<Own> {
        let mut at: Vec<Option<Is>> = vec![None; self.n_cols];
        let mut put = |w: usize, is: Is| {
            at[w].get_or_insert(is);
        };
        (self.terms.iter().enumerate()).for_each(|(i, t)| put(t.aux_col(), Is::Term(i)));
        (self.blf_terms.iter().enumerate()).for_each(|(i, t)| put(t.w, Is::Product(i)));
        (self.uni_terms.iter().enumerate()).for_each(|(i, t)| put(t.w, Is::Atom(i)));
        (self.norm_terms.iter().enumerate()).for_each(|(i, t)| put(t.w, Is::Norm(i)));
        let mut rows = vec![Vec::new(); self.n_cols];
        for r in &self.fixed_rows {
            for &j in r.cols.iter().filter(|&&j| j >= self.n_orig) {
                if at[j].is_none() {
                    rows[j].push(r);
                }
            }
        }
        let mut lifted = Lifted {
            spec: self,
            at,
            rows,
            texts: names.iter().map(|n| Some(Text::atom(n.as_str()))).collect(),
            reads: vec![Vec::new(); self.n_cols],
            begun: vec![false; self.n_cols],
        };
        lifted.texts.resize(self.n_cols, None);
        let own = (self.n_orig..self.n_cols).map(|w| {
            let text = lifted.text(w).to_string();
            let mut reads = std::mem::take(&mut lifted.reads[w]);
            reads.sort_unstable();
            reads.dedup();
            let reads = reads.iter().map(|&j| Column::at(j, self.n_orig)).collect();
            Own { text, reads }
        });
        own.collect()
    }
}

/// What defines a lifted column: a term by its place in its list.
#[derive(Clone, Copy)]
enum Is {
    Term(usize),
    Product(usize),
    Atom(usize),
    Norm(usize),
}

/// The formulas of the lifted columns as far as they are written.
struct Lifted<'a> {
    spec: &'a SpatialKernelSpec,
    at: Vec<Option<Is>>,
    /// The rows of each lifted column without a term.
    rows: Vec<Vec<&'a FixedRow>>,
    texts: Vec<Option<Text>>,
    reads: Vec<Vec<usize>>,
    begun: Vec<bool>,
}

impl Lifted<'_> {
    fn text(&mut self, w: usize) -> Text {
        if let Some(text) = &self.texts[w] {
            return text.clone();
        }
        if std::mem::replace(&mut self.begun[w], true) {
            return Text::atom("..."); // two that a row ties to each other
        }
        let text = match self.at[w] {
            Some(is) => self.term(w, is),
            None => self.row(w).unwrap_or_else(|| Text::atom("auxiliary")),
        };
        let text = text.cut(LIFTED_TEXT);
        self.texts[w] = Some(text.clone());
        text
    }

    /// `sum coeffs * cols + c`, read by `w`.
    fn form(&mut self, w: usize, cols: &[usize], coeffs: &[f64], c: f64) -> Text {
        self.reads[w].extend(cols);
        let parts = cols.iter().zip(coeffs).map(|(&j, &a)| (a, self.text(j)));
        Text::sum(parts.collect::<Vec<_>>(), c)
    }

    fn term(&mut self, w: usize, is: Is) -> Text {
        use mc::Univariate::{Abs, Pow, Sqrt};
        let spec = self.spec;
        match is {
            Is::Term(i) => {
                let (of, x, coeff, cst) = match spec.terms[i] {
                    EnvTerm::Bilinear { i, j, .. } => {
                        let both = [i, j].map(|j| self.form(w, &[j], &[1.0], 0.0));
                        return Text::product(&both, &[]);
                    }
                    EnvTerm::Monomial { i, p, .. } => (Pow(p.into()), i, 1.0, 0.0),
                    EnvTerm::AffineSquare { j, coeff, cst, .. } => (Pow(2.0), j, coeff, cst),
                    EnvTerm::Sqrt { x, coeff, cst, .. } => (Sqrt, x, coeff, cst),
                    EnvTerm::AffinePow {
                        x, coeff, cst, p, ..
                    } => (Pow(p), x, coeff, cst),
                    EnvTerm::AffineAbs { x, coeff, cst, .. } => (Abs, x, coeff, cst),
                };
                univariate(of, &self.form(w, &[x], &[coeff], cst))
            }
            Is::Product(i) => {
                let t = &spec.blf_terms[i];
                let a = self.form(w, &t.a_cols, &t.a_coeffs, t.a_const);
                if t.square {
                    return univariate(Pow(2.0), &a);
                }
                let b = self.form(w, &t.b_cols, &t.b_coeffs, t.b_const);
                Text::product(&[a, b], &[])
            }
            Is::Atom(i) => {
                let t = &spec.uni_terms[i];
                univariate(t.atom, &self.form(w, &t.cols, &t.coeffs, t.cst))
            }
            Is::Norm(i) => {
                let forms = spec.norm_terms[i].forms.iter();
                let forms = forms.map(|(cols, coeffs, c)| self.form(w, cols, coeffs, *c));
                Text::call("norm2", &forms.collect::<Vec<_>>())
            }
        }
    }

    /// What a column without a term is by the equation that adds it and others without one up
    /// to a column that has a meaning: which of them, and that column.
    fn part(&self, w: usize, row: &FixedRow) -> Option<(usize, usize)> {
        let free = |j: usize| j >= self.spec.n_orig && self.at[j].is_none();
        let (parts, whole): (Vec<_>, Vec<_>) =
            (row.cols.iter().zip(&row.coeffs)).partition(|e| free(*e.0));
        let &[(&whole, &by)] = &whole[..] else {
            return None;
        };
        let sum = row.rhs == 0.0 && parts.iter().all(|e| *e.1 == -by);
        let at = parts.iter().position(|e| *e.0 == w)?;
        (sum && parts.len() > 1).then_some((at + 1, whole))
    }

    /// The linear function that the shortest equation gives a column without a term.
    fn row(&mut self, w: usize) -> Option<Text> {
        let mine = std::mem::take(&mut self.rows[w]);
        // An equation is two rows.
        let turned = |a: &FixedRow, b: &FixedRow| {
            let mut coeffs = a.coeffs.iter().zip(&b.coeffs);
            a.cols == b.cols && a.rhs == -b.rhs && coeffs.all(|(p, q)| *p == -*q)
        };
        let equal: Vec<_> = (mine.iter())
            .filter(|a| mine.iter().any(|b| turned(a, b)))
            .collect();
        if let Some((at, whole)) = equal.iter().find_map(|r| self.part(w, r)) {
            let whole = self.form(w, &[whole], &[1.0], 0.0);
            return Some(Text::atom(format!("part {at} of {whole}")));
        }
        let row = equal.into_iter().min_by_key(|r| r.cols.len())?;
        let by = -row.coeffs[row.cols.iter().position(|&j| j == w)?];
        let others = row.cols.iter().zip(&row.coeffs).filter(|(&j, _)| j != w);
        let (cols, coeffs): (Vec<_>, Vec<_>) = others.map(|(&j, a)| (j, a / by)).unzip();
        Some(self.form(w, &cols, &coeffs, -row.rhs / by))
    }
}

/// The assembled standard-form node LP `[A | I] z = b`, ready for the simplex.
#[derive(Clone)]
pub struct AssembledLp {
    /// Constraint matrix in CSC (structural columns then `m` slack columns).
    pub sp: SparseCols,
    /// Row count.
    pub m: usize,
    /// Total columns `n_cols + m`.
    pub n_total: usize,
    /// Right-hand side, length `m`.
    pub b: Vec<f64>,
    /// Column lower bounds, length `n_total`.
    pub l: Vec<f64>,
    /// Column upper bounds, length `n_total`.
    pub u: Vec<f64>,
    /// First row of each block, in row order: the fixed rows, then one block per lifted
    /// term, then the cuts. The number of blocks depends only on the spec, while a
    /// term's row count depends on the box, so `(block, position in block)` names the
    /// same row at two boxes where the row index does not (#2796).
    pub block_start: Vec<usize>,
}

/// Result of one native spatial node.
#[derive(Clone, Debug)]
pub struct SpatialNodeResult {
    /// LP status of the node relaxation solve.
    pub status: LpStatus,
    /// Rigorous Neumaier–Shcherbina safe lower bound for the node relaxation
    /// (`<=` the true LP optimum at any conditioning), computed from the row duals
    /// via [`ns_safe_bound_csc`]. `-inf` when the bound cannot be certified (a
    /// nonzero reduced cost meets an infinite bound) — sound: a `-inf` bound never
    /// fathoms. **Never** the raw simplex objective, which can drift *above* the
    /// true optimum on an ill-conditioned basis and cause an unsound fathom.
    pub bound: f64,
    /// Primal relaxation point, length `n_total` (structural + slacks).
    pub x: Vec<f64>,
    /// Row duals at the optimum (for the safe-bound evaluation), length `m`.
    pub dual: Vec<f64>,
    /// OBBT-tightened `(lo, hi)` per candidate (aligned with `spec.obbt_candidates`);
    /// empty when the sweep did not run.
    pub tightened: Vec<(f64, f64)>,
    /// Total LP solves performed (1 node solve + OBBT probes).
    pub n_lp_solves: usize,
    /// Simplex pivots of the node relaxation solve (OBBT probes excluded).
    pub n_pivots: usize,
    /// Wall seconds of the node relaxation's simplex call alone (no assembly,
    /// safe bound or OBBT), the engine cost a per-node LP comparison needs.
    pub lp_s: f64,
    /// The simplex's reported objective. Diagnostic only: the bound is `bound`,
    /// never this value.
    pub obj: f64,
    /// Optimal basis of the node relaxation solve: the warm start its children
    /// inherit under [`SpatialTreeConfig::warm_start_children`]. Meaningful only
    /// when `status` is `Optimal`.
    ///
    /// [`SpatialTreeConfig::warm_start_children`]: crate::bnb::spatial_tree::SpatialTreeConfig::warm_start_children
    pub basis: crate::lp::basis::Basis,
    /// Whether the solve was started from the caller's `warm` basis.
    pub warm_started: bool,
    /// Where each block of rows of the node LP begins ([`AssembledLp::block_start`]).
    pub blocks: Vec<usize>,
    /// The caller passed a `warm` basis whose dimensions differ from this node's LP
    /// (an envelope generator emitted a different number of rows than at the
    /// parent), so the node was solved without it.
    pub warm_shape_mismatch: bool,
    /// #2202: `None` when no slack-basis re-solve ran (the first solve decided, or
    /// the retry is off); `Some(decided)` when one did, `decided` being whether it
    /// replaced the undecided first verdict
    /// ([`crate::bnb::spatial_tree::SpatialTreeConfig::node_lp_slack_retry`]).
    pub slack_retry: Option<bool>,
}

/// Assemble the node LP over the box `(lo, hi)` (both length `n_cols`; `lo/hi` on the
/// original columns are the node bounds, on the aux columns the incoming bounds).
///
/// Auxiliary bounds are set to the closed-form box-derived range intersected with the
/// incoming aux bounds (tighten-only — always sound). Envelope rows are regenerated
/// per box; fixed rows are copied. Panics only on a malformed spec (column out of
/// range), which is a producer bug.
pub fn assemble_node_lp(spec: &SpatialKernelSpec, lo: &[f64], hi: &[f64]) -> AssembledLp {
    assemble_node_lp_with_cuts(spec, lo, hi, &[])
}

/// [`assemble_node_lp`] with `cuts` appended after the envelope rows (#1962). Each
/// cut is a `<=` row over the structural columns valid on this box (a convex-form or
/// norm cut holds on the global box; a univariate tangent only on the box it was
/// separated over and its sub-boxes, #2686). They are the LAST block of rows: a node that adds cuts extends its parent's row layout instead of
/// reordering it, which is what keeps the parent's basis a usable warm start.
pub fn assemble_node_lp_with_cuts(
    spec: &SpatialKernelSpec,
    lo: &[f64],
    hi: &[f64],
    cuts: &[FixedRow],
) -> AssembledLp {
    assemble_lp_rows(spec, lo, hi, cuts, true)
}

/// The node LP over the GLOBAL rows only (#2142): the fixed rows then `cuts`, no
/// envelope rows, with the same column bounds as [`assemble_node_lp_with_cuts`].
/// The caller passes only globally valid cuts (no univariate tangent, #2686); its
/// Farkas ray, when infeasible, then aggregates globally valid rows only.
pub fn assemble_global_rows_lp(
    spec: &SpatialKernelSpec,
    lo: &[f64],
    hi: &[f64],
    cuts: &[FixedRow],
) -> AssembledLp {
    assemble_lp_rows(spec, lo, hi, cuts, false)
}

/// The LP layer's `1e20` sentinel, read as an open bound.
const LP_SENTINEL: f64 = 1e20;

/// `(lo, hi)` with every `|bound| >= 1e20` replaced by the matching infinity.
pub(crate) fn open_box(lo: &[f64], hi: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let l = lo
        .iter()
        .map(|&v| {
            if v <= -LP_SENTINEL {
                f64::NEG_INFINITY
            } else {
                v
            }
        })
        .collect();
    let h = hi
        .iter()
        .map(|&v| if v >= LP_SENTINEL { f64::INFINITY } else { v })
        .collect();
    (l, h)
}

/// Magnitude below which a node-LP coefficient is a candidate for
/// [`drop_tiny_coeffs`]. HiGHS drops entries below 1e-9 (`small_matrix_value`) whatever
/// they do to the row; here [`TINY_COEFF_LOSS`] bounds that, so the size can be larger.
/// 600 nodes of `waterno2_03` take 21-32 s of node LPs with nothing dropped, 12-21 s at
/// 1e-9, and 3.0-3.5 s at 1e-7 and at 1e-5.
const TINY_COEFF: f64 = 1e-7;

/// The most a dropped term may loosen its row, and so the relaxation: well under the
/// engine's feasibility tolerance (1e-9). At 1e-9 itself `powerflow0009r`'s bound came out
/// 3% lower (mean of 10 nudged searches); at 1e-13 it is unchanged there, and the node LPs
/// of `waterno2_03`, `kan_peaks` and `csched2a` gain as much.
const TINY_COEFF_LOSS: f64 = 1e-13;

/// `DISCOPT_KERNEL_DROP_TINY_COEFFS`: whether [`drop_tiny_coeffs`] runs on the node
/// LP's rows. Default ON; `0`/`false`/`no`/`off` restores the rows as generated.
pub(crate) fn drop_tiny_coeffs_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DISCOPT_KERNEL_DROP_TINY_COEFFS") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => false,
            "" | "1" | "true" | "yes" | "on" => true,
            other => panic!("DISCOPT_KERNEL_DROP_TINY_COEFFS={other:?} is not recognized"),
        },
    })
}

/// Take the negligible terms out of the row `a.x <= rhs`, moving each to the
/// right-hand side at its least value over the column box `[l, u]` (#2894).
///
/// An envelope over a box a few ulps wide has slopes of that width: `kan_peaks`'s node
/// LPs hold coefficients of 4e-31 beside ones of 30. Geometric-mean scaling then
/// stretches those rows and columns by many orders of magnitude, and the engine breaks
/// down on LPs that HiGHS, which drops such entries when it loads a model, solves at once.
///
/// Dropping an entry outright could cut a feasible point. This cannot: `v x >= m` with
/// `m = min(v l, v u)`, so every `x` in the box that satisfies the row satisfies
/// `(rest).x <= rhs - m` (rounded outward). A term is left alone when its range over the
/// box is not negligible ([`TINY_COEFF_LOSS`]) or the box is open. A stored zero is left
/// too: the engine is not hurt by it, and moving nothing must not loosen the row by the
/// rounding margin. The row keeps its place, so a parent basis still fits.
fn drop_tiny_coeffs(row: &mut (Vec<usize>, Vec<f64>, f64), l: &[f64], u: &[f64]) {
    let (cols, coeffs, rhs) = row;
    let negligible = |j: usize, v: f64| {
        v != 0.0 && v.abs() < TINY_COEFF && {
            let (a, b) = (v * l[j], v * u[j]);
            l[j] > -1e20 && u[j] < 1e20 && (b - a).abs() <= TINY_COEFF_LOSS
        }
    };
    if !cols
        .iter()
        .zip(coeffs.iter())
        .any(|(&j, &v)| negligible(j, v))
    {
        return;
    }
    let (mut moved, mut mag) = (0.0f64, rhs.abs());
    let mut kept = 0usize;
    for i in 0..cols.len() {
        let (j, v) = (cols[i], coeffs[i]);
        if negligible(j, v) {
            let least = (v * l[j]).min(v * u[j]);
            moved += least;
            mag += least.abs();
        } else {
            cols[kept] = j;
            coeffs[kept] = v;
            kept += 1;
        }
    }
    crate::profile::incr_by(
        crate::profile::Ctr::NodeLpTinyCoeffsDropped,
        (cols.len() - kept) as u64,
    );
    cols.truncate(kept);
    coeffs.truncate(kept);
    *rhs = *rhs - moved + mc::outward_slack(mag);
}

fn assemble_lp_rows(
    spec: &SpatialKernelSpec,
    lo: &[f64],
    hi: &[f64],
    cuts: &[FixedRow],
    envelopes: bool,
) -> AssembledLp {
    let n_cols = spec.n_cols;
    assert_eq!(lo.len(), n_cols);
    assert_eq!(hi.len(), n_cols);

    // Column bounds: start from the incoming box, then tighten aux columns to the
    // box-derived envelope range (intersection = tighten-only, sound).
    let mut l = lo.to_vec();
    let mut u = hi.to_vec();
    // Rows and aux bounds are generated over the OPEN box: a `±1e20` sentinel bound
    // (a #2011 free column, a pole aux) is a real infinity there. Read as a number,
    // a sentinel scaled by a small coefficient (`1e-3 * r`, `r <= 1e20`) is an
    // ordinary-looking 1e17 endpoint, and a McCormick row built on it cuts every
    // point with `|r| > 1e20`. As infinities, every product with an open end is
    // non-finite and the generators skip the row, as the cold build does.
    let (lo_open, hi_open) = open_box(lo, hi);
    let (lo, hi) = (&lo_open[..], &hi_open[..]);
    // The LP reads `1e20` as "no bound", so a lower end past it (`exp(t)`, `t >= 60`)
    // would cross an open upper one and make the node look empty. Stop it just short,
    // since `[1e20, 1e20]` would read as a column fixed at 1e20.
    let end = crate::presolve::directed::next_down(LP_SENTINEL);
    let below = |v: f64| if v > end { end } else { v };
    let above = |v: f64| if v < -end { -end } else { v };
    for t in &spec.terms {
        if let Some((alo, ahi)) = t.aux_bounds(lo, hi) {
            let a = t.aux_col();
            l[a] = l[a].max(below(alo));
            u[a] = u[a].min(above(ahi));
        }
    }
    for t in &spec.blf_terms {
        let [ia, ib] = t.form_intervals(lo, hi);
        let (alo, ahi) = if t.square {
            mc::square_aux_bounds(ia.0, ia.1)
        } else {
            mc::bilinear_interval_aux_bounds(ia, ib)
        };
        let (alo, ahi) = (below(alo), above(ahi));
        if alo.is_finite() {
            l[t.w] = l[t.w].max(alo);
        }
        if ahi.is_finite() {
            u[t.w] = u[t.w].min(ahi);
        }
    }
    for t in &spec.uni_terms {
        let (t_lo, t_hi) = t.t_interval(lo, hi);
        let (alo, ahi) = mc::univariate_t_aux_bounds(t_lo, t_hi, t.atom);
        let (alo, ahi) = (below(alo), above(ahi));
        if alo.is_finite() {
            l[t.w] = l[t.w].max(alo);
        }
        if ahi.is_finite() {
            u[t.w] = u[t.w].min(ahi);
        }
    }

    for t in &spec.norm_terms {
        let (alo, ahi) = t.aux_bounds(lo, hi);
        l[t.w] = l[t.w].max(below(alo));
        if ahi.is_finite() {
            u[t.w] = u[t.w].min(ahi);
        }
    }

    // Rows: fixed rows, then per-term envelope rows (fixed-width, then affine-form).
    let mut rows: Vec<(Vec<usize>, Vec<f64>, f64)> = Vec::with_capacity(
        spec.fixed_rows.len()
            + spec.terms.len() * 4
            + spec.blf_terms.len() * 4
            + spec.uni_terms.len() * 4,
    );
    let mut block_start = Vec::with_capacity(
        2 + spec.terms.len() + spec.blf_terms.len() + spec.uni_terms.len() + spec.norm_terms.len(),
    );
    block_start.push(0);
    for fr in &spec.fixed_rows {
        rows.push((fr.cols.clone(), fr.coeffs.clone(), fr.rhs));
    }
    for t in spec.terms.iter().filter(|_| envelopes) {
        block_start.push(rows.len());
        t.push_rows(lo, hi, &mut rows);
    }
    for t in spec.blf_terms.iter().filter(|_| envelopes) {
        block_start.push(rows.len());
        let [ia, ib] = t.form_intervals(lo, hi);
        if t.form_ranges != [mc::NO_FORM_RANGE; 2] || t.clip_by_aux {
            // #2472: a clipped enclosure is also stated as rows on the form, so it
            // binds the LP even where the envelope below is skipped (an enclosure
            // narrower than `mc::MIN_WIDTH` emits no secant, and only the box ever
            // pinned the form there). Valid: it contains every feasible value.
            push_form_enclosure_rows(&t.a_cols, &t.a_coeffs, t.a_const, ia, lo, hi, &mut rows);
            if !t.square {
                push_form_enclosure_rows(&t.b_cols, &t.b_coeffs, t.b_const, ib, lo, hi, &mut rows);
            }
        }
        if t.square {
            mc::linform_square_rows_on(&t.a_cols, &t.a_coeffs, t.a_const, t.w, ia, &mut rows);
            continue;
        }
        mc::bilinear_linform_rows_on(
            &t.a_cols,
            &t.a_coeffs,
            t.a_const,
            &t.b_cols,
            &t.b_coeffs,
            t.b_const,
            t.w,
            ia,
            ib,
            &mut rows,
        );
    }
    for t in spec.uni_terms.iter().filter(|_| envelopes) {
        block_start.push(rows.len());
        let (t_lo, t_hi) = t.t_interval(lo, hi);
        mc::univariate_form_rows(
            &t.cols, &t.coeffs, t.cst, t.w, t_lo, t_hi, t.atom, &mut rows,
        );
    }
    for t in spec.norm_terms.iter().filter(|_| envelopes) {
        block_start.push(rows.len());
        t.push_rows(lo, hi, &mut rows);
    }
    block_start.push(rows.len());
    // Over a far-reaching finite box (a free column is split at finite points) a slope
    // can overflow. An envelope row only tightens, so such a one is left empty; the
    // row stays, because a parent's basis is mapped by its place.
    for (cols, coeffs, rhs) in &mut rows[spec.fixed_rows.len()..] {
        if !(rhs.is_finite() && coeffs.iter().all(|c| c.is_finite())) {
            cols.clear();
            coeffs.clear();
            *rhs = 0.0;
        }
    }
    for cut in cuts {
        rows.push((cut.cols.clone(), cut.coeffs.clone(), cut.rhs));
    }

    if drop_tiny_coeffs_enabled() {
        for row in &mut rows {
            drop_tiny_coeffs(row, &l, &u);
        }
    }

    let m = rows.len();
    let n_total = n_cols + m;

    // Build CSC column-by-column: structural columns accumulate their row entries,
    // then `m` slack columns form an identity block.
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_total];
    let mut b = vec![0.0f64; m];
    for (r, (rc, rcoef, rhs)) in rows.iter().enumerate() {
        b[r] = *rhs;
        for (c, v) in rc.iter().zip(rcoef.iter()) {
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

    // Full column bounds: structural (l/u) then slacks. Slack upper bounds are
    // FINITE, derived from row min-activity: `s_r = b_r − (A x)_r <= b_r − min_r`
    // with `min_r = Σ_j min(a_rj l_j, a_rj u_j)`, wherever every structural bound of
    // the row is. This is load-bearing for certification (quality ratchet,
    // 2026-07-19): the Neumaier–Shcherbina evaluation returns `None` whenever a
    // nonzero reduced cost meets an infinite (`>= 1e20`) bound, and slacks at
    // `1e20` made a roundoff-level `rc = −y_r ≈ −1e−13` on ANY slack kill the
    // whole certificate — measured 51 % of tanksize nodes uncertified. A finite
    // slack range keeps the NS term bounded and the certificate finite; for an open
    // one [`ns_bound_with_repair`] sets such a `y_r` to zero.
    let mut lfull = l;
    let mut ufull = u;
    lfull.extend(std::iter::repeat_n(0.0, m));
    for (r, (rc, rcoef, rhs)) in rows.iter().enumerate() {
        let mut min_act = 0.0f64;
        let mut act_mag = 0.0f64;
        for (c, v) in rc.iter().zip(rcoef.iter()) {
            let term = mc::least_term(*v, lfull[*c], ufull[*c]);
            min_act += term;
            act_mag += mc::bounded_mag(term);
        }
        // #956: `cap` turns `min_act` into a LOWER limit on the row activity
        // (`s_r <= cap` is `a·x >= rhs − cap = min_act`), and `min_act` is itself a
        // rounded sum over box endpoints. Rounded the wrong way it cuts the very
        // point that attains the minimum — so round it OUTWARD (down) by the same
        // ulp-scaled guard the envelope rows use. Guarding the row rhs alone would
        // make this worse, not better: raising `rhs` without raising `cap` raises
        // the row's lower limit too.
        let min_act = min_act - mc::outward_slack(act_mag);
        let cap = if min_act.is_finite() {
            (rhs - min_act).max(0.0)
        } else {
            1e20
        };
        debug_assert_eq!(ufull.len(), n_cols + r);
        ufull.push(cap.min(1e20));
    }

    AssembledLp {
        sp,
        m,
        n_total,
        b,
        l: lfull,
        u: ufull,
        block_start,
    }
}

/// Relative shortfall of a warm-started node's safe bound below its LP objective
/// that triggers the cold re-solve: `obj - bound > DUAL_RETRY_GAP_TOL * (1 + |obj|)`.
/// A well-conditioned optimum's Neumaier-Shcherbina bound trails the objective by
/// rounding only (~1e-12 on power_nlp's nodes); the defect this catches trailed it by
/// 2.3e-6.
const DUAL_RETRY_GAP_TOL: f64 = 1e-9;

/// `DISCOPT_NODE_LP_DUAL_RETRY`: re-solve a warm-started spatial node LP cold when
/// its certified bound trails the LP optimum, keeping the higher of the two safe
/// bounds. Unset, empty or `1`: on. `0`: off (the pre-retry behaviour, kept so the
/// default can be A/B'd). Garbage is refused.
///
/// Why: the parent's basis can be optimal for the child yet badly conditioned where
/// the child's box is tiny. On power_nlp's node `x in [0, 3e-9]` the inherited basis
/// has condition ~9e17 (an x^3 secant slope of 7e-18 against unit entries); one dual
/// pivot from it ends optimal with `y ~ -3.3e8`, and the NS bound `y^T b` over the
/// rounding-sized right-hand side `b ~ 3.6e-15` is -2.3e-6 against an LP optimum of
/// -4e-15. The cold solve of the same LP ends at `y = 0`, bound -1e-12. Without the
/// retry the tree cannot close the 1e-6 absolute gap and runs to its node limit.
/// Under feral the same vertex was reached but solved inaccurately, failed the
/// original-space audit and was re-solved cold, which hid the defect until the
/// `hfactor` LU solved it accurately (#2406).
///
/// Sound: both bounds are Neumaier-Shcherbina bounds of the same LP, each valid for
/// any `y`, so their maximum is valid; the kept solve's `x`, duals and basis come
/// together from one solve.
pub(crate) fn node_lp_dual_retry_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_NODE_LP_DUAL_RETRY") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" => true,
            "0" => false,
            other => panic!("DISCOPT_NODE_LP_DUAL_RETRY={other:?} is not recognized (0|1)"),
        },
    })
}

/// `DISCOPT_KERNEL_NS_REPAIR` (#2430): when a node LP's Neumaier-Shcherbina bound
/// abstains, retry it from the open-column dual repair
/// (`refine::scaled_dual_for_open_columns_csc`), as the MILP driver's node bound has
/// since #1953. Default ON (graduated on its panel, #2430); `0` opts out.
///
/// NS abstains as soon as the enclosure of an open column's reduced cost reaches the
/// open side. A basic `<=` slack, or a lifted column with an open side, has reduced
/// cost zero only up to the rounding in `y`, so a node LP that ends `Optimal` comes
/// back with no bound at all. Measured on orth_d3m6_pl (30 s, #2430): 505 node LPs
/// abstained, every one recovered by the repair; without it 274 of 280
/// `DISCOPT_NODE_LP_DUAL_RETRY` cold re-solves were these abstentions (266k cold
/// phase-1 pivots, 116 recovered), and the tree did 618 nodes to a bound of 0.021
/// against 1,379 nodes and 0.061 with it.
///
/// Panel (134 in-repo instances, 30 s, OFF vs ON): 0 problem instances, 114 -> 114
/// certified, SGM wall 0.994; orth_d3m6_pl 0.021 -> 0.065 (599 -> 1,488 nodes), the
/// other changed rows within run-to-run spread (performance-plan section 129).
///
/// Sound: NS is a valid bound for every `y`, and the repair only changes `y`.
pub(crate) fn kernel_ns_repair_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_KERNEL_NS_REPAIR") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "" | "1" => true,
            "0" => false,
            other => panic!("DISCOPT_KERNEL_NS_REPAIR={other:?} is not recognized (0|1)"),
        },
    })
}

/// The factor of [`SimplexOptions::node_fallback_factor`] below the root. On the dumped
/// node LPs of #2894 the one fallback that decided its LP took 4.7 times the routes' LU
/// work; the four that ground on took over 75 times (57 s against 1.4 s) and ended
/// `Numerical`.
const FALLBACK_WORK_FACTOR: u64 = 10;

/// The least routes' work the budget is computed from, in LU entries touched: with the
/// factor, about half a second.
const FALLBACK_WORK_FLOOR: u64 = 10_000_000;

/// `DISCOPT_KERNEL_LP_FALLBACK_BUDGET` (#2894): whether a node LP below the root that the
/// dual routes left undecided gets a bounded fallback. Default ON; `0` is unbounded.
/// Sound either way: an undecided node keeps its parent's bound and is branched. The
/// budget counts work, not time, so it is reproducible.
pub(crate) fn kernel_node_fallback_factor() -> Option<u64> {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    F.get_or_init(
        || match std::env::var("DISCOPT_KERNEL_LP_FALLBACK_BUDGET") {
            Err(_) => true,
            Ok(v) => match v.trim() {
                "" | "1" => true,
                "0" => false,
                other => {
                    panic!("DISCOPT_KERNEL_LP_FALLBACK_BUDGET={other:?} is not recognized (0|1)")
                }
            },
        },
    )
    .then_some(FALLBACK_WORK_FACTOR)
}

/// `DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES` (#2858): node LPs go through
/// [`solve_lp_dual_routes_csc`] before the route that falls back to the cold primal.
pub(crate) fn kernel_node_lp_dual_routes_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(
        || match std::env::var("DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES") {
            Err(_) => true,
            Ok(v) => match v.trim() {
                "" | "1" => true,
                "0" => false,
                other => {
                    panic!("DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES={other:?} is not recognized (0|1)")
                }
            },
        },
    )
}

/// The safe bound of an `Optimal` node solve (`-inf` otherwise or when uncertifiable).
#[allow(clippy::too_many_arguments)]
fn node_safe_bound(
    sol: &crate::lp::simplex::LpSolve,
    sp: &SparseCols,
    m: usize,
    n_total: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
) -> f64 {
    if sol.status != LpStatus::Optimal {
        return f64::NEG_INFINITY;
    }
    ns_bound_with_repair(
        &sol.dual,
        sp,
        m,
        n_total,
        c,
        l,
        u,
        b,
        kernel_ns_repair_enabled(),
    )
}

/// The NS bound of the node LP from the dual `y`, then (with `repair`) from its
/// open-column repair; `-inf` when neither certifies. See [`kernel_ns_repair_enabled`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn ns_bound_with_repair(
    y: &[f64],
    sp: &SparseCols,
    m: usize,
    n_total: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    repair: bool,
) -> f64 {
    let (col_ptr, row_idx, vals) = sp.raw();
    ns_safe_bound_csc(y, c, col_ptr, row_idx, vals, m, n_total, b, l, u)
        .or_else(|| {
            if !repair {
                return None;
            }
            let y2 = scaled_dual_for_open_columns_csc(y, c, col_ptr, row_idx, vals, n_total, l, u)?;
            let g = ns_safe_bound_csc(&y2, c, col_ptr, row_idx, vals, m, n_total, b, l, u)?;
            crate::profile::incr(crate::profile::Ctr::NodeLpNsRepair);
            Some(g)
        })
        .unwrap_or(f64::NEG_INFINITY)
}

thread_local! {
    /// The exact bounds of node LPs that were asked for in vain, since the last one that was not.
    static VAIN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Ends what [`exact_ties`] began.
#[must_use = "it holds only while this lives"]
pub(crate) struct ExactTies(u32);

impl Drop for ExactTies {
    fn drop(&mut self) {
        VAIN.set(self.0);
    }
}

/// A search begins on this thread: whether [`exact_bound_of_a_tie`] is much work is asked anew,
/// and the answer is its own.
pub(crate) fn exact_ties() -> ExactTies {
    ExactTies(VAIN.replace(0))
}

/// So many in a row, and the other nodes of the search are not asked.
const VAIN_MOST: u32 = 3;
/// The most work at a node, in the units of [`Program`]: some milliseconds.
const TIE_WORK: u64 = SECOND_LOOK / 5;

/// The bound of the node LP `sol` solved, by multipliers that are worked out exactly.
///
/// Where a cost ties with the rows on a column without a bound, its reduced cost is 0 but for
/// rounding, and no multipliers in floating point prove a bound, for these costs or for others
/// next to them. That is so in every box of the other columns: `min x - 0.2333333333333333 y +
/// z^3 - z` over `3 x - 0.7 y >= 9.9` split `z` to the end of its time, and the local solves took
/// what was left of 1e20 - 1e20 for an objective.
fn exact_bound_of_a_tie(
    sol: &crate::lp::simplex::LpSolve,
    lp: &AssembledLp,
    c: &[f64],
    deadline: Option<crate::clock::Instant>,
) -> Option<f64> {
    if sol.status != LpStatus::Optimal || VAIN.get() >= VAIN_MOST {
        return None;
    }
    let program = Program {
        a: &lp.sp,
        m: lp.m,
        n: lp.n_total,
        c,
        l: &lp.l,
        u: &lp.u,
        b: &lp.b,
    };
    let bound = program.exact_bound_within(TIE_WORK, &sol.basis, deadline);
    VAIN.set(bound.map_or(VAIN.get() + 1, |_| 0));
    bound.ok()
}

/// Whether the relaxation of `spec` on its whole box seems to have no bound: [`Program::seems_to_fall`]
/// of its LP, which is not solved.
pub(crate) fn relaxation_seems_to_fall(
    spec: &SpatialKernelSpec,
    most: Option<u64>,
    deadline: Option<crate::clock::Instant>,
) -> Option<bool> {
    let lp = assemble_node_lp(spec, &spec.global_lo, &spec.global_hi);
    let mut c = spec.c.clone();
    c.resize(lp.n_total, 0.0);
    let program = Program {
        a: &lp.sp,
        m: lp.m,
        n: lp.n_total,
        c: &c,
        l: &lp.l,
        u: &lp.u,
        b: &lp.b,
    };
    program.seems_to_fall(most, deadline)
}

/// [`node_lp_dual_retry_enabled`]'s re-solve: when the warm-started `sol` is optimal
/// but its safe `bound` trails `sol.obj` by more than [`DUAL_RETRY_GAP_TOL`], solve
/// the same LP cold and return whichever solve certifies the higher bound, with the
/// extra solves and pivots spent. Otherwise `sol` and `bound` come back untouched.
#[allow(clippy::too_many_arguments)]
fn retry_weak_dual_cold(
    sp: &SparseCols,
    m: usize,
    n_total: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    opts: &SimplexOptions,
    sol: crate::lp::simplex::LpSolve,
    bound: f64,
) -> (crate::lp::simplex::LpSolve, f64, usize, usize) {
    if sol.status != LpStatus::Optimal
        || sol.obj - bound <= DUAL_RETRY_GAP_TOL * (1.0 + sol.obj.abs())
    {
        return (sol, bound, 0, 0);
    }
    crate::profile::incr(crate::profile::Ctr::NodeLpDualRetry);
    // The node's own cold start: the sign-matched slack basis under
    // `cold_dual_start`, the cold primal otherwise.
    let cold_basis = if opts.cold_dual_start {
        cold_dual_start_basis(c, l, u, m, n_total)
    } else {
        None
    };
    let (alt, solves, pivots, _) = solve_node_lp(
        sp,
        m,
        n_total,
        c,
        l,
        u,
        b,
        cold_basis.as_ref(),
        cold_basis.is_some(),
        opts,
        false,
    );
    let alt_bound = node_safe_bound(&alt, sp, m, n_total, c, l, u, b);
    if alt_bound > bound {
        crate::profile::incr(crate::profile::Ctr::NodeLpDualRetryImproved);
        (alt, alt_bound, solves, pivots)
    } else {
        (sol, bound, solves, pivots)
    }
}

/// The sign-matched slack start basis for a node LP in the kernel's standard form
/// `[A | I] z = b`, or `None` when it would not be dual-feasible.
///
/// Slacks (`n_cols..n_total`) basic, so `B = I`; the objective is zero over them,
/// hence `y = B⁻ᵀc_B = 0` and each reduced cost is just `c_j`. Putting structural
/// column `j` at its lower bound when `c_j > 0` and its upper when `c_j < 0` then
/// makes every reduced cost point the right way — dual feasibility — provided the
/// selected side is finite. `INF` here is the layer's `1e20` sentinel, never
/// `f64::INFINITY`, so the test is on the magnitude of the bound itself.
///
/// This is the Rust twin of `_dual_start_slack_basis` in `solvers/milp_simplex.py`,
/// which does the same job for the Python pure-LP entry.
fn cold_dual_start_basis(
    c: &[f64],
    l: &[f64],
    u: &[f64],
    m: usize,
    n_total: usize,
) -> Option<crate::lp::basis::Basis> {
    use crate::lp::basis::{AT_LOWER, AT_UPPER, BASIC};
    const INF: f64 = 1e20;
    if m == 0 || n_total != l.len() || n_total != u.len() || c.len() != n_total {
        return None;
    }
    let n_struct = n_total - m;
    let mut col_status = vec![AT_LOWER; n_total];
    for (j, status) in col_status.iter_mut().enumerate().take(n_struct) {
        if c[j] < 0.0 {
            if u[j] >= INF {
                return None; // selected side open → dual-infeasible
            }
            *status = AT_UPPER;
        } else if l[j] <= -INF {
            return None;
        }
    }
    for status in col_status.iter_mut().skip(n_struct) {
        *status = BASIC;
    }
    Some(Basis {
        dse: None,
        col_status,
        basic_vars: (n_struct..n_total).collect(),
    })
}

/// Solve one assembled node LP from `start` (a warm or cold-dual basis; `None` is
/// the cold two-phase primal) and, when `slack_retry` is set and that ends
/// undecided, once more from the sign-matched slack basis (#2202, see
/// [`crate::bnb::spatial_tree::SpatialTreeConfig::node_lp_slack_retry`]).
/// `started_cold_dual` says `start` already IS that basis, so a retry would repeat
/// the same solve. Returns the solve, the number of LP solves, the pivots over all
/// of them, and the retry outcome (see [`SpatialNodeResult::slack_retry`]).
#[allow(clippy::too_many_arguments)]
fn solve_node_lp(
    sp: &SparseCols,
    m: usize,
    n_total: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    start: Option<&crate::lp::basis::Basis>,
    started_cold_dual: bool,
    opts: &SimplexOptions,
    slack_retry: bool,
) -> (crate::lp::simplex::LpSolve, usize, usize, Option<bool>) {
    let work0 = crate::work::lu_tally();
    let by_dual = kernel_node_lp_dual_routes_enabled()
        .then(|| solve_lp_dual_routes_csc(sp, m, n_total, c, l, u, b, start, opts))
        .flatten();
    #[cfg(test)]
    let by_dual = by_dual.filter(|_| !tests::ROUTES_DECLINE.with(|c| c.get()));
    // Every route below sets the whole LP up before it reads the clock: seconds on 80,000
    // rows, for the same answer.
    if by_dual.is_none() && crate::clock::over(opts.deadline) {
        return (out_of_time(n_total), 1, 0, None);
    }
    // #2894: the fallback of an LP the routes gave up on is budgeted by what they spent.
    let budget = opts
        .node_fallback_factor
        .filter(|_| by_dual.is_none() && kernel_node_lp_dual_routes_enabled())
        .map(|k| {
            let spent = crate::work::lu_tally().wrapping_sub(work0);
            crate::work::Scope::new_solve(Some(crate::work::Limit {
                units: k.saturating_mul(spent.max(FALLBACK_WORK_FLOOR)),
                weight: [0, 1, 0],
            }))
        });
    let mut sol = match (by_dual, start) {
        (Some(sol), _) => {
            crate::profile::incr(crate::profile::Ctr::NodeLpDualRoutesDecided);
            sol
        }
        (None, Some(basis)) => {
            solve_lp_warm_csc(sp.clone(), m, n_total, c, l, u, b, Some(basis), opts)
        }
        (None, None) => solve_lp_cols_scaled(sp.clone(), m, n_total, c, l, u, b, opts),
    };
    if budget.is_some() && crate::work::over_limit() {
        crate::profile::incr(crate::profile::Ctr::NodeLpFallbackBudgetHit);
    }
    let mut n_solves = 1usize;
    let mut n_pivots = sol.iters;
    let mut outcome = None;
    if slack_retry
        && !started_cold_dual
        && matches!(sol.status, LpStatus::Numerical | LpStatus::IterLimit)
        && !crate::clock::over(opts.deadline)
    {
        if let Some(slack) = cold_dual_start_basis(c, l, u, m, n_total) {
            crate::profile::incr(crate::profile::Ctr::NodeLpSlackRetry);
            let retry = solve_lp_warm_csc(sp.clone(), m, n_total, c, l, u, b, Some(&slack), opts);
            n_solves += 1;
            n_pivots += retry.iters;
            // Only a terminal certificate replaces the first verdict. `Unbounded` is
            // not one here: the tree treats it as undecided either way.
            let decided = matches!(retry.status, LpStatus::Optimal | LpStatus::Infeasible);
            if decided {
                crate::profile::incr(crate::profile::Ctr::NodeLpSlackRetryDecided);
                sol = retry;
            }
            outcome = Some(decided);
        }
    }
    (sol, n_solves, n_pivots, outcome)
}

/// The answer of a node LP that no solve got to: no point, no bound, no basis.
fn out_of_time(n: usize) -> crate::lp::simplex::LpSolve {
    crate::lp::simplex::LpSolve {
        status: LpStatus::IterLimit,
        x: vec![0.0; n],
        obj: 0.0,
        basis: crate::lp::basis::Basis {
            col_status: Vec::new(),
            basic_vars: Vec::new(),
            dse: None,
        },
        iters: 0,
        dual: Vec::new(),
        ray: Vec::new(),
        obj_bound_exit: false,
    }
}

/// Relative widening a Farkas fathom must survive (#2649, the kernel port of #2581's
/// `milp_simplex._FARKAS_ROBUST_TOL`; the measurement that bracketed the value is
/// recorded there): above the tightening round-off that empties MINLPLib
/// `maxmineig2`'s node LPs (margin ~5e-9), well below the scale at which genuine
/// fathoms are lost (1e-6 cost `ann_fermentation_exp` its certificate).
pub(crate) const FARKAS_ROBUST_TOL: f64 = 1e-8;

/// `DISCOPT_FARKAS_ROBUST_MARGIN` -- the switch the Python LP path reads for the
/// same rule (#2581), so one opt-out restores exact-box verdicts on both. Default
/// ON; `0`/`false`/`no`/`off` (case-insensitive) is off, as in Python. Read once.
///
/// Kept as an opt-out for A/B only (CLAUDE.md §5). The kernel applies it at every
/// node, or at the root only with `DISCOPT_KERNEL_FARKAS_ROBUST_ALL_NODES=0` (see
/// [`solve_spatial_node_tol`]). The ON arm fathoms a root in
/// strictly fewer cases than the OFF arm (a ray that proves the widened box empty
/// proves the exact box empty too), and the bound it gives a root it no longer
/// fathoms comes from a relaxation of a superset of the root box, so it adds no
/// false bound.
pub(crate) fn farkas_robust_margin_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_FARKAS_ROBUST_MARGIN") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
    })
}

/// `DISCOPT_KERNEL_FARKAS_ROBUST_ALL_NODES` -- whether the tree applies the
/// tolerance-robust Farkas verdict ([`tolerance_robust_verdict`]) at every node, not
/// only at the root. Default ON; `0`/`false`/`no`/`off` (case-insensitive) restores
/// the root-only rule. Read once. A correctness fix (performance-plan section 190):
///
/// An exact Farkas fathom below the root proves the node's EXACT polytope empty,
/// which says nothing about the points the solver accepts as feasible (within the
/// feasibility tolerance). With the root alone robust, MINLPLib `maxmineig2`
/// (infeasible in exact arithmetic, optimal at 0.3955068972 to 1e-8) entered the
/// kernel with a worse incumbent (0.40455, from the undercover sub-MIP since #2715),
/// both children of the root were fathomed by exact rays, and the kernel exited
/// `optimal` at 0.39737 with that bound. The same rule let `cstr_nt5_hull_0008`
/// certify 3.008872066 to a 1e-6 gap with bound 3.0088691, while a point at 3.0088622
/// passes `verify_point`. With every node robust both are sound: maxmineig2
/// certifies 0.39551 and cstr_nt5_hull_0008 3.0088622.
///
/// A node it no longer fathoms is bounded by a relaxation of a superset of its box
/// (see [`tolerance_robust_verdict`]), so the rule fathoms in strictly fewer cases
/// and adds no false bound. Its cost is the nodes it keeps open: #2649 measured
/// `cstr_nt5_bigm_0006` at `gap_tolerance=1e-6` going from certified in 7.2 s to the
/// 120 s limit, which is the price of not certifying past points the tolerance
/// admits. Kept as an opt-out for A/B only (CLAUDE.md section 5). A value it does
/// not recognize panics ([`parse_robust_switch`]) instead of picking an arm.
pub(crate) fn farkas_robust_all_nodes_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        let raw = std::env::var("DISCOPT_KERNEL_FARKAS_ROBUST_ALL_NODES").unwrap_or_default();
        parse_robust_switch(&raw)
            .unwrap_or_else(|e| panic!("DISCOPT_KERNEL_FARKAS_ROBUST_ALL_NODES={e}"))
    })
}

/// `DISCOPT_KERNEL_PROPAGATION_ROBUST` (#2826) -- whether propagation
/// (`spatial_propagate`) relaxes every row and term by [`FARKAS_ROBUST_TOL`] before
/// deducing from it. Default ON; `0`/`false`/`no`/`off` restores the exact deductions.
/// Read once; a value it does not recognize panics.
///
/// It is the propagation half of the tolerance-robust Farkas verdict (#2649,
/// [`farkas_robust_all_nodes_enabled`]), which cannot help a node propagation has
/// already emptied. MINLPLib `maxmineig2` holds its optimum 0.3955 only to ~5e-9: a
/// linear row cut such a point by 4.4e-9 (the deduced bound carried a 1e-9 margin),
/// later rows propagated from the shaved, crossed box and pushed the crossing past
/// its emptiness tolerance, and the node was fathomed at the incumbent's value.
///
/// Kept as an opt-out for A/B only (CLAUDE.md section 5): ON deduces from a superset of
/// what OFF does, so it fathoms no box OFF would keep for lack of a proof.
pub(crate) fn propagation_robust_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        let raw = std::env::var("DISCOPT_KERNEL_PROPAGATION_ROBUST").unwrap_or_default();
        parse_robust_switch(&raw)
            .unwrap_or_else(|e| panic!("DISCOPT_KERNEL_PROPAGATION_ROBUST={e}"))
    })
}

/// The parse table behind the tolerance-robust switches ([`farkas_robust_all_nodes_enabled`],
/// [`propagation_robust_enabled`]), default ON; garbage is refused, not
/// defaulted (as `milp_driver`'s flags do).
fn parse_robust_switch(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" | "off" => Ok(false),
        "" | "1" | "true" | "yes" | "on" => Ok(true),
        other => Err(format!(
            "{other:?} is not recognized (expected \
             1/true/yes/on or 0/false/no/off). Refusing rather than silently picking an arm."
        )),
    }
}

/// `v` moved outward by `tol * max(1, |v|)`, unless it is an open (`|v| >= 1e20`)
/// sentinel side, which stays as it is. `sign` is `-1` for a lower bound, `+1` for
/// an upper bound.
pub(crate) fn pad_bound(v: f64, sign: f64, tol: f64) -> f64 {
    if !v.is_finite() || v.abs() >= LP_SENTINEL {
        v
    } else {
        v + sign * tol * v.abs().max(1.0)
    }
}

/// The standard-form box a kernel Farkas fathom must prove empty (#2649): every
/// finite structural bound padded by its own magnitude, and every row's slack
/// (the last `m` columns of `[A | I]`) padded by `tol * max(1, |b_r|)` on both
/// sides -- the twin of `milp_simplex._farkas_widened_box`. Each bound is padded by
/// ITS OWN magnitude, so a `1e20` sentinel on one side never widens the other.
fn farkas_widened_std_box(lp: &AssembledLp, tol: f64) -> (Vec<f64>, Vec<f64>) {
    let n_struct = lp.n_total - lp.m;
    let mut wl = lp.l.clone();
    let mut wu = lp.u.clone();
    for j in 0..n_struct {
        wl[j] = pad_bound(lp.l[j], -1.0, tol);
        wu[j] = pad_bound(lp.u[j], 1.0, tol);
    }
    for r in 0..lp.m {
        let j = n_struct + r;
        let pad = tol * lp.b[r].abs().max(1.0);
        wl[j] = lp.l[j] - pad;
        if lp.u[j] < LP_SENTINEL {
            wu[j] = lp.u[j] + pad;
        }
    }
    (wl, wu)
}

/// `x` clipped into the node box edge pair `[lo, hi]`, where an edge at the `1e20`
/// sentinel is no edge at all (#2892).
///
/// Propagation can raise a lower bound past `1e20` while the upper one is still the
/// sentinel. That box is `[lo, inf)`, not a crossed one, but `f64::clamp` read it as
/// crossed and panicked (measured: MINLPLib `ex8_4_6`, `min = 1.11e20, max = 1e20`).
/// Edges crossed by round-off are taken in either order.
fn clip_to_node_edges(x: f64, lo: f64, hi: f64) -> f64 {
    let lo = if lo <= -LP_SENTINEL {
        f64::NEG_INFINITY
    } else {
        lo
    };
    let hi = if hi >= LP_SENTINEL { f64::INFINITY } else { hi };
    crate::numeric::clamp_ordered(x, lo, hi)
}

/// Whether the Farkas ray `y` proves the box `(wl, wu)` of
/// [`farkas_widened_std_box`] empty: beyond the feasibility tolerance, that is. The
/// floating-point rungs first (raw, then the #1355 noise cleanup), then, over an open
/// column, the exact one: each is a sound proof or a refusal.
///
/// Over a column without a bound a ray proves something only where its reduced cost
/// is 0, and in floating point it is 1e-17. The simplex took the exact rung for its own
/// verdict and this check did not, so a node that was empty over free columns stayed open
/// for good: three contradictory equations over four free columns under a convex
/// objective ran to every time limit. With it they end in one node.
fn ray_robustly_certifies(
    y: &[f64],
    lp: &AssembledLp,
    (wl, wu): (&[f64], &[f64]),
    opts: &SimplexOptions,
) -> bool {
    let (sp, n, m, b) = (&lp.sp, lp.n_total, lp.m, &lp.b);
    if crate::lp::simplex::primal::farkas_ray_certifies_cols_float(y, sp, n, m, b, wl, wu) {
        return true;
    }
    let open = wl.iter().any(|v| *v <= -LP_SENTINEL) || wu.iter().any(|v| *v >= LP_SENTINEL);
    open && farkas_exact_open_enabled()
        && farkas_exact_open_by(opts.deadline, y, sp, n, m, b, wl, wu)
}

/// The verdict for a node LP that came back `Infeasible` (#2649, the kernel port of
/// #2581).
///
/// A verified Farkas ray proves the EXACT node polytope empty. That is a proof about
/// the model only if the node box and the rows hold every point the solver accepts
/// as feasible, and they hold them only up to the tightening passes' round-off and
/// the feasibility tolerance. Measured on MINLPLib `maxmineig2` (infeasible in exact
/// arithmetic -- two rows sum to `x199 <= 0` while `x199 >= 1.09e-8` -- and
/// optimal at 0.3955068972 to 1e-8): after root OBBT the kernel's root LP is empty
/// by ~1e-8 (HiGHS calls it optimal at 0.3955058 at its 1e-7 tolerance and
/// infeasible at 1e-9), the ray certified, the root was fathomed, and the solve
/// left the kernel for the Python tree, which since #2581 applies this rule.
///
/// * The ray also proves the widened box ([`farkas_widened_std_box`]) empty: the
///   verdict stands.
/// * It proves only the exact box empty: re-solve the same rows over that widened
///   box (structural bounds and row slacks padded). It contains the node
///   polytope, so an `Optimal` re-solve's safe bound is a valid (weaker) bound for
///   the node; its x is clipped into the node box. A re-solve that is `Infeasible`
///   with a ray that proves the widened box empty leaves the node empty. Anything
///   else is `Numerical`: the LP decided nothing, and the tree branches the node
///   (#927) instead of pruning it. (The Python `_resolve_tolerance_widened` pads
///   only the column box; padding it alone was measured inconclusive on
///   maxmineig2 once the kernel presolve had run, because the gap is in the rows.)
///
/// Returns the solve to report, its bound, the extra LP solves and pivots, and
/// whether the returned x/basis belong to the node LP (`false` for the widened one).
fn tolerance_robust_verdict(
    spec: &SpatialKernelSpec,
    lo: &[f64],
    hi: &[f64],
    lp: &AssembledLp,
    sol: crate::lp::simplex::LpSolve,
    opts: &SimplexOptions,
) -> (crate::lp::simplex::LpSolve, f64, usize, usize, bool) {
    use crate::profile::{incr, Ctr};
    let (wl, wu) = farkas_widened_std_box(lp, FARKAS_ROBUST_TOL);
    if ray_robustly_certifies(&sol.dual, lp, (&wl, &wu), opts) {
        incr(Ctr::NodeLpFarkasRobust);
        return (sol, f64::NEG_INFINITY, 0, 0, true);
    }
    incr(Ctr::NodeLpFarkasWithinTol);
    // Re-solve the SAME rows over the box the ray failed to prove empty: the
    // structural bounds and the row slacks both padded (`farkas_widened_std_box`).
    // Padding the column box alone (and re-assembling) left a gap that lives in the
    // rows unresolved: on maxmineig2 after the kernel presolve two rows still summed
    // to `x199 <= 0` against `x199 >= 9e-10` and the re-solve stayed empty. Same rows
    // with looser bounds is a superset of the node polytope, so its bound is valid.
    let mut wc = spec.c.clone();
    wc.resize(lp.n_total, 0.0);
    let certifies =
        |w: &crate::lp::simplex::LpSolve| ray_robustly_certifies(&w.dual, lp, (&wl, &wu), opts);
    let decided = |w: &crate::lp::simplex::LpSolve| match w.status {
        LpStatus::Optimal => true,
        LpStatus::Infeasible => certifies(w),
        _ => false,
    };
    let solve_from = |cold: Option<&crate::lp::basis::Basis>| {
        solve_node_lp(
            &lp.sp,
            lp.m,
            lp.n_total,
            &wc,
            &wl,
            &wu,
            &lp.b,
            cold,
            cold.is_some(),
            opts,
            false,
        )
    };
    let slack = cold_dual_start_basis(&wc, &wl, &wu, lp.m, lp.n_total);
    // The node's own start first (cold dual when the node used it), then the other
    // one if that decided nothing: measured on maxmineig2 after the kernel presolve,
    // the scaled primal start left the widened root undecided where the slack-basis
    // dual start bounds it.
    let first = if opts.cold_dual_start {
        slack.as_ref()
    } else {
        None
    };
    let (mut wide, mut solves, mut pivots, _) = solve_from(first);
    if !decided(&wide) {
        let second = if first.is_some() {
            None
        } else {
            slack.as_ref()
        };
        if first.is_some() || second.is_some() {
            let (w2, s2, p2, _) = solve_from(second);
            solves += s2;
            pivots += p2;
            if decided(&w2) {
                wide = w2;
            }
        }
    }
    match wide.status {
        LpStatus::Optimal => {
            let wbound = node_safe_bound(&wide, &lp.sp, lp.m, lp.n_total, &wc, &wl, &wu, &lp.b);
            incr(Ctr::NodeLpTolWidenBounded);
            let mut wide = wide;
            for (j, xj) in wide.x.iter_mut().enumerate().take(spec.n_cols) {
                *xj = clip_to_node_edges(*xj, lo[j], hi[j]);
            }
            (wide, wbound, solves, pivots, false)
        }
        LpStatus::Infeasible if certifies(&wide) => {
            // Empty on the widened box itself, a superset of the node box. The node
            // LP's own ray (an exact proof over its own rows) is the one reported, so
            // a consumer of the ray (the #2142 dual proof) reads the node LP's layout.
            incr(Ctr::NodeLpTolWidenInfeasible);
            (sol, f64::NEG_INFINITY, solves, pivots, true)
        }
        _ => {
            incr(Ctr::NodeLpTolWidenInconclusive);
            let mut sol = sol;
            sol.status = LpStatus::Numerical;
            sol.dual = Vec::new();
            (sol, f64::NEG_INFINITY, solves, pivots, true)
        }
    }
}

/// Run one native spatial node over the box `(lo, hi)` (length `n_cols`): assemble,
/// solve the relaxation, and — if `run_obbt` and candidates exist — run the in-kernel
/// OBBT sweep warm-started from the node's optimal basis.
pub fn solve_spatial_node(
    spec: &SpatialKernelSpec,
    lo: &[f64],
    hi: &[f64],
    run_obbt: bool,
    opts: &SimplexOptions,
) -> SpatialNodeResult {
    solve_spatial_node_from(spec, lo, hi, run_obbt, opts, None)
}

/// [`solve_spatial_node`] started from `warm`, normally the parent node's optimal
/// basis (#1935 warm-start experiment).
///
/// A child differs from its parent only in its box: the column bounds and the
/// box-dependent envelope coefficients move, the row layout does not (except
/// where a generator drops rows on a degenerate box, see
/// [`SpatialNodeResult::warm_shape_mismatch`]). The parent's optimal basis is then
/// the textbook dual-simplex warm start. Only the START changes: the bound is
/// still [`ns_safe_bound_csc`] on the returned duals, an `Infeasible` verdict
/// still carries a verified Farkas ray, and `solve_lp_warm_csc` cold-solves
/// whenever the basis is singular or otherwise unusable, so the basis cannot make
/// a verdict unsound — it can only change which optimal vertex (and duals) the
/// solve lands on.
pub fn solve_spatial_node_from(
    spec: &SpatialKernelSpec,
    lo: &[f64],
    hi: &[f64],
    run_obbt: bool,
    opts: &SimplexOptions,
    warm: Option<&crate::lp::basis::Basis>,
) -> SpatialNodeResult {
    solve_spatial_node_with_cuts(spec, lo, hi, run_obbt, opts, warm, &[], false)
}

/// [`solve_spatial_node_from`] over the node LP extended by `cuts`
/// ([`assemble_node_lp_with_cuts`], #1962). The cuts must be valid for every
/// feasible point of the box; the bound and verdict rules are unchanged (the
/// Neumaier–Shcherbina bound on the returned duals, a verified Farkas ray for
/// `Infeasible`), and the cut rows enter the safe-bound evaluation like any row.
/// `slack_retry` re-solves an undecided LP once from the sign-matched slack basis
/// (#2202, [`crate::bnb::spatial_tree::SpatialTreeConfig::node_lp_slack_retry`]).
#[allow(clippy::too_many_arguments)]
pub fn solve_spatial_node_with_cuts(
    spec: &SpatialKernelSpec,
    lo: &[f64],
    hi: &[f64],
    run_obbt: bool,
    opts: &SimplexOptions,
    warm: Option<&crate::lp::basis::Basis>,
    cuts: &[FixedRow],
    slack_retry: bool,
) -> SpatialNodeResult {
    solve_spatial_node_tol(spec, lo, hi, run_obbt, opts, warm, cuts, slack_retry, false)
}

/// [`solve_spatial_node_with_cuts`] with the tolerance-robust Farkas verdict
/// ([`tolerance_robust_verdict`], #2649) applied when `tol_robust` is set and
/// `DISCOPT_FARKAS_ROBUST_MARGIN` is on.
///
/// The tree sets `tol_robust` at every node (at the root only with
/// `DISCOPT_KERNEL_FARKAS_ROBUST_ALL_NODES=0`, see
/// [`farkas_robust_all_nodes_enabled`]). At the root a Farkas fathom of a node empty
/// only within the feasibility tolerance declared the whole problem infeasible
/// (maxmineig2: the kernel exited `root LP infeasible`). Below it, such a fathom
/// certified a false optimum (maxmineig2 at 0.39737) and a false 1e-6 bound
/// (`cstr_nt5_hull_0008`). #2649 had measured the rule below the root as harmful on
/// `gdp_cstr/cstr_nt5_bigm_0006` at `gap_tolerance=1e-6`: 679 of 1393 node LPs were
/// empty only within 1e-8, bounding them over the widened box put their bounds ~2e-6
/// relative below the incumbent, and the solve went from certified in 7.2 s to the
/// 120 s limit. Its sibling `cstr_nt5_hull_0008` shows those bounds are not slack: a
/// point 3.3e-6 relative below its old certified optimum passes `verify_point`.
#[allow(clippy::too_many_arguments)]
pub fn solve_spatial_node_tol(
    spec: &SpatialKernelSpec,
    lo: &[f64],
    hi: &[f64],
    run_obbt: bool,
    opts: &SimplexOptions,
    warm: Option<&crate::lp::basis::Basis>,
    cuts: &[FixedRow],
    slack_retry: bool,
    tol_robust: bool,
) -> SpatialNodeResult {
    let warm = warm.map(|b| (b, None));
    solve_spatial_node_blocks(
        spec,
        lo,
        hi,
        run_obbt,
        opts,
        warm,
        cuts,
        slack_retry,
        tol_robust,
    )
}

/// [`solve_spatial_node_tol`] from a basis with the [`SpatialNodeResult::blocks`] of its LP.
/// If a term has another number of rows on this box, the rows that both have keep their
/// status ([`carried_basis`]); without the blocks such a basis is dropped.
#[allow(clippy::too_many_arguments)]
pub fn solve_spatial_node_blocks(
    spec: &SpatialKernelSpec,
    lo: &[f64],
    hi: &[f64],
    run_obbt: bool,
    opts: &SimplexOptions,
    warm: Option<(&crate::lp::basis::Basis, Option<&[usize]>)>,
    cuts: &[FixedRow],
    slack_retry: bool,
    tol_robust: bool,
) -> SpatialNodeResult {
    let lp = assemble_node_lp_with_cuts(spec, lo, hi, cuts);
    // Objective padded with zeros over the slack columns.
    let mut c = spec.c.clone();
    c.resize(lp.n_total, 0.0);

    // EQUILIBRATED solve (quality ratchet, 2026-07-19): tanksize-class node LPs
    // span ~1e6 in coefficient magnitude and the raw simplex then yields duals the
    // Neumaier-Shcherbina certification rejects — measured 51.6 % of nodes
    // uncertified (-inf safe bound), freezing whole subtrees at ancestor bounds.
    // `solve_lp_cols_scaled` applies the same geometric-mean equilibration the
    // trusted path uses and unscales x/dual/ray back to the original space, so the
    // safe-bound evaluation sees well-conditioned certificates against the
    // original system.
    //
    // `cold_dual_start` (default OFF) routes the same equilibrated solve through
    // the DUAL simplex started from the sign-matched slack basis instead. Same LP,
    // same scaling, same certificates — only the algorithm that reaches the
    // optimum changes, and `solve_lp_warm_csc` cold-falls-back whenever the basis
    // is unusable. See `SimplexOptions::cold_dual_start` for why: the cold primal
    // grinds to `max_iter` on equality-rich (hence primal-degenerate) relaxations.
    let warm_fits = |b: &crate::lp::basis::Basis| {
        b.col_status.len() == lp.n_total && b.basic_vars.len() == lp.m
    };
    let carried = warm
        .filter(|(b, _)| !warm_fits(b))
        .and_then(|(b, blocks)| carried_basis(b, blocks?, &lp));
    let warm = carried.as_ref().or(warm.map(|(b, _)| b));
    let warm_shape_mismatch = warm.is_some_and(|b| !warm_fits(b));
    let warm = warm.filter(|b| warm_fits(b));
    let warm_started = warm.is_some();
    let cold_start;
    let start = match warm {
        Some(b) => Some(b),
        None if opts.cold_dual_start => {
            cold_start = cold_dual_start_basis(&c, &lp.l, &lp.u, lp.m, lp.n_total);
            cold_start.as_ref()
        }
        None => None,
    };
    let started_cold_dual = warm.is_none() && start.is_some();
    let t_lp = crate::clock::Instant::now();
    let (sol, n_lp_solves, n_pivots, slack_retry) = solve_node_lp(
        &lp.sp,
        lp.m,
        lp.n_total,
        &c,
        &lp.l,
        &lp.u,
        &lp.b,
        start,
        started_cold_dual,
        opts,
        slack_retry,
    );
    let lp_s = t_lp.elapsed().as_secs_f64();
    let mut n_lp_solves = n_lp_solves;
    let mut n_pivots = n_pivots;

    // Rigorous safe lower bound from the row duals — NEVER the raw simplex objective
    // (which can drift above the true optimum and cause an unsound fathom). `-inf`
    // when uncertifiable, which never prunes.
    let bound = node_safe_bound(&sol, &lp.sp, lp.m, lp.n_total, &c, &lp.l, &lp.u, &lp.b);

    // A warm start can land on an optimal vertex whose duals are huge (an
    // ill-conditioned, dual-degenerate basis), where the safe bound falls far below
    // the LP optimum; re-solve cold and keep the better certificate
    // (`DISCOPT_NODE_LP_DUAL_RETRY`, `node_lp_dual_retry_enabled`).
    let (sol, bound) = if warm_started && node_lp_dual_retry_enabled() {
        let (sol, bound, extra_solves, extra_pivots) = retry_weak_dual_cold(
            &lp.sp, lp.m, lp.n_total, &c, &lp.l, &lp.u, &lp.b, opts, sol, bound,
        );
        n_lp_solves += extra_solves;
        n_pivots += extra_pivots;
        (sol, bound)
    } else {
        (sol, bound)
    };

    // An optimum that no dual so far certifies, because a basic open column's reduced cost
    // is off 0 by rounding: without this the node keeps its parent's bound, and a tree
    // whose root is such a node ends without any (#2925).
    let bound = if bound == f64::NEG_INFINITY && kernel_ns_repair_enabled() {
        let (nudged, solves) = bound_by_nudged_cost(
            &sol, &lp.sp, &c, lp.m, lp.n_total, &lp.b, &lp.l, &lp.u, opts,
        );
        n_lp_solves += solves;
        nudged
            .or_else(|| exact_bound_of_a_tie(&sol, &lp, &c, opts.deadline))
            .unwrap_or(bound)
    } else {
        bound
    };

    // #2649: an `Infeasible` verdict fathoms only when its ray proves the box empty
    // beyond the feasibility tolerance (see `tolerance_robust_verdict`). The
    // widened re-solve's x and basis stand in for the node's (the OBBT sweep below
    // reads them only when the result is `Optimal`).
    let (sol, bound, x_over_node) =
        if tol_robust && sol.status == LpStatus::Infeasible && farkas_robust_margin_enabled() {
            let (sol, bound, solves, pivots, over_node) =
                tolerance_robust_verdict(spec, lo, hi, &lp, sol, opts);
            n_lp_solves += solves;
            n_pivots += pivots;
            (sol, bound, over_node)
        } else {
            (sol, bound, true)
        };

    let mut tightened = Vec::new();
    // The sweep's LPs are the node LP's; a bound taken from the widened LP
    // (`x_over_node` false) has no node basis to warm-start them from.
    if run_obbt
        && x_over_node
        && sol.status == LpStatus::Optimal
        && !spec.obbt_candidates.is_empty()
    {
        let sweep: ObbtSweepResult = obbt_probe_sweep(
            &lp.sp,
            lp.m,
            lp.n_total,
            &lp.b,
            &lp.l,
            &lp.u,
            &spec.obbt_candidates,
            &sol.basis,
            opts,
        );
        n_lp_solves += sweep.n_solves;
        tightened = sweep.bounds;
    }

    SpatialNodeResult {
        status: sol.status,
        bound,
        x: sol.x,
        dual: sol.dual,
        tightened,
        n_lp_solves,
        n_pivots,
        lp_s,
        obj: sol.obj,
        basis: sol.basis,
        warm_started,
        blocks: lp.block_start,
        warm_shape_mismatch,
        slack_retry,
    }
}

/// `basis` of an LP with the same columns whose blocks of rows begin at `blocks`, for the rows
/// of `lp`: a row that both have, by its block and place in there, keeps the status of its
/// slack, and the slack of a new one is basic. The set is made a basis where a row that went
/// was tight. `None` where that fails.
///
/// The relaxation of a term has another number of rows on a box where one of its cases ends.
/// On the `gastrans582` models of MINLPLib that is a quarter of all nodes, and each was solved
/// from nothing (#2796).
fn carried_basis(basis: &Basis, blocks: &[usize], lp: &AssembledLp) -> Option<Basis> {
    use crate::lp::basis::BASIC;
    let n = lp.n_total - lp.m;
    let old_m = basis.col_status.len().checked_sub(n)?;
    if blocks.len() != lp.block_start.len() || basis.basic_vars.len() != old_m {
        return None;
    }
    let ends = |b: &[usize], m: usize| -> Vec<usize> {
        b.iter().skip(1).copied().chain([m]).collect::<Vec<_>>()
    };
    let (old_ends, new_ends) = (ends(blocks, old_m), ends(&lp.block_start, lp.m));
    let mut col_status = basis.col_status[..n].to_vec();
    for (k, (&start, &end)) in lp.block_start.iter().zip(&new_ends).enumerate() {
        for i in 0..end - start {
            let old = blocks[k] + i;
            let had = old < old_ends[k];
            col_status.push(if had {
                basis.col_status[n + old]
            } else {
                BASIC
            });
        }
    }
    let start = Basis {
        dse: None,
        basic_vars: (0..lp.n_total)
            .filter(|&j| col_status[j] == BASIC)
            .collect(),
        col_status,
    };
    completed_start(&lp.sp, lp.m, lp.n_total, &lp.l, &lp.u, &start)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slope that overflows leaves an empty row, not an infinite entry (MINLPLib
    /// ex8_1_6 with its declared free box).
    #[test]
    fn an_overflowing_envelope_row_is_empty() {
        let mut emptied = 0;
        let term = |p| EnvTerm::Monomial {
            i: 0,
            s: 2,
            p,
            hold_big: false,
        };
        let terms = [
            term(2),
            term(20),
            term(40),
            EnvTerm::AffineSquare {
                j: 0,
                w: 2,
                coeff: 1e200,
                cst: 0.0,
            },
            EnvTerm::Bilinear { i: 0, j: 1, w: 2 },
        ];
        for term in terms {
            for end in [1e10, 1e19] {
                let spec = SpatialKernelSpec {
                    global_hi: vec![end, end, 1e20],
                    terms: vec![term.clone()],
                    ..bilinear_spec()
                };
                let (lo, hi) = (&spec.global_lo, &spec.global_hi);
                let open = assemble_node_lp_with_cuts(&spec, lo, hi, &[]);
                let mut rows = Vec::new();
                term.push_rows(lo, hi, &mut rows);
                let bad = |v: &f64| !v.is_finite();
                emptied += rows.iter().filter(|r| r.1.iter().any(bad)).count();
                for j in 0..open.n_total {
                    assert!(!open.sp.col(j).1.iter().any(bad), "{term:?} {end}");
                }
                assert!(!open.b.iter().chain(&open.u).any(bad), "{term:?} {end}");
            }
        }
        assert!(emptied > 0);
    }

    /// A tiny bilinear model: minimize w = x*y over x,y in [0,2], with the 4
    /// McCormick rows. At the LP relaxation the minimum of w over the McCormick
    /// hull on [0,2]^2 is 0 (achieved at any corner where the underestimators
    /// bind), so the node bound is 0 — and the assembled LP must be feasible and
    /// optimal. Columns: x=0, y=1, w=2. n_orig=2 (x,y branchable), n_cols=3.
    fn bilinear_spec() -> SpatialKernelSpec {
        SpatialKernelSpec {
            n_cols: 3,
            n_orig: 2,
            c: vec![0.0, 0.0, 1.0], // minimize w
            integrality: vec![false, false, false],
            global_lo: vec![0.0, 0.0, -1e20],
            global_hi: vec![2.0, 2.0, 1e20],
            fixed_rows: vec![],
            terms: vec![EnvTerm::Bilinear { i: 0, j: 1, w: 2 }],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![0, 1],
            obj_floor: None,
        }
    }

    /// The first of two squares has a row for each end of `1 <= x + y <= 3` that the box does
    /// not give already, so none, one or two. The basis of a box is a start for the others all
    /// the same, and the answer is the one from nothing (#2953).
    #[test]
    fn a_basis_is_carried_to_a_box_with_another_number_of_rows_2953() {
        let square = |b: f64, w, range| BlfTerm {
            a_cols: vec![0, 1],
            a_coeffs: vec![1.0, b],
            a_const: 0.0,
            b_cols: vec![0, 1],
            b_coeffs: vec![1.0, b],
            b_const: 0.0,
            w,
            square: true,
            form_ranges: [range; 2],
            clip_by_aux: false,
        };
        let row = |sign: f64, rhs| FixedRow {
            cols: vec![0, 1],
            coeffs: vec![sign, sign],
            rhs,
        };
        let spec = SpatialKernelSpec {
            n_cols: 4,
            c: vec![0.0, 0.1, 1.0, -1.0],
            integrality: vec![false; 4],
            global_lo: vec![0.0, 0.0, -1e20, -1e20],
            global_hi: vec![2.0, 2.0, 1e20, 1e20],
            fixed_rows: vec![row(1.0, 3.0), row(-1.0, -1.0)],
            terms: vec![],
            blf_terms: vec![
                square(1.0, 2, (1.0, 3.0)),
                square(-1.0, 3, mc::NO_FORM_RANGE),
            ],
            ..bilinear_spec()
        };
        let opts = SimplexOptions::default();
        let boxes = [
            ([0.0, 0.0], [2.0, 2.0]),
            ([0.0, 0.0], [1.0, 1.0]),
            ([1.0, 0.5], [2.0, 2.0]),
            ([0.75, 0.75], [1.25, 1.25]),
        ];
        let solve = |(lo, hi): ([f64; 2], [f64; 2]), warm: Option<(&Basis, Option<&[usize]>)>| {
            let lo = [lo[0], lo[1], -1e20, -1e20];
            let hi = [hi[0], hi[1], 1e20, 1e20];
            solve_spatial_node_blocks(&spec, &lo, &hi, false, &opts, warm, &[], false, false)
        };
        let mut carried = 0;
        for from in boxes {
            let above = solve(from, None);
            assert_eq!(above.status, LpStatus::Optimal);
            for to in boxes {
                let cold = solve(to, None);
                if cold.basis.col_status.len() == above.basis.col_status.len() {
                    continue;
                }
                let plain = solve(to, Some((&above.basis, None)));
                assert!(plain.warm_shape_mismatch && !plain.warm_started);
                let warm = solve(to, Some((&above.basis, Some(&above.blocks))));
                assert!(warm.warm_started && !warm.warm_shape_mismatch);
                assert_eq!(warm.status, LpStatus::Optimal);
                assert!(
                    (warm.obj - cold.obj).abs() < 1e-7,
                    "{} {}",
                    warm.obj,
                    cold.obj
                );
                assert!(warm.bound <= cold.obj + 1e-7, "{} {}", warm.bound, cold.obj);
                carried += 1;
            }
        }
        assert_eq!(carried, 10);
    }

    /// #2430: a basic `<=` slack whose reduced cost is rounding noise on its open
    /// side makes NS abstain on an LP that is optimal; the open-column repair
    /// recovers a bound, and it never exceeds the LP optimum.
    ///
    /// LP: min x s.t. -x + s1 = -1 (x >= 1), x + s2 = 5 (x <= 5), x in [0, 10],
    /// s1, s2 in [0, inf). Optimum 1 with y = (-1, 0); here y2 carries +1e-17 of
    /// noise, so s2's reduced cost -y2 sits on its open (upper) side.
    #[test]
    fn ns_repair_recovers_an_abstaining_bound_2430() {
        let (m, n_total) = (2usize, 3usize);
        let dense = vec![-1.0, 1.0, 0.0, 1.0, 0.0, 1.0]; // row-major 2 x 3
        let sp = SparseCols::from_dense(&dense, m, n_total);
        let c = [1.0, 0.0, 0.0];
        let l = [0.0, 0.0, 0.0];
        let u = [10.0, 1e20, 1e20];
        let b = [-1.0, 5.0];
        let y = [-1.0, 1e-17];
        let off = ns_bound_with_repair(&y, &sp, m, n_total, &c, &l, &u, &b, false);
        assert_eq!(
            off,
            f64::NEG_INFINITY,
            "NS should abstain on the noisy slack"
        );
        let on = ns_bound_with_repair(&y, &sp, m, n_total, &c, &l, &u, &b, true);
        assert!(on.is_finite(), "repair recovered no bound");
        assert!(on <= 1.0, "repaired bound {on} above the LP optimum 1");
        assert!(on > 1.0 - 1e-9, "repaired bound {on} far below the optimum");
        // A clean dual is unchanged by the repair path.
        let clean = [-1.0, 0.0];
        let a = ns_bound_with_repair(&clean, &sp, m, n_total, &c, &l, &u, &b, false);
        let b2 = ns_bound_with_repair(&clean, &sp, m, n_total, &c, &l, &u, &b, true);
        assert_eq!(a.to_bits(), b2.to_bits());
    }

    /// #2894: moving a negligible term to the right-hand side keeps every point of the
    /// box that satisfied the row, loosens the row by no more than the terms' ranges, and
    /// leaves alone a term that matters or whose column is open.
    #[test]
    fn dropping_tiny_coefficients_only_relaxes_the_row_2894() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut checked, mut dropped) = (0usize, 0usize);
        for _ in 0..2000 {
            let n = 5;
            let mut l = vec![0.0; n];
            let mut u = vec![0.0; n];
            let mut v = vec![0.0; n];
            for j in 0..n {
                let width = 10f64.powf(rnd() * 30.0 - 28.0);
                l[j] = 20.0 * rnd() - 10.0;
                u[j] = l[j] + width;
                let mag = 10f64.powf(rnd() * 32.0 - 31.0);
                v[j] = if rnd() < 0.5 { -mag } else { mag };
            }
            let x: Vec<f64> = (0..n)
                .map(|j| (l[j] + rnd() * (u[j] - l[j])).clamp(l[j], u[j]))
                .collect();
            // The row is tight at x, so any wrong move of the right-hand side cuts it.
            let rhs: f64 = (0..n).map(|j| v[j] * x[j]).sum();
            let mut row = ((0..n).collect::<Vec<_>>(), v.clone(), rhs);
            drop_tiny_coeffs(&mut row, &l, &u);
            let act: f64 = row.0.iter().zip(&row.1).map(|(&j, &a)| a * x[j]).sum();
            assert!(act <= row.2, "cut a feasible point: {act} > {}", row.2);
            // ... plus `outward_slack`'s own rounding margin.
            assert!(row.2 - act <= n as f64 * TINY_COEFF_LOSS + 1e-11);
            for j in 0..n {
                if !row.0.contains(&j) {
                    assert!(v[j].abs() < TINY_COEFF);
                    dropped += 1;
                }
            }
            checked += 1;
        }
        assert_eq!(checked, 2000);
        assert!(dropped > 1000, "the probe dropped only {dropped}");

        let same = |v: f64, l: f64, u: f64| {
            let mut row = (vec![0], vec![v], 1.0);
            drop_tiny_coeffs(&mut row, &[l], &[u]);
            row == (vec![0], vec![v], 1.0)
        };
        assert!(same(1e-20, 0.0, 1e20), "an open column has no least value");
        assert!(same(1e-8, 0.0, 1e6), "worth 1e-2 over its box");
        assert!(same(1e-3, 0.0, 1e-9), "not a small coefficient");
        assert!(same(0.0, -5.0, 5.0), "nothing to move");
        assert!(!same(1e-20, -5.0, 5.0));
    }

    /// #2894: a box a few ulps wide gives envelope slopes of that width; they do not
    /// reach the LP, and its shape (which a parent basis must fit) does not change.
    #[test]
    fn node_lp_over_a_sliver_box_has_no_tiny_coefficients_2894() {
        let spec = bilinear_spec();
        let wide = assemble_node_lp(&spec, &[0.0, 0.0, -1e20], &[2.0, 2.0, 1e20]);
        let lp = assemble_node_lp(&spec, &[0.0, 0.0, -1e20], &[1e-15, 2.0, 1e20]);
        let mut n = 0usize;
        for j in 0..lp.n_total {
            for &a in lp.sp.col(j).1 {
                assert!(
                    a == 0.0 || a.abs() >= TINY_COEFF,
                    "coefficient {a:e} in column {j}"
                );
                n += 1;
            }
        }
        assert!(n > lp.m, "no structural entry was looked at");
        assert_eq!((lp.m, lp.n_total), (wide.m, wide.n_total));
        let opts = SimplexOptions::default();
        let (lo, hi) = ([0.0, 0.0, -1e20], [1e-15, 2.0, 1e20]);
        let res = solve_spatial_node(&spec, &lo, &hi, false, &opts);
        assert_eq!(res.status, LpStatus::Optimal);
        assert!(res.bound <= 0.0 && res.bound > -1e-8, "bound {}", res.bound);
    }

    #[test]
    fn assembles_and_solves_bilinear_node() {
        let spec = bilinear_spec();
        let lo = vec![0.0, 0.0, -1e20];
        let hi = vec![2.0, 2.0, 1e20];
        let opts = SimplexOptions::default();
        let res = solve_spatial_node(&spec, &lo, &hi, false, &opts);
        assert_eq!(res.status, LpStatus::Optimal);
        // min w over the McCormick hull on [0,2]^2 is 0; the SAFE bound reproduces
        // it (well-conditioned) and is never above the true optimum (soundness).
        assert!(
            res.bound <= 0.0 + 1e-9,
            "safe bound {} above true optimum 0",
            res.bound
        );
        assert!(res.bound.abs() < 1e-7, "bound {} != 0", res.bound);
        // aux w column bound derived from the box: [0*0, 2*2] = [0,4].
        let lp = assemble_node_lp(&spec, &lo, &hi);
        assert!((lp.l[2] - 0.0).abs() < 1e-9 && (lp.u[2] - 4.0).abs() < 1e-9);
        // 4 envelope rows -> m=4, n_total = 3 + 4.
        assert_eq!(lp.m, 4);
        assert_eq!(lp.n_total, 7);
    }

    /// #2649: `x in [0, 1]` with the row `-x <= -(1 + delta)`, minimize `x`. One
    /// column, no envelope terms: the node LP is exactly the box plus that row.
    fn tolerance_gap_spec(delta: f64) -> SpatialKernelSpec {
        SpatialKernelSpec {
            n_cols: 1,
            n_orig: 1,
            c: vec![1.0],
            integrality: vec![false],
            global_lo: vec![0.0],
            global_hi: vec![1.0],
            fixed_rows: vec![FixedRow {
                cols: vec![0],
                coeffs: vec![-1.0],
                rhs: -(1.0 + delta),
            }],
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

    /// An `Infeasible` solve of `spec`'s node LP carrying the exact Farkas ray of
    /// `-x <= -(1 + delta)`, `x <= 1`: `y = -1` gives `bᵀy = 1 + delta` against a
    /// box maximum of `1`. On a well-scaled one-row LP the simplex itself absorbs a
    /// gap below ~1e-5 and returns `Optimal` (measured: `solve_lp_py` is optimal at
    /// 1e-6, infeasible at 1e-5), so the verdict is handed to the rule directly; on
    /// `maxmineig2` the simplex returns such a ray because the LP spans 1e-8..4.5e7.
    fn infeasible_with_exact_ray(lp: &AssembledLp) -> crate::lp::simplex::LpSolve {
        crate::lp::simplex::LpSolve {
            status: LpStatus::Infeasible,
            x: vec![1.0, 0.0],
            obj: 1.0,
            basis: crate::lp::basis::Basis {
                dse: None,
                col_status: vec![crate::lp::basis::AT_UPPER, crate::lp::basis::BASIC],
                basic_vars: vec![1],
            },
            iters: 0,
            dual: vec![-1.0; lp.m],
            ray: Vec::new(),
            obj_bound_exit: false,
        }
    }

    /// #2892: an edge at the `1e20` sentinel is no edge, so a lower bound past it is
    /// not a crossed box; the LP value is kept or lifted onto the finite edge.
    #[test]
    fn a_sentinel_edge_does_not_cross_the_node_box_2892() {
        assert_eq!(clip_to_node_edges(2e20, 1.1130310214801279e20, 1e20), 2e20);
        assert_eq!(clip_to_node_edges(5.0, 1.5e20, 1e20), 1.5e20);
        assert_eq!(clip_to_node_edges(-5.0, -1e20, -1.5e20), -1.5e20);
        assert_eq!(clip_to_node_edges(-3.0, -1e20, 1e20), -3.0);
        assert_eq!(clip_to_node_edges(7.0, 0.0, 5.0), 5.0);
        assert_eq!(clip_to_node_edges(1.0, 1.0, 0.9999999999999996), 1.0);
    }

    /// #2649: a node LP empty only within the feasibility tolerance is not fathomed;
    /// it is bounded over the widened box, and that bound is a valid one (no higher
    /// than the optimum over the widened box, `1 + delta`).
    #[test]
    fn empty_within_tolerance_is_bounded_not_fathomed_2649() {
        // Widening `x <= 1` and the row's slack adds ~1e-8 each, so a gap below
        // ~2e-8 is tolerance-feasible.
        let delta = 1.5e-8;
        let spec = tolerance_gap_spec(delta);
        let (lo, hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        let lp = assemble_node_lp(&spec, &lo, &hi);
        let sol = infeasible_with_exact_ray(&lp);
        // Precondition: the ray proves the EXACT box empty, so the rule is exercised.
        assert!(crate::lp::simplex::primal::farkas_ray_certifies_cols_float(
            &sol.dual, &lp.sp, lp.n_total, lp.m, &lp.b, &lp.l, &lp.u
        ));
        let opts = SimplexOptions::default();
        let (wl, wu) = farkas_widened_std_box(&lp, FARKAS_ROBUST_TOL);
        assert!(!ray_robustly_certifies(&sol.dual, &lp, (&wl, &wu), &opts));
        let (res, bound, solves, _, over_node) =
            tolerance_robust_verdict(&spec, &lo, &hi, &lp, sol, &opts);
        assert_eq!(
            res.status,
            LpStatus::Optimal,
            "fathomed a tolerance-feasible node"
        );
        assert_eq!(solves, 1);
        assert!(!over_node);
        assert!(bound.is_finite());
        assert!(
            bound <= 1.0 + delta + 1e-12,
            "bound {bound} above 1 + delta"
        );
        assert!(bound > 1.0 - 1e-6, "bound {bound} far below the optimum");
        assert!(
            res.x[0] >= 0.0 && res.x[0] <= 1.0,
            "x not clipped into the node box"
        );
    }

    /// #2649: a gap that lives in the rows, not the box. `x + y <= 100` and
    /// `x + y >= 100 + 1.5e-6` contradict each other in any box (`y` is boxed only
    /// because a float Farkas check refuses open columns), so padding the column box (the first version of the re-solve, and the Python rule)
    /// leaves the LP empty, as measured on maxmineig2 once the kernel presolve had
    /// run. Padding the two slacks by `1e-8 * 100` each opens it, and the bound (0
    /// over the widened rows) is no higher than the optimum there.
    #[test]
    fn row_gap_within_tolerance_is_bounded_2649() {
        let gap = 1.5e-6;
        let spec = SpatialKernelSpec {
            n_cols: 2,
            n_orig: 2,
            c: vec![1.0, 0.0],
            integrality: vec![false, false],
            global_lo: vec![0.0, -1e3],
            global_hi: vec![10.0, 1e3],
            fixed_rows: vec![
                FixedRow {
                    cols: vec![0, 1],
                    coeffs: vec![1.0, 1.0],
                    rhs: 100.0,
                },
                FixedRow {
                    cols: vec![0, 1],
                    coeffs: vec![-1.0, -1.0],
                    rhs: -(100.0 + gap),
                },
            ],
            terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        let (lo, hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        let lp = assemble_node_lp(&spec, &lo, &hi);
        assert_eq!(lp.m, 2);
        let sol = crate::lp::simplex::LpSolve {
            status: LpStatus::Infeasible,
            x: vec![0.0; lp.n_total],
            obj: 0.0,
            basis: crate::lp::basis::Basis {
                dse: None,
                col_status: vec![
                    crate::lp::basis::AT_LOWER,
                    crate::lp::basis::AT_LOWER,
                    crate::lp::basis::BASIC,
                    crate::lp::basis::BASIC,
                ],
                basic_vars: vec![2, 3],
            },
            iters: 0,
            dual: vec![-1.0, -1.0],
            ray: Vec::new(),
            obj_bound_exit: false,
        };
        // Preconditions: an exact proof that is not a robust one.
        assert!(crate::lp::simplex::primal::farkas_ray_certifies_cols_float(
            &sol.dual, &lp.sp, lp.n_total, lp.m, &lp.b, &lp.l, &lp.u
        ));
        let opts = SimplexOptions::default();
        let (wl, wu) = farkas_widened_std_box(&lp, FARKAS_ROBUST_TOL);
        assert!(!ray_robustly_certifies(&sol.dual, &lp, (&wl, &wu), &opts));
        let (res, bound, _, _, over_node) =
            tolerance_robust_verdict(&spec, &lo, &hi, &lp, sol, &opts);
        assert_eq!(
            res.status,
            LpStatus::Optimal,
            "row gap left the node undecided"
        );
        assert!(!over_node);
        assert!(
            bound.is_finite() && bound <= 1e-12,
            "bound {bound} above the optimum 0"
        );
        assert!(res.x[0] >= 0.0 && res.x[0] <= 10.0);
    }

    /// #2649: the same ray with a real margin proves the widened box empty too, and
    /// the verdict stands with no re-solve.
    #[test]
    fn robust_ray_keeps_the_fathom_without_a_resolve_2649() {
        let spec = tolerance_gap_spec(0.5);
        let (lo, hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        let lp = assemble_node_lp(&spec, &lo, &hi);
        let sol = infeasible_with_exact_ray(&lp);
        let opts = SimplexOptions::default();
        let (res, _, solves, _, _) = tolerance_robust_verdict(&spec, &lo, &hi, &lp, sol, &opts);
        assert_eq!(res.status, LpStatus::Infeasible);
        assert_eq!(solves, 0);
    }

    /// The all-nodes switch refuses a value it does not recognize (a letter `O` for
    /// `0` would otherwise keep it on silently).
    #[test]
    fn robust_switch_parse_refuses_garbage() {
        for on in ["", "1", "true", "YES", " on "] {
            assert_eq!(parse_robust_switch(on), Ok(true), "{on:?}");
        }
        for off in ["0", "false", "No", "OFF"] {
            assert_eq!(parse_robust_switch(off), Ok(false), "{off:?}");
        }
        for bad in ["O", "2", "maybe"] {
            assert!(parse_robust_switch(bad).is_err(), "{bad:?}");
        }
    }

    /// #2649: a node empty by a real margin is still fathomed.
    #[test]
    fn empty_beyond_tolerance_is_still_fathomed_2649() {
        let spec = tolerance_gap_spec(0.5);
        let opts = SimplexOptions::default();
        let (lo, hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        let res = solve_spatial_node_tol(&spec, &lo, &hi, false, &opts, None, &[], false, true);
        assert_eq!(res.status, LpStatus::Infeasible);
    }

    /// #2649: the widened box pads each finite bound by its own magnitude, each
    /// slack by its row's rhs, and leaves a `1e20` sentinel side alone.
    #[test]
    fn farkas_widened_box_pads_each_bound_by_its_own_magnitude_2649() {
        let lp = AssembledLp {
            sp: SparseCols::from_dense(&[1.0, 1.0, 1.0, 0.0], 1, 4),
            m: 1,
            n_total: 4,
            b: vec![-300.0],
            l: vec![0.0, -1e20, 50.0, 0.0],
            u: vec![2.0, 4.0, 1e20, 7.0],
            block_start: vec![0, 1],
        };
        let (wl, wu) = farkas_widened_std_box(&lp, 1e-8);
        assert_eq!(wl[0], -1e-8);
        assert_eq!(wu[0], 2.0 + 1e-8 * 2.0);
        assert_eq!(wl[1], -1e20, "open lower side moved");
        assert_eq!(wu[1], 4.0 + 1e-8 * 4.0);
        assert_eq!(wl[2], 50.0 - 1e-8 * 50.0);
        assert_eq!(wu[2], 1e20, "open upper side moved");
        // The slack (last column): padded by 1e-8 * |b| = 3e-6 on both sides.
        assert!((wl[3] + 3e-6).abs() < 1e-18);
        assert!((wu[3] - (7.0 + 3e-6)).abs() < 1e-15);
    }

    /// A spec with a linear EQUALITY (as the two opposing `<=` rows the producer
    /// emits) over a bilinear term — the primal-degenerate shape `cold_dual_start`
    /// exists for. Generic structure, not a named instance.
    fn equality_spec() -> SpatialKernelSpec {
        // x + y == 2, minimize w = x*y, x,y in [0,2].
        SpatialKernelSpec {
            n_cols: 3,
            n_orig: 2,
            c: vec![0.0, 0.0, 1.0],
            integrality: vec![false, false, false],
            global_lo: vec![0.0, 0.0, -1e20],
            global_hi: vec![2.0, 2.0, 1e20],
            fixed_rows: vec![
                FixedRow {
                    cols: vec![0, 1],
                    coeffs: vec![1.0, 1.0],
                    rhs: 2.0,
                },
                FixedRow {
                    cols: vec![0, 1],
                    coeffs: vec![-1.0, -1.0],
                    rhs: -2.0,
                },
            ],
            terms: vec![EnvTerm::Bilinear { i: 0, j: 1, w: 2 }],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![0, 1],
            obj_floor: None,
        }
    }

    /// #1935: the parent's optimal basis is a START, never an answer. On a child
    /// box (the parent split at x = 0.7) the warm solve must engage and certify the
    /// same node-LP bound as the cold solve of the identical LP; a basis whose
    /// dimensions do not fit the child's LP must be refused and the node solved
    /// exactly as with no basis at all.
    #[test]
    fn parent_basis_warm_start_reaches_the_cold_child_bound() {
        let mut checked = 0usize;
        let opts = SimplexOptions::default();
        for spec in [bilinear_spec(), equality_spec()] {
            let lo = vec![0.0, 0.0, -1e20];
            let hi = vec![2.0, 2.0, 1e20];
            let parent = solve_spatial_node(&spec, &lo, &hi, false, &opts);
            assert_eq!(parent.status, LpStatus::Optimal);
            assert!(!parent.warm_started && !parent.warm_shape_mismatch);
            checked += 2;
            for (clo, chi) in [
                (vec![0.0, 0.0, -1e20], vec![0.7, 2.0, 1e20]),
                (vec![0.7, 0.0, -1e20], vec![2.0, 2.0, 1e20]),
            ] {
                let cold = solve_spatial_node(&spec, &clo, &chi, false, &opts);
                let warm =
                    solve_spatial_node_from(&spec, &clo, &chi, false, &opts, Some(&parent.basis));
                assert!(warm.warm_started, "parent basis was not used");
                assert!(!warm.warm_shape_mismatch);
                assert_eq!(warm.status, cold.status);
                checked += 3;
                if cold.status == LpStatus::Optimal {
                    assert!(
                        (warm.bound - cold.bound).abs() <= 1e-7 * (1.0 + cold.bound.abs()),
                        "warm bound {} vs cold {}",
                        warm.bound,
                        cold.bound
                    );
                    checked += 1;
                }

                // A basis for a different LP shape: refused, solved cold.
                let mut wrong = parent.basis.clone();
                wrong.col_status.push(crate::lp::basis::AT_LOWER);
                let refused =
                    solve_spatial_node_from(&spec, &clo, &chi, false, &opts, Some(&wrong));
                assert!(refused.warm_shape_mismatch && !refused.warm_started);
                assert_eq!(refused.status, cold.status);
                assert_eq!(refused.bound, cold.bound);
                assert_eq!(refused.n_pivots, cold.n_pivots);
                checked += 4;
            }
        }
        assert_eq!(checked, 36, "warm-start probe did not run every assertion");
    }

    #[test]
    fn cold_dual_start_reaches_the_same_node_bound() {
        // The flag chooses the ALGORITHM, never the answer: the dual start and the
        // cold primal must certify the same safe bound on the same node LP.
        let spec = equality_spec();
        let lo = vec![0.0, 0.0, -1e20];
        let hi = vec![2.0, 2.0, 1e20];
        let off = solve_spatial_node(&spec, &lo, &hi, false, &SimplexOptions::default());
        let on = solve_spatial_node(
            &spec,
            &lo,
            &hi,
            false,
            &SimplexOptions {
                cold_dual_start: true,
                ..SimplexOptions::default()
            },
        );
        assert_eq!(off.status, LpStatus::Optimal);
        assert_eq!(on.status, LpStatus::Optimal);
        assert!(
            (on.bound - off.bound).abs() < 1e-7,
            "start basis moved the bound: {} vs {}",
            on.bound,
            off.bound
        );
        // Both are sound: min x*y on x+y==2, x,y in [0,2] is 0 (at a corner).
        assert!(
            on.bound <= 1e-9,
            "safe bound {} above the optimum",
            on.bound
        );
    }

    #[test]
    fn cold_dual_start_basis_is_dual_feasible_or_refused() {
        // Slacks basic; each structural at the side its objective sign selects.
        let c = [1.0, -1.0, 0.0, 0.0, 0.0]; // 3 structural + 2 slack columns
        let l = [0.0, 0.0, 0.0, 0.0, 0.0];
        let u = [1.0, 1.0, 1.0, 1e20, 1e20];
        let b = cold_dual_start_basis(&c, &l, &u, 2, 5).expect("eligible");
        assert_eq!(b.col_status, vec![0, 2, 0, 1, 1]); // AT_LOWER, AT_UPPER, AT_LOWER, BASIC, BASIC
        assert_eq!(b.basic_vars, vec![3, 4]);

        // An OPEN selected side is refused rather than handed over dual-infeasible.
        let u_open = [1.0, 1e20, 1.0, 1e20, 1e20];
        assert!(cold_dual_start_basis(&c, &l, &u_open, 2, 5).is_none());
        let l_open = [-1e20, 0.0, 0.0, 0.0, 0.0];
        assert!(cold_dual_start_basis(&c, &l_open, &u, 2, 5).is_none());
    }

    #[test]
    fn blf_term_single_columns_matches_bilinear() {
        // w = A*B with A={x0}, B={x1} (single-column forms) must give the SAME node
        // bound as the EnvTerm::Bilinear spec — the general path subsumes the special.
        let lo = vec![1.0, 1.0, -1e20];
        let hi = vec![2.0, 2.0, 1e20];
        let opts = SimplexOptions::default();
        let bilinear = solve_spatial_node(&bilinear_spec(), &lo, &hi, false, &opts);
        let blf_spec = SpatialKernelSpec {
            n_cols: 3,
            n_orig: 2,
            c: vec![0.0, 0.0, 1.0],
            integrality: vec![false, false, false],
            global_lo: vec![1.0, 1.0, -1e20],
            global_hi: vec![2.0, 2.0, 1e20],
            fixed_rows: vec![],
            terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![BlfTerm {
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
            }],
            obbt_candidates: vec![0, 1],
            obj_floor: None,
        };
        let blf = solve_spatial_node(&blf_spec, &lo, &hi, false, &opts);
        assert_eq!(blf.status, LpStatus::Optimal);
        assert!(
            (blf.bound - bilinear.bound).abs() < 1e-7,
            "blf bound {} != bilinear bound {}",
            blf.bound,
            bilinear.bound
        );
        assert!(
            (blf.bound - 1.0).abs() < 1e-6,
            "blf bound {} != 1",
            blf.bound
        );
    }

    #[test]
    fn tighter_box_raises_the_min_product() {
        // On [1,2]x[1,2] the McCormick underestimator w >= 1*x + 1*y - 1 gives
        // min w = 1 at (1,1); the node bound must climb from 0 to 1.
        let spec = bilinear_spec();
        let lo = vec![1.0, 1.0, -1e20];
        let hi = vec![2.0, 2.0, 1e20];
        let opts = SimplexOptions::default();
        let res = solve_spatial_node(&spec, &lo, &hi, false, &opts);
        assert_eq!(res.status, LpStatus::Optimal);
        // Safe bound reproduces the tightened optimum and never exceeds it.
        assert!(
            res.bound <= 1.0 + 1e-9,
            "safe bound {} above true optimum 1",
            res.bound
        );
        assert!((res.bound - 1.0).abs() < 1e-6, "bound {} != 1", res.bound);
    }

    /// #956: a node LP whose box corner is the only feasible point must be SOLVABLE.
    ///
    /// The cubic lift of a variable near `5e3` — an unremarkable engineering
    /// magnitude — gives a tangent-at-`ui` row with an rhs near `2.4e11` formed by a
    /// cancelling subtraction, while the auxiliary column's own upper bound `ui^3` is
    /// an independent rounding of the same quantity. Unguarded the two disagree by
    /// `6.1e-5`: at `x = ui` the row demands `s >= ui^3 + 6.1e-5` and the column caps
    /// `s <= ui^3`, so the LP has no feasible point at all. The simplex returns
    /// `Numerical` (its honest "cannot decide"), which since #927 costs a branch on
    /// every such node. With the outward rounding the LP solves and its safe bound is
    /// `<=` the true optimum `ui^3`.
    ///
    /// Run with `DISCOPT_ENVELOPE_OUTWARD_ROUND=0` this test fails — that is the
    /// before/after demonstration.
    #[test]
    fn corner_pinned_cubic_node_lp_is_solvable() {
        // The guard ships default-ON; this test is about what it fixes, so an
        // opt-out run must skip loudly rather than assert the wrong configuration.
        assert!(
            mc::outward_rounding_enabled(),
            "this test asserts what the #956 guard fixes and the guard is off; \
             unset DISCOPT_ENVELOPE_OUTWARD_ROUND to run it"
        );
        let li = 4477.244559568261f64;
        let ui = 4989.3506965406295f64;
        let spec = SpatialKernelSpec {
            n_cols: 2,
            n_orig: 1,
            c: vec![0.0, 1.0], // minimize s = x^3
            integrality: vec![false, false],
            global_lo: vec![li, -1e20],
            global_hi: vec![ui, 1e20],
            // `-x <= -ui`: pin the box to its upper corner, where the envelope row
            // and the aux bound are two roundings of the same number.
            fixed_rows: vec![FixedRow {
                cols: vec![0],
                coeffs: vec![-1.0],
                rhs: -ui,
            }],
            terms: vec![EnvTerm::Monomial {
                i: 0,
                s: 1,
                p: 3,
                hold_big: true,
            }],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        let lo = vec![li, -1e20];
        let hi = vec![ui, 1e20];
        let res = solve_spatial_node(&spec, &lo, &hi, false, &SimplexOptions::default());
        assert_eq!(
            res.status,
            LpStatus::Optimal,
            "corner-pinned cubic node LP unsolvable ({:?}) — the envelope cut its own graph",
            res.status
        );
        let truth = ui.powi(3);
        // Soundness: the safe bound never exceeds the true optimum of the region.
        assert!(
            res.bound <= truth,
            "safe bound {} above the true optimum {truth}",
            res.bound
        );
        // Quality: the outward guard costs ulp scale, not a real bound.
        assert!(
            res.bound >= truth - 1e-9 * truth,
            "safe bound {} far below the true optimum {truth}",
            res.bound
        );
    }

    #[test]
    fn obbt_sweep_runs_and_is_tighten_only() {
        // Add a fixed row x + y <= 2 so OBBT can tighten: over [0,2]^2 with
        // x+y<=2, max x = 2 (unchanged) but the box stays valid; the sweep must
        // return bounds within the incoming box and run 2 probes/candidate.
        let mut spec = bilinear_spec();
        spec.fixed_rows = vec![FixedRow {
            cols: vec![0, 1],
            coeffs: vec![1.0, 1.0],
            rhs: 2.0,
        }];
        let lo = vec![0.0, 0.0, -1e20];
        let hi = vec![2.0, 2.0, 1e20];
        let opts = SimplexOptions::default();
        let res = solve_spatial_node(&spec, &lo, &hi, true, &opts);
        assert_eq!(res.status, LpStatus::Optimal);
        assert_eq!(res.tightened.len(), 2);
        assert_eq!(res.n_lp_solves, 1 + 4); // node + 2 candidates * 2 probes
        for (idx, &(glo, ghi)) in res.tightened.iter().enumerate() {
            assert!(
                glo >= lo[idx] - 1e-9 && ghi <= hi[idx] + 1e-9,
                "loosened candidate {idx}"
            );
            // x+y<=2 with the other var >=0 gives max x = 2, min x = 0.
            assert!((glo - 0.0).abs() < 1e-6 && (ghi - 2.0).abs() < 1e-6);
        }
    }

    /// A captured node-LP fixture (`bnb/testdata/*.json`): the assembled LP in CSC
    /// form, the start basis the kernel handed it, and HiGHS's objective (`null`
    /// when HiGHS proved it infeasible).
    struct NodeLpFixture {
        m: usize,
        n: usize,
        sp: SparseCols,
        c: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
        b: Vec<f64>,
        start: crate::lp::basis::Basis,
        highs_obj: Option<f64>,
    }

    fn parse_node_lp_fixture(json: &str) -> NodeLpFixture {
        fn tail<'a>(json: &'a str, key: &str) -> &'a str {
            let k = format!("\"{key}\":");
            let at = json
                .find(&k)
                .unwrap_or_else(|| panic!("fixture lacks {key}"));
            json[at + k.len()..].trim_start()
        }
        fn nums(json: &str, key: &str) -> Vec<f64> {
            let s = tail(json, key);
            let close = s.find(']').expect("array");
            s[1..close]
                .split(',')
                .filter(|t| !t.trim().is_empty())
                .map(|t| t.trim().parse::<f64>().expect("number"))
                .collect()
        }
        let ints =
            |key: &str| -> Vec<usize> { nums(json, key).iter().map(|&v| v as usize).collect() };
        let scalar = |key: &str| -> usize {
            let s = tail(json, key);
            let end = s.find([',', '}']).expect("scalar");
            s[..end].trim().parse().expect("integer")
        };
        let highs_obj = {
            let s = tail(json, "highs_obj");
            let end = s.find([',', '}']).expect("scalar");
            let t = s[..end].trim();
            (t != "null").then(|| t.parse::<f64>().expect("highs_obj"))
        };
        NodeLpFixture {
            m: scalar("m"),
            n: scalar("n"),
            sp: SparseCols::from_csc(ints("col_ptr"), ints("row_idx"), nums(json, "vals")),
            c: nums(json, "c"),
            l: nums(json, "l"),
            u: nums(json, "u"),
            b: nums(json, "b"),
            start: crate::lp::basis::Basis {
                dse: None,
                col_status: nums(json, "col_status").iter().map(|&v| v as i8).collect(),
                basic_vars: ints("basic_vars"),
            },
            highs_obj,
        }
    }

    /// power_nlp's node `x in [0, 3e-9]` (captured on the default `hfactor` LU), whose
    /// inherited warm basis has condition ~9e17. The warm solve ends `Optimal` at
    /// HiGHS's objective but with duals ~3.3e8, so its safe bound trails the optimum
    /// by 2.3e-6 and the tree could not close a 1e-6 gap. `retry_weak_dual_cold`
    /// re-solves cold and certifies within rounding of HiGHS. Asserts the premise
    /// (the weak warm bound) on whichever LU is the default, so it fails loudly if
    /// the fixture stops exercising the defect. Pinned to Devex pricing, on which the
    /// fixture was captured: since the DSE default (#2413) the whole power_nlp solve
    /// no longer reaches this vertex, but the defect class is pricing-independent.
    #[test]
    fn weak_warm_dual_bound_is_recovered_by_the_cold_retry() {
        let f = parse_node_lp_fixture(include_str!("testdata/power_nlp_tiny_box_warm_lp.json"));
        let highs = f.highs_obj.expect("HiGHS optimum");
        let opts = SimplexOptions {
            warm_flip_boxed: true,
            dual_dse: false,
            ..SimplexOptions::default()
        };
        let (warm, _, _, _) = solve_node_lp(
            &f.sp,
            f.m,
            f.n,
            &f.c,
            &f.l,
            &f.u,
            &f.b,
            Some(&f.start),
            false,
            &opts,
            false,
        );
        assert_eq!(warm.status, LpStatus::Optimal);
        let warm_bound = node_safe_bound(&warm, &f.sp, f.m, f.n, &f.c, &f.l, &f.u, &f.b);
        assert!(
            warm_bound <= highs,
            "a safe bound above the optimum: {warm_bound}"
        );
        if crate::lp::simplex::linsolve::hfactor_active() {
            // The defect: an accurate solve of the ill-conditioned warm vertex.
            assert!(
                warm_bound < highs - 1e-6,
                "premise gone: warm bound {warm_bound}"
            );
        }
        let (sol, bound, solves, _) = retry_weak_dual_cold(
            &f.sp, f.m, f.n, &f.c, &f.l, &f.u, &f.b, &opts, warm, warm_bound,
        );
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(bound >= warm_bound);
        assert!(bound <= highs, "a safe bound above the optimum: {bound}");
        assert!(
            bound >= highs - 1e-9,
            "retry bound {bound} vs HiGHS {highs}"
        );
        if warm_bound < highs - 1e-6 {
            assert_eq!(solves, 1, "the cold retry ran");
        }
    }

    /// A well-certified warm optimum is returned untouched, with no extra solve.
    #[test]
    fn tight_warm_bound_skips_the_cold_retry() {
        let f = parse_node_lp_fixture(include_str!("testdata/power_nlp_tiny_box_warm_lp.json"));
        let opts = SimplexOptions::default();
        let (cold, _, _, _) = solve_node_lp(
            &f.sp, f.m, f.n, &f.c, &f.l, &f.u, &f.b, None, false, &opts, false,
        );
        let bound = node_safe_bound(&cold, &f.sp, f.m, f.n, &f.c, &f.l, &f.u, &f.b);
        assert!(cold.obj - bound <= DUAL_RETRY_GAP_TOL * (1.0 + cold.obj.abs()));
        let dual = cold.dual.clone();
        let (sol, b2, solves, pivots) =
            retry_weak_dual_cold(&f.sp, f.m, f.n, &f.c, &f.l, &f.u, &f.b, &opts, cold, bound);
        assert_eq!((solves, pivots), (0, 0));
        assert_eq!(b2.to_bits(), bound.to_bits());
        assert_eq!(sol.dual, dual);
    }

    thread_local! {
        /// Makes the dual routes of [`solve_node_lp`] leave their LP undecided.
        pub(super) static ROUTES_DECLINE: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
    }

    /// #2894: a node LP the dual routes leave undecided is still solved by the unbounded
    /// fallback, and ends `IterLimit` once a budgeted one has spent its work. A budget it
    /// does not reach changes nothing.
    #[test]
    fn the_fallback_after_the_dual_routes_keeps_to_its_work_budget_2894() {
        // Dense random covering rows.
        let (m, k) = (120usize, 240usize);
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = k + m;
        let (mut ptr, mut idx, mut val) = (vec![0usize], vec![], vec![]);
        for _ in 0..k {
            for i in 0..m {
                idx.push(i);
                val.push(-(0.5 + rnd()));
            }
            ptr.push(idx.len());
        }
        for i in 0..m {
            idx.push(i);
            val.push(1.0);
            ptr.push(idx.len());
        }
        let sp = SparseCols::from_csc(ptr, idx, val);
        let mut c: Vec<f64> = (0..k).map(|_| 1.0 + rnd()).collect();
        c.resize(n, 0.0);
        let (l, mut u) = (vec![0.0; n], vec![1.0; k]);
        u.resize(n, 1e20);
        let b: Vec<f64> = (0..m).map(|_| -(k as f64) * (0.3 + 0.1 * rnd())).collect();
        let run = |factor: Option<u64>| {
            let opts = SimplexOptions {
                node_fallback_factor: factor,
                ..SimplexOptions::default()
            };
            solve_node_lp(&sp, m, n, &c, &l, &u, &b, None, false, &opts, false)
        };
        // The routes decide it: no fallback, no budget.
        assert_eq!(run(Some(0)).0.status, LpStatus::Optimal);
        ROUTES_DECLINE.with(|c| c.set(true));
        let free = run(None).0;
        assert_eq!(free.status, LpStatus::Optimal);
        assert_eq!(run(Some(0)).0.status, LpStatus::IterLimit);
        assert!(
            !crate::work::metered(),
            "the budget must not outlive the solve"
        );
        let ample = run(Some(u64::MAX)).0;
        assert_eq!((ample.status, ample.iters), (free.status, free.iters));
        assert_eq!(ample.obj.to_bits(), free.obj.to_bits());
        // Out of time no fallback starts: not one set-up of the whole LP.
        let opts = SimplexOptions {
            deadline: Some(crate::clock::Instant::now()),
            ..SimplexOptions::default()
        };
        let work = crate::work::lu_tally();
        let late = solve_node_lp(&sp, m, n, &c, &l, &u, &b, None, false, &opts, false).0;
        assert_eq!((late.status, late.x.len()), (LpStatus::IterLimit, n));
        assert!(late.dual.is_empty() && late.basis.basic_vars.is_empty());
        assert_eq!(crate::work::lu_tally(), work);
        ROUTES_DECLINE.with(|c| c.set(false));
    }

    /// #2202: MINLPLib `nous1` node LPs that end `Numerical` from the basis the kernel
    /// inherited from the parent. HiGHS decides both: the first is optimal at
    /// `highs_obj`, the second infeasible. Without the slack-basis retry the node is
    /// undecided (the defect; under fixed-row permutations it stalls the tree with
    /// ~1,400 such nodes). With it, the same entry, audits and Farkas check decide
    /// both, and the optimum and its safe bound agree with HiGHS.
    #[test]
    fn inherited_basis_numerical_node_lp_is_decided_by_slack_retry_2202() {
        let opts = SimplexOptions {
            // The kernel's default-path warm mode (`_native_warm_start_mode() == 2`).
            warm_flip_boxed: true,
            ..SimplexOptions::default()
        };
        let mut n_checked = 0usize;
        for (json, want_infeasible) in [
            (
                include_str!("testdata/nous1_inherited_basis_numerical_lp.json"),
                false,
            ),
            (
                include_str!("testdata/nous1_inherited_basis_numerical_infeasible_lp.json"),
                true,
            ),
        ] {
            let f = parse_node_lp_fixture(json);
            assert_eq!(f.start.col_status.len(), f.n);
            assert_eq!(f.start.basic_vars.len(), f.m);
            assert_eq!(f.highs_obj.is_none(), want_infeasible);
            let run = |retry: bool| {
                solve_node_lp(
                    &f.sp,
                    f.m,
                    f.n,
                    &f.c,
                    &f.l,
                    &f.u,
                    &f.b,
                    Some(&f.start),
                    false,
                    &opts,
                    retry,
                )
            };
            // #2212: the ENGINE now decides these from the inherited start (its
            // logical-basis dual stage, `DISCOPT_LP_LOGICAL_DUAL_RESCUE`, default ON):
            // one solve, and the kernel's slack retry never fires. The defect itself
            // (the engine without that stage ends `Numerical`) stays pinned by
            // `lp::simplex::dual::tests::logical_dual_rescue_decides_the_numerical_fixtures_2212`.
            let (before, solves_before, _, outcome_before) = run(false);
            assert_eq!((solves_before, outcome_before), (1, None));
            let (after, solves_after, _, outcome_after) = run(true);
            assert_eq!(
                solves_after, 1,
                "decided by the engine: the retry never fires"
            );
            assert_eq!(outcome_after, None);
            assert_eq!(before.status, after.status);
            match f.highs_obj {
                Some(obj) => {
                    assert_eq!(after.status, LpStatus::Optimal);
                    assert!(
                        (after.obj - obj).abs() <= 1e-6 * (1.0 + obj.abs()),
                        "obj {} vs HiGHS {obj}",
                        after.obj
                    );
                    let (cp, ri, vals) = f.sp.raw();
                    let safe = ns_safe_bound_csc(
                        &after.dual,
                        &f.c,
                        cp,
                        ri,
                        vals,
                        f.m,
                        f.n,
                        &f.b,
                        &f.l,
                        &f.u,
                    )
                    .expect("certifiable duals");
                    assert!(
                        safe <= obj + 1e-9 * (1.0 + obj.abs()),
                        "safe bound {safe} > {obj}"
                    );
                    assert!(
                        safe >= obj - 1e-6 * (1.0 + obj.abs()),
                        "safe bound {safe} loose"
                    );
                }
                None => assert_eq!(after.status, LpStatus::Infeasible),
            }
            // A start that already IS the slack basis is not retried.
            let (_, solves_cold, _, outcome_cold) = solve_node_lp(
                &f.sp,
                f.m,
                f.n,
                &f.c,
                &f.l,
                &f.u,
                &f.b,
                Some(&f.start),
                true,
                &opts,
                true,
            );
            assert_eq!((solves_cold, outcome_cold), (1, None));
            n_checked += 1;
        }
        assert_eq!(n_checked, 2, "both fixtures exercised");
    }

    /// #2202's slack-basis retry, made to fire. Since #2212 the engine decides the nous1
    /// fixtures above itself, and since #2968 no solver-level test reaches a node the
    /// retry decides, so this is the probe that the mechanism still runs and decides.
    ///
    /// `min x0 + x1` s.t. `x0 + x1 + s = 1`, `x, s >= 0`, `x <= 1`. The start with `x0`
    /// basic is not optimal (`s` prices out), so with no pivots allowed and the dual
    /// routes declining, the first solve ends undecided. The sign-matched slack basis is
    /// already optimal (`x = 0`, `s = 1`), so the retry decides it in no pivots.
    #[test]
    fn an_undecided_node_lp_is_decided_by_the_slack_retry_2202() {
        use crate::lp::basis::{AT_LOWER, BASIC};
        let (m, n) = (1usize, 3usize);
        let sp = SparseCols::from_dense(&[1.0, 1.0, 1.0], m, n);
        let (c, l, u, b) = ([1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1e20], [1.0]);
        let start = Basis {
            dse: None,
            col_status: vec![BASIC, AT_LOWER, AT_LOWER],
            basic_vars: vec![0],
        };
        let capped = SimplexOptions {
            max_iter: 0,
            ..SimplexOptions::default()
        };
        ROUTES_DECLINE.with(|f| f.set(true));
        let run = |opts: &SimplexOptions, retry: bool| {
            solve_node_lp(&sp, m, n, &c, &l, &u, &b, Some(&start), false, opts, retry)
        };
        let (first, solves_off, _, outcome_off) = run(&capped, false);
        let (sol, solves_on, pivots_on, outcome_on) = run(&capped, true);
        // A start that already IS the slack basis is not retried.
        let slack = cold_dual_start_basis(&c, &l, &u, m, n).expect("dual-feasible slack basis");
        let (_, solves_slack, _, outcome_slack) =
            solve_node_lp(&sp, m, n, &c, &l, &u, &b, Some(&slack), true, &capped, true);
        // With pivots allowed, the first solve decides and the retry does not fire.
        let (free, solves_free, _, outcome_free) = run(&SimplexOptions::default(), true);
        ROUTES_DECLINE.with(|f| f.set(false));
        let mut checks = 0usize;
        assert!(
            matches!(first.status, LpStatus::IterLimit | LpStatus::Numerical),
            "premise gone: the capped first solve ended {:?}",
            first.status
        );
        checks += 1;
        assert_eq!((solves_off, outcome_off), (1, None));
        checks += 1;
        assert_eq!(
            (solves_on, outcome_on),
            (2, Some(true)),
            "the retry fired and decided"
        );
        checks += 1;
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(sol.obj.abs() <= 1e-12, "obj {}", sol.obj);
        assert_eq!(pivots_on, first.iters, "the slack basis needed no pivot");
        checks += 1;
        let bound = node_safe_bound(&sol, &sp, m, n, &c, &l, &u, &b);
        assert!(bound.is_finite() && bound <= 1e-12, "safe bound {bound}");
        checks += 1;
        assert_eq!((solves_slack, outcome_slack), (1, None));
        checks += 1;
        assert_eq!(
            (free.status, solves_free, outcome_free),
            (LpStatus::Optimal, 1, None)
        );
        checks += 1;
        assert_eq!(checks, 7);
    }

    /// The pole chain `r = 1/(0.1 + x0 + x1)`, `w = x2 * (1e-3 * r)`, with `r` and `w`
    /// on the `1e20` sentinel at the root (`DISCOPT_KERNEL_POLE_AUX`). Columns:
    /// x0, x1 in [-1, 1], x2 in [0.5, 2], r = 3, w = 4.
    fn pole_chain_spec() -> SpatialKernelSpec {
        SpatialKernelSpec {
            n_cols: 5,
            n_orig: 3,
            c: vec![0.0, 0.0, 0.0, 0.0, 1.0],
            integrality: vec![false; 5],
            global_lo: vec![-1.0, -1.0, 0.5, -1e20, -1e20],
            global_hi: vec![1.0, 1.0, 2.0, 1e20, 1e20],
            fixed_rows: vec![],
            terms: vec![],
            blf_terms: vec![BlfTerm {
                a_cols: vec![2],
                a_coeffs: vec![1.0],
                a_const: 0.0,
                b_cols: vec![3],
                b_coeffs: vec![1e-3],
                b_const: 0.0,
                w: 4,
                square: false,
                form_ranges: [crate::bnb::mccormick_patch::NO_FORM_RANGE; 2],
                clip_by_aux: false,
            }],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![UniTerm {
                cols: vec![0, 1],
                coeffs: vec![1.0, 1.0],
                cst: 0.1,
                w: 3,
                atom: mc::Univariate::Pow(-1.0),
                branch_through: false,
            }],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    /// A sentinel bound scaled by a small coefficient (`1e-3 * r`, `r <= 1e20`) reads
    /// as a finite 1e17 endpoint; a McCormick row built on it would cut every point
    /// with `|r| > 1e20`. Over the open box the product's rows are skipped.
    #[test]
    fn sentinel_factor_builds_no_mccormick_row() {
        let spec = pole_chain_spec();
        let lp = assemble_node_lp(&spec, &spec.global_lo, &spec.global_hi);
        let (rows_w, _) = lp.sp.col(4);
        assert!(
            rows_w.is_empty(),
            "a row on w was built from the sentinel: {rows_w:?}"
        );
        // r's base holds the pole: no envelope row and an open bound either.
        let (rows_r, _) = lp.sp.col(3);
        assert!(rows_r.is_empty());
        assert!(lp.l[3] <= -1e20 && lp.u[3] >= 1e20);
    }

    /// `1e20` is no bound, and `1e-6 * 1e20` no activity: a cap of 1e14 on the slack of
    /// `1e-6 x <= 3` cuts off every `x < -1e20`, which the box holds.
    #[test]
    fn a_row_over_an_open_column_leaves_its_slack_open() {
        let spec = SpatialKernelSpec {
            n_cols: 1,
            n_orig: 1,
            c: vec![1.0],
            integrality: vec![false],
            global_lo: vec![-1e20],
            global_hi: vec![5.0],
            blf_terms: vec![],
            uni_terms: vec![],
            ..pole_chain_spec()
        };
        let row = |v: f64| FixedRow {
            cols: vec![0],
            coeffs: vec![v],
            rhs: 3.0,
        };
        let cap = |v: f64, lo: f64, hi: f64| {
            assemble_node_lp_with_cuts(&spec, &[lo], &[hi], &[row(v)]).u[1]
        };
        assert_eq!(cap(1e-6, -1e20, 5.0), 1e20);
        assert_eq!(cap(-1e-6, -5.0, 1e20), 1e20);
        // A side that is one still caps it, or no node would have a bound.
        assert!((cap(1e-6, -1e6, 5.0) - 4.0).abs() < 1e-9);
    }

    /// `r = exp(t)` with `t >= 60` is above the sentinel, and the column's open upper end
    /// is the sentinel: neither the propagation nor the node LP may read that as empty,
    /// or as a column fixed at 1e20.
    #[test]
    fn an_atom_past_the_sentinel_does_not_empty_the_box() {
        for (coeff, atom) in [(100.0, mc::Univariate::Exp), (1e30, mc::Univariate::Abs)] {
            let mut spec = pole_chain_spec();
            (spec.uni_terms[0].atom, spec.uni_terms[0].coeffs) = (atom, vec![coeff; 2]);
            let (mut lo, mut hi) = (spec.global_lo.clone(), spec.global_hi.clone());
            (lo[0], lo[1], hi[1]) = (0.3, 0.3, 1e20);
            let live = crate::bnb::spatial_propagate::propagate_spec_fixpoint(
                &spec, &mut lo, &mut hi, None, 5,
            );
            assert!(live);
            assert!(lo.iter().zip(&hi).all(|(l, u)| l <= u), "{lo:?} {hi:?}");
            assert!(lo[3] >= 1e19 && lo[3] < hi[3], "{lo:?} {hi:?}");
            let lp = assemble_node_lp(&spec, &lo, &hi);
            assert!((0..5).all(|j| lp.l[j] <= lp.u[j]), "{:?} {:?}", lp.l, lp.u);
            assert!(lp.l[3] < lp.u[3], "{:?} {:?}", lp.l, lp.u);
        }
    }

    /// Soundness on sub-boxes with and without the pole: after the node's
    /// propagation, every node-LP row and column bound holds at true points
    /// (`r = 1/t`, `w = x2 * 1e-3 * r`), including points next to the pole.
    #[test]
    fn pole_chain_rows_hold_at_true_points_on_every_sub_box() {
        let spec = pole_chain_spec();
        let mut seed: u64 = 0x2422_2421;
        let mut rnd = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let (mut n_checks, mut n_pole_boxes, mut n_clear_boxes) = (0usize, 0usize, 0usize);
        for _ in 0..400 {
            let mut lo = spec.global_lo.clone();
            let mut hi = spec.global_hi.clone();
            for j in 0..3 {
                let (a, b) = (spec.global_lo[j], spec.global_hi[j]);
                let (p, q) = (a + (b - a) * rnd(), a + (b - a) * rnd());
                lo[j] = p.min(q);
                hi[j] = p.max(q).max(p.min(q) + 1e-6);
            }
            if !crate::bnb::spatial_propagate::propagate_spec_fixpoint(
                &spec, &mut lo, &mut hi, None, 20,
            ) {
                continue;
            }
            let (t_lo, t_hi) = (0.1 + lo[0] + lo[1], 0.1 + hi[0] + hi[1]);
            if t_lo <= 0.0 && 0.0 <= t_hi {
                n_pole_boxes += 1;
            } else {
                n_clear_boxes += 1;
            }
            let lp = assemble_node_lp(&spec, &lo, &hi);
            for k in 0..60 {
                let mut x = vec![0.0; 5];
                for j in 0..3 {
                    x[j] = lo[j] + (hi[j] - lo[j]) * rnd();
                }
                // Every few points, step next to the pole when the box holds it.
                if k % 5 == 0 && t_lo <= 0.0 && 0.0 <= t_hi {
                    x[1] = (-0.1 - x[0] + 1e-9 * (rnd() - 0.5)).clamp(lo[1], hi[1]);
                }
                let t = 0.1 + x[0] + x[1];
                if t.abs() < 1e-14 {
                    continue;
                }
                x[3] = 1.0 / t;
                x[4] = x[2] * 1e-3 * x[3];
                for j in 0..5 {
                    let tol = 1e-9 * (1.0 + x[j].abs());
                    assert!(
                        lp.l[j] - tol <= x[j] && x[j] <= lp.u[j] + tol,
                        "column {j} bound [{}, {}] excludes the true value {}",
                        lp.l[j],
                        lp.u[j],
                        x[j]
                    );
                }
                let mut act = vec![0.0; lp.m];
                let mut mag = vec![0.0; lp.m];
                for j in 0..5 {
                    let (rows, vals) = lp.sp.col(j);
                    for (&r, &v) in rows.iter().zip(vals.iter()) {
                        act[r] += v * x[j];
                        mag[r] += (v * x[j]).abs();
                    }
                }
                for r in 0..lp.m {
                    let tol = 1e-9 * (1.0 + lp.b[r].abs() + mag[r]);
                    assert!(
                        act[r] <= lp.b[r] + tol,
                        "row {r} cuts a true point: {} > {} at {x:?}, box {lo:?}..{hi:?}",
                        act[r],
                        lp.b[r]
                    );
                }
                n_checks += 1;
            }
        }
        assert!(n_checks > 1000, "only {n_checks} checks ran");
        assert!(
            n_pole_boxes > 20 && n_clear_boxes > 20,
            "{n_pole_boxes} / {n_clear_boxes}"
        );
    }

    /// #2421 `NormTerm`: on random sub-boxes (2-D and 5-D forms, so both the corner
    /// and the `+-e_i` direction sets run), every row holds at every true point
    /// `(x, ||u(x)||)` in the box, and the aux enclosure contains `||u(x)||`.
    #[test]
    fn norm_rows_and_bounds_contain_every_true_point() {
        let mut seed: u64 = 0x2421_0a0a;
        let mut r = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mut checked = 0usize;
        for &d in &[2usize, 5] {
            let n_x = 4usize;
            let w = n_x;
            let forms: Vec<(Vec<usize>, Vec<f64>, f64)> = (0..d)
                .map(|i| {
                    let cols = vec![i % n_x, (i + 1) % n_x];
                    let coeffs = vec![1.0 - 2.0 * (i as f64 % 2.0), 0.5 + i as f64];
                    (cols, coeffs, -0.3 * i as f64)
                })
                .collect();
            let t = NormTerm { w, forms };
            for _ in 0..200 {
                let mut lo = vec![0.0; n_x + 1];
                let mut hi = vec![0.0; n_x + 1];
                for j in 0..n_x {
                    let a = -50.0 + 100.0 * r();
                    let b = a + 1e-3 + 20.0 * r();
                    lo[j] = a;
                    hi[j] = b;
                }
                lo[w] = 0.0;
                hi[w] = 1e9;
                let mut rows = Vec::new();
                t.push_rows(&lo, &hi, &mut rows);
                assert_eq!(rows.len(), t.n_rows());
                let (alo, ahi) = t.aux_bounds(&lo, &hi);
                for _ in 0..50 {
                    let mut x = vec![0.0; n_x + 1];
                    for j in 0..n_x {
                        x[j] = lo[j] + (hi[j] - lo[j]) * r();
                    }
                    x[w] = t.true_value(&x).unwrap();
                    assert!(alo <= x[w] && x[w] <= ahi, "aux {alo} {} {ahi}", x[w]);
                    for (cols, coeffs, rhs) in &rows {
                        let act: f64 = cols.iter().zip(coeffs).map(|(&j, &c)| c * x[j]).sum();
                        assert!(act <= *rhs, "row cuts a true point: {act} > {rhs}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 100_000, "checked {checked}");
    }

    // ---- #2472: operand ranges from fixed rows (`attach_form_row_ranges`) ----

    fn row(cols: &[usize], coeffs: &[f64], rhs: f64) -> FixedRow {
        FixedRow {
            cols: cols.to_vec(),
            coeffs: coeffs.to_vec(),
            rhs,
        }
    }

    /// `w = (x0 - x1)^2 >= 1` with the ordering row `x0 - x1 <= 0`, minimise
    /// `x1 - x0` (the 1-D core of `kall_congruentcircles_c41`): optimum 1 on [0,3]^2.
    fn ordered_square_spec() -> SpatialKernelSpec {
        SpatialKernelSpec {
            n_cols: 3,
            n_orig: 2,
            c: vec![-1.0, 1.0, 0.0],
            integrality: vec![false; 3],
            global_lo: vec![0.0, 0.0, 0.0],
            global_hi: vec![3.0, 3.0, 9.0],
            fixed_rows: vec![row(&[0, 1], &[1.0, -1.0], 0.0), row(&[2], &[-1.0], -1.0)],
            terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![BlfTerm {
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
            }],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    #[test]
    fn form_row_ranges_match_scaled_and_signed_rows_2472() {
        let mut spec = ordered_square_spec();
        // A scaled copy, a sign-flipped one, one that is not proportional, one on
        // other columns: only the proportional rows on the form's columns count.
        spec.fixed_rows.push(row(&[1, 0], &[-2.0, 2.0], 4.0)); // 2(x0 - x1) <= 4
        spec.fixed_rows.push(row(&[0, 1], &[-1.0, 1.0], 3.0)); // x1 - x0 <= 3
        spec.fixed_rows.push(row(&[0, 1], &[1.0, -2.0], -5.0)); // not a multiple
        spec.fixed_rows.push(row(&[0, 2], &[1.0, -1.0], -7.0)); // other columns
        assert_eq!(attach_form_row_ranges(&mut spec), 1);
        let [(lo, hi), _] = spec.blf_terms[0].form_ranges;
        // hi = min(0, 2) widened by 1e-9 plus the row tolerance (#2826); lo = -3 widened.
        let tol = 1e-8 + crate::bnb::spatial_propagate::propagation_tol();
        assert!(hi >= 0.0 && hi <= tol, "hi {hi}");
        assert!(lo <= -3.0 && lo >= -3.0 - 3.0 * tol, "lo {lo}");
        assert!(spec.blf_terms[0].clip_by_aux);
    }

    #[test]
    fn form_row_ranges_leave_unmatched_terms_alone_2472() {
        let mut spec = ordered_square_spec();
        spec.fixed_rows.remove(0);
        assert_eq!(attach_form_row_ranges(&mut spec), 0);
        assert_eq!(
            spec.blf_terms[0].form_ranges,
            [crate::bnb::mccormick_patch::NO_FORM_RANGE; 2]
        );
    }

    /// #2942: an operand that is also the argument of an atom starts at 0 exactly, where the
    /// domain does; one with another constant is another form.
    #[test]
    fn an_operand_has_the_domain_of_its_atom_2942() {
        let mut spec = ordered_square_spec();
        spec.fixed_rows.clear();
        spec.blf_terms[0].square = false;
        spec.blf_terms[0].b_const = 1.0;
        spec.uni_terms.push(UniTerm {
            cols: vec![1, 0],
            coeffs: vec![-1.0, 1.0],
            cst: 0.0,
            w: 2,
            atom: mc::Univariate::Log,
            branch_through: false,
        });
        assert_eq!(attach_form_row_ranges(&mut spec), 1);
        assert_eq!(
            spec.blf_terms[0].form_ranges,
            [(0.0, f64::INFINITY), mc::NO_FORM_RANGE]
        );
    }

    /// #2942 feasible-point sampling: on boxes that reach past the edge of the domain, the
    /// range and the rows of `w = f(x0 + x1 + 4)` hold at every point of the box that has a
    /// value. The range is that of the valid part, so that it shrinks with the box; the
    /// term said nothing there before.
    #[test]
    fn atoms_past_the_edge_of_their_domain_keep_their_points_2942() {
        use crate::bnb::elementary::Elementary::{Asin, Log1p};
        use mc::Univariate as U;
        let (mut checked, mut rows_seen, mut ends) = (0usize, 0usize, 0usize);
        for (atom, edge) in [
            (U::Log, 0.0),
            (U::Log2, 0.0),
            (U::Log10, 0.0),
            (U::Sqrt, 0.0),
            (U::XLogX, 0.0),
            (U::Pow(1.5), 0.0),
            (U::Pow(0.3), 0.0),
            (U::Pow(-0.5), 0.0),
            (U::Elementary(Log1p), -1.0),
            (U::Elementary(Asin), -1.0),
        ] {
            let t = UniTerm {
                cols: vec![0, 1],
                coeffs: vec![1.0, 1.0],
                cst: 4.0 + edge,
                w: 2,
                atom,
                branch_through: false,
            };
            for half in [1.0, 1e-3, 1e-7] {
                // A square around a point of the line `x0 + x1 + 4 = 0`.
                let (lo, hi) = ([-1.0 - half, -3.0 - half], [-1.0 + half, -3.0 + half]);
                let (t_lo, t_hi) = t.t_interval(&lo, &hi);
                assert!(t_lo == edge && t_hi > edge);
                let (w_lo, w_hi) = mc::univariate_t_aux_bounds(t_lo, t_hi, atom);
                ends += usize::from(w_lo.is_finite()) + usize::from(w_hi.is_finite());
                let mut rows = Vec::new();
                let (cols, coeffs) = (&t.cols, &t.coeffs);
                mc::univariate_form_rows(cols, coeffs, t.cst, 2, t_lo, t_hi, atom, &mut rows);
                rows_seen += rows.len();
                for k in 0..=60 {
                    for l in 0..=60 {
                        let at = |j: usize, n: i32| lo[j] + (hi[j] - lo[j]) * f64::from(n) / 60.0;
                        let (x0, x1) = (at(0, k), at(1, l));
                        let arg = t.arg(&[x0, x1]);
                        let w = atom.f(arg);
                        if arg < edge || !w.is_finite() {
                            continue;
                        }
                        assert!(w_lo <= w && w <= w_hi, "{atom:?}: {w} not in the range");
                        for (rc, rv, rhs) in &rows {
                            let x = [x0, x1, w];
                            let sum: f64 = rc.iter().zip(rv).map(|(&c, &v)| v * x[c]).sum();
                            assert!(sum <= *rhs + 1e-9, "{atom:?} {half}: cut by {}", sum - rhs);
                        }
                        checked += 1;
                    }
                }
            }
        }
        // Logarithms and the negative power are open at one end.
        assert_eq!(ends, 3 * (5 * 2 + 5));
        assert!(checked > 50_000 && rows_seen >= 40, "{checked} {rows_seen}");
        // Clear of the domain altogether, nothing changes.
        let t = UniTerm {
            cols: vec![0],
            coeffs: vec![1.0],
            cst: 0.0,
            w: 1,
            atom: U::Log,
            branch_through: false,
        };
        assert_eq!(t.t_interval(&[-3.0], &[-2.0]), (-3.0, -2.0));
        assert_eq!(t.t_interval(&[1.0], &[2.0]), (1.0, 2.0));
    }

    #[test]
    fn square_root_range_contains_every_root_2472() {
        let (lo, hi) = square_root_range((-3.0, 0.0), 1.0, 9.0);
        assert!(lo <= -3.0 && hi >= -1.0 && hi < -0.999_999);
        let (lo, hi) = square_root_range((0.5, 3.0), 2.0, 4.0);
        assert!(lo <= 2f64.sqrt() && lo > 1.414 && hi >= 2.0);
        // A straddling enclosure keeps no lower root.
        let (lo, hi) = square_root_range((-1.0, 1.0), 0.25, 1.0);
        assert!(lo <= -1.0 && hi >= 1.0);
        // Open aux bounds leave it open.
        assert_eq!(
            square_root_range((-1.0, 0.0), f64::NEG_INFINITY, f64::INFINITY),
            crate::bnb::mccormick_patch::NO_FORM_RANGE
        );
        // Every point of a dense grid with t in range and t^2 in [w_lo, w_hi] is kept.
        for k in 0..=4000 {
            let t = -3.0 + 6.0 * k as f64 / 4000.0;
            let w = t * t;
            for &(wl, wh) in &[(1.0, 9.0), (0.0, 4.0), (2.25, 2.25), (w, w)] {
                if w < wl || w > wh {
                    continue;
                }
                let enc = if t <= 0.0 { (-3.0, 0.0) } else { (0.0, 3.0) };
                let (lo, hi) = square_root_range(enc, wl, wh);
                assert!(
                    lo <= t && t <= hi,
                    "t {t} cut by [{lo}, {hi}] (w in [{wl}, {wh}])"
                );
            }
        }
    }

    /// Row activities of `x` (structural columns) against the assembled `b`.
    fn max_row_violation(lp: &AssembledLp, x: &[f64]) -> f64 {
        let mut act = vec![0.0; lp.m];
        for (j, &xj) in x.iter().enumerate() {
            let (rows, vals) = lp.sp.col(j);
            for (&i, &v) in rows.iter().zip(vals) {
                act[i] += v * xj;
            }
        }
        act.iter()
            .zip(&lp.b)
            .map(|(a, b)| a - b)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Differential bound test on fixed boxes, plus feasible-point sampling: with
    /// the ranges attached the node bound is never below the old one and never above
    /// the box's true optimum, and no feasible point violates an assembled row.
    #[test]
    fn form_row_range_bound_is_tighter_and_valid_on_fixed_boxes_2472() {
        let base = ordered_square_spec();
        let mut on = ordered_square_spec();
        attach_form_row_ranges(&mut on);
        let opts = SimplexOptions::default();
        let grid: [f64; 7] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        let (mut n_boxes, mut n_tighter, mut n_points) = (0usize, 0usize, 0usize);
        for (i0, &a0) in grid.iter().enumerate() {
            for &b0 in &grid[i0 + 1..] {
                for (i1, &a1) in grid.iter().enumerate() {
                    for &b1 in &grid[i1 + 1..] {
                        // True optimum of min x1 - x0 s.t. x1 - x0 >= 1 on the box.
                        if b1 - a0 < 1.0 {
                            continue; // infeasible box
                        }
                        let truth = (a1 - b0).max(1.0);
                        // The aux box as propagation leaves it (w >= 1 from the row).
                        let t_hi = b0 - a1;
                        let t_lo = a0 - b1;
                        let w_hi = t_lo.abs().max(t_hi.abs()).powi(2);
                        let lo = vec![a0, a1, 1.0];
                        let hi = vec![b0, b1, w_hi];
                        let old = solve_spatial_node(&base, &lo, &hi, false, &opts);
                        let new = solve_spatial_node(&on, &lo, &hi, false, &opts);
                        assert_eq!(new.status, LpStatus::Optimal, "box {lo:?} {hi:?}");
                        assert!(
                            new.bound >= old.bound - 1e-7,
                            "looser: {} < {} on {lo:?} {hi:?}",
                            new.bound,
                            old.bound
                        );
                        assert!(
                            new.bound <= truth + 1e-7,
                            "past the optimum: {} > {truth}",
                            new.bound
                        );
                        n_boxes += 1;
                        n_tighter += usize::from(new.bound > old.bound + 1e-6);
                        let lp = assemble_node_lp(&on, &lo, &hi);
                        for p in 0..=20 {
                            for q in 0..=20 {
                                let x0 = a0 + (b0 - a0) * p as f64 / 20.0;
                                let x1 = a1 + (b1 - a1) * q as f64 / 20.0;
                                if x1 - x0 < 1.0 {
                                    continue;
                                }
                                let x = [x0, x1, (x0 - x1) * (x0 - x1)];
                                let v = max_row_violation(&lp, &x);
                                assert!(v <= 1e-7, "feasible {x:?} cut by {v} on {lo:?} {hi:?}");
                                n_points += 1;
                            }
                        }
                    }
                }
            }
        }
        // §6: the probe fired, and the change bit somewhere.
        assert!(
            n_boxes > 50 && n_points > 1000,
            "{n_boxes} boxes, {n_points} points"
        );
        assert!(n_tighter > 0, "no box got a tighter bound");
        // The root box: the old bound is 0, the new one is the optimum 1.
        let (lo, hi) = (vec![0.0, 0.0, 1.0], vec![3.0, 3.0, 9.0]);
        let old = solve_spatial_node(&base, &lo, &hi, false, &opts).bound;
        let new = solve_spatial_node(&on, &lo, &hi, false, &opts).bound;
        assert!(
            old < 0.5 && (new - 1.0).abs() < 1e-6,
            "root bound {old} -> {new}"
        );
    }
}
