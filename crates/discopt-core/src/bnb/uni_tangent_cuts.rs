//! Tangent cuts for univariate atoms at the node LP point
//! (`DISCOPT_KERNEL_UNI_TANGENT_CUTS`).
//!
//! The kernel relaxes each univariate atom `w = f(t)`, `t = a . x + c`, with a
//! secant and three tangents (at the ends and the middle of the node's `t` box),
//! regenerated per box. Between those tangents the convex side is loose: the LP
//! may put `w` up to the gap between the tangent polygon and `f` below the curve
//! (convex `f`) or above it (concave `f`). When `f` has one curvature on the node
//! box, the tangent at any `t0` in the box is a valid inequality there:
//!
//! ```text
//! convex:   w >= f(t0) + f'(t0) (t - t0)
//! concave:  w <= f(t0) + f'(t0) (t - t0)
//! ```
//!
//! because every feasible point has `w = f(t)`. The separator takes `t0` at the
//! LP point's `t` (clipped into the box), which is the deepest tangent cut at that
//! point, and adds it when the LP point violates it. A cut is valid on the node box
//! and so on every sub-box: the tree hands it to children only.
//!
//! Soundness (CLAUDE.md section 1):
//! 1. **Curvature is the kernel's own verdict over the node box**
//!    ([`Univariate::curvature`], the one the envelope rows use). No verdict, no
//!    cut.
//! 2. **Rounding goes outward.** `f`, `f'` and the expanded row are computed in
//!    floating point; the right side is relaxed by `1e-9 * (1 + M)`, `M` the row's
//!    absolute magnitude over the node box, far above the few ulps a libm call and
//!    the expansion can lose.
//! 3. **Only finite boxes.** A form over a column with an infinite (sentinel) bound
//!    is skipped: the slack needs a finite bound on every column.
//!
//! Abs atoms are skipped: their two tangents `w >= +-t` are already fixed rows.

use crate::bnb::mccormick_patch::{affine_form_interval, py_finite, Curv, Univariate};
use crate::bnb::spatial_kernel::{EnvTerm, FixedRow, SpatialKernelSpec};

/// The kernel's infinite-bound sentinel.
const INF_SENTINEL: f64 = 1e20;

/// Relative outward slack on a tangent cut's right side.
const REL_SLACK: f64 = 1e-9;

/// One univariate relation `w = atom(cst + coeffs . x[cols])`.
#[derive(Clone, Debug)]
pub struct UniAtom {
    /// Columns of the argument form.
    pub cols: Vec<usize>,
    /// Coefficients aligned with `cols`.
    pub coeffs: Vec<f64>,
    /// Constant of the argument form.
    pub cst: f64,
    /// Output column.
    pub w: usize,
    /// The atom.
    pub atom: Univariate,
}

/// Every univariate relation of the spec the separator can cut: the `uni_terms`
/// and the single-column envelope terms (`Monomial`, `AffineSquare`, `Sqrt`,
/// `AffinePow`). Abs atoms are left out (see the module docs).
pub fn collect_uni_atoms(spec: &SpatialKernelSpec) -> Vec<UniAtom> {
    let mut out = Vec::new();
    for t in &spec.uni_terms {
        if matches!(t.atom, Univariate::Abs) {
            continue;
        }
        out.push(UniAtom {
            cols: t.cols.clone(),
            coeffs: t.coeffs.clone(),
            cst: t.cst,
            w: t.w,
            atom: t.atom,
        });
    }
    for t in &spec.terms {
        let one = |x: usize, coeff: f64, cst: f64, w: usize, atom: Univariate| UniAtom {
            cols: vec![x],
            coeffs: vec![coeff],
            cst,
            w,
            atom,
        };
        match *t {
            EnvTerm::Monomial { i, s, p, .. } => {
                out.push(one(i, 1.0, 0.0, s, Univariate::Pow(p as f64)))
            }
            EnvTerm::AffineSquare { j, w, coeff, cst } => {
                out.push(one(j, coeff, cst, w, Univariate::Pow(2.0)))
            }
            EnvTerm::Sqrt { x, w, coeff, cst } => out.push(one(x, coeff, cst, w, Univariate::Sqrt)),
            EnvTerm::AffinePow {
                x,
                w,
                coeff,
                cst,
                p,
            } => out.push(one(x, coeff, cst, w, Univariate::Pow(p))),
            EnvTerm::Bilinear { .. } | EnvTerm::AffineAbs { .. } => {}
        }
    }
    out
}

impl UniAtom {
    fn arg(&self, x: &[f64]) -> f64 {
        self.cst
            + self
                .cols
                .iter()
                .zip(&self.coeffs)
                .map(|(&c, &a)| a * x[c])
                .sum::<f64>()
    }

    /// The tangent cut at the LP point `x` over the node box `[lo, hi]`, with its
    /// violation at `x`; `None` when the point does not violate it by more than
    /// `tol * (1 + |f|)` or no sound cut exists.
    pub fn separate(&self, x: &[f64], lo: &[f64], hi: &[f64], tol: f64) -> Option<(FixedRow, f64)> {
        let fin = |v: f64| v.is_finite() && v.abs() < INF_SENTINEL;
        if !self.cols.iter().all(|&j| fin(lo[j]) && fin(hi[j])) {
            return None;
        }
        let (t_lo, t_hi) = affine_form_interval(&self.cols, &self.coeffs, self.cst, lo, hi);
        if !(py_finite(t_lo) && py_finite(t_hi)) || t_lo > t_hi {
            return None;
        }
        let s = match self.atom.curvature(t_lo, t_hi)? {
            Curv::Convex => 1.0,
            Curv::Concave => -1.0,
        };
        let tx = self.arg(x);
        if !tx.is_finite() {
            return None;
        }
        let t0 = tx.clamp(t_lo, t_hi);
        let g = self.atom.f(t0);
        let gp = self.atom.fp(t0);
        if !(py_finite(g) && py_finite(gp)) {
            return None;
        }
        // Violation at x: s * (tangent(tx) - w) > 0.
        let viol = s * (g + gp * (tx - t0) - x[self.w]);
        // Not `>` also when `viol` is NaN: no cut.
        if viol.partial_cmp(&(tol * (1.0 + g.abs()))) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        // s*gp*t - s*w <= s*(gp*t0 - g), t = cst + a.x.
        let mut cols = Vec::with_capacity(self.cols.len() + 1);
        let mut coeffs = Vec::with_capacity(self.cols.len() + 1);
        let mut mag = g.abs() + (gp * t0).abs() + (gp * self.cst).abs();
        for (&j, &a) in self.cols.iter().zip(&self.coeffs) {
            let c = s * gp * a;
            mag += c.abs() * lo[j].abs().max(hi[j].abs());
            match cols.iter().position(|&k| k == j) {
                Some(p) => coeffs[p] += c,
                None => {
                    cols.push(j);
                    coeffs.push(c);
                }
            }
        }
        let rhs0 = s * (gp * t0 - g) - s * gp * self.cst;
        mag += rhs0.abs();
        match cols.iter().position(|&k| k == self.w) {
            Some(p) => coeffs[p] -= s,
            None => {
                cols.push(self.w);
                coeffs.push(-s);
            }
        }
        let rhs = rhs0 + REL_SLACK * (1.0 + mag);
        if !(py_finite(rhs) && coeffs.iter().all(|&c| py_finite(c))) {
            return None;
        }
        let act: f64 = cols.iter().zip(&coeffs).map(|(&j, &c)| c * x[j]).sum();
        let v = act - rhs;
        (v > 0.0).then_some((FixedRow { cols, coeffs, rhs }, viol))
    }
}

/// The violated tangent cuts of `atoms` at `x` over `[lo, hi]`.
pub fn separate_uni(
    atoms: &[UniAtom],
    x: &[f64],
    lo: &[f64],
    hi: &[f64],
    tol: f64,
) -> Vec<(FixedRow, f64)> {
    atoms
        .iter()
        .filter_map(|a| a.separate(x, lo, hi, tol))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::elementary::Elementary::{LogNormCdf, NormCdf};
    use crate::signed_power::SignedPower;

    fn atom(atom: Univariate, coeff: f64, cst: f64) -> UniAtom {
        UniAtom {
            cols: vec![0],
            coeffs: vec![coeff],
            cst,
            w: 1,
            atom,
        }
    }

    /// Every emitted cut holds at sampled feasible points `(x, f(coeff*x+cst))` of
    /// the box, and is violated at the LP point it was separated from.
    #[test]
    fn tangent_cuts_are_valid_on_box_and_cut_the_point() {
        let signed = |p| Univariate::SignedPower(SignedPower::new(p).unwrap());
        let cases: Vec<(Univariate, f64, f64, f64, f64)> = vec![
            (Univariate::Exp, 1.0, 0.0, -2.0, 3.0),
            (Univariate::Expm1, 1.0, 0.0, -2.0, 3.0),
            (Univariate::Log, 2.0, 1.0, 0.1, 5.0),
            (Univariate::Sqrt, 1.0, 0.0, 0.0, 9.0),
            (Univariate::Pow(2.0), -1.5, 0.3, -4.0, 4.0),
            (Univariate::Pow(3.0), 1.0, 0.0, 0.5, 3.0),
            (Univariate::Pow(-1.0), 1.0, 0.0, 0.2, 4.0),
            (Univariate::Pow(0.5), 1.0, 0.0, 0.0, 4.0),
            (Univariate::Sin, 1.0, 0.0, 0.2, 2.9),
            (Univariate::Cos, 1.0, 0.0, 1.8, 4.5),
            (Univariate::Tanh, 1.0, 0.0, 0.0, 3.0),
            (Univariate::Erf, 1.0, 0.0, 0.0, 3.0),
            (Univariate::XLogX, 1.0, 0.0, 0.0, 3.0),
            (Univariate::ScaledExp(-2.0), 1.0, 0.0, -1.0, 2.0),
            (Univariate::Elementary(NormCdf), 1.0, 0.0, -6.0, 0.0),
            (Univariate::Elementary(LogNormCdf), 1.0, 0.0, -50.0, 5.0),
            (signed(1.852), 1.0, 0.0, -3.0, 0.0),
            (signed(0.4), 1.0, 0.0, 0.0, 3.0),
        ];
        let mut n_cuts = 0usize;
        let mut n_checks = 0usize;
        for (u, coeff, cst, xl, xh) in cases {
            let a = atom(u, coeff, cst);
            let lo = [xl, -1e6];
            let hi = [xh, 1e6];
            let s = match u.curvature(
                (coeff * xl + cst).min(coeff * xh + cst),
                (coeff * xl + cst).max(coeff * xh + cst),
            ) {
                Some(Curv::Convex) => 1.0,
                Some(Curv::Concave) => -1.0,
                None => panic!("case {u:?} has no curvature verdict"),
            };
            for k in 1..20 {
                let x0 = xl + (xh - xl) * (k as f64) / 20.0;
                let f0 = u.f(coeff * x0 + cst);
                // An LP point on the loose side of the curve.
                let w0 = f0 - s * (0.5 + 0.1 * f0.abs());
                let (row, viol) = a.separate(&[x0, w0], &lo, &hi, 1e-9).expect("cut");
                assert!(viol > 0.0);
                n_cuts += 1;
                for m in 0..=200 {
                    let x = xl + (xh - xl) * (m as f64) / 200.0;
                    let w = u.f(coeff * x + cst);
                    if !w.is_finite() {
                        continue;
                    }
                    let pt = [x, w];
                    let act: f64 = row
                        .cols
                        .iter()
                        .zip(&row.coeffs)
                        .map(|(&j, &c)| c * pt[j])
                        .sum();
                    assert!(
                        act <= row.rhs,
                        "{u:?}: cut at x0={x0} violated at x={x}: {act} > {}",
                        row.rhs
                    );
                    n_checks += 1;
                }
            }
        }
        assert!(
            n_cuts > 200 && n_checks > 40_000,
            "probe fired: {n_cuts} cuts, {n_checks} checks"
        );
    }

    /// No cut when the LP point is on the curve, or on the side the tangents bound
    /// already (above a convex curve).
    #[test]
    fn no_cut_on_curve_or_on_the_tight_side() {
        let a = atom(Univariate::Exp, 1.0, 0.0);
        let (lo, hi) = ([-1.0, -1e6], [2.0, 1e6]);
        assert!(a.separate(&[0.7, 0.7f64.exp()], &lo, &hi, 1e-9).is_none());
        assert!(a
            .separate(&[0.7, 0.7f64.exp() + 1.0], &lo, &hi, 1e-9)
            .is_none());
    }

    /// No verdict, no cut: an odd power over a box straddling 0, a column with an
    /// infinite bound, and a vertical tangent (`sqrt` at 0).
    #[test]
    fn declines_without_a_sound_cut() {
        let cube = atom(Univariate::Pow(3.0), 1.0, 0.0);
        assert!(cube
            .separate(&[0.5, -5.0], &[-1.0, -1e6], &[1.0, 1e6], 1e-9)
            .is_none());
        let e = atom(Univariate::Exp, 1.0, 0.0);
        assert!(e
            .separate(&[0.5, -5.0], &[-1e20, -1e6], &[1.0, 1e6], 1e-9)
            .is_none());
        let r = atom(Univariate::Sqrt, 1.0, 0.0);
        assert!(r
            .separate(&[0.0, 1.0], &[0.0, -1e6], &[4.0, 1e6], 1e-9)
            .is_none());
    }
}
