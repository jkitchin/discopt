//! Principal-minor cuts for lifted products (issue #2896, W4).
//!
//! The kernel relaxes `w = x_i x_j`, `s_i = x_i^2` and `s_j = x_j^2` separately, so
//! the LP may move `w` with `s_i` and `s_j` near zero. At every feasible point
//!
//! ```text
//! M = [[1, x_i, x_j], [x_i, s_i, w], [x_j, w, s_j]] = (1, x_i, x_j)(1, x_i, x_j)^T,
//! ```
//!
//! which is positive semidefinite, so `v^T M v >= 0` for every `v`: a row linear in the
//! LP columns. Where the LP point's `M` has a negative eigenvalue, its eigenvector is
//! such a `v` that the point violates. SCIP separates the 2x2 minor `s_i s_j >= w^2`
//! (its `minor` separator); the block here also carries the `(1, x)` border. This is an
//! independent implementation, written from the inequality, not from SCIP's source.
//!
//! **Validity (CLAUDE.md section 1).** The row holds for *every* `v`, so nothing rests on
//! the eigenvector being accurate, and it reads no bound, so it is global. Rounding is
//! removed rather than bounded: `v` is rounded to `f32` first, and the product of two
//! 24-bit significands, doubled or not, is exact in `f64`. The emitted coefficients are
//! therefore exactly those of `v^T M v`. That is why only unit-coefficient products
//! (`w = +-x_i x_j`) are registered.

use crate::bnb::spatial_kernel::{EnvTerm, FixedRow, SpatialKernelSpec};
use std::collections::{HashMap, HashSet};

/// Entries of `v` (scaled to largest magnitude 1) below this are set to 0, which keeps
/// every product far from `f64` underflow and the row's coefficient range modest.
const V_DROP: f64 = 1e-9;

/// One product whose two factors both have a lifted square.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinorBlock {
    /// First factor column.
    pub i: usize,
    /// Second factor column.
    pub j: usize,
    /// Column of `x_i^2`.
    pub sq_i: usize,
    /// Column of `x_j^2`.
    pub sq_j: usize,
    /// Column of the product.
    pub w: usize,
    /// Whether the column is `-x_i x_j` rather than `x_i x_j`.
    pub negated: bool,
}

/// Every [`MinorBlock`] of the spec, in the order of its product terms.
pub fn collect_minor_blocks(spec: &SpatialKernelSpec) -> Vec<MinorBlock> {
    let mut squares: HashMap<usize, usize> = HashMap::new();
    let mut products: Vec<(usize, usize, usize, bool)> = Vec::new();
    for t in &spec.terms {
        match *t {
            EnvTerm::Bilinear { i, j, w } if i == j => {
                squares.entry(i).or_insert(w);
            }
            EnvTerm::Bilinear { i, j, w } => products.push((i, j, w, false)),
            EnvTerm::Monomial { i, s, p: 2, .. } => {
                squares.entry(i).or_insert(s);
            }
            EnvTerm::AffineSquare { j, w, coeff, cst } if coeff.abs() == 1.0 && cst == 0.0 => {
                squares.entry(j).or_insert(w);
            }
            _ => {}
        }
    }
    for t in &spec.blf_terms {
        let (&[i], &[j]) = (&t.a_cols[..], &t.b_cols[..]) else {
            continue;
        };
        let c = t.a_coeffs[0] * t.b_coeffs[0];
        let unit = t.a_coeffs[0].abs() == 1.0 && t.b_coeffs[0].abs() == 1.0;
        if !unit || t.a_const != 0.0 || t.b_const != 0.0 {
            continue;
        }
        if i != j {
            products.push((i, j, t.w, c < 0.0));
        } else if c > 0.0 {
            squares.entry(i).or_insert(t.w);
        }
    }
    let mut seen = HashSet::new();
    products
        .into_iter()
        .filter_map(|(i, j, w, negated)| {
            let (sq_i, sq_j) = (*squares.get(&i)?, *squares.get(&j)?);
            seen.insert((i.min(j), i.max(j))).then_some(MinorBlock {
                i,
                j,
                sq_i,
                sq_j,
                w,
                negated,
            })
        })
        .collect()
}

/// Eigenvalues and (column) eigenvectors of a symmetric 3x3 matrix, by cyclic Jacobi
/// rotations. Accuracy only decides how useful a cut is, never whether it is valid.
fn eigh3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..16 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off <= 1e-15 * (a[0][0].abs() + a[1][1].abs() + a[2][2].abs()) {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
            let t = sign / (theta.abs() + theta.hypot(1.0));
            let c = 1.0 / t.hypot(1.0);
            let s = t * c;
            for row in a.iter_mut() {
                let (x, y) = (row[p], row[q]);
                row[p] = c * x - s * y;
                row[q] = s * x + c * y;
            }
            let (rp, rq) = (a[p], a[q]);
            for k in 0..3 {
                a[p][k] = c * rp[k] - s * rq[k];
                a[q][k] = s * rp[k] + c * rq[k];
            }
            for row in v.iter_mut() {
                let (x, y) = (row[p], row[q]);
                row[p] = c * x - s * y;
                row[q] = s * x + c * y;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

impl MinorBlock {
    /// The row `-v^T M v <= 0` for this `v`, or `None` when it has no column.
    fn row(&self, v: [f64; 3]) -> Option<FixedRow> {
        let top = v.iter().fold(0.0f64, |m, c| m.max(c.abs()));
        if !(top.is_finite() && top > 0.0) {
            return None;
        }
        // Rounded to f32: every product below is then exact.
        let [v0, v1, v2] = v.map(|c| {
            let r = c / top;
            if r.abs() < V_DROP {
                0.0
            } else {
                f64::from(r as f32)
            }
        });
        let w_sign = if self.negated { -1.0 } else { 1.0 };
        let entries = [
            (self.i, -2.0 * (v0 * v1)),
            (self.j, -2.0 * (v0 * v2)),
            (self.sq_i, -(v1 * v1)),
            (self.sq_j, -(v2 * v2)),
            (self.w, -2.0 * (v1 * v2) * w_sign),
        ];
        let (cols, coeffs): (Vec<usize>, Vec<f64>) =
            entries.into_iter().filter(|&(_, c)| c != 0.0).unzip();
        (!cols.is_empty()).then_some(FixedRow {
            cols,
            coeffs,
            rhs: v0 * v0,
        })
    }

    /// The cuts `x` violates (at most two: `M` has a positive diagonal entry), each
    /// with its violation measured on the diagonally scaled block.
    pub fn separate(&self, x: &[f64], tol: f64) -> Vec<(FixedRow, f64)> {
        let w = if self.negated { -x[self.w] } else { x[self.w] };
        let (xi, xj, si, sj) = (x[self.i], x[self.j], x[self.sq_i], x[self.sq_j]);
        if ![xi, xj, si, sj, w].iter().all(|c| c.is_finite()) {
            return Vec::new();
        }
        // Scaling to a unit diagonal makes the test independent of the units of x.
        let d = [1.0, si.max(1e-6).sqrt(), sj.max(1e-6).sqrt()];
        let m = [[1.0, xi, xj], [xi, si, w], [xj, w, sj]];
        let mut scaled = m;
        for (p, row) in scaled.iter_mut().enumerate() {
            for (q, e) in row.iter_mut().enumerate() {
                *e /= d[p] * d[q];
            }
        }
        let (vals, vecs) = eigh3(scaled);
        (0..3)
            .filter(|&k| vals[k] < -tol)
            .filter_map(|k| {
                let row = self.row([vecs[0][k] / d[0], vecs[1][k] / d[1], vecs[2][k] / d[2]])?;
                let lhs: f64 = row
                    .cols
                    .iter()
                    .zip(&row.coeffs)
                    .map(|(&c, a)| a * x[c])
                    .sum();
                (lhs > row.rhs).then_some((row, -vals[k]))
            })
            .collect()
    }
}

/// The cuts of every block violated at `x`, most violated first, at most `max_cuts`.
pub fn separate_minors(
    blocks: &[MinorBlock],
    x: &[f64],
    tol: f64,
    max_cuts: usize,
) -> Vec<FixedRow> {
    let mut cuts: Vec<(FixedRow, f64)> = blocks.iter().flat_map(|b| b.separate(x, tol)).collect();
    cuts.sort_by(|a, b| b.1.total_cmp(&a.1));
    cuts.truncate(max_cuts);
    cuts.into_iter().map(|(r, _)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(negated: bool) -> MinorBlock {
        MinorBlock {
            i: 0,
            j: 1,
            sq_i: 2,
            sq_j: 3,
            w: 4,
            negated,
        }
    }

    /// A deterministic stream in `[-1, 1)` (no RNG dependency).
    fn stream(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    #[test]
    fn eigh3_reconstructs_the_matrix() {
        let mut r = stream(3);
        for _ in 0..200 {
            let (a, b, c, d, e, f) = (r(), r(), r(), r(), r(), r());
            let m = [[a, b, c], [b, d, e], [c, e, f]];
            let (vals, vecs) = eigh3(m);
            for p in 0..3 {
                for q in 0..3 {
                    let got: f64 = (0..3).map(|k| vecs[p][k] * vals[k] * vecs[q][k]).sum();
                    assert!((got - m[p][q]).abs() < 1e-12, "{m:?}");
                }
            }
        }
    }

    /// Every cut separated at a random (infeasible) LP point holds at true points of
    /// every magnitude, up to the rounding of evaluating the row itself.
    #[test]
    fn cuts_hold_at_every_true_point() {
        let mut r = stream(7);
        let (mut n_cuts, mut checked) = (0usize, 0usize);
        for t in 0..400 {
            let b = block(t % 2 == 1);
            let scale = 10f64.powi((t % 9) - 4);
            let lp = [
                scale * r(),
                scale * r(),
                scale * scale * r().abs(),
                scale * scale * r().abs(),
                scale * scale * r(),
            ];
            for (row, viol) in b.separate(&lp, 1e-6) {
                n_cuts += 1;
                assert!(viol > 1e-6);
                for e in -6..7 {
                    let (x, y) = (10f64.powi(e) * r(), 10f64.powi(e) * r());
                    let w = if b.negated { -x * y } else { x * y };
                    let p = [x, y, x * x, y * y, w];
                    let terms = row.cols.iter().zip(&row.coeffs).map(|(&c, a)| a * p[c]);
                    let mag: f64 = row.rhs + terms.clone().map(f64::abs).sum::<f64>();
                    assert!(terms.sum::<f64>() <= row.rhs + 8.0 * f64::EPSILON * mag);
                    checked += 1;
                }
            }
        }
        assert!(
            n_cuts > 100 && checked > 1000,
            "{n_cuts} cuts, {checked} checks"
        );
    }

    #[test]
    fn a_true_point_is_not_separated() {
        let p = [3.0, -2.0, 9.0, 4.0, -6.0];
        assert!(block(false).separate(&p, 1e-9).is_empty());
        // The same point with w = 0 is feasible for the 3x3 block only if the squares
        // had slack; here they have none.
        assert!(!block(false)
            .separate(&[3.0, -2.0, 9.0, 4.0, 0.0], 1e-9)
            .is_empty());
    }
}
