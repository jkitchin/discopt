//! A local solve by successive linear programs, with the integers fixed (#2953).
//!
//! What is left of a blending, pooling or scheduling model once its integers are fixed is
//! nearly a linear program, and a very degenerate one. An interior-point solve from a good
//! point of its relaxation takes seconds there, and may end at no point at all. Here each
//! lifted term `w = f(x)` is replaced by its tangent at the present point, with an exact (L1)
//! penalty on what is missing, inside a trust region on the columns that the terms read
//! (Fletcher and Sainz de la Maza 1989).
//!
//! After `PiecewiseRelaxation.local_solve` in `solvers/piecewise_milp.py`. The point is a
//! candidate: the caller checks it on the model.

use crate::bnb::spatial_kernel::{EnvTerm, FixedRow, SpatialKernelSpec};
use crate::clock::Instant;
use crate::lp::basis::Basis;
use crate::lp::simplex::dual::solve_lp_warm_csc;
use crate::lp::simplex::farkas_exact::ExactFarkasNotNeeded;
use crate::lp::simplex::sparse::SparseCols;
use crate::lp::simplex::{LpStatus, SimplexOptions};

/// The first penalty, in units of the largest cost, and how far it may grow. From 1 or 10 two
/// of twelve measured starts ended where no small step helps, and 100 left both.
const PENALTY: f64 = 100.0;
const PENALTY_GROWTH: f64 = 1e8;
/// The first trust region, as a share of each column's width.
const RADIUS: f64 = 0.2;
const ROUNDS: usize = 60;
/// Pivots of all the linear programs together.
const PIVOTS: usize = 200_000;
/// A term that is off by no more than this holds.
const HOLDS: f64 = 1e-7;
const NEARLY: f64 = 1e-6;
/// A root has no slope at 0, but it has one here.
const EDGE: f64 = 1e-9;
const INF: f64 = 1e20;

/// `w = value + slopes (x - x0)`, the tangent of a term at `x0`.
pub(super) struct Tangent {
    pub(super) w: usize,
    pub(super) value: f64,
    pub(super) slopes: Vec<(usize, f64)>,
}

/// A term by its place in its list.
#[derive(Clone, Copy)]
pub(super) enum Which {
    Fixed(usize),
    Product(usize),
    Atom(usize),
    Norm(usize),
}

impl Which {
    pub(super) fn all(spec: &SpatialKernelSpec) -> impl Iterator<Item = Which> {
        (0..spec.terms.len())
            .map(Which::Fixed)
            .chain((0..spec.blf_terms.len()).map(Which::Product))
            .chain((0..spec.uni_terms.len()).map(Which::Atom))
            .chain((0..spec.norm_terms.len()).map(Which::Norm))
    }

    /// The column of its value.
    pub(super) fn column(self, spec: &SpatialKernelSpec) -> usize {
        match self {
            Which::Fixed(k) => spec.terms[k].aux_col(),
            Which::Product(k) => spec.blf_terms[k].w,
            Which::Atom(k) => spec.uni_terms[k].w,
            Which::Norm(k) => spec.norm_terms[k].w,
        }
    }

    /// The columns it is a function of.
    pub(super) fn reads(self, spec: &SpatialKernelSpec) -> Vec<usize> {
        match self {
            Which::Fixed(k) => match spec.terms[k] {
                EnvTerm::Bilinear { i, j, .. } => vec![i, j],
                EnvTerm::Monomial { i: x, .. }
                | EnvTerm::AffineSquare { j: x, .. }
                | EnvTerm::Sqrt { x, .. }
                | EnvTerm::AffinePow { x, .. }
                | EnvTerm::AffineAbs { x, .. } => vec![x],
            },
            Which::Product(k) => {
                let t = &spec.blf_terms[k];
                t.a_cols.iter().chain(&t.b_cols).copied().collect()
            }
            Which::Atom(k) => spec.uni_terms[k].cols.clone(),
            Which::Norm(k) => (spec.norm_terms[k].forms.iter())
                .flat_map(|(cols, _, _)| cols.iter().copied())
                .collect(),
        }
    }

    /// Its tangent at `x`; `None` where it has no value or slope.
    pub(super) fn tangent(self, spec: &SpatialKernelSpec, x: &[f64]) -> Option<Tangent> {
        let form = |cols: &[usize], coeffs: &[f64], cst: f64| {
            cst + cols.iter().zip(coeffs).map(|(&j, a)| a * x[j]).sum::<f64>()
        };
        let scaled = |cols: &[usize], coeffs: &[f64], by: f64| -> Vec<(usize, f64)> {
            cols.iter().zip(coeffs).map(|(&j, a)| (j, a * by)).collect()
        };
        let t = match self {
            Which::Fixed(k) => {
                let (value, slopes) = fixed(&spec.terms[k], x);
                Tangent {
                    w: spec.terms[k].aux_col(),
                    value,
                    slopes,
                }
            }
            Which::Product(k) => {
                let t = &spec.blf_terms[k];
                let a = form(&t.a_cols, &t.a_coeffs, t.a_const);
                let b = form(&t.b_cols, &t.b_coeffs, t.b_const);
                let mut slopes = scaled(&t.a_cols, &t.a_coeffs, b);
                slopes.extend(scaled(&t.b_cols, &t.b_coeffs, a));
                Tangent {
                    w: t.w,
                    value: a * b,
                    slopes,
                }
            }
            Which::Atom(k) => {
                let t = &spec.uni_terms[k];
                let at = t.arg(x);
                // Beside the edge of its domain where it has no slope there.
                let near = [at, at + EDGE, at - EDGE].map(|t_near| t.atom.fp(t_near));
                let s = near.into_iter().find(|v| v.is_finite())?;
                Tangent {
                    w: t.w,
                    value: t.true_value(x)?,
                    slopes: scaled(&t.cols, &t.coeffs, s),
                }
            }
            Which::Norm(k) => {
                let t = &spec.norm_terms[k];
                let value = t.true_value(x)?;
                let mut slopes = Vec::new();
                for (cols, coeffs, cst) in &t.forms {
                    let by = form(cols, coeffs, *cst) / value.max(EDGE);
                    slopes.extend(scaled(cols, coeffs, by));
                }
                Tangent {
                    w: t.w,
                    value,
                    slopes,
                }
            }
        };
        let fine = t.value.is_finite() && t.slopes.iter().all(|s| s.1.is_finite());
        fine.then_some(t)
    }
}

/// The value and the slopes of a term of fixed width.
fn fixed(t: &EnvTerm, x: &[f64]) -> (f64, Vec<(usize, f64)>) {
    match *t {
        EnvTerm::Bilinear { i, j, .. } => (x[i] * x[j], vec![(i, x[j]), (j, x[i])]),
        EnvTerm::Monomial { i, p, .. } => {
            (x[i].powi(p), vec![(i, f64::from(p) * x[i].powi(p - 1))])
        }
        EnvTerm::AffineSquare { j, coeff, cst, .. } => {
            let t = coeff * x[j] + cst;
            (t * t, vec![(j, 2.0 * t * coeff)])
        }
        EnvTerm::Sqrt {
            x: j, coeff, cst, ..
        } => {
            let t = (coeff * x[j] + cst).max(0.0);
            (t.sqrt(), vec![(j, 0.5 * coeff / t.max(EDGE).sqrt())])
        }
        EnvTerm::AffinePow {
            x: j,
            coeff,
            cst,
            p,
            ..
        } => {
            let t = coeff * x[j] + cst;
            let at = |t: f64| p * t.powf(p - 1.0);
            let slope = if at(t).is_finite() { at(t) } else { at(EDGE) };
            (t.powf(p), vec![(j, coeff * slope)])
        }
        EnvTerm::AffineAbs {
            x: j, coeff, cst, ..
        } => {
            let t = coeff * x[j] + cst;
            (t.abs(), vec![(j, if t < 0.0 { -coeff } else { coeff })])
        }
    }
}

/// The tangents of all terms at `x`; `None` where one has no value or slope.
fn tangents(spec: &SpatialKernelSpec, x: &[f64]) -> Option<Vec<Tangent>> {
    Which::all(spec).map(|t| t.tangent(spec, x)).collect()
}

/// The linear program of one step, and what it needs of the ones before.
struct Program<'a> {
    spec: &'a SpatialKernelSpec,
    rows: Vec<&'a FixedRow>,
    lp: SimplexOptions,
    basis: Option<Basis>,
    pivots: usize,
}

impl Program<'_> {
    /// Its solution in `lo..hi`, and its value: the cost over `big`, and what the tangents
    /// miss. Columns: the spec's, what a term is above and below its tangent, a slack a row.
    fn solve(
        &mut self,
        all: &[Tangent],
        x: &[f64],
        (lo, hi): (&[f64], &[f64]),
        big: f64,
    ) -> Option<(Vec<f64>, f64)> {
        let (n, k, r) = (self.spec.n_cols, all.len(), self.rows.len());
        let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n + 2 * k + r];
        let mut b: Vec<f64> = self.rows.iter().map(|row| row.rhs).collect();
        let mut c = vec![0.0; cols.len()];
        for (c, cost) in c.iter_mut().zip(&self.spec.c) {
            *c = cost / big;
        }
        for (i, row) in self.rows.iter().enumerate() {
            for (&j, &a) in row.cols.iter().zip(&row.coeffs) {
                cols[j].push((i, a));
            }
            cols[n + 2 * k + i].push((i, 1.0));
        }
        for (i, t) in all.iter().enumerate() {
            let size = t.slopes.iter().fold(1.0f64, |m, s| m.max(s.1.abs()));
            cols[t.w].push((r + i, 1.0 / size));
            let mut rhs = t.value;
            for &(j, a) in &t.slopes {
                cols[j].push((r + i, -a / size));
                rhs -= a * x[j];
            }
            b.push(rhs / size);
            (c[n + 2 * i], c[n + 2 * i + 1]) = (size, size);
            cols[n + 2 * i].push((r + i, 1.0));
            cols[n + 2 * i + 1].push((r + i, -1.0));
        }
        let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
        for col in &mut cols {
            // Two entries of a row are one.
            col.sort_by_key(|e| e.0);
            for (at, &(i, a)) in col.iter().enumerate() {
                match at > 0 && col[at - 1].0 == i {
                    true => *val.last_mut()? += a,
                    false => {
                        idx.push(i);
                        val.push(a);
                    }
                }
            }
            ptr.push(idx.len());
        }
        let (mut l, mut u) = (lo.to_vec(), hi.to_vec());
        l.resize(cols.len(), 0.0);
        u.resize(cols.len(), INF);
        let lp = SimplexOptions {
            max_iter: self.pivots,
            ..self.lp.clone()
        };
        let matrix = SparseCols::from_csc(ptr, idx, val);
        let (m, n_all) = (r + k, cols.len());
        let sol = solve_lp_warm_csc(matrix, m, n_all, &c, &l, &u, &b, self.basis.as_ref(), &lp);
        self.pivots = self.pivots.saturating_sub(sol.iters);
        if sol.status != LpStatus::Optimal {
            self.basis = None;
            return None;
        }
        self.basis = Some(sol.basis);
        let x = (0..n).map(|j| sol.x[j].clamp(lo[j], hi[j])).collect();
        Some((x, sol.obj))
    }
}

/// A point near `x0` that keeps all rows and terms of `spec`, with its integers rounded and
/// fixed. `None` where the steps end without one, or at `until`.
pub(super) fn solve(
    spec: &SpatialKernelSpec,
    x0: &[f64],
    lp: &SimplexOptions,
    until: Instant,
) -> Option<Vec<f64>> {
    let _no_exact = ExactFarkasNotNeeded::enter();
    let n = spec.n_cols;
    let (mut lo, mut hi) = (spec.global_lo.clone(), spec.global_hi.clone());
    for j in (0..n).filter(|&j| spec.integrality[j]) {
        let v = x0[j].round().clamp(lo[j], hi[j]);
        (lo[j], hi[j]) = (v, v);
    }
    let mut x: Vec<f64> = (0..n).map(|j| x0[j].clamp(lo[j], hi[j])).collect();
    // A row that no point of the box breaks says nothing.
    let most = |row: &FixedRow| -> f64 {
        let end = |(&j, &a): (&usize, &f64)| if a > 0.0 { a * hi[j] } else { a * lo[j] };
        match row.cols.iter().any(|&j| lo[j] <= -INF || hi[j] >= INF) {
            true => INF,
            false => row.cols.iter().zip(&row.coeffs).map(end).sum(),
        }
    };
    let mut program = Program {
        spec,
        rows: (spec.fixed_rows.iter())
            .filter(|row| most(row) > row.rhs)
            .collect(),
        lp: SimplexOptions {
            deadline: Some(until),
            ..lp.clone()
        },
        basis: None,
        pivots: PIVOTS,
    };
    let missing = |all: &[Tangent], x: &[f64]| -> (f64, f64) {
        let off = all.iter().map(|t| (x[t.w] - t.value).abs());
        off.fold((0.0, 0.0f64), |(sum, most), v| (sum + v, most.max(v)))
    };
    let cost = |x: &[f64]| -> f64 { spec.c.iter().zip(x).map(|(c, x)| c * x).sum() };
    let mut here = tangents(spec, &x)?;
    let mut read: Vec<usize> = (here.iter())
        .flat_map(|t| t.slopes.iter().map(|s| s.0))
        .collect();
    read.sort_unstable();
    read.dedup();
    let largest = spec.c.iter().fold(1.0f64, |m, c| m.max(c.abs()));
    let mut big = PENALTY * largest;
    let (mut radius, mut failed) = (RADIUS, 0);
    let (mut sum, mut worst) = missing(&here, &x);
    for _ in 0..ROUNDS {
        if crate::clock::past(until) || program.pivots == 0 {
            break;
        }
        let (mut low, mut high) = (lo.clone(), hi.clone());
        for &j in &read {
            // Never below the tolerance to which the point is known.
            let step = (radius * (hi[j] - lo[j]).min(1e6)).max(1e-6 * x[j].abs().max(1.0));
            (low[j], high[j]) = (low[j].max(x[j] - step), high[j].min(x[j] + step));
        }
        let Some((y, value)) = program.solve(&here, &x, (&low, &high), big) else {
            failed += 1;
            if failed > 3 {
                break;
            }
            radius *= 0.25; // another program from the same point
            continue;
        };
        let merit = cost(&x) + big * sum;
        let gain = merit - big * value;
        if gain < 1e-9 * merit.abs().max(1.0) {
            if worst <= HOLDS || big >= PENALTY_GROWTH * PENALTY * largest {
                break;
            }
            big *= 10.0; // it cannot be made better, and is no point yet
            radius = radius.max(RADIUS);
            continue;
        }
        let there = tangents(spec, &y);
        let next = there.map(|t| (missing(&t, &y), t));
        match next {
            Some(((s, w), t)) if cost(&y) + big * s < merit - 1e-4 * gain => {
                (x, here, sum, worst) = (y, t, s, w);
                radius = (2.0 * radius).min(1.0);
            }
            _ => {
                radius *= 0.25;
                if radius < 1e-9 {
                    break;
                }
            }
        }
    }
    (worst <= NEARLY).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::relaxation_milp;
    use crate::bnb::spatial_build::{build_spatial_spec, SpatialBuild};
    use crate::bnb::spatial_solve::{root_box, SolveOptions};
    use crate::nl_parser::parse_nl_file;
    use std::time::Duration;

    fn load(name: &str) -> SpatialBuild {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        let m = parse_nl_file(&format!("{dir}/{name}.nl")).unwrap();
        let (lo, hi) = root_box(&m, None).unwrap();
        build_spatial_spec(&m, &lo, &hi, None).unwrap()
    }

    /// Each slope is that of the term, by central differences.
    #[test]
    fn a_tangent_has_the_slope_of_its_term() {
        let mut compared = 0;
        for name in ["ex1222", "nvs01", "nvs08", "st_e36", "tspn05", "gkocis"] {
            let spec = load(name).spec;
            for share in [0.3, 0.55, 0.8] {
                let side = |v: f64, open: f64| if v.abs() >= 1e4 { open } else { v };
                let x: Vec<f64> = (spec.global_lo.iter().zip(&spec.global_hi))
                    .map(|(&l, &h)| (side(l, -1e2), side(h, 1e2)))
                    .map(|(l, h)| l + share * (h - l))
                    .collect();
                let Some(all) = tangents(&spec, &x) else {
                    continue;
                };
                for (i, t) in all.iter().enumerate() {
                    for &(j, _) in &t.slopes {
                        let slope: f64 = (t.slopes.iter()).filter(|s| s.0 == j).map(|s| s.1).sum();
                        let step = 1e-6 * x[j].abs().max(1.0);
                        let at = |by: f64| {
                            let mut y = x.clone();
                            y[j] += by;
                            tangents(&spec, &y).map(|all| all[i].value)
                        };
                        let (Some(up), Some(down)) = (at(step), at(-step)) else {
                            continue;
                        };
                        let found = (up - down) / (2.0 * step);
                        let size = t.value.abs().max(slope.abs()).max(1.0);
                        assert!(
                            (found - slope).abs() < 1e-3 * size,
                            "{name} {i}: {found} {slope}"
                        );
                        compared += 1;
                    }
                }
            }
        }
        assert!(compared > 100, "{compared}");
    }

    /// From the points of the MILP: the integers stay, and what comes back keeps the rows and
    /// has every term at its value.
    #[test]
    fn a_point_near_the_one_of_the_relaxation_keeps_the_terms() {
        let (mut found, mut asked, mut moved) = (0, 0, 0);
        let lp = SimplexOptions::default();
        for name in [
            "ex1224", "ex1226", "gkocis", "nvs08", "st_e29", "st_e36", "tanksize",
        ] {
            let spec = load(name).spec;
            let until = Instant::now() + Duration::from_secs(30);
            let milp = relaxation_milp::solve(&spec, &SolveOptions::default(), None, until);
            for x0 in &milp.points {
                asked += 1;
                let Some(x) = solve(&spec, x0, &lp, until) else {
                    continue;
                };
                found += 1;
                let off = |x: &[f64]| {
                    let all = tangents(&spec, x).unwrap();
                    all.iter()
                        .fold(0.0f64, |m, t| m.max((x[t.w] - t.value).abs()))
                };
                assert!(off(&x) <= NEARLY, "{name}: {}", off(&x));
                moved += usize::from(off(x0) > 1e-3);
                for j in 0..spec.n_cols {
                    assert!(spec.global_lo[j] <= x[j] && x[j] <= spec.global_hi[j]);
                    assert!(!spec.integrality[j] || x[j] == x0[j].round(), "{name} {j}");
                }
                for row in &spec.fixed_rows {
                    let sum: f64 = row
                        .cols
                        .iter()
                        .zip(&row.coeffs)
                        .map(|(&j, a)| a * x[j])
                        .sum();
                    let size = row.coeffs.iter().fold(1.0f64, |m, a| m.max(a.abs()));
                    assert!(
                        sum <= row.rhs + 1e-6 * size.max(row.rhs.abs()),
                        "{name}: {sum} {row:?}"
                    );
                }
            }
        }
        assert!(
            found >= 7 && moved >= 4,
            "{found} of {asked}, {moved} moved"
        );
    }
}
