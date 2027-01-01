//! Rows for the spatial search that hold on its whole box (#2610), off by default
//! ([`Extra::root_cuts`](crate::bnb::spatial_solve::Extra::root_cuts)).
//!
//! - **Rows that are convex.** A model need not be convex for one of its rows to be, or for the
//!   points that satisfy it to be a convex set. The search relaxes such a row term by term. Here
//!   it is cut by tangents of the whole ([`ConvexModel::prove`] with its `rows`), at the points of the
//!   relaxation. (Python: `_relax/convexity/g_convex_inject.py`, `convex_tangent_rows.py`.)
//! - **Slices.** A chain of equations ties two columns `v` and `w` in a way that no term shows.
//!   Cut the range of `v` in slices and propagate each: `w` then has a box for every slice, and
//!   the convex hull of those boxes holds every point. A slice that comes out empty is no
//!   part of it. (Python: `_relax/symbolic/cut_recognizer.py` and `constraint_cuts.py` find the chain of a
//!   gas pipe by its shape and derive its cut with a computer algebra system. This needs neither.)
//! - **Vertices** of the box of several products: [`crate::bnb::vertex_cuts`].

use crate::bnb::convex_model::{ConvexModel, Proof, Scratch};
use crate::bnb::root_tighten::nonlinear_columns;
use crate::bnb::spatial_build::{build_spatial_spec, BuildRefusal};
use crate::bnb::spatial_kernel::{assemble_node_lp_with_cuts, FixedRow, SpatialKernelSpec};
use crate::bnb::spatial_propagate::propagate_spec_fixpoint;
use crate::bnb::vertex_cuts::{Product, Vertices};
use crate::clock::Instant;
use crate::expr::ModelRepr;
use crate::lp::simplex::primal::solve_lp_cols;
use crate::lp::simplex::{LpStatus, SimplexOptions};
use crate::presolve::directed::{mul_up, next_down, sub_down};

/// Rounds of cuts, the most in one of them, and the rounds a cut may be slack.
const ROUNDS: usize = 12;
const MAX_CUTS: usize = 60;
/// Slices of a variable, and the most variables that are sliced.
const SLICES: usize = 16;
const MAX_SLICED: usize = 40;
const PROPAGATION_ROUNDS: usize = 5;
/// A cut must take the point off by this much, relative to the size of the column.
const VIOLATION: f64 = 1e-4;
const LP_INF: f64 = 1e20;

/// The box of every column where column `v` is in `[from, to]`.
struct Slice {
    from: f64,
    to: f64,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

/// The slices of column `v` that are not empty; `None` if they say no more than the box.
fn slices(spec: &SpatialKernelSpec, v: usize) -> Option<Vec<Slice>> {
    let (l, u) = (spec.global_lo[v], spec.global_hi[v]);
    if !(u - l > 1e-6 * l.abs().max(u.abs()).max(1.0) && u - l < 1e9) {
        return None;
    }
    let at = |k: usize| match k {
        SLICES => u,
        _ => l + (u - l) * (k as f64 / SLICES as f64),
    };
    let mut out = Vec::with_capacity(SLICES);
    for k in 0..SLICES {
        let (from, to) = (at(k), at(k + 1));
        let (mut lo, mut hi) = (spec.global_lo.clone(), spec.global_hi.clone());
        (lo[v], hi[v]) = (from, to);
        let some = propagate_spec_fixpoint(spec, &mut lo, &mut hi, None, PROPAGATION_ROUNDS);
        if some {
            // What propagation says of `v` itself is not used: its ends stay the slice's.
            out.push(Slice { from, to, lo, hi });
        }
    }
    (!out.is_empty()).then_some(out)
}

/// The line through two corners of the boxes that lies below all of them and highest at `v`:
/// `w >= slope v + at`, with `at` rounded down, and its value at `v`.
///
/// `floor` has the least `w` of each slice; it is below the hull of the corners because every
/// box lies above the line if its two lower corners do.
fn under(ends: &[(f64, f64, f64)], v: f64) -> Option<(f64, f64, f64)> {
    let corners: Vec<(f64, f64)> = (ends.iter())
        .flat_map(|&(a, b, w)| [(a, w), (b, w)])
        .collect();
    // Lower hull, left to right (Andrew 1979).
    let mut hull: Vec<(f64, f64)> = Vec::new();
    for p in corners {
        if hull.last().is_some_and(|q| q.0 == p.0) {
            if hull.last().is_some_and(|q| q.1 <= p.1) {
                continue;
            }
            hull.pop();
        }
        while let [.., a, b] = hull[..] {
            if (b.0 - a.0) * (p.1 - a.1) <= (b.1 - a.1) * (p.0 - a.0) {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(p);
    }
    let (a, b) = hull
        .windows(2)
        .map(|p| (p[0], p[1]))
        .find(|(a, b)| a.0 <= v && v <= b.0)?;
    let slope = (b.1 - a.1) / (b.0 - a.0);
    if !slope.is_finite() || slope.abs() > 1e6 {
        return None;
    }
    // Whatever the slope, this constant keeps every corner.
    let at = (ends.iter()).fold(f64::INFINITY, |m, &(a, b, w)| {
        m.min(sub_down(w, mul_up(slope, a)))
            .min(sub_down(w, mul_up(slope, b)))
    });
    at.is_finite().then_some((slope, at, slope * v + at))
}

/// Cuts of `x` from the slices of column `v`, each with how far it takes the point off.
fn slice_cuts(v: usize, slices: &[Slice], x: &[f64], out: &mut Vec<(f64, FixedRow)>) {
    for w in (0..slices[0].lo.len()).filter(|&w| w != v) {
        for sign in [1.0, -1.0] {
            // `sign w >= ..`
            let least = |s: &Slice| if sign > 0.0 { s.lo[w] } else { -s.hi[w] };
            let ends: Vec<(f64, f64, f64)> =
                slices.iter().map(|s| (s.from, s.to, least(s))).collect();
            let first = ends[0].2;
            if ends.iter().any(|e| e.2 <= -LP_INF) || ends.iter().all(|e| e.2 == first) {
                continue;
            }
            let Some((slope, at, value)) = under(&ends, x[v]) else {
                continue;
            };
            let size = slices.iter().fold(1e-3f64, |m, s| {
                let far = |v: f64| if v.abs() < LP_INF { v.abs() } else { 0.0 };
                m.max(far(s.lo[w])).max(far(s.hi[w]))
            });
            let short = (value - sign * x[w]) / size;
            if short > 0.0 {
                // `slope v - sign w <= -at`, with room for a point that misses its rows.
                out.push((
                    short,
                    FixedRow {
                        cols: vec![v, w],
                        coeffs: vec![slope, -sign],
                        rhs: -next_down(at - 1e-9 * size),
                    },
                ));
            }
        }
    }
}

/// What gives cuts.
struct Sources {
    convex: Option<ConvexModel>,
    sliced: Vec<(usize, Vec<Slice>)>,
    vertices: Vertices,
}

/// Append cuts of the points of the relaxation to `spec`'s rows. Returns how many.
pub(super) fn add(
    model: &ModelRepr,
    spec: &mut SpatialKernelSpec,
    lp: &SimplexOptions,
    deadline: Option<Instant>,
) -> usize {
    let n = spec.n_orig;
    let how = Proof {
        more: true,
        split: false,
        rows: true,
        any_goal: true,
    };
    let (lo, hi) = (&spec.global_lo[..n], &spec.global_hi[..n]);
    let open = |v: &f64| {
        if v.abs() >= LP_INF {
            v.signum() * f64::INFINITY
        } else {
            *v
        }
    };
    let (lo, hi): (Vec<f64>, Vec<f64>) =
        (lo.iter().map(open).collect(), hi.iter().map(open).collect());
    // What stops the proof stops only these cuts: the search has read the model already.
    let convex = (ConvexModel::prove(model, &lo, &hi, how, deadline).ok()).flatten();
    let mut sliced = Vec::new();
    for v in nonlinear_columns(spec).into_iter().take(MAX_SLICED) {
        if crate::clock::over(deadline) {
            break;
        }
        sliced.extend(slices(spec, v).map(|s| (v, s)));
    }
    let sources = Sources {
        convex,
        sliced,
        vertices: Vertices::of_spec(spec),
    };
    let cuts = separated(spec, &sources, lp, deadline);
    let made = cuts.len();
    spec.fixed_rows.extend(cuts);
    made
}

/// Rows for a linear model with columns that are known to be `products` of others. They hold at
/// every point where the columns have those values.
pub fn product_rows(
    model: &ModelRepr,
    products: Vec<Product>,
    deadline: Option<Instant>,
) -> Result<Vec<FixedRow>, BuildRefusal> {
    let side = |lower: bool| {
        let ends = model.variables.iter();
        ends.flat_map(move |v| if lower { &v.lb } else { &v.ub })
            .copied()
            .collect::<Vec<f64>>()
    };
    let spec = build_spatial_spec(model, &side(true), &side(false), deadline)?.spec;
    let sources = Sources {
        convex: None,
        sliced: Vec::new(),
        vertices: Vertices::new(&spec, products),
    };
    Ok(separated(
        &spec,
        &sources,
        &SimplexOptions::default(),
        deadline,
    ))
}

/// Solve the relaxation and cut its point off, a few times.
fn separated(
    spec: &SpatialKernelSpec,
    from: &Sources,
    lp: &SimplexOptions,
    deadline: Option<Instant>,
) -> Vec<FixedRow> {
    let n = spec.n_orig;
    let lp = SimplexOptions {
        deadline,
        ..lp.clone()
    };
    let mut cuts: Vec<FixedRow> = Vec::new();
    let mut work = Scratch::default();
    for _ in 0..ROUNDS {
        if crate::clock::over(deadline) {
            break;
        }
        let a = assemble_node_lp_with_cuts(spec, &spec.global_lo, &spec.global_hi, &cuts);
        let mut c = spec.c.clone();
        c.resize(a.n_total, 0.0);
        let sol = solve_lp_cols(a.sp, a.m, a.n_total, &c, &a.l, &a.u, &a.b, &lp);
        if sol.status != LpStatus::Optimal {
            break;
        }
        let x = &sol.x[..spec.n_cols];
        // Cuts that no longer touch the point only make the LP larger.
        cuts.retain(|r| {
            let left: f64 = r.cols.iter().zip(&r.coeffs).map(|(&j, a)| a * x[j]).sum();
            r.rhs - left <= 1e-6 * r.rhs.abs().max(1.0)
        });
        let mut found: Vec<(f64, FixedRow)> = Vec::new();
        if let Some(convex) = &from.convex {
            for row in 0..convex.rows.len() {
                if let Some((short, terms, rhs)) = convex.row_cut(row, &x[..n], &mut work) {
                    let (cols, coeffs) = terms.into_iter().unzip();
                    found.push((short, FixedRow { cols, coeffs, rhs }));
                }
            }
        }
        for (v, s) in &from.sliced {
            slice_cuts(*v, s, x, &mut found);
        }
        from.vertices.cuts(spec, x, &lp, &mut found);
        found.retain(|f| f.0 > VIOLATION);
        if found.is_empty() {
            break;
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        cuts.extend(found.into_iter().take(MAX_CUTS).map(|f| f.1));
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No corner of a box lies below the line, and some touch it.
    #[test]
    fn the_line_is_below_every_box() {
        let mut state = 5u64;
        let mut unit = || {
            state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut lines, mut checks) = (0, 0);
        for _ in 0..500 {
            let mut from = -3.0 + unit();
            let mut ends = Vec::new();
            for _ in 0..9 {
                let to = from + 0.1 + unit();
                // Empty slices leave gaps.
                if unit() < 0.8 {
                    ends.push((from, to, 10.0 * unit() - 5.0));
                }
                from = to;
            }
            let Some(first) = ends.first() else { continue };
            let v = first.0 + unit() * (ends[ends.len() - 1].1 - first.0);
            let (slope, at, value) = under(&ends, v).expect("inside");
            lines += 1;
            let mut nearest = f64::INFINITY;
            for &(a, b, w) in &ends {
                for t in [a, 0.5 * a + 0.5 * b, b] {
                    assert!(slope * t + at <= w + 1e-12);
                    nearest = nearest.min(w - slope * t - at);
                    checks += 1;
                }
                assert!(!(a <= v && v <= b) || value <= w + 1e-12);
            }
            assert!(nearest < 1e-9);
        }
        assert!(lines > 400 && checks > 5000);
    }
}
