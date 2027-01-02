//! #2904: mixed-integer rounding cuts at the root of the native spatial kernel.
//!
//! The node LP of a mixed-integer nonconvex model carries the model's linear rows and the
//! McCormick rows of its products, but nothing that reads integrality. This module runs the
//! crate's own c-MIR separators -- row aggregation ([`separate_cmir_csc`]) and the rows of
//! `B^-1` ([`separate_tableau_cmir_csc`]) -- on that LP.
//!
//! **Validity.** Both separators return an inequality that holds at every point of the LP's
//! box that satisfies the LP's rows and is integral on the integer columns. The envelope rows
//! hold only on the box they were built for, so a cut is valid on that box and its sub-boxes,
//! never globally: the caller must mark it local. Only a column the spec declares integral is
//! treated as one; a lifted column is integral only when the producer said so.
//!
//! **Rounding.** A cut comes back over the structural and slack columns. The slacks are
//! substituted by `s_r = b_r - a_r x`, coefficients that are noise against the row are removed
//! at the bound that keeps the row valid, and the right-hand side is loosened by a margin
//! proportional to the magnitudes that were summed.

use crate::bnb::spatial_kernel::{AssembledLp, FixedRow};
use crate::lp::basis::Basis;
use crate::lp::cmir::{separate_cmir_csc, separate_tableau_cmir_csc};
use crate::lp::cut_select::select_cuts;
use crate::lp::gomory::GomoryCut;
use crate::lp::roundoff::{add_prod_err, within_err_ge};

/// The LP layer's open-bound sentinel.
const INF: f64 = 1e20;
/// Aggregation steps per starting row (HiGHS's `maxPathLen`).
const MAX_AGGR: usize = 6;
/// Candidates each separator may return per round.
const MAX_CANDIDATES: usize = 200;
/// A coefficient below this share of the row's largest is removed.
const DROP_REL: f64 = 1e-9;
/// Largest ratio between a kept row's coefficients.
const MAX_DYNAMISM: f64 = 1e6;
/// Relative margin the right-hand side is loosened by.
const RHS_MARGIN: f64 = 1e-9;
/// Violation, relative to the row's norm, a cut needs at the LP point.
const MIN_EFFICACY: f64 = 1e-4;
/// Largest cosine between two cuts of one round.
const MAX_PARALLEL: f64 = 0.9;

/// Violated c-MIR cuts of `lp` at `x` as `<=` rows over the first `n_cols` columns, best
/// first, at most `max_cuts`, looking no longer than `until`. `integrality` covers the structural columns.
pub fn separate_mip_cuts(
    lp: &AssembledLp,
    n_cols: usize,
    integrality: &[bool],
    x: &[f64],
    basis: &Basis,
    max_cuts: usize,
    until: Option<crate::clock::Instant>,
) -> Vec<FixedRow> {
    if x.len() < lp.n_total || lp.m == 0 {
        return Vec::new();
    }
    let mut is_int = vec![false; lp.n_total];
    is_int[..n_cols].copy_from_slice(&integrality[..n_cols]);
    let tol = 1e-9;
    let mut found = separate_cmir_csc(
        &lp.sp,
        lp.n_total,
        lp.m,
        &lp.l,
        &lp.u,
        &lp.b,
        x,
        &is_int,
        lp.m,
        MAX_AGGR,
        MAX_CANDIDATES,
        tol,
        until,
    );
    found.extend(separate_tableau_cmir_csc(
        &lp.sp,
        lp.n_total,
        lp.m,
        &lp.l,
        &lp.u,
        &lp.b,
        x,
        basis,
        &is_int,
        lp.m,
        MAX_CANDIDATES,
        tol,
        until,
    ));
    if found.is_empty() {
        return Vec::new();
    }
    // The LP's rows by row, for the slack substitution.
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); lp.m];
    let (ptr, idx, val) = lp.sp.raw();
    for j in 0..n_cols {
        for k in ptr[j]..ptr[j + 1] {
            rows[idx[k]].push((j, val[k]));
        }
    }
    let max_len = 100 + n_cols / 5;
    let structural: Vec<GomoryCut> = found
        .iter()
        .filter_map(|c| over_structurals(c, &rows, &lp.b, &lp.l, &lp.u, n_cols, max_len))
        .collect();
    select_cuts(
        structural,
        &x[..n_cols],
        max_cuts,
        MIN_EFFICACY,
        MAX_PARALLEL,
    )
    .into_iter()
    .map(|c| {
        let (cols, coeffs) = c
            .coeffs
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.0)
            .map(|(j, v)| (j, -v))
            .unzip();
        FixedRow {
            cols,
            coeffs,
            rhs: -c.rhs,
        }
    })
    .collect()
}

/// `cut` (`coeffs z >= rhs` over structurals and slacks) as a valid `>=` row over the
/// structurals alone, scaled to a largest coefficient near 1; `None` when it cannot be stated
/// safely (a non-finite entry, a removed coefficient on an open side, too wide a range).
fn over_structurals(
    cut: &GomoryCut,
    rows: &[Vec<(usize, f64)>],
    b: &[f64],
    l: &[f64],
    u: &[f64],
    n_cols: usize,
    max_len: usize,
) -> Option<GomoryCut> {
    let mut a = cut.coeffs[..n_cols].to_vec();
    // `mag[j]`: the magnitudes summed into `a[j]`, which bound its rounding error.
    let mut mag: Vec<f64> = a.iter().map(|v| v.abs()).collect();
    // The rounding itself, which is 0 for whole numbers.
    let mut off = vec![0.0f64; n_cols];
    let mut rhs = cut.rhs;
    let mut rhs_mag = rhs.abs();
    for (r, &d) in cut.coeffs[n_cols..].iter().enumerate() {
        if d == 0.0 {
            continue;
        }
        // d * s_r = d * b_r - d * (a_r x)
        rhs -= d * b[r];
        rhs_mag += (d * b[r]).abs();
        for &(j, v) in &rows[r] {
            off[j] += add_prod_err(&mut a[j], -d, v);
            mag[j] += (d * v).abs();
        }
    }
    let amax = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if !(amax.is_finite() && amax > 0.0 && rhs.is_finite()) {
        return None;
    }
    let mut amin = f64::INFINITY;
    let mut len = 0usize;
    let mut margin = rhs_mag;
    for j in 0..n_cols {
        if mag[j] == 0.0 {
            continue;
        }
        let v = a[j];
        // Cancellation residue counts as noise too.
        if v.abs() <= DROP_REL * amax.max(mag[j]) {
            a[j] = 0.0;
            // The row stays valid when the term is replaced by its largest value over the
            // box. A term that cancelled to exactly zero still carries an error of
            // `eps * mag[j]`, which needs a finite box too.
            let err = v.abs() + 4.0 * f64::EPSILON * mag[j];
            let reach = l[j].abs().max(u[j].abs());
            if reach >= INF {
                if v == 0.0 && off[j] == 0.0 {
                    continue;
                }
                return None;
            }
            rhs -= err * reach;
            margin += err * reach;
            continue;
        }
        let bound = l[j].abs().max(u[j].abs());
        // The rounding of a kept coefficient, over the reach of its column.
        if bound < INF {
            margin += mag[j] * bound;
        } else {
            a[j] = within_err_ge(v, off[j], (l[j], u[j]), &mut rhs)?;
        }
        amin = amin.min(v.abs());
        len += 1;
    }
    if len == 0 || len > max_len || amax > MAX_DYNAMISM * amin || !margin.is_finite() {
        return None;
    }
    // Loosen by the error bound of the sums above, and by a fixed share of the row's size.
    rhs -= RHS_MARGIN * (rhs_mag + amax) + 16.0 * f64::EPSILON * margin;
    // A power of two, which rounds nothing.
    let s = 2f64.powi(-(amax.log2().round() as i32));
    for v in &mut a {
        *v *= s;
    }
    Some(GomoryCut {
        coeffs: a,
        rhs: rhs * s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::spatial_kernel::{
        assemble_node_lp_with_cuts, solve_spatial_node_with_cuts, EnvTerm, SpatialKernelSpec,
    };
    use crate::bnb::spatial_tree::strong_branch_probe;
    use crate::bnb::spatial_tree::{solve_spatial_tree, SpatialTreeConfig};
    use crate::lp::simplex::{LpStatus, SimplexOptions};
    use std::time::Duration;

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, a: f64, b: f64) -> f64 {
            a + (b - a) * self.unit()
        }
    }

    const N: usize = 11;

    /// Fixed-charge flows `x_i <= u_i y_i` with a demand, a knapsack on the binaries, an
    /// integer `z`, and the products `w0 = x0 x1`, `w1 = x2 z` in one capacity row.
    /// Columns: `y0..y3`, `z`, `x0..x3`, `w0`, `w1`.
    fn spec(rng: &mut Rng) -> SpatialKernelSpec {
        let mut rows = Vec::new();
        for i in 0..4 {
            rows.push(FixedRow {
                cols: vec![5 + i, i],
                coeffs: vec![1.0, -rng.range(3.0, 10.0)],
                rhs: 0.0,
            });
        }
        rows.push(FixedRow {
            cols: vec![5, 6, 7, 8],
            coeffs: vec![-1.0; 4],
            rhs: -rng.range(4.0, 11.0),
        });
        rows.push(FixedRow {
            cols: vec![0, 1, 2, 3, 4],
            coeffs: (0..5).map(|_| rng.range(1.0, 6.0)).collect(),
            rhs: rng.range(12.0, 22.0),
        });
        rows.push(FixedRow {
            cols: vec![9, 10, 8],
            coeffs: vec![1.0, rng.range(0.5, 2.0), rng.range(-1.0, 1.0)],
            rhs: rng.range(8.0, 30.0),
        });
        // A lower limit on `z` through the flows.
        rows.push(FixedRow {
            cols: vec![4, 5, 7],
            coeffs: vec![-rng.range(1.5, 3.5), 1.0, 1.0],
            rhs: rng.range(0.2, 1.5),
        });
        let mut c = vec![0.0; N];
        for v in c.iter_mut().take(5) {
            *v = rng.range(1.0, 9.0);
        }
        for v in c.iter_mut().skip(5).take(4) {
            *v = rng.range(-0.5, 1.0);
        }
        let mut lo = vec![0.0; N];
        let hi = vec![1.0, 1.0, 1.0, 1.0, 5.0, 10.0, 10.0, 10.0, 10.0, 1e20, 1e20];
        lo[9] = -1e20;
        lo[10] = -1e20;
        SpatialKernelSpec {
            n_cols: N,
            n_orig: 9,
            c,
            integrality: (0..N).map(|j| j < 5).collect(),
            global_lo: lo,
            global_hi: hi,
            fixed_rows: rows,
            terms: vec![
                EnvTerm::Bilinear { i: 5, j: 6, w: 9 },
                EnvTerm::Bilinear { i: 7, j: 4, w: 10 },
            ],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    /// A true point of the box, integral and with `w` equal to the products; coordinates
    /// sit on their bounds half of the time. `None` when a row is violated.
    fn point(s: &SpatialKernelSpec, lo: &[f64], hi: &[f64], rng: &mut Rng) -> Option<Vec<f64>> {
        let mut p = vec![0.0; N];
        for j in 0..5 {
            let (l, h) = (lo[j].ceil(), hi[j].floor());
            p[j] = (l + ((h - l + 1.0) * rng.unit()).floor()).min(h);
        }
        for j in 5..9 {
            let cap = hi[j].min(-s.fixed_rows[j - 5].coeffs[1] * p[j - 5]);
            if cap < lo[j] {
                return None;
            }
            p[j] = match (4.0 * rng.unit()) as usize {
                0 => lo[j],
                1 => cap,
                _ => rng.range(lo[j], cap),
            };
        }
        p[9] = p[5] * p[6];
        p[10] = p[7] * p[4];
        let ok = s.fixed_rows.iter().all(|r| {
            let a: f64 = r.cols.iter().zip(&r.coeffs).map(|(&j, v)| v * p[j]).sum();
            a <= r.rhs
        });
        ok.then_some(p)
    }

    /// Every cut holds at every true point of the box it was derived on, through several
    /// rounds in which earlier cuts are rows of the LP the next ones come from.
    #[test]
    fn cuts_keep_every_true_point_of_their_box() {
        let mut rng = Rng(0x2904_2904_2904_2904);
        let opts = SimplexOptions::default();
        let (mut n_cuts, mut n_checks, mut worst) = (0usize, 0usize, f64::NEG_INFINITY);
        for case in 0..120 {
            let s = spec(&mut rng);
            let (mut lo, mut hi) = (s.global_lo.clone(), s.global_hi.clone());
            if case % 2 == 1 {
                // A sub-box: the envelopes, and so the cuts, are tighter there.
                for j in 5..9 {
                    lo[j] = rng.range(0.0, 2.0);
                    hi[j] = rng.range(5.0, 10.0);
                }
                hi[4] = 4.0;
            }
            if case % 3 == 2 {
                // Propagation leaves an integer column a bound a hair inside an integer that
                // no point of the box takes: a shift from it is not an integer.
                hi[4] += 1.0 - 5e-7;
                lo[4] = lo[4].max(1.0) - 1.0 + 5e-7;
            }
            let pts: Vec<Vec<f64>> = (0..20_000)
                .filter_map(|_| point(&s, &lo, &hi, &mut rng))
                .collect();
            let mut cuts: Vec<FixedRow> = Vec::new();
            for _ in 0..5 {
                let node =
                    solve_spatial_node_with_cuts(&s, &lo, &hi, false, &opts, None, &cuts, false);
                if node.status != LpStatus::Optimal {
                    break;
                }
                let lp = assemble_node_lp_with_cuts(&s, &lo, &hi, &cuts);
                let new = separate_mip_cuts(&lp, N, &s.integrality, &node.x, &node.basis, 50, None);
                if new.is_empty() {
                    break;
                }
                for r in &new {
                    n_cuts += 1;
                    let at = |p: &[f64]| -> f64 {
                        r.cols.iter().zip(&r.coeffs).map(|(&j, v)| v * p[j]).sum()
                    };
                    assert!(at(&node.x) > r.rhs, "a cut must cut the LP point");
                    for p in &pts {
                        n_checks += 1;
                        worst = worst.max(at(p) - r.rhs);
                        assert!(
                            at(p) <= r.rhs + 1e-12,
                            "case {case}: {r:?} cuts {p:?} by {}",
                            at(p) - r.rhs
                        );
                    }
                }
                cuts.extend(new);
            }
        }
        eprintln!("{n_cuts} cuts, {n_checks} checks, worst {worst:e}");
        assert!(n_cuts > 200, "only {n_cuts} cuts");
        assert!(n_checks > 100_000, "only {n_checks} checks");
    }

    /// A loop that ran and kept no cut leaves the search as it was: same nodes, same bounds.
    /// (Its pivots and wall time stay out of the strong-branching budgets too: next test.)
    #[test]
    fn a_rejected_loop_leaves_no_trace_in_the_search() {
        let mut rng = Rng(0x2904_0001);
        let (mut rejected, mut kept) = (0usize, 0usize);
        for case in 0..200 {
            let s = spec(&mut rng);
            // A far-off starting value on half of the cases: the share of that gap the cuts
            // would have to close is out of their reach.
            let start = (case % 2 == 1).then_some(1e3);
            let run = |rounds: usize| {
                let config = SpatialTreeConfig {
                    mip_cut_rounds_root: rounds,
                    pseudocost_branching: true,
                    pseudocost_reliability: 1,
                    strong_branch_warm: true,
                    warm_start_children: true,
                    deterministic: true,
                    max_nodes: 500,
                    initial_incumbent: start,
                    ..Default::default()
                };
                solve_spatial_tree(&s, &config, &SimplexOptions::default())
            };
            let (off, on) = (run(0), run(40));
            assert_eq!(off.n_mip_cuts_kept, 0);
            if on.n_mip_cuts_kept > 0 {
                kept += 1;
            } else if on.n_lp_solves > off.n_lp_solves && off.node_count > 1 {
                rejected += 1;
                assert_eq!(on.node_count, off.node_count, "case {case}");
                assert_eq!(on.bound, off.bound, "case {case}");
                assert_eq!(on.root_bound, off.root_bound, "case {case}");
                assert_eq!(on.incumbent, off.incumbent, "case {case}");
            }
        }
        eprintln!("{rejected} rejected, {kept} kept");
        assert!(rejected >= 50, "only {rejected} rejected loops");
        assert!(kept >= 50, "only {kept} loops kept cuts");
    }

    /// The loop's pivots and wall time stay out of what strong branching sizes itself by, read
    /// before the clamps that hide it on LPs this small. With them in, the pass at node 1 is
    /// judged too dear and skipped (#2904: MINLPLib sfacloc2_2_80 lost its certificate).
    #[test]
    fn the_loop_is_not_charged_to_strong_branching() {
        const DELAY: Duration = Duration::from_millis(40);
        let mut rng = Rng(0x2904_0002);
        let (mut compared, mut loop_pivots) = (0usize, 0usize);
        // The fastest case, so that a stall of the machine in one of them does not matter.
        let (mut search, mut node) = (Duration::MAX, Duration::MAX);
        for _ in 0..60 {
            let s = spec(&mut rng);
            let run = |rounds: usize| {
                strong_branch_probe::arm(DELAY);
                let config = SpatialTreeConfig {
                    mip_cut_rounds_root: rounds,
                    pseudocost_branching: true,
                    pseudocost_reliability: 1,
                    strong_branch_warm: true,
                    deterministic: true,
                    max_nodes: 1,
                    // Out of the cuts' reach, so the loop is rejected.
                    initial_incumbent: Some(1e3),
                    ..Default::default()
                };
                let r = solve_spatial_tree(&s, &config, &SimplexOptions::default());
                (r, strong_branch_probe::first())
            };
            let ((off, a), (on, b)) = (run(0), run(40));
            assert_eq!(on.n_mip_cuts_kept, 0);
            let (Some(a), Some(b)) = (a, b) else { continue };
            if on.n_node_pivots == off.n_node_pivots {
                continue; // the loop spent nothing that could leak
            }
            compared += 1;
            loop_pivots += on.n_node_pivots - off.n_node_pivots;
            assert_eq!(
                b.0, a.0,
                "the loop's pivots are in the strong-branching budget"
            );
            (search, node) = (search.min(b.1), node.min(b.2));
        }
        strong_branch_probe::arm(Duration::ZERO);
        eprintln!("{compared} compared, {loop_pivots} loop pivots, {search:?} {node:?}");
        assert!(compared >= 20, "only {compared} loops with pivots compared");
        assert!(
            search < DELAY,
            "the loop's time is in the tree's: {search:?}"
        );
        assert!(node < DELAY, "the loop's time is in the node's: {node:?}");
    }

    /// The slack substitution: a cut stated over a row's slack and the same cut stated over
    /// the structurals are one row, and noise is removed on the valid side.
    #[test]
    fn slacks_and_noise_are_removed_on_the_valid_side() {
        // Row 0: x0 + 2 x1 + s = 4. Cut: s + 1e-12 x1 >= 1, x in [0, 3]^2.
        let rows = vec![vec![(0, 1.0), (1, 2.0)]];
        let cut = GomoryCut {
            coeffs: vec![0.0, 2.0 + 1e-12, 1.0],
            rhs: 1.0,
        };
        let (l, u) = (vec![0.0; 3], vec![3.0; 3]);
        let c = over_structurals(&cut, &rows, &[4.0], &l, &u, 2, 10).unwrap();
        // -x0 + 1e-12 x1 >= -3, so x0 <= 3 up to the margin, on the loose side.
        assert_eq!(c.coeffs, vec![-1.0, 0.0]);
        assert!(c.rhs <= -3.0 && c.rhs > -3.0 - 1e-7, "{}", c.rhs);
        // The same noise on a column without an upper bound cannot be removed.
        let open = GomoryCut {
            coeffs: vec![0.0, 2.0 + 1e-10, 1.0],
            rhs: 1.0,
        };
        let u_open = vec![3.0, f64::INFINITY, 3.0];
        assert!(over_structurals(&open, &rows, &[4.0], &l, &u_open, 2, 10).is_none());
    }

    /// On a column without an end the coefficient of a cut covers its own rounding: `0.1 x` and
    /// its neighbour are apart by any amount you like somewhere (#3054).
    #[test]
    fn cuts_keep_points_far_out() {
        use crate::lp::highs_cutgen::large_bounds::Far;
        let (mut raw, mut kept, mut worst) = ([0usize; 2], 0usize, 0.0f64);
        for f in Far::some(0..20_000) {
            let found = [
                separate_cmir_csc(
                    &f.sp, f.n, f.m, &f.l, &f.u, &f.b, &f.x, &f.is_int, f.m, MAX_AGGR, 50, 1e-9,
                    None,
                ),
                separate_tableau_cmir_csc(
                    &f.sp, f.n, f.m, &f.l, &f.u, &f.b, &f.x, &f.basis, &f.is_int, f.m, 50, 1e-9,
                    None,
                ),
            ];
            for (made, cuts) in raw.iter_mut().zip(&found) {
                *made += cuts.len();
                for c in cuts {
                    worst = worst.max(f.misses(&c.coeffs, c.rhs));
                    if let Some(c) = over_structurals(c, &f.rows, &f.b, &f.l, &f.u, f.ns, 100) {
                        kept += 1;
                        worst = worst.max(f.misses(&c.coeffs, c.rhs));
                    }
                }
            }
        }
        eprintln!("{raw:?} cuts, {kept} over structurals, worst {worst:e}");
        assert!(raw.iter().all(|&n| n > 200) && kept > 200, "{raw:?} {kept}");
        assert!(worst <= 1e-9, "a cut is {worst:e} too strong");
    }
}
