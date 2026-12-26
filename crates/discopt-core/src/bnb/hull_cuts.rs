//! Rows of the convex hull of "pick one" blocks written with big-M rows (#2588, #2610).
//!
//! A *block* is a selector row `sum y_j == 1` or `<= 1` over binaries, the linear rows whose
//! integer columns all belong to it, the continuous columns `v` of those rows, and the
//! rows on `v` alone. Option `j` is the polytope `P_j` those rows leave for `v` where
//! `y_j = 1`, and with `<= 1` there is one more where every `y` is 0. Each inequality
//!
//! ```text
//! d v <= sum_j h_j y_j,   h_j = max { d v : v in P_j }
//! ```
//!
//! holds at every choice, and together they describe the hull on the columns the model
//! has (Balas 1998).
//!
//! `python/discopt/_relax/bigm_hull.py` lists the facets with qhull, which limits a block to
//! 6 continuous columns, and then keeps those a relaxation violates. Here the direction
//! `d` comes from an LP at the relaxation's point: the distance of `v` to
//! `sum_j y_j P_j`, whose multipliers are the `d` with the most violated row (Balas, Ceria &
//! Cornuejols 1993). Any `d` gives a valid row: `h_j` is bounded from above by weak
//! duality with outward rounding, whatever the LP returned.

use crate::bnb::convex_model::LinearRow;
use crate::lp::crossover::LpView;
use crate::lp::simplex::primal::solve_lp;
use crate::lp::simplex::{LpStatus, SimplexOptions};
use crate::presolve::directed::{add_down, add_up, mul_down, mul_up, sub_down, sub_up};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// Sizes beyond which a block is left alone: options, continuous columns, rows.
const MAX_OPTIONS: usize = 10;
const MAX_CONT: usize = 24;
const MAX_ROWS: usize = 96;
/// Entries of the dense distance LP.
const MAX_ENTRIES: usize = 400_000;
/// A row is given only when the point breaks it by more than this (relative).
const MIN_VIOLATION: f64 = 1e-4;
/// The options are widened by the tolerance a point is accepted with (relative).
const FEAS_TOL: f64 = 1e-6;
/// "No bound" in the LP layer.
const INF: f64 = 1e20;

/// `terms x <= rhs`, valid for every integer point.
#[derive(Clone, Debug)]
pub(super) struct HullRow {
    pub terms: Vec<(usize, f64)>,
    pub rhs: f64,
}

/// One block, in its own coordinates.
struct Block {
    /// The binaries, and whether one of them must be 1.
    group: Vec<usize>,
    one: bool,
    cont: Vec<usize>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    rows: Vec<BlockRow>,
}

struct BlockRow {
    /// Over `cont`, dense.
    a: Vec<f64>,
    eq: bool,
    /// The right-hand side per option, and how much a point may be past it: the
    /// tolerance, and more than the rounding of the difference `rhs` is.
    rhs: Vec<f64>,
    pad: Vec<f64>,
}

/// The blocks of a model.
pub(super) struct Hulls {
    blocks: Vec<Block>,
}

impl Hulls {
    /// Find the blocks among `rows` over columns in `lo..=hi`; `integer` lists the
    /// integer columns.
    pub(super) fn find(rows: &[LinearRow], lo: &[f64], hi: &[f64], integer: &[usize]) -> Hulls {
        let mut whole = vec![false; lo.len()];
        integer.iter().for_each(|&j| whole[j] = true);
        let binary = |j: usize| whole[j] && lo[j] >= 0.0 && hi[j] <= 1.0;
        let mut groups: BTreeMap<Vec<usize>, bool> = BTreeMap::new();
        for r in rows {
            let a = r.terms.first().map_or(0.0, |t| t.1);
            let same = r.terms.iter().all(|&(j, c)| c == a && binary(j));
            let one = r.rhs == a && (a > 0.0 || (r.eq && a < 0.0));
            if r.terms.len() >= 2 && same && one {
                let mut g: Vec<usize> = r.terms.iter().map(|t| t.0).collect();
                g.sort_unstable();
                *groups.entry(g).or_default() |= r.eq;
            }
        }
        let mut touching: Vec<Vec<usize>> = vec![Vec::new(); lo.len()];
        for (i, r) in rows.iter().enumerate() {
            r.terms.iter().for_each(|t| touching[t.0].push(i));
        }
        let mut blocks = Vec::new();
        for (group, one) in groups {
            if group.len() + usize::from(!one) > MAX_OPTIONS {
                continue;
            }
            let own = |j: usize| group.binary_search(&j).is_ok();
            let mut chosen: BTreeSet<usize> = group
                .iter()
                .flat_map(|&j| &touching[j])
                .copied()
                .filter(|&i| rows[i].terms.iter().all(|t| !whole[t.0] || own(t.0)))
                .collect();
            let cont: BTreeSet<usize> = chosen
                .iter()
                .flat_map(|&i| rows[i].terms.iter().map(|t| t.0))
                .filter(|&j| !whole[j])
                .collect();
            if cont.is_empty() || cont.len() > MAX_CONT {
                continue;
            }
            let more: Vec<usize> = cont
                .iter()
                .flat_map(|&j| &touching[j])
                .copied()
                .filter(|&i| rows[i].terms.iter().all(|t| cont.contains(&t.0)))
                .collect();
            chosen.extend(more);
            let cont: Vec<usize> = cont.into_iter().collect();
            let options = group.len() + usize::from(!one);
            let (n, m) = (cont.len(), chosen.len());
            let entries = (n + m * options) * ((n + m) * options + 2 * n);
            if m > MAX_ROWS || entries > MAX_ENTRIES {
                continue;
            }
            let widen = |v: f64| add_up(v, FEAS_TOL * v.abs().max(1.0));
            let mut kept = Vec::new();
            for i in chosen {
                let r = &rows[i];
                let mut a = vec![0.0; n];
                let mut of = vec![0.0; options];
                for &(j, c) in &r.terms {
                    match cont.binary_search(&j) {
                        Ok(k) => a[k] += c,
                        Err(_) => of[group.binary_search(&j).expect("checked")] += c,
                    }
                }
                if a.iter().all(|&c| c == 0.0) {
                    continue; // on the selectors alone
                }
                let rhs: Vec<f64> = of.iter().map(|&c| r.rhs - c).collect();
                let pad = (rhs.iter().zip(&of))
                    .map(|(v, c)| FEAS_TOL * v.abs().max(1.0) + 1e-15 * (r.rhs.abs() + c.abs()))
                    .collect();
                let eq = r.eq;
                kept.push(BlockRow { a, eq, rhs, pad });
            }
            let open = |v: f64| v.abs() >= INF || !v.is_finite();
            let ends = |j: &usize| {
                let (l, u) = (lo[*j], hi[*j]);
                let l = if open(l) { -f64::INFINITY } else { -widen(-l) };
                let u = if open(u) { f64::INFINITY } else { widen(u) };
                (l, u)
            };
            let (lo, hi) = cont.iter().map(ends).unzip();
            blocks.push(Block {
                group,
                one,
                cont,
                lo,
                hi,
                rows: kept,
            });
        }
        Hulls { blocks }
    }

    /// The most violated row of each block at `x`.
    pub(super) fn separate(&self, x: &[f64], deadline: Option<Instant>) -> Vec<HullRow> {
        let mut out = Vec::new();
        for b in &self.blocks {
            if deadline.is_some_and(crate::clock::past) {
                break;
            }
            out.extend(b.separate(x));
        }
        out
    }
}

impl Block {
    fn separate(&self, x: &[f64]) -> Option<HullRow> {
        let mut w: Vec<f64> = self.group.iter().map(|&j| x[j].clamp(0.0, 1.0)).collect();
        if !self.one {
            w.push((1.0 - w.iter().sum::<f64>()).max(0.0));
        }
        // At one choice the rows themselves say all there is.
        if w.iter().filter(|&&v| v > 1e-6).count() < 2 {
            return None;
        }
        let v: Vec<f64> = self.cont.iter().map(|&j| x[j]).collect();
        let d = self.direction(&v, &w)?;
        let h: Option<Vec<f64>> = (0..w.len()).map(|j| self.support(&d, j)).collect();
        let h = h?;
        let left: f64 = d.iter().zip(&v).map(|(a, b)| a * b).sum();
        let right: f64 = h.iter().zip(&w).map(|(a, b)| a * b).sum();
        let size = d.iter().zip(&v).map(|(a, b)| (a * b).abs());
        if left - right <= MIN_VIOLATION * size.fold(1.0, f64::max) {
            return None;
        }
        let off = if self.one { 0.0 } else { h[h.len() - 1] };
        let mut terms: Vec<(usize, f64)> = (self.cont.iter().copied().zip(d))
            .filter(|t| t.1 != 0.0)
            .collect();
        // `y >= 0`, so a larger `h_j` is on the safe side.
        for (&j, &h) in self.group.iter().zip(&h) {
            terms.push((j, -sub_up(h, off)));
        }
        Some(HullRow { terms, rhs: off })
    }

    /// The multipliers of `min |v - sum_j p_j|_1` over `p_j` in `w_j P_j`.
    fn direction(&self, v: &[f64], w: &[f64]) -> Option<Vec<f64>> {
        let (n, k) = (self.cont.len(), w.len());
        let rows = self.rows.len();
        let m = n + rows * k;
        let slacks = self.rows.iter().filter(|r| !r.eq).count();
        let cols = n * k + 2 * n + slacks * k;
        let mut a = vec![0.0; m * cols];
        let (mut l, mut u) = (vec![0.0; cols], vec![INF; cols]);
        let mut c = vec![0.0; cols];
        let mut b = v.to_vec();
        // One unit is the size of the column, so that `d` is not of large ones only.
        let unit = |i: usize| {
            let size = (self.hi[i] - self.lo[i]).clamp(1e-3, 1e6);
            1.0 / size
        };
        for i in 0..n {
            for j in 0..k {
                a[i * cols + j * n + i] = 1.0;
                l[j * n + i] = (self.lo[i] * w[j]).max(-INF);
                u[j * n + i] = (self.hi[i] * w[j]).min(INF);
                if w[j] == 0.0 {
                    (l[j * n + i], u[j * n + i]) = (0.0, 0.0);
                }
            }
            for (s, sign) in [(0, 1.0), (1, -1.0)] {
                let at = n * k + s * n + i;
                a[i * cols + at] = sign;
                c[at] = unit(i);
            }
        }
        let mut slack = n * k + 2 * n;
        for r in &self.rows {
            for j in 0..k {
                let row = b.len();
                for (i, &c) in r.a.iter().enumerate() {
                    a[row * cols + j * n + i] = c;
                }
                if !r.eq {
                    a[row * cols + slack] = 1.0;
                    slack += 1;
                }
                b.push(r.rhs[j] * w[j]);
            }
        }
        let lp = LpView {
            a: &a,
            m,
            n: cols,
            c: &c,
            l: &l,
            u: &u,
        };
        let s = solve_lp(&lp, &b, &options());
        if s.status != LpStatus::Optimal || s.obj.is_nan() || s.obj <= MIN_VIOLATION * 1e-2 {
            return None;
        }
        let mut d = s.dual.get(..n)?.to_vec();
        let size = d.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        if !(size > 0.0 && size.is_finite()) {
            return None;
        }
        for v in &mut d {
            *v = if v.abs() <= 1e-9 * size {
                0.0
            } else {
                *v / size
            };
        }
        Some(d)
    }

    /// An upper bound on `d v` over option `j`; `None` where there is none.
    fn support(&self, d: &[f64], j: usize) -> Option<f64> {
        let (n, m) = (self.cont.len(), self.rows.len());
        let slacks = self.rows.iter().filter(|r| !r.eq).count();
        let cols = n + slacks;
        let mut a = vec![0.0; m * cols];
        let mut slack = n;
        for (i, r) in self.rows.iter().enumerate() {
            a[i * cols..i * cols + n].copy_from_slice(&r.a);
            if !r.eq {
                a[i * cols + slack] = 1.0;
                slack += 1;
            }
        }
        let b: Vec<f64> = self.rows.iter().map(|r| r.rhs[j]).collect();
        let (mut l, mut u) = (vec![0.0; cols], vec![INF; cols]);
        let mut c = vec![0.0; cols];
        for i in 0..n {
            (l[i], u[i]) = (self.lo[i].max(-INF), self.hi[i].min(INF));
            c[i] = -d[i];
        }
        let lp = LpView {
            a: &a,
            m,
            n: cols,
            c: &c,
            l: &l,
            u: &u,
        };
        let s = solve_lp(&lp, &b, &options());
        // An option with no point, or one the LP gave up on: the box alone.
        let y = match s.status {
            LpStatus::Optimal if s.dual.len() == m => s.dual,
            _ => vec![0.0; m],
        };
        let bound = self.weak_duality(d, j, &y);
        bound.or_else(|| self.weak_duality(d, j, &vec![0.0; m]))
    }

    /// `d v = sum_i lambda_i (a_i v) + (d - sum_i lambda_i a_i) v` from above, with
    /// `lambda = -y`, over the widened rows and box. Every step rounds up.
    fn weak_duality(&self, d: &[f64], j: usize, y: &[f64]) -> Option<f64> {
        let mut bound = 0.0;
        let (mut low, mut high) = (d.to_vec(), d.to_vec());
        for (r, &y) in self.rows.iter().zip(y) {
            let t = if r.eq { -y } else { (-y).max(0.0) };
            if t == 0.0 || !t.is_finite() {
                continue;
            }
            // `a v <= rhs + pad`, and for an equality `a v >= rhs - pad` too.
            let most = match t > 0.0 {
                true => add_up(r.rhs[j], r.pad[j]),
                false => sub_down(r.rhs[j], r.pad[j]),
            };
            bound = add_up(bound, mul_up(t, most));
            for i in 0..d.len() {
                if r.a[i] != 0.0 {
                    low[i] = add_down(low[i], -mul_up(t, r.a[i]));
                    high[i] = add_up(high[i], -mul_down(t, r.a[i]));
                }
            }
        }
        for i in 0..d.len() {
            // The largest `q v` for `q` in `low..=high` and `v` in the box.
            if low[i] == 0.0 && high[i] == 0.0 {
                continue;
            }
            let mut most = f64::NEG_INFINITY;
            for q in [low[i], high[i]] {
                for v in [self.lo[i], self.hi[i]] {
                    most = most.max(if q == 0.0 { 0.0 } else { mul_up(q, v) });
                }
            }
            bound = add_up(bound, most);
        }
        bound.is_finite().then_some(bound)
    }
}

fn options() -> SimplexOptions {
    SimplexOptions {
        tol: 1e-9,
        max_iter: 5_000,
        ..SimplexOptions::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Rows = Vec<(Vec<(usize, f64)>, f64, bool)>;

    fn find(rows: &Rows, lo: &[f64], hi: &[f64], integer: &[usize]) -> Hulls {
        let rows: Vec<LinearRow> = (rows.iter())
            .map(|(terms, rhs, eq)| LinearRow {
                terms: terms.clone(),
                rhs: *rhs,
                eq: *eq,
            })
            .collect();
        Hulls::find(&rows, lo, hi, integer)
    }

    /// Random blocks: the rows given cut the point asked about, and no point that
    /// satisfies the model at some choice.
    #[test]
    fn rows_cut_the_point_and_nothing_else() {
        let mut state = 0x5eedu64;
        let mut unit = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut cuts, mut inside) = (0, 0);
        for case in 0..200 {
            // Columns 0..2 continuous, 2..5 the selectors.
            let one = case % 2 == 0;
            let (lo, hi) = (vec![0.0; 5], vec![10.0, 10.0, 1.0, 1.0, 1.0]);
            let mut rows: Rows = vec![((2..5).map(|j| (j, 1.0)).collect(), 1.0, one)];
            for j in 2..5 {
                for _ in 0..3 {
                    // `a v <= b + 40 (1 - y_j)`
                    let a = [2.0 * unit() - 1.0, 2.0 * unit() - 1.0];
                    let b = 4.0 * unit() - 1.0;
                    rows.push((vec![(0, a[0]), (1, a[1]), (j, 40.0)], b + 40.0, false));
                }
            }
            let hulls = find(&rows, &lo, &hi, &[2, 3, 4]);
            assert_eq!(hulls.blocks.len(), 1);
            let mut y = [unit(), unit(), unit()];
            let sum: f64 = y.iter().sum::<f64>() * if one { 1.0 } else { 1.2 };
            y.iter_mut().for_each(|v| *v /= sum);
            let x = [10.0 * unit(), 10.0 * unit(), y[0], y[1], y[2]];
            for cut in hulls.separate(&x, None) {
                let at = |x: &[f64]| cut.terms.iter().map(|&(j, c)| c * x[j]).sum::<f64>();
                assert!(at(&x) > cut.rhs + 1e-5);
                cuts += 1;
                for _ in 0..2000 {
                    let mut p = [10.0 * unit(), 10.0 * unit(), 0.0, 0.0, 0.0];
                    let choice = (unit() * if one { 3.0 } else { 4.0 }) as usize;
                    if choice < 3 {
                        p[2 + choice] = 1.0;
                    }
                    let holds = |(terms, rhs, _): &(Vec<(usize, f64)>, f64, bool)| {
                        terms.iter().map(|&(j, c)| c * p[j]).sum::<f64>() <= *rhs
                    };
                    if rows[1..].iter().all(holds) {
                        inside += 1;
                        assert!(at(&p) <= cut.rhs, "{p:?} is cut in case {case}");
                    }
                }
            }
        }
        assert!(cuts > 50 && inside > 10_000, "{cuts} {inside}");
    }

    /// `v = 0` or `v >= 5`: the hull of a two-option block is found exactly.
    #[test]
    fn the_row_is_a_facet() {
        // `v <= 10 y1`, `v >= 5 y1`, `v <= 2 + ...` for y2: options [5, 10] and [0, 2].
        let rows: Rows = vec![
            (vec![(1, 1.0), (2, 1.0)], 1.0, true),
            (vec![(0, 1.0), (2, 98.0)], 100.0, false),
            (vec![(0, -1.0), (1, 105.0)], 100.0, false),
        ];
        let hulls = find(&rows, &[0.0; 3], &[10.0, 1.0, 1.0], &[1, 2]);
        // At a half and a half the hull says 2.5 <= v <= 6.
        let cut = &hulls.separate(&[9.0, 0.5, 0.5], None)[0];
        let edge = |x: &[f64]| cut.terms.iter().map(|&(j, c)| c * x[j]).sum::<f64>() - cut.rhs;
        assert!(edge(&[6.0, 0.5, 0.5]).abs() < 1e-4);
        let cut = &hulls.separate(&[1.0, 0.5, 0.5], None)[0];
        let edge = |x: &[f64]| cut.terms.iter().map(|&(j, c)| c * x[j]).sum::<f64>() - cut.rhs;
        assert!(edge(&[2.5, 0.5, 0.5]).abs() < 1e-4);
        assert!(hulls.separate(&[4.0, 0.5, 0.5], None).is_empty());
    }
}
