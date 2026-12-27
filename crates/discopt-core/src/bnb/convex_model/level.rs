//! A box for the points of a convex model that are as good as a known one (#2610).
//!
//! A variable without a bound takes the tangents away from the terms that read it: a slope
//! that is known to 1e-16, over a range without end, bounds nothing. A model as small as
//! `min (x + y)^2 + y^2 - x - y` then had its optimum at once and never a bound.
//!
//! But only points as good as a known one matter, and a tangent of the objective anywhere cuts
//! a half-space off those. The tangents on all sides of the best point leave a bounded set
//! wherever the objective, with the rows and their multipliers, rises in every direction. An
//! LP for each open end of a variable finds the combination `y >= 0` of these rows that
//! bounds it.
//!
//! The LP is not trusted. In the distances `d = z - x` from the known point the rows are
//! `a_i d <= b_i`, and for any `y >= 0`
//!
//! ```text
//! d_k  <=  y b + (e_k - y A) d,
//! ```
//!
//! where the factor of `d` is what rounding leaves. Of the open variables let `D` be the
//! largest `|d_j|`, which is finite at every point. Then `D <= max_k (y b) + r D`, with `r` the
//! largest sum of what is left, and so `D <= max_k (y b) / (1 - r)` where `r < 1`.

use super::{ConvexModel, Node, Scratch};
use crate::bnb::spatial_build::{iv_add, iv_mul, Iv};
use crate::clock::Instant;
use crate::lp::simplex::sparse::SparseCols;
use crate::lp::simplex::{solve_lp_warm_csc, LpStatus, SimplexOptions};
use std::collections::BTreeMap;

/// "No bound" in the LP layer.
const INF: f64 = 1e20;
/// The box is of the points that are worse by up to this much (relative) as well: the known
/// one may be a little better than any point that holds in the rows exactly.
const ROOM: f64 = 1e-2;
/// Distances from the known point, relative, at which the tangents are taken, one after the
/// other: a variable may be measured in millions or millionths.
const STEPS: [f64; 3] = [1.0, 1e3, 1e-3];
/// The most open variables, and entries of the LP.
const MOST_OPEN: usize = 200;
const MOST_ENTRIES: usize = 1_000_000;
/// The box is this many times as wide as what was proven, so that its ends stay off the
/// solutions.
const WIDER: f64 = 2.0;

/// `slopes d <= limit` in the distances `d` from a point.
struct HalfSpace {
    slopes: Vec<(usize, Iv)>,
    limit: f64,
}

/// `d_k <= base + rest * D`, or `-d_k` with `upper` false.
struct End {
    column: usize,
    upper: bool,
    base: f64,
    rest: f64,
}

impl ConvexModel {
    /// Whether a term reads a variable that has no bound on one side.
    pub(in crate::bnb) fn reads_open(&self) -> bool {
        let open = |id: &usize| match self.nodes[*id] {
            Node::Var(j) => j < self.n_vars && (self.lo[j] <= -INF || self.hi[j] >= INF),
            _ => false,
        };
        self.atoms.iter().flat_map(|a| &a.order).any(open)
    }

    /// A box that holds every feasible point with `sign * objective <= value`, for the value
    /// of a feasible point `x`; `weight` as in [`Self::dual_bound`]. `None` where it is not
    /// found by `until`.
    pub(in crate::bnb) fn level_box(
        &self,
        x: &[f64],
        value: f64,
        weight: &[f64],
        until: Option<Instant>,
        w: &mut Scratch,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let (lo, hi) = (&self.lo[..self.n_vars], &self.hi[..self.n_vars]);
        let x: Vec<f64> = (x.iter().zip(lo.iter().zip(hi)))
            .map(|(x, (&l, &u))| x.clamp(l, u))
            .collect();
        let open: Vec<usize> = (0..self.n_vars)
            .filter(|&j| lo[j] <= -INF || hi[j] >= INF)
            .collect();
        let rows = 4 * open.len() + 2 * self.rows.len();
        if open.len() > MOST_OPEN || rows.saturating_mul(self.n_vars) > MOST_ENTRIES {
            return None;
        }
        let limit = value + ROOM * value.abs().max(1.0);
        STEPS.iter().find_map(|step| {
            let rows = self.half_spaces(&x, limit, weight, &open, *step, w);
            let ends = self.ends(&x, &rows, until)?;
            self.closed(&x, &ends)
        })
    }

    /// The tangents of the objective, alone and with the rows of `weight`, `step` to both sides
    /// of `x` along each of the `open` variables, and those of the rows at `x`.
    fn half_spaces(
        &self,
        x: &[f64],
        limit: f64,
        weight: &[f64],
        open: &[usize],
        step: f64,
        w: &mut Scratch,
    ) -> Vec<HalfSpace> {
        let mut weighted = Vec::new();
        for (i, (row, from)) in self.rows.iter().zip(&self.from).enumerate() {
            let given = from.and_then(|(at, side)| Some(side * weight.get(at)?));
            let k = given.filter(|k| k.is_finite()).unwrap_or(0.0);
            let k = if row.eq { k } else { k.max(0.0) };
            if k != 0.0 {
                weighted.push((i, k));
            }
        }
        let mut points = vec![x.to_vec()];
        for &j in open {
            for side in [-1.0, 1.0] {
                let mut p = x.to_vec();
                p[j] = (x[j] + side * step * x[j].abs().max(1.0)).clamp(self.lo[j], self.hi[j]);
                points.push(p);
            }
        }
        let mut out = Vec::new();
        for p in &points {
            out.extend(self.half_space(Some(limit), &[], p, x, w));
            if !weighted.is_empty() {
                out.extend(self.half_space(Some(limit), &weighted, p, x, w));
            }
        }
        for (i, row) in self.rows.iter().enumerate() {
            out.extend(self.half_space(None, &[(i, 1.0)], x, x, w));
            if row.eq {
                out.extend(self.half_space(None, &[(i, -1.0)], x, x, w));
            }
        }
        out
    }

    /// `f + sum k_i (row_i - rhs_i) <= limit`, or `sum k_i (row_i - rhs_i) <= 0` without a
    /// `limit`, with every term at its tangent at `p`, in the distances from `x`.
    fn half_space(
        &self,
        limit: Option<f64>,
        rows: &[(usize, f64)],
        p: &[f64],
        x: &[f64],
        w: &mut Scratch,
    ) -> Option<HalfSpace> {
        let point = |v: f64| (v, v);
        let mut sum = (0.0, 0.0);
        let mut on = vec![(0.0, 0.0); self.lo.len()];
        if limit.is_some() {
            sum = point(self.offset);
            for &(j, c) in &self.cost {
                on[j] = iv_add(on[j], point(c));
            }
        }
        for &(i, k) in rows {
            let row = &self.rows[i];
            sum = iv_add(sum, iv_mul(point(-k), point(row.rhs)));
            for &(j, a) in &row.terms {
                on[j] = iv_add(on[j], iv_mul(point(k), point(a)));
            }
        }
        for k in self.readers_first() {
            let c = std::mem::replace(&mut on[self.n_vars + k], (0.0, 0.0));
            if c == (0.0, 0.0) {
                continue;
            }
            let at = self.point(k, p, w)?;
            let tangent = (c.0 >= 0.0).then(|| self.gradient(k, &at, w)).flatten();
            let Some((value, slopes)) = tangent else {
                // It stays, somewhere in its range.
                let range = (self.lo[self.n_vars + k], self.hi[self.n_vars + k]);
                sum = iv_add(sum, iv_mul(c, range));
                continue;
            };
            sum = iv_add(sum, iv_mul(c, value));
            for (j, g) in slopes {
                let g = iv_mul(c, g);
                sum = iv_add(sum, iv_mul(g, point(-at[j])));
                on[j] = iv_add(on[j], g);
            }
        }
        let mut slopes = Vec::new();
        for (j, &g) in on[..self.n_vars].iter().enumerate() {
            if g != (0.0, 0.0) {
                sum = iv_add(sum, iv_mul(g, point(x[j])));
                slopes.push((j, g));
            }
        }
        let limit = iv_add(point(limit.unwrap_or(0.0)), (-sum.1, -sum.0)).1;
        let finite = |g: &(usize, Iv)| g.1 .0.is_finite() && g.1 .1.is_finite();
        let good = limit.is_finite() && !slopes.is_empty() && slopes.iter().all(finite);
        good.then_some(HalfSpace { slopes, limit })
    }

    /// How far `rows` let each open variable that they read go. `None` where one has no end.
    fn ends(&self, x: &[f64], rows: &[HalfSpace], until: Option<Instant>) -> Option<Vec<End>> {
        let mut columns: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
        let middle = |g: Iv| 0.5 * g.0 + 0.5 * g.1;
        let steepest = |row: &HalfSpace| {
            let size = |g: &(usize, Iv)| middle(g.1).abs();
            row.slopes.iter().map(size).fold(0.0, f64::max)
        };
        let scale: Vec<f64> = (rows.iter())
            .map(|row| Some(steepest(row)).filter(|s| *s > 0.0).unwrap_or(1.0))
            .collect();
        for (i, row) in rows.iter().enumerate() {
            for &(j, g) in &row.slopes {
                columns
                    .entry(j)
                    .or_default()
                    .push((i, middle(g) / scale[i]));
            }
        }
        let (m, n) = (rows.len(), columns.len() + rows.len());
        let names: Vec<usize> = columns.keys().copied().collect();
        let (mut l, mut u) = (vec![0.0; n], vec![INF; n]);
        for (at, &j) in names.iter().enumerate() {
            l[at] = if self.lo[j] <= -INF {
                -INF
            } else {
                self.lo[j] - x[j]
            };
            u[at] = if self.hi[j] >= INF {
                INF
            } else {
                self.hi[j] - x[j]
            };
        }
        let (mut col_ptr, mut row_idx, mut vals) = (vec![0], Vec::new(), Vec::new());
        let slacks = (0..m).map(|i| vec![(i, 1.0)]);
        for column in columns.into_values().chain(slacks) {
            for (i, v) in column {
                row_idx.push(i);
                vals.push(v);
            }
            col_ptr.push(row_idx.len());
        }
        let b: Vec<f64> = rows.iter().zip(&scale).map(|(r, s)| r.limit / s).collect();
        let matrix = SparseCols::from_csc(col_ptr, row_idx, vals);
        let options = SimplexOptions {
            deadline: until,
            ..SimplexOptions::default()
        };
        let mut out = Vec::new();
        let mut basis = None;
        for (at, &j) in names.iter().enumerate() {
            for (upper, end) in [(false, l[at]), (true, u[at])] {
                if end.abs() < INF {
                    continue;
                }
                let side = if upper { 1.0 } else { -1.0 };
                let mut cost = vec![0.0; n];
                cost[at] = -side;
                let r = solve_lp_warm_csc(
                    matrix.clone(),
                    m,
                    n,
                    &cost,
                    &l,
                    &u,
                    &b,
                    basis.as_ref(),
                    &options,
                );
                if r.status != LpStatus::Optimal || r.dual.len() != m {
                    return None;
                }
                // The next LP has another cost only.
                basis = Some(r.basis);
                let y = (r.dual.iter().zip(&scale)).map(|(y, s)| (-y / s).max(0.0));
                out.push(self.end(x, rows, y, j, upper)?);
            }
        }
        Some(out)
    }

    /// `±d_column <= y b + (±e - y A) d` for the given `y >= 0`.
    fn end(
        &self,
        x: &[f64],
        rows: &[HalfSpace],
        y: impl Iterator<Item = f64>,
        column: usize,
        upper: bool,
    ) -> Option<End> {
        let side = if upper { 1.0 } else { -1.0 };
        let mut left: BTreeMap<usize, Iv> = BTreeMap::from([(column, (side, side))]);
        let mut base = (0.0, 0.0);
        for (y, row) in y.zip(rows) {
            if y == 0.0 {
                continue;
            }
            base = iv_add(base, iv_mul((y, y), (row.limit, row.limit)));
            for &(j, g) in &row.slopes {
                let at = left.entry(j).or_insert((0.0, 0.0));
                *at = iv_add(*at, iv_mul((-y, -y), g));
            }
        }
        let mut rest = (0.0, 0.0);
        for (j, r) in left {
            // `r_j d_j`, at most: `d_j` is 0 at `x`, inside the box.
            for (r, end, open) in [
                (r.1.max(0.0), self.hi[j], self.hi[j] >= INF),
                (r.0.min(0.0), self.lo[j], self.lo[j] <= -INF),
            ] {
                if r == 0.0 {
                    continue;
                }
                if open {
                    rest = iv_add(rest, (r.abs(), r.abs()));
                } else {
                    let far = iv_add((end, end), (-x[j], -x[j]));
                    base = iv_add(base, iv_mul((r, r), far));
                }
            }
        }
        let (base, rest) = (base.1.max(0.0), rest.1);
        (base.is_finite() && rest.is_finite()).then_some(End {
            column,
            upper,
            base,
            rest,
        })
    }

    /// The box that the `ends` close. `None` where rounding leaves too much.
    fn closed(&self, x: &[f64], ends: &[End]) -> Option<(Vec<f64>, Vec<f64>)> {
        let rest = ends.iter().fold(0.0, |m: f64, e| m.max(e.rest));
        if ends.is_empty() || rest > 0.5 {
            return None;
        }
        // The given end of a variable that is open on one side counts too.
        let given = ends.iter().map(|e| {
            let far = |end: f64| {
                if end.abs() < INF {
                    end - x[e.column]
                } else {
                    0.0
                }
            };
            far(self.lo[e.column])
                .abs()
                .max(far(self.hi[e.column]).abs())
        });
        let given = given.fold(0.0, f64::max);
        let base = ends.iter().fold(given, |m: f64, e| m.max(e.base));
        // Twice what it is without rounding, for `rest` up to a half; the factor takes the
        // rounding of these lines as well.
        let most = 2.0 * base * (1.0 + 1e-9);
        let (mut lo, mut hi) = (
            self.lo[..self.n_vars].to_vec(),
            self.hi[..self.n_vars].to_vec(),
        );
        for e in ends {
            let far = WIDER * (e.base + e.rest * most) + 1e-6 * x[e.column].abs().max(1.0);
            if !far.is_finite() {
                return None;
            }
            match e.upper {
                true => hi[e.column] = x[e.column] + far,
                false => lo[e.column] = x[e.column] - far,
            }
        }
        Some((lo, hi))
    }
}
