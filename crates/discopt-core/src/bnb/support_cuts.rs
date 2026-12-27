//! Tangents of a convex big-M row where its set is widest (#2914).
//!
//! `|x - c|^2 + M b <= M + 1` keeps `x` in a ball once the binary `b` is 1. The tangents at the
//! solution of the relaxation say nothing of that: there every `b` is a fraction and the row is
//! slack. Those at the ends of the ball in the direction of each variable are bounds on `x` as
//! soon as `b` is 1, so propagation has the ball's box, and where one of several balls is to be
//! chosen the presolve of the MILP joins them to one row per variable.
//!
//! A port of `_support_points_for_rows` of `python/discopt/solvers/oa.py` (#2013), for the rows
//! that gain by it: those with an integer variable that enters them linearly. Every row is a
//! tangent of the whole left side ([`ConvexModel::row_cut`]) and so holds everywhere; the places
//! only decide what it is worth.

use crate::bnb::convex_model::{ConvexModel, Scratch};
use crate::bnb::hull_cuts::HullRow;
use crate::clock;
use crate::clock::Instant;

/// A row with more variables under its functions is left out: it costs two searches for each.
const MAX_CURVED: usize = 16;
/// Values of rows that may be taken, and rows that are made.
const MAX_VALUES: usize = 400_000;
const MAX_ROWS: usize = 4000;
/// Rounds over the variables in the search for the middle of a set. One ends it where the
/// row is a sum of functions of one variable each.
const SWEEPS: usize = 12;
/// How far from the middle a side is looked for where the box has none.
const FAR: f64 = 1e6;
/// A coefficient this small against the row's largest is left out.
const STRAY: f64 = 1e-6;
const GOLDEN: f64 = 0.618_033_988_749_894_9;

/// One row on the slice where its linear variables are at the bound that makes it tightest.
struct Slice<'a> {
    model: &'a ConvexModel,
    row: usize,
    x: Vec<f64>,
    scratch: Scratch,
    values: &'a mut usize,
}

impl Slice<'_> {
    /// By how much the row is missed with `v` for variable `j`; infinite where it is undefined.
    fn at(&mut self, j: usize, v: f64) -> f64 {
        *self.values += 1;
        let old = std::mem::replace(&mut self.x[j], v);
        let miss = (self.model).row_excess(self.row, &self.x, &mut self.scratch);
        self.x[j] = old;
        miss.filter(|m| !m.is_nan()).unwrap_or(f64::INFINITY)
    }

    /// The least value over variable `j` in `lo..hi`.
    fn least(&mut self, j: usize, mut lo: f64, mut hi: f64) -> (f64, f64) {
        let (mut a, mut b) = (hi - GOLDEN * (hi - lo), lo + GOLDEN * (hi - lo));
        let (mut fa, mut fb) = (self.at(j, a), self.at(j, b));
        while hi - lo > 1e-7 * (1.0 + lo.abs().max(hi.abs())) {
            if fa <= fb {
                (hi, b, fb) = (b, a, fa);
                a = hi - GOLDEN * (hi - lo);
                fa = self.at(j, a);
            } else {
                (lo, a, fa) = (a, b, fb);
                b = lo + GOLDEN * (hi - lo);
                fb = self.at(j, b);
            }
        }
        if fa <= fb {
            (a, fa)
        } else {
            (b, fb)
        }
    }

    /// Where the row stops to hold between `from`, where it holds, and `to`.
    fn side(&mut self, j: usize, from: f64, to: f64) -> Option<f64> {
        if self.at(j, to) <= 0.0 {
            return None;
        }
        let (mut inside, mut outside) = (from, to);
        while (outside - inside).abs() > 1e-9 * (1.0 + inside.abs().max(outside.abs())) {
            let mid = 0.5 * inside + 0.5 * outside;
            if mid == inside || mid == outside {
                break;
            }
            if self.at(j, mid) <= 0.0 {
                inside = mid;
            } else {
                outside = mid;
            }
        }
        Some(inside)
    }

    fn tangent(&mut self) -> Option<HullRow> {
        let (_, terms, rhs) = (self.model).row_cut(self.row, &self.x, &mut self.scratch)?;
        Some(self.cleaned(terms, rhs))
    }

    /// The row without the coefficients that are only there because the middle of the set is
    /// not known exactly, each paid for with what it can be worth in the box. A row of one
    /// variable and the binary is a bound to the presolve, and one of three is not.
    fn cleaned(&self, mut terms: Vec<(usize, f64)>, mut rhs: f64) -> HullRow {
        let most = terms.iter().fold(0.0, |m: f64, t| m.max(t.1.abs()));
        terms.retain(|&(j, a)| {
            let far = self.model.lo[j].abs().max(self.model.hi[j].abs());
            let stray = a.abs() <= STRAY * most && far < FAR;
            if stray {
                rhs = (rhs + a.abs() * far * (1.0 + 1e-12)).next_up();
            }
            !stray
        });
        HullRow { terms, rhs }
    }
}

/// The tangents for every row they are meant for, from `base`, a point of the box.
pub(super) fn supports(
    model: &ConvexModel,
    base: &[f64],
    deadline: Option<Instant>,
) -> Vec<HullRow> {
    let mut out = Vec::new();
    let mut values = 0;
    for row in 0..model.rows.len() {
        if out.len() >= MAX_ROWS || values >= MAX_VALUES || clock::over(deadline) {
            break;
        }
        let Some(curved) = switched_row(model, row) else {
            continue;
        };
        let mut x = base[..model.n_vars].to_vec();
        for &(j, a) in &model.rows[row].terms {
            if j < model.n_vars && !curved.contains(&j) {
                let end = if a > 0.0 { model.hi[j] } else { model.lo[j] };
                if end.abs() < FAR {
                    x[j] = end;
                }
            }
        }
        let mut slice = Slice {
            model,
            row,
            x,
            scratch: Scratch::default(),
            values: &mut values,
        };
        let ends = |j: usize, from: f64| (model.lo[j].max(from - FAR), model.hi[j].min(from + FAR));
        let mut miss = f64::INFINITY;
        for _ in 0..SWEEPS {
            let before = miss;
            for &j in &curved {
                let (lo, hi) = ends(j, slice.x[j]);
                (slice.x[j], miss) = slice.least(j, lo, hi);
            }
            if before.is_finite() && before - miss <= 1e-6 * (1.0 + miss.abs()) {
                break;
            }
        }
        if !miss.is_finite() {
            continue;
        }
        if miss > 0.0 {
            // The slice is empty, which this tangent says.
            out.extend(slice.tangent());
            continue;
        }
        for &j in &curved {
            let from = slice.x[j];
            let (lo, hi) = ends(j, from);
            for to in [lo, hi] {
                if let Some(at) = slice.side(j, from, to) {
                    slice.x[j] = at;
                    out.extend(slice.tangent());
                    slice.x[j] = from;
                }
            }
        }
    }
    out
}

/// The variables under the functions of a row that an integer variable outside of them
/// tightens, if they are few.
fn switched_row(model: &ConvexModel, row: usize) -> Option<Vec<usize>> {
    let reads = model.curved_columns(row)?;
    let linear = model.rows[row].terms.iter().filter(|t| t.0 < model.n_vars);
    let mut switches = linear.filter(|&&(j, a)| {
        let end = if a > 0.0 { model.hi[j] } else { model.lo[j] };
        !reads.contains(&j) && end.abs() < FAR && model.integer.contains(&j)
    });
    let few = !reads.is_empty() && reads.len() <= MAX_CURVED;
    (few && switches.next().is_some()).then(|| reads.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::convex_model::Proof;

    /// `(x0 - 3)^2 + x1^2 + 20 b <= 21`, with `b` integer or not.
    fn ball(integer: bool) -> ConvexModel {
        let binary = usize::from(integer);
        let nl = format!(
            "g3 0 1 0\n 3 1 1 0 0\n 1 0\n 0 0\n 2 0 0\n 0 0 0 1\n {binary} 0 0 0 0\n 3 1\n 0 0\n \
             0 0 0 0 0\nC0\no0\no5\nv0\nn2\no5\nv1\nn2\nO0 0\nn0\nr\n1 12\nb\n0 0 9\n0 -5 5\n\
             0 0 1\nk2\n1\n2\nJ0 3\n0 -6\n1 0\n2 20\nG0 1\n0 1\n"
        );
        let repr = crate::nl_parser::parse_nl(&nl).unwrap();
        let (lo, hi) = (vec![0.0, -5.0, 0.0], vec![9.0, 5.0, 1.0]);
        ConvexModel::prove(&repr, &lo, &hi, Proof::default(), None)
            .unwrap()
            .expect("convex")
    }

    /// With `b = 1` the rows are the box around the ball, and no point of the row is cut.
    #[test]
    fn the_rows_give_the_box_of_the_ball() {
        let model = ball(true);
        let rows = supports(&model, &[8.0, -4.0, 0.3], None);
        assert_eq!(rows.len(), 4);
        // How far each of the four sides is out, over the points a row leaves.
        let mut sides = Vec::new();
        for row in &rows {
            let at = |j: usize| {
                row.terms
                    .iter()
                    .filter(|t| t.0 == j)
                    .map(|t| t.1)
                    .sum::<f64>()
            };
            let rhs = row.rhs - at(2);
            let (on, off) = if at(0).abs() > at(1).abs() {
                (0, 1)
            } else {
                (1, 0)
            };
            assert_eq!((at(off), row.terms.len()), (0.0, 2), "{row:?}");
            sides.push((on, at(on) > 0.0, (rhs / at(on) * 1e3).round() / 1e3));
        }
        sides.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(sides[0], (0, false, 2.0));
        assert_eq!(sides[1], (0, true, 4.0));
        assert_eq!((sides[2], sides[3]), ((1, false, -1.0), (1, true, 1.0)));
        let mut points = 0;
        for i in 0..=90 {
            for k in 0..=100 {
                for b in [0.0, 1.0] {
                    let (x, y) = (0.1 * i as f64, -5.0 + 0.1 * k as f64);
                    if (x - 3.0).powi(2) + y * y + 20.0 * b > 21.0 {
                        continue;
                    }
                    points += 1;
                    for row in &rows {
                        let at: f64 = row.terms.iter().map(|&(j, a)| a * [x, y, b][j]).sum();
                        assert!(at <= row.rhs + 1e-7, "{row:?} at {x} {y} {b}");
                    }
                }
            }
        }
        assert!(points > 1000);
        // Nothing switches the row without the integer.
        assert!(supports(&ball(false), &[8.0, -4.0, 0.3], None).is_empty());
    }
}
