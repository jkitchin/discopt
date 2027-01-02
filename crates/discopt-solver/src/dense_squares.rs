//! A dense convex square part as a sum of squares with a column each.
//!
//! `x'Q x` with `n` columns has up to `n^2 / 2` products. Where `Q` is convex it is `sum_k d_k (l_k'x)^2` with
//! `r` terms, `r` its rank, by elimination with the largest pivot first. With `z_k = l_k'x` as a column each square
//! has tangents of its own, and `m` tangents on each of `r` squares say as much as `m^r` of the sum
//! (Vielma, Dunning, Huchette and Lubin 2017). The relaxations of a tree with integers need far fewer of them then.
//!
//! The numbers of a model are often rounded, and the products of a data matrix with itself that has
//! fewer rows than columns then have eigenvalues of `-1e-14`: no proof of convexity exists. Elimination
//! finds the squares all the same and leaves that rounding. What is left is counted at its worst on the box of the
//! columns, and comes off the bound.

use crate::logic::{implied_bounds, Lowered, Writer};
use crate::poly::Poly;
use crate::{with_points_moved, SolveOptions};
use discopt_core::bnb::convex_solve::is_convex_with;
use discopt_core::clock::Instant;
use discopt_core::expr::{BinOp, ConstraintSense, ExprNode, ModelRepr, ObjectiveSense, VarType};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use std::sync::Arc;

/// A square part has more products of two columns than this many for each column.
const DENSE: usize = 2;
/// Most columns in one, and most operations to take it apart.
const MOST: usize = 2000;
const WORK: usize = 2_000_000_000;
/// A pivot is a part of the largest number on the diagonal above this, or rounding.
const PIVOT: f64 = 1e-13;
/// What rounding may cost, relative to the largest product on the box.
const LOSS: f64 = 1e-10;
/// And a row, relative to its right side.
const ROW: f64 = 1e-9;
/// The rounding of one operation.
const U: f64 = f64::EPSILON / 2.0;

/// `sum_k d_k (l_k x)^2 + line x + number`, which is off by at most `off` on a box.
struct Parts {
    squares: Vec<(f64, Vec<(usize, f64)>)>,
    line: Vec<(usize, f64)>,
    number: f64,
    off: f64,
}

/// The nearest number, and what it is off by at most.
fn near(c: &BigRational) -> Option<(f64, f64)> {
    let v = c.to_f64().filter(|v| v.is_finite())?;
    Some((v, 2.0 * U * v.abs()))
}

impl Parts {
    /// `sign * p` on a box whose columns are at most `size` in magnitude. `None` if it is not dense, or if more
    /// than `most` is left without a square.
    fn of(p: &Poly, sign: f64, size: &dyn Fn(usize) -> f64, most: f64) -> Option<Self> {
        let (mut line, mut number, mut off) = (Vec::new(), 0.0, 0.0);
        let mut pairs = Vec::new();
        for (m, c) in &p.0 {
            let (v, miss) = near(c)?;
            match m[..] {
                [] => (number, off) = (sign * v, off + miss),
                [(j, 1)] => {
                    line.push((j, sign * v));
                    off += miss * size(j);
                }
                [(j, 2)] => pairs.push((j, j, sign * v)),
                [(i, 1), (j, 1)] => pairs.push((i, j, sign * v)),
                _ => return None,
            }
        }
        let mut of: Vec<usize> = pairs.iter().flat_map(|t| [t.0, t.1]).collect();
        of.sort_unstable();
        of.dedup();
        let n = of.len();
        let mixed = pairs.iter().filter(|t| t.0 != t.1).count();
        if mixed <= DENSE * n || n > MOST {
            return None;
        }
        let at = |j: usize| of.binary_search(&j).expect("a column of a product");
        let mut left = vec![0.0; n * n];
        for &(i, j, v) in &pairs {
            let (i, j) = (at(i), at(j));
            if i == j {
                left[i * n + i] = v;
            } else {
                (left[i * n + j], left[j * n + i]) = (0.5 * v, 0.5 * v);
            }
        }
        // What was added up for each entry, in magnitude.
        let mut sum: Vec<f64> = left.iter().map(|v: &f64| v.abs()).collect();
        let product = |t: &(usize, usize, f64)| t.2.abs() * size(t.0) * size(t.1);
        let most = most.min(LOSS * pairs.iter().map(product).fold(0.0, f64::max));
        let top = (0..n).map(|i| left[i * n + i]).fold(0.0, f64::max);
        let mut squares = Vec::new();
        for _ in 0..n {
            let on = |i: &usize| left[i * n + i];
            let k = (0..n).max_by(|a, b| on(a).total_cmp(&on(b)))?;
            let d = on(&k);
            if d.is_nan() || d <= PIVOT * top {
                break;
            }
            if (squares.len() + 1) * n * n > WORK {
                return None;
            }
            let l: Vec<f64> = left[k * n..k * n + n].iter().map(|v| v / d).collect();
            for (i, &a) in l.iter().enumerate().filter(|t| *t.1 != 0.0) {
                let by = d * a;
                for ((v, s), &b) in (left[i * n..][..n].iter_mut())
                    .zip(&mut sum[i * n..][..n])
                    .zip(&l)
                {
                    *v -= by * b;
                    *s += (by * b).abs();
                }
            }
            squares.push((d, l));
        }
        // Each entry is what is left and the rounding on the way: two for each product, one for each difference.
        let each = (3 * squares.len() + 3) as f64 * U;
        for i in 0..n {
            let row: f64 = (0..n)
                .map(|j| (left[i * n + j].abs() + each * sum[i * n + j], j))
                .filter(|t| t.0 > 0.0)
                .map(|(v, j)| v * size(of[j]))
                .sum();
            if row > 0.0 {
                off += row * size(of[i]);
            }
        }
        off *= 1.0 + 1e-6;
        if squares.is_empty() || off.is_nan() || off > most {
            return None;
        }
        let named = |l: Vec<f64>| -> Vec<(usize, f64)> {
            let all = of.iter().copied().zip(l);
            all.filter(|t| t.1 != 0.0).collect()
        };
        Some(Parts {
            squares: squares.into_iter().map(|(d, l)| (d, named(l))).collect(),
            line,
            number,
            off,
        })
    }
}

/// A model whose dense squares have a column each.
pub(crate) struct Squares {
    pub(crate) lowered: Lowered,
    forms: Arc<Vec<Vec<(usize, f64)>>>,
    /// Products of two columns before, and what the bound lost.
    pub(crate) products: usize,
    pub(crate) off: f64,
}

impl Squares {
    /// `None` where `model` has no such part, or is not proven convex with the squares.
    pub(crate) fn of(
        model: &ModelRepr,
        opts: &SolveOptions,
        deadline: Option<Instant>,
    ) -> Option<Self> {
        if !opts.extra.dense_squares || model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        // A tree needs them, not a single local solve.
        if model
            .variables
            .iter()
            .all(|v| v.var_type == VarType::Continuous)
        {
            return None;
        }
        let plain = |j: usize| Poly::line(j, BigRational::one(), BigRational::zero());
        let read = |id| {
            let form = model.arena.quadratic_form(id, MOST * MOST)?;
            let mixed = form.quadratic.iter().filter(|t| t.0 .0 != t.0 .1).count();
            (mixed > DENSE).then(|| Poly::of(model, id, &plain))?
        };
        let mut bodies = vec![(None, model.objective_sense == ObjectiveSense::Minimize)];
        bodies.extend(
            (model.constraints.iter().enumerate()).filter_map(|(k, c)| match c.sense {
                ConstraintSense::Le => Some((Some(k), true)),
                ConstraintSense::Ge => Some((Some(k), false)),
                ConstraintSense::Eq => None,
            }),
        );
        let (mut bounds, mut w) = (None, None);
        let (mut forms, mut products, mut lost) = (Vec::new(), 0, 0.0);
        for (k, up) in bodies {
            let body = k.map_or(model.objective, |k: usize| model.constraints[k].body);
            let Some(p) = read(body) else {
                continue;
            };
            let ends = bounds.get_or_insert_with(|| implied_bounds(model, deadline));
            let size = |j: usize| ends[j].0.abs().max(ends[j].1.abs());
            let most = match k {
                None => f64::INFINITY,
                Some(k) => ROW * model.constraints[k].rhs.abs().max(1.0),
            };
            let sign = if up { 1.0 } else { -1.0 };
            let Some(parts) = Parts::of(&p, sign, &size, most) else {
                continue;
            };
            let w = w.get_or_insert_with(|| Writer::new(model.clone()));
            products += p.0.keys().filter(|m| m.len() == 2).count();
            let mut terms = Vec::new();
            for (d, l) in parts.squares {
                let z = w.column(
                    "square",
                    VarType::Continuous,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                );
                let mut row = l.clone();
                row.push((z, -1.0));
                w.row(&row, 0.0, 0.0, "square");
                let base = w.sum(&[(z, 1.0)], 0.0);
                let arena = &mut w.model.arena;
                let two = arena.add(ExprNode::Constant(2.0));
                let square = arena.add(ExprNode::BinaryOp {
                    op: BinOp::Pow,
                    left: base,
                    right: two,
                });
                terms.push(crate::model::scaled(arena, sign * d, square));
                forms.push(l);
            }
            // Below the body, or above it where that is what its side asks for.
            let number = (parts.number - parts.off).next_down();
            let line: Vec<(usize, f64)> = parts.line.iter().map(|&(j, c)| (j, sign * c)).collect();
            terms.push(w.sum(&line, sign * number));
            let body = crate::model::sum_of(&mut w.model.arena, terms);
            match k {
                None => (w.model.objective, lost) = (body, parts.off),
                Some(k) => w.model.constraints[k].body = body,
            }
        }
        let full = w?.model;
        // Beside rows that are not convex the tree splits the columns anyhow, and more of them cost more.
        if !is_convex_with(&full, opts.extra, deadline) {
            return None;
        }
        Some(Squares {
            lowered: Lowered::rewritten(model.clone(), full),
            forms: Arc::new(forms),
            products,
            off: lost,
        })
    }

    pub(crate) fn count(&self) -> usize {
        self.forms.len()
    }

    /// `opts` with the caller's points in the columns of the rewritten model.
    pub(crate) fn with_points(&self, opts: SolveOptions) -> SolveOptions {
        let forms = Arc::clone(&self.forms);
        with_points_moved(opts, self.lowered.base().n_vars, move |mut x| {
            let value = |l: &Vec<(usize, f64)>| l.iter().map(|&(j, c)| c * x[j]).sum::<f64>();
            let z: Vec<f64> = forms.iter().map(value).collect();
            x.extend(z);
            x
        })
    }
}

#[cfg(test)]
#[path = "dense_squares_tests.rs"]
mod tests;
