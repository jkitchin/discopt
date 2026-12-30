//! Lines under the polynomials of one variable in the rows of a relaxation (#2953).
//!
//! The relaxation bounds the powers of a polynomial `q(x) = sum_k a_k x^k` one by one, and a
//! power that enters with the wrong sign has no bound at all where the box of `x` is open:
//! `z^3 - 4 z^2` over `z >= 0`. Together they have one. For every slope `s` the least value
//! `m` of `q(x) - s x` over the box gives `q(x) >= s x + m`, which is a row over the columns of
//! the powers. With the slope of `q` at a point where `q` meets its convex envelope the row is
//! exact there, and the LP is free to put it together with the other rows of the model: with
//! `y <= z` it proves the least value of `z^3 - 4 z^2 - y`, where [`ObjFloor`], which looks at
//! each variable alone, sees only that `y` is open.
//!
//! `m` is [`univariate_min`], rounded down, so a row holds whatever the slope is.
//!
//! [`ObjFloor`]: crate::bnb::obj_floor::ObjFloor

use crate::bnb::mccormick_patch::Univariate;
use crate::bnb::obj_floor::univariate_min;
use crate::bnb::spatial_kernel::{EnvTerm, FixedRow, SpatialKernelSpec};
use std::collections::BTreeMap;

/// The LP layer's infinity.
const LP_INF: f64 = 1e20;
/// The highest power read, and the most rows added.
const MAX_POWER: usize = 16;
const MAX_ROWS: usize = 200;

/// `DISCOPT_POLY_CUTS`: add the rows of [`add`] to the root relaxation. Default ON; `0` opts
/// out, for a comparison (performance-plan section 299).
fn enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_POLY_CUTS") {
        Err(_) => true,
        Ok(v) => super::spatial_build::not_zero("DISCOPT_POLY_CUTS", &v),
    })
}

/// The value of `q'` at `x`.
fn slope(q: &[f64], x: f64) -> f64 {
    (1..q.len())
        .rev()
        .fold(0.0, |acc, k| acc * x + k as f64 * q[k])
}

/// Whether every term of `q` is convex over `[lo, hi]`: the tangents of the terms are then
/// those of the sum.
fn termwise_convex(q: &[f64], (lo, hi): (f64, f64)) -> bool {
    (q.iter().enumerate().skip(2)).all(|(k, &a)| match k % 2 {
        0 => a >= 0.0,
        _ => a == 0.0 || (a > 0.0 && lo >= 0.0) || (a < 0.0 && hi <= 0.0),
    })
}

/// Per column, the variable and the power it is of, where it is one: `x_i^p`.
fn powers(spec: &SpatialKernelSpec) -> Vec<Option<(usize, usize)>> {
    let mut power = vec![None; spec.n_cols];
    let mut note = |w: usize, i: usize, p: f64| {
        if i < spec.n_orig && p.fract() == 0.0 && (2.0..=MAX_POWER as f64).contains(&p) {
            power[w] = Some((i, p as usize));
        }
    };
    for t in &spec.terms {
        match *t {
            EnvTerm::Monomial { i, s, p, .. } => note(s, i, f64::from(p)),
            EnvTerm::AffineSquare { j, w, coeff, cst } if coeff == 1.0 && cst == 0.0 => {
                note(w, j, 2.0)
            }
            _ => {}
        }
    }
    for t in &spec.blf_terms {
        if let (true, [i], [1.0], 0.0) = (t.square, &t.a_cols[..], &t.a_coeffs[..], t.a_const) {
            note(t.w, *i, 2.0);
        }
    }
    for t in &spec.uni_terms {
        if let (Univariate::Pow(p), [i], [1.0], 0.0) = (t.atom, &t.cols[..], &t.coeffs[..], t.cst) {
            note(t.w, *i, p);
        }
    }
    power
}

/// Add to `spec` a row for each polynomial of one variable, of two or more powers, in its
/// objective and rows, with the slope the polynomial has at `at`, a point of the model.
/// Returns how many.
pub(super) fn add(spec: &mut SpatialKernelSpec, at: &[f64]) -> usize {
    if !enabled() {
        return 0;
    }
    let power = powers(spec);
    if power.iter().all(Option::is_none) {
        return 0;
    }
    let side = |v: f64| {
        if v.abs() >= LP_INF {
            v.signum() * f64::INFINITY
        } else {
            v
        }
    };
    let mut made = Vec::new();
    let mut under = |entries: &mut dyn Iterator<Item = (usize, f64)>| {
        // Per variable, the columns of its powers with their coefficients.
        let mut parts: BTreeMap<usize, Vec<(usize, usize, f64)>> = BTreeMap::new();
        for (c, a) in entries.filter(|e| e.1 != 0.0) {
            if let Some((i, p)) = power[c] {
                parts.entry(i).or_default().push((c, p, a));
            }
        }
        for (i, part) in parts {
            let b = (side(spec.global_lo[i]), side(spec.global_hi[i]));
            let mut q = vec![0.0; MAX_POWER + 1];
            part.iter().for_each(|&(_, p, a)| q[p] = a);
            // `q` has room for one column of a power.
            let same = (part.iter().enumerate()).any(|(k, e)| part[..k].iter().any(|o| o.1 == e.1));
            if part.len() < 2 || same || termwise_convex(&q, b) || made.len() >= MAX_ROWS {
                continue;
            }
            let s = slope(&q, at[i]);
            q[1] = -s;
            let least = univariate_min(&q, b.0, b.1);
            if !(s.is_finite() && least.is_finite()) {
                continue;
            }
            let mut row = FixedRow {
                cols: part.iter().map(|e| e.0).collect(),
                coeffs: part.iter().map(|e| -e.2).collect(),
                rhs: -least,
            };
            if s != 0.0 {
                row.cols.push(i);
                row.coeffs.push(s);
            }
            made.push(row);
        }
    };
    under(&mut spec.c.iter().copied().enumerate());
    for r in &spec.fixed_rows {
        under(&mut r.cols.iter().copied().zip(r.coeffs.iter().copied()));
    }
    let count = made.len();
    spec.fixed_rows.extend(made);
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `min sum_k a[k] w_k` over `w_k = x^k`, with the box `b` for `x`.
    fn spec(a: &[f64], b: (f64, f64)) -> SpatialKernelSpec {
        let powers: Vec<usize> = (2..a.len()).filter(|&k| a[k] != 0.0).collect();
        let n = 1 + powers.len();
        SpatialKernelSpec {
            n_cols: n,
            n_orig: 1,
            c: std::iter::once(a[1])
                .chain(powers.iter().map(|&k| a[k]))
                .collect(),
            integrality: vec![false; n],
            global_lo: [vec![b.0], vec![-1e20; n - 1]].concat(),
            global_hi: [vec![b.1], vec![1e20; n - 1]].concat(),
            fixed_rows: vec![],
            terms: (powers.iter().enumerate())
                .map(|(j, &k)| EnvTerm::Monomial {
                    i: 0,
                    s: j + 1,
                    p: k as i32,
                    hold_big: true,
                })
                .collect(),
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            uni_terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    /// `coeffs . lift(x) - rhs`, at most 0 where the row holds, and the size of its terms.
    fn residual(row: &FixedRow, spec: &SpatialKernelSpec, x: f64) -> (f64, f64) {
        let at = |c: usize| match c {
            0 => x,
            _ => match spec.terms[c - 1] {
                EnvTerm::Monomial { p, .. } => x.powi(p),
                _ => unreachable!(),
            },
        };
        let terms = row.cols.iter().zip(&row.coeffs).map(|(&c, a)| a * at(c));
        terms.fold((-row.rhs, row.rhs.abs()), |(s, m), t| (s + t, m + t.abs()))
    }

    #[test]
    fn a_row_holds_on_the_whole_box_and_touches_the_polynomial() {
        let mut state = 11u64;
        let mut draw = move || {
            state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut rows, mut touched) = (0, 0);
        for _ in 0..400 {
            let degree = 3 + (draw() * 4.0) as usize;
            let mut a: Vec<f64> = (0..=degree)
                .map(|_| (20.0 * draw() - 10.0).round() / 2.0)
                .collect();
            a[degree] = a[degree].abs() + 0.5;
            let b = match (draw() * 3.0) as usize {
                0 => (0.0, 1e20),
                1 if degree % 2 == 0 => (-1e20, 1e20),
                _ => (-3.0 * draw(), 4.0 * draw()),
            };
            let mut s = spec(&a, b);
            let (from, to) = (b.0.max(-30.0), b.1.min(30.0));
            let at = from + (to - from) * draw() * if b.1 > 1e19 { 0.1 } else { 1.0 };
            let made = add(&mut s, &[at]);
            assert_eq!(made, s.fixed_rows.len());
            for row in &s.fixed_rows {
                rows += 1;
                let mut most = f64::NEG_INFINITY;
                for k in 0..=3000 {
                    let x = from + (to - from) * f64::from(k) / 3000.0;
                    let (r, size) = residual(row, &s, x);
                    assert!(r <= 1e-14 * size, "{a:?} on {b:?} at {x}: {r:e}");
                    most = most.max(r / size.max(1.0));
                }
                touched += usize::from(most > -1e-3);
            }
        }
        assert!(rows > 150 && touched > 9 * rows / 10, "{touched} of {rows}");
    }

    /// Two columns of `x^2` in one row, with equal coefficients too: `q` would count one of
    /// them, and the row then cuts points off, by 74 at worst here.
    #[test]
    fn a_power_with_two_columns_gets_no_row() {
        for (first, second) in [(-4.0, -4.0), (-4.0, 1.0)] {
            let mut s = spec(&[0.0, 0.0, first, 1.0], (0.0, 10.0));
            let (w, square) = (s.n_cols, s.terms[0]);
            let EnvTerm::Monomial { p: 2, hold_big, .. } = square else {
                panic!("{square:?} is no square");
            };
            (s.n_cols, s.c) = (w + 1, [&s.c[..], &[second]].concat());
            s.integrality.push(false);
            s.global_lo.push(-1e20);
            s.global_hi.push(1e20);
            s.terms.push(EnvTerm::Monomial {
                i: 0,
                s: w,
                p: 2,
                hold_big,
            });
            add(&mut s, &[1.0]);
            for row in &s.fixed_rows {
                for k in 0..=1000 {
                    let x = f64::from(k) / 100.0;
                    let (r, size) = residual(row, &s, x);
                    assert!(r <= 1e-14 * size, "{first} {second} at {x}: {r}");
                }
            }
            assert!(s.fixed_rows.is_empty());
        }
    }

    /// Powers that are convex on the box have their own tangents, and a single power that is
    /// not has its secant.
    #[test]
    fn a_polynomial_the_terms_already_bound_gets_none() {
        let none = |a: &[f64], b| add(&mut spec(a, b), &[1.0]) == 0;
        assert!(none(&[0.0, -4.0, 1.0, 2.0], (0.0, 5.0)));
        assert!(none(&[0.0, 1.0, 1.0, -2.0], (-5.0, 0.0)));
        assert!(none(&[0.0, 1.0, -1.0], (-5.0, 5.0)));
        // No line lies below it.
        assert!(none(&[0.0, 0.0, 1.0, 1.0], (-1e20, 1e20)));
        assert!(!none(&[0.0, 0.0, -4.0, 1.0], (0.0, 1e20)));
    }
}
