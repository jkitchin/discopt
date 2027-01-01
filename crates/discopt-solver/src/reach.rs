//! Ends of the variables of a quadratic model, from its rows one after the other.
//!
//! A system in steps, `v_(k+1) = v_k + h (u_k - 0.02 y_k - 0.2 v_k^2)`, gives ends to every state once
//! the first state and the controls have some. Two things make them useful. A variable that stands
//! in a row with its square is read as one function, `v - c v^2`, whose least and greatest value are
//! known exactly: with the two terms read apart the ends drift away from each other at every step. And
//! the rows are gone through in the order of the model and back, which is the order of the steps in
//! both directions, so that each sweep carries an end over all of them.
//!
//! Every operation is rounded outwards. No point of the rows within the given box is lost.

use crate::certificate::near;
use crate::poly::{exact, Poly};
use discopt_core::clock::{self, Instant};
use discopt_core::expr::ConstraintSense;
use num_rational::BigRational;
use num_traits::Zero;

/// Most times that all rows are read, forwards and back.
const SWEEPS: usize = 24;
/// Part of its width by which an end has to move to count.
const MOVED: f64 = 1e-3;
/// Rows that are read between two looks at the clock.
const LOOK: usize = 4096;

/// A closed interval. An end that is open is infinite.
type Ends = (f64, f64);

const ALL: Ends = (f64::NEG_INFINITY, f64::INFINITY);

fn wider((lo, hi): Ends) -> Ends {
    (lo.next_down(), hi.next_up())
}

fn plus(a: Ends, b: Ends) -> Ends {
    wider((a.0 + b.0, a.1 + b.1))
}

fn minus(a: Ends, b: Ends) -> Ends {
    wider((a.0 - b.1, a.1 - b.0))
}

/// `0 * inf` is 0: an end that is open is no value that is taken.
fn times(a: Ends, b: Ends) -> Ends {
    let product = |x: f64, y: f64| if x == 0.0 || y == 0.0 { 0.0 } else { x * y };
    let all = [
        product(a.0, b.0),
        product(a.0, b.1),
        product(a.1, b.0),
        product(a.1, b.1),
    ];
    let lo = all.into_iter().fold(f64::INFINITY, f64::min);
    let hi = all.into_iter().fold(f64::NEG_INFINITY, f64::max);
    wider((lo, hi))
}

/// `a / b`, and everything where `b` may be 0.
fn over(a: Ends, b: Ends) -> Ends {
    if b.0 <= 0.0 && b.1 >= 0.0 {
        return ALL;
    }
    times(a, wider((1.0 / b.1, 1.0 / b.0)))
}

/// What is in both, `None` if nothing is.
fn both(a: Ends, b: Ends) -> Option<Ends> {
    let (lo, hi) = (a.0.max(b.0), a.1.min(b.1));
    (lo <= hi).then_some((lo, hi))
}

/// A number as the doubles around it.
fn around(q: &BigRational) -> Option<Ends> {
    let v = near(q);
    if !v.is_finite() {
        return None;
    }
    // `near` is off by three roundings at most.
    let more = |f: fn(f64) -> f64| (0..4).fold(v, |v, _| f(v));
    Some(match exact(v)? == *q {
        true => (v, v),
        false => (more(f64::next_down), more(f64::next_up)),
    })
}

/// One part of a row.
enum Part {
    /// `a x^2 + b x`.
    Own(usize, Ends, Ends),
    /// `c x y`.
    Product(usize, usize, Ends),
}

impl Part {
    fn range(&self, ends: &[Ends]) -> Ends {
        match *self {
            Part::Own(j, a, b) => own_range(a, b, ends[j]),
            Part::Product(i, j, c) => times(c, times(ends[i], ends[j])),
        }
    }

    /// The ends of its variables for which it can be in `to`; `None` if it cannot.
    fn shrink(&self, to: Ends, ends: &mut [Ends], moved: &mut bool) -> Option<()> {
        match *self {
            Part::Own(j, a, b) => {
                let new = own_inverse(a, b, to, ends[j])?;
                *moved |= set(&mut ends[j], new);
            }
            Part::Product(i, j, c) => {
                let (x, y) = (ends[i], ends[j]);
                *moved |= set(&mut ends[i], both(x, over(to, times(c, y)))?);
                *moved |= set(&mut ends[j], both(y, over(to, times(c, x)))?);
            }
        }
        Some(())
    }
}

/// Writes `new`, a part of `old`, and says whether that is less by enough to count.
fn set(old: &mut Ends, new: Ends) -> bool {
    let (width, was) = (old.1 - old.0, *old);
    *old = new;
    match width.is_finite() {
        true => new.0 > was.0 + MOVED * width || new.1 < was.1 - MOVED * width,
        false => new != was,
    }
}

/// The values of `a x^2 + b x`.
fn own_range(a: Ends, b: Ends, x: Ends) -> Ends {
    if a == (0.0, 0.0) {
        return times(b, x);
    }
    let at = |v: f64| match v.is_finite() {
        true => times((v, v), plus(times(a, (v, v)), b)),
        // The square decides far out.
        false if a.0 > 0.0 => (f64::INFINITY, f64::INFINITY),
        false if a.1 < 0.0 => (f64::NEG_INFINITY, f64::NEG_INFINITY),
        false => ALL,
    };
    let (p, q) = (at(x.0), at(x.1));
    let mut out = (p.0.min(q.0), p.1.max(q.1));
    // In between it is least or greatest where its slope is 0, with `-b^2 / 4 a` there.
    let turn = over(times(b, (-0.5, -0.5)), a);
    if both(turn, x).is_some() {
        let there = over(times(times(b, b), (-0.25, -0.25)), a);
        if a.1 > 0.0 {
            out.0 = out.0.min(there.0);
        }
        if a.0 < 0.0 {
            out.1 = out.1.max(there.1);
        }
    }
    out
}

/// The part of `x` in which `a x^2 + b x` can be in `to`, as one interval.
fn own_inverse(a: Ends, b: Ends, to: Ends, x: Ends) -> Option<Ends> {
    if a == (0.0, 0.0) {
        return both(x, over(to, b));
    }
    if a.0 <= 0.0 && a.1 >= 0.0 {
        return Some(x);
    }
    // `(x + s)^2` is in `to / a + s^2`, with `s = b / 2 a`.
    let s = over(times(b, (0.5, 0.5)), a);
    let square = plus(over(to, a), times(s, s));
    if square.1 < 0.0 {
        return None;
    }
    let root = wider((square.0.max(0.0).sqrt(), square.1.sqrt()));
    let root = (root.0.max(0.0), root.1);
    let right = both(x, minus(root, s));
    let left = both(x, minus((-root.1, -root.0), s));
    match (left, right) {
        (Some(l), Some(r)) => Some((l.0.min(r.0), l.1.max(r.1))),
        (one, other) => one.or(other),
    }
}

/// A row: its parts, and what their sum can be.
struct Row {
    parts: Vec<Part>,
    to: Ends,
}

impl Row {
    fn of(p: &Poly, sense: ConstraintSense, rhs: f64) -> Option<Row> {
        let mut parts: Vec<Part> = Vec::new();
        let mut constant = BigRational::zero();
        let none = (0.0, 0.0);
        for (m, c) in &p.0 {
            let c_ends = around(c)?;
            match m[..] {
                [] => constant = c.clone(),
                [(i, 1), (j, 1)] => parts.push(Part::Product(i, j, c_ends)),
                [(j, power)] if power <= 2 => {
                    let at = parts
                        .iter()
                        .position(|p| matches!(p, Part::Own(i, ..) if *i == j))
                        .unwrap_or_else(|| {
                            parts.push(Part::Own(j, none, none));
                            parts.len() - 1
                        });
                    if let Part::Own(_, a, b) = &mut parts[at] {
                        *(if power == 2 { a } else { b }) = c_ends;
                    }
                }
                _ => return None,
            }
        }
        let side = around(&(exact(rhs)? - constant))?;
        let to = match sense {
            ConstraintSense::Le => (f64::NEG_INFINITY, side.1),
            ConstraintSense::Ge => (side.0, f64::INFINITY),
            ConstraintSense::Eq => side,
        };
        Some(Row { parts, to })
    }

    /// `after` is room for the sums of the last parts.
    fn shrink(&self, ends: &mut [Ends], after: &mut Vec<Ends>, moved: &mut bool) -> Option<()> {
        after.clear();
        after.push((0.0, 0.0));
        for p in self.parts.iter().rev() {
            let last = after[after.len() - 1];
            after.push(plus(last, p.range(ends)));
        }
        let mut before = (0.0, 0.0);
        for p in &self.parts {
            after.pop();
            let rest = plus(before, after[after.len() - 1]);
            p.shrink(minus(self.to, rest), ends, moved)?;
            before = plus(before, p.range(ends));
        }
        Some(())
    }
}

/// The box `lo`, `hi` without what the rows rule out. `None` if they rule out all of it, if a
/// row is not quadratic, or if there was no time to read them.
pub(crate) fn tightened(
    rows: &[(&Poly, ConstraintSense, f64)],
    (lo, hi): (&[f64], &[f64]),
    deadline: Option<Instant>,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let open = |v: f64| if v.abs() < 1e20 { v } else { v * f64::INFINITY };
    let mut ends: Vec<Ends> = lo
        .iter()
        .zip(hi)
        .map(|(&l, &u)| (open(l), open(u)))
        .collect();
    let mut read = Vec::with_capacity(rows.len());
    for (k, &(p, sense, rhs)) in rows.iter().enumerate() {
        if k % LOOK == 0 && clock::over(deadline) {
            return None;
        }
        read.push(Row::of(p, sense, rhs)?);
    }
    let mut after = Vec::new();
    'all: for sweep in 0..SWEEPS {
        let mut moved = false;
        for k in 0..read.len() {
            if k % LOOK == 0 && clock::over(deadline) {
                break 'all;
            }
            let k = if sweep % 2 == 0 {
                k
            } else {
                read.len() - 1 - k
            };
            read[k].shrink(&mut ends, &mut after, &mut moved)?;
        }
        if !moved {
            break;
        }
    }
    Some(ends.into_iter().unzip())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poly(terms: &[(&[(usize, u32)], f64)]) -> Poly {
        let mut p = Poly::default();
        for &(m, c) in terms {
            p.add(m.to_vec(), exact(c).unwrap());
        }
        p
    }

    fn next(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    /// `a x^2 + b x` against its values at many points, in both directions.
    #[test]
    fn one_variable_with_its_square() {
        let (mut r, mut cut) = (4_827_163_u64, 0);
        for _ in 0..4000 {
            let mut of = |w: f64| w * (2.0 * next(&mut r) - 1.0);
            let (a, b) = (of(2.0), of(3.0));
            let (p, q) = (of(4.0), of(4.0));
            let x = (p.min(q), p.max(q));
            let range = own_range((a, a), (b, b), x);
            let (p, q) = (of(20.0), of(20.0));
            let to = (p.min(q), p.max(q));
            let back = own_inverse((a, a), (b, b), to, x);
            let (mut least, mut most) = (f64::INFINITY, f64::NEG_INFINITY);
            for k in 0..=200 {
                let v = x.0 + (x.1 - x.0) * (k as f64 / 200.0);
                let f = a * v * v + b * v;
                (least, most) = (least.min(f), most.max(f));
                if f >= to.0 && f <= to.1 {
                    let (l, u) = back.expect("there is a point");
                    assert!(l <= v + 1e-12 && v <= u + 1e-12, "{v} not in {l} {u}");
                }
            }
            assert!(range.0 <= least + 1e-12 && most <= range.1 + 1e-12);
            // And no wider than it has to be.
            let step = (x.1 - x.0) / 200.0;
            let error = (2.0 * a.abs() * 4.0 + b.abs()) * step + 1e-9;
            assert!(least - range.0 <= error && range.1 - most <= error);
            cut += usize::from(back.is_some_and(|b| b.1 - b.0 < 0.9 * (x.1 - x.0)));
        }
        assert!(cut > 500, "{cut}");
    }

    /// `v_(k+1) = v_k + h (u_k - c v_k^2)` from 0 with `u <= 1` never gets beyond `1 / sqrt(c)`, and
    /// with the two terms apart it would. All ways with controls within their ends stay inside.
    #[test]
    fn a_system_in_steps() {
        let (n, h, c) = (400, 0.05, 0.25);
        // `v` first and then `u`.
        let rows: Vec<Poly> = (0..n)
            .map(|k| {
                poly(&[
                    (&[(k + 1, 1)], 1.0),
                    (&[(k, 1)], -1.0),
                    (&[(k, 2)], h * c),
                    (&[(n + 1 + k, 1)], -h),
                ])
            })
            .collect();
        let rows: Vec<_> = rows.iter().map(|p| (p, ConstraintSense::Eq, 0.0)).collect();
        let mut lo = vec![f64::NEG_INFINITY; 2 * n + 1];
        let mut hi = vec![f64::INFINITY; 2 * n + 1];
        (lo[0], hi[0]) = (0.0, 0.0);
        lo[n + 1..].fill(-0.1);
        hi[n + 1..].fill(1.0);
        let (l, u) = tightened(&rows, (&lo, &hi), None).unwrap();
        assert!(u[n] <= 2.0 + 1e-6 && u[n] > 1.99, "{}", u[n]);
        let mut r = 99_u64;
        for way in 0..200 {
            let mut v = 0.0;
            for k in 0..n {
                let control = match way % 3 {
                    0 => 1.0,
                    1 => -0.1,
                    _ => -0.1 + 1.1 * next(&mut r),
                };
                v += h * (control - c * v * v);
                assert!(l[k + 1] - 1e-9 <= v && v <= u[k + 1] + 1e-9);
            }
        }
    }

    /// Random rows with products through a known point: it stays, and ends do move.
    #[test]
    fn a_planted_point_stays() {
        let (mut r, mut less) = (31_415_926_u64, 0);
        for _ in 0..500 {
            let n = 5;
            let x: Vec<f64> = (0..n).map(|_| 4.0 * next(&mut r) - 2.0).collect();
            let lo: Vec<f64> = x.iter().map(|v| v - 2.0 * next(&mut r)).collect();
            let hi: Vec<f64> = x.iter().map(|v| v + 2.0 * next(&mut r)).collect();
            let mut rows = Vec::new();
            for k in 0..4 {
                let (i, j) = (k, k + 1);
                let c: Vec<f64> = (0..4).map(|_| 2.0 * next(&mut r) - 1.0).collect();
                let p = poly(&[
                    (&[(i, 1), (j, 1)], c[0]),
                    (&[(i, 2)], c[1]),
                    (&[(i, 1)], c[2]),
                    (&[(j, 1)], c[3]),
                ]);
                let v = c[0] * x[i] * x[j] + c[1] * x[i] * x[i] + c[2] * x[i] + c[3] * x[j];
                rows.push((p, [ConstraintSense::Le, ConstraintSense::Ge][k % 2], v));
            }
            let rows: Vec<_> = rows.iter().map(|(p, s, v)| (p, *s, *v)).collect();
            let (l, u) = tightened(&rows, (&lo, &hi), None).expect("the point is there");
            for j in 0..n {
                assert!(l[j] <= x[j] + 1e-9 && x[j] <= u[j] + 1e-9);
                less += usize::from(u[j] - l[j] < 0.9 * (hi[j] - lo[j]));
            }
        }
        assert!(less > 300, "{less}");
    }

    /// Rows that no point holds.
    #[test]
    fn no_point() {
        let p = poly(&[(&[(0, 2)], 1.0), (&[(0, 1)], 2.0), (&[], 3.0)]);
        let rows = [(&p, ConstraintSense::Le, 0.0)];
        let all = (&[f64::NEG_INFINITY][..], &[f64::INFINITY][..]);
        assert!(tightened(&rows, all, None).is_none());
    }
}
