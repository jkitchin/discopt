//! Error-free arithmetic for the places where a rounded sum decides validity.
//!
//! A cut, a row side or an integer bound read off a cancelling sum (`1e10 - 1e10 + 1`)
//! is only as good as the last bit of its largest term: at `1e10` that is `2e-6`, which
//! is enough to cut off a feasible point. [`Sum`] carries the rounding along
//! (double-double accumulation), so the result is the exact sum rounded once. It costs
//! several times a plain sum, so callers estimate the plain sum's error first and only
//! switch when it exceeds [`NEGLIGIBLE`]; below it their historical bits are kept.

use crate::bnb::point_check::is_decimal;

/// An absolute error no caller acts on: far below the `1e-9` the LP itself is solved to.
pub(crate) const NEGLIGIBLE: f64 = 1e-10;

/// `(s, e)` with `s = fl(a + b)` and `a + b = s + e` exactly (Knuth's TwoSum).
#[inline]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `(p, e)` with `p = fl(a * b)` and `a * b = p + e` exactly (FMA).
#[inline]
pub(crate) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// A double-double accumulator: the exact value is `hi + lo` up to `~1e-32` of the
/// terms' magnitude.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Sum {
    /// The value, rounded to nearest.
    pub hi: f64,
    /// What `hi` rounded off.
    pub lo: f64,
}

impl Sum {
    pub fn new(v: f64) -> Sum {
        Sum { hi: v, lo: 0.0 }
    }

    /// Add `a * b`.
    #[inline]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        let (p, pe) = two_prod(a, b);
        let (s, t) = two_sum(self.hi, p);
        let (h, l) = two_sum(s, t + (self.lo + pe));
        self.hi = h;
        self.lo = l;
    }
}

/// What a row's constant, or its factor of one column, is the sum of: products of two
/// numbers each.
#[derive(Clone, Copy)]
pub(crate) struct Parts {
    /// The sum as floating point has it, in the order the parts came in.
    pub plain: f64,
    pub exact: Sum,
    /// Sum of the sizes of the parts,
    pub size: f64,
    /// and of those with a decimal number in them, whose last digit is a rounding.
    pub decimals: f64,
    /// A power of two that every part is a multiple of; 0 if a product was rounded.
    unit: f64,
    count: u32,
}

impl Default for Parts {
    /// No parts.
    fn default() -> Self {
        Parts {
            plain: 0.0,
            exact: Sum::default(),
            size: 0.0,
            decimals: 0.0,
            unit: f64::INFINITY,
            count: 0,
        }
    }
}

impl Parts {
    /// The one part `a * b`.
    pub fn of(a: f64, b: f64) -> Self {
        let mut parts = Parts::default();
        parts.add(a, b);
        parts
    }

    pub fn add(&mut self, a: f64, b: f64) {
        let (p, lost) = two_prod(a, b);
        if p == 0.0 && lost == 0.0 {
            return;
        }
        self.plain += p;
        self.exact.add_prod(a, b);
        self.size += p.abs();
        if is_decimal(a) || is_decimal(b) {
            self.decimals += p.abs();
        }
        let unit = if lost == 0.0 { last_place(p) } else { 0.0 };
        self.unit = self.unit.min(unit);
        self.count += 1;
    }

    /// Most that floating point, adding the parts in any order, is off by.
    pub fn rounds(&self) -> f64 {
        const MANTISSA: f64 = (1u64 << 53) as f64;
        if self.count < 2 || self.size < self.unit * MANTISSA {
            0.0
        } else {
            f64::from(self.count) * f64::EPSILON * self.size
        }
    }

    /// Whether that may be more than 1e-10 of the sum, as where large parts cancel.
    pub fn cancels(&self) -> bool {
        self.rounds() > NEGLIGIBLE * self.exact.hi.abs()
    }

    /// Whether the parts are exact and no number is their sum, as with `2^60 + 1`.
    pub fn unwritable(&self) -> bool {
        self.decimals == 0.0 && self.exact.lo != 0.0
    }

    /// The sum as a file has it: exact, but for the roundings of decimals.
    pub fn written(&self) -> f64 {
        if self.decimals == 0.0 {
            self.exact.hi
        } else {
            self.plain
        }
    }

    /// The sum as a factor of a column.
    pub fn factor(&self) -> f64 {
        if self.cancels() {
            self.exact.hi
        } else {
            self.plain
        }
    }

    /// The sum as a number of a row.
    pub fn number(&self) -> f64 {
        if self.rounds() > NEGLIGIBLE {
            self.exact.hi
        } else {
            self.plain
        }
    }

    /// What the decimal numbers leave open of the sum: a few roundings of each.
    pub fn open(&self) -> f64 {
        2.0 * f64::EPSILON * self.decimals
    }
}

/// The largest power of two that `v` is a multiple of, or 0 for a subnormal.
fn last_place(v: f64) -> f64 {
    if !v.is_normal() {
        return 0.0;
    }
    let bits = v.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1075;
    2f64.powi(exponent + (bits.trailing_zeros() as i32).min(52))
}

/// `*acc += a * b` in plain floats, returning a bound on the rounding this committed.
/// Exact products and sums (integer data) return 0.
#[inline]
pub(crate) fn add_prod_err(acc: &mut f64, a: f64, b: f64) -> f64 {
    let (p, pe) = two_prod(a, b);
    let (s, se) = two_sum(*acc, p);
    *acc = s;
    pe.abs() + se.abs()
}

/// `max(|l|, |u|)` when both bounds are finite in this layer's sense (`1e20` is the
/// unbounded sentinel), else `None`.
#[inline]
pub(crate) fn finite_reach(l: f64, u: f64) -> Option<f64> {
    let r = l.abs().max(u.abs());
    (r < 1e20).then_some(r)
}

/// A coefficient of a `≤` row that stands for one up to `err` away, on a column in `[l, u]`.
///
/// Where the column has two ends, `rhs` pays for the difference. Where it has one, the
/// coefficient moves to the side on which the row stays valid however far the column is:
/// `0.3333333333333333 x ≤ 1` for a third of `x` becomes `0.33333333333333326 x ≤ 1` for
/// `x ≥ 0`, as at `x = 3e16` the first number is `0.55` off. `None` for a column without ends, on
/// which no side is valid everywhere (#3054).
pub(crate) fn within_err(v: f64, err: f64, (l, u): (f64, f64), rhs: &mut f64) -> Option<f64> {
    if err == 0.0 {
        return Some(v);
    }
    let (moved, end) = match (l > -1e20, u < 1e20) {
        (true, true) => (v, l.abs().max(u.abs())),
        (true, false) => ((v - err).next_down(), l.abs()),
        (false, true) => ((v + err).next_up(), u.abs()),
        (false, false) => return None,
    };
    let charge = (err + (moved - v).abs()) * end;
    if charge > NEGLIGIBLE {
        *rhs += charge;
    }
    Some(moved)
}

/// [`within_err`] for a `≥` row.
pub(crate) fn within_err_ge(v: f64, err: f64, ends: (f64, f64), rhs: &mut f64) -> Option<f64> {
    let mut le = -*rhs;
    let v = -within_err(-v, err, ends, &mut le)?;
    *rhs = -le;
    Some(v)
}

/// How far an integer column's bound may lie from the integer it stands for.
const WHOLE_TOL: f64 = 1e-6;

/// The box `[l, u]` with each integer column's bound within [`WHOLE_TOL`] of an integer
/// moved to that integer, for a separator that rounds. No integer point is lost: the
/// integers up to `6 - 5e-7` and those up to `6 + 5e-7` are all up to 6.
///
/// Rounding a shift from the bound as it stands is a different thing and not valid:
/// `6 - 5e-7 - x` is no integer at `x = 5`, and a c-MIR cut that took it for one removed
/// that point (a tightened bound of 5.9999990647 made the spatial search certify -0.013
/// where -0.99996 is attained).
pub(crate) fn whole_bounds(l: &[f64], u: &[f64], is_int: &[bool]) -> (Vec<f64>, Vec<f64>) {
    let moved = |v: &[f64]| -> Vec<f64> {
        let one = |(j, &b): (usize, &f64)| {
            let whole = is_int.get(j).copied().unwrap_or(false);
            if whole && (b - b.round()).abs() <= WHOLE_TOL {
                b.round()
            } else {
                b
            }
        };
        v.iter().enumerate().map(one).collect()
    };
    (moved(l), moved(u))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_that_cancel_are_told_from_parts_that_do_not() {
        let of = |parts: &[(f64, f64)]| {
            let mut sum = Parts::default();
            parts.iter().for_each(|&(a, b)| sum.add(a, b));
            sum
        };
        let big = 2f64.powi(60);
        // Added up from the left, 0.
        let lost = of(&[(-2.0, 1.0), (big, 1.0), (-1.0, big)]);
        assert_eq!(
            (lost.plain, lost.factor(), lost.cancels()),
            (0.0, -2.0, true)
        );
        // Whole numbers within 2^53, in any order.
        let whole = of(&[(3e12 - 2.0, 1.0), (-3e12, 1.0)]);
        assert_eq!((whole.factor(), whole.cancels()), (-2.0, false));
        assert_eq!((whole.rounds(), whole.open()), (0.0, 0.0));
        // Decimals that were to cancel are within what their last digits leave open.
        let dust = of(&[(1.0, 1.0), (-0.95, 1.0), (-1.0, 0.05)]);
        assert!(dust.factor() != 0.0 && dust.factor().abs() <= dust.open());
        // One part, or parts of one sign, lose nothing that counts.
        for kept in [of(&[(0.1, 0.3)]), of(&[(0.1, 1.0), (0.2, 1.0)])] {
            assert!(!kept.cancels());
            assert_eq!(kept.factor(), kept.plain);
        }
        // An exact zero is one.
        assert!(!of(&[(7.0, 1.0), (-7.0, 1.0)]).cancels());
        // Whole numbers whose sum is no number; one that is a number only at the end;
        // decimals, which are rounded themselves.
        let edge = 2f64.powi(53);
        assert!(of(&[(big, 1.0), (1.0, 1.0)]).unwritable());
        let late = of(&[(edge, 1.0), (1.0, 1.0), (1.0, 1.0)]);
        assert_eq!((late.written(), late.unwritable()), (edge + 2.0, false));
        let tenths = of(&[(0.1, 1.0), (0.2, 1.0)]);
        assert_eq!((tenths.written(), tenths.unwritable()), (0.1 + 0.2, false));
    }

    #[test]
    fn a_cancelling_sum_keeps_its_small_terms() {
        let terms = [(0.1, 1e17), (3.0, 0.25), (-0.1, 1e17), (1e-9, 1.0)];
        let mut s = Sum::default();
        let mut plain = 0.0;
        for (a, b) in terms {
            s.add_prod(a, b);
            plain += a * b;
        }
        assert_eq!(s.hi, 0.75 + 1e-9);
        assert_ne!(plain, s.hi, "the terms must be ones a plain sum loses");
    }
}
