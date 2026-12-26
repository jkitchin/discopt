//! Error-free arithmetic for the places where a rounded sum decides validity.
//!
//! A cut, a row side or an integer bound read off a cancelling sum (`1e10 - 1e10 + 1`)
//! is only as good as the last bit of its largest term: at `1e10` that is `2e-6`, which
//! is enough to cut off a feasible point. [`Sum`] carries the rounding along
//! (double-double accumulation), so the result is the exact sum rounded once. It costs
//! several times a plain sum, so callers estimate the plain sum's error first and only
//! switch when it exceeds [`NEGLIGIBLE`]; below it their historical bits are kept.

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
