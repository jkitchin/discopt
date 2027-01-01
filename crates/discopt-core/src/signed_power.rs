//! `sign(t) |t|^p` for a constant `p > 0`, with its convex and concave envelopes.
//!
//! The function is odd and increasing. For `p > 1` it is concave left of 0 and convex right
//! of it, for `p < 1` the other way round. On an interval with 0 inside, the convex envelope is
//! the function itself up to or from a point of tangency and a line beyond it.
//!
//! Only the slope of a line comes from that. Its constant is the least of `f(t) - slope t` over
//! the ends of the interval and the points where the derivative is the slope, which makes it an
//! estimator whatever the slope is.

use crate::bnb::mccormick_patch::Curv;
use crate::presolve::directed::{lib_down, lib_up};
use std::hash::{Hash, Hasher};

/// See the module.
#[derive(Clone, Copy, Debug)]
pub struct SignedPower {
    p: f64,
    /// The point of tangency of the line through `(-1, f(-1))`, or through `(1, f(1))` where
    /// `p < 1`: at this distance from 0 on the other side.
    touch: f64,
}

/// Two of them are one function where the exponents are equal.
impl PartialEq for SignedPower {
    fn eq(&self, other: &Self) -> bool {
        self.p == other.p
    }
}

/// The exponent is a number.
impl Eq for SignedPower {}

impl Hash for SignedPower {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.p.to_bits().hash(state);
    }
}

impl SignedPower {
    /// `sign(t) |t|^p`, or `None` where `p` is not positive and finite, or 1, which makes it
    /// the argument itself.
    pub fn new(p: f64) -> Option<Self> {
        if !(p.is_finite() && p > 0.0 && p != 1.0) {
            return None;
        }
        // `p k^(p-1) (k+1) = k^p + 1`, by bisection. The two sides cross once in (0, 1).
        let excess = |k: f64| (p - 1.0) * k.powf(p) + p * k.powf(p - 1.0) - 1.0;
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..80 {
            let mid = 0.5 * (low + high);
            if (excess(mid) < 0.0) == (p > 1.0) {
                low = mid;
            } else {
                high = mid;
            }
        }
        let touch = 0.5 * (low + high);
        Some(SignedPower { p, touch })
    }

    /// The exponent.
    pub fn exponent(self) -> f64 {
        self.p
    }

    /// The value at `t`.
    pub fn value(self, t: f64) -> f64 {
        if t == 0.0 {
            0.0
        } else {
            t.signum() * t.abs().powf(self.p)
        }
    }

    /// The derivative at `t`, infinite at 0 for `p < 1`.
    pub fn derivative(self, t: f64) -> f64 {
        self.p * t.abs().powf(self.p - 1.0)
    }

    /// The second derivative at `t`; 0 at 0, halfway between the two sides.
    pub fn second_derivative(self, t: f64) -> f64 {
        if t == 0.0 {
            return 0.0;
        }
        t.signum() * self.p * (self.p - 1.0) * t.abs().powf(self.p - 2.0)
    }

    /// The `t` whose value is `y`, but for rounding.
    pub fn inverse(self, y: f64) -> f64 {
        y.signum() * y.abs().powf(1.0 / self.p)
    }

    /// Curvature over `[lo, hi]`, or `None` with 0 inside.
    pub fn curvature(self, lo: f64, hi: f64) -> Option<Curv> {
        let (right, left) = match self.p > 1.0 {
            true => (Curv::Convex, Curv::Concave),
            false => (Curv::Concave, Curv::Convex),
        };
        if lo >= 0.0 {
            Some(right)
        } else if hi <= 0.0 {
            Some(left)
        } else {
            None
        }
    }

    /// An interval that holds the values over `[lo, hi]`.
    pub fn range(self, lo: f64, hi: f64) -> (f64, f64) {
        // At a finite `t` a value of 0 or infinity is one too small or too large to write.
        let down = |t: f64| match t {
            0.0 => 0.0,
            t if t > 0.0 => lib_down(self.value(t)).max(0.0),
            t => lib_down(self.value(t)),
        };
        let up = |t: f64| match t {
            0.0 => 0.0,
            t if t < 0.0 => lib_up(self.value(t)).min(0.0),
            t => lib_up(self.value(t)),
        };
        let low = if lo == f64::INFINITY { lo } else { down(lo) };
        let high = if hi == f64::NEG_INFINITY { hi } else { up(hi) };
        (low, high)
    }

    /// The slope of a good line under the function on `[l, u]` near `at`.
    fn slope(self, l: f64, u: f64, at: f64) -> Option<f64> {
        let chord = |a: f64, b: f64| (self.value(b) - self.value(a)) / (b - a);
        if self.p > 1.0 {
            if l == f64::NEG_INFINITY {
                return None; // it falls faster than any line
            }
            // Convex from here on.
            let from = if l < 0.0 { -l * self.touch } else { l };
            Some(match from >= u {
                true => chord(l, u),
                false => self.derivative(at.max(from)),
            })
        } else {
            if u == f64::INFINITY {
                return l.is_finite().then_some(0.0);
            }
            // Convex up to here.
            let to = if u > 0.0 { -u * self.touch } else { u };
            Some(match to <= l {
                true => chord(l, u),
                // The slope at 0 is infinite.
                false if to == 0.0 => self.derivative(at.min(1e-3 * l.max(-1.0))),
                false => self.derivative(at.min(to)),
            })
        }
    }

    /// A line `(slope, constant)` under the function on `[l, u]`, or over it where `below` is
    /// false, as close to it near `at` as a line can be; `None` where there is none. It is exact
    /// but for rounding.
    pub fn line(self, below: bool, l: f64, u: f64, at: f64) -> Option<(f64, f64)> {
        if !below {
            let (slope, constant) = self.line(true, -u, -l, -at)?;
            return Some((slope, -constant));
        }
        if l == u {
            return Some((0.0, self.value(l)));
        }
        let slope = self.slope(l, u, at.clamp(l, u))?;
        let flat = (slope / self.p).powf(1.0 / (self.p - 1.0));
        let constant = [l, u, -flat, flat]
            .into_iter()
            .filter(|t| t.is_finite() && l <= *t && *t <= u)
            .map(|t| self.value(t) - slope * t)
            .fold(f64::INFINITY, f64::min);
        (slope.is_finite() && constant.is_finite()).then_some((slope, constant))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POWERS: [f64; 9] = [0.2, 1.0 / 3.0, 0.5, 0.9, 1.1, 1.852, 2.0, 3.5, 7.0];
    const ENDS: [f64; 9] = [-40.0, -3.0, -1.0, -1e-3, 0.0, 1e-3, 1.0, 2.5, 30.0];

    fn of(p: f64) -> SignedPower {
        SignedPower::new(p).expect("an exponent that has a function")
    }

    fn intervals() -> impl Iterator<Item = (f64, f64)> {
        let at = |i: usize| ENDS[i];
        (0..ENDS.len()).flat_map(move |i| (i + 1..ENDS.len()).map(move |j| (at(i), at(j))))
    }

    #[test]
    fn an_exponent_is_positive_and_not_one() {
        for p in [0.0, 1.0, -2.0, f64::INFINITY, f64::NAN] {
            assert!(SignedPower::new(p).is_none(), "{p}");
        }
        assert_eq!(of(0.5), of(0.5));
        assert_ne!(of(0.5), of(2.0));
    }

    #[test]
    fn its_answers_agree_with_its_values() {
        let mut checked = 0;
        for p in POWERS {
            let f = of(p);
            for (l, u) in intervals() {
                let (low, high) = f.range(l, u);
                let mut last: Option<f64> = None;
                for k in 0..=100 {
                    let t = (l + (u - l) * f64::from(k) / 100.0).min(u);
                    let v = f.value(t);
                    assert!(low <= v && v <= high, "p {p} [{l}, {u}] {t}");
                    assert!((f.inverse(v) - t).abs() <= 1e-12 * t.abs(), "p {p} {t}");
                    let d = f.derivative(t);
                    match (f.curvature(l, u), last) {
                        (Some(Curv::Convex), Some(before)) => assert!(d >= before, "p {p} {t}"),
                        (Some(Curv::Concave), Some(before)) => assert!(d <= before, "p {p} {t}"),
                        (c, _) => assert!(c.is_some() || (l < 0.0 && 0.0 < u), "p {p} {t}"),
                    }
                    last = Some(d);
                    if t.abs() > 1e-2 {
                        let h = 1e-6 * t.abs();
                        let near = |got: f64, f: &dyn Fn(f64) -> f64| {
                            let quotient = (f(t + h) - f(t - h)) / (2.0 * h);
                            assert!((got - quotient).abs() <= 1e-6 * got.abs(), "p {p} {t}");
                        };
                        near(d, &|t| f.value(t));
                        if p != 2.0 {
                            near(f.second_derivative(t), &|t| f.derivative(t));
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 20_000, "{checked}");
        // Values that are too small or too large for a number.
        let f = of(3.5);
        assert!(f.range(1e-200, 1e200).0 == 0.0 && f.range(1e-300, 1e-200).1 > 0.0);
        assert_eq!(f.range(1e200, f64::INFINITY), (f64::MAX, f64::INFINITY));
        assert_eq!(f.range(f64::NEG_INFINITY, 0.0), (f64::NEG_INFINITY, 0.0));
    }

    /// A line stays on its side of the function and touches it on the interval; near the point
    /// it was asked for it is no worse than the chords of a fine grid allow.
    #[test]
    fn its_lines_are_the_envelopes() {
        let mut checked = 0;
        for p in POWERS {
            let f = of(p);
            for (l, u) in intervals() {
                let even = (0..=200).map(|k| l + (u - l) * f64::from(k) / 200.0);
                // Where lines touch that would be vertical at 0.
                let near = [1e-3 * l.max(-1.0), 1e-3 * u.min(1.0)];
                let near = near.into_iter().filter(|t| (l..=u).contains(t));
                let grid: Vec<f64> = even.chain(near).collect();
                let scale = f.value(l).abs().max(f.value(u).abs());
                for at in [l, 0.7 * l + 0.3 * u, 0.5 * (l + u), 0.1 * l + 0.9 * u, u] {
                    for below in [true, false] {
                        let (s, c) = f
                            .line(below, l, u, at)
                            .expect("a finite interval has a line");
                        let side = if below { 1.0 } else { -1.0 };
                        let gap = |t: f64| side * (f.value(t) - (s * t + c));
                        let least = grid.iter().map(|&t| gap(t)).fold(f64::INFINITY, f64::min);
                        assert!(least >= -1e-12 * scale, "p {p} [{l}, {u}] at {at}: {least}");
                        assert!(least <= 1e-2 * scale, "p {p} [{l}, {u}] at {at}: {least}");
                        // The envelope at `at` is a chord over it, at most.
                        let envelope = |t: f64| {
                            let left = grid.iter().filter(|a| **a <= t);
                            left.flat_map(|&a| {
                                grid.iter().filter(move |b| **b > t).map(move |&b| (a, b))
                            })
                            .map(|(a, b)| {
                                let share = (t - a) / (b - a);
                                side * ((1.0 - share) * f.value(a) + share * f.value(b))
                            })
                            .fold(f64::INFINITY, f64::min)
                        };
                        if l < at && at < u && (p > 1.0 || at.abs() > 0.05 * (u - l)) {
                            let missed = envelope(at) - side * (s * at + c);
                            assert!(missed <= 2e-2 * scale, "p {p} [{l}, {u}] at {at}: {missed}");
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, POWERS.len() * 36 * 10);
    }

    #[test]
    fn open_intervals_have_lines_where_there_are_any() {
        let inf = f64::INFINITY;
        let mut checked = 0;
        for p in POWERS {
            let f = of(p);
            for (l, u) in [
                (-2.0, inf),
                (-inf, 3.0),
                (1.0, inf),
                (-inf, -1.0),
                (-inf, inf),
            ] {
                for at in [-5.0, 0.0, 0.5, 8.0] {
                    let sides = [
                        (f.line(true, l, u, at), 1.0),
                        (f.line(false, l, u, at), -1.0),
                    ];
                    for (line, side) in sides {
                        let Some((s, c)) = line else { continue };
                        for k in -3000..=3000 {
                            let t = f64::from(k).powi(3) * 1e-6;
                            if l <= t && t <= u {
                                let gap = side * (f.value(t) - (s * t + c));
                                let size = f.value(t).abs().max(1.0);
                                assert!(
                                    gap >= -1e-9 * size,
                                    "p {p} [{l}, {u}] at {at}, {t}: {gap}"
                                );
                                checked += 1;
                            }
                        }
                    }
                }
            }
            assert!(f.line(true, -inf, inf, 0.0).is_none());
        }
        assert!(checked > 100_000, "{checked}");
    }
}
