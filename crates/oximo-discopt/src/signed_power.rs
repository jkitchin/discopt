//! `sign(t) |t|^p` for a constant `p > 0`, with its convex and concave envelopes.
//!
//! The function is odd and increasing. For `p > 1` it is concave left of 0 and convex right
//! of it, for `p < 1` the other way round. On an interval with 0 inside, the convex envelope is
//! the function itself up to or from a point of tangency and a line beyond it.
//!
//! Only the slope of a line comes from that. Its constant is the least of `f(t) - slope t` over
//! the ends of the interval and the points where the derivative is the slope, which makes it an
//! estimator whatever the slope is.

use discopt_solver::Operator;

pub(crate) struct SignedPower {
    p: f64,
    /// The point of tangency of the line through `(-1, f(-1))`, or through `(1, f(1))` where
    /// `p < 1`: at this distance from 0 on the other side.
    touch: f64,
}

impl SignedPower {
    pub(crate) fn new(p: f64) -> Self {
        assert!(p.is_finite() && p > 0.0 && p != 1.0);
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
        SignedPower {
            p,
            touch: 0.5 * (low + high),
        }
    }

    /// The slope of a good line under the function on `[l, u]` near `at`.
    fn slope(&self, l: f64, u: f64, at: f64) -> Option<f64> {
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
}

impl Operator for SignedPower {
    fn value(&self, t: f64) -> f64 {
        if t == 0.0 {
            0.0
        } else {
            t.signum() * t.abs().powf(self.p)
        }
    }

    fn derivative(&self, t: f64) -> f64 {
        self.p * room(t, self.p < 1.0).powf(self.p - 1.0)
    }

    fn second_derivative(&self, t: f64) -> f64 {
        if t == 0.0 {
            return 0.0; // halfway between the two sides
        }
        t.signum() * self.p * (self.p - 1.0) * room(t, self.p < 2.0).powf(self.p - 2.0)
    }

    fn range(&self, lower: f64, upper: f64) -> (f64, f64) {
        (self.value(lower), self.value(upper))
    }

    fn underestimator(&self, l: f64, u: f64, at: f64) -> Option<(f64, f64)> {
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

    fn overestimator(&self, l: f64, u: f64, at: f64) -> Option<(f64, f64)> {
        let (slope, constant) = self.underestimator(-u, -l, -at)?;
        Some((slope, -constant))
    }
}

/// `|t|`, kept off 0 where a power of it has a pole there.
fn room(t: f64, pole: bool) -> f64 {
    t.abs().max(if pole { 1e-12 } else { 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use discopt_solver::check_operator;

    const POWERS: [f64; 9] = [0.2, 1.0 / 3.0, 0.5, 0.9, 1.1, 1.852, 2.0, 3.5, 7.0];
    const ENDS: [f64; 9] = [-40.0, -3.0, -1.0, -1e-3, 0.0, 1e-3, 1.0, 2.5, 30.0];

    fn intervals() -> impl Iterator<Item = (f64, f64)> {
        let at = |i: usize| ENDS[i];
        (0..ENDS.len()).flat_map(move |i| (i + 1..ENDS.len()).map(move |j| (at(i), at(j))))
    }

    #[test]
    fn its_answers_agree_with_its_values() {
        let mut checked = 0;
        for p in POWERS {
            let f = SignedPower::new(p);
            for (l, u) in intervals() {
                // Difference quotients mean nothing across the pole of a derivative.
                let (lo, hi) = (l.min(u), l.max(u));
                if p < 2.0 && lo < 1e-2 && hi > -1e-2 {
                    continue;
                }
                check_operator(&f, l, u, 257).unwrap_or_else(|e| panic!("p {p} [{l}, {u}]: {e}"));
                checked += 1;
            }
        }
        assert!(checked > 100, "{checked}");
    }

    /// A line stays on its side of the function and touches it on the interval; near the point
    /// it was asked for it is no worse than the chords of a fine grid allow.
    #[test]
    fn its_lines_are_the_envelopes() {
        let mut checked = 0;
        for p in POWERS {
            let f = SignedPower::new(p);
            for (l, u) in intervals() {
                let even = (0..=200).map(|k| l + (u - l) * f64::from(k) / 200.0);
                // Where lines touch that would be vertical at 0.
                let near = [1e-3 * l.max(-1.0), 1e-3 * u.min(1.0)];
                let near = near.into_iter().filter(|t| (l..=u).contains(t));
                let grid: Vec<f64> = even.chain(near).collect();
                let scale = f.value(l).abs().max(f.value(u).abs());
                for at in [l, 0.7 * l + 0.3 * u, 0.5 * (l + u), 0.1 * l + 0.9 * u, u] {
                    for below in [true, false] {
                        let line = match below {
                            true => f.underestimator(l, u, at),
                            false => f.overestimator(l, u, at),
                        };
                        let (s, c) = line.expect("a finite interval has a line");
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
            let f = SignedPower::new(p);
            for (l, u) in [
                (-2.0, inf),
                (-inf, 3.0),
                (1.0, inf),
                (-inf, -1.0),
                (-inf, inf),
            ] {
                for at in [-5.0, 0.0, 0.5, 8.0] {
                    let sides = [
                        (f.underestimator(l, u, at), 1.0),
                        (f.overestimator(l, u, at), -1.0),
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
            assert!(f.underestimator(-inf, inf, 0.0).is_none());
        }
        assert!(checked > 100_000, "{checked}");
    }
}
