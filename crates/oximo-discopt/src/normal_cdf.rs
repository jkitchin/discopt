//! The logarithm of the distribution function of the standard normal distribution.
//!
//! The solver has `erf`, but `(1 + erf(t / sqrt(2))) / 2` is a difference of two numbers near 1
//! for `t < 0`: it has ten digits at -5, none at -8 and is 0 from -8.4 down, where the function
//! goes on to 1e-323 at -38. That is nothing in a sum and everything in a logarithm, a quotient
//! or a root. Those are written with the function here, which is concave, and whose values are
//! of a size that lines can follow.

use discopt_solver::Operator;
use oximo_expr::UnaryOp;
use std::f64::consts::TAU;

/// It rises from `-inf` to 0.
pub(crate) struct LogNormalCdf;

/// From here down the value is that of the asymptotic series, long before the function itself
/// is too small for a number.
const SERIES: f64 = -30.0;

impl LogNormalCdf {
    /// `f(t) = density(t) / -t * series(t)`, to the last digit for `t <= SERIES`.
    fn series(t: f64) -> f64 {
        let x = 1.0 / (t * t);
        (1..=8)
            .rev()
            .fold(1.0, |s, k| 1.0 - f64::from(2 * k - 1) * x * s)
    }
}

impl Operator for LogNormalCdf {
    fn value(&self, t: f64) -> f64 {
        if t > SERIES {
            return UnaryOp::NormCdf.apply(t).ln();
        }
        -0.5 * t * t - (-t * TAU.sqrt()).ln() + Self::series(t).ln()
    }

    fn derivative(&self, t: f64) -> f64 {
        if t > SERIES {
            return (-0.5 * t * t).exp() / TAU.sqrt() / UnaryOp::NormCdf.apply(t);
        }
        -t / Self::series(t)
    }

    fn second_derivative(&self, t: f64) -> f64 {
        let slope = self.derivative(t);
        -slope * (t + slope)
    }

    fn range(&self, lower: f64, upper: f64) -> (f64, f64) {
        (self.value(lower), self.value(upper))
    }

    /// The chord.
    fn underestimator(&self, l: f64, u: f64, _at: f64) -> Option<(f64, f64)> {
        let (low, high) = self.range(l, u);
        if l == f64::NEG_INFINITY {
            return None; // it falls faster than any line
        }
        if u == f64::INFINITY || l == u {
            return Some((0.0, low));
        }
        let slope = (high - low) / (u - l);
        Some((slope, (low - slope * l).min(high - slope * u)))
    }

    /// The tangent.
    fn overestimator(&self, l: f64, u: f64, at: f64) -> Option<(f64, f64)> {
        let at = at.clamp(l, u);
        let slope = self.derivative(at);
        let constant = self.value(at) - slope * at;
        (slope.is_finite() && constant.is_finite()).then_some((slope, constant))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use discopt_solver::check_operator;

    #[test]
    fn its_lines_and_values_agree_with_known_ones() {
        let f = LogNormalCdf;
        // By a continued fraction, with 60 digits.
        let known = [
            (-100.0, -5_005.524_208_694_205),
            (-40.0, -804.608_442_013_753_8),
            (-30.0, -454.321_243_956_343_2),
            (-29.999, -454.291_211_196_123_87),
            (-5.0, -15.064_998_393_988_725),
            (1.0, -0.172_753_779_023_449_88),
        ];
        for (t, v) in known {
            assert!((f.value(t) / v - 1.0).abs() < 1e-13, "{t}: {}", f.value(t));
        }
        let ends = [-1e3, -60.0, -31.0, -29.0, -8.0, -1.0, 0.0, 2.0, 7.0];
        let (mut checked, inf) = (0, f64::INFINITY);
        for (i, &l) in ends.iter().enumerate() {
            for &u in ends[i + 1..].iter().chain([&inf]) {
                let b = u.min(30.0);
                if u < inf {
                    check_operator(&f, l, u, 257).unwrap_or_else(|e| panic!("[{l}, {u}]: {e}"));
                }
                for at in [l, 0.5 * (l + b), b] {
                    let (s, c) = f.underestimator(l, u, at).unwrap();
                    let (p, q) = f.overestimator(l, u, at).unwrap();
                    for k in 0..=200 {
                        let t = l + (b - l) * f64::from(k) / 200.0;
                        let (v, room) = (f.value(t), 1e-12 * f.value(l).abs());
                        assert!(s * t + c <= v + room, "[{l}, {u}] at {at}: {t}");
                        assert!(p * t + q >= v - room, "[{l}, {u}] at {at}: {t}");
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 45 * 3 * 201);
        assert!(f.underestimator(-inf, 0.0, -1.0).is_none());
        assert!(f.overestimator(-inf, 0.0, -1.0).is_some());
    }
}
