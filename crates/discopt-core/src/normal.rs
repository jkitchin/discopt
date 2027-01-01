//! The distribution function of the standard normal distribution and its logarithm.
//!
//! `(1 + erf(t / sqrt(2))) / 2` is a difference of two numbers near 1 for `t < 0`: it has ten
//! digits at -5, none at -8 and is 0 from -8.4 down, where the function goes on to 1e-323 at
//! -38. That is nothing in a sum and everything in a logarithm, a quotient or a root, so the
//! logarithm is a function of its own. Each value here is right to a few units in the last
//! place, which the interval bounds rely on (`tests/libm_ulps.rs`).

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LN_2};

/// `1 / sqrt(2 pi)`
const PEAK: f64 = 0.398_942_280_401_432_7;

/// `1 / sqrt(2)` less its double.
const REST: f64 = -4.833_646_656_726_457e-17;

/// From here down the logarithm is that of the asymptotic series, long before the function
/// itself is too small for a number.
const SERIES: f64 = -30.0;

/// The share of the standard normal distribution below `t`.
pub fn norm_cdf(t: f64) -> f64 {
    let x = -t * FRAC_1_SQRT_2;
    let v = 0.5 * libm::erfc(x);
    if x.abs() > 27.5 {
        return v; // 0 or 1
    }
    // `erfc` makes an error in `x` larger by `2 x^2`: what was rounded off is put back.
    let rest = (-t).mul_add(FRAC_1_SQRT_2, -x) - t * REST;
    v - 0.5 * FRAC_2_SQRT_PI * (-x * x).exp() * rest
}

/// The density of the standard normal distribution at `t`, the derivative of [`norm_cdf`].
pub fn norm_density(t: f64) -> f64 {
    if t.abs() > 40.0 {
        return 0.0;
    }
    // The square of `s` is exact, and the rest of the exponent is small.
    let s = (t * 64.0).round() / 64.0;
    PEAK * (-0.5 * s * s).exp() * (-0.5 * (t - s) * (t + s)).exp()
}

/// `norm_cdf(t) = norm_density(t) / -t * series(t)` for `t <= SERIES`.
fn series(t: f64) -> f64 {
    let x = 1.0 / (t * t);
    (1..=8)
        .rev()
        .fold(1.0, |s, k| 1.0 - f64::from(2 * k - 1) * x * s)
}

/// `ln(norm_cdf(t))`, also where `norm_cdf(t)` is too small for a number.
pub fn log_norm_cdf(t: f64) -> f64 {
    if t > 0.0 {
        (-norm_cdf(-t)).ln_1p()
    } else if t <= SERIES {
        -0.5 * t * t - (-t / PEAK).ln() + series(t).ln()
    } else {
        norm_cdf(t).ln()
    }
}

/// The derivative of [`log_norm_cdf`].
pub fn log_norm_cdf_slope(t: f64) -> f64 {
    if t <= SERIES {
        -t / series(t)
    } else {
        norm_density(t) / norm_cdf(t)
    }
}

/// The `t` with `log_norm_cdf(t) = y` but for rounding; NaN where there is none or `y` has
/// lost digits.
pub fn log_norm_cdf_inverse(y: f64) -> f64 {
    if y.is_nan() || y > -f64::MIN_POSITIVE {
        return f64::NAN;
    }
    if y > -LN_2 {
        // On the right the distance to 1 has the digits.
        return -log_norm_cdf_inverse((-y.exp_m1()).ln());
    }
    // The function is concave: after one step Newton's method goes up to the root.
    let mut t = -(-2.0 * y).sqrt();
    for _ in 0..30 {
        let step = (y - log_norm_cdf(t)) / log_norm_cdf_slope(t);
        t += step;
        if step.abs() <= 4.0 * f64::EPSILON * t.abs() {
            break;
        }
    }
    t
}

/// The `t` with `norm_cdf(t) = y` but for rounding; NaN where there is none or `y` has lost
/// digits.
pub fn norm_cdf_inverse(y: f64) -> f64 {
    if y >= f64::MIN_POSITIVE {
        log_norm_cdf_inverse(y.ln())
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_logarithm_agrees_with_known_values() {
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
            let got = log_norm_cdf(t);
            assert!((got / v - 1.0).abs() < 1e-15, "{t}: {got}");
        }
    }

    #[test]
    fn the_ends_are_limits() {
        let inf = f64::INFINITY;
        assert_eq!(
            (norm_cdf(-inf), norm_cdf(0.0), norm_cdf(inf)),
            (0.0, 0.5, 1.0)
        );
        assert_eq!((log_norm_cdf(-inf), log_norm_cdf(inf)), (-inf, 0.0));
        assert_eq!((norm_density(-inf), norm_density(inf)), (0.0, 0.0));
        assert_eq!(log_norm_cdf_slope(-inf), inf);
        assert_eq!(log_norm_cdf_slope(inf), 0.0);
        assert!(norm_cdf(f64::NAN).is_nan() && log_norm_cdf(f64::NAN).is_nan());
        assert!(norm_density(f64::NAN).is_nan() && log_norm_cdf_slope(f64::NAN).is_nan());
    }

    #[test]
    fn the_inverses_take_values_back() {
        let mut checked = 0;
        for k in -4000..=800 {
            let t = f64::from(k) / 100.0;
            let back = log_norm_cdf_inverse(log_norm_cdf(t));
            assert!((back - t).abs() <= 1e-14 * (1.0 + t.abs()), "{t}: {back}");
            if (-37.0..5.0).contains(&t) {
                let back = norm_cdf_inverse(norm_cdf(t));
                assert!((back - t).abs() <= 1e-9 * (1.0 + t.abs()), "{t}: {back}");
                checked += 1;
            }
        }
        assert_eq!(checked, 4200);
        for y in [0.0, 1.0, 1.5, -1.0, f64::NAN, 1e-310] {
            assert!(norm_cdf_inverse(y).is_nan(), "{y}");
        }
    }
}
