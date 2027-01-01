//! One-argument functions the spatial search relaxes by rule (#2610): each is monotone
//! or even, with at most one inflection point per branch, at 0 (for `tan` at `k pi`).
//!
//! [`Univariate::Elementary`](crate::bnb::mccormick_patch::Univariate) builds secants and
//! tangents from [`Elementary::curvature`]; a box across the inflection has no envelope
//! and is split. Outside its domain a function is NaN, and every range below is over the
//! part of the argument inside it.

use crate::bnb::mccormick_patch::Curv;
use crate::expr::MathFunc;
use crate::normal;
use crate::presolve::directed::{lib_down, lib_up};
use std::f64::consts::{FRAC_PI_2, PI};

/// See the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elementary {
    /// `tan t`
    Tan,
    /// `atan t`
    Atan,
    /// `sinh t`
    Sinh,
    /// `cosh t`
    Cosh,
    /// `asin t`
    Asin,
    /// `acos t`
    Acos,
    /// `asinh t`
    Asinh,
    /// `acosh t`
    Acosh,
    /// `atanh t`
    Atanh,
    /// `ln(1 + t)`
    Log1p,
    /// `1 / (1 + e^-t)`
    Sigmoid,
    /// `ln(1 + e^t)`
    Softplus,
    /// the share of the standard normal distribution below `t`
    NormCdf,
    /// its logarithm
    LogNormCdf,
    /// -1, 0 or 1
    Sign,
}

use Elementary::*;

/// Distance from a pole or inflection of `tan`, relative to the argument, inside which
/// the branch of an argument is not trusted: `k pi` is rounded.
const TAN_MARGIN: f64 = 1e-12;

/// Room for the rounding in a number below [`f64::MIN_POSITIVE`].
const SUBNORMAL: f64 = 1e-322;

impl Elementary {
    /// All of them.
    pub const ALL: [Elementary; 15] = [
        Tan, Atan, Sinh, Cosh, Asin, Acos, Asinh, Acosh, Atanh, Log1p, Sigmoid, Softplus, NormCdf,
        LogNormCdf, Sign,
    ];

    /// The function `f` is, if it is one of these.
    pub fn of(f: MathFunc) -> Option<Self> {
        Self::ALL.into_iter().find(|e| e.math() == f)
    }

    /// The model's own function.
    pub fn math(self) -> MathFunc {
        match self {
            Tan => MathFunc::Tan,
            Atan => MathFunc::Atan,
            Sinh => MathFunc::Sinh,
            Cosh => MathFunc::Cosh,
            Asin => MathFunc::Asin,
            Acos => MathFunc::Acos,
            Asinh => MathFunc::Asinh,
            Acosh => MathFunc::Acosh,
            Atanh => MathFunc::Atanh,
            Log1p => MathFunc::Log1p,
            Sigmoid => MathFunc::Sigmoid,
            Softplus => MathFunc::Softplus,
            NormCdf => MathFunc::NormCdf,
            LogNormCdf => MathFunc::LogNormCdf,
            Sign => MathFunc::Sign,
        }
    }

    /// The name in an ordering key.
    pub fn name(self) -> &'static str {
        match self {
            Tan => "tan",
            Atan => "atan",
            Sinh => "sinh",
            Cosh => "cosh",
            Asin => "asin",
            Acos => "acos",
            Asinh => "asinh",
            Acosh => "acosh",
            Atanh => "atanh",
            Log1p => "log1p",
            Sigmoid => "sigmoid",
            Softplus => "softplus",
            NormCdf => "norm_cdf",
            LogNormCdf => "log_norm_cdf",
            Sign => "sign",
        }
    }

    /// `f(t)`, the value the model's own evaluator gives.
    pub fn f(self, t: f64) -> f64 {
        match self {
            Tan => t.tan(),
            Atan => t.atan(),
            Sinh => t.sinh(),
            Cosh => t.cosh(),
            Asin => t.asin(),
            Acos => t.acos(),
            Asinh => t.asinh(),
            Acosh => libm::acosh(t), // std cancels near 1
            Atanh => libm::atanh(t),
            Log1p => t.ln_1p(),
            Sigmoid => crate::expr::sigmoid(t),
            Softplus => t.max(0.0) + (-t.abs()).exp().ln_1p(),
            NormCdf => normal::norm_cdf(t),
            LogNormCdf => normal::log_norm_cdf(t),
            Sign if t > 0.0 => 1.0,
            Sign if t < 0.0 => -1.0,
            Sign => 0.0 * t,
        }
    }

    /// `f'(t)`; 0 for [`Sign`] everywhere.
    pub fn fp(self, t: f64) -> f64 {
        match self {
            Tan => {
                let v = t.tan();
                1.0 + v * v
            }
            Atan => 1.0 / (1.0 + t * t),
            Sinh => t.cosh(),
            Cosh => t.sinh(),
            Asin => 1.0 / ((1.0 - t) * (1.0 + t)).sqrt(),
            Acos => -1.0 / ((1.0 - t) * (1.0 + t)).sqrt(),
            Asinh => 1.0 / t.hypot(1.0),
            Acosh => 1.0 / ((t - 1.0) * (t + 1.0)).sqrt(),
            Atanh => 1.0 / ((1.0 - t) * (1.0 + t)),
            Log1p => 1.0 / (1.0 + t),
            Sigmoid => crate::expr::sigmoid(t) * crate::expr::sigmoid(-t),
            Softplus => crate::expr::sigmoid(t),
            NormCdf => normal::norm_density(t),
            LogNormCdf => normal::log_norm_cdf_slope(t),
            Sign => 0.0,
        }
    }

    /// Curvature over `[lo, hi]`, or `None` where it has no single one.
    pub fn curvature(self, lo: f64, hi: f64) -> Option<Curv> {
        // Convex right of `at` and concave left of it, or the other way round.
        let split = |right: Curv, left: Curv| {
            if lo >= 0.0 {
                Some(right)
            } else if hi <= 0.0 {
                Some(left)
            } else {
                None
            }
        };
        match self {
            Tan => {
                let (c, gap) = tan_branch(lo, hi)?;
                if c == 0.0 {
                    split(Curv::Convex, Curv::Concave)
                } else if lo >= c + gap {
                    Some(Curv::Convex)
                } else if hi <= c - gap {
                    Some(Curv::Concave)
                } else {
                    None
                }
            }
            Sinh | Asin | Atanh => split(Curv::Convex, Curv::Concave),
            Atan | Asinh | Acos | Sigmoid | NormCdf => split(Curv::Concave, Curv::Convex),
            Cosh | Softplus => Some(Curv::Convex),
            Acosh | Log1p | LogNormCdf => Some(Curv::Concave),
            Sign => (lo > 0.0 || hi < 0.0).then_some(Curv::Convex),
        }
    }

    /// Whether `f` rises or falls on its whole domain. `None` for the even [`Cosh`], for
    /// [`Tan`], which has poles, and for the constant pieces of [`Sign`].
    pub fn rises(self) -> Option<bool> {
        match self {
            Acos => Some(false),
            Tan | Cosh | Sign => None,
            _ => Some(true),
        }
    }

    /// Where `f` is defined, ends included even where `f` is infinite there.
    pub fn domain(self) -> (f64, f64) {
        match self {
            Asin | Acos | Atanh => (-1.0, 1.0),
            Acosh => (1.0, f64::INFINITY),
            Log1p => (-1.0, f64::INFINITY),
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    /// Enclosure of `f` over the part of `[lo, hi]` in its domain; everything when that
    /// is empty.
    pub fn range(self, lo: f64, hi: f64) -> (f64, f64) {
        let every = (f64::NEG_INFINITY, f64::INFINITY);
        let dom = self.domain();
        let (lo, hi) = (lo.max(dom.0), hi.min(dom.1));
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return every;
        }
        let (least, most) = match self {
            Tan => {
                if tan_branch(lo, hi).is_none() {
                    return every;
                }
                every
            }
            // The bounds are rounded up, past pi.
            Atan | Asin => (-next(FRAC_PI_2), next(FRAC_PI_2)),
            Acos => (0.0, next(PI)),
            Acosh | Softplus => (0.0, f64::INFINITY),
            Cosh => (1.0, f64::INFINITY),
            Sigmoid | NormCdf => (0.0, 1.0),
            LogNormCdf => (f64::NEG_INFINITY, 0.0),
            Sign => return (self.f(lo), self.f(hi)),
            Sinh | Asinh | Atanh | Log1p => every,
        };
        let (a, b) = (self.f(lo), self.f(hi));
        if a.is_nan() || b.is_nan() {
            return every;
        }
        let low = if self == Cosh && lo <= 0.0 && 0.0 <= hi {
            1.0
        } else {
            a.min(b)
        };
        let out = |v: f64, to: fn(f64) -> f64| {
            if v == 0.0 || v.is_infinite() {
                v
            } else {
                to(v)
            }
        };
        // Past the largest number a finite argument has a finite value.
        let low = if low == f64::INFINITY { f64::MAX } else { low };
        let high = a.max(b);
        let high = if high == f64::NEG_INFINITY {
            -f64::MAX
        } else {
            high
        };
        // These are never 0: a 0 is a value too small to write.
        let high = match self {
            Sigmoid | Softplus if high == 0.0 && hi != f64::NEG_INFINITY => next(0.0),
            _ => high,
        };
        // The values of these go below the normal numbers, where a relative margin is nothing.
        // To any other number this adds nothing.
        let (low, high) = match self {
            NormCdf | LogNormCdf => (low - SUBNORMAL, high + SUBNORMAL),
            _ => (low, high),
        };
        (out(low, lib_down).max(least), out(high, lib_up).min(most))
    }

    /// Enclosure of `f'` over `[lo, hi]`, or `None` where it has none.
    pub fn slope(self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        // `f'` is monotone on each side of the inflection.
        let mid = if self == Tan {
            tan_branch(lo, hi)?.0
        } else {
            0.0
        };
        if self == Sign && lo <= 0.0 && 0.0 <= hi {
            return None;
        }
        let ends = [self.fp(lo), self.fp(hi), self.fp(mid.max(lo).min(hi))];
        if ends.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let low = ends.iter().copied().fold(f64::INFINITY, f64::min);
        let high = ends.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (low, high) = (lib_down(low), lib_up(high));
        // A quotient of two functions has the error of both.
        Some(match self {
            LogNormCdf => (lib_down(low), lib_up(high)),
            _ => (low, high),
        })
    }

    /// A floating-point `t` with `f(t) = y`, to be verified by the caller; NaN where none
    /// is known.
    pub fn inverse(self, y: f64) -> f64 {
        match self {
            Atan if y.abs() < FRAC_PI_2 => y.tan(),
            Sinh => y.asinh(),
            Asin if y.abs() <= FRAC_PI_2 => y.sin(),
            Acos if (0.0..=PI).contains(&y) => y.cos(),
            Asinh => y.sinh(),
            Acosh if y >= 0.0 => y.cosh(),
            Atanh => y.tanh(),
            Log1p => y.exp_m1(),
            Sigmoid => (y / (1.0 - y)).ln(),
            Softplus => y + (-(-y).exp()).ln_1p(),
            NormCdf => normal::norm_cdf_inverse(y),
            LogNormCdf => normal::log_norm_cdf_inverse(y),
            _ => f64::NAN,
        }
    }
}

fn next(v: f64) -> f64 {
    crate::presolve::directed::next_up(v)
}

/// The centre `k pi` of the branch of `tan` that holds all of `[lo, hi]`, and how far the
/// rounding of `k pi` may put it off.
fn tan_branch(lo: f64, hi: f64) -> Option<(f64, f64)> {
    if !(lo.is_finite() && hi.is_finite()) || hi - lo >= PI {
        return None;
    }
    let c = ((0.5 * lo + 0.5 * hi) / PI).round() * PI;
    let gap = TAN_MARGIN * (1.0 + lo.abs().max(hi.abs()));
    (lo > c - FRAC_PI_2 + gap && hi < c + FRAC_PI_2 - gap).then_some((c, gap))
}

/// The arguments on the branch of `tan` that `at` is on, but for those too near its poles for
/// [`Elementary::range`]. `None` where `at` is one of these.
pub(crate) fn tan_branch_ends(at: f64) -> Option<(f64, f64)> {
    let c = tan_branch(at, at)?.0;
    let gap = 2.0 * TAN_MARGIN * (1.0 + c.abs() + FRAC_PI_2);
    let ends = (c - FRAC_PI_2 + gap, c + FRAC_PI_2 - gap);
    (ends.0 <= at && at <= ends.1).then_some(ends)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Boxes inside, across and on the edge of each domain.
    fn boxes(e: Elementary) -> Vec<(f64, f64)> {
        let (a, b) = e.domain();
        let at: Vec<f64> = [
            -40.0, -7.0, -3.3, -1.3, -1.0, -0.999, -0.4, 0.0, 1e-9, 0.4, 0.7, 1.0, 1.5, 3.3, 6.0,
            40.0,
        ]
        .into_iter()
        .filter(|v| a <= *v && *v <= b)
        .collect();
        let mut out = Vec::new();
        for (i, &l) in at.iter().enumerate() {
            out.extend(at[i + 1..].iter().map(|&h| (l, h)));
        }
        out
    }

    #[test]
    fn values_match_the_models_and_lie_in_the_range() {
        let mut n = 0;
        for e in Elementary::ALL {
            assert_eq!(Elementary::of(e.math()), Some(e));
            for (l, h) in boxes(e) {
                let (a, b) = e.range(l, h);
                assert!(a <= b, "{e:?} [{l}, {h}] {a} {b}");
                for k in 0..=50 {
                    let t = l + (h - l) * f64::from(k) / 50.0;
                    let v = e.f(t.min(h));
                    n += usize::from(v.is_finite());
                    assert!(!v.is_finite() || (a <= v && v <= b), "{e:?} f({t}) = {v}");
                }
            }
        }
        assert!(n > 10_000, "{n}");
    }

    /// The slope is the difference quotient, and a curvature claim orders the slopes.
    #[test]
    fn slopes_and_curvature_hold() {
        let (mut slopes, mut claims) = (0, 0);
        for e in Elementary::ALL {
            for (l, h) in boxes(e) {
                let k = e.curvature(l, h);
                let mut last: Option<f64> = None;
                for i in 1..50 {
                    let t = l + (h - l) * f64::from(i) / 50.0;
                    let s = e.fp(t);
                    if !s.is_finite() || s.abs() > 1e6 {
                        last = None;
                        continue;
                    }
                    let d = 1e-6 * (1.0 + t.abs());
                    let q = (e.f(t + d) - e.f(t - d)) / (2.0 * d);
                    if q.is_finite() && s.abs() < 30.0 && !(e == Sign && t.abs() <= d) {
                        assert!(
                            (q - s).abs() <= 1e-3 * (1.0 + s.abs()),
                            "{e:?}' {t} {s} {q}"
                        );
                        slopes += 1;
                    }
                    if let (Some(k), Some(p)) = (k, last) {
                        let up = if k == Curv::Convex { s - p } else { p - s };
                        assert!(
                            up >= -1e-9 * (1.0 + s.abs()),
                            "{e:?} [{l}, {h}] {k:?} at {t}"
                        );
                        claims += 1;
                    }
                    last = Some(s);
                }
            }
        }
        assert!(slopes > 10_000 && claims > 10_000, "{slopes} {claims}");
    }

    #[test]
    fn the_inverse_takes_a_value_back() {
        let mut n = 0;
        for e in Elementary::ALL.into_iter().filter(|e| e.rises().is_some()) {
            for t in [-0.9, -0.3, 0.2, 0.8, 1.7, 5.0] {
                let y = e.f(t);
                if y.is_finite() {
                    assert!(
                        (e.inverse(y) - t).abs() <= 1e-9 * (1.0 + t.abs()),
                        "{e:?} {t}"
                    );
                    n += 1;
                }
            }
        }
        assert!(n >= 40, "{n}");
    }

    #[test]
    fn tan_has_no_range_across_a_pole() {
        assert_eq!(Tan.range(1.0, 2.0).1, f64::INFINITY);
        assert_eq!(Tan.curvature(1.0, 2.0), None);
        let (a, b) = Tan.range(3.0, 3.5);
        assert!(a <= 3.0f64.tan() && 3.5f64.tan() <= b && b < 1.0);
        assert_eq!(Tan.curvature(3.2, 3.5), Some(Curv::Convex));
    }
}
