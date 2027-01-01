//! Numbers `m 2^e` with a whole `m` of any size, exactly.
//!
//! Every double is one, and so is every sum and product of doubles. A fraction
//! ([`num_rational`]) is brought to lowest terms after each operation, which was nearly all of the
//! time of a proof with 300,000 terms: 20 s where this takes 0.3 s.

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use std::cmp::Ordering;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

#[derive(Clone, Debug)]
pub(crate) struct Dyadic {
    m: BigInt,
    e: i64,
}

/// Bits of a quotient behind those of its divisor.
const BITS: u64 = 160;

impl Dyadic {
    pub(crate) fn zero() -> Dyadic {
        Dyadic {
            m: BigInt::zero(),
            e: 0,
        }
    }

    /// `v` itself; `None` for a `v` that is not finite.
    pub(crate) fn of(v: f64) -> Option<Dyadic> {
        if !v.is_finite() {
            return None;
        }
        let bits = v.to_bits();
        let high = ((bits >> 52) & 0x7ff) as i64;
        let low = (bits & ((1 << 52) - 1)) as i64;
        let (m, e) = match high {
            0 => (low, -1074),
            _ => (low | 1 << 52, high - 1075),
        };
        if m == 0 {
            return Some(Dyadic::zero());
        }
        let even = m.trailing_zeros();
        let m = BigInt::from(if v < 0.0 { -(m >> even) } else { m >> even });
        let e = e + i64::from(even);
        Some(Dyadic { m, e })
    }

    /// `v` itself; `None` if its denominator is no power of two.
    pub(crate) fn of_fraction(v: &BigRational) -> Option<Dyadic> {
        let below = v.denom().trailing_zeros().unwrap_or(0);
        (v.denom().bits() == below + 1).then(|| Dyadic {
            m: v.numer().clone(),
            e: -(below as i64),
        })
    }

    pub(crate) fn whole(v: &BigInt) -> Dyadic {
        Dyadic { m: v.clone(), e: 0 }
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.m.is_zero()
    }

    pub(crate) fn is_positive(&self) -> bool {
        self.m.is_positive()
    }

    pub(crate) fn is_negative(&self) -> bool {
        self.m.is_negative()
    }

    /// `self 2^by`
    pub(crate) fn shifted(&self, by: i64) -> Dyadic {
        Dyadic {
            m: self.m.clone(),
            e: self.e + by,
        }
    }

    /// Both with the smaller exponent.
    fn aligned(&self, other: &Dyadic) -> (BigInt, BigInt, i64) {
        let e = match (self.is_zero(), other.is_zero()) {
            (true, _) => other.e,
            (_, true) => self.e,
            _ => self.e.min(other.e),
        };
        let at = |v: &Dyadic| match v.e - e {
            by if by > 0 => &v.m << by as u64,
            _ => v.m.clone(),
        };
        (at(self), at(other), e)
    }

    /// At most `self / by`, and short of it by less than a part in `2^BITS` of `1 / by`'s size;
    /// `by` is positive.
    pub(crate) fn over_below(&self, by: &Dyadic) -> Dyadic {
        debug_assert!(by.is_positive());
        let more = BITS + by.m.bits();
        let top: BigInt = &self.m << more;
        // Rounded towards 0.
        let mut m: BigInt = &top / &by.m;
        if top.is_negative() && &m * &by.m != top {
            m -= 1;
        }
        Dyadic {
            m,
            e: self.e - by.e - more as i64,
        }
    }

    /// The largest double that is at most `self`, or the one below it.
    pub(crate) fn below(&self) -> f64 {
        let (v, exact) = self.rounded();
        if exact {
            v
        } else {
            v.next_down()
        }
    }

    /// A double near `self`.
    pub(crate) fn near(&self) -> f64 {
        self.rounded().0
    }

    /// A double next to `self`, and whether it is `self`.
    fn rounded(&self) -> (f64, bool) {
        let bits = self.m.bits();
        if bits == 0 {
            return (0.0, true);
        }
        let less = bits.saturating_sub(53);
        // 53 bits are a double.
        let top = (self.m.magnitude() >> less).to_f64().unwrap_or(f64::NAN);
        let exact = self.m.trailing_zeros().unwrap_or(0) >= less;
        let e = self.e + less as i64;
        let sign = if self.m.sign() == Sign::Minus {
            -1.0
        } else {
            1.0
        };
        // In two steps, as `2^e` need not be a double where the product is one.
        let half = e.clamp(-2000, 2000) / 2;
        let power = |e: i64| 2f64.powi(e as i32);
        let v = sign * top * power(half) * power(e.clamp(-2000, 2000) - half);
        let plain = v.is_finite() && v.abs() >= f64::MIN_POSITIVE;
        match plain {
            true => (v, exact),
            false if v.is_finite() => (v, false),
            // No double is as large: the largest is on the side of 0.
            false => (sign * f64::MAX, false),
        }
    }
}

impl PartialEq for Dyadic {
    fn eq(&self, other: &Dyadic) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Dyadic {}

impl PartialOrd for Dyadic {
    fn partial_cmp(&self, other: &Dyadic) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Dyadic {
    fn cmp(&self, other: &Dyadic) -> Ordering {
        let sign = |v: &Dyadic| i32::from(v.is_positive()) - i32::from(v.is_negative());
        sign(self).cmp(&sign(other)).then_with(|| {
            let (a, b, _) = self.aligned(other);
            a.cmp(&b)
        })
    }
}

impl Mul for &Dyadic {
    type Output = Dyadic;
    fn mul(self, other: &Dyadic) -> Dyadic {
        Dyadic {
            m: &self.m * &other.m,
            e: self.e + other.e,
        }
    }
}

impl Add for &Dyadic {
    type Output = Dyadic;
    fn add(self, other: &Dyadic) -> Dyadic {
        let (a, b, e) = self.aligned(other);
        Dyadic { m: a + b, e }
    }
}

impl Sub for &Dyadic {
    type Output = Dyadic;
    fn sub(self, other: &Dyadic) -> Dyadic {
        let (a, b, e) = self.aligned(other);
        Dyadic { m: a - b, e }
    }
}

impl AddAssign<&Dyadic> for Dyadic {
    fn add_assign(&mut self, other: &Dyadic) {
        if self.e == other.e {
            self.m += &other.m;
        } else {
            *self = &*self + other;
        }
    }
}

impl Neg for &Dyadic {
    type Output = Dyadic;
    fn neg(self) -> Dyadic {
        Dyadic {
            m: -&self.m,
            e: self.e,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        let size = [1.0, 1e-9, 1e12, 3e-300, 1e200][(*state % 5) as usize];
        ((*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * size
    }

    fn fraction(v: f64) -> BigRational {
        BigRational::from_float(v).unwrap()
    }

    /// Below all doubles there is only `-inf`.
    fn under(v: f64, of: &BigRational) -> bool {
        v == f64::NEG_INFINITY || fraction(v) <= *of
    }

    /// Each operation against the same with fractions.
    #[test]
    fn as_fractions() {
        let state = &mut 88172645463325252u64;
        let mut checked = 0;
        for _ in 0..3000 {
            let (a, b, c) = (random(state), random(state), random(state));
            let [x, y, z] = [a, b, c].map(|v| Dyadic::of(v).unwrap());
            let [p, q, r] = [a, b, c].map(fraction);
            let (u, v) = (&(&(&x * &y) - &z) + &x, &p * &q - &r + &p);
            assert_eq!(Dyadic::of_fraction(&v).unwrap(), u, "{a} {b} {c}");
            assert_eq!(x.cmp(&y), a.partial_cmp(&b).unwrap());
            assert_eq!(x.near(), a);
            assert_eq!(x.below(), a);
            let down = u.below();
            assert!(under(down, &v), "{a} {b} {c}");
            let close = down.next_up().next_up();
            assert!(
                close == f64::INFINITY || fraction(close) >= v,
                "{a} {b} {c}"
            );
            if b > 0.0 {
                let low = z.over_below(&y);
                let (low, whole) = (low, &r / &q);
                // `low y <= z`, and one more in the last place is above.
                assert!(&low * &y <= z);
                assert!(under(low.below(), &whole));
                let gap = &z - &(&low * &y);
                assert!(gap.is_zero() || gap.near() <= 1e-40 * c.abs().max(f64::MIN_POSITIVE));
                checked += 1;
            }
            checked += 1;
        }
        assert!(checked > 4000, "{checked}");
        assert!(Dyadic::of_fraction(&(fraction(1.0) / fraction(3.0))).is_none());
        assert!(Dyadic::of(f64::NAN).is_none() && Dyadic::of(f64::INFINITY).is_none());
        assert_eq!(Dyadic::of(-0.0).unwrap(), Dyadic::zero());
        let huge = Dyadic::of(1e300).unwrap();
        assert_eq!((&huge * &huge).below(), f64::MAX.next_down());
        assert_eq!((-&(&huge * &huge)).below(), f64::NEG_INFINITY);
        let tiny = Dyadic::of(-1e-300).unwrap();
        assert!((&tiny * &-&tiny).below() < 0.0);
    }
}
