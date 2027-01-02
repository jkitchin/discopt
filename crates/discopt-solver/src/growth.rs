//! What a number that depends on `t` is once `t` is large, in exact arithmetic.
//!
//! A [`Growth`] is a sum of `c e^(k t) t^p (ln t)^q`, each with an exact `k`, `p` and `q` and a
//! `c` that may depend on `t` but stays in a [`Range`]. That holds at every `t` from some one on,
//! for most of them from `e^`[`LN_T`], which is no floating-point number. None is needed: what
//! matters is what the sign is at every `t` that is large enough, the whole ones among them.
//!
//! Sums and products of such numbers are such numbers. A function takes the first term with the
//! others in its range ([`Growth::lead`]): `1 / (t + 1)` is `c / t` with `c` just below 1. So
//! this is no limit but an enclosure, and where it does not decide, it says so.
//!
//! [`from_power`] takes the same for every `t` from a power of 2 on: `ln(t^2 + 1) - t` is below -1
//! there from 16 on, which is a bound for a column of a row that asks for more.

use crate::poly::exact;
use discopt_core::bnb::point_check::operands;
use discopt_core::expr::{BinOp, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, UnOp};
use discopt_core::presolve::fbbt::{forward_propagate, Interval};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::borrow::Cow;
use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::BTreeMap;

pub(crate) type Q = BigRational;

/// The logarithm of the `t` from which on what goes to 0 is taken to be as small as it is there.
const LN_T: f64 = (1u64 << 30) as f64;
thread_local! {
    /// The power of 2 from which on all is said, where that is not [`LN_T`].
    static FROM: Cell<Option<i32>> = const { Cell::new(None) };
}

/// What `of` says, for every `t` from `2^power` on.
pub(crate) fn from_power<T>(power: i32, of: impl FnOnce() -> T) -> T {
    assert!(
        (4..1000).contains(&power),
        "`ln ln t / ln t` falls from 16 on"
    );
    let was = FROM.replace(Some(power));
    let found = of();
    FROM.set(was);
    found
}

/// The logarithm of the `t` from which on all is said.
fn ln_t() -> f64 {
    FROM.get()
        .map_or(LN_T, |k| f64::from(k) * std::f64::consts::LN_2)
}

/// Most terms of one, and most bits of a number in one.
const TERMS: usize = 64;
const BITS: u64 = 1 << 12;
/// The largest power that is multiplied out.
const POWER: u32 = 16;
/// The power of `t` that an exponential of something large is compared with.
const STEEP: i64 = 50;

/// `e^(rate t) t^power (ln t)^log`. A larger one outgrows every smaller one.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Scale {
    rate: Q,
    power: Q,
    log: Q,
}

/// An end of a [`Range`], in order.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum End {
    Below,
    At(Q),
    Above,
}

/// From the one to the other.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Range(End, End);

/// A sum of [`Scale`]s, none of them for 0, and a multiple of pi, which is exact: no number is,
/// and `tan` is as large as you like next to half of it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Growth(BTreeMap<Scale, Range>, Q);

pub(crate) fn whole(v: i64) -> Q {
    Q::from_integer(v.into())
}

/// At most, and at least, `v` in floating point.
fn outside(v: &Q) -> Option<(f64, f64)> {
    let near = v.to_f64().filter(|n| n.is_finite())?;
    Some(match exact(near)?.cmp(v) {
        Ordering::Equal => (near, near),
        Ordering::Less => (near, near.next_up()),
        Ordering::Greater => (near.next_down(), near),
    })
}

impl End {
    fn plus(&self, other: &End) -> End {
        match (self, other) {
            (End::At(a), End::At(b)) => End::At(a + b),
            (End::At(_), end) | (end, _) => end.clone(),
        }
    }

    fn sign(&self) -> Ordering {
        match self {
            End::Below => Ordering::Less,
            End::At(v) => v.cmp(&Q::zero()),
            End::Above => Ordering::Greater,
        }
    }

    /// 0 times whatever is 0: an end without a number stands for numbers.
    fn times(&self, other: &End) -> End {
        match (self, other) {
            (End::At(a), End::At(b)) => End::At(a * b),
            _ => match self.sign() as i8 * other.sign() as i8 {
                0 => End::At(Q::zero()),
                1 => End::Above,
                _ => End::Below,
            },
        }
    }
}

impl Range {
    fn at(v: Q) -> Self {
        Range(End::At(v.clone()), End::At(v))
    }

    fn point(&self) -> Option<&Q> {
        match (&self.0, &self.1) {
            (End::At(a), End::At(b)) if a == b => Some(a),
            _ => None,
        }
    }

    fn plus(&self, other: &Range) -> Range {
        Range(self.0.plus(&other.0), self.1.plus(&other.1))
    }

    fn times(&self, other: &Range) -> Range {
        let all = [
            self.0.times(&other.0),
            self.0.times(&other.1),
            self.1.times(&other.0),
            self.1.times(&other.1),
        ];
        let least = all.iter().min().expect("four of them").clone();
        Range(least, all.into_iter().max().expect("four of them"))
    }

    fn of(v: Interval) -> Option<Self> {
        let end = |v: f64| match v {
            f64::INFINITY => Some(End::Above),
            f64::NEG_INFINITY => Some(End::Below),
            v => exact(v).map(End::At),
        };
        let own = Range(end(v.lo)?, end(v.hi)?);
        (own.0 <= own.1).then_some(own)
    }

    /// It, or what is a little wider and has short numbers for its ends.
    fn rough(self) -> Range {
        if self.point().is_some() {
            return self;
        }
        self.outside().and_then(Range::of).unwrap_or(self)
    }

    fn outside(&self) -> Option<Interval> {
        let lo = match &self.0 {
            End::At(v) => outside(v)?.0,
            End::Below => f64::NEG_INFINITY,
            End::Above => return None,
        };
        let hi = match &self.1 {
            End::At(v) => outside(v)?.1,
            End::Above => f64::INFINITY,
            End::Below => return None,
        };
        Some(Interval::new(lo, hi))
    }

    /// `func` of it, and with a second argument `a^b`.
    fn through(&self, func: Option<MathFunc>, to: f64) -> Option<Range> {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: String::new(),
            index: 0,
            size: 1,
            shape: Vec::new(),
        });
        let root = match func {
            Some(func) => arena.add(ExprNode::FunctionCall {
                func,
                args: vec![x],
            }),
            None => {
                let right = arena.add(ExprNode::Constant(to));
                arena.add(ExprNode::BinaryOp {
                    op: BinOp::Pow,
                    left: x,
                    right,
                })
            }
        };
        Range::of(forward_propagate(&arena, root, &[self.outside()?])[root.0])
    }

    fn is_positive(&self) -> bool {
        self.0.sign() == Ordering::Greater
    }

    fn is_negative(&self) -> bool {
        self.1.sign() == Ordering::Less
    }
}

impl Scale {
    fn new(rate: Q, power: Q, log: Q) -> Self {
        Scale { rate, power, log }
    }

    fn one() -> Self {
        Scale::new(Q::zero(), Q::zero(), Q::zero())
    }

    fn t() -> Self {
        Scale::new(Q::zero(), Q::one(), Q::zero())
    }

    fn ln_t() -> Self {
        Scale::new(Q::zero(), Q::zero(), Q::one())
    }

    fn times(&self, other: &Scale) -> Scale {
        Scale::new(
            &self.rate + &other.rate,
            &self.power + &other.power,
            &self.log + &other.log,
        )
    }

    fn to(&self, by: &Q) -> Scale {
        Scale::new(&self.rate * by, &self.power * by, &self.log * by)
    }

    /// At least `self / large` from [`ln_t`] on, for a `large` that outgrows it.
    fn share_of(&self, large: &Scale) -> Option<Q> {
        let own = self.times(&large.to(&-Q::one()));
        let (rate, power, log) = (own.rate, own.power.to_f64()?, own.log.to_f64()?);
        if power.abs() > 1e6 || log.abs() > 1e6 {
            return None;
        }
        if let Some(k) = FROM.get() {
            // `e^(rate t) t^power (ln t)^log` falls where `rate t + power + log / ln t < 0`.
            let (ln, t) = (ln_t(), 2.0f64.powi(k));
            let rate = rate.to_f64().filter(|r| *r <= 0.0)? * (1.0 - 1e-9);
            let slope = rate * t + power + log.max(0.0) / ln;
            let falls = slope < -1e-9 * (power.abs() + log.abs()) || (slope == 0.0 && log < 0.0);
            if !falls {
                return None;
            }
            let parts = [rate * t, power * ln, log * ln.ln()];
            let most: f64 = parts.iter().map(|v| v + 1e-9 * v.abs()).sum::<f64>() + 1e-9;
            return exact((most.exp() * (1.0 + 1e-9)).max(2.0f64.powi(-200)));
        }
        // Less than any power of it: `e^LN_T` is above 2^1e9.
        const TINY: i32 = -200;
        if rate.is_negative() {
            let far = rate.numer().bits() + 900 > rate.denom().bits();
            return far.then(|| exact(2.0f64.powi(TINY))).flatten();
        }
        // It falls from there on.
        let falls = match power < 0.0 {
            true => power + 1.001 * log.max(0.0) / LN_T < 0.0,
            false => log < 0.0,
        };
        let parts = (power * LN_T, log * LN_T.ln());
        let most = parts.0 + parts.1 + 1e-9 * (1.0 + parts.0.abs() + parts.1.abs());
        let share = (most.exp() * (1.0 + 1e-9)).max(2.0f64.powi(TINY));
        falls.then(|| exact(share)).flatten()
    }
}

impl Growth {
    fn only(scale: Scale, range: Range) -> Self {
        let mut own = BTreeMap::new();
        if range != Range::at(Q::zero()) {
            own.insert(scale, range);
        }
        Growth(own, Q::zero())
    }

    /// `by` times pi.
    pub(crate) fn pi(by: Q) -> Self {
        Growth(BTreeMap::new(), by)
    }

    /// It, with a range for its multiple of pi.
    fn plain(&self) -> Cow<'_, Self> {
        if self.1.is_zero() {
            return Cow::Borrowed(self);
        }
        let pi = std::f64::consts::PI; // and the next number is above it
        let ends = [pi, pi.next_up()].map(|v| exact(v).expect("a number") * &self.1);
        let [a, b] = ends;
        let range = Range(End::At(a.clone().min(b.clone())), End::At(a.max(b)));
        let rest = Growth(self.0.clone(), Q::zero());
        Cow::Owned(rest.plus(&Growth::only(Scale::one(), range)))
    }

    pub(crate) fn constant(v: Q) -> Self {
        Growth::only(Scale::one(), Range::at(v))
    }

    /// A number between these, which may be another one at every `t`.
    pub(crate) fn between(lo: f64, hi: f64) -> Option<Self> {
        Some(Growth::only(
            Scale::one(),
            Range::of(Interval::new(lo, hi))?,
        ))
    }

    /// `by * t^power`
    pub(crate) fn power(by: Q, power: i64) -> Self {
        let scale = Scale::new(Q::zero(), whole(power), Q::zero());
        Growth::only(scale, Range::at(by))
    }

    pub(crate) fn plus(mut self, other: &Growth) -> Self {
        for (scale, range) in &other.0 {
            let own = match self.0.get(scale) {
                Some(own) => own.plus(range),
                None => range.clone(),
            };
            self.0.insert(scale.clone(), own);
            if self.0[scale] == Range::at(Q::zero()) {
                self.0.remove(scale);
            }
        }
        self.1 += &other.1;
        self
    }

    fn by(&self, scale: &Scale, range: &Range) -> Self {
        let own = self.plain();
        let terms = own.0.iter();
        let all = terms.map(|(s, r)| Growth::only(s.times(scale), r.times(range)));
        all.fold(Growth::default(), |sum, term| sum.plus(&term))
    }

    /// `v` times it.
    pub(crate) fn scaled(&self, v: &Q) -> Self {
        let rest = Growth(self.0.clone(), Q::zero());
        let mut own = rest.by(&Scale::one(), &Range::at(v.clone()));
        own.1 = &self.1 * v;
        own
    }

    fn times(&self, other: &Growth) -> Option<Self> {
        // A number times it keeps its multiple of pi.
        if let Some(v) = other.as_constant() {
            return self.scaled(&v).short();
        }
        if let Some(v) = self.as_constant() {
            return other.scaled(&v).short();
        }
        let (own, other) = (self.plain(), other.plain());
        let fits = own.0.len() * other.0.len() <= TERMS * TERMS;
        let all = fits.then(|| {
            let terms = other.0.iter();
            terms.fold(Growth::default(), |sum, (s, r)| sum.plus(&own.by(s, r)))
        });
        all?.short()
    }

    /// It, if it is short enough to go on with.
    fn short(mut self) -> Option<Self> {
        for range in self.0.values_mut() {
            *range = std::mem::replace(range, Range(End::Below, End::Above)).rough();
        }
        let bits = |end: &End| match end {
            End::At(v) => v.numer().bits().max(v.denom().bits()),
            _ => 0,
        };
        let fits =
            self.0.len() <= TERMS && (self.0.values()).all(|r| bits(&r.0).max(bits(&r.1)) <= BITS);
        fits.then_some(self)
    }

    /// The largest of its scales, and the range of what it is times that.
    fn lead(&self) -> Option<(Scale, Range)> {
        let own = self.plain();
        let Some((top, first)) = own.0.last_key_value() else {
            return Some((Scale::one(), Range::at(Q::zero())));
        };
        let mut sum = first.clone();
        for (scale, range) in own.0.iter().rev().skip(1) {
            let share = Range(End::At(Q::zero()), End::At(scale.share_of(top)?));
            sum = sum.plus(&range.times(&share));
        }
        Some((top.clone(), sum.rough()))
    }

    /// Whether it can be negative, and positive.
    pub(crate) fn signs(&self) -> (bool, bool) {
        self.lead().map_or((true, true), |(_, r)| {
            (
                r.0.sign() == Ordering::Less,
                r.1.sign() == Ordering::Greater,
            )
        })
    }

    /// Whether it falls below every number.
    pub(crate) fn falls(&self) -> bool {
        let lead = self.lead();
        lead.is_some_and(|(scale, range)| scale > Scale::one() && range.is_negative())
    }

    /// `self / other`
    pub(crate) fn over(&self, other: &Growth) -> Option<Self> {
        self.times(&other.inverse()?)
    }

    /// Whether it is 1 away from 0 or more, one larger than all numbers. That is so from some `t`
    /// on, and from a power of 2 on it has to be looked at.
    fn is_past_one(&self) -> bool {
        FROM.get().is_none() || {
            let past = |v: &Growth| !v.clone().plus(&Growth::constant(-Q::one())).signs().0;
            past(self) || past(&self.scaled(&-Q::one()))
        }
    }

    /// The number that it is, whatever `t` is.
    pub(crate) fn as_constant(&self) -> Option<Q> {
        match self.0.first_key_value() {
            _ if !self.1.is_zero() => None,
            None => Some(Q::zero()),
            Some((s, r)) if self.0.len() == 1 && *s == Scale::one() => r.point().cloned(),
            _ => None,
        }
    }

    /// The least whole number such that it is whole at every whole `t` times that, if its value
    /// at 0 is, and it is a polynomial.
    pub(crate) fn steps(&self) -> Option<Q> {
        let mut all = Q::one();
        for (scale, range) in &self.plain().0 {
            let (power, by) = (&scale.power, range.point()?);
            let polynomial = scale.rate.is_zero() && scale.log.is_zero();
            if !polynomial || !power.is_integer() || power.is_negative() {
                return None;
            }
            if power.is_zero() && !by.is_integer() {
                return None;
            }
            all *= Q::from_integer((by * &all).denom().clone());
        }
        Some(all)
    }

    /// Its value at `t`, about.
    pub(crate) fn value(&self, t: f64) -> Option<f64> {
        let mut sum = 0.0;
        for (scale, range) in &self.plain().0 {
            let range = range.outside()?;
            let by = match (range.lo.is_finite(), range.hi.is_finite()) {
                (true, true) => 0.5 * range.lo + 0.5 * range.hi,
                _ => return None,
            };
            let log = match scale.log.is_zero() {
                true => 1.0,
                false => t.ln().powf(scale.log.to_f64()?),
            };
            sum += by * (scale.rate.to_f64()? * t).exp() * t.powf(scale.power.to_f64()?) * log;
        }
        Some(sum)
    }

    /// `1 / self`
    fn inverse(&self) -> Option<Self> {
        let (scale, range) = self.lead()?;
        if !range.is_positive() && !range.is_negative() {
            return None;
        }
        let range = match range.point().filter(|_| self.plain().0.len() == 1) {
            Some(v) => Range::at(v.recip()),
            None => range.through(None, -1.0)?,
        };
        Some(Growth::only(scale.to(&-Q::one()), range))
    }

    fn to_power(&self, by: f64) -> Option<Self> {
        let e = exact(by)?;
        if e.is_integer() {
            let n = e.abs().to_integer().to_u32().filter(|n| *n <= POWER);
            if let Some(n) = n {
                let mut all = Growth::constant(Q::one());
                for _ in 0..n {
                    all = all.times(self)?;
                }
                return if e.is_negative() {
                    all.inverse()
                } else {
                    Some(all)
                };
            }
        }
        if self.as_constant().is_some_and(|v| v.is_zero()) {
            return e.is_positive().then(Growth::default);
        }
        let (scale, range) = self.lead()?;
        let fits = range.is_positive() || (e.is_integer() && range.is_negative());
        let range = fits.then(|| range.through(None, by))??;
        Some(Growth::only(scale.to(&e), range))
    }

    fn exp(&self) -> Option<Self> {
        let (mut scale, mut rest) = (Scale::one(), Growth::default());
        let mut plain = true;
        for (s, range) in &self.plain().0 {
            let own = range.point();
            match own {
                _ if *s <= Scale::one() => {
                    rest.0.insert(s.clone(), range.clone());
                }
                Some(v) if *s == Scale::t() => scale.rate = v.clone(),
                Some(v) if *s == Scale::ln_t() => scale.power = v.clone(),
                _ => plain = false,
            }
        }
        if plain {
            let (s, range) = rest.lead()?;
            // What goes to 0 is in a range with 0, at most as wide as there.
            let range = match s == Scale::one() {
                true => range,
                false => range.times(&Range(
                    End::At(Q::zero()),
                    End::At(s.share_of(&Scale::one())?),
                )),
            };
            return Some(Growth::only(
                scale,
                range.through(Some(MathFunc::Exp), 0.0)?,
            ));
        }
        // Above, or below, a power of `t`.
        let steep = |by: i64| Growth::only(Scale::ln_t(), Range::at(whole(by)));
        if !self.clone().plus(&steep(-STEEP)).signs().0 {
            let scale = Scale::t().to(&whole(STEEP));
            return Some(Growth::only(scale, Range(End::At(Q::one()), End::Above)));
        }
        if !self.clone().plus(&steep(STEEP)).signs().1 {
            let scale = Scale::t().to(&whole(-STEEP));
            let range = Range(End::At(Q::zero()), End::At(Q::one()));
            return Some(Growth::only(scale, range));
        }
        None
    }

    fn ln(&self) -> Option<Self> {
        let (scale, range) = self.lead()?;
        if !range.is_positive() {
            return None;
        }
        let parts = [
            Growth::only(Scale::t(), Range::at(scale.rate)),
            Growth::only(Scale::ln_t(), Range::at(scale.power)),
            Growth::only(Scale::one(), range.through(Some(MathFunc::Log), 0.0)?),
        ];
        // `ln ln t`, which falls as a share of `ln t`.
        let share = exact(ln_t().ln() / ln_t() * (1.0 + 1e-9))?;
        let log = Range::at(scale.log).times(&Range(End::At(Q::zero()), End::At(share)));
        let sum = Growth::only(Scale::ln_t(), log);
        Some(parts.iter().fold(sum, |sum, part| sum.plus(part)))
    }

    fn abs(&self) -> Option<Self> {
        match self.signs() {
            (false, _) => Some(self.clone()),
            (true, false) => Some(self.scaled(&-Q::one())),
            (true, true) => {
                let (scale, range) = self.lead()?;
                let down = Range::at(-Q::one()).times(&range);
                let most = range.1.max(down.1);
                Some(Growth::only(scale, Range(End::At(Q::zero()), most)))
            }
        }
    }

    /// The smaller one, where that is known.
    fn min(&self, other: &Growth) -> Option<Self> {
        match self.clone().plus(&other.scaled(&-Q::one())).signs() {
            (_, false) => Some(self.clone()),
            (false, _) => Some(other.clone()),
            _ => None,
        }
    }

    /// A wave of what goes to a whole number of quarters of a turn, where one of `sin` and `cos`
    /// goes to 0: `sin(pi + r)` is `-r`, but for a factor just below 1.
    fn near_quarter(&self, func: MathFunc) -> Option<Self> {
        let quarters = &self.1 * whole(2);
        let rest = Growth(self.0.clone(), Q::zero());
        let (scale, range) = rest.lead()?;
        if !quarters.is_integer() || scale >= Scale::one() {
            return None;
        }
        let share = range.times(&Range::at(scale.share_of(&Scale::one())?));
        let most = share.outside().map(|v| v.lo.abs().max(v.hi.abs()))?;
        if most > 1.0 {
            return None;
        }
        // `sin(r) / r` and `cos(r)` are from `1 - r^2 / 2` to 1.
        let factor = Range(
            End::At(exact((1.0 - 0.5 * most * most).next_down())?),
            End::At(Q::one()),
        );
        let sin = rest.by(&Scale::one(), &factor);
        let cos = Growth::only(Scale::one(), factor);
        let quarter = (quarters.to_integer() % BigInt::from(4) + BigInt::from(4)) % BigInt::from(4);
        let down = -Q::one();
        let (sin, cos) = match quarter.to_i32()? {
            0 => (sin, cos),
            1 => (cos, sin.scaled(&down)),
            2 => (sin.scaled(&down), cos.scaled(&down)),
            _ => (cos.scaled(&down), sin),
        };
        match func {
            MathFunc::Sin => sin.short(),
            MathFunc::Cos => cos.short(),
            _ => sin.times(&cos.inverse()?),
        }
    }

    /// `func` of it.
    fn through(&self, func: MathFunc) -> Option<Self> {
        let one = || Growth::constant(Q::one());
        let half = || exact(0.5);
        match func {
            MathFunc::Exp => return self.exp(),
            MathFunc::Expm1 => return Some(self.exp()?.plus(&Growth::constant(-Q::one()))),
            MathFunc::Log => return self.ln(),
            MathFunc::Log1p => return self.clone().plus(&one()).ln(),
            MathFunc::Log2 | MathFunc::Log10 => {
                let base = Range::at(whole(if func == MathFunc::Log2 { 2 } else { 10 }));
                let base = Growth::only(Scale::one(), base.through(Some(MathFunc::Log), 0.0)?);
                return self.ln()?.times(&base.inverse()?);
            }
            MathFunc::Sqrt => return self.to_power(0.5),
            MathFunc::Sin | MathFunc::Cos | MathFunc::Tan => {
                if let Some(own) = self.near_quarter(func) {
                    return Some(own);
                }
            }
            MathFunc::Abs => return self.abs(),
            MathFunc::Sinh | MathFunc::Cosh => {
                let down = self.scaled(&-Q::one()).exp()?;
                let sign = if func == MathFunc::Cosh { 1 } else { -1 };
                let twice = self.exp()?.plus(&down.scaled(&whole(sign)));
                return Some(twice.scaled(&half()?));
            }
            _ => {}
        }
        let (scale, range) = self.lead()?;
        if scale <= Scale::one() {
            let range = match scale == Scale::one() {
                true => range,
                false => {
                    let most = End::At(scale.share_of(&Scale::one())?);
                    range.times(&Range(End::At(Q::zero()), most))
                }
            };
            let own = range.outside()?;
            let inside = match func {
                MathFunc::Asin | MathFunc::Acos => own.lo >= -1.0 && own.hi <= 1.0,
                MathFunc::Atanh => own.lo > -1.0 && own.hi < 1.0,
                MathFunc::Acosh => own.lo >= 1.0,
                MathFunc::Entropy => own.lo >= 0.0,
                _ => true,
            };
            let range = inside.then(|| range.through(Some(func), 0.0))??;
            // A pole in it, where there is no value.
            let bounded = range.0 != End::Below && range.1 != End::Above;
            return bounded.then(|| Growth::only(Scale::one(), range));
        }
        // What is far from 0, or of any size.
        let sign = (range.is_positive() as i64) - (range.is_negative() as i64);
        let odd = |of: &dyn Fn(&Growth) -> Option<Growth>| match sign {
            1 => of(self),
            -1 => Some(of(&self.scaled(&-Q::one()))?.scaled(&-Q::one())),
            _ => None,
        };
        // `ln(x + sqrt(x^2 + by))`
        let area = |x: &Growth, by: i64| {
            let square = x.times(x)?.plus(&Growth::constant(whole(by)));
            x.clone().plus(&square.to_power(0.5)?).ln()
        };
        let (near, far) = match func {
            MathFunc::Entropy => return self.times(&self.ln()?),
            MathFunc::SignedPower(p) => return odd(&|x| x.to_power(p.exponent())),
            MathFunc::Asinh => return odd(&|x| area(x, 1)),
            MathFunc::Acosh if sign > 0 => return area(self, -1),
            MathFunc::Softplus => return self.exp()?.plus(&one()).ln(),
            MathFunc::Sin | MathFunc::Cos => (-1.0, 1.0),
            // The others take it to be 1 away from 0 at least.
            _ if !self.is_past_one() => return None,
            MathFunc::Tanh | MathFunc::Erf | MathFunc::Sign if sign > 0 => (0.5, 1.0),
            MathFunc::Tanh | MathFunc::Erf | MathFunc::Sign if sign < 0 => (-1.0, -0.5),
            MathFunc::Tanh | MathFunc::Erf | MathFunc::Sign => (-1.0, 1.0),
            MathFunc::Atan if sign > 0 => (0.5, 2.0),
            MathFunc::Atan if sign < 0 => (-2.0, -0.5),
            MathFunc::Atan => (-2.0, 2.0),
            MathFunc::Sigmoid | MathFunc::NormCdf if sign > 0 => (0.5, 1.0),
            MathFunc::Sigmoid | MathFunc::NormCdf => (0.0, 1.0),
            _ => return None,
        };
        Some(Growth::only(
            Scale::one(),
            Range::of(Interval::new(near, far))?,
        ))
    }

    /// What `root` is where each column is as `column` says. `None` where that is not known, or
    /// the function may have no value there, or after `work` nodes.
    pub(crate) fn of(
        model: &ModelRepr,
        root: ExprId,
        column: &dyn Fn(usize) -> Growth,
        work: &Cell<usize>,
    ) -> Option<Self> {
        work.set(work.get().checked_sub(1)?);
        let of = |id: ExprId| Growth::of(model, id, column, work);
        let node = model.arena.get(root);
        let number = |id: ExprId| match model.arena.get(id) {
            ExprNode::Constant(v) => Some(*v),
            ExprNode::Parameter { value, .. } if value.len() == 1 => Some(value[0]),
            _ => None,
        };
        let value = match node {
            ExprNode::Constant(v) => Growth::constant(exact(*v)?),
            ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } => {
                let [v] = v[..] else {
                    return None;
                };
                Growth::constant(exact(v)?)
            }
            ExprNode::Variable { index, .. } => column(*index),
            ExprNode::BinaryOp { op, left, right } => match (op, number(*right)) {
                (BinOp::Pow, Some(by)) => of(*left)?.to_power(by)?,
                (BinOp::Add, _) => of(*left)?.plus(&of(*right)?),
                (BinOp::Sub, _) => of(*left)?.plus(&of(*right)?.scaled(&-Q::one())),
                (BinOp::Mul, _) => of(*left)?.times(&of(*right)?)?,
                (BinOp::Div, _) => of(*left)?.times(&of(*right)?.inverse()?)?,
                (BinOp::Pow, None) => of(*right)?.times(&of(*left)?.ln()?)?.exp()?,
            },
            ExprNode::UnaryOp { op, operand } => match op {
                UnOp::Neg => of(*operand)?.scaled(&-Q::one()),
                UnOp::Abs => of(*operand)?.abs()?,
            },
            ExprNode::SumOver { terms } => {
                let mut sum = Growth::default();
                for &term in terms {
                    sum = sum.plus(&of(term)?);
                }
                sum
            }
            ExprNode::FunctionCall { func, args } => {
                operands(node).ok()?;
                let mut all = Vec::with_capacity(args.len());
                for &arg in args {
                    all.push(of(arg)?);
                }
                let down = -Q::one();
                match func {
                    MathFunc::Min => {
                        let first = all.pop()?;
                        all.iter().try_fold(first, |least, v| least.min(v))?
                    }
                    MathFunc::Max => {
                        let first = all.pop()?.scaled(&down);
                        let least =
                            (all.iter()).try_fold(first, |least, v| least.min(&v.scaled(&down)));
                        least?.scaled(&down)
                    }
                    MathFunc::Prod if all.len() > 1 => {
                        let first = all.pop()?;
                        all.iter().try_fold(first, |product, v| product.times(v))?
                    }
                    MathFunc::Norm1 => {
                        let mut sum = Growth::default();
                        for v in &all {
                            sum = sum.plus(&v.abs()?);
                        }
                        sum
                    }
                    MathFunc::Norm2 => {
                        let mut sum = Growth::default();
                        for v in &all {
                            sum = sum.plus(&v.times(v)?);
                        }
                        sum.to_power(0.5)?
                    }
                    MathFunc::Centropy if all.len() == 2 => {
                        all[0].times(&all[0].ln()?.plus(&all[1].ln()?.scaled(&down)))?
                    }
                    MathFunc::Custom(_) => return None,
                    _ if all.len() == 1 => all[0].through(*func)?,
                    _ => return None,
                }
            }
            _ => return None,
        };
        value.short()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole as repr;
    use crate::{Expr, Model, ObjectiveSense, Var, VarType};

    /// `f(t)`, where it has a value that is known.
    fn grown(f: impl Fn(Var) -> Expr) -> Option<Growth> {
        let mut m = Model::new();
        let t = m.add_var(VarType::Continuous, 0.0, f64::INFINITY).unwrap();
        m.set_objective(ObjectiveSense::Minimize, f(t)).unwrap();
        let m = repr(&m);
        let t = |_| Growth::power(Q::one(), 1);
        Growth::of(&m, m.objective, &t, &Cell::new(1000))
    }

    /// Whether it can be negative and positive once `t` is large, and whether it has no end below.
    #[test]
    fn what_is_largest_decides() {
        type Case = (&'static str, fn(Var) -> Expr, (bool, bool), bool);
        let cases: [Case; 32] = [
            (
                "cube",
                |t| 1e9 * t.pow(2.0) - t.pow(3.0),
                (true, false),
                true,
            ),
            ("square", |t| t.pow(2.0) - 1e9 * t, (false, true), false),
            ("power", |t| t.pow(1.000001) - 1e9 * t, (false, true), false),
            ("root", |t| t.sqrt() - 1e-6 * t, (true, false), true),
            (
                "log",
                |t| t.log() - 1e3 * t.log().sqrt(),
                (false, true),
                false,
            ),
            (
                "log or power",
                |t| t.log() - t.pow(1e-3),
                (true, false),
                true,
            ),
            (
                "exp",
                |t| t.pow(50.0) - (1e-3 * t).exp(),
                (true, false),
                true,
            ),
            (
                "exps",
                |t| t.exp() - (1.0001 * t).exp(),
                (true, false),
                true,
            ),
            ("steep", |t| t.exp() - t.pow(2.0).exp(), (true, true), false),
            (
                "log of exp",
                |t| (t.exp() + 1.0).log() - 1.1 * t,
                (true, false),
                true,
            ),
            ("gone", |t| (-t).exp() * t.pow(50.0), (false, true), false),
            (
                "gone fast",
                |t| 0.5 - (-t.pow(2.0)).exp(),
                (false, true),
                false,
            ),
            ("quotient", |t| -t / (t + 1.0), (true, false), false),
            (
                "quotient to 1",
                |t| 2.0 - t / (t + 1.0),
                (false, true),
                false,
            ),
            (
                "just above 1",
                |t| 1.0 - (t + 1.0) / t,
                (true, false),
                false,
            ),
            ("wave", |t| t.sin(), (true, true), false),
            (
                "wave on a slope",
                |t| t.sin() - 1e-9 * t,
                (true, false),
                true,
            ),
            ("wave times t", |t| t * t.sin(), (true, true), false),
            (
                "wave near 0",
                |t| (1.0 / t).sin() - 0.1,
                (true, false),
                false,
            ),
            ("tanh", |t| 1.5 - t.tanh(), (false, true), false),
            ("atan", |t| -t.atan(), (true, false), false),
            ("sinh", |t| -t.sinh(), (true, false), true),
            ("cosh", |t| t.cosh() - t, (false, true), false),
            ("abs", |t| (5.0 - t).abs() - 2.0 * t, (true, false), true),
            ("max", |t| t.max(3.0) - 2.0 * t, (true, false), true),
            ("min", |t| t.min(3.0) - 4.0, (true, false), false),
            ("x ln x", |t| 9.0 * t - t.xlogx(), (true, false), true),
            (
                "signed power",
                |t| (3.0 - t).signed_pow(1.5) + t,
                (true, false),
                true,
            ),
            ("asinh", |t| (-t).asinh() + 9.0, (true, false), true),
            ("acosh", |t| 2.0 * t.acosh() - t.log(), (false, true), false),
            ("softplus", |t| t.softplus() - 2.0 * t, (true, false), true),
            (
                "softplus below",
                |t| (-t).softplus() - 0.1,
                (true, false),
                false,
            ),
        ];
        for (name, f, signs, falls) in cases {
            let own = grown(f).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(
                (own.signs(), own.falls()),
                (signs, falls),
                "{name}: {own:?}"
            );
        }
    }

    /// Where there is no value, or the two parts are as large and nothing is known of the rest.
    #[test]
    fn what_has_no_value_is_not_known() {
        for f in [
            |t: Var| (3.0 - t).log(),
            |t: Var| (1.0 - t).sqrt(),
            |t: Var| t / (t - t),
            |t: Var| t.sin().log(),
            |t: Var| 1.0 / t.sin(),
            |t: Var| t.asin(),
            |t: Var| (1.0 / t).acosh(),
            |t: Var| (1.0 / t - 2.0).entropy(),
            |t: Var| (-1.0 / t).entropy(),
            |t: Var| t.tan(),
        ] {
            assert!(grown(f).is_none());
        }
        // 0 for every `t`, and 1/2 for a large one.
        for f in [
            |t: Var| (t.pow(2.0) + 1.0).sqrt() - t,
            |t: Var| (t.pow(2.0) + t).sqrt() - t,
        ] {
            let own = grown(f).unwrap();
            assert!(own.signs() == (true, true) && !own.falls(), "{own:?}");
        }
    }

    #[test]
    fn whole_numbers_at_whole_steps() {
        let steps = |f: fn(Var) -> Expr| grown(f).unwrap().steps();
        assert_eq!(steps(|t| t.pow(2.0) - 3.0 * t + 7.0), Some(whole(1)));
        assert_eq!(steps(|t| t.pow(2.0) * 0.25 + t * 0.5), Some(whole(4)));
        assert_eq!(steps(|t| t + 0.5), None);
        assert_eq!(steps(|t| t.sqrt()), None);
    }

    /// It is an enclosure at each `t`: where floating point has the numbers, the value is in it.
    #[test]
    fn its_value_is_near() {
        for f in [
            |t: Var| t.pow(3.0) - 2.0 * t,
            |t: Var| t.log() * t.sqrt(),
            |t: Var| (0.01 * t).exp() + t,
        ] {
            let mut m = Model::new();
            let t = m.add_var(VarType::Continuous, 0.0, 1e9).unwrap();
            m.set_objective(ObjectiveSense::Minimize, f(t)).unwrap();
            let m = repr(&m);
            let own = grown(f).unwrap();
            for at in [3.0, 64.0, 1000.0] {
                let value = m.evaluate_expr(m.objective, &[at]);
                let near = own.value(at).unwrap();
                assert!((near - value).abs() <= 1e-9 * value.abs(), "{near} {value}");
            }
        }
    }
}
