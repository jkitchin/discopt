//! A model as plain data: generated at random, evaluated here independently of any solver and
//! of oximo, made smaller while it still fails, and written as an oximo model.

use oximo_core::prelude::*;
use oximo_core::Domain;

/// An expression.
#[derive(Clone, Debug, PartialEq)]
pub enum E {
    N(f64),
    X(usize),
    Add(Vec<E>),
    Mul(Vec<E>),
    Div(Box<E>, Box<E>),
    Pow(Box<E>, f64),
    PowOf(Box<E>, Box<E>),
    SignPow(Box<E>, f64),
    CEntropy(Box<E>, Box<E>),
    Atan2(Box<E>, Box<E>),
    Min(Box<E>, Box<E>),
    Max(Box<E>, Box<E>),
    F(F, Box<E>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum F {
    Neg,
    Abs,
    Sqrt,
    Cbrt,
    Exp,
    Exp2,
    Expm1,
    Log,
    Log2,
    Log10,
    Log1p,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Entropy,
    NormCdf,
}

pub const EASY: [F; 6] = [F::Neg, F::Abs, F::Sqrt, F::Exp, F::Log, F::Sin];
pub const ALL: [F; 25] = [
    F::Neg,
    F::Abs,
    F::Sqrt,
    F::Cbrt,
    F::Exp,
    F::Exp2,
    F::Expm1,
    F::Log,
    F::Log2,
    F::Log10,
    F::Log1p,
    F::Sin,
    F::Cos,
    F::Tan,
    F::Asin,
    F::Acos,
    F::Atan,
    F::Sinh,
    F::Cosh,
    F::Tanh,
    F::Asinh,
    F::Acosh,
    F::Atanh,
    F::Entropy,
    F::NormCdf,
];

/// By a series below 3 and a continued fraction above, to full precision.
fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    let scale = (-x * x).exp() / std::f64::consts::PI.sqrt();
    if x < 3.0 {
        let (mut term, mut sum) = (2.0 * x, 2.0 * x);
        for n in 1..200 {
            term *= 2.0 * x * x / f64::from(2 * n + 1);
            sum += term;
        }
        1.0 - scale * sum
    } else {
        let tail = (1..80).rev().fold(x, |c, k| x + 0.5 * f64::from(k) / c);
        scale / tail
    }
}

impl F {
    fn at(self, t: f64) -> f64 {
        match self {
            F::Neg => -t,
            F::Abs => t.abs(),
            F::Sqrt => t.sqrt(),
            F::Cbrt => t.cbrt(),
            F::Exp => t.exp(),
            F::Exp2 => t.exp2(),
            F::Expm1 => t.exp_m1(),
            F::Log => t.ln(),
            F::Log2 => t.log2(),
            F::Log10 => t.log10(),
            F::Log1p => t.ln_1p(),
            F::Sin => t.sin(),
            F::Cos => t.cos(),
            F::Tan => t.tan(),
            F::Asin => t.asin(),
            F::Acos => t.acos(),
            F::Atan => t.atan(),
            F::Sinh => t.sinh(),
            F::Cosh => t.cosh(),
            F::Tanh => t.tanh(),
            F::Asinh => t.asinh(),
            F::Acosh => t.acosh(),
            F::Atanh => t.atanh(),
            F::Entropy if t == 0.0 => 0.0,
            F::Entropy => -t * t.ln(),
            F::NormCdf => 0.5 * erfc(-t / std::f64::consts::SQRT_2),
        }
    }
}

/// For `t < -10`, by Laplace's continued fraction: `normcdf` itself is 0 from -38.5 down.
fn ln_normcdf(t: f64) -> f64 {
    let below = (1..=60).rev().fold(-t, |rest, k| -t + f64::from(k) / rest);
    -0.5 * t * t - (below * std::f64::consts::TAU.sqrt()).ln()
}

impl E {
    pub fn f(f: F, e: E) -> E {
        E::F(f, Box::new(e))
    }

    /// The value at `x`, NaN where any part of it has none: infinity is no value.
    pub fn at(&self, x: &[f64]) -> f64 {
        let v = self.value(x);
        if v.is_finite() {
            v
        } else {
            f64::NAN
        }
    }

    fn value(&self, x: &[f64]) -> f64 {
        match self {
            E::N(v) => *v,
            E::X(k) => x[*k],
            E::Add(p) => p.iter().map(|e| e.at(x)).sum(),
            E::Mul(p) => p.iter().map(|e| e.at(x)).product(),
            E::Div(a, b) => a.at(x) / b.at(x),
            E::Pow(a, p) => a.at(x).powf(*p),
            // `powf` has a value for NaN to the power of 0.
            E::PowOf(a, b) => match a.at(x) {
                t if t.is_nan() => t,
                t => t.powf(b.at(x)),
            },
            E::SignPow(a, p) => match a.at(x) {
                0.0 => 0.0,
                t => t.signum() * t.abs().powf(*p),
            },
            E::CEntropy(a, b) => {
                let (a, b) = (a.at(x), b.at(x));
                (a + 1e-20) * ((a + 1e-20) / (b + 1e-20)).ln()
            }
            E::Atan2(a, b) => a.at(x).atan2(b.at(x)),
            E::Min(a, b) => least(a.at(x), b.at(x), 1.0),
            E::Max(a, b) => least(a.at(x), b.at(x), -1.0),
            E::F(f @ (F::Log | F::Log2 | F::Log10), a) => {
                let base = f.at(std::f64::consts::E);
                match &**a {
                    E::F(F::NormCdf, t) if t.at(x) < -10.0 => ln_normcdf(t.at(x)) * base,
                    _ => f.at(a.at(x)),
                }
            }
            E::F(f, a) => f.at(a.at(x)),
        }
    }

    fn children(&self) -> Vec<&E> {
        match self {
            E::N(_) | E::X(_) => vec![],
            E::Add(p) | E::Mul(p) => p.iter().collect(),
            E::Pow(a, _) | E::SignPow(a, _) | E::F(_, a) => vec![a],
            E::Div(a, b)
            | E::PowOf(a, b)
            | E::CEntropy(a, b)
            | E::Atan2(a, b)
            | E::Min(a, b)
            | E::Max(a, b) => vec![a, b],
        }
    }

    /// Whether a sine at `x` is that of a number past 1e12, of which too few digits are known
    /// for two programs to agree on the value.
    pub fn turns(&self, x: &[f64]) -> bool {
        let here = match self {
            E::F(F::Sin | F::Cos | F::Tan, a) => a.at(x).abs() > 1e12,
            _ => false,
        };
        here || self.children().iter().any(|c| c.turns(x))
    }

    pub fn size(&self) -> usize {
        1 + self.children().iter().map(|c| c.size()).sum::<usize>()
    }

    /// The same function with only what SCIP's adapter takes, if there is one.
    pub fn for_scip(&self) -> Option<E> {
        let of = |e: &E| e.for_scip();
        let boxed = |e: &E| of(e).map(Box::new);
        let sum = |a: E, c: f64, b: E| E::Add(vec![a, E::Mul(vec![E::N(c), b])]);
        let abs = |e: E| E::f(F::Abs, e);
        Some(match self {
            E::N(_) | E::X(_) => self.clone(),
            E::Add(p) => E::Add(p.iter().map(of).collect::<Option<_>>()?),
            E::Mul(p) => E::Mul(p.iter().map(of).collect::<Option<_>>()?),
            E::Div(a, b) => E::Div(boxed(a)?, boxed(b)?),
            E::Pow(a, p) => E::Pow(boxed(a)?, *p),
            E::PowOf(a, b) => E::f(F::Exp, E::Mul(vec![of(b)?, E::f(F::Log, of(a)?)])),
            E::SignPow(a, p) => E::SignPow(boxed(a)?, *p),
            E::CEntropy(a, b) => {
                // a ln a - a ln b
                let first = E::f(F::Neg, E::f(F::Entropy, of(a)?));
                sum(first, -1.0, E::Mul(vec![of(a)?, E::f(F::Log, of(b)?)]))
            }
            E::Atan2(..) => return None,
            E::Min(a, b) | E::Max(a, b) => {
                let (a, b) = (of(a)?, of(b)?);
                let c = if matches!(self, E::Min(..)) {
                    -0.5
                } else {
                    0.5
                };
                let mid = E::Mul(vec![E::N(0.5), E::Add(vec![a.clone(), b.clone()])]);
                sum(mid, c, abs(sum(a, -1.0, b)))
            }
            E::F(f, a) => {
                let a = of(a)?;
                let exp = |c: f64, a: &E| E::f(F::Exp, E::Mul(vec![E::N(c), a.clone()]));
                let scaled = |c: f64, e: E| E::Mul(vec![E::N(c), e]);
                match f {
                    F::Cbrt => E::SignPow(Box::new(a), 1.0 / 3.0),
                    F::Exp2 => exp(std::f64::consts::LN_2, &a),
                    F::Expm1 => E::Add(vec![E::f(F::Exp, a), E::N(-1.0)]),
                    F::Log2 => scaled(std::f64::consts::LOG2_E, E::f(F::Log, a)),
                    F::Log10 => scaled(std::f64::consts::LOG10_E, E::f(F::Log, a)),
                    F::Log1p => E::f(F::Log, E::Add(vec![a, E::N(1.0)])),
                    F::Tan => E::Div(Box::new(E::f(F::Sin, a.clone())), Box::new(E::f(F::Cos, a))),
                    F::Sinh => scaled(0.5, sum(exp(1.0, &a), -1.0, exp(-1.0, &a))),
                    F::Cosh => scaled(0.5, sum(exp(1.0, &a), 1.0, exp(-1.0, &a))),
                    F::Tanh => {
                        let below = E::Add(vec![exp(2.0, &a), E::N(1.0)]);
                        E::Add(vec![
                            E::N(1.0),
                            E::Div(Box::new(E::N(-2.0)), Box::new(below)),
                        ])
                    }
                    F::Asin | F::Acos | F::Atan | F::Asinh | F::Acosh | F::Atanh | F::NormCdf => {
                        return None
                    }
                    f => E::f(*f, a),
                }
            }
        })
    }

    /// Smaller expressions to try in place of this one.
    fn smaller(&self) -> Vec<E> {
        let mut out: Vec<E> = match self {
            E::N(v) => simpler(*v).into_iter().map(E::N).collect(),
            E::X(_) => vec![E::N(0.0), E::N(1.0)],
            _ => self.children().into_iter().cloned().collect(),
        };
        let pair = |a: &E, b: &E, make: fn(Box<E>, Box<E>) -> E, out: &mut Vec<E>| {
            out.extend(
                a.smaller()
                    .into_iter()
                    .map(|s| make(Box::new(s), Box::new(b.clone()))),
            );
            out.extend(
                b.smaller()
                    .into_iter()
                    .map(|s| make(Box::new(a.clone()), Box::new(s))),
            );
        };
        match self {
            E::Add(p) | E::Mul(p) => {
                let wrap = |p: Vec<E>| match self {
                    E::Add(_) => E::Add(p),
                    _ => E::Mul(p),
                };
                for k in 0..p.len() {
                    if p.len() > 1 {
                        let mut less = p.clone();
                        less.remove(k);
                        out.push(wrap(less));
                    }
                    for s in p[k].smaller() {
                        let mut other = p.clone();
                        other[k] = s;
                        out.push(wrap(other));
                    }
                }
            }
            E::Pow(a, p) => {
                out.extend(a.smaller().into_iter().map(|s| E::Pow(Box::new(s), *p)));
                out.extend(simpler(*p).into_iter().map(|q| E::Pow(a.clone(), q)));
            }
            E::SignPow(a, p) => {
                out.extend(a.smaller().into_iter().map(|s| E::SignPow(Box::new(s), *p)));
            }
            E::F(f, a) => out.extend(a.smaller().into_iter().map(|s| E::f(*f, s))),
            E::Div(a, b) => pair(a, b, E::Div, &mut out),
            E::PowOf(a, b) => pair(a, b, E::PowOf, &mut out),
            E::CEntropy(a, b) => pair(a, b, E::CEntropy, &mut out),
            E::Atan2(a, b) => pair(a, b, E::Atan2, &mut out),
            E::Min(a, b) => pair(a, b, E::Min, &mut out),
            E::Max(a, b) => pair(a, b, E::Max, &mut out),
            E::N(_) | E::X(_) => {}
        }
        out
    }
}

/// NaN if either is, unlike `f64::min`.
fn least(a: f64, b: f64, sign: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        sign * (sign * a).min(sign * b)
    }
}

/// Rounder numbers near `v`.
fn simpler(v: f64) -> Vec<f64> {
    let mut out = vec![];
    if !v.is_finite() || v == 0.0 {
        return out;
    }
    let mut add = |w: f64| {
        if w != v && !out.contains(&w) {
            out.push(w);
        }
    };
    if v.abs() != 1.0 {
        add(v.signum());
    }
    if v.fract() != 0.0 {
        add(v.round());
        add((v * 10.0).round() / 10.0);
        add((v * 1000.0).round() / 1000.0);
    } else if v.abs() > 2.0 {
        add((v / 2.0).trunc());
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Real,
    Int,
    Bin,
    /// 0 or from this number up.
    Semi(f64),
    SemiInt(f64),
}

impl Kind {
    pub fn is_whole(self) -> bool {
        matches!(self, Kind::Int | Kind::Bin | Kind::SemiInt(_))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct V {
    pub kind: Kind,
    pub lo: f64,
    pub hi: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub lo: f64,
    pub body: E,
    pub hi: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Head {
    One(E),
    Two(E, E),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub vars: Vec<V>,
    pub rows: Vec<Row>,
    /// Norms of `terms` below a head.
    pub cones: Vec<(Vec<E>, Head)>,
    /// How many neighbours are not 0, and the variables with their weights.
    pub sets: Vec<(u8, Vec<(usize, f64)>)>,
    /// A switch, the value that turns the row on, and the row.
    pub switches: Vec<(usize, bool, Row)>,
    pub objective: E,
    pub maximize: bool,
    /// A point that satisfies everything.
    pub planted: Option<Vec<f64>>,
}

impl Spec {
    /// Whether a violation at `x` says something: past 1e12 numbers are further apart than the
    /// tolerance, and a row of large terms that cancel has no point that holds it.
    pub fn tells(&self, x: &[f64]) -> bool {
        let rows = self
            .rows
            .iter()
            .chain(self.switches.iter().map(|(_, _, r)| r));
        let terms = self.cones.iter().flat_map(|(terms, _)| terms);
        let mut parts = rows.map(|r| &r.body).chain(terms);
        x.iter().all(|v| v.abs() <= 1e12) && !parts.any(|e| e.turns(x))
    }

    /// The most that `x` violates anything by. A row counts relative to the largest of 1, its
    /// side and, unless `strict`, what a move of the variables by their own size, or 1, would
    /// change by the slopes at `x`: the solver allows a row what a move of 1e-6 makes of it. A
    /// function without a value is a violation without measure.
    pub fn violation(&self, x: &[f64], strict: bool) -> f64 {
        let slopes = |f: &dyn Fn(&[f64]) -> f64| -> f64 {
            let one = |k: usize| {
                let h = 1e-6 * x[k].abs().max(1.0);
                let mut y = x.to_vec();
                y[k] = x[k] + h;
                let up = f(&y);
                y[k] = x[k] - h;
                let slope = (up - f(&y)) / (2.0 * h);
                if slope.is_finite() {
                    slope.abs() * x[k].abs().max(1.0)
                } else {
                    0.0
                }
            };
            if strict {
                0.0
            } else {
                (0..x.len()).map(one).sum()
            }
        };
        let mut worst = 0.0_f64;
        let mut add = |v: f64| {
            worst = if v.is_nan() || worst.is_nan() {
                f64::INFINITY
            } else {
                worst.max(v)
            };
        };
        let side = |v: f64, lo: f64, hi: f64| {
            let below = (lo - v) / lo.abs().max(1.0);
            let above = (v - hi) / hi.abs().max(1.0);
            let below = if lo == f64::NEG_INFINITY { 0.0 } else { below };
            let above = if hi == f64::INFINITY { 0.0 } else { above };
            if v.is_finite() {
                below.max(above).max(0.0)
            } else {
                f64::NAN
            }
        };
        let of_row = |r: &Row| match side(r.body.at(x), r.lo, r.hi) {
            v if v > 0.0 => {
                let size = [r.lo, r.hi].map(|s| if s.is_finite() { s.abs() } else { 0.0 });
                let size = size[0].max(size[1]).max(1.0);
                v * size / size.max(slopes(&|y| r.body.at(y)))
            }
            v => v,
        };
        for (v, &t) in self.vars.iter().zip(x) {
            match v.kind {
                Kind::Semi(l) | Kind::SemiInt(l) => {
                    add(side(t, l.max(v.lo), v.hi).min(t.abs()));
                }
                _ => add(side(t, v.lo, v.hi)),
            }
            if v.kind.is_whole() {
                add((t - t.round()).abs());
            }
        }
        for r in &self.rows {
            add(of_row(r));
        }
        for (terms, head) in &self.cones {
            let norm = |x: &[f64]| terms.iter().map(|t| t.at(x).powi(2)).sum::<f64>().sqrt();
            let over = |x: &[f64]| match head {
                Head::One(t) => norm(x) - t.at(x),
                Head::Two(u, v) => {
                    let (u, v) = (2.0 * u.at(x), v.at(x));
                    (2.0 * norm(x)).hypot(u - v) - u - v
                }
            };
            add(match over(x) {
                v if v > 0.0 => v / slopes(&over).max(slopes(&norm)).max(1.0),
                v => v,
            });
        }
        for (most, members) in &self.sets {
            let mut order = members.clone();
            order.sort_by(|a, b| a.1.total_cmp(&b.1));
            let size: Vec<f64> = order.iter().map(|m| x[m.0].abs()).collect();
            let most = usize::from(*most);
            let outside = |k: usize| {
                let all = size.iter().enumerate();
                all.filter(|(j, _)| *j < k || *j >= k + most)
                    .map(|p| *p.1)
                    .fold(0.0, f64::max)
            };
            add((0..size.len())
                .map(outside)
                .fold(f64::INFINITY, f64::min)
                .min(1e9));
        }
        for (switch, when, r) in &self.switches {
            if (x[*switch] > 0.5) == *when {
                add(of_row(r));
            }
        }
        add(if self.objective.at(x).is_finite() {
            0.0
        } else {
            f64::NAN
        });
        worst
    }

    pub fn is_linear(&self) -> bool {
        fn linear(e: &E) -> bool {
            match e {
                E::N(_) | E::X(_) => true,
                E::Add(p) => p.iter().all(linear),
                E::Mul(p) => p.len() == 2 && matches!(p[0], E::N(_)) && matches!(p[1], E::X(_)),
                _ => false,
            }
        }
        self.cones.is_empty()
            && self
                .rows
                .iter()
                .map(|r| &r.body)
                .chain([&self.objective])
                .all(linear)
    }

    pub fn for_scip(&self) -> Option<Spec> {
        let mut out = self.clone();
        for r in &mut out.rows {
            r.body = r.body.for_scip()?;
        }
        out.objective = out.objective.for_scip()?;
        Some(out)
    }

    pub fn size(&self) -> usize {
        let rows = self.rows.iter().map(|r| 3 + r.body.size()).sum::<usize>();
        let cones = self
            .cones
            .iter()
            .map(|c| 5 + c.0.iter().map(E::size).sum::<usize>());
        let switches = self.switches.iter().map(|s| 5 + s.2.body.size());
        let sets = self.sets.iter().map(|s| 3 + s.1.len());
        3 * self.vars.len()
            + rows
            + self.objective.size()
            + cones.sum::<usize>()
            + switches.sum::<usize>()
            + sets.sum::<usize>()
    }

    /// Smaller models to try in place of this one, the boldest first.
    pub fn smaller(&self) -> Vec<Spec> {
        let mut out = Vec::new();
        let mut with = |change: &dyn Fn(&mut Spec)| {
            let mut s = self.clone();
            change(&mut s);
            // Bounds that cross are no model in oximo.
            if s != *self && s.vars.iter().all(|v| v.lo <= v.hi) {
                out.push(s);
            }
        };
        for k in 0..self.rows.len() {
            with(&|s| drop(s.rows.remove(k)));
        }
        for k in 0..self.cones.len() {
            with(&|s| drop(s.cones.remove(k)));
        }
        for k in 0..self.sets.len() {
            with(&|s| drop(s.sets.remove(k)));
            for j in 0..self.sets[k].1.len() {
                if self.sets[k].1.len() > 2 {
                    with(&|s| {
                        s.sets[k].1.remove(j);
                    });
                }
            }
        }
        for k in 0..self.switches.len() {
            with(&|s| drop(s.switches.remove(k)));
        }
        for k in 0..self.vars.len() {
            if self.vars.len() > 1 && !self.uses(k) {
                with(&|s| s.remove_var(k));
            }
            if self.vars[k].kind != Kind::Real {
                with(&|s| s.vars[k].kind = Kind::Real);
            }
            for v in simpler(self.vars[k].lo) {
                with(&|s| s.vars[k].lo = v);
            }
            for v in simpler(self.vars[k].hi) {
                with(&|s| s.vars[k].hi = v);
            }
        }
        for smaller in self.objective.smaller() {
            with(&|s| s.objective = smaller.clone());
        }
        let row = |r: &Row| {
            let bodies = r
                .body
                .smaller()
                .into_iter()
                .map(|body| Row { body, ..r.clone() });
            let lows = simpler(r.lo).into_iter().map(|lo| Row { lo, ..r.clone() });
            let highs = simpler(r.hi).into_iter().map(|hi| Row { hi, ..r.clone() });
            let mut all: Vec<Row> = bodies.chain(lows).chain(highs).collect();
            if r.lo.is_finite() && r.hi.is_finite() && r.lo != r.hi {
                all.push(Row {
                    lo: f64::NEG_INFINITY,
                    ..r.clone()
                });
                all.push(Row {
                    hi: f64::INFINITY,
                    ..r.clone()
                });
            }
            all
        };
        for k in 0..self.rows.len() {
            for r in row(&self.rows[k]) {
                with(&|s| s.rows[k] = r.clone());
            }
        }
        for k in 0..self.switches.len() {
            for r in row(&self.switches[k].2) {
                with(&|s| s.switches[k].2 = r.clone());
            }
        }
        if self.maximize {
            with(&|s| {
                s.maximize = false;
                s.objective = E::f(F::Neg, s.objective.clone());
            });
        }
        out
    }

    fn uses(&self, k: usize) -> bool {
        fn has(e: &E, k: usize) -> bool {
            *e == E::X(k) || e.children().iter().any(|c| has(c, k))
        }
        let head = |h: &Head| match h {
            Head::One(t) => has(t, k),
            Head::Two(u, v) => has(u, k) || has(v, k),
        };
        self.rows.iter().any(|r| has(&r.body, k))
            || has(&self.objective, k)
            || self
                .cones
                .iter()
                .any(|(t, h)| t.iter().any(|e| has(e, k)) || head(h))
            || self.sets.iter().any(|s| s.1.iter().any(|m| m.0 == k))
            || self.switches.iter().any(|s| s.0 == k || has(&s.2.body, k))
    }

    fn remove_var(&mut self, k: usize) {
        fn shift(e: &mut E, k: usize) {
            match e {
                E::X(j) => *j -= usize::from(*j > k),
                E::N(_) => {}
                E::Add(p) | E::Mul(p) => p.iter_mut().for_each(|e| shift(e, k)),
                E::Pow(a, _) | E::SignPow(a, _) | E::F(_, a) => shift(a, k),
                E::Div(a, b)
                | E::PowOf(a, b)
                | E::CEntropy(a, b)
                | E::Atan2(a, b)
                | E::Min(a, b)
                | E::Max(a, b) => {
                    shift(a, k);
                    shift(b, k);
                }
            }
        }
        self.vars.remove(k);
        if let Some(p) = &mut self.planted {
            p.remove(k);
        }
        shift(&mut self.objective, k);
        self.rows.iter_mut().for_each(|r| shift(&mut r.body, k));
        for (terms, head) in &mut self.cones {
            terms.iter_mut().for_each(|e| shift(e, k));
            match head {
                Head::One(t) => shift(t, k),
                Head::Two(u, v) => {
                    shift(u, k);
                    shift(v, k);
                }
            }
        }
        for m in self.sets.iter_mut().flat_map(|s| s.1.iter_mut()) {
            m.0 -= usize::from(m.0 > k);
        }
        for s in &mut self.switches {
            s.0 -= usize::from(s.0 > k);
            shift(&mut s.2.body, k);
        }
    }

    /// Every number that an oximo model can hold as a parameter, in the order in which
    /// [`write`] asks for them.
    pub fn numbers(&self) -> Vec<f64> {
        let mut out = Vec::new();
        let m = Model::untyped("numbers");
        let xs = write_vars(self, &m);
        let mut number = |v: f64| {
            out.push(v);
            m.__constant(v).as_dynamic()
        };
        write_bodies(self, &m, &xs, &mut number);
        out
    }
}

pub fn write_vars<'a>(spec: &Spec, m: &'a Model) -> Vec<oximo_core::Expr<'a>> {
    let made = spec.vars.iter().enumerate().map(|(k, v)| {
        let domain = match v.kind {
            Kind::Real => Domain::Real,
            Kind::Int => Domain::Integer,
            Kind::Bin => Domain::Binary,
            Kind::Semi(threshold) => Domain::SemiContinuous { threshold },
            Kind::SemiInt(threshold) => Domain::SemiInteger { threshold },
        };
        let x = m.__var(format!("x{k}")).domain(domain);
        x.lb(v.lo).ub(v.hi).build().as_dynamic()
    });
    made.collect()
}

type Ex<'a> = oximo_core::Expr<'a>;

/// Constraints and the objective; `number` makes the expression of each number. Returns the
/// constraints of each row.
pub fn write_bodies<'a>(
    spec: &Spec,
    m: &'a Model,
    xs: &[Ex<'a>],
    number: &mut dyn FnMut(f64) -> Ex<'a>,
) -> Vec<std::ops::Range<usize>> {
    let mut places = Vec::new();
    for (k, r) in spec.rows.iter().enumerate() {
        let body = write(&r.body, xs, number);
        let first = m.constraints().len();
        add_row(m, &format!("r{k}"), body, r, number);
        places.push(first..m.constraints().len());
    }
    for (k, (terms, head)) in spec.cones.iter().enumerate() {
        let mut flat = |e: &E| {
            write(e, xs, number)
                .into_affine()
                .expect("cones are affine")
        };
        let terms: Vec<_> = terms.iter().map(&mut flat).collect();
        let name = format!("c{k}");
        match head {
            Head::One(t) => {
                let t = flat(t);
                m.add_soc_constraint(&name, terms, t);
            }
            Head::Two(u, v) => {
                let (u, v) = (flat(u), flat(v));
                m.add_rotated_soc_constraint(&name, terms, u, v);
            }
        }
    }
    for (k, (most, members)) in spec.sets.iter().enumerate() {
        let kind = if *most == 1 {
            SosType::Sos1
        } else {
            SosType::Sos2
        };
        let members: Vec<_> = members.iter().map(|(j, w)| (xs[*j].clone(), *w)).collect();
        m.add_sos_constraint(format!("s{k}"), kind, members);
    }
    for (k, (switch, when, r)) in spec.switches.iter().enumerate() {
        let body = write(&r.body, xs, number)
            .into_affine()
            .expect("switched rows are affine");
        let name = format!("i{k}");
        let b = xs[*switch].clone();
        let when = u8::from(*when);
        let (lo, hi) = (r.lo, r.hi);
        if lo == hi {
            m.add_indicator_constraint(name, b, when == 1, body.eq(lo));
        } else if lo == f64::NEG_INFINITY {
            m.add_indicator_constraint(name, b, when == 1, body.le(hi));
        } else if hi == f64::INFINITY {
            m.add_indicator_constraint(name, b, when == 1, body.ge(lo));
        } else {
            m.add_indicator_constraint(name.clone(), b.clone(), when == 1, body.clone().le(hi));
            m.add_indicator_constraint(name + "_low", b, when == 1, body.ge(lo));
        }
    }
    let objective = write(&spec.objective, xs, number);
    match spec.maximize {
        true => objective!(m, Max, objective),
        false => objective!(m, Min, objective),
    };
    places
}

fn add_row<'a>(
    m: &'a Model,
    name: &str,
    body: Ex<'a>,
    r: &Row,
    number: &mut dyn FnMut(f64) -> Ex<'a>,
) {
    if r.lo == r.hi {
        let side = number(r.lo);
        constraint!(m, name = name, body == side);
    } else if r.lo == f64::NEG_INFINITY {
        let side = number(r.hi);
        constraint!(m, name = name, body <= side);
    } else if r.hi == f64::INFINITY {
        let side = number(r.lo);
        constraint!(m, name = name, body >= side);
    } else {
        constraint!(m, name = name, r.lo <= body <= r.hi);
    }
}

fn write<'a>(e: &E, xs: &[Ex<'a>], number: &mut dyn FnMut(f64) -> Ex<'a>) -> Ex<'a> {
    let mut of = |e: &E| write(e, xs, number);
    match e {
        E::N(v) => number(*v),
        E::X(k) => xs[*k].clone(),
        E::Add(p) => {
            let all: Vec<Ex> = p.iter().map(of).collect();
            all.into_iter()
                .reduce(|a, b| (a + b).into_dynamic())
                .expect("a sum of something")
        }
        E::Mul(p) => {
            let all: Vec<Ex> = p.iter().map(of).collect();
            all.into_iter()
                .reduce(|a, b| (a * b).into_dynamic())
                .expect("a product of something")
        }
        E::Div(a, b) => (of(a) / of(b)).into_dynamic(),
        E::Pow(a, p) => of(a).powf(*p),
        E::PowOf(a, b) => of(a).pow(of(b)),
        E::SignPow(a, p) => of(a).signpow(*p).into_dynamic(),
        E::CEntropy(a, b) => of(a).centropy(of(b)).into_dynamic(),
        E::Atan2(a, b) => of(a).atan2(of(b)).into_dynamic(),
        E::Min(a, b) => of(a).min(of(b)).into_dynamic(),
        E::Max(a, b) => of(a).max(of(b)).into_dynamic(),
        E::F(f, a) => {
            let t = of(a);
            match f {
                F::Neg => return t.neg().into_dynamic(),
                F::Abs => t.abs(),
                F::Sqrt => t.sqrt(),
                F::Cbrt => t.cbrt(),
                F::Exp => t.exp(),
                F::Exp2 => t.exp2(),
                F::Expm1 => t.exp_m1(),
                F::Log => t.log(),
                F::Log2 => t.log2(),
                F::Log10 => t.log10(),
                F::Log1p => t.log1p(),
                F::Sin => t.sin(),
                F::Cos => t.cos(),
                F::Tan => t.tan(),
                F::Asin => t.asin(),
                F::Acos => t.acos(),
                F::Atan => t.atan(),
                F::Sinh => t.sinh(),
                F::Cosh => t.cosh(),
                F::Tanh => t.tanh(),
                F::Asinh => t.asinh(),
                F::Acosh => t.acosh(),
                F::Atanh => t.atanh(),
                F::Entropy => t.entropy(),
                F::NormCdf => t.norm_cdf(),
            }
            .into_dynamic()
        }
    }
}
