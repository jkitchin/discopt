//! Random models, each family with its own mix of parts.

use crate::spec::{Head, Kind, Row, Spec, ALL, E, EASY, F, V};

pub const FAMILIES: [&str; 15] = [
    "lp", "milp", "scaled", "choices", "qp", "cones", "nlp", "minlp", "allops", "poly", "tight",
    "edits", "wide", "bowls", "twins",
];

/// xorshift64* with a mixed seed.
pub struct Dice(u64);

impl Dice {
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Dice((z ^ (z >> 31)) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }

    /// A number as people write them, not 0.
    fn number(&mut self) -> f64 {
        let whole = 1.0 + self.below(6) as f64;
        let v = match self.below(5) {
            0 => 1.0,
            1 | 2 => whole,
            3 => whole / 2.0,
            _ => ((0.1 + 5.0 * self.unit()) * 100.0).round() / 100.0,
        };
        if self.chance(0.45) {
            -v
        } else {
            v
        }
    }
}

struct Mix {
    vars: (u64, u64),
    rows: (u64, u64),
    whole: f64,
    semi: f64,
    /// Chance of a variable without one bound or both.
    open: f64,
    square: f64,
    cones: f64,
    choices: bool,
    functions: &'static [F],
    /// Chance of a nonlinear part in a body.
    nonlinear: f64,
    depth: u32,
    /// Powers of ten that coefficients are spread over.
    spread: f64,
    /// Chance that an end of a variable's range is between a million and ten billion.
    far: f64,
    equal: f64,
    /// Chance that a side is just at the planted point.
    tight: f64,
    /// Chance that the planted point is not kept to.
    wild: f64,
    /// Bodies are sums of squares and exponentials of linear parts, rows are convex.
    convex: bool,
    /// Nonlinear parts are products of two functions of one inner part.
    twins: bool,
}

fn mix(family: &str) -> Mix {
    let base = Mix {
        vars: (1, 6),
        rows: (0, 6),
        whole: 0.0,
        semi: 0.0,
        open: 0.0,
        square: 0.0,
        cones: 0.0,
        choices: false,
        functions: &[],
        nonlinear: 0.0,
        depth: 2,
        spread: 0.0,
        far: 0.0,
        equal: 0.2,
        tight: 0.3,
        wild: 0.1,
        convex: false,
        twins: false,
    };
    match family {
        "lp" => Mix {
            vars: (1, 9),
            rows: (0, 10),
            open: 0.4,
            ..base
        },
        "milp" => Mix {
            vars: (1, 9),
            rows: (1, 9),
            whole: 0.7,
            open: 0.05,
            ..base
        },
        "scaled" => Mix {
            vars: (2, 8),
            rows: (1, 8),
            whole: 0.4,
            spread: 3.0,
            open: 0.1,
            ..base
        },
        "choices" => Mix {
            vars: (2, 8),
            rows: (0, 4),
            whole: 0.4,
            semi: 0.3,
            choices: true,
            ..base
        },
        "qp" => Mix {
            vars: (1, 5),
            rows: (0, 4),
            whole: 0.3,
            square: 0.5,
            ..base
        },
        "cones" => Mix {
            vars: (2, 6),
            rows: (0, 3),
            whole: 0.2,
            cones: 1.0,
            square: 0.05,
            ..base
        },
        "nlp" => Mix {
            vars: (1, 3),
            rows: (0, 3),
            functions: &EASY,
            nonlinear: 0.5,
            ..base
        },
        "minlp" => Mix {
            vars: (2, 4),
            rows: (0, 4),
            whole: 0.5,
            semi: 0.1,
            square: 0.2,
            choices: true,
            functions: &EASY,
            nonlinear: 0.3,
            ..base
        },
        "allops" => Mix {
            vars: (1, 3),
            rows: (0, 2),
            whole: 0.2,
            functions: &ALL,
            nonlinear: 0.7,
            depth: 3,
            ..base
        },
        "poly" => Mix {
            vars: (1, 4),
            rows: (0, 3),
            whole: 0.3,
            nonlinear: 0.6,
            ..base
        },
        "tight" => Mix {
            vars: (2, 4),
            rows: (1, 5),
            whole: 0.3,
            square: 0.3,
            functions: &EASY,
            nonlinear: 0.3,
            equal: 0.6,
            tight: 1.0,
            wild: 0.0,
            ..base
        },
        "edits" => Mix {
            vars: (2, 5),
            rows: (1, 5),
            whole: 0.4,
            square: 0.2,
            cones: 0.2,
            choices: true,
            functions: &EASY,
            nonlinear: 0.15,
            ..base
        },
        "wide" => Mix {
            vars: (3, 8),
            rows: (1, 4),
            whole: 0.8,
            open: 0.2,
            far: 0.35,
            equal: 0.4,
            tight: 0.5,
            ..base
        },
        "bowls" => Mix {
            vars: (1, 4),
            rows: (0, 3),
            whole: 0.2,
            open: 0.8,
            nonlinear: 0.5,
            equal: 0.1,
            convex: true,
            ..base
        },
        "twins" => Mix {
            vars: (1, 2),
            rows: (0, 1),
            open: 0.2,
            functions: &EASY,
            nonlinear: 1.0,
            twins: true,
            ..base
        },
        _ => panic!("no such family: {family}"),
    }
}

struct Maker {
    dice: Dice,
    mix: Mix,
    n: usize,
}

impl Maker {
    fn variable(&mut self) -> E {
        E::X(self.dice.below(self.n as u64) as usize)
    }

    fn coefficient(&mut self) -> f64 {
        if self.mix.far > 0.0 {
            let v = 1.0 + self.dice.below(17) as f64;
            return if self.dice.chance(0.45) { -v } else { v };
        }
        let v = self.dice.number();
        if self.mix.spread > 0.0 && self.dice.chance(0.5) {
            v * 10.0_f64
                .powf((2.0 * self.dice.unit() - 1.0) * self.mix.spread)
                .max(1e-9)
        } else {
            v
        }
    }

    fn term(&mut self, e: E) -> E {
        match self.dice.below(5) {
            0 => e,
            _ => E::Mul(vec![E::N(self.coefficient()), e]),
        }
    }

    /// A sum of terms in some of the variables.
    fn linear(&mut self) -> Vec<E> {
        let density = 0.3 + 0.7 * self.dice.unit();
        let mut out = Vec::new();
        for k in 0..self.n {
            if self.dice.chance(density) {
                out.push(self.term(E::X(k)));
            }
        }
        if out.is_empty() {
            let x = self.variable();
            out.push(self.term(x));
        }
        out
    }

    /// A linear part and, unless `flat`, some convex terms of linear parts.
    fn bowl(&mut self, flat: bool) -> E {
        let mut parts = if flat || self.dice.chance(0.7) {
            self.linear()
        } else {
            Vec::new()
        };
        for _ in 0..if flat { 0 } else { 1 + self.dice.below(3) } {
            let mut inner = self.linear();
            if self.dice.chance(0.5) {
                inner.push(E::N(self.dice.number()));
            }
            let inner = Box::new(E::Add(inner));
            let e = match self.dice.below(5) {
                0 => E::f(F::Exp, E::Mul(vec![E::N(0.25), *inner])),
                1 => E::Pow(inner, 4.0),
                _ => E::Pow(inner, 2.0),
            };
            let weight = self.dice.pick(&[0.5, 1.0, 1.0, 2.0]);
            parts.push(E::Mul(vec![E::N(weight), e]));
        }
        E::Add(parts)
    }

    fn body(&mut self) -> E {
        let mut parts = if self.dice.chance(0.8) {
            self.linear()
        } else {
            Vec::new()
        };
        if self.dice.chance(self.mix.square) {
            for _ in 0..=self.dice.below(3) {
                let (a, b) = (self.variable(), self.variable());
                let product = if a == b {
                    E::Pow(Box::new(a), 2.0)
                } else {
                    E::Mul(vec![a, b])
                };
                let term = self.term(product);
                parts.push(term);
            }
        }
        if self.dice.chance(self.mix.nonlinear) {
            for _ in 0..=self.dice.below(2) {
                let e = self.nonlinear(self.mix.depth);
                let term = self.term(e);
                parts.push(term);
            }
        }
        if parts.is_empty() {
            parts = self.linear();
        }
        if self.dice.chance(0.2) {
            parts.push(E::N(self.dice.number()));
        }
        E::Add(parts)
    }

    /// `t^p f(a t^m + b)`, where `t` is a multiple of a variable, or a line in one. What reads
    /// such a product as a whole is in no other family: their factors have nothing in common.
    fn twins(&mut self) -> E {
        let scale = self.dice.pick(&[0.1, 0.3, 0.5, 1.0, 2.0, 3.0, -0.2, -1.0]);
        let mut t = E::Mul(vec![E::N(scale), self.variable()]);
        if self.dice.chance(0.25) {
            t = E::Add(vec![t, E::N(self.dice.number())]);
        }
        let power = |p: f64| {
            if p == 1.0 {
                t.clone()
            } else {
                E::Pow(Box::new(t.clone()), p)
            }
        };
        let first = power(self.dice.pick(&[1.0, 2.0, 2.0, 3.0, 4.0, 6.0]));
        let f = if self.dice.chance(0.5) {
            F::Exp
        } else {
            self.dice.pick(self.mix.functions)
        };
        let inner = match f {
            F::Log | F::Sqrt => E::Add(vec![power(2.0), E::N(0.5)]),
            // Rarely past the largest number.
            _ => {
                let m = self.dice.pick(&[1.0, 2.0, 2.0, 4.0]);
                let a = self.dice.pick(if m == 1.0 {
                    &[-1.0, 0.25, 1.0]
                } else {
                    &[-1.0, -0.5, -0.02]
                });
                let inner = E::Mul(vec![E::N(a), power(m)]);
                match self.dice.chance(0.25) {
                    true => E::Add(vec![inner, E::N(self.dice.number())]),
                    false => inner,
                }
            }
        };
        E::Mul(vec![first, E::f(f, inner)])
    }

    fn nonlinear(&mut self, depth: u32) -> E {
        if self.mix.twins {
            return self.twins();
        }
        if depth == 0 {
            return match self.dice.below(3) {
                0 => self.variable(),
                1 => {
                    let x = self.variable();
                    E::Add(vec![self.term(x), E::N(self.dice.number())])
                }
                _ => {
                    let (x, y) = (self.variable(), self.variable());
                    E::Add(vec![self.term(x), self.term(y)])
                }
            };
        }
        let whole = self.dice.below(4) + 2;
        let mut a = self.nonlinear(depth - 1);
        // Powers of powers of a wide variable leave the range of numbers with any meaning.
        if self.mix.functions.is_empty() || self.dice.chance(0.35) {
            return match self.dice.below(4) {
                0 => E::Pow(Box::new(a), if depth > 1 { 2.0 } else { whole as f64 }),
                1 => E::Mul(vec![a, self.nonlinear(depth - 1)]),
                2 => E::Mul(vec![a, self.variable()]),
                _ => E::Add(vec![a, self.nonlinear(depth - 1)]),
            };
        }
        let everything = self.mix.functions.len() > 10;
        if everything && self.dice.chance(0.35) {
            let positive = |e: E| E::Add(vec![E::f(F::Abs, e), E::N(0.5)]);
            let b = self.nonlinear(0);
            return match self.dice.below(7) {
                0 => E::Div(Box::new(a), Box::new(positive(b))),
                1 => E::PowOf(Box::new(positive(a)), Box::new(b)),
                2 => E::SignPow(Box::new(a), self.dice.pick(&[0.5, 1.5, 2.0, 3.0, 1.852])),
                3 => E::CEntropy(Box::new(positive(a)), Box::new(positive(b))),
                // To the right of the jump, above it or below it.
                4 => match self.dice.below(3) {
                    0 => E::Atan2(Box::new(a), Box::new(positive(b))),
                    1 => E::Atan2(Box::new(positive(a)), Box::new(b)),
                    _ => E::Atan2(Box::new(E::f(F::Neg, positive(a))), Box::new(b)),
                },
                5 => E::Min(Box::new(a), Box::new(b)),
                _ => E::Max(Box::new(a), Box::new(b)),
            };
        }
        let f = self.dice.pick(self.mix.functions);
        // Keep arguments where the function is of a reasonable size and mostly defined.
        let third = |e: E| E::Mul(vec![E::N(0.25), e]);
        match f {
            F::Exp | F::Exp2 | F::Expm1 | F::Sinh | F::Cosh => a = third(a),
            F::Asin | F::Acos | F::Atanh | F::Tan => a = E::Mul(vec![E::N(0.1), a]),
            F::Log | F::Log2 | F::Log10 | F::Sqrt | F::Entropy if self.dice.chance(0.5) => {
                a = E::Add(vec![E::Pow(Box::new(a), 2.0), E::N(0.5)]);
            }
            F::Acosh => a = E::Add(vec![E::f(F::Abs, a), E::N(1.0)]),
            _ => {}
        }
        E::f(f, a)
    }

    fn sides(&mut self, at: Option<f64>) -> (f64, f64) {
        let inf = f64::INFINITY;
        let near = |d: &mut Dice, tight: f64| if d.chance(tight) { 0.0 } else { 6.0 * d.unit() };
        let tight = self.mix.tight;
        let centre = match at {
            Some(v) => v,
            None => 4.0 * self.dice.number(),
        };
        let size = 1.0 + 0.1 * centre.abs();
        let round = |v: f64, up: bool, d: &mut Dice| {
            let loose = near(d, tight) * size;
            let v = if up { v + loose } else { v - loose };
            // A side that people would write, on the right side of the point.
            match (loose > 0.0, up) {
                (false, _) => v,
                (_, true) => (v * 100.0).ceil() / 100.0,
                (_, false) => (v * 100.0).floor() / 100.0,
            }
        };
        if self.dice.chance(self.mix.equal) {
            return (centre, centre);
        }
        match self.dice.below(5) {
            0 | 1 => (-inf, round(centre, true, &mut self.dice)),
            2 | 3 => (round(centre, false, &mut self.dice), inf),
            _ => (
                round(centre, false, &mut self.dice),
                round(centre, true, &mut self.dice),
            ),
        }
    }
}

pub fn model(family: &str, seed: u64) -> Spec {
    let name = family
        .bytes()
        .fold(7u64, |h, b| h.wrapping_mul(131).wrapping_add(u64::from(b)));
    // Not every draw has a point in the domain of its functions.
    (0..1000)
        .find_map(|round| attempt(family, seed ^ (name << 20) ^ (round << 50)))
        .expect("a model within a thousand draws")
}

fn attempt(family: &str, seed: u64) -> Option<Spec> {
    let mix = mix(family);
    let mut dice = Dice::new(seed);
    let n = (mix.vars.0 + dice.below(mix.vars.1 - mix.vars.0 + 1)) as usize;
    let mut m = Maker { dice, mix, n };
    let inf = f64::INFINITY;
    let mut vars = Vec::new();
    let mut point = Vec::new();
    for _ in 0..n {
        let d = &mut m.dice;
        let lo = d.pick(&[0.0, 0.0, -1.0, -2.0, -5.0, 1.0]);
        let width = d.pick(&[1.0, 2.0, 3.0, 5.0, 10.0, 4.5]);
        let whole = d.chance(m.mix.whole);
        let mut v = V {
            kind: if whole { Kind::Int } else { Kind::Real },
            lo,
            hi: lo + width,
        };
        if whole && d.chance(0.5) {
            v = V {
                kind: Kind::Bin,
                lo: 0.0,
                hi: 1.0,
            };
        } else if d.chance(m.mix.semi) {
            let l = d.pick(&[0.5, 1.0, 2.0]);
            let kind = if whole {
                Kind::SemiInt(l)
            } else {
                Kind::Semi(l)
            };
            v = V {
                kind,
                lo: 0.0,
                hi: l + width.floor(),
            };
        } else if d.chance(m.mix.open) {
            match d.below(3) {
                0 => v.lo = -inf,
                1 => v.hi = inf,
                _ => (v.lo, v.hi) = (-inf, inf),
            }
        }
        if m.mix.far > 0.0 && v.kind != Kind::Bin {
            let end = |d: &mut Dice| (10.0_f64.powf(6.0 + 4.0 * d.unit())).round();
            if d.chance(m.mix.far) {
                v.lo = -end(d);
            }
            if d.chance(m.mix.far) {
                v.hi = end(d);
            }
        }
        let (a, b) = (v.lo.max(-8.0), v.hi.min(8.0));
        let t = match v.kind {
            Kind::Semi(_) | Kind::SemiInt(_) if d.chance(0.5) => 0.0,
            Kind::Semi(l) | Kind::SemiInt(l) => l + (b - l) * d.unit(),
            _ if d.chance(0.2) => d.pick(&[a, b]),
            _ => a + (b - a) * d.unit(),
        };
        let t = if v.kind.is_whole() {
            t.round().clamp(v.lo.ceil(), v.hi.floor())
        } else {
            t
        };
        point.push(t);
        vars.push(v);
    }
    let kept = !m.dice.chance(m.mix.wild);
    let mut spec = Spec {
        vars,
        rows: Vec::new(),
        cones: Vec::new(),
        sets: Vec::new(),
        switches: Vec::new(),
        objective: E::N(0.0),
        maximize: m.dice.chance(0.5),
        planted: None,
    };
    let count = m.mix.rows.0 + m.dice.below(m.mix.rows.1 - m.mix.rows.0 + 1);
    for _ in 0..count {
        let flat = m.mix.convex && !m.dice.chance(m.mix.nonlinear);
        let body = if m.mix.convex { m.bowl(flat) } else { m.body() };
        let v = body.at(&point);
        if !v.is_finite() || v.abs() > 1e7 {
            return None;
        }
        let (mut lo, mut hi) = m.sides(kept.then_some(v));
        if m.mix.convex && !flat {
            (lo, hi) = (-inf, if hi < inf { hi } else { v.max(lo) });
        }
        spec.rows.push(Row { lo, body, hi });
    }
    if m.dice.chance(m.mix.cones) {
        for _ in 0..=m.dice.below(2) {
            let terms: Vec<E> = (0..=m.dice.below(3)).map(|_| E::Add(m.linear())).collect();
            let norm = terms
                .iter()
                .map(|t| t.at(&point).powi(2))
                .sum::<f64>()
                .sqrt();
            let head = |least: f64, m: &mut Maker| {
                let mut parts = if m.dice.chance(0.6) {
                    m.linear()
                } else {
                    Vec::new()
                };
                let short = least - E::Add(parts.clone()).at(&point);
                if short > 0.0 || parts.is_empty() {
                    parts.push(E::N(
                        (short.max(0.0) + m.dice.unit()).mul_add(100.0, 0.0).ceil() / 100.0,
                    ));
                }
                E::Add(parts)
            };
            let head = if m.dice.chance(0.5) {
                Head::One(head(norm, &mut m))
            } else {
                // 2 u v >= norm^2
                let u = head(0.3, &mut m);
                let v = head(0.5 * norm * norm / u.at(&point), &mut m);
                Head::Two(u, v)
            };
            spec.cones.push((terms, head));
        }
    }
    if m.mix.choices {
        for _ in 0..m.dice.below(3) {
            let most = 1 + m.dice.below(2) as u8;
            let mut members: Vec<(usize, f64)> = Vec::new();
            for k in 0..n {
                if m.dice.chance(0.6) {
                    members.push((k, (10.0 * m.dice.unit()).round() + 0.01 * k as f64));
                }
            }
            if members.len() > usize::from(most) {
                spec.sets.push((most, members));
            }
        }
        let binaries: Vec<usize> = (0..n).filter(|&k| spec.vars[k].kind == Kind::Bin).collect();
        for _ in 0..m.dice.below(3) {
            if binaries.is_empty() {
                break;
            }
            let b = m.dice.pick(&binaries);
            let body = E::Add(m.linear());
            let when = m.dice.chance(0.5);
            let on = (point[b] > 0.5) == when;
            let (lo, hi) = m.sides((kept && on).then_some(body.at(&point)));
            spec.switches.push((b, when, Row { lo, body, hi }));
        }
    }
    spec.objective = if m.mix.convex {
        m.bowl(false)
    } else {
        m.body()
    };
    if m.mix.convex && spec.maximize {
        spec.objective = E::Mul(vec![E::N(-1.0), spec.objective]);
    }
    if m.dice.chance(0.03) {
        spec.objective = E::N(1.0);
    }
    if spec.violation(&point, true) <= crate::STRICT {
        spec.planted = Some(point);
    } else if family != "choices" && family != "minlp" && family != "edits" && kept {
        return None;
    }
    let v = spec
        .objective
        .at(spec.planted.as_deref().unwrap_or(&vec![0.5; n]));
    (v.is_finite() && v.abs() < 1e7 || spec.planted.is_none()).then_some(spec)
}

/// `spec` with some of its numbers and bounds changed, and the same shape.
pub fn edited(spec: &Spec, dice: &mut Dice) -> Spec {
    fn number(v: &mut f64, dice: &mut Dice) {
        if v.is_finite() && *v != 0.0 && dice.chance(0.12) {
            *v = match dice.below(4) {
                0 => *v + dice.number(),
                1 => *v * 2.0,
                2 => *v * 0.5,
                _ => dice.number(),
            };
        }
    }
    fn body(e: &mut E, dice: &mut Dice) {
        match e {
            E::N(v) => number(v, dice),
            E::X(_) => {}
            E::Add(p) | E::Mul(p) => p.iter_mut().for_each(|e| body(e, dice)),
            E::Pow(a, _) | E::SignPow(a, _) | E::F(_, a) => body(a, dice),
            E::Div(a, b)
            | E::PowOf(a, b)
            | E::CEntropy(a, b)
            | E::Atan2(a, b)
            | E::Min(a, b)
            | E::Max(a, b) => {
                body(a, dice);
                body(b, dice);
            }
        }
    }
    let mut out = spec.clone();
    out.planted = None;
    for r in &mut out.rows {
        body(&mut r.body, dice);
        // Sides on both ends are numbers of the model, not parameters.
        if r.lo == r.hi {
            number(&mut r.lo, dice);
            r.hi = r.lo;
        } else if r.lo == f64::NEG_INFINITY {
            number(&mut r.hi, dice);
        } else if r.hi == f64::INFINITY {
            number(&mut r.lo, dice);
        }
    }
    for (terms, head) in &mut out.cones {
        terms.iter_mut().for_each(|t| body(t, dice));
        match head {
            Head::One(t) => body(t, dice),
            Head::Two(u, v) => {
                body(u, dice);
                body(v, dice);
            }
        }
    }
    for s in &mut out.switches {
        body(&mut s.2.body, dice);
    }
    body(&mut out.objective, dice);
    for v in &mut out.vars {
        if dice.chance(0.15) && matches!(v.kind, Kind::Real | Kind::Int) {
            let (lo, hi) = (
                v.lo + dice.below(3) as f64 - 1.0,
                v.hi + dice.below(3) as f64 - 1.0,
            );
            if lo <= hi {
                (v.lo, v.hi) = (lo, hi);
            }
        }
    }
    out
}
