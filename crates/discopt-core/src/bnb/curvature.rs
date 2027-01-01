//! Convexity by the Hessian (#2610).
//!
//! The rules of [`crate::bnb::convex_model`] read a function's composition, and there is much that
//! they cannot see: `x^4 - x^2` away from 0, `x y` beside enough of `x^2 + y^4`, a sine on half of
//! a period, `log((a + b t) / q)`. A function of few variables can be asked itself: its Hessian
//! in interval arithmetic holds the Hessian at every point of a box, and is positive semidefinite
//! there if the matrix of the middles exceeds a bound on the norm of the rest. Boxes where that
//! does not show are split.
//!
//! What is tested is `H + rho g g'` with the gradient `g`. With `rho = 0` that is convexity. With
//! `rho > 0` it is the Hessian of `exp(rho f) / rho` but for a positive factor, so `exp(rho f)` is
//! convex, and with it every set `f <= c`: Fenchel's condition for a function that a
//! rising one of its values makes convex (Khajavirad, Michalek and Sahinidis 2012, section 2).
//! From this repository's `_relax/convexity/g_convexity.py`, `certificate.py` and
//! `interval_ad.py` (#181), which test one box by Gershgorin's circles and do not split.
//!
//! A function whose Hessian is singular somewhere, such as one that is linear along a ray, cannot
//! be proven this way; the rules are for those.

#![allow(clippy::neg_cmp_op_on_partial_ord)] // a NaN must count as not proven

use crate::bnb::elementary::Elementary;
use crate::bnb::pattern_bounds::definite;
use crate::bnb::spatial_build::{
    int_exp, iv_add, iv_call, iv_mul, iv_power, widen_exact0, Func, Iv, Node, NodeId,
};
use crate::clock::Instant;
use crate::expr::{BinOp, ExprArena, ExprId, ExprNode, MathFunc, UnOp};
use crate::presolve::directed::{add_up, mul_up, sub_up};
use std::collections::{BTreeMap, BTreeSet};

/// Most variables, and most boxes one box is split into.
pub(super) const MAX_SUPPORT: usize = 8;
const MAX_BOXES: usize = 3000;
/// Weights of the gradient that are tried, in units of 1 over the size of the function's change.
const RHO: [f64; 5] = [1.0, 3.0, 8.0, 20.0, 45.0];

const ZERO: Iv = (0.0, 0.0);

/// Value, gradient and lower triangle of the Hessian.
#[derive(Clone)]
struct Jet {
    v: Iv,
    g: Vec<Iv>,
    h: Vec<Iv>,
}

fn at(i: usize, j: usize) -> usize {
    let (i, j) = (i.max(j), i.min(j));
    i * (i + 1) / 2 + j
}

impl Jet {
    fn constant(v: Iv, n: usize) -> Self {
        Jet {
            v,
            g: vec![ZERO; n],
            h: vec![ZERO; n * (n + 1) / 2],
        }
    }

    fn add(&mut self, c: f64, o: &Jet) {
        let c = (c, c);
        self.v = iv_add(self.v, iv_mul(c, o.v));
        for (a, b) in self
            .g
            .iter_mut()
            .zip(&o.g)
            .chain(self.h.iter_mut().zip(&o.h))
        {
            *a = iv_add(*a, iv_mul(c, *b));
        }
    }

    /// `f(self)` for a function with this value, slope and second derivative.
    fn through(&self, v: Iv, d: Iv, dd: Iv) -> Jet {
        let n = self.g.len();
        let mut out = Jet::constant(v, n);
        for i in 0..n {
            out.g[i] = iv_mul(d, self.g[i]);
            for j in 0..=i {
                let own = iv_mul(dd, outer(&self.g, i, j));
                out.h[at(i, j)] = iv_add(iv_mul(d, self.h[at(i, j)]), own);
            }
        }
        out
    }

    fn times(&self, o: &Jet) -> Jet {
        let n = self.g.len();
        let mut out = Jet::constant(iv_mul(self.v, o.v), n);
        for i in 0..n {
            out.g[i] = iv_add(iv_mul(self.v, o.g[i]), iv_mul(o.v, self.g[i]));
            for j in 0..=i {
                let cross = iv_add(iv_mul(self.g[i], o.g[j]), iv_mul(self.g[j], o.g[i]));
                let ends = iv_add(iv_mul(self.v, o.h[at(i, j)]), iv_mul(o.v, self.h[at(i, j)]));
                out.h[at(i, j)] = iv_add(ends, cross);
            }
        }
        out
    }
}

/// Entry of `g g'`; a square on the diagonal.
fn outer(g: &[Iv], i: usize, j: usize) -> Iv {
    if i == j {
        iv_power(g[i], 2.0)
    } else {
        iv_mul(g[i], g[j])
    }
}

/// Value, slope and second derivative of `b ^ p`; `None` where one is not finite.
fn power(b: Iv, p: f64) -> Option<(Iv, Iv, Iv)> {
    if p == 1.0 {
        return Some((b, (1.0, 1.0), ZERO));
    }
    let whole = int_exp(p);
    // `b^(p - 1)` is smooth at 0 only for whole positive powers.
    if whole.is_none() && b.0 <= 0.0 || p < 0.0 && b.0 <= 0.0 && b.1 >= 0.0 {
        return None;
    }
    let v = iv_power(b, p);
    let lower = |k: f64| match whole {
        Some(_) if p == k => (1.0, 1.0),
        Some(_) => iv_power(b, p - k),
        None => iv_mul(v, iv_power(b, -k)), // `p - k` may round
    };
    let d = iv_mul((p, p), lower(1.0));
    // For whole `p` the product is exact or rounds; both are covered.
    let c = iv_mul((p, p), widen_exact0((p - 1.0, p - 1.0)));
    let dd = if p == 2.0 {
        (2.0, 2.0)
    } else {
        iv_mul(c, lower(2.0))
    };
    Some((v, d, dd))
}

/// The same of `f(b)`.
fn called(f: Func, b: Iv) -> Option<(Iv, Iv, Iv)> {
    let minus = |v: Iv| (-v.1, -v.0);
    let one = (1.0, 1.0);
    let square = |v: Iv| iv_power(v, 2.0);
    let v = iv_call(f, b);
    let log = |scale: f64| {
        let k = widen_exact0((1.0 / scale, 1.0 / scale));
        let d = iv_power(b, -1.0);
        (v, iv_mul(k, d), minus(iv_mul(k, square(d))))
    };
    let needs = match f {
        Func::Log | Func::Log2 | Func::Log10 | Func::Sqrt | Func::Entropy => 0.0,
        _ => f64::NEG_INFINITY,
    };
    if !(b.0 > needs) {
        return None;
    }
    Some(match f {
        Func::Exp => (v, v, v),
        Func::Expm1 => {
            let e = iv_call(Func::Exp, b);
            (v, e, e)
        }
        Func::Log => log(1.0),
        Func::Log2 => log(std::f64::consts::LN_2),
        Func::Log10 => log(std::f64::consts::LN_10),
        Func::Sqrt => {
            let d = iv_mul((0.5, 0.5), iv_power(v, -1.0));
            (v, d, iv_mul((-0.5, -0.5), iv_mul(d, iv_power(b, -1.0))))
        }
        Func::Sin => (v, iv_call(Func::Cos, b), minus(v)),
        Func::Cos => (v, minus(iv_call(Func::Sin, b)), minus(v)),
        Func::Tanh => {
            let d = iv_add(one, minus(square(v)));
            (v, d, iv_mul((-2.0, -2.0), iv_mul(v, d)))
        }
        Func::Erf => {
            let c = widen_exact0((
                std::f64::consts::FRAC_2_SQRT_PI,
                std::f64::consts::FRAC_2_SQRT_PI,
            ));
            let d = iv_mul(c, iv_call(Func::Exp, minus(square(b))));
            (v, d, iv_mul((-2.0, -2.0), iv_mul(b, d)))
        }
        Func::Abs if b.0 > 0.0 => (v, one, ZERO),
        Func::Abs if b.1 < 0.0 => (v, (-1.0, -1.0), ZERO),
        Func::Entropy => (v, iv_add(iv_call(Func::Log, b), one), iv_power(b, -1.0)),
        // The box leaves the domain.
        Func::Elementary(_) if !(v.0.is_finite() && v.1.is_finite()) => return None,
        Func::Elementary(e) => {
            let d = e.slope(b.0, b.1)?;
            let cube = || iv_mul(b, iv_power(d, 3.0));
            let dd = match e {
                Elementary::Tan => iv_mul((2.0, 2.0), iv_mul(v, d)),
                Elementary::Atan => iv_mul((-2.0, -2.0), iv_mul(b, square(d))),
                Elementary::Atanh => iv_mul((2.0, 2.0), iv_mul(b, square(d))),
                Elementary::Sinh | Elementary::Cosh => v,
                Elementary::Asin | Elementary::Acos => cube(),
                Elementary::Asinh | Elementary::Acosh => minus(cube()),
                Elementary::Log1p => minus(square(d)),
                Elementary::Sigmoid => iv_mul(d, iv_add(one, iv_mul((-2.0, -2.0), v))),
                Elementary::Softplus => iv_mul(d, iv_add(one, minus(d))),
                Elementary::NormCdf => minus(iv_mul(b, d)),
                Elementary::LogNormCdf => minus(iv_mul(d, iv_add(b, d))),
                Elementary::Sign => return None,
            };
            (v, d, dd)
        }
        Func::SignedPower(f) if b.0 > 0.0 => power(b, f.exponent())?,
        Func::SignedPower(f) if b.1 < 0.0 => {
            let (_, d, dd) = power(minus(b), f.exponent())?;
            (v, d, minus(dd))
        }
        Func::Abs | Func::SignedPower(_) | Func::Custom(_) => return None,
    })
}

/// A function of one variable over an interval: what holds its value, its slope and its second
/// derivative at each point there, with room for rounding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Along {
    /// The values.
    pub v: (f64, f64),
    /// The slopes.
    pub d: (f64, f64),
    /// The second derivatives.
    pub dd: (f64, f64),
}

impl Along {
    /// The number `v`.
    pub fn number(v: f64) -> Along {
        Along {
            v: (v, v),
            d: ZERO,
            dd: ZERO,
        }
    }

    /// The variable itself, from `lo` to `hi`.
    pub fn variable(lo: f64, hi: f64) -> Along {
        Along {
            v: (lo, hi),
            d: (1.0, 1.0),
            dd: ZERO,
        }
    }

    /// The sum.
    pub fn plus(&self, o: &Along) -> Along {
        Along {
            v: iv_add(self.v, o.v),
            d: iv_add(self.d, o.d),
            dd: iv_add(self.dd, o.dd),
        }
    }

    /// The product.
    pub fn times(&self, o: &Along) -> Along {
        let ends = iv_add(iv_mul(self.v, o.dd), iv_mul(o.v, self.dd));
        Along {
            v: iv_mul(self.v, o.v),
            d: iv_add(iv_mul(self.v, o.d), iv_mul(o.v, self.d)),
            dd: iv_add(ends, iv_mul((2.0, 2.0), iv_mul(self.d, o.d))),
        }
    }

    /// The power `p`; `None` where it is not smooth.
    pub fn power(&self, p: f64) -> Option<Along> {
        Some(self.through(power(self.v, p)?))
    }

    fn through(&self, (v, d, dd): (Iv, Iv, Iv)) -> Along {
        let own = iv_mul(dd, iv_power(self.d, 2.0));
        Along {
            v,
            d: iv_mul(d, self.d),
            dd: iv_add(iv_mul(d, self.dd), own),
        }
    }

    /// The expression `id` of variable `j`, which is `x`. `None` if it reads another one, is not
    /// smooth there or not finite.
    pub fn expression(arena: &ExprArena, id: ExprId, j: usize, x: &Along) -> Option<Along> {
        let of = |id: ExprId| Along::expression(arena, id, j, x);
        let found = match arena.get(id) {
            ExprNode::Constant(v) => Along::number(*v),
            ExprNode::Parameter { value, .. } if value.len() == 1 => Along::number(value[0]),
            ExprNode::Variable { index, size: 1, .. } if *index == j => *x,
            ExprNode::UnaryOp { op, operand } => match op {
                UnOp::Neg => Along::number(-1.0).times(&of(*operand)?),
                UnOp::Abs => {
                    let a = of(*operand)?;
                    a.through(called(Func::Abs, a.v)?)
                }
            },
            ExprNode::SumOver { terms } => {
                (terms.iter()).try_fold(Along::number(0.0), |all, &t| Some(all.plus(&of(t)?)))?
            }
            ExprNode::BinaryOp { op, left, right } => {
                let a = of(*left)?;
                match op {
                    BinOp::Add => a.plus(&of(*right)?),
                    BinOp::Sub => a.plus(&Along::number(-1.0).times(&of(*right)?)),
                    BinOp::Mul => a.times(&of(*right)?),
                    BinOp::Div => a.times(&of(*right)?.power(-1.0)?),
                    BinOp::Pow => match arena.get(*right) {
                        ExprNode::Constant(p) => a.power(*p)?,
                        _ => return None,
                    },
                }
            }
            ExprNode::FunctionCall { func, args } => match args[..] {
                [arg] => {
                    let a = of(arg)?;
                    a.through(called(Func::of(*func)?, a.v)?)
                }
                _ => return None,
            },
            _ => return None,
        };
        let ends = [found.v, found.d, found.dd];
        (ends.iter().all(|v| v.0.is_finite() && v.1.is_finite())).then_some(found)
    }
}

/// An expression of many variables over a box: what holds its value, its slopes and its second
/// derivatives at each point there, with room for rounding. What has no entry is 0.
#[derive(Clone, Debug, Default)]
pub struct Curved {
    /// The values.
    pub v: (f64, f64),
    /// The slopes, by variable.
    pub g: BTreeMap<usize, (f64, f64)>,
    /// The second derivatives by `i` and `j`, for `i >= j`.
    pub h: BTreeMap<(usize, usize), (f64, f64)>,
}

impl Curved {
    fn number(v: Iv) -> Curved {
        Curved {
            v,
            ..Default::default()
        }
    }

    fn add(&mut self, c: Iv, o: &Curved) {
        self.v = iv_add(self.v, iv_mul(c, o.v));
        for (&i, &b) in &o.g {
            let a = self.g.entry(i).or_insert(ZERO);
            *a = iv_add(*a, iv_mul(c, b));
        }
        for (&i, &b) in &o.h {
            let a = self.h.entry(i).or_insert(ZERO);
            *a = iv_add(*a, iv_mul(c, b));
        }
    }

    /// `f(self)` for a function with this value, slope and second derivative.
    fn through(&self, (v, d, dd): (Iv, Iv, Iv)) -> Curved {
        let mut out = Curved::number(v);
        out.add(d, self);
        out.v = v;
        if dd != ZERO {
            for (&i, &a) in &self.g {
                for (&j, &b) in self.g.range(..=i) {
                    let pair = if i == j {
                        iv_power(a, 2.0)
                    } else {
                        iv_mul(a, b)
                    };
                    let e = out.h.entry((i, j)).or_insert(ZERO);
                    *e = iv_add(*e, iv_mul(dd, pair));
                }
            }
        }
        out
    }

    fn times(&self, o: &Curved) -> Curved {
        let mut out = Curved::number(ZERO);
        out.add(self.v, o);
        out.add(o.v, self);
        out.v = iv_mul(self.v, o.v);
        for (&i, &a) in &self.g {
            for (&j, &b) in &o.g {
                let both = if i == j { (2.0, 2.0) } else { (1.0, 1.0) };
                let e = out.h.entry((i.max(j), i.min(j))).or_insert(ZERO);
                *e = iv_add(*e, iv_mul(both, iv_mul(a, b)));
            }
        }
        out
    }

    /// The expression `id` of scalar variables, of which `j` is in `ends[j]`. `None` if it is not
    /// smooth there or not finite.
    pub fn expression(arena: &ExprArena, id: ExprId, ends: &[(f64, f64)]) -> Option<Curved> {
        // Sums by a list, as they can be long and nested to the left.
        let (mut out, mut todo) = (Curved::number(ZERO), vec![(id, 1.0)]);
        while let Some((id, c)) = todo.pop() {
            match arena.get(id) {
                ExprNode::SumOver { terms } => todo.extend(terms.iter().map(|&t| (t, c))),
                ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand,
                } => todo.push((*operand, -c)),
                ExprNode::BinaryOp {
                    op: op @ (BinOp::Add | BinOp::Sub),
                    left,
                    right,
                } => {
                    todo.push((*left, c));
                    todo.push((*right, if *op == BinOp::Add { c } else { -c }));
                }
                _ => out.add((c, c), &Curved::term(arena, id, ends)?),
            }
        }
        let finite = |v: &Iv| v.0.is_finite() && v.1.is_finite();
        let fine = finite(&out.v) && out.g.values().all(finite) && out.h.values().all(finite);
        fine.then_some(out)
    }

    fn term(arena: &ExprArena, id: ExprId, ends: &[(f64, f64)]) -> Option<Curved> {
        let of = |id: ExprId| Curved::expression(arena, id, ends);
        let number = |id: ExprId| match arena.get(id) {
            ExprNode::Constant(v) => Some(*v),
            ExprNode::Parameter { value, .. } if value.len() == 1 => Some(value[0]),
            _ => None,
        };
        if let Some(v) = number(id) {
            return Some(Curved::number((v, v)));
        }
        Some(match arena.get(id) {
            ExprNode::Variable { index, size: 1, .. } => {
                let mut out = Curved::number(*ends.get(*index)?);
                out.g.insert(*index, (1.0, 1.0));
                out
            }
            ExprNode::UnaryOp {
                op: UnOp::Abs,
                operand,
            } => {
                let a = of(*operand)?;
                a.through(called(Func::Abs, a.v)?)
            }
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Mul if left == right => {
                    let a = of(*left)?;
                    a.through(power(a.v, 2.0)?)
                }
                BinOp::Mul => of(*left)?.times(&of(*right)?),
                BinOp::Div => {
                    let b = of(*right)?;
                    of(*left)?.times(&b.through(power(b.v, -1.0)?))
                }
                BinOp::Pow => match (number(*left), number(*right)) {
                    (_, Some(p)) => {
                        let a = of(*left)?;
                        a.through(power(a.v, p)?)
                    }
                    (Some(c), None) if c > 0.0 => {
                        let rate = iv_call(Func::of(MathFunc::Log)?, (c, c));
                        let mut a = Curved::number(ZERO);
                        a.add(rate, &of(*right)?);
                        a.through(called(Func::of(MathFunc::Exp)?, a.v)?)
                    }
                    _ => return None,
                },
                _ => return None,
            },
            ExprNode::FunctionCall { func, args } => match args[..] {
                [arg] => {
                    let a = of(arg)?;
                    a.through(called(Func::of(*func)?, a.v)?)
                }
                _ => return None,
            },
            _ => return None,
        })
    }
}

/// `sum c node` over the variables `vars`.
pub(super) struct Few<'a> {
    nodes: &'a [Node],
    terms: Vec<(f64, NodeId)>,
    /// What the terms read, children first.
    order: Vec<NodeId>,
    index: BTreeMap<usize, usize>,
    bounds: Vec<Iv>,
}

impl<'a> Few<'a> {
    /// `None` for more than [`MAX_SUPPORT`] variables or a variable without an end.
    pub(super) fn new(
        nodes: &'a [Node],
        terms: &[(f64, NodeId)],
        order: Vec<NodeId>,
        width: impl Fn(usize) -> Iv,
    ) -> Option<Self> {
        let vars: BTreeSet<usize> = (order.iter())
            .filter_map(|&id| match nodes[id] {
                Node::Var(j) => Some(j),
                _ => None,
            })
            .collect();
        let bounds: Vec<Iv> = vars.iter().map(|&j| width(j)).collect();
        let index: BTreeMap<usize, usize> = vars.into_iter().zip(0..).collect();
        let finite = bounds.iter().all(|b| b.0.is_finite() && b.1.is_finite());
        (index.len() <= MAX_SUPPORT && !index.is_empty() && finite).then(|| Few {
            nodes,
            terms: terms.to_vec(),
            order,
            index,
            bounds,
        })
    }

    /// The jet over a box; `None` where the function is not smooth in it.
    fn jet(&self, b: &[Iv]) -> Option<Jet> {
        let n = b.len();
        let mut all: BTreeMap<NodeId, Jet> = BTreeMap::new();
        for &id in &self.order {
            let own = match &self.nodes[id] {
                Node::Var(j) => {
                    let k = self.index[j];
                    let mut out = Jet::constant(b[k], n);
                    // A variable that cannot move is a number.
                    out.g[k] = if b[k].0 < b[k].1 || self.bounds[k].0 < self.bounds[k].1 {
                        (1.0, 1.0)
                    } else {
                        ZERO
                    };
                    out
                }
                Node::Const(v) => Jet::constant((*v, *v), n),
                Node::Sum(terms, c) => {
                    let mut out = Jet::constant((*c, *c), n);
                    terms.iter().for_each(|&(c, ch)| out.add(c, &all[&ch]));
                    out
                }
                Node::Pow(a, p) => {
                    let a = &all[a];
                    let (v, d, dd) = power(a.v, *p)?;
                    a.through(v, d, dd)
                }
                Node::Prod(factors) => {
                    let mut out: Option<Jet> = None;
                    for (a, p) in factors {
                        let a = &all[a];
                        let (v, d, dd) = power(a.v, *p)?;
                        let own = a.through(v, d, dd);
                        out = Some(match out {
                            Some(o) => o.times(&own),
                            None => own,
                        });
                    }
                    out?
                }
                Node::Call(f, a) => {
                    let a = &all[a];
                    let (v, d, dd) = called(*f, a.v)?;
                    a.through(v, d, dd)
                }
            };
            all.insert(id, own);
        }
        let mut out = Jet::constant(ZERO, n);
        self.terms.iter().for_each(|&(c, ch)| out.add(c, &all[&ch]));
        let ends = || out.g.iter().chain(&out.h);
        (ends().all(|v| v.0.is_finite() && v.1.is_finite())).then_some(out)
    }

    /// Is `H + rho g g'` positive semidefinite over the box?
    fn holds(&self, b: &[Iv], rho: f64) -> bool {
        let Some(jet) = self.jet(b) else {
            return false;
        };
        let n = b.len();
        let entry = |i: usize, j: usize| {
            let h = jet.h[at(i, j)];
            if rho == 0.0 {
                return h;
            }
            iv_add(h, iv_mul((rho, rho), outer(&jet.g, i, j)))
        };
        // Variables that are only in linear terms have a row of zeros.
        let used: Vec<usize> = (0..n)
            .filter(|&i| (0..n).any(|j| entry(i, j) != ZERO))
            .collect();
        let m = used.len();
        let mut low = vec![0.0; m];
        for (a, &i) in used.iter().enumerate() {
            let d = entry(i, i);
            if !(d.0 > 0.0) {
                return false;
            }
            low[a] = 1.0 / (0.5 * d.0 + 0.5 * d.1).sqrt();
        }
        // `D M D` with the diagonal near 1, for any `D` as good a test as `M`. The middle, and
        // a bound on every entry's distance from it, rounding included.
        let mut mid = vec![0.0; m * m];
        let mut radius = 0.0f64;
        for (a, &i) in used.iter().enumerate() {
            let mut sum = 0.0;
            for (b, &j) in used.iter().enumerate() {
                let e = entry(i, j);
                let c = 0.5 * e.0 + 0.5 * e.1;
                let far = sub_up(e.1, c).max(sub_up(c, e.0));
                mid[a * m + b] = low[a] * low[b] * c;
                let scale = mul_up(low[a], low[b]);
                let rounding = 8.0 * f64::EPSILON * scale * c.abs() + f64::MIN_POSITIVE;
                sum = add_up(sum, add_up(mul_up(far, scale), rounding));
            }
            radius = radius.max(sum);
        }
        if !(radius < 1.0) {
            return false;
        }
        // The norm of a symmetric matrix is at most its largest row sum.
        for a in 0..m {
            mid[a * m + a] -= radius * (1.0 + 4.0 * f64::EPSILON) + 2.0 * f64::EPSILON;
        }
        definite(&mid, m).is_some()
    }

    /// Whether `H + rho g g'` is proven positive semidefinite on the whole box. The function is
    /// then smooth there too.
    pub(super) fn proven(&self, rho: f64, deadline: Option<Instant>) -> bool {
        let mut open = vec![self.bounds.clone()];
        let mut seen = 0;
        while let Some(b) = open.pop() {
            seen += 1;
            if seen > MAX_BOXES || crate::clock::over(deadline) {
                return false;
            }
            if self.holds(&b, rho) {
                continue;
            }
            // A single point where it fails: no box around it will do.
            let middle: Vec<Iv> = b
                .iter()
                .map(|b| 0.5 * b.0 + 0.5 * b.1)
                .map(|v| (v, v))
                .collect();
            if !self.holds(&middle, rho) {
                return false;
            }
            let share = |k: usize| {
                let whole = self.bounds[k].1 - self.bounds[k].0;
                if whole > 0.0 {
                    (b[k].1 - b[k].0) / whole
                } else {
                    0.0
                }
            };
            let k = (0..b.len()).fold(0, |a, k| if share(k) > share(a) { k } else { a });
            let m = middle[k].0;
            if !(b[k].0 < m && m < b[k].1) {
                return false;
            }
            for half in [(b[k].0, m), (m, b[k].1)] {
                let mut own = b.clone();
                own[k] = half;
                open.push(own);
            }
        }
        true
    }

    /// The least of a few `rho` for which `exp(rho f)` is proven convex.
    pub(super) fn weight(&self, deadline: Option<Instant>) -> Option<f64> {
        let jet = self.jet(&self.bounds)?;
        // How much the function changes over the box: `exp` of 45 times that is still a number
        // to take tangents of.
        let change = (jet.v.1 - jet.v.0).min(
            (jet.g.iter().zip(&self.bounds))
                .map(|(g, b)| g.0.abs().max(g.1.abs()) * (b.1 - b.0))
                .sum(),
        );
        (change > 0.0 && change.is_finite())
            // Powers of 2, so that a function times one is exact.
            .then(|| RHO.map(|r| (r / change).log2().round().exp2()))?
            .into_iter()
            .find(|&rho| self.proven(rho, deadline))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signed_power::SignedPower;

    /// Slopes and second derivatives of every function hold the difference quotients.
    #[test]
    fn derivatives_hold() {
        let mut funcs = vec![
            Func::Exp,
            Func::Expm1,
            Func::Log,
            Func::Log2,
            Func::Log10,
            Func::Sqrt,
            Func::Sin,
            Func::Cos,
            Func::Tanh,
            Func::Erf,
            Func::Abs,
            Func::Entropy,
        ];
        funcs.extend(Elementary::ALL.map(Func::Elementary));
        let signed = [0.4, 1.852, 3.0].map(|p| SignedPower::new(p).unwrap());
        funcs.extend(signed.map(Func::SignedPower));
        let boxes = [
            (0.2, 0.7),
            (-0.8, -0.3),
            (-0.4, 0.5),
            (1.2, 2.9),
            (0.51, 0.52),
        ];
        let mut compared = 0;
        let mut check = |f: &dyn Fn(f64) -> f64, b: Iv, (v, d, dd): (Iv, Iv, Iv), name: &str| {
            for i in 1..20 {
                let t = b.0 + (b.1 - b.0) * f64::from(i) / 20.0;
                let h = 1e-4;
                let (l, m, u) = (f(t - h), f(t), f(t + h));
                let quotients = [
                    (v, m),
                    (d, (u - l) / (2.0 * h)),
                    (dd, (u - 2.0 * m + l) / (h * h)),
                ];
                for (iv, q) in quotients {
                    // Outside its domain a function has no value.
                    if q.is_nan() {
                        continue;
                    }
                    let tol = 1e-5 * (1.0 + q.abs());
                    assert!(iv.0 - tol <= q && q <= iv.1 + tol, "{name} {t} {iv:?} {q}");
                    compared += 1;
                }
            }
        };
        for f in funcs {
            for b in boxes {
                if let Some(all) = called(f, b) {
                    check(&|t| f.atom().f(t), b, all, &format!("{f:?}"));
                }
            }
        }
        for p in [2.0, 3.0, 4.0, -1.0, -2.0, 0.5, 1.7, -0.3] {
            for b in boxes {
                if let Some(all) = power(b, p) {
                    check(&|t: f64| t.powf(p), b, all, &format!("^{p}"));
                }
            }
        }
        assert!(compared > 4000, "{compared}");
        assert!(
            called(Func::Log, (0.0, 1.0)).is_none() && called(Func::Abs, (-1.0, 1.0)).is_none()
        );
        assert!(power((0.0, 1.0), 1.5).is_none() && power((-1.0, 1.0), -2.0).is_none());
        assert!(called(Func::Sqrt, (-1.0, 1.0)).is_none());
    }

    /// [`Along`] on composed expressions: the value at points, and the difference quotients.
    #[test]
    fn a_function_along_a_line_holds_its_derivatives() {
        use crate::expr::MathFunc;
        let mut a = ExprArena::new();
        let x = a.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let mut number = |v: f64| a.add(ExprNode::Constant(v));
        let [two, half, far] = [2.0, 0.5, 7.0].map(&mut number);
        let binary =
            |a: &mut ExprArena, op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
        let square = binary(&mut a, BinOp::Pow, x, two);
        let shifted = binary(&mut a, BinOp::Sub, far, square);
        let ratio = binary(&mut a, BinOp::Div, x, shifted);
        let root = binary(&mut a, BinOp::Pow, shifted, half);
        let wave = a.add(ExprNode::FunctionCall {
            func: MathFunc::Sin,
            args: vec![square],
        });
        let minus = a.add(ExprNode::UnaryOp {
            op: UnOp::Neg,
            operand: wave,
        });
        let product = binary(&mut a, BinOp::Mul, minus, root);
        let all = a.add(ExprNode::SumOver {
            terms: vec![ratio, product, half],
        });
        let other = a.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let mixed = binary(&mut a, BinOp::Add, all, other);
        let mut checks = 0;
        for (lo, hi) in [(0.1, 0.4), (-1.0, 1.0), (1.9, 2.0), (2.1, 2.2), (0.3, 0.3)] {
            let along = |id| Along::expression(&a, id, 0, &Along::variable(lo, hi));
            assert!(along(mixed).is_none());
            for id in [ratio, root, product, all] {
                let f = along(id).unwrap();
                for k in 0..=10 {
                    let (t, h) = (lo + (hi - lo) * f64::from(k) / 10.0, 1e-4);
                    let [l, m, u] = [t - h, t, t + h].map(|t| a.evaluate(id, &[t, 0.0]));
                    assert!(f.v.0 <= m && m <= f.v.1, "{m} {:?}", f.v);
                    let (d, dd) = ((u - l) / (2.0 * h), (u - 2.0 * m + l) / (h * h));
                    assert!(f.d.0 - 1e-4 <= d && d <= f.d.1 + 1e-4, "{d} {:?}", f.d);
                    assert!(
                        f.dd.0 - 1e-3 <= dd && dd <= f.dd.1 + 1e-3,
                        "{dd} {:?}",
                        f.dd
                    );
                    checks += 3;
                }
            }
            // The root of 7 - x^2 has an end.
            assert!(Along::expression(&a, root, 0, &Along::variable(2.0, 3.0)).is_none());
        }
        assert_eq!(checks, 5 * 4 * 11 * 3);
    }

    /// Values, slopes and second derivatives of expressions of three variables hold those at
    /// points of the box, by difference quotients, and have no entry where there is nothing.
    #[test]
    fn many_variables_hold_their_derivatives() {
        let mut a = ExprArena::new();
        let [x, y, z] = ["x", "y", "z"].map(|name| {
            let index = ["x", "y", "z"].iter().position(|n| *n == name).unwrap();
            a.add(ExprNode::Variable {
                name: name.into(),
                index,
                size: 1,
                shape: vec![],
            })
        });
        let [base, rate, three] = [1.02, -0.4, 3.0].map(|v| a.add(ExprNode::Constant(v)));
        let bin =
            |a: &mut ExprArena, op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
        // 1.02 ^ (-0.4 x) (y + 3) - y / z + (x - z)^2 x - exp(y z)
        let power = bin(&mut a, BinOp::Mul, rate, x);
        let power = bin(&mut a, BinOp::Pow, base, power);
        let more = bin(&mut a, BinOp::Add, y, three);
        let first = bin(&mut a, BinOp::Mul, power, more);
        let ratio = bin(&mut a, BinOp::Div, y, z);
        let gap = bin(&mut a, BinOp::Sub, x, z);
        let square = bin(&mut a, BinOp::Mul, gap, gap);
        let third = bin(&mut a, BinOp::Mul, square, x);
        let both = bin(&mut a, BinOp::Mul, y, z);
        let last = a.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![both],
        });
        let last = a.add(ExprNode::UnaryOp {
            op: UnOp::Neg,
            operand: last,
        });
        let start = bin(&mut a, BinOp::Sub, first, ratio);
        let all = a.add(ExprNode::SumOver {
            terms: vec![start, third, last],
        });
        let mut checks = 0;
        for ends in [
            [(0.5, 0.5), (1.0, 1.0), (2.0, 2.0)],
            [(0.0, 1.0), (-1.0, 0.5), (0.5, 1.5)],
            [(-3.0, -2.0), (0.1, 0.2), (-2.0, -1.0)],
        ] {
            let f = Curved::expression(&a, all, &ends).unwrap();
            assert_eq!((f.g.len(), f.h.len()), (3, 6));
            for k in 0..125 {
                let at = |j: usize, k: usize| {
                    ends[j].0
                        + (ends[j].1 - ends[j].0) * (k / 5usize.pow(j as u32) % 5) as f64 / 4.0
                };
                let p = [at(0, k), at(1, k), at(2, k)];
                let h = 1e-4;
                let value = |i: usize, s: f64, j: usize, t: f64| {
                    let mut q = p;
                    q[i] += s * h;
                    q[j] += t * h;
                    a.evaluate(all, &q)
                };
                let own = value(0, 0.0, 0, 0.0);
                assert!(f.v.0 <= own && own <= f.v.1);
                for i in 0..3 {
                    let d = (value(i, 1.0, i, 0.0) - value(i, -1.0, i, 0.0)) / (2.0 * h);
                    let g = f.g[&i];
                    assert!(g.0 - 1e-4 <= d && d <= g.1 + 1e-4, "{i} {d} {g:?}");
                    for j in 0..=i {
                        let corner = |s: f64, t: f64| value(i, s, j, t);
                        let dd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                            + corner(-1.0, -1.0))
                            / (4.0 * h * h);
                        let own = f.h[&(i, j)];
                        assert!(
                            own.0 - 1e-3 <= dd && dd <= own.1 + 1e-3,
                            "{i} {j} {dd} {own:?}"
                        );
                        checks += 1;
                    }
                }
            }
        }
        assert_eq!(checks, 3 * 125 * 6);
        // `z` may not pass 0 under the ratio, and a sum has no second derivatives.
        assert!(Curved::expression(&a, all, &[(0.0, 1.0), (0.0, 1.0), (-1.0, 1.0)]).is_none());
        let line = Curved::expression(&a, gap, &[(0.0, 1.0); 3]).unwrap();
        assert!(line.h.is_empty() && line.g.len() == 2);
        for (j, slope) in [(0, 1.0), (2, -1.0)] {
            let g = line.g[&j];
            assert!(g.0 <= slope && slope <= g.1 && g.1 - g.0 < 1e-14, "{g:?}");
        }
    }
}
