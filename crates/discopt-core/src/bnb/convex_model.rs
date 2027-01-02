//! Is a model convex, and how is it cut if it is (#2610)?
//!
//! [`ConvexModel::prove`] walks the canonical expression DAG of
//! [`crate::bnb::spatial_build`] with the composition rules of disciplined convex
//! programming (Grant, Boyd & Ye 2006), helped by the interval of every node over the
//! box. A verdict is a proof on that box; where no rule applies the model is "not
//! proven convex" and another method takes it.
//!
//! A proven model is stored as linear rows plus **atoms**: every nonlinear term gets
//! a column `t` with `t >= f(x)`, `f` convex. One column per term, rather than one per
//! row, is what lets a few tangents describe a sum of many terms (Tawarmalani &
//! Sahinidis 2005; Hijazi, Bonami & Ouorou 2014).
//!
//! [`ConvexModel::tangent`] linearises an atom at a point. The value and the slopes are
//! intervals that hold the exact ones, and the constant is lowered by what their
//! widths can be worth anywhere in the box, so rounding never makes a cut invalid.
//!
//! With `more`, what the rules leave open is tried by the Hessian, term by term and row by row
//! ([`crate::bnb::curvature`]), and a row `f <= c` need not be convex if `{f <= c}` is: it is
//! then replaced by one of the same points that is ([`wrapped`]).
//!
//! A term of one integer variable is cut by the line through its values at two
//! neighbouring integers instead: at every integer that lies below the function, and
//! between the two no tangent is as high. For a binary it is the term itself.

use crate::bnb::convex_solve::INF;
use crate::bnb::convex_terms::{ColMap, ConvexTerms, Sum, Term, TermKind};
use crate::bnb::curvature::Few;
use crate::bnb::elementary::Elementary;
use crate::bnb::mccormick_patch::{entropy_forms_enabled, Curv as Shape, Univariate};
use crate::bnb::spatial_build::{
    check_deadline, int_exp, iv_add, iv_call, iv_log, iv_mul, iv_power, widen_exact0, BuildRefusal,
    Canon, Func, Iv, Node, NodeId,
};
use crate::clock::Instant;
use crate::debug::{Column, Own, LIFTED_TEXT};
use crate::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use crate::lp::simplex::scaling::MAX_LINE_RANGE;
use crate::presolve::directed::{add_down, add_up, div_down, div_up, mul_up, sub_down, sub_up};
use crate::text::{univariate, Text};
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Cut coefficients this much smaller than the largest are folded into the constant.
const TINY_COEFF: f64 = 1e-9;
/// And what such a one may cost the cut (relative) for being small on its own. The MILP
/// engine takes back its bound where a row has entries of 1e-14 beside others of 1e6
/// (`ibs2`).
const TINY_LOSS: f64 = 1e-9;
/// The factor of an atom that is this much smaller than the largest of its row goes into the atom.
/// Ten times what the LP layer still sees, as a row may get a larger entry on its way there.
const FAINT: f64 = 10.0 * MAX_LINE_RANGE;
/// This close to an integer a point counts as one.
const AT_INTEGER: f64 = 1e-6;
/// A tangent steeper than this is left to a better placed point.
const MAX_SLOPE: f64 = 1e7;
/// Largest quadratic part tested for positive semidefiniteness with a full matrix, and the
/// most products of entries for a larger one (some seconds).
const MAX_QUADRATIC: usize = 500;
const MAX_WORK: u64 = 6_000_000_000;
/// Largest one tested in exact arithmetic, and the most digits of a number there.
const MAX_EXACT: usize = 60;
const MAX_EXACT_BITS: u64 = 4000;
/// Most coefficient products expanded for that test.
const MAX_PRODUCTS: usize = 1 << 20;
/// Largest error of a tangent of a singular quadratic part that is accepted.
const MAX_SLACK: f64 = 1e-7;
/// Exponents that add up to at most this much more than they may are taken for rounded ones.
const MAX_OVER: f64 = 1e-12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Curv {
    Affine,
    Convex,
    Concave,
    Unknown,
}
use Curv::{Affine, Concave, Convex, Unknown};

impl Curv {
    /// Convex or affine.
    fn vex(self) -> bool {
        matches!(self, Affine | Convex)
    }
    /// Concave or affine.
    fn cave(self) -> bool {
        matches!(self, Affine | Concave)
    }
    fn scaled(self, c: f64) -> Self {
        match self {
            Convex if c < 0.0 => Concave,
            Concave if c < 0.0 => Convex,
            k => k,
        }
    }
    fn plus(self, other: Self) -> Self {
        match (self, other) {
            (Affine, k) | (k, Affine) => k,
            (a, b) if a == b => a,
            _ => Unknown,
        }
    }
    fn when(self, holds: bool) -> Self {
        if holds {
            self
        } else {
            Unknown
        }
    }
}

/// The composition rules over one DAG and box.
struct Rules<'a> {
    nodes: &'a [Node],
    /// Enclosure of each node over the box.
    range: Vec<Iv>,
    affine: Vec<bool>,
    /// Widths of the box.
    width: Vec<f64>,
    bounds: Vec<Iv>,
    memo: HashMap<(NodeId, Option<NodeId>), Curv>,
    /// Whether the methods of the module's third paragraph are used, and until when.
    more: bool,
    deadline: Option<Instant>,
    /// Nodes `g^(1 + d)` with a concave `g >= 0`, and `d` ([`Rules::nearly`]).
    near: HashMap<NodeId, f64>,
}

impl<'a> Rules<'a> {
    fn new(nodes: &'a [Node], lo: &[f64], hi: &[f64]) -> Self {
        // Children are interned before their parents.
        let mut range: Vec<Iv> = Vec::with_capacity(nodes.len());
        let mut affine = Vec::with_capacity(nodes.len());
        for node in nodes {
            range.push(enclose(node, &range, |j| (lo[j], hi[j])));
            affine.push(match node {
                Node::Var(_) | Node::Const(_) => true,
                Node::Sum(terms, _) => terms.iter().all(|&(_, ch)| affine[ch]),
                _ => false,
            });
        }
        Rules {
            nodes,
            range,
            affine,
            width: lo.iter().zip(hi).map(|(l, u)| u - l).collect(),
            bounds: lo.iter().copied().zip(hi.iter().copied()).collect(),
            memo: HashMap::new(),
            more: false,
            deadline: None,
            near: HashMap::new(),
        }
    }

    /// Curvature of a node. With `s`, a positive affine node, the node is read as a
    /// function of `u = x / s`: `L(x) / s` is then affine and a bare `x` is not
    /// covered. If it is convex in `u`, its **perspective** `s f(x / s)` is convex in
    /// `x`, which is how a hull reformulation writes its rows.
    fn curv(&mut self, id: NodeId, s: Option<NodeId>) -> Curv {
        if let Some(&k) = self.memo.get(&(id, s)) {
            return k;
        }
        let nodes = self.nodes;
        let k = match &nodes[id] {
            Node::Const(_) => Affine,
            Node::Var(_) => Affine.when(s.is_none()),
            Node::Sum(terms, _) => terms.iter().fold(Affine, |k, &(c, ch)| {
                if k == Unknown {
                    k
                } else {
                    k.plus(self.curv(ch, s).scaled(c))
                }
            }),
            Node::Pow(b, p) => match self.pow(*b, *p, s) {
                Unknown if self.more && s.is_none() => self.nearly(id, *b, *p),
                k => k,
            },
            Node::Prod(factors) => self.prod(factors, s),
            Node::Call(f, b) => self.call(*f, *b, s),
        };
        self.memo.insert((id, s), k);
        k
    }

    fn pow(&mut self, b: NodeId, p: f64, s: Option<NodeId>) -> Curv {
        if p == 1.0 {
            return self.curv(b, s);
        }
        if p == -1.0 && s == Some(b) {
            return Affine;
        }
        let k = self.curv(b, s);
        match power(k, self.range[b], p) {
            Unknown if self.more && s.is_none() => match self.spread(b, p) {
                Some(factors) => self.power_product(&factors, None),
                None => self.mean(b, Some(p)),
            },
            k => k,
        }
    }

    /// The factors of `(prod b_i ^ a_i) ^ p` as powers of the `b_i`, where none is below 0 and no
    /// exponent rounds.
    fn spread(&self, id: NodeId, p: f64) -> Option<Vec<(NodeId, f64)>> {
        let Node::Prod(factors) = &self.nodes[id] else {
            return None;
        };
        let own = |&(b, a): &(NodeId, f64)| {
            let exact = self.range[b].0 >= 0.0 && a.mul_add(p, -(a * p)) == 0.0;
            exact.then_some((b, a * p))
        };
        factors.iter().map(own).collect()
    }

    /// `(sum a_i h_i^r) ^ q` with `a_i > 0` and `h_i >= 0`, a constant among them; `log` of the sum
    /// for no `q`.
    ///
    /// `m = (sum a_i h_i^r)^(1/r)` rises in every `h_i` and is linear along rays: it is concave for
    /// `r <= 1`, so `m` of concave `h_i` is concave, and convex for `r >= 1` (Boyd and
    /// Vandenberghe 2004, section 3.2.4). What is asked for is `m^(r q)` or `r log m`. A
    /// product of powers of one sign that add up to `r` is the `r`-th power of a weighted
    /// geometric mean, which is concave itself.
    fn mean(&mut self, id: NodeId, q: Option<f64>) -> Curv {
        let nodes = self.nodes;
        let Node::Sum(terms, c) = &nodes[id] else {
            return Unknown;
        };
        if *c < 0.0 || terms.iter().any(|t| t.0 <= 0.0) {
            return Unknown;
        }
        let mut order: Option<f64> = None;
        let (mut cave, mut vex) = (true, true);
        for &(_, ch) in terms {
            let single;
            let (parts, r) = match &nodes[ch] {
                Node::Pow(b, r) => {
                    single = [(*b, *r)];
                    (&single[..], *r)
                }
                Node::Call(Func::Sqrt, b) => {
                    single = [(*b, 0.5)];
                    (&single[..], 0.5)
                }
                // Exact only if the sum is; another order would not match.
                Node::Prod(parts) => (&parts[..], parts.iter().map(|p| p.1).sum()),
                _ => return Unknown,
            };
            if r == 0.0 || *order.get_or_insert(r) != r || parts.iter().any(|p| p.1 * r <= 0.0) {
                return Unknown;
            }
            for &(b, _) in parts {
                let positive = self.range[b].0 >= 0.0;
                let k = self.curv(b, None);
                cave &= positive && k.cave();
                let even = int_exp(r).is_some_and(|n| n % 2 == 0) && k == Affine;
                vex &= parts.len() == 1 && (positive && k.vex() || even);
            }
        }
        let Some(r) = order else { return Unknown };
        // The curvature of `m`, and the power of it.
        let (cave, vex) = (cave && r <= 1.0, vex && r >= 1.0);
        match q {
            None if cave && r > 0.0 => Concave,
            None if cave => Convex,
            None => Unknown,
            Some(q) => {
                // `r q` rounded towards the side that proves nothing.
                let (low, high) = (r * q * (1.0 - 1e-15), r * q * (1.0 + 1e-15));
                let near = r * q == 1.0 && (r.recip() == q || q.recip() == r);
                if cave && r * q < 0.0 {
                    Convex
                } else if cave && r * q > 0.0 && (high <= 1.0 || near) {
                    Concave
                } else if vex && (low >= 1.0 || near) {
                    Convex
                } else {
                    Unknown
                }
            }
        }
    }

    /// The node `id`, which is `(c + sum a_k m_k) ^ q` with `c >= 0`, `a_k > 0` and each `m_k` a
    /// product of powers of concave `h >= 0`, whose exponents have the sign of `q` and add up
    /// to `r_k`. It is concave for `q < 0` and for `q >= 1` if `r_k q <= 1` for every `k`.
    ///
    /// For `m_k = n_k^(1/q)` with `n_k = m_k^q`, the `r_k q`-th power of a weighted geometric mean
    /// and so concave, and `(sum a_k n_k^(1/q))^q` is [`Self::mean`] with the order `1/q <= 1`.
    /// A production function of Cobb-Douglas inputs with a constant elasticity of substitution
    /// (Arrow et al. 1961) has `r_k q = 1`, and the exponents as they are printed add up to
    /// `1 + d` with `d` of 1e-16. Then it is `g^(1 + d)` with a concave `g`, the node stays
    /// [`Unknown`] and is noted in `near`. That costs a tangent next to nothing ([`excess`]).
    fn nearly(&mut self, id: NodeId, sum: NodeId, q: f64) -> Curv {
        let nodes = self.nodes;
        let Node::Sum(terms, c) = &nodes[sum] else {
            return Unknown;
        };
        if *c < 0.0 || terms.iter().any(|t| t.0 <= 0.0) || !(q < 0.0 || q >= 1.0) {
            return Unknown;
        }
        let mut most = 0.0f64;
        for &(_, ch) in terms {
            let single;
            let parts = match &nodes[ch] {
                Node::Pow(b, r) => {
                    single = [(*b, *r)];
                    &single[..]
                }
                Node::Call(Func::Sqrt, b) => {
                    single = [(*b, 0.5)];
                    &single[..]
                }
                Node::Prod(parts) => &parts[..],
                _ => return Unknown,
            };
            let own = |p: &(NodeId, f64)| p.1 * q > 0.0 && self.range[p.0].0 >= 0.0;
            if !parts.iter().all(own) || !parts.iter().all(|p| self.curv(p.0, None).cave()) {
                return Unknown;
            }
            let order = parts.iter().fold(0.0, |s, p| add_up(s, p.1.abs()));
            most = most.max(mul_up(order, q.abs()));
        }
        let over = sub_up(most, 1.0);
        if over <= 0.0 {
            return Concave;
        }
        if over > MAX_OVER || (q > 0.0 && q < 1.0 + 2.0 * over) {
            return Unknown;
        }
        self.near.insert(id, over);
        Unknown
    }

    /// Whether `log` of the node is convex (`up`) or concave, its value positive but at the
    /// edge of where it is defined.
    ///
    /// Convex logarithms stay so in sums, by Hölder's inequality; both kinds in products
    /// (Boyd and Vandenberghe 2004, section 3.5).
    fn log_curved(&mut self, id: NodeId, up: bool) -> bool {
        let nodes = self.nodes;
        // A constant and a concave function above 0.
        let cave = |r: &mut Self, id: NodeId| r.range[id].0 >= 0.0 && r.curv(id, None).cave();
        match &nodes[id] {
            Node::Const(v) => *v > 0.0,
            Node::Pow(b, p) => self.log_curved(*b, up == (*p > 0.0)),
            Node::Prod(factors) => {
                (factors.iter()).all(|&(b, p)| self.log_curved(b, up == (p > 0.0)))
            }
            Node::Call(Func::Sqrt, b) => self.log_curved(*b, up),
            Node::Call(Func::Exp, b) => {
                let k = self.curv(*b, None);
                if up {
                    k.vex()
                } else {
                    k.cave()
                }
            }
            Node::Call(Func::Elementary(Elementary::Cosh), b) if up => self.affine[*b],
            Node::Sum(terms, c) if up => {
                *c >= 0.0
                    && terms
                        .iter()
                        .all(|&(a, ch)| a > 0.0 && self.log_curved(ch, true))
            }
            // A multiple of one term, or a concave function.
            Node::Sum(terms, c) => {
                let one = matches!(terms[..], [(a, _)] if a > 0.0) && *c == 0.0;
                one && self.log_curved(terms[0].1, false) || cave(self, id)
            }
            _ => !up && cave(self, id),
        }
    }

    fn call(&mut self, f: Func, b: NodeId, s: Option<NodeId>) -> Curv {
        let k = self.curv(b, s);
        let (lo, hi) = self.range[b];
        match f {
            Func::Exp | Func::Expm1 => Convex.when(k.vex()),
            Func::Log | Func::Log2 | Func::Log10 => {
                let split = self.log_product(b, s);
                if k.cave() {
                    Concave
                } else if split != Unknown {
                    split
                } else if self.sum_of(b, |r, ch| {
                    let nodes = r.nodes;
                    matches!(nodes[ch], Node::Call(Func::Exp, a) if r.curv(a, s).vex())
                }) {
                    Convex
                } else if !self.more || s.is_some() {
                    Unknown
                } else {
                    match (self.log_curved(b, true), self.log_curved(b, false)) {
                        (true, true) => Affine,
                        (true, false) => Convex,
                        (false, true) => Concave,
                        _ => self.mean(b, None),
                    }
                }
            }
            Func::Sqrt => {
                if k.cave() || self.root_of_product(b, s) == Concave {
                    Concave
                } else if self.sum_of(b, |r, ch| {
                    let nodes = r.nodes;
                    matches!(nodes[ch], Node::Pow(a, 2.0) if r.curv(a, s) == Affine)
                }) {
                    Convex
                } else if self.more && s.is_none() {
                    self.mean(b, Some(0.5))
                } else {
                    Unknown
                }
            }
            Func::Abs => Convex.when(k == Affine || (k == Convex && lo >= 0.0)),
            Func::Tanh | Func::Erf if lo >= 0.0 => Concave.when(k.cave()),
            Func::Tanh | Func::Erf if hi <= 0.0 => Convex.when(k.vex()),
            Func::Entropy => Convex.when(k == Affine),
            Func::Elementary(e) => {
                // `(outer curvature, does the inner one match)`
                let inner = |same: bool| match (e.rises(), same) {
                    (Some(up), same) if up == same => k.vex(),
                    (Some(_), _) => k.cave(),
                    (None, _) => k == Affine,
                };
                match e.curvature(lo, hi) {
                    Some(Shape::Convex) => Convex.when(inner(true)),
                    Some(Shape::Concave) => Concave.when(inner(false)),
                    None => Unknown,
                }
            }
            Func::SignedPower(f) => match f.curvature(lo, hi) {
                Some(Shape::Convex) => Convex.when(k.vex()),
                Some(Shape::Concave) => Concave.when(k.cave()),
                None => Unknown,
            },
            Func::Tanh | Func::Erf | Func::Sin | Func::Cos | Func::Custom(_) => Unknown,
        }
    }

    /// `sqrt prod b_i ^ a_i = prod b_i ^ (a_i / 2)` over nonnegative `b_i`.
    fn root_of_product(&mut self, id: NodeId, s: Option<NodeId>) -> Curv {
        let nodes = self.nodes;
        let Node::Prod(factors) = &nodes[id] else {
            return Unknown;
        };
        let halved: Vec<_> = factors.iter().map(|&(b, a)| (b, 0.5 * a)).collect();
        self.power_product(&halved, s)
    }

    /// `log prod b_i ^ a_i = sum a_i log b_i` over nonnegative `b_i`.
    fn log_product(&mut self, id: NodeId, s: Option<NodeId>) -> Curv {
        let nodes = self.nodes;
        let Node::Prod(factors) = &nodes[id] else {
            return Unknown;
        };
        if let Some((_, e)) = self.ratio(factors, s) {
            return Concave.scaled(e);
        }
        factors.iter().fold(Affine, |k, &(b, a)| {
            let cave = self.range[b].0 >= 0.0 && self.curv(b, s).cave();
            k.plus(Concave.when(cave).scaled(a))
        })
    }

    /// `factors` as `(L / s) ^ e` with an affine `L`.
    fn ratio(&self, factors: &[(NodeId, f64)], s: Option<NodeId>) -> Option<(NodeId, f64)> {
        let (s, [(a, p), (b, q)]) = (s?, factors) else {
            return None;
        };
        [(*a, *p, *b, *q), (*b, *q, *a, *p)]
            .into_iter()
            .find(|&(num, e, den, d)| e == -d && den == s && self.affine[num])
            .map(|(num, e, ..)| (num, e))
    }

    /// Is `id` a sum with a nonnegative constant and positive coefficients whose
    /// children all pass `test`? `log` of exponentials and `sqrt` of squares are
    /// convex this way although the outer function is concave.
    fn sum_of(&mut self, id: NodeId, test: impl Fn(&mut Self, NodeId) -> bool) -> bool {
        let nodes = self.nodes;
        match &nodes[id] {
            Node::Sum(terms, c) => {
                *c >= 0.0 && terms.iter().all(|&(a, ch)| a > 0.0 && test(self, ch))
            }
            _ => false,
        }
    }

    fn prod(&mut self, factors: &[(NodeId, f64)], s: Option<NodeId>) -> Curv {
        if let Some((num, e)) = self.ratio(factors, s) {
            return if e == 1.0 {
                Affine
            } else {
                power(Affine, self.range[num], e)
            };
        }
        if let ([(a, 1.0), (b, 1.0)], None) = (factors, s) {
            // `L log L`
            for (arg, log) in [(*a, *b), (*b, *a)] {
                let of_arg = matches!(self.nodes[log],
                    Node::Call(Func::Log | Func::Log2 | Func::Log10, l) if l == arg);
                if of_arg && self.affine[arg] {
                    return Convex;
                }
            }
        }
        let mut k = self.power_product(factors, s);
        if k == Unknown && self.more && s.is_none() {
            let up = factors.iter().all(|&(b, p)| self.log_curved(b, p > 0.0));
            k = Convex.when(up);
        }
        if k != Unknown || s.is_some() {
            return k;
        }
        for (i, &(b, e)) in factors.iter().enumerate() {
            // At `b = 0` the function has no value, or is the limit of its values: what holds
            // for `b > 0` holds there.
            let (lo, hi) = self.range[b];
            let positive = lo > 0.0 || lo == 0.0 && hi > 0.0 && entropy_forms_enabled();
            if e != 1.0 || !self.affine[b] || !positive {
                continue;
            }
            let mut rest = factors.to_vec();
            rest.remove(i);
            let k = match rest[..] {
                [(r, p)] => self.pow(r, p, Some(b)),
                _ => self.prod(&rest, Some(b)),
            };
            if k != Unknown {
                return k;
            }
        }
        Unknown
    }

    /// `prod b_i ^ a_i` over nonnegative `b_i`.
    fn power_product(&mut self, factors: &[(NodeId, f64)], s: Option<NodeId>) -> Curv {
        // `sqrt(b)` is the power 1/2 of `b`.
        let nodes = self.nodes;
        let half = |&(b, a): &(NodeId, f64)| match nodes[b] {
            Node::Call(Func::Sqrt, c) => (c, 0.5 * a),
            _ => (b, a),
        };
        let factors: Vec<(NodeId, f64)> = factors.iter().map(half).collect();
        let nonneg = |r: &Self, b: NodeId| r.range[b].0 >= 0.0;
        let total: f64 = factors.iter().map(|f| f.1).sum();
        let mut up = factors.iter().filter(|f| f.1 > 0.0);
        let (first, second) = (up.next(), up.next());
        let mut shrinking = true;
        for &(b, a) in &factors {
            if a < 0.0 || total <= 1.0 {
                shrinking &= nonneg(self, b) && self.curv(b, s).cave();
            }
        }
        match (first, second) {
            (None, _) => Convex.when(shrinking),
            (Some(&(b, a)), None) if total >= 1.0 => {
                let rest = factors
                    .iter()
                    .filter(|f| f.1 < 0.0)
                    .all(|&(c, _)| nonneg(self, c) && self.curv(c, s).cave());
                let k = self.curv(b, s);
                let even = int_exp(a).is_some_and(|n| n % 2 == 0);
                Convex.when(rest && (k.vex() && nonneg(self, b) || even && k == Affine))
            }
            _ => Concave.when(shrinking && total <= 1.0 && factors.iter().all(|f| f.1 > 0.0)),
        }
    }

    /// The affine node `id` over the variables, without its constant.
    fn linear(&self, id: NodeId) -> Option<Vec<(usize, f64)>> {
        match &self.nodes[id] {
            Node::Var(j) => Some(vec![(*j, 1.0)]),
            Node::Sum(terms, _) => columns(self.nodes, terms, 1.0),
            _ => None,
        }
    }

    /// The two affine factors of a square or product.
    fn quadratic(&self, id: NodeId) -> Option<[Form; 2]> {
        let (a, b) = match &self.nodes[id] {
            Node::Pow(b, 2.0) => (*b, *b),
            Node::Prod(f) => match f[..] {
                [(a, 1.0), (b, 1.0)] => (a, b),
                _ => return None,
            },
            _ => return None,
        };
        Some([self.linear(a)?, self.linear(b)?])
    }
}

/// Curvature of `b ^ p` for a base of curvature `k` and range `lo..hi`.
fn power(k: Curv, (lo, hi): Iv, p: f64) -> Curv {
    // The base may only be nonnegative: by its range, or because the power is not
    // defined below 0.
    let (pos, neg) = (lo >= 0.0, hi <= 0.0);
    let Some(n) = int_exp(p) else {
        return if p > 1.0 {
            Convex.when(k == Affine || (k == Convex && pos))
        } else if p > 0.0 {
            Concave.when(k.cave())
        } else {
            Convex.when(k.cave())
        };
    };
    let even = n % 2 == 0;
    if n > 0 && even {
        return Convex.when(k == Affine || (k == Convex && pos) || (k == Concave && neg));
    }
    if n > 0 {
        return if pos {
            Convex.when(k.vex())
        } else {
            Concave.when(neg && k.cave())
        };
    }
    if pos {
        Convex.when(k.cave())
    } else if even {
        Convex.when(neg && k.vex())
    } else {
        Concave.when(neg && k.vex())
    }
}

/// Enclosure of `node` from those of its children.
pub(super) fn enclose(node: &Node, range: &[Iv], var: impl Fn(usize) -> Iv) -> Iv {
    match node {
        Node::Var(j) => var(*j),
        Node::Const(v) => (*v, *v),
        Node::Sum(terms, c) => terms
            .iter()
            .fold((*c, *c), |s, &(a, ch)| iv_add(s, iv_mul((a, a), range[ch]))),
        Node::Pow(b, p) => iv_power(range[*b], *p),
        Node::Prod(factors) => factors
            .iter()
            .fold((1.0, 1.0), |r, &(b, e)| iv_mul(r, iv_power(range[b], e))),
        Node::Call(f, b) => iv_call(*f, range[*b]),
    }
}

/// The columns of an affine form, with their numbers.
type Form = Vec<(usize, f64)>;

/// The second-order part of a sum of products of affine forms.
#[derive(Default)]
struct Quadratic {
    /// Entries `(i <= j)` of the symmetric matrix, the off-diagonal ones doubled.
    entries: BTreeMap<(usize, usize), f64>,
    /// Sum of the magnitudes added up, and their number.
    mass: f64,
    count: usize,
}

impl Quadratic {
    fn add(&mut self, scale: f64, [a, b]: &[Form; 2]) {
        for &(i, p) in a {
            for &(j, q) in b {
                let v = scale * p * q;
                *self.entries.entry((i.min(j), i.max(j))).or_default() += v;
                self.mass += v.abs();
                self.count += 1;
            }
        }
    }

    /// `Some(s)` proves that adding `s |x|^2` makes the form convex: 0 for a definite
    /// matrix, the size of the rounding for a singular one.
    ///
    /// A Cholesky factorisation of `A + e I` that runs through proves `A + 2 e I`
    /// positive semidefinite, and of `A - e I` proves it of `A`, once `e` covers the
    /// rounding of the entries and of the factorisation (Rump 2006).
    fn shift(&self) -> Option<f64> {
        let mut index: BTreeMap<usize, usize> =
            (self.entries.keys().flat_map(|&(i, j)| [(i, 0), (j, 0)])).collect();
        let n = index.len();
        for (k, v) in index.values_mut().enumerate() {
            *v = k;
        }
        let e = 8.0 * (n + self.count + 3) as f64 * f64::EPSILON * self.mass;
        if n > MAX_QUADRATIC {
            let mut rows = vec![Vec::new(); n];
            for (&(i, j), &v) in &self.entries {
                let v = if i == j { v } else { 0.5 * v };
                rows[index[&j]].push((index[&i], v));
            }
            if sparse_cholesky(&rows, -e)? {
                return Some(0.0);
            }
            return sparse_cholesky(&rows, e)?.then_some(2.0 * e);
        }
        let mut a = vec![0.0f64; n * n];
        for (&(i, j), &v) in &self.entries {
            let (i, j) = (index[&i], index[&j]);
            let v = if i == j { v } else { 0.5 * v };
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
        if cholesky(a.clone(), n, -e) {
            return Some(0.0);
        }
        cholesky(a, n, e).then_some(2.0 * e)
    }
}

/// Whether `sum_k c_k a_k'x b_k'x` is convex, in exact arithmetic: `None` where that is too much
/// work. For a singular form over a wide box, where [`Quadratic::shift`] times the squares of the
/// widths is no small number: that of `x^2 - 2 x y + y^2` is 0.1 on `[-1e6, 1e6]^2`.
fn is_convex_exactly(products: &[(f64, [Form; 2])]) -> Option<bool> {
    let q = BigRational::from_float;
    let mut rows: BTreeMap<usize, BTreeMap<usize, BigRational>> = BTreeMap::new();
    for (c, [a, b]) in products {
        for &(i, v) in a {
            for &(j, w) in b {
                let v = q(*c)? * q(v)? * q(w)?;
                for (i, j) in [(i, j), (j, i)] {
                    *(rows.entry(i).or_default().entry(j)).or_default() += &v;
                }
            }
        }
    }
    if rows.len() > MAX_EXACT {
        return None;
    }
    while let Some((i, mut row)) = rows.pop_first() {
        row.retain(|_, v| !v.is_zero());
        let Some(d) = row.remove(&i) else {
            // 0 on the diagonal, and a number beside it: not convex.
            if row.is_empty() {
                continue;
            }
            return Some(false);
        };
        if d.is_negative() {
            return Some(false);
        }
        for (j, v) in &row {
            let share = v / &d;
            if share.denom().bits() > MAX_EXACT_BITS {
                return None;
            }
            let other = rows.get_mut(j)?;
            other.remove(&i);
            for (k, w) in &row {
                *other.entry(*k).or_default() -= &share * w;
            }
        }
    }
    Some(true)
}

/// [`cholesky`] of a large matrix with few entries, given by the lower ones of each row: by
/// rows from the first entry on, in the order of a walk in breadth, which keeps them short
/// (Cuthill and McKee 1969). `None` past [`MAX_WORK`].
///
/// The proof is the same: a row that is left out holds zeros, which add no rounding.
fn sparse_cholesky(of: &[Vec<(usize, f64)>], shift: f64) -> Option<bool> {
    let n = of.len();
    let mut near = vec![Vec::new(); n];
    for (i, row) in of.iter().enumerate() {
        for &(j, _) in row.iter().filter(|e| e.0 != i) {
            near[i].push(j);
            near[j].push(i);
        }
    }
    let degree: Vec<usize> = near.iter().map(Vec::len).collect();
    near.iter_mut()
        .for_each(|v| v.sort_unstable_by_key(|&j| (degree[j], j)));
    let mut starts: Vec<usize> = (0..n).collect();
    starts.sort_unstable_by_key(|&i| (degree[i], i));
    let mut place = vec![usize::MAX; n];
    let mut order = Vec::with_capacity(n);
    for s in starts {
        if place[s] != usize::MAX {
            continue;
        }
        let mut next = order.len();
        place[s] = next;
        order.push(s);
        while next < order.len() {
            for &j in &near[order[next]] {
                if place[j] == usize::MAX {
                    place[j] = order.len();
                    order.push(j);
                }
            }
            next += 1;
        }
    }
    let mut first: Vec<usize> = (0..n).collect();
    let mut entries = Vec::new();
    for (i, row) in of.iter().enumerate() {
        for &(j, v) in row {
            let (r, c) = (place[i].max(place[j]), place[i].min(place[j]));
            first[r] = first[r].min(c);
            entries.push((r, c, v));
        }
    }
    let work: u64 = (0..n).map(|i| ((i - first[i]) as u64).pow(2)).sum();
    if work > MAX_WORK {
        return None;
    }
    let mut rows: Vec<Vec<f64>> = (0..n).map(|i| vec![0.0; i - first[i] + 1]).collect();
    for (r, c, v) in entries {
        rows[r][c - first[r]] = v;
    }
    for i in 0..n {
        let (done, rest) = rows.split_at_mut(i);
        let row = &mut rest[0];
        let start = first[i];
        for j in start..i {
            let from = start.max(first[j]);
            let other = &done[j];
            let dot = dot(
                &row[from - start..j - start],
                &other[from - first[j]..j - first[j]],
            );
            row[j - start] = (row[j - start] - dot) / other[j - first[j]];
        }
        let own = &row[..i - start];
        let d = row[i - start] + shift - dot(own, own);
        if d.is_nan() || d <= 0.0 {
            return Some(false);
        }
        row[i - start] = d.sqrt();
    }
    Some(true)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a4, a_end), (b4, b_end)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let end: f64 = a_end.iter().zip(b_end).map(|(x, y)| x * y).sum();
    let mut sum = [0.0f64; 4];
    for (x, y) in a4.iter().zip(b4) {
        for k in 0..4 {
            sum[k] += x[k] * y[k];
        }
    }
    sum.iter().sum::<f64>() + end
}

/// Does the Cholesky factorisation of the `n` by `n` matrix `a + shift I` run through?
fn cholesky(mut a: Vec<f64>, n: usize, shift: f64) -> bool {
    for j in 0..n {
        let dot = |a: &[f64], i: usize| (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum::<f64>();
        let d = a[j * n + j] + shift - dot(&a, j);
        if d.is_nan() || d <= 0.0 {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            a[i * n + j] = (a[i * n + j] - dot(&a, i)) / d;
        }
    }
    true
}

/// `t >= sum coeff * node`, a convex function.
struct Atom {
    /// How far a tangent may exceed the function: 0, or the rounding of a singular
    /// quadratic form.
    slack: f64,
    /// Above 0, it is `-g^(1 + over)` with a concave `g >= 0`, and its tangents are moved to
    /// where they hold ([`excess`]).
    over: f64,
    terms: Vec<(f64, NodeId)>,
    /// The nodes it reads, children first.
    order: Vec<NodeId>,
    /// The only variable it reads, if there is just one and it is not fixed; and that one
    /// if it is an integer.
    only: Option<usize>,
    whole: Option<usize>,
    /// The atoms whose columns it reads ([`split`]).
    parts: Vec<usize>,
    /// A binary that holds everything it reads at 0 while it is 0, and a value the function
    /// does not fall below there.
    switch: Option<(usize, f64)>,
}

/// A tangent `T` of `f = g^(1 + d)` at a point where `f` is in `[a, b]`, for a concave `g >= 0`: the
/// `(k, c)` with `f <= k (T + c)` wherever `f` is a finite number.
///
/// The tangent of `g` there is no less than `g` elsewhere, so that `T` is at least the tangent of
/// `t^(1 + d)` from the value `h` of `g` at the point to the one elsewhere. What that lacks is the
/// integral of `(1 + d) (t^d - h^d)` between them: below the point at most its value down to
/// `t = 0`, which is `d h^(1 + d) <= d b`, and above it at most `d f ln(f / a)`, with `ln f < 710`. So `T`
/// is at least `f (1 - e) - c` with the `e` of the second and the `c` of the first, and the 1 % on
/// each is for the rounding here.
fn excess(d: f64, (a, b): Iv) -> Option<(f64, f64)> {
    let e = 1.01 * d * (710.0 + a.ln().abs());
    (a > 0.0 && b < f64::INFINITY && e <= 1e-3).then_some((1.0 + 1.01 * e, 1.01 * d * b))
}

/// A bound this far out is none.
const OPEN: f64 = 1e19;

/// The least share of a binary at which [`ConvexModel::cuts`] divide by it.
const LEAST_SHARE: f64 = 1e-4;

/// `sum coeffs * x[cols]  <=  rhs`, or `=` when `eq`.
#[derive(Clone, Debug)]
pub(super) struct LinearRow {
    pub(super) terms: Vec<(usize, f64)>,
    pub(super) rhs: f64,
    pub(super) eq: bool,
}

/// `t >= slopes * x + constant` at every point of the box with whole integers, and for a
/// term with an [`Atom::switch`] if the linear rows hold there too.
#[derive(Clone, Debug)]
pub(super) struct Tangent {
    pub(super) slopes: Vec<(usize, f64)>,
    pub(super) constant: f64,
}

/// What [`ConvexModel::prove`] may use, and what it is asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Proof {
    /// Hessians too, and rows that are only convex as sets.
    pub(super) more: bool,
    /// A function of a sum in terms of columns for what is added up ([`split`]).
    pub(super) split: bool,
    /// Leave out each side of a row that is not proven.
    pub(super) rows: bool,
    /// And the objective, if it is not.
    pub(super) any_goal: bool,
}

/// A model proven convex on a box: minimise `cost * (x, t) + offset`.
pub(super) struct ConvexModel {
    /// Columns: the model's variables, then one per atom.
    pub(super) n_vars: usize,
    pub(super) lo: Vec<f64>,
    pub(super) hi: Vec<f64>,
    pub(super) integer: Vec<usize>,
    pub(super) rows: Vec<LinearRow>,
    /// The constraint of the model that each of the first rows is, and what a multiplier of
    /// that one is times for this ([`Wrapped::factor`]); `None` where that is not known.
    pub(super) from: Vec<Option<(usize, f64)>>,
    /// Whether the proof is exact and of the rows with any side: of those as they are, or
    /// rewritten so that it does not matter ([`Wrapped::any_side`]).
    pub(super) as_given: bool,
    pub(super) cost: Vec<(usize, f64)>,
    pub(super) offset: f64,
    /// `minimised = sign * objective`.
    pub(super) sign: f64,
    atoms: Vec<Atom>,
    nodes: Vec<Node>,
}

/// Work space of [`ConvexModel::tangent`].
#[derive(Default)]
pub(super) struct Scratch {
    val: Vec<Iv>,
    adj: Vec<Iv>,
    /// A point of which one entry is set.
    at: Vec<f64>,
}

/// Collects atoms, one per distinct term and direction.
#[derive(Default)]
struct Atoms {
    list: Vec<Atom>,
    at: HashMap<(NodeId, bool), usize>,
}

impl Atoms {
    fn single(&mut self, node: NodeId, positive: bool, over: f64) -> usize {
        *self.at.entry((node, positive)).or_insert_with(|| {
            let c = if positive { 1.0 } else { -1.0 };
            self.list.push(Atom {
                slack: 0.0,
                over,
                terms: vec![(c, node)],
                order: Vec::new(),
                only: None,
                whole: None,
                parts: Vec::new(),
                switch: None,
            });
            self.list.len() - 1
        })
    }
}

/// How far a point misses a row, the row's terms, and its right-hand side.
pub(super) type RowCut = (f64, Vec<(usize, f64)>, f64);

impl ConvexModel {
    /// The model over the box `lo..hi`, if it is proven convex there and is not
    /// linear. `Err` only for what the canonical form itself refuses.
    ///
    /// `Ok(None)` too for a column wholly past the infinity of the LP layer: its other end is cut
    /// off there, and the LP over such a crossed box is empty, whatever the model is.
    pub(super) fn prove(
        model: &ModelRepr,
        lo: &[f64],
        hi: &[f64],
        how: Proof,
        deadline: Option<Instant>,
    ) -> Result<Option<Self>, BuildRefusal> {
        let n = model.n_vars;
        if lo.iter().any(|&l| l >= INF) || hi.iter().any(|&h| h <= -INF) {
            return Ok(None);
        }
        let mut canon = Canon::new(model, deadline);
        let objective = canon.canon(model.objective, 0)?;
        let bodies = (model.constraints.iter())
            .map(|c| canon.canon(c.body, 0))
            .collect::<Result<Vec<_>, _>>()?;
        let mut nodes = std::mem::take(&mut canon.nodes);
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        // `sign * body <= rhs`, or `=`.
        let mut given = Vec::with_capacity(bodies.len());
        let mut from = Vec::with_capacity(bodies.len());
        for (i, (con, &body)) in model.constraints.iter().zip(&bodies).enumerate() {
            let ends: &[(f64, bool)] = match con.sense {
                ConstraintSense::Ge => &[(-1.0, false)],
                ConstraintSense::Le => &[(1.0, false)],
                // Of an equation that is not linear one side may be convex.
                ConstraintSense::Eq if how.rows => &[(1.0, false), (-1.0, false)],
                ConstraintSense::Eq => &[(1.0, true)],
            };
            given.extend(
                ends.iter()
                    .map(|&(side, eq)| (body, side, side * con.rhs, eq)),
            );
            from.extend(ends.iter().map(|&(side, _)| Some((i, side))));
        }

        // A second pass, if the first replaced rows.
        let mut known: Vec<(NodeId, Curv)> = Vec::new();
        let mut any_side = true;
        let (atoms, cost, offset, mut rows) = loop {
            let mut rules = Rules::new(&nodes, lo, hi);
            (rules.more, rules.deadline) = (how.more, deadline);
            rules
                .memo
                .extend(known.iter().map(|&(id, k)| ((id, None), k)));
            if canon.power_bases.iter().any(|&b| rules.range[b].0 < 0.0) {
                return Ok(None);
            }
            let mut atoms = Atoms::default();
            let (cost, offset) = match lift(&mut rules, &mut atoms, objective, sign, n) {
                Some(goal) => goal,
                None if how.any_goal => (Vec::new(), 0.0),
                None => return Ok(None),
            };
            let mut rows = Vec::with_capacity(given.len());
            let mut changed: Vec<(usize, Wrapped)> = Vec::new();
            let mut left: Vec<usize> = Vec::new();
            for (i, &(body, side, rhs, eq)) in given.iter().enumerate() {
                check_deadline(deadline)?;
                if eq && !rules.affine[body] {
                    return Ok(None);
                }
                let other = (how.split && known.is_empty() && !rules.affine[body])
                    .then(|| undone(&mut rules, body, side, rhs))
                    .flatten();
                if let Some(w) = other {
                    changed.push((i, w));
                    continue;
                }
                let made = lift(&mut rules, &mut atoms, body, side, n);
                if let Some((terms, cst)) = made {
                    let rhs = rhs - cst;
                    rows.push(LinearRow { terms, rhs, eq });
                    continue;
                }
                // A replaced row is proven, so the second pass has nothing to replace.
                let other = (rules.more && known.is_empty())
                    .then(|| wrapped(&mut rules, body, side, rhs))
                    .flatten();
                match other {
                    Some(w) => changed.push((i, w)),
                    None if how.rows => left.push(i),
                    None => return Ok(None),
                }
            }
            let leave = |left: Vec<usize>, given: &mut Vec<_>, from: &mut Vec<_>| {
                let mut stays = vec![true; given.len()];
                left.into_iter().for_each(|i| stays[i] = false);
                let (mut a, mut b) = (stays.iter(), stays.iter());
                given.retain(|_| *a.next().expect("one each"));
                from.retain(|_| *b.next().expect("one each"));
            };
            if changed.is_empty() {
                leave(left, &mut given, &mut from);
                break (atoms, cost, offset, rows);
            }
            let base = nodes.len();
            for (i, w) in changed {
                // The new nodes read each other by their place behind the old ones.
                let by = nodes.len() - base;
                let there = |id: NodeId| if id >= base { id + by } else { id };
                nodes.extend(w.added.into_iter().map(|node| match node {
                    Node::Pow(b, p) => Node::Pow(there(b), p),
                    Node::Call(f, b) => Node::Call(f, there(b)),
                    Node::Sum(terms, c) => {
                        Node::Sum(terms.into_iter().map(|(a, b)| (a, there(b))).collect(), c)
                    }
                    Node::Prod(f) => {
                        Node::Prod(f.into_iter().map(|(b, e)| (there(b), e)).collect())
                    }
                    node => node,
                }));
                known.push((nodes.len() - 1, w.curv));
                any_side &= w.any_side;
                given[i] = (nodes.len() - 1, w.sign, w.rhs, false);
                let factor = from[i].zip(w.factor);
                from[i] = factor.map(|((row, side), by)| (row, side * by));
            }
            leave(left, &mut given, &mut from);
        };
        if atoms.list.is_empty() || !rows.iter().all(|r| r.rhs.is_finite()) {
            return Ok(None);
        }
        let mut atoms = atoms;
        let mut ends: Vec<Iv> = if how.split {
            split(&mut nodes, &mut atoms, lo, hi)
        } else {
            lo.iter().copied().zip(hi.iter().copied()).collect()
        };
        in_units_of_their_factors(&nodes, &mut atoms, (&cost, &mut rows), n, &mut ends);
        let (all_lo, all_hi): (Vec<f64>, Vec<f64>) = ends.iter().copied().unzip();
        let rules = Rules::new(&nodes, &all_lo, &all_hi);

        // An affine argument a function needs nonnegative is a linear row of its own.
        // A bare variable gets none: its column may stay below 0, which only weakens the
        // relaxation, and the check of every point is what decides there.
        for node in rules.nodes {
            let base = match *node {
                Node::Call(
                    Func::Log | Func::Log2 | Func::Log10 | Func::Sqrt | Func::Entropy,
                    b,
                ) => b,
                Node::Pow(b, p) if int_exp(p).is_none() => b,
                _ => continue,
            };
            if let (Node::Sum(terms, c), true) = (&rules.nodes[base], rules.range[base].0 < 0.0) {
                if rules.affine[base] {
                    if let Some(terms) = columns(rules.nodes, terms, -1.0) {
                        let eq = false;
                        rows.push(LinearRow { terms, rhs: *c, eq });
                    }
                }
            }
        }

        let mut whole = vec![false; n];
        for v in (model.variables.iter()).filter(|v| v.var_type != VarType::Continuous) {
            whole[v.offset..v.offset + v.size].fill(true);
        }
        let (mut lo, mut hi) = (lo.to_vec(), hi.to_vec());
        for atom in &mut atoms.list {
            let r = atom.terms.iter().fold((0.0, 0.0), |s, &(c, ch)| {
                iv_add(s, iv_mul((c, c), rules.range[ch]))
            });
            lo.push(r.0);
            hi.push(r.1);
            atom.order = reads(&nodes, &atom.terms);
            let read = atom.order.iter().filter_map(|&id| match nodes[id] {
                Node::Var(j) => Some(j),
                _ => None,
            });
            let read: std::collections::BTreeSet<usize> = read.collect();
            atom.only = match (read.first(), read.len()) {
                (Some(&j), 1) if all_lo[j] < all_hi[j] => Some(j),
                _ => None,
            };
            atom.whole = (atom.only).filter(|&j| j < n && whole[j] && atom.over == 0.0);
            atom.parts = read
                .into_iter()
                .filter(|&j| j >= n)
                .map(|j| j - n)
                .collect();
        }
        drop(rules);
        // The LP reads a number past its infinity as no bound, or as one that nothing meets.
        if (rows.iter()).any(|r| r.rhs <= -INF || (r.eq && r.rhs >= INF))
            || (lo[n..].iter().zip(&hi[n..])).any(|(&l, &u)| l >= INF || u <= -INF)
        {
            return Ok(None);
        }
        let mut made = ConvexModel {
            n_vars: n,
            lo,
            hi,
            integer: (0..n).filter(|&j| whole[j]).collect(),
            rows,
            as_given: !(how.more || how.rows)
                && any_side
                && atoms.list.iter().all(|a| a.slack == 0.0 && a.over == 0.0),
            from,
            cost,
            offset,
            sign,
            atoms: atoms.list,
            nodes,
        };
        made.find_switches();
        Ok(Some(made))
    }

    /// Find [`Atom::switch`] from the rows `x <= u z` and `x >= l z` with a binary `z`.
    fn find_switches(&mut self) {
        let binary = |j: usize| {
            self.lo[j] == 0.0 && self.hi[j] == 1.0 && self.integer.binary_search(&j).is_ok()
        };
        // The binaries that hold a variable at most, and at least, at 0.
        let mut held: HashMap<(usize, bool), Vec<usize>> = HashMap::new();
        for row in &self.rows {
            let &[a, b] = &row.terms[..] else { continue };
            if a.0 >= self.n_vars || b.0 >= self.n_vars {
                continue;
            }
            for (x, z) in [(a, b), (b, a)] {
                if x.0 == z.0 || !binary(z.0) || x.1 == 0.0 {
                    continue;
                }
                // At `z = 0` the row is `x.1 * x <= rhs`.
                if row.rhs <= 0.0 {
                    held.entry((x.0, x.1 > 0.0)).or_default().push(z.0);
                }
                if row.eq && row.rhs >= 0.0 {
                    held.entry((x.0, x.1 < 0.0)).or_default().push(z.0);
                }
            }
        }
        if held.is_empty() {
            return;
        }
        let none = Vec::new();
        let mut w = Scratch::default();
        for k in 0..self.atoms.len() {
            if !self.atoms[k].parts.is_empty() {
                continue;
            }
            let mut common: Option<Vec<usize>> = None;
            for &id in &self.atoms[k].order {
                let Node::Var(j) = self.nodes[id] else {
                    continue;
                };
                for (above, free) in [(true, self.hi[j] > 0.0), (false, self.lo[j] < 0.0)] {
                    if !free {
                        continue;
                    }
                    let own = held.get(&(j, above)).unwrap_or(&none);
                    match &mut common {
                        Some(list) => list.retain(|z| own.contains(z)),
                        None => common = Some(own.clone()),
                    }
                }
            }
            let Some(&z) = common.as_ref().and_then(|list| list.first()) else {
                continue;
            };
            let zero = vec![0.0; self.lo.len()];
            if let Some(v) = self.forward(k, &zero, &mut w) {
                self.atoms[k].switch = Some((z, add_down(v.0, -self.atoms[k].slack)));
            }
        }
    }

    /// Where atom `k` has a [`Atom::switch`] `z` at a fraction: `z`, its value at 0 and `x / z`
    /// for what it reads.
    fn spread(&self, k: usize, x: &[f64]) -> Option<(f64, f64, Vec<f64>)> {
        let (z, zero) = self.atoms[k].switch?;
        let share = x[z];
        if !(LEAST_SHARE..=1.0 - LEAST_SHARE).contains(&share) {
            return None;
        }
        let mut y = x.to_vec();
        for &id in &self.atoms[k].order {
            if let Node::Var(j) = self.nodes[id] {
                y[j] = (x[j] / share).clamp(self.lo[j], self.hi[j]);
            }
        }
        Some((share, zero, y))
    }

    /// Whether a binary holds everything atom `k` reads at 0 while it is 0.
    pub(super) fn is_switched(&self, k: usize) -> bool {
        self.atoms[k].switch.is_some()
    }

    /// How high the cuts of atom `k` reach at `x`: its value, or with a [`Atom::switch`] `z`
    /// that of its perspective, `z f(x / z) + (1 - z) f(0)`, which is as least as high.
    pub(super) fn height(&self, k: usize, x: &[f64], w: &mut Scratch) -> Option<f64> {
        let own = self.value(k, x, w)?;
        let Some((share, zero, y)) = self.spread(k, x) else {
            return Some(own);
        };
        let there = self.value(k, &y, w)?;
        Some(own.max(share * there + (1.0 - share) * zero))
    }

    /// The function of each atom, in the `names` of the variables.
    pub(super) fn lifted(&self, names: &[String]) -> Vec<Own> {
        let mut texts: Vec<Option<Text>> = names.iter().map(|n| Some(Text::atom(&**n))).collect();
        texts.resize(self.n_vars + self.atoms.len(), None);
        let own = self.atoms.iter().enumerate().map(|(k, atom)| {
            let nodes = atom.order.iter().map(|&id| &self.nodes[id]);
            let reads = nodes.filter_map(|node| match node {
                Node::Var(j) => Some(Column::at(*j, self.n_vars)),
                _ => None,
            });
            Own {
                text: self.text(k, &mut texts).to_string(),
                reads: reads.collect(),
            }
        });
        own.collect()
    }

    /// The formula of atom `k`, kept in `texts` behind the names.
    fn text(&self, k: usize, texts: &mut Vec<Option<Text>>) -> Text {
        let own = self.n_vars + k;
        if let Some(text) = &texts[own] {
            return text.clone();
        }
        let atom = &self.atoms[k];
        for &i in &atom.parts {
            self.text(i, texts);
        }
        let known = |text: Option<&Text>| text.expect("operands come first").clone();
        let mut at: HashMap<NodeId, Text> = HashMap::new();
        for &id in &atom.order {
            let of = |id: &NodeId| known(at.get(id));
            let text = match &self.nodes[id] {
                Node::Const(v) => Text::number(*v),
                Node::Var(j) => known(texts[*j].as_ref()),
                Node::Pow(base, p) => univariate(Univariate::Pow(*p), &of(base)),
                Node::Sum(terms, c) => Text::sum(terms.iter().map(|(a, t)| (*a, of(t))), *c),
                Node::Prod(factors) => {
                    let (over, under): (Vec<_>, Vec<_>) =
                        factors.iter().partition(|(_, p)| *p > 0.0);
                    let power = |(t, p): &(NodeId, f64)| match p.abs() {
                        1.0 => of(t),
                        p => of(t).to(&Text::number(p)),
                    };
                    let all = |of: Vec<&_>| of.into_iter().map(power).collect::<Vec<_>>();
                    Text::product(&all(over), &all(under))
                }
                Node::Call(f, t) => match f {
                    Func::Elementary(_) | Func::SignedPower(_) => univariate(f.atom(), &of(t)),
                    Func::Custom(_) => Text::call("custom", &[of(t)]),
                    f => Text::call(&format!("{f:?}").to_lowercase(), &[of(t)]),
                },
            };
            at.insert(id, text.cut(LIFTED_TEXT));
        }
        let terms = atom.terms.iter().map(|(a, t)| (*a, known(at.get(t))));
        let text = Text::sum(terms, 0.0).cut(LIFTED_TEXT);
        texts[own] = Some(text.clone());
        text
    }

    pub(super) fn n_atoms(&self) -> usize {
        self.atoms.len()
    }

    /// `x` with the columns that atom `k` reads, at the values of those atoms where `x` ends
    /// with the variables. `None` where one is undefined.
    fn point<'x>(&self, k: usize, x: &'x [f64], w: &mut Scratch) -> Option<Cow<'x, [f64]>> {
        let parts = &self.atoms[k].parts;
        if parts.is_empty() || x.len() == self.lo.len() {
            return Some(Cow::Borrowed(x));
        }
        let mut all = x[..self.n_vars].to_vec();
        all.resize(self.lo.len(), 0.0);
        for &i in parts {
            all[self.n_vars + i] = self.value(i, &x[..self.n_vars], w)?;
        }
        Some(Cow::Owned(all))
    }

    /// Enclosures of atom `k` and all it reads at `x`; `None` where it is undefined.
    fn forward(&self, k: usize, x: &[f64], w: &mut Scratch) -> Option<Iv> {
        let x = &*self.point(k, x, w)?;
        w.val.resize(self.nodes.len(), (0.0, 0.0));
        w.adj.resize(self.nodes.len(), (0.0, 0.0));
        for &id in &self.atoms[k].order {
            let mut v = enclose(&self.nodes[id], &w.val, |j| (x[j], x[j]));
            if !(v.0.is_finite() && v.1.is_finite()) {
                return None;
            }
            // At its kink `|v|` is cut with the slope 1, the line `v` itself.
            if let Node::Call(Func::Abs, b) = self.nodes[id] {
                let b = w.val[b];
                if b.0 < 0.0 && b.1 > 0.0 {
                    v = (b.0, v.1);
                }
            }
            w.val[id] = v;
        }
        Some(self.atoms[k].terms.iter().fold((0.0, 0.0), |s, &(c, ch)| {
            iv_add(s, iv_mul((c, c), w.val[ch]))
        }))
    }

    /// Whether atom `k` reads one integer variable and nothing else.
    pub(super) fn is_whole(&self, k: usize) -> bool {
        self.atoms[k].whole.is_some()
    }

    /// The value of atom `k` at `x`, `None` where it is undefined.
    pub(super) fn value(&self, k: usize, x: &[f64], w: &mut Scratch) -> Option<f64> {
        self.forward(k, x, w).map(|v| 0.5 * v.0 + 0.5 * v.1)
    }

    /// The cuts of atom `k` that touch it at `x`: a tangent, or for a term of one integer
    /// variable the lines through its values at the integers next to `x`.
    ///
    /// With a [`Atom::switch`] `z` they are those of its perspective: `t >= c + s x` becomes
    /// `t >= f(0) + s x + (c - f(0)) z`. That is the same at `z = 1`, and at `z = 0`, where
    /// `x` is 0, it is `t >= f(0)`.
    pub(super) fn cuts(&self, k: usize, x: &[f64], w: &mut Scratch) -> Vec<Tangent> {
        let spread = self.spread(k, x);
        let mut out = self.own_cuts(k, spread.as_ref().map_or(x, |s| &s.2), w);
        if let Some((z, zero)) = self.atoms[k].switch {
            for cut in &mut out {
                let slope = add_down(cut.constant, -zero);
                let steepest = cut.slopes.iter().fold(1.0, |m: f64, s| m.max(s.1.abs()));
                // One that `rounded` would fold away gains nothing.
                if slope < -TINY_COEFF * steepest && cut.slopes.iter().all(|s| s.0 != z) {
                    cut.slopes.push((z, slope));
                    cut.slopes.sort_unstable_by_key(|s| s.0);
                    cut.constant = zero;
                }
            }
        }
        out
    }

    fn own_cuts(&self, k: usize, x: &[f64], w: &mut Scratch) -> Vec<Tangent> {
        let Some(j) = self.atoms[k].whole else {
            return self.tangent(k, x, w).into_iter().collect();
        };
        let near = x[j].round();
        // At an integer, one on either side.
        let left = if (x[j] - near).abs() <= AT_INTEGER {
            [Some(near - 1.0), Some(near)]
        } else {
            [Some(x[j].floor()), None]
        };
        let lines = left.into_iter().flatten();
        let lines: Vec<_> = lines.filter_map(|v| self.secant(k, j, v, w)).collect();
        if lines.is_empty() {
            return self.tangent(k, x, w).into_iter().collect();
        }
        lines
    }

    /// The shape of atom `k`, if it is a function of one linear form over a finite range: its
    /// cuts at `points` places spread over it.
    pub(super) fn outline(&self, k: usize, points: usize, w: &mut Scratch) -> Vec<Tangent> {
        let Some(form) = self.form(k) else {
            return Vec::new();
        };
        if form.iter().any(|&(j, _)| self.hi[j] - self.lo[j] >= 1e6) {
            return Vec::new();
        }
        let mut x = vec![0.0; self.lo.len()];
        if let Some((z, _)) = self.atoms[k].switch {
            x[z] = 1.0;
        }
        let mut out = Vec::new();
        for i in 0..points {
            let share = (i as f64 + 0.5) / points as f64;
            for &(j, a) in &form {
                // From where the form is least to where it is greatest.
                let share = if a > 0.0 { share } else { 1.0 - share };
                x[j] = self.lo[j] + (self.hi[j] - self.lo[j]) * share;
            }
            out.extend(self.cuts(k, &x, w));
        }
        // Several places between the same two integers have one line.
        out.dedup_by(|a, b| a.constant == b.constant && a.slopes == b.slopes);
        out
    }

    /// The linear form that atom `k` is a function of, if it reads columns through one sum
    /// alone, or one column.
    fn form(&self, k: usize) -> Option<Vec<(usize, f64)>> {
        let atom = &self.atoms[k];
        if let Some(j) = atom.only {
            return Some(vec![(j, 1.0)]);
        }
        let column = |id: NodeId| match self.nodes[id] {
            Node::Var(j) => Some(j),
            _ => None,
        };
        let direct = |ids: Vec<NodeId>| ids.into_iter().any(|id| column(id).is_some());
        if direct(atom.terms.iter().map(|t| t.1).collect()) {
            return None;
        }
        let mut form = None;
        for &id in &atom.order {
            match &self.nodes[id] {
                Node::Sum(terms, _) if direct(terms.iter().map(|t| t.1).collect()) => {
                    let all: Option<Vec<_>> = (terms.iter())
                        .map(|&(c, ch)| Some((column(ch)?, c)))
                        .collect();
                    if form.replace(all?).is_some() {
                        return None;
                    }
                }
                Node::Pow(b, _) | Node::Call(_, b) if column(*b).is_some() => return None,
                Node::Prod(factors) if direct(factors.iter().map(|f| f.0).collect()) => {
                    return None
                }
                _ => {}
            }
        }
        form
    }

    /// The line through the values of atom `k`, which reads the integer `j` alone, at `v`
    /// and `v + 1`. A convex function lies on or above it at every integer.
    fn secant(&self, k: usize, j: usize, v: f64, w: &mut Scratch) -> Option<Tangent> {
        if v < self.lo[j] || v + 1.0 > self.hi[j] {
            return None;
        }
        let mut at = std::mem::take(&mut w.at);
        at.resize(self.n_vars, 0.0);
        at[j] = v + 1.0;
        let next = self.forward(k, &at, w);
        at[j] = v;
        let here = self.forward(k, &at, w);
        w.at = at;
        let (next, here) = (next?, here?);
        let slope = iv_add(next, (-here.1, -here.0));
        let here = iv_add(here, (-self.atoms[k].slack, 0.0));
        self.rounded(here, vec![(j, slope)], |_| v)
    }

    /// The tangent of atom `k` at `x`, valid on the whole box. `None` where the
    /// function has no finite slope or the cut could not be proven valid.
    pub(super) fn tangent(&self, k: usize, x: &[f64], w: &mut Scratch) -> Option<Tangent> {
        let atom = &self.atoms[k];
        let x = &*self.point(k, x, w)?;
        let value = iv_add(self.forward(k, x, w)?, (-atom.slack, 0.0));
        let (k, value) = match atom.over {
            0.0 => (1.0, value),
            d => {
                let (k, c) = excess(d, (-value.1, -value.0))?;
                (k, iv_mul((k, k), iv_add(value, (-c, -c))))
            }
        };
        for &id in &atom.order {
            w.adj[id] = (0.0, 0.0);
        }
        for &(c, ch) in &atom.terms {
            // A product is rounded outwards, also one with 1.
            let c = if k == 1.0 {
                (c, c)
            } else {
                iv_mul((k, k), (c, c))
            };
            w.adj[ch] = iv_add(w.adj[ch], c);
        }
        let mut slopes: Vec<(usize, Iv)> = Vec::new();
        for &id in atom.order.iter().rev() {
            let a = w.adj[id];
            if a == (0.0, 0.0) {
                continue;
            }
            let (val, adj) = (&w.val, &mut w.adj);
            let mut pass = |ch: NodeId, d: Iv| adj[ch] = iv_add(adj[ch], iv_mul(a, d));
            match &self.nodes[id] {
                Node::Var(j) => slopes.push((*j, a)),
                Node::Const(_) => {}
                Node::Sum(terms, _) => terms.iter().for_each(|&(c, ch)| pass(ch, (c, c))),
                Node::Pow(b, p) => pass(*b, power_slope(val[*b], *p)),
                Node::Prod(factors) => {
                    for (i, &(b, e)) in factors.iter().enumerate() {
                        let mut d = power_slope(val[b], e);
                        for (_, &(o, q)) in factors.iter().enumerate().filter(|f| f.0 != i) {
                            d = iv_mul(d, iv_power(val[o], q));
                        }
                        pass(b, d);
                    }
                }
                Node::Call(f, b) => pass(*b, call_slope(*f, val[*b], val[id])?),
            }
        }
        self.rounded(value, slopes, |j| x[j])
    }

    /// Move the multipliers `by` of some rows so that the slopes `on` of the columns without any
    /// side are exactly 0, as the bound of such a column needs. The one that does it is a real
    /// number in a small interval, and with that the others go on.
    ///
    /// A row may serve one column, if it has none that was dealt with before. Taken from the end
    /// that is an order of rows with a single one left. A column that an atom reads is left as it
    /// is.
    fn balance(&self, by: &[f64], within: Option<(&[f64], &[f64])>, on: &mut [Iv], sum: &mut Iv) {
        let n = self.n_vars;
        let side = |own: &[f64], j: usize, k: usize| match within {
            Some(b) => own[j].abs() >= INF && [b.0, b.1][k][j].abs() >= INF,
            None => own[j].abs() >= INF,
        };
        let mut free: Vec<bool> = (0..n)
            .map(|j| side(&self.lo, j, 0) && side(&self.hi, j, 1))
            .collect();
        if !(0..n).any(|j| free[j] && on[j] != (0.0, 0.0)) {
            return;
        }
        for id in self.atoms.iter().flat_map(|a| &a.order) {
            if let Node::Var(j) = self.nodes[*id] {
                if j < n {
                    free[j] = false;
                }
            }
        }
        let open = |j: usize| j < n && free[j];
        let mut rows_of: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut left = vec![0usize; self.rows.len()];
        for (i, row) in self.rows.iter().enumerate() {
            for &(j, _) in row.terms.iter().filter(|t| open(t.0)) {
                rows_of.entry(j).or_default().push(i);
                left[i] += 1;
            }
        }
        let serves = |i: usize| self.rows[i].eq || by[i] > 0.0;
        let mut ready: Vec<usize> = (0..left.len())
            .filter(|&i| left[i] == 1 && serves(i))
            .collect();
        let mut done: BTreeSet<usize> = BTreeSet::new();
        let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
        while let Some(i) = ready.pop() {
            let mut own = self.rows[i].terms.iter();
            let Some(&(j, a)) = own.find(|t| open(t.0) && !done.contains(&t.0)) else {
                continue;
            };
            if a == 0.0 || own.any(|t| t.0 == j) {
                continue;
            }
            pairs.push((j, i, a));
            done.insert(j);
            for &r in &rows_of[&j] {
                left[r] -= 1;
                if left[r] == 1 && serves(r) {
                    ready.push(r);
                }
            }
        }
        for (j, i, a) in pairs.into_iter().rev() {
            let inverse = (div_down(1.0, a), div_up(1.0, a));
            let row = &self.rows[i];
            let by_how = iv_mul((-1.0, -1.0), iv_mul(on[j], inverse));
            if on[j] == (0.0, 0.0) || !(row.eq || by_how.0 >= -by[i]) {
                continue;
            }
            *sum = iv_add(*sum, iv_mul(by_how, (-row.rhs, -row.rhs)));
            for &(c, v) in &row.terms {
                on[c] = iv_add(on[c], iv_mul(by_how, (v, v)));
            }
            on[j] = (0.0, 0.0);
        }
    }

    /// A lower bound on the minimised objective from `weight` on each constraint of the model,
    /// as the multipliers of `minimise f + weight * body`, and the tangents at `x`; `-inf`
    /// where there is none. It is valid whatever the two are; a weight left out is 0.
    ///
    /// With `k_i >= 0` on `row_i <= rhs_i`, and any `k_i` on an equation, every feasible point
    /// has `cost >= cost + sum k_i (row_i - rhs_i)` (Falk 1969). That is a sum over the
    /// columns, in which an atom of positive weight is no less than its tangent, and what is
    /// left is linear and least at an end of each column.
    ///
    /// `within` is a smaller box of the variables, for a bound over it.
    pub(super) fn dual_bound(
        &self,
        weight: &[f64],
        x: &[f64],
        within: Option<(&[f64], &[f64])>,
        w: &mut Scratch,
    ) -> f64 {
        let (mut sum, on) = self.reduced(weight, x, within, w);
        for (j, &d) in on.iter().enumerate() {
            let (mut l, mut u) = (self.lo[j], self.hi[j]);
            if let Some((lo, hi)) = within.filter(|(lo, _)| j < lo.len()) {
                (l, u) = (l.max(lo[j]), u.min(hi[j]));
            }
            if d == (0.0, 0.0) {
                continue;
            }
            if (d.1 > 0.0 && l <= -INF) || (d.0 < 0.0 && u >= INF) {
                return f64::NEG_INFINITY;
            }
            sum = iv_add(sum, iv_mul(d, (l.max(-INF), u.min(INF))));
        }
        if sum.0.is_nan() {
            return f64::NEG_INFINITY;
        }
        sum.0
    }

    /// What [`Self::dual_bound`] has before it takes each column to its better end: a constant,
    /// and the slope of every column.
    pub(super) fn reduced(
        &self,
        weight: &[f64],
        x: &[f64],
        within: Option<(&[f64], &[f64])>,
        w: &mut Scratch,
    ) -> (Iv, Vec<Iv>) {
        let add = |at: &mut Iv, c: Iv, v: f64| *at = iv_add(*at, iv_mul(c, (v, v)));
        // The atoms are convex on the box, and a solve may end a rounding error outside of it.
        let ends = self.lo.iter().zip(&self.hi);
        let x: Vec<f64> = (x.iter().zip(ends))
            .map(|(v, (&l, &u))| v.max(l).min(u))
            .collect();
        let mut sum = (self.offset, self.offset);
        let mut on = vec![(0.0, 0.0); self.lo.len()];
        for &(j, c) in &self.cost {
            add(&mut on[j], (1.0, 1.0), c);
        }
        let mut by = vec![0.0; self.rows.len()];
        for ((row, from), k) in self.rows.iter().zip(&self.from).zip(&mut by) {
            let own = from.map_or(0.0, |(i, side)| {
                side * weight.get(i).copied().unwrap_or(0.0)
            });
            let own = if row.eq { own } else { own.max(0.0) };
            if own != 0.0 && own.is_finite() {
                *k = own;
                add(&mut sum, (-own, -own), row.rhs);
                for &(j, a) in &row.terms {
                    add(&mut on[j], (own, own), a);
                }
            }
        }
        self.balance(&by, within, &mut on, &mut sum);
        // An atom goes when every one that reads it has.
        let mut readers = vec![0usize; self.atoms.len()];
        self.atoms
            .iter()
            .flat_map(|a| &a.parts)
            .for_each(|&k| readers[k] += 1);
        let mut ready: Vec<usize> = (0..self.atoms.len()).filter(|&k| readers[k] == 0).collect();
        while let Some(k) = ready.pop() {
            let c = on[self.n_vars + k];
            if c.0 >= 0.0 && c.1 > 0.0 {
                // Without a slope, as a norm at its tip, it stays: a column with bounds.
                if let Some(cut) = self.tangent(k, &x, w) {
                    on[self.n_vars + k] = (0.0, 0.0);
                    add(&mut sum, c, cut.constant);
                    cut.slopes.iter().for_each(|&(j, v)| add(&mut on[j], c, v));
                }
            }
            for &p in &self.atoms[k].parts {
                readers[p] -= 1;
                if readers[p] == 0 {
                    ready.push(p);
                }
            }
        }
        (sum, on)
    }

    /// The sum of `terms` over the columns from below, each atom at its tangent at `x`. The
    /// weights of the atoms are positive. `None` where one has no tangent.
    fn joint(&self, terms: &[(usize, f64)], x: &[f64], w: &mut Scratch) -> Option<Tangent> {
        let mut constant = (0.0, 0.0);
        let mut slopes: BTreeMap<usize, Iv> = BTreeMap::new();
        for &(j, c) in terms {
            let mut add = |j: usize, v: f64| {
                let at = slopes.entry(j).or_insert((0.0, 0.0));
                *at = iv_add(*at, iv_mul((c, c), (v, v)));
            };
            let Some(k) = j.checked_sub(self.n_vars) else {
                add(j, 1.0);
                continue;
            };
            let cut = self.tangent(k, x, w)?;
            constant = iv_add(constant, iv_mul((c, c), (cut.constant, cut.constant)));
            cut.slopes.iter().for_each(|&(j, v)| add(j, v));
        }
        self.rounded(constant, slopes.into_iter().collect(), |_| 0.0)
    }

    /// The atoms that are one power, exponential or logarithm of a linear form, for the MILP
    /// engine to cut inside its tree ([`crate::bnb::convex_terms`], #2895), with the rows and
    /// the objective they enter; and whether that is every atom. Any other atom is a column
    /// like the variables there. `None` without one of the first kind.
    ///
    /// [`Self::prove`] found each convex on the box; so is every tangent at an argument within
    /// `lo..hi`, and the engine takes no other.
    pub(super) fn engine_terms(&self) -> Option<(ConvexTerms, bool)> {
        let made: Vec<Option<(Term, f64)>> =
            (0..self.atoms.len()).map(|k| self.engine_term(k)).collect();
        let mut place = vec![None; made.len()];
        let mut terms = Vec::new();
        for (k, (term, _)) in made
            .iter()
            .enumerate()
            .filter_map(|(k, t)| Some((k, t.as_ref()?)))
        {
            place[k] = Some(terms.len());
            terms.push(term.clone());
        }
        if terms.is_empty() {
            return None;
        }
        let sum = |row: &[(usize, f64)], rhs: Option<f64>| {
            // The engine's tolerance is an absolute one.
            let scale = 1.0 / rhs.map_or(1.0, |r| r.abs().max(1.0));
            let (mut own, mut lin) = (Vec::new(), Vec::new());
            for &(j, a) in row {
                let k = j.checked_sub(self.n_vars).filter(|_| a > 0.0);
                match k.and_then(|k| Some((place[k]?, made[k].as_ref()?.1))) {
                    Some((i, weight)) => own.push((i, a * weight * scale)),
                    None => lin.push((j, a * scale)),
                }
            }
            let rhs = rhs.map(|r| r * scale);
            (!own.is_empty()).then_some(Sum {
                terms: own,
                lin,
                rhs,
            })
        };
        let mut sums: Vec<Sum> = (self.rows.iter())
            .filter(|r| !r.eq)
            .filter_map(|r| sum(&r.terms, Some(r.rhs)))
            .collect();
        sums.extend(sum(&self.cost, None));
        // One whose column others read has to hold by itself.
        let read: BTreeSet<usize> = self.atoms.iter().flat_map(|a| a.parts.clone()).collect();
        sums.extend(read.into_iter().filter_map(|k| {
            let (i, weight) = (place[k]?, made[k].as_ref()?.1);
            Some(Sum {
                terms: vec![(i, weight)],
                lin: vec![(self.n_vars + k, -1.0)],
                rhs: Some(0.0),
            })
        }));
        let all = terms.len() == made.len();
        let n = self.lo.len();
        Some((ConvexTerms { n, terms, sums }, all))
    }

    /// Whether the objective has the column of atom `k`.
    pub(super) fn in_cost(&self, k: usize) -> bool {
        self.cost
            .iter()
            .any(|&(j, a)| j == self.n_vars + k && a != 0.0)
    }

    /// Atom `k` as `weight` times a term of the MILP engine.
    pub(super) fn engine_term(&self, k: usize) -> Option<(Term, f64)> {
        let &[(c, id)] = self.atoms[k].terms.as_slice() else {
            return None;
        };
        let (kind, power, base) = match self.nodes[id] {
            Node::Pow(b, p) => (TermKind::Power, p, b),
            Node::Call(Func::Sqrt, b) => (TermKind::Power, 0.5, b),
            Node::Call(Func::Exp, b) => (TermKind::Exp, 0.0, b),
            Node::Call(Func::Log, b) => (TermKind::Log, 0.0, b),
            _ => return None,
        };
        let (arg, cons) = match &self.nodes[base] {
            Node::Var(j) => (vec![(*j, 1.0)], 0.0),
            Node::Sum(terms, cons) => {
                let column = |&(a, ch): &(f64, NodeId)| match self.nodes[ch] {
                    Node::Var(j) => Some((j, a)),
                    _ => None,
                };
                (terms.iter().map(column).collect::<Option<Vec<_>>>()?, *cons)
            }
            _ => return None,
        };
        let (mut lo, mut hi, mut mag) = (cons, cons, cons.abs());
        for &(j, a) in &arg {
            let (l, u) = (self.lo[j], self.hi[j]);
            let (l, u) = if a > 0.0 { (l, u) } else { (u, l) };
            (lo, hi) = (add_down(lo, a * l), -add_down(-hi, -(a * u)));
            // An open side has no size to round.
            let size = [l, u].map(|v| if v.abs() < OPEN { v.abs() } else { 0.0 });
            mag += a.abs() * size[0].max(size[1]);
        }
        let atom = &self.atoms[k];
        let (weight, slack) = (c.abs(), atom.slack.max(atom.over));
        if slack != 0.0 || !(weight.is_finite() && weight > 0.0 && mag.is_finite()) {
            return None;
        }
        let term = Term {
            kind,
            power,
            sign: c.signum(),
            cons,
            arg,
            lo: lo.max(-OPEN),
            hi: hi.min(OPEN),
            mag,
            t: Some(ColMap {
                col: self.n_vars + k,
                scale: 1.0 / weight,
                off: 0.0,
            }),
        };
        (term.lo <= term.hi).then_some((term, weight))
    }

    /// The variables of row `i`, if it is an inequality that is not linear; `None` too where one of
    /// its atoms reads columns of others.
    pub(super) fn curved_row(&self, i: usize) -> Option<BTreeSet<usize>> {
        let mut out = self.curved_columns(i)?;
        let linear = self.rows[i].terms.iter().map(|t| t.0);
        out.extend(linear.filter(|&j| j < self.n_vars));
        Some(out)
    }

    /// Whether an atom reads a column that has no side at all. A tangent over it holds only if its
    /// slope is exact ([`Self::rounded`]).
    pub(super) fn reads_free_column(&self) -> bool {
        let free = |id: &NodeId| match self.nodes[*id] {
            Node::Var(j) => !self.lo[j].is_finite() && !self.hi[j].is_finite(),
            _ => false,
        };
        self.atoms.iter().any(|a| a.order.iter().any(free))
    }

    /// Those of [`Self::curved_row`] that its atoms read.
    pub(super) fn curved_columns(&self, i: usize) -> Option<BTreeSet<usize>> {
        let row = &self.rows[i];
        if row.eq || row.terms.iter().all(|t| t.0 < self.n_vars) {
            return None;
        }
        let mut out = BTreeSet::new();
        for k in row
            .terms
            .iter()
            .filter_map(|t| t.0.checked_sub(self.n_vars))
        {
            let atom = &self.atoms[k];
            if !atom.parts.is_empty() {
                return None;
            }
            out.extend(atom.order.iter().filter_map(|&id| match self.nodes[id] {
                Node::Var(j) => Some(j),
                _ => None,
            }));
        }
        Some(out)
    }

    /// By how much `x` misses row `i` with its atoms at their values, `None` where one has none.
    pub(super) fn row_excess(&self, i: usize, x: &[f64], w: &mut Scratch) -> Option<f64> {
        let row = &self.rows[i];
        let mut sum = -row.rhs;
        for &(j, a) in &row.terms {
            sum += a * match j.checked_sub(self.n_vars) {
                Some(k) => self.value(k, x, w)?,
                None => x[j],
            };
        }
        Some(sum)
    }

    /// Row `i` with its atoms at their tangents at `x`: how far `x` misses it, relative to the
    /// row's size, and `terms <= rhs`. `None` for a linear row and where an atom has no
    /// tangent.
    pub(super) fn row_cut(&self, i: usize, x: &[f64], w: &mut Scratch) -> Option<RowCut> {
        let row = &self.rows[i];
        if row.terms.iter().all(|t| t.0 < self.n_vars) {
            return None;
        }
        let made = self.joint(&row.terms, x, w)?;
        let rhs = -sub_down(made.constant, row.rhs);
        let parts = || made.slopes.iter().map(|&(j, c)| c * x[j]);
        let size = parts().fold(rhs.abs().max(1e-3), |s: f64, v| s.max(v.abs()));
        let short = (parts().sum::<f64>() - rhs) / size;
        Some((short, made.slopes, rhs))
    }

    /// `sign * objective >= slopes x + constant` from the tangents at `x`.
    pub(super) fn goal_cut(&self, x: &[f64], w: &mut Scratch) -> Option<Tangent> {
        let mut made = self.joint(&self.cost, x, w)?;
        made.constant = add_down(made.constant, self.offset);
        Some(made)
    }

    /// The cut `t >= value + slopes (x - at)` in doubles, lowered by what the widths of
    /// `value` and `slopes` can be worth anywhere in the box.
    fn rounded(
        &self,
        value: Iv,
        slopes: Vec<(usize, Iv)>,
        at: impl Fn(usize) -> f64,
    ) -> Option<Tangent> {
        let mut constant = value;
        let steepest = slopes
            .iter()
            .fold(0.0, |m: f64, s| m.max(s.1 .0.abs().max(s.1 .1.abs())));
        if steepest.is_nan() || steepest > MAX_SLOPE {
            return None;
        }
        // t >= V + sum G_j (x_j - xbar_j) for the exact V and G. With the coefficient
        // g_j in the cut, the rest (G_j - g_j) x_j is bounded below over the box.
        let mut out = Vec::with_capacity(slopes.len());
        for (j, g) in slopes {
            constant = iv_add(constant, iv_mul(g, (-at(j), -at(j))));
            let bounds = (self.lo[j], self.hi[j]);
            let rest = |c: f64| iv_mul(iv_add(g, (-c, -c)), bounds).0;
            let c = match (bounds.0.is_finite(), bounds.1.is_finite()) {
                (true, true) => 0.5 * g.0 + 0.5 * g.1,
                (true, false) => g.0,
                (false, true) => g.1,
                (false, false) if g.0 == g.1 => g.0,
                (false, false) => return None,
            };
            let tiny = c.abs() <= TINY_COEFF * steepest && rest(0.0).is_finite();
            // Beside the 1 of the atom's own column, where the box makes it as little.
            let least = TINY_LOSS * constant.0.abs().max(1.0);
            let tiny = tiny || (c.abs() <= TINY_COEFF && c.abs() * (bounds.1 - bounds.0) <= least);
            let c = if tiny { 0.0 } else { c };
            constant = iv_add(constant, (rest(c), 0.0));
            if c != 0.0 {
                out.push((j, c));
            }
        }
        constant.0.is_finite().then_some(Tangent {
            slopes: out,
            constant: constant.0,
        })
    }
}

/// The linear part of `sign * body` with its nonlinear terms as atoms: terms over the
/// columns and a constant. `None` if a term is not proven convex.
fn lift(
    rules: &mut Rules,
    atoms: &mut Atoms,
    body: NodeId,
    sign: f64,
    n: usize,
) -> Option<(Vec<(usize, f64)>, f64)> {
    let nodes = rules.nodes;
    let single = [(1.0, body)];
    let (terms, cst) = match &nodes[body] {
        Node::Const(v) => return Some((Vec::new(), sign * v)),
        Node::Sum(terms, c) => (&terms[..], *c),
        _ => (&single[..], 0.0),
    };
    let mut out = Vec::with_capacity(terms.len());
    let mut nonlinear = Vec::new();
    let mut proven = true;
    // Whether every term that is not proven is a product of two affine forms.
    let mut products = true;
    for &(c, ch) in terms {
        let c = sign * c;
        if let Node::Var(j) = nodes[ch] {
            out.push((j, c));
        } else {
            let vex =
                rules.curv(ch, None).scaled(c).vex() || (c < 0.0 && rules.near.contains_key(&ch));
            if !vex && rules.quadratic(ch).is_none() {
                if !rules.more {
                    return None;
                }
                products = false;
            }
            proven &= vex;
            nonlinear.push((c, ch));
        }
    }
    if !proven {
        let joint = products.then(|| square_part(rules, &nonlinear)).flatten();
        let (groups, rest) = match joint {
            Some((slack, own, rest)) => (vec![(slack, own)], rest),
            None if rules.more => by_hessian(rules, nonlinear)?,
            None => return None,
        };
        for (slack, terms) in groups {
            out.push((n + atoms.list.len(), 1.0));
            atoms.list.push(Atom {
                slack,
                over: 0.0,
                terms,
                order: Vec::new(),
                only: None,
                whole: None,
                parts: Vec::new(),
                switch: None,
            });
        }
        nonlinear = rest;
    }
    for (c, ch) in nonlinear {
        let over = match rules.curv(ch, None) {
            Unknown => rules.near.get(&ch).copied().unwrap_or(0.0),
            _ => 0.0,
        };
        out.push((n + atoms.single(ch, c > 0.0, over), c.abs()));
    }
    Some((out, sign * cst))
}

type Terms = Vec<(f64, NodeId)>;

/// The products of affine forms among `terms` as one convex function, if they are convex
/// together: how far a tangent may exceed it, its terms, and the others.
fn square_part(rules: &Rules, terms: &Terms) -> Option<(f64, Terms, Terms)> {
    let mut q = Quadratic::default();
    let (mut quad, mut rest) = (Vec::new(), Vec::new());
    for &(c, ch) in terms {
        match rules.quadratic(ch) {
            Some(factors) => {
                if q.count + factors[0].len() * factors[1].len() > MAX_PRODUCTS {
                    return None;
                }
                q.add(c, &factors);
                quad.push((c, ch));
            }
            None => rest.push((c, ch)),
        }
    }
    // A tangent at `y` misses at most `shift |x - y|^2`.
    let shift = q.shift()?;
    let slack = if shift == 0.0 {
        0.0
    } else {
        let read: std::collections::BTreeSet<usize> =
            q.entries.keys().flat_map(|&(i, j)| [i, j]).collect();
        let square = |i: usize| rules.width[i].powi(2);
        1.01 * shift * read.into_iter().map(square).sum::<f64>()
    };
    if slack <= MAX_SLACK {
        return Some((slack, quad, rest));
    }
    // Or NaN, and infinity for a variable without a bound.
    let products = quad
        .iter()
        .filter_map(|&(c, ch)| Some((c, rules.quadratic(ch)?)));
    let proven = is_convex_exactly(&products.collect::<Vec<_>>()) == Some(true);
    proven.then_some((0.0, quad, rest))
}

/// The terms not proven convex in groups that share no variable, each proven convex by its
/// Hessian, if need be with the proven terms in the same variables; and the other terms.
fn by_hessian(rules: &mut Rules, terms: Terms) -> Option<(Vec<(f64, Terms)>, Terms)> {
    let (mut open, mut fine): (Terms, Terms) = (Vec::new(), Vec::new());
    for (c, ch) in terms {
        if rules.curv(ch, None).scaled(c).vex() {
            fine.push((c, ch));
        } else {
            open.push((c, ch));
        }
    }
    let nodes = rules.nodes;
    let variables = |ch: NodeId| -> std::collections::BTreeSet<usize> {
        (reads(nodes, &[(1.0, ch)]).into_iter())
            .filter_map(|id| match nodes[id] {
                Node::Var(j) => Some(j),
                _ => None,
            })
            .collect()
    };
    let mut groups: Vec<(std::collections::BTreeSet<usize>, Terms)> = Vec::new();
    for (c, ch) in open {
        let (mut vars, mut own) = (variables(ch), vec![(c, ch)]);
        if vars.len() > crate::bnb::curvature::MAX_SUPPORT {
            return None;
        }
        let (touching, apart) = (groups.into_iter()).partition(|g| !g.0.is_disjoint(&vars));
        groups = apart;
        let touching: Vec<(std::collections::BTreeSet<usize>, Terms)> = touching;
        for (v, t) in touching {
            vars.extend(v);
            own.extend(t);
        }
        groups.push((vars, own));
    }
    let proven = |terms: &Terms| {
        let few = Few::new(nodes, terms, reads(nodes, terms), |j| rules.bounds[j]);
        few.is_some_and(|f| f.proven(0.0, rules.deadline))
    };
    let mut out = Vec::new();
    for (vars, mut own) in groups {
        if !proven(&own) {
            let (near, far): (Terms, Terms) =
                (fine.into_iter()).partition(|&(_, ch)| variables(ch).is_subset(&vars));
            if near.is_empty() {
                return None;
            }
            fine = far;
            own.extend(near);
            if !proven(&own) {
                return None;
            }
        }
        out.push((0.0, own));
    }
    Some((out, fine))
}

/// What replaces a row: the nodes to add, the last one the new body, its curvature, its sign
/// in the row, and the row's right-hand side.
struct Wrapped {
    added: Vec<Node>,
    curv: Curv,
    sign: f64,
    rhs: f64,
    /// Whether the row before is a convex set with any other side too.
    any_side: bool,
    /// What a multiplier of the row before is times for this one: the slope of the one in the
    /// other where both hold with equality, as only a row at its side has a multiplier. `None`
    /// where it is not the same at all of those points.
    factor: Option<f64>,
}

/// A row of the same points as `side * body <= rhs`, which is not proven convex, that is. Its
/// side is rounded so that no point is lost.
///
/// - What [`undone`] writes.
/// - `p(x) >= r > 0` with a `p` whose logarithm is concave, as `log p >= log r`.
/// - `f / g <= r` with `g > 0`, as `f - r g <= 0` (Dinkelbach 1967).
/// - `f <= r` as `exp(w (f - r)) <= 1`, where the Hessian proves the left side convex.
///
/// After section 5 of Khajavirad, Michalek and Sahinidis (2012) and this repository's
/// `g_products_ratios.py` and `g_transform.py`, which cut an auxiliary column with these.
fn wrapped(rules: &mut Rules, body: NodeId, side: f64, rhs: f64) -> Option<Wrapped> {
    if let Some(w) = undone(rules, body, side, rhs) {
        return Some(w);
    }
    let nodes = rules.nodes;
    let (terms, right) = sides(nodes, body, side, rhs)?;
    if let Some((c, p, r)) = alone(&terms, right) {
        if c < 0.0 && r.1 < 0.0 && rules.log_curved(p, false) {
            return Some(Wrapped {
                added: vec![Node::Call(Func::Log, p)],
                curv: Concave,
                sign: -1.0,
                rhs: -iv_log((-r.1, -r.1)).0,
                any_side: false,
                factor: Some(c * r.1),
            });
        }
        let factors = match &nodes[p] {
            Node::Prod(factors) => &factors[..],
            _ => &[],
        };
        let r = r.1;
        for (i, &(g, e)) in factors.iter().enumerate() {
            if e != -1.0 || rules.range[g].0 <= 0.0 || r == 0.0 {
                continue;
            }
            let mut rest = factors.to_vec();
            rest.remove(i);
            let (first, on, k) = match rest[..] {
                [(f, 1.0)] => (None, f, rules.curv(f, None)),
                [(f, q)] => (Some(Node::Pow(f, q)), nodes.len(), rules.pow(f, q, None)),
                _ => {
                    let k = rules.prod(&rest, None);
                    (Some(Node::Prod(rest)), nodes.len(), k)
                }
            };
            let k = k.scaled(c).plus(rules.curv(g, None).scaled(-r));
            if on != g && k.vex() {
                let mut added: Vec<Node> = first.into_iter().collect();
                added.push(Node::Sum(vec![(c.signum(), on), (-r, g)], 0.0));
                return Some(Wrapped {
                    added,
                    curv: Convex,
                    sign: 1.0,
                    rhs: 0.0,
                    any_side: false,
                    factor: None,
                });
            }
        }
    }
    let few = Few::new(nodes, &terms, reads(nodes, &terms), |j| rules.bounds[j])?;
    // A power of 2: `w c` is exact.
    let w = few.weight(rules.deadline)?;
    let scaled = terms.iter().map(|&(c, ch)| (w * c, ch)).collect();
    let sum = Node::Sum(scaled, -w * right.1);
    Some(Wrapped {
        added: vec![sum, Node::Call(Func::Exp, nodes.len())],
        curv: Convex,
        sign: 1.0,
        rhs: 1.0,
        any_side: false,
        factor: Some(1.0 / w),
    })
}

/// `side * body <= rhs` as `sum terms <= right`, `right` a range for the rounding.
fn sides(nodes: &[Node], body: NodeId, side: f64, rhs: f64) -> Option<(Terms, Iv)> {
    let (terms, cst) = match &nodes[body] {
        Node::Sum(terms, c) => (terms.iter().map(|&(a, ch)| (side * a, ch)).collect(), *c),
        _ => (vec![(side, body)], 0.0),
    };
    let right = iv_add((rhs, rhs), (-side * cst, -side * cst));
    (right.0.is_finite() && right.1.is_finite()).then_some((terms, right))
}

/// `c p <= right` as `sign(c) p <= r`: `c`, `p` and `r`.
fn alone(terms: &Terms, right: Iv) -> Option<(f64, NodeId, Iv)> {
    let [(c, p)] = terms[..] else { return None };
    let by = widen_exact0((1.0 / c.abs(), 1.0 / c.abs()));
    Some((c, p, iv_mul(right, by)))
}

/// `g(b) <= r` with a rising `g` as `b <= g^-1(r)`, the same from below, and `prod b_i^p_i >= r`
/// as `sum p_i log b_i >= log r`, where that is convex. A function of a sum is so a sum again.
fn undone(rules: &mut Rules, body: NodeId, side: f64, rhs: f64) -> Option<Wrapped> {
    let nodes = rules.nodes;
    let (terms, right) = sides(nodes, body, side, rhs)?;
    let (c, p, r) = alone(&terms, right)?;
    let sign = c.signum();
    // `g(b) <= v` or `g(b) >= v`
    let v = if sign > 0.0 { r } else { (-r.1, -r.0) };
    let side_of = |at: Iv| {
        // `1 / e` rounds, which the power passes on.
        let room = 1e-14 * (1.0 + at.0.abs().max(at.1.abs()));
        if sign > 0.0 {
            at.1 + room
        } else {
            room - at.0
        }
    };
    // With `g'` where `g(b) = v`.
    let (b, at, slope) = match &nodes[p] {
        Node::Pow(b, e) if *e > 0.0 && rules.range[*b].0 >= 0.0 && v.0 > 0.0 => {
            let at = iv_power(v, 1.0 / e);
            (*b, at, e * v.0 / at.0)
        }
        Node::Call(Func::Sqrt, b) if v.0 > 0.0 => (*b, iv_power(v, 2.0), 0.5 / v.0),
        Node::Call(Func::Exp, b) if v.0 > 0.0 => (*b, iv_log(v), v.0),
        Node::Call(Func::Log, b) => {
            let at = iv_call(Func::Exp, v);
            (*b, at, 1.0 / at.0)
        }
        Node::Prod(factors) if sign < 0.0 && v.0 > 0.0 => {
            let fit = |r: &mut Rules, &(b, e): &(NodeId, f64)| {
                e > 0.0 && r.range[b].0 >= 0.0 && r.curv(b, None).cave()
            };
            if !factors.iter().all(|f| fit(rules, f)) {
                return None;
            }
            let logs = factors.iter().map(|f| Node::Call(Func::Log, f.0));
            let mut added: Vec<Node> = logs.collect();
            let sum = (factors.iter().enumerate()).map(|(i, f)| (f.1, nodes.len() + i));
            added.push(Node::Sum(sum.collect(), 0.0));
            return Some(Wrapped {
                added,
                curv: Concave,
                sign,
                rhs: side_of(iv_log(v)),
                any_side: true,
                factor: Some(c.abs() * v.0),
            });
        }
        _ => return None,
    };
    let curv = rules.curv(b, None);
    let rhs = side_of(at);
    // A linear row would leave a model without a term that is one nowhere.
    let fit = curv != Affine && curv.scaled(sign).vex() && rhs.is_finite();
    // `log(b) <= r` is `0 < b <= e^r`, which is no convex set where `b` falls below 0.
    let ends_at_0 = matches!(nodes[p], Node::Call(Func::Log | Func::Sqrt, _));
    let any_side = sign < 0.0 || !ends_at_0 || rules.range[b].0 >= 0.0;
    // A copy, so that the row is a sum and not one term.
    fit.then(|| Wrapped {
        added: vec![nodes[b].clone()],
        curv,
        sign,
        rhs,
        any_side,
        factor: Some(c.abs() * slope),
    })
}

/// Write each atom `g(sum h_i)`, `g` convex and rising and the `h_i` convex, as `g(sum t_i)` with
/// atoms `t_i >= h_i`, and `prod b_i ^ -p_i` as the `exp` of a sum of `-p_i log b_i`.
///
/// A tangent of the whole is one cut in many variables and says little away from its point,
/// one of each part holds for every value of the others: with 20 variables the first take
/// thousands of nodes where the second take tens (Tawarmalani and Sahinidis 2005; Hijazi,
/// Bonami and Ouorou 2014; it is how `cvxnonsep_psig20r` is made of `cvxnonsep_psig20`).
/// The columns are the atoms', behind the `n` variables. `ends` are those of all of them.
fn split(nodes: &mut Vec<Node>, atoms: &mut Atoms, lo: &[f64], hi: &[f64]) -> Vec<Iv> {
    let n = lo.len();
    let old = nodes.clone();
    let mut rules = Rules::new(&old, lo, hi);
    let mut log_of: HashMap<NodeId, NodeId> = HashMap::new();
    let mut outer: Vec<(usize, Option<f64>, Terms, f64)> = Vec::new();
    for (k, atom) in atoms.list.iter().enumerate() {
        let [(c, id)] = atom.terms[..] else {
            continue;
        };
        if c != 1.0 {
            continue;
        }
        let (power, sum, cst) = match &old[id] {
            Node::Prod(factors) => {
                let fit = |r: &mut Rules, &(b, e): &(NodeId, f64)| {
                    e < 0.0 && r.range[b].0 > 0.0 && r.curv(b, None).cave()
                };
                if !factors.iter().all(|f| fit(&mut rules, f)) {
                    continue;
                }
                let mut sum = Vec::new();
                for &(b, e) in factors {
                    let log = *log_of.entry(b).or_insert_with(|| {
                        nodes.push(Node::Call(Func::Log, b));
                        nodes.len() - 1
                    });
                    sum.push((e, log));
                }
                (None, sum, 0.0)
            }
            Node::Pow(b, _) | Node::Call(Func::Exp, b) => {
                let power = match &old[id] {
                    Node::Pow(_, p) if *p > 1.0 && rules.range[*b].0 >= 0.0 => Some(*p),
                    Node::Pow(..) => continue,
                    _ => None,
                };
                let Node::Sum(terms, cst) = &old[*b] else {
                    continue;
                };
                let line = |t: &&(f64, NodeId)| matches!(old[t.1], Node::Var(_));
                let curved = terms.iter().filter(|t| !line(t)).count();
                let vex = |t: &(f64, NodeId)| rules.curv(t.1, None).scaled(t.0).vex();
                if terms.len() < 2 || curved == 0 || !terms.iter().all(vex) {
                    continue;
                }
                (power, terms.clone(), *cst)
            }
            _ => continue,
        };
        outer.push((k, power, sum, cst));
    }
    // The parts are atoms of their own, shared like any others.
    let mut made = Vec::new();
    for (k, power, sum, cst) in outer {
        let mut own = Vec::with_capacity(sum.len());
        for (c, ch) in sum {
            if matches!(nodes[ch], Node::Var(_)) {
                own.push((c, ch));
                continue;
            }
            let t = n + atoms.single(ch, c > 0.0, 0.0);
            nodes.push(Node::Var(t));
            own.push((c.abs(), nodes.len() - 1));
        }
        nodes.push(Node::Sum(own, cst));
        let inner = nodes.len() - 1;
        nodes.push(match power {
            Some(p) => Node::Pow(inner, p),
            None => Node::Call(Func::Exp, inner),
        });
        made.push((k, nodes.len() - 1));
    }
    // Ranges of the atoms that stay, then of those that read them.
    let whole = |atom: &Atom, range: &[Iv]| {
        (atom.terms.iter()).fold((0.0, 0.0), |s, &(c, ch)| {
            iv_add(s, iv_mul((c, c), range[ch]))
        })
    };
    let everything = (f64::NEG_INFINITY, f64::INFINITY);
    let mut ends: Vec<Iv> = lo.iter().copied().zip(hi.iter().copied()).collect();
    ends.resize(n + atoms.list.len(), everything);
    for (k, id) in made {
        atoms.list[k].terms = vec![(1.0, id)];
    }
    // Two passes: the second sees the parts' ranges.
    for _ in 0..2 {
        let (lo, hi): (Vec<f64>, Vec<f64>) = ends.iter().copied().unzip();
        let range = Rules::new(nodes, &lo, &hi).range;
        for (k, atom) in atoms.list.iter().enumerate() {
            ends[n + k] = whole(atom, &range);
        }
    }
    ends
}

/// Put the factor of an atom into the atom itself, in each row where the LP layer would not see it
/// beside the others ([`FAINT`]).
///
/// The factor is the user's, but the column it stands at is ours, and so is its unit. In
/// `x + 1e-11 y^2 / z <= 1` the second term is 1e-3 at `y = 1` and `z = 1e-8`. The LP works as if it
/// were absent, and the MILP engine takes back every bound it has found with such an entry. As
/// `x + t <= 1` with a column `t >= 1e-11 y^2 / z` there is none. Another row with the same atom may
/// read it with a factor of 1, so a row gets a column of its own. By a power of 2, which is exact.
fn in_units_of_their_factors(
    nodes: &[Node],
    atoms: &mut Atoms,
    (cost, rows): (&[(usize, f64)], &mut [LinearRow]),
    n: usize,
    ends: &mut Vec<Iv>,
) {
    let mut uses = vec![0usize; atoms.list.len()];
    let read = nodes.iter().filter_map(|node| match node {
        Node::Var(j) => Some(*j),
        _ => None,
    });
    let in_rows = rows.iter().flat_map(|r| &r.terms);
    let read = read.chain(in_rows.chain(cost).map(|t| t.0));
    read.filter(|&j| j >= n).for_each(|j| uses[j - n] += 1);
    for row in rows {
        // The slack of the row has the factor 1.
        let most = row.terms.iter().fold(1.0, |m: f64, t| m.max(t.1.abs()));
        for (j, c) in &mut row.terms {
            let share = c.abs() / most;
            if *j < n || share >= FAINT || share < f64::MIN_POSITIVE {
                continue;
            }
            let atom = &atoms.list[*j - n];
            if atom.over != 0.0 {
                continue; // its tangents are of the function itself
            }
            // The new factor is not above the largest, or that one would be another for the rest.
            let unit = share.log2().ceil().exp2();
            let terms = atom.terms.iter().map(|&(c, ch)| (c * unit, ch)).collect();
            let made = Atom {
                // Rounded up, as it is what a tangent may be off.
                slack: mul_up(atom.slack, unit),
                over: 0.0,
                terms,
                order: Vec::new(),
                only: None,
                whole: None,
                parts: Vec::new(),
                switch: None,
            };
            *c /= unit;
            if uses[*j - n] == 1 {
                atoms.list[*j - n] = made;
            } else {
                uses[*j - n] -= 1;
                atoms.list.push(made);
                uses.push(1);
                *j = n + atoms.list.len() - 1;
            }
            if let Some(end) = ends.get_mut(*j) {
                *end = iv_mul(*end, (unit, unit));
            }
        }
    }
    if ends.len() > n {
        // With [`split`] they are of the atoms too, and nothing reads the new ones.
        ends.resize(n + atoms.list.len(), (f64::NEG_INFINITY, f64::INFINITY));
    }
}

/// `scale * terms` when every child is a variable.
fn columns(nodes: &[Node], terms: &[(f64, NodeId)], scale: f64) -> Option<Vec<(usize, f64)>> {
    let one = |&(c, ch): &(f64, NodeId)| match nodes[ch] {
        Node::Var(j) => Some((j, scale * c)),
        _ => None,
    };
    terms.iter().map(one).collect()
}

/// Every node `terms` read, children first.
fn reads(nodes: &[Node], terms: &[(f64, NodeId)]) -> Vec<NodeId> {
    let mut seen = std::collections::BTreeSet::new();
    let mut stack: Vec<NodeId> = terms.iter().map(|t| t.1).collect();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        match &nodes[id] {
            Node::Var(_) | Node::Const(_) => {}
            Node::Pow(b, _) | Node::Call(_, b) => stack.push(*b),
            Node::Sum(terms, _) => stack.extend(terms.iter().map(|t| t.1)),
            Node::Prod(factors) => stack.extend(factors.iter().map(|f| f.0)),
        }
    }
    seen.into_iter().collect()
}

/// Slope of `b ^ p`.
fn power_slope(b: Iv, p: f64) -> Iv {
    if p == 1.0 {
        return (1.0, 1.0);
    }
    let lower = match int_exp(p) {
        Some(_) => iv_power(b, p - 1.0),
        // `p - 1` may round, `b^p / b` does not.
        None => iv_mul(iv_power(b, p), iv_power(b, -1.0)),
    };
    iv_mul((p, p), lower)
}

/// Slope of `f` at `b`, where it takes the value `v`.
fn call_slope(f: Func, b: Iv, v: Iv) -> Option<Iv> {
    let one = (1.0, 1.0);
    let over = |c: f64| iv_mul(iv_power(b, -1.0), widen_exact0((1.0 / c, 1.0 / c)));
    Some(match f {
        Func::Exp => v,
        Func::Sin => iv_call(Func::Cos, b),
        Func::Cos => iv_mul((-1.0, -1.0), iv_call(Func::Sin, b)),
        Func::Expm1 => iv_call(Func::Exp, b),
        Func::Log => iv_power(b, -1.0),
        Func::Log2 => over(std::f64::consts::LN_2),
        Func::Log10 => over(std::f64::consts::LN_10),
        Func::Sqrt => iv_mul((0.5, 0.5), iv_power(b, -0.5)),
        Func::Tanh => iv_add(one, iv_mul((-1.0, -1.0), iv_power(v, 2.0))),
        Func::Erf => {
            // `2 / sqrt(pi) * e^(-b^2)`
            let c = std::f64::consts::FRAC_2_SQRT_PI;
            let bell = iv_call(Func::Exp, iv_mul((-1.0, -1.0), iv_power(b, 2.0)));
            iv_mul(widen_exact0((c, c)), bell)
        }
        Func::Abs if b.1 <= 0.0 => (-1.0, -1.0),
        Func::Abs => one,
        Func::Entropy => iv_add(iv_log(b), one),
        Func::Elementary(e) => return e.slope(b.0, b.1),
        Func::SignedPower(f) => power_slope(iv_call(Func::Abs, b), f.exponent()),
        Func::Custom(_) => return None, // never proven convex
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::MathFunc::{self, Exp, Log, Sin, Sqrt};
    use crate::expr::{BinOp, ConstraintRepr, ExprArena, ExprId, ExprNode, UnOp, VarInfo};
    use crate::nl_parser::parse_nl_file;

    /// Sums of squares of fewer forms than there are variables, and what is left when a tiny bit
    /// of a square is taken away: the first matrix is singular, the second one not convex.
    #[test]
    fn a_singular_form_is_told_from_one_that_is_just_not_convex() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) % n
        };
        let one = |j: usize| vec![(j, 1.0)];
        let (mut flat, mut steep) = (0, 0);
        for _ in 0..300 {
            let n = 2 + next(5) as usize;
            let forms: Vec<Vec<i64>> = (0..1 + next(n as u64 - 1))
                .map(|_| (0..n).map(|_| next(7) as i64 - 3).collect())
                .collect();
            // Written out, and not symmetric.
            let mut products = Vec::new();
            for i in 0..n {
                for j in 0..=i {
                    let v: i64 = forms.iter().map(|f| f[i] * f[j]).sum();
                    let v = v as f64 * if i == j { 0.5 } else { 1.0 };
                    products.push((v, [one(i), one(j)]));
                }
            }
            assert_eq!(is_convex_exactly(&products), Some(true), "{forms:?}");
            // A direction that all forms hold at 0 exists, but perhaps not along an axis.
            let k = next(n as u64) as usize;
            products.push((-1e-30, [one(k), one(k)]));
            match is_convex_exactly(&products) {
                Some(true) => steep += 1, // the forms hold `x_k` itself
                own => {
                    assert_eq!(own, Some(false));
                    flat += 1;
                }
            }
            products.push((-100.0, [one(k), one(k)]));
            assert_eq!(is_convex_exactly(&products), Some(false));
        }
        assert!(flat > 100 && steep > 5, "{flat} {steep}");
        // `x y`, and a square with `x` nowhere on the diagonal.
        assert_eq!(is_convex_exactly(&[(1.0, [one(0), one(1)])]), Some(false));
        let square = [(1.0, [one(1), one(1)]), (1e-9, [one(0), one(1)])];
        assert_eq!(is_convex_exactly(&square), Some(false));
        assert_eq!(is_convex_exactly(&[]), Some(true));
    }

    /// Expressions over three variables, written as Rust arithmetic.
    #[derive(Clone)]
    enum F {
        X(usize),
        C(f64),
        Bin(BinOp, Box<F>, Box<F>),
        Call(MathFunc, Box<F>),
        Abs(Box<F>),
    }
    use F::{C, X};

    macro_rules! operator {
        ($op:ident, $f:ident) => {
            impl std::ops::$op for F {
                type Output = F;
                fn $f(self, o: F) -> F {
                    F::Bin(BinOp::$op, Box::new(self), Box::new(o))
                }
            }
        };
    }
    operator!(Add, add);
    operator!(Sub, sub);
    operator!(Mul, mul);
    operator!(Div, div);

    impl F {
        fn pow(self, p: f64) -> F {
            F::Bin(BinOp::Pow, Box::new(self), Box::new(C(p)))
        }
        fn node(&self, a: &mut ExprArena) -> ExprId {
            let node = match self {
                X(j) => return ExprId(*j),
                C(v) => ExprNode::Constant(*v),
                F::Bin(op, l, r) => ExprNode::BinaryOp {
                    op: *op,
                    left: l.node(a),
                    right: r.node(a),
                },
                F::Call(func, x) => ExprNode::FunctionCall {
                    func: *func,
                    args: vec![x.node(a)],
                },
                F::Abs(x) => ExprNode::UnaryOp {
                    op: UnOp::Abs,
                    operand: x.node(a),
                },
            };
            a.add(node)
        }
        /// `min z  s.t.  self <sense> 0`.
        fn model(&self, sense: ConstraintSense) -> ModelRepr {
            let mut arena = ExprArena::new();
            for index in 0..3 {
                arena.add(ExprNode::Variable {
                    name: format!("x{index}"),
                    index,
                    size: 1,
                    shape: vec![],
                });
            }
            let body = self.node(&mut arena);
            ModelRepr {
                arena,
                objective: ExprId(2),
                objective_sense: ObjectiveSense::Minimize,
                constraints: vec![ConstraintRepr {
                    body,
                    sense,
                    rhs: 0.0,
                    name: None,
                }],
                variables: (0..3)
                    .map(|i| VarInfo {
                        name: format!("x{i}"),
                        var_type: VarType::Continuous,
                        offset: i,
                        size: 1,
                        shape: vec![],
                        lb: vec![LO[i]],
                        ub: vec![HI[i]],
                    })
                    .collect(),
                n_vars: 3,
            }
        }
    }

    const MORE: Proof = Proof {
        any_goal: false,
        more: true,
        split: false,
        rows: false,
    };

    /// The first variable changes sign, the others are positive.
    const LO: [f64; 3] = [-2.0, 0.5, 0.25];
    const HI: [f64; 3] = [3.0, 4.0, 2.0];

    fn call(f: MathFunc, x: F) -> F {
        F::Call(f, Box::new(x))
    }

    /// Uniform points of a box; an open side counts as 100 wide.
    struct Sampler(u64);
    impl Sampler {
        fn point(&mut self, lo: &[f64], hi: &[f64]) -> Vec<f64> {
            (lo.iter().zip(hi))
                .map(|(&l, &u)| {
                    self.0 = self
                        .0
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let t = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
                    let l = l.max(if u.is_finite() { u - 100.0 } else { -50.0 });
                    let u = u.min(l + 100.0);
                    (l + t * (u - l)).clamp(l, u)
                })
                .collect()
        }
    }

    /// The engine's terms have the values of their atoms, hold where the columns do, and
    /// their tangents cut a point that lies too low and no other. Returns the terms and the
    /// number of comparisons.
    fn check_engine_terms(name: &str, m: &ConvexModel) -> (usize, usize) {
        let Some((t, _)) = m.engine_terms() else {
            return (0, 0);
        };
        t.check().unwrap_or_else(|e| panic!("{name}: {e}"));
        let (mut w, mut rng, mut checks) = (Scratch::default(), Sampler(3), 0);
        let mut lifted = || -> Option<Vec<f64>> {
            let mut x = rng.point(&m.lo[..m.n_vars], &m.hi[..m.n_vars]);
            for k in 0..m.n_atoms() {
                x.push(0.0);
                x[m.n_vars + k] = m.value(k, &x[..m.n_vars], &mut w)?;
            }
            Some(x)
        };
        for _ in 0..60 {
            let (Some(x), Some(y)) = (lifted(), lifted()) else {
                continue;
            };
            for s in t.sums.iter().filter(|s| s.rhs.is_none()) {
                assert!(!s.terms.is_empty());
            }
            assert!(t.separate(&x, t.n).is_empty(), "{name}: a true column");
            let mut low = x.clone();
            low[m.n_vars..].iter_mut().for_each(|v| *v -= 1.0 + v.abs());
            for cut in t.separate(&low, t.n) {
                let at = |x: &[f64]| {
                    let terms = || cut.coeffs.iter().zip(x).map(|(a, v)| a * v);
                    let size = terms().fold(cut.rhs.abs(), |s, v| s + v.abs());
                    (terms().sum::<f64>() - cut.rhs, 1e-12 * size)
                };
                let (short, tol) = at(&low);
                assert!(short < -tol, "{name}: the point is not cut");
                for x in [&x, &y] {
                    let (over, tol) = at(x);
                    assert!(over >= -tol, "{name}: {over} below the function");
                }
                checks += 1;
            }
        }
        (t.terms.len(), checks)
    }

    /// Every atom lies below its chords and above its tangents. Returns the number of
    /// comparisons.
    fn check_atoms(name: &str, m: &ConvexModel, points: usize) -> usize {
        let (mut w, mut rng, mut checks) = (Scratch::default(), Sampler(7), 0);
        let (lo, hi) = (&m.lo[..m.n_vars], &m.hi[..m.n_vars]);
        for _ in 0..points {
            let (x, y) = (rng.point(lo, hi), rng.point(lo, hi));
            // A cut must hold where the integers are whole.
            let mut whole = y.clone();
            m.integer.iter().for_each(|&j| whole[j] = y[j].round());
            let mid: Vec<f64> = x.iter().zip(&y).map(|(a, b)| 0.5 * a + 0.5 * b).collect();
            for k in 0..m.n_atoms() {
                let (fx, fy) = (m.value(k, &x, &mut w), m.value(k, &y, &mut w));
                if let (Some(fx), Some(fy), Some(fm)) = (fx, fy, m.value(k, &mid, &mut w)) {
                    let tol = 1e-9 * (1.0 + fx.abs() + fy.abs());
                    assert!(
                        fm <= 0.5 * fx + 0.5 * fy + tol,
                        "{name}: atom {k} is not convex"
                    );
                    checks += 1;
                }
                let tangent = m.tangent(k, &x, &mut w).into_iter().map(|t| (&y, t));
                let cuts = [&x, &whole].map(|x| m.cuts(k, x, &mut w));
                // What a binary holds at 0 is 0 there.
                let mut held = whole.clone();
                if let Some((z, _)) = m.atoms[k].switch.filter(|&(z, _)| whole[z] == 0.0) {
                    for &id in &m.atoms[k].order {
                        if let Node::Var(j) = m.nodes[id] {
                            held[j] = 0.0;
                        }
                    }
                    assert_eq!(held[z], 0.0);
                }
                let cuts = cuts.into_iter().flatten().map(|t| (&held, t));
                for (y, t) in tangent.chain(cuts).collect::<Vec<_>>() {
                    let Some(top) = m.forward(k, y, &mut w).map(|v| v.1) else {
                        continue;
                    };
                    // Exact up to the rounding of this sum.
                    let terms = || t.slopes.iter().map(|&(j, c)| c * y[j]);
                    let at = terms().sum::<f64>() + t.constant;
                    let size = terms().fold(t.constant.abs() + top.abs(), |s, v| s + v.abs());
                    assert!(
                        at <= top + 1e-14 * size,
                        "{name}: atom {k} cut {at} > {top}"
                    );
                    checks += 1;
                }
            }
        }
        checks
    }

    /// `t >= exp(x0)` with `x0 <= 3 z` and `x0 >= -2 z`, or without the second row.
    fn switched(both: bool) -> ConvexModel {
        let mut m = (call(Exp, X(0)) - X(2)).model(ConstraintSense::Le);
        m.variables[1].var_type = VarType::Binary;
        (m.variables[1].lb[0], m.variables[1].ub[0]) = (0.0, 1.0);
        let mut row = |f: F, sense| {
            let body = f.node(&mut m.arena);
            m.constraints.push(ConstraintRepr {
                body,
                sense,
                rhs: 0.0,
                name: None,
            });
        };
        row(X(0) - C(3.0) * X(1), ConstraintSense::Le);
        if both {
            row(X(0) + C(2.0) * X(1), ConstraintSense::Ge);
        }
        let (lo, hi) = ([-2.0, 0.0, 0.0], [3.0, 1.0, 100.0]);
        ConvexModel::prove(&m, &lo, &hi, Proof::default(), None)
            .unwrap()
            .expect("convex")
    }

    /// Matrices of a grid with random weights, around the shift where they turn definite: both
    /// factorisations agree, and what the sparse one proves holds.
    #[test]
    fn the_sparse_factorisation_agrees_with_the_full_one() {
        let mut state = 0x9e37u64;
        let mut draw = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 1000) as f64 / 1000.0
        };
        let mut seen = [0, 0];
        for case in 0..60 {
            let (w, h) = (3 + case % 5, 4 + case % 3);
            let n = w * h;
            let mut full = vec![0.0; n * n];
            let mut rows = vec![Vec::new(); n];
            let mut put = |i: usize, j: usize, v: f64| {
                (full[i * n + j], full[j * n + i]) = (v, v);
                rows[i.max(j)].push((i.min(j), v));
            };
            for i in 0..n {
                put(i, i, 2.0 + 2.0 * draw());
                if i % w > 0 {
                    put(i, i - 1, -draw());
                }
                if i >= w {
                    put(i, i - w, draw() - 1.0);
                }
            }
            for shift in [-3.0, -1.5, -1.0, -0.5, 0.0] {
                let sparse = sparse_cholesky(&rows, shift).unwrap();
                assert_eq!(sparse, cholesky(full.clone(), n, shift), "{case} {shift}");
                seen[usize::from(sparse)] += 1;
            }
        }
        assert!(seen[0] > 20 && seen[1] > 20, "{seen:?}");
    }

    #[test]
    fn a_term_held_at_zero_by_a_binary_is_cut_at_its_perspective() {
        assert!(switched(false).atoms[0].switch.is_none());
        let m = switched(true);
        assert_eq!(m.atoms[0].switch.unwrap().0, 1);
        let mut w = Scratch::default();
        let (mut checks, mut higher) = (0, 0);
        for i in 1..20 {
            let z = f64::from(i) / 20.0;
            for a in [-1.9, -0.5, 0.3, 1.0, 2.9] {
                // `z exp(a) + 1 - z` at `x0 = a z`, the value and a cut that touches it.
                let x = [a * z, z, 0.0];
                let want = z * f64::exp(a) + 1.0 - z;
                let height = m.height(0, &x, &mut w).unwrap();
                assert!((height - want).abs() <= 1e-9 * want, "{height} {want}");
                higher += usize::from(height > f64::exp(a * z) + 1e-6);
                let [cut] = &m.cuts(0, &x, &mut w)[..] else {
                    panic!("one cut");
                };
                let at = |x: &[f64]| {
                    cut.constant + cut.slopes.iter().map(|&(j, c)| c * x[j]).sum::<f64>()
                };
                assert!((at(&x) - want).abs() <= 1e-9 * want);
                // It holds wherever the binary is whole.
                assert!(at(&[0.0, 0.0, 0.0]) <= 1.0);
                for step in 0..=50 {
                    let v = -2.0 + 0.1 * f64::from(step);
                    assert!(at(&[v, 1.0, 0.0]) <= v.exp() * (1.0 + 1e-14));
                    checks += 1;
                }
            }
        }
        assert!(checks > 4000 && higher > 50, "{checks} {higher}");
    }

    #[test]
    fn a_function_of_one_linear_form_has_an_outline() {
        let (x, y, z) = (|| X(0), || X(1), || X(2));
        let mut w = Scratch::default();
        for (f, places) in [
            (call(Exp, x() - C(2.0) * y()) - z(), 4),
            (call(Exp, y()) - z(), 4),
            (x() * x() + y() * y() - z(), 1), // two terms, or one of no form
            (y().pow(2.0) / z(), 0),
        ] {
            let m = f.model(ConstraintSense::Le);
            let m = ConvexModel::prove(&m, &LO, &HI, MORE, None)
                .unwrap()
                .expect("convex");
            let found: Vec<_> = (0..m.n_atoms())
                .map(|k| m.outline(k, 4, &mut w).len())
                .collect();
            if places == 1 {
                assert!(found.iter().all(|&n| n == 4 || n == 0), "{found:?}");
            } else {
                assert_eq!(found, vec![places], "{found:?}");
            }
        }
        // Its places run over the range of the form, -10 to 2.
        let m = (call(Exp, x() - C(2.0) * y()) - z()).model(ConstraintSense::Le);
        let m = ConvexModel::prove(&m, &LO, &HI, MORE, None)
            .unwrap()
            .expect("convex");
        let form = m.outline(0, 2, &mut w);
        let steep = |c: &Tangent| c.slopes.iter().find(|s| s.0 == 0).unwrap().1;
        assert!((steep(&form[0]) - f64::exp(-7.0)).abs() < 1e-12);
        assert!((steep(&form[1]) - f64::exp(-1.0)).abs() < 1e-12);
    }

    #[test]
    fn verdicts_and_their_tangents_hold() {
        use ConstraintSense::{Ge, Le};
        let (x, y, z) = (|| X(0), || X(1), || X(2));
        let hull = |f: fn(F) -> F| (y() + C(0.1)) * f(x() / (y() + C(0.1)));
        let proven: Vec<(&str, F, ConstraintSense)> = vec![
            ("square", x() * x() - y(), Le),
            ("odd power", y().pow(3.0) - x(), Le),
            ("real power", (y() + z()).pow(1.5), Le),
            ("root", y().pow(0.5) + z().pow(0.3), Ge),
            ("reciprocal", C(1.0) / (y() + z()) - x(), Le),
            ("reciprocal of a root", C(1.0) / call(Sqrt, y()), Le),
            ("exp of a convex", call(Exp, x() * x() - y()), Le),
            ("log of a concave", call(Log, y() + call(Sqrt, z())), Ge),
            (
                "log sum exp",
                call(Log, call(Exp, x()) + call(Exp, y() - z()) + C(1.0)),
                Le,
            ),
            (
                "norm",
                call(Sqrt, x() * x() + (y() - z()).pow(2.0) + C(1.0)),
                Le,
            ),
            ("abs", F::Abs(Box::new(x() - y())), Le),
            ("quadratic over linear", (x() - z()).pow(2.0) / y(), Le),
            ("cube over square", y().pow(3.0) / z().pow(2.0), Le),
            ("geometric mean", y().pow(0.4) * z().pow(0.6), Ge),
            ("product of roots", call(Sqrt, y()) * call(Sqrt, z()), Ge),
            ("root of a product", call(Sqrt, y() * z()), Ge),
            (
                "posynomial of negative powers",
                y().pow(-1.0) * z().pow(-0.5),
                Le,
            ),
            ("definite quadratic", x() * x() + x() * y() + y() * y(), Le),
            (
                "singular quadratic",
                x() * x() - C(2.0) * x() * y() + y() * y(),
                Le,
            ),
            (
                "factored quadratic",
                x() * (C(2.0) * x() + y()) + y() * (x() + C(3.0) * y()),
                Le,
            ),
            ("entropy", y() * call(Log, y()) - x(), Le),
            ("relative entropy", y() * call(Log, y() / z()), Le),
            ("hull of a square", hull(|u| u.pow(2.0) - C(1.0)), Le),
            ("hull of an exp", hull(|u| call(Exp, u) - C(2.0)), Le),
            ("hull of a log", hull(|u| call(Log, C(5.0) + u)), Ge),
        ];
        let open: Vec<(&str, F, ConstraintSense)> = vec![
            ("square from below", x() * x(), Ge),
            ("odd power across 0", x().pow(3.0), Le),
            ("product", y() * z(), Le),
            (
                "indefinite quadratic",
                x() * x() + C(3.0) * x() * y() + y() * y(),
                Le,
            ),
            ("sine", call(Sin, x()), Le),
            ("log from above", call(Log, y()), Le),
            (
                "root of one square and a line",
                call(Sqrt, y() * y() + z()),
                Le,
            ),
            ("powers above 1", y().pow(0.7) * z().pow(0.7), Ge),
            ("root of a product of signs", call(Sqrt, x() * y()), Ge),
            ("root of a long product", call(Sqrt, y() * z() * z()), Ge),
            ("linear over a square", y() / z().pow(2.0), Le),
            ("signed cube over a square", x().pow(3.0) / z().pow(2.0), Le),
            ("exp of a concave", call(Exp, C(0.0) - x() * x()), Le),
            ("hull with the wrong scale", y() * (x() / z()).pow(2.0), Le),
            ("curved equality", x() * x(), ConstraintSense::Eq),
        ];
        let prove =
            |f: &F, s| ConvexModel::prove(&f.model(s), &LO, &HI, Proof::default(), None).unwrap();
        for (name, f, sense) in &proven {
            let m = prove(f, *sense).unwrap_or_else(|| panic!("{name} is convex"));
            assert!(check_atoms(name, &m, 200) >= 300, "{name}: too few checks");
        }
        for (name, f, sense) in &open {
            assert!(prove(f, *sense).is_none(), "{name} must not be proven");
        }
    }

    /// Rows that look like the perspective of a convex function and are not convex: the rule
    /// refuses them, and pairs of points show that it has to (#3014).
    #[test]
    fn a_look_alike_of_a_perspective_is_refused() {
        use ConstraintSense::{Ge, Le};
        let (x, y, z) = (|| X(0), || X(1), || X(2));
        let s = || y() + C(0.1);
        let log = |u: F| call(Log, C(5.0) + u);
        let of_log: Vec<(&str, (F, F), ConstraintSense)> = vec![
            ("from the wrong side", (s(), x() / s()), Le),
            ("another shift", (s(), x() / (y() + C(0.2))), Ge),
            ("another scale", (z(), x() / s()), Ge),
            ("a square over the scale", (s(), x() * x() / s()), Ge),
            // As a column for rounding would be: `s z` is a product.
            ("a column beside the ratio", (s(), x() / s() + z()), Ge),
            ("a product of the scale", (s(), x() * s()), Ge),
        ];
        let mut rows: Vec<(&str, F, ConstraintSense)> = (of_log.into_iter())
            .map(|(name, (outer, u), sense)| (name, outer * log(u), sense))
            .collect();
        rows.push(("a cube with signs", s() * (x() / s()).pow(3.0), Le));
        rows.push(("exp from below", s() * call(Exp, x() / s()), Ge));
        let mut rng = Sampler(17);
        for (name, f, sense) in rows {
            let m = f.model(sense);
            let proven = ConvexModel::prove(&m, &LO, &HI, Proof::default(), None).unwrap();
            assert!(proven.is_none(), "{name} must not be proven");
            let side = if sense == Ge { -1.0 } else { 1.0 };
            let value = |p: &[f64]| side * m.arena.evaluate(m.constraints[0].body, p);
            let bent = (0..20_000).any(|_| {
                let (p, q) = (rng.point(&LO, &HI), rng.point(&LO, &HI));
                let mid: Vec<f64> = p.iter().zip(&q).map(|(a, b)| 0.5 * (a + b)).collect();
                value(&mid) > 0.5 * (value(&p) + value(&q)) + 1e-9
            });
            assert!(
                bent,
                "{name} is convex on the points: the test proves nothing"
            );
        }
    }

    /// What only `Proof::More` takes, with near misses it must refuse: Hessians, means,
    /// logarithms that are convex or concave, and rows that are convex as sets.
    #[test]
    fn hessians_and_sets_hold() {
        use ConstraintSense::{Ge, Le};
        let (x, y, z) = (|| X(0), || X(1), || X(2));
        let hessian: Vec<(&str, F, ConstraintSense)> = vec![
            ("square and sine", x().pow(2.0) + call(Sin, x()), Le),
            (
                "product beside enough",
                x() * y() + y().pow(4.0) + C(0.4) * x().pow(2.0),
                Le,
            ),
            (
                "cosine before its turn",
                call(MathFunc::Cos, C(0.35) * y()),
                Ge,
            ),
            (
                "log of a ratio",
                call(Log, (C(0.1) + y() * z()) / (C(9.0) - z())) - z().pow(2.0),
                Ge,
            ),
            (
                "two groups",
                x().pow(4.0) + x().pow(2.0) + call(Sin, x()) + y().pow(3.0) - y().pow(2.0)
                    + C(0.8) * y().pow(2.0),
                Le,
            ),
        ];
        let rules: Vec<(&str, F, ConstraintSense)> = vec![
            (
                "mean of a negative order",
                (y().pow(-2.0) + C(3.0) * z().pow(-2.0)).pow(-0.5),
                Ge,
            ),
            (
                "mean below 1",
                (call(Sqrt, y()) + call(Sqrt, z()) + C(1.0)).pow(2.0),
                Ge,
            ),
            (
                "norm of a high order",
                (x().pow(4.0) + y().pow(4.0)).pow(0.25),
                Le,
            ),
            (
                "power of a mean of products",
                (y().pow(-0.5) * z().pow(-0.5) + y().pow(-1.0)).pow(-1.0),
                Ge,
            ),
            ("root of a product", (y() * z()).pow(0.5), Ge),
            (
                "power of a product of powers",
                (y().pow(-0.25) * z().pow(-0.5)).pow(-1.0),
                Ge,
            ),
            (
                "power of a product with a negative one",
                (y().pow(0.5) * z()).pow(-0.25),
                Le,
            ),
            (
                "orders below that of the power",
                (C(0.4) * y().pow(-0.25) + C(0.07) * (y().pow(-0.25) * z().pow(-0.75)) + C(0.1))
                    .pow(-1.0),
                Ge,
            ),
            (
                "roots of several orders, squared",
                (call(Sqrt, y()) + z().pow(0.3)).pow(2.0),
                Ge,
            ),
            (
                "a production function with its exponents as printed",
                (C(0.820744282617518) * y().pow(-0.342222222222222)
                    + C(0.306708090151268)
                        * (y().pow(-0.427777777777778) * z().pow(-0.794444444444445)))
                .pow(-0.818181818181818),
                Ge,
            ),
            (
                "exponents that add up to a little more than 1",
                (y().pow(-0.5) * z().pow(-0.5000000000001) + y().pow(-1.0)).pow(-1.0),
                Ge,
            ),
            (
                "log of reciprocals",
                call(Log, y().pow(-1.0) + z().pow(-1.0)),
                Le,
            ),
            (
                "exp over a concave",
                call(Exp, x() - z()) / call(Sqrt, y() + z()),
                Le,
            ),
            (
                "product of sums of exp",
                (call(Exp, x()) + C(1.0)) * (call(Exp, C(0.0) - x()) + z().pow(-1.0)),
                Le,
            ),
        ];
        // `body <= side` or `>=`, with the side in the body where the rule needs it there.
        let sets: Vec<(&str, F, ConstraintSense)> = vec![
            ("product from below", y() * z() - C(1.5), Ge),
            ("product of three", y() * z() * (x() + C(3.0)) - C(4.0), Ge),
            (
                "ratio from above",
                (x().pow(2.0) + y().pow(4.0)) / (y() + z()) - C(3.0),
                Le,
            ),
            (
                "ratio with a curved denominator",
                (x().pow(2.0) + C(1.0)) / call(Sqrt, y()) - C(2.0),
                Le,
            ),
            (
                "ratio from below",
                call(Sqrt, y()) / (z() + C(0.5)) - C(0.9),
                Ge,
            ),
            (
                "small power of a sum of squares",
                (x().pow(2.0) + y().pow(2.0) + C(1.0)).pow(0.3) - C(1.5),
                Le,
            ),
            (
                "exp of a concave",
                call(Exp, C(0.0) - (y() - z()).pow(2.0)) - C(0.7),
                Ge,
            ),
        ];
        let open: Vec<(&str, F, ConstraintSense)> = vec![
            ("square less a square", x().pow(2.0) - y().pow(2.0), Le),
            (
                "square and a steep sine",
                x().pow(2.0) + C(3.0) * call(Sin, C(2.0) * x()),
                Le,
            ),
            (
                "product beside too little",
                x() * y() + y().pow(4.0) + C(0.1) * x().pow(2.0) - z(),
                Le,
            ),
            (
                "cosine past its turn",
                call(MathFunc::Cos, C(2.0) * y()),
                Ge,
            ),
            (
                "mean of the wrong side",
                (y().pow(-2.0) + z().pow(-2.0)).pow(-0.5),
                Le,
            ),
            (
                "mean to a high power",
                (y().pow(-2.0) + z().pow(-2.0)).pow(-1.0) - x(),
                Ge,
            ),
            (
                "orders that differ",
                (y().pow(-2.0) + z().pow(-4.0)).pow(-0.5) - x(),
                Ge,
            ),
            (
                "power of a product above its root",
                (y() * z()).pow(0.625),
                Ge,
            ),
            (
                "exponents that add up to more than 1",
                (y().pow(-0.5) * z().pow(-0.5001) + C(0.001) * y().pow(-1.0)).pow(-1.0) - x(),
                Ge,
            ),
            (
                "an order above that of the power",
                (call(Sqrt, y()) + z().pow(0.7)).pow(2.0) - x(),
                Ge,
            ),
            (
                "order below 1 as a norm",
                (y().pow(0.5) + z().pow(0.5)).pow(2.0),
                Le,
            ),
            (
                "exp over a convex",
                call(Exp, x()) / (z() + C(1.0)).pow(2.0) - y() / z(),
                Le,
            ),
            ("product from above", y() * z() - C(1.5), Le),
            (
                "ratio of convex functions",
                x().pow(2.0) / z().pow(2.0) - C(1.0),
                Ge,
            ),
            ("a side below 0", x() * y() + C(1.0), Ge),
            ("a kink", F::Abs(Box::new(x())) - x().pow(2.0), Le),
            ("waves", call(Sin, C(2.0) * x()) - C(0.2) * y(), Le),
        ];
        let prove = |f: &F, s, how| ConvexModel::prove(&f.model(s), &LO, &HI, how, None).unwrap();
        let (mut inside, mut outside) = (0, 0);
        for (kind, list) in [&hessian, &rules, &sets].into_iter().enumerate() {
            for (name, f, sense) in list {
                assert!(
                    prove(f, *sense, Proof::default()).is_none(),
                    "{name} was known"
                );
                let m = prove(f, *sense, MORE).unwrap_or_else(|| panic!("{name} is convex"));
                assert!(check_atoms(name, &m, 300) >= 300, "{name}: too few checks");
                // The row holds at the same points as the one that was given.
                let given = f.model(*sense);
                let mut rng = Sampler(3);
                for _ in 0..2000 {
                    let p = rng.point(&LO, &HI);
                    let own = given.evaluate_expr(given.constraints[0].body, &p);
                    let own = if *sense == Le { own } else { -own };
                    let row = &m.rows[0];
                    let at = |j: usize| match j.checked_sub(m.n_vars) {
                        Some(k) => m.value(k, &p, &mut Scratch::default()).unwrap(),
                        None => p[j],
                    };
                    let left: f64 = row.terms.iter().map(|&(j, c)| c * at(j)).sum();
                    if own <= -1e-6 {
                        assert!(left <= row.rhs + 1e-12, "{name}: {p:?} is lost");
                        inside += 1;
                    } else if own >= 1e-6 {
                        assert!(left >= row.rhs - 1e-12, "{name}: {p:?} is let in");
                        outside += usize::from(kind == 2);
                    }
                }
            }
        }
        assert!(inside > 5000 && outside > 1500, "{inside} {outside}");
        for (name, f, sense) in &open {
            assert!(
                prove(f, *sense, MORE).is_none(),
                "{name} must not be proven"
            );
        }
    }

    /// `log(h) <= r` is read as `h <= e^r`. That is a convex set for every `r`, and the row one
    /// too where `h` has no value below 0: `log(x^2 - 1) <= r` has a gap from -1 to 1.
    #[test]
    fn a_rewritten_row_is_convex_with_any_side_where_its_function_has_a_value() {
        let split = Proof {
            split: true,
            ..Proof::default()
        };
        let as_given = |f: &F, s| {
            let m = ConvexModel::prove(&f.model(s), &LO, &HI, split, None).unwrap();
            m.expect("convex").as_given
        };
        let (x, y) = (|| X(0), || X(1));
        let sum = || call(Exp, x() - y()) + call(Exp, C(0.0) - x());
        for f in [
            call(Log, sum()) - C(1.0),
            call(Sqrt, x().pow(2.0) + y().pow(2.0)) - C(3.0),
            call(Exp, x() * x() - y()) - C(2.0),
        ] {
            assert!(as_given(&f, ConstraintSense::Le));
        }
        for f in [
            call(Log, x().pow(2.0) - C(1.0)) - C(1.0),
            call(Sqrt, sum() - C(3.0)) - C(1.0),
        ] {
            assert!(!as_given(&f, ConstraintSense::Le));
        }
        // From below the function has a value wherever the row holds.
        let f = call(Sqrt, C(3.0) - x().pow(2.0)) - C(0.5);
        assert!(as_given(&f, ConstraintSense::Ge));
    }

    /// Random sums of terms in two variables: whatever is proven passes the comparisons at
    /// random points.
    #[test]
    fn a_proven_random_function_is_convex() {
        let mut rng = Sampler(19);
        let (mut proven, mut refused, mut checks) = (0, 0, 0);
        for _ in 0..160 {
            let c: Vec<f64> = (rng.point(&[-1.0; 6], &[1.0; 6]).iter())
                .map(|c| (c * 8.0).round() / 4.0)
                .collect();
            let f = C(c[0]) * X(0).pow(2.0)
                + C(c[1]) * X(0) * X(1)
                + C(c[2] + 1.0) * X(1).pow(2.0)
                + C(c[3]) * call(Sin, X(0))
                + C(c[4]) * call(Log, X(1))
                + C(c[5]) * X(0).pow(4.0)
                - C(1.0);
            let m = f.model(ConstraintSense::Le);
            match ConvexModel::prove(&m, &LO, &HI, MORE, None).unwrap() {
                Some(own) => {
                    checks += check_atoms("random", &own, 60);
                    proven += 1;
                }
                None => refused += 1,
            }
        }
        assert!(
            proven >= 15 && refused >= 40 && checks > 800,
            "{proven} {refused} {checks}"
        );
    }

    /// The same on real models. The box of each is its declared one.
    #[test]
    fn corpus_models_are_convex_and_cut_safely() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        let (mut terms, mut cuts) = (0, 0);
        for name in [
            "syn05hfsg",
            "m3",
            "fac2",
            "flay02m",
            "chance",
            "st_miqp1",
            "cvxnonsep_nsig30",
            "clay0303hfsg",
        ] {
            let m = parse_nl_file(&format!("{dir}/{name}.nl")).unwrap();
            let ends = |f: fn(&VarInfo) -> &Vec<f64>| -> Vec<f64> {
                m.variables.iter().flat_map(|v| f(v).clone()).collect()
            };
            let (lo, hi) = (ends(|v| &v.lb), ends(|v| &v.ub));
            let c = ConvexModel::prove(&m, &lo, &hi, Proof::default(), None).unwrap();
            let c = c.unwrap_or_else(|| panic!("{name} is convex"));
            assert!(check_atoms(name, &c, 50) > 0, "{name}");
            let (t, checks) = check_engine_terms(name, &c);
            (terms, cuts) = (terms + t, cuts + checks);
        }
        assert!(terms > 10 && cuts > 200, "{terms} {cuts}");
        for name in ["nvs13", "st_e13", "tspn05", "ex4_1_5"] {
            let m = parse_nl_file(&format!("{dir}/{name}.nl")).unwrap();
            let (lo, hi) = (vec![0.0; m.n_vars], vec![5.0; m.n_vars]);
            assert!(
                ConvexModel::prove(&m, &lo, &hi, Proof::default(), None)
                    .unwrap()
                    .is_none(),
                "{name}"
            );
        }
    }

    #[test]
    fn a_term_of_one_integer_is_cut_by_the_line_between_neighbours() {
        let m = parse_nl_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl/st_miqp2.nl"
        ))
        .unwrap();
        let (lo, hi) = (vec![0.0; m.n_vars], vec![3.0; m.n_vars]);
        let c = ConvexModel::prove(&m, &lo, &hi, Proof::default(), None)
            .unwrap()
            .unwrap();
        let mut w = Scratch::default();
        let mut checked = 0;
        for k in 0..c.n_atoms() {
            let Some(j) = c.atoms[k].whole else { continue };
            let mut value = |v: f64| {
                let mut x = vec![0.0; c.n_vars];
                x[j] = v;
                (c.value(k, &x, &mut w).unwrap(), c.cuts(k, &x, &mut w))
            };
            let (one, two) = (value(1.0).0, value(2.0));
            let line = |t: &Tangent, v: f64| t.constant + t.slopes[0].1 * v;
            // Between 1 and 2 the line, which no tangent reaches; at 2 one on each side.
            let between = value(1.5).1;
            assert_eq!((between.len(), two.1.len()), (1, 2));
            for (v, f) in [(1.0, one), (2.0, two.0)] {
                assert!((line(&between[0], v) - f).abs() < 1e-9);
            }
            assert!(two.1.iter().all(|t| (line(t, 2.0) - two.0).abs() < 1e-9));
            checked += 1;
        }
        assert!(checked > 0);
    }
}
